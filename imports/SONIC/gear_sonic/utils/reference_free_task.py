"""Tensor-only playback and physical outcome tracking for offline carry plans."""

import math

import numpy as np
import torch

from gear_sonic.utils.reference_free_plan import PLAN_FPS
from gear_sonic.utils.sparse_command import SparseCommandState


class OfflineCarryTask:
    """A fixed clock started once after pickup; no position-based replanning."""

    def __init__(self, num_envs, device, step_dt, settle_s, success_threshold, force_threshold=0.1):
        self.device = device
        self.step_dt = float(step_dt)
        self.settle_steps = math.ceil(settle_s / self.step_dt - 1e-9)
        self.success_threshold = success_threshold
        self.contacts = SparseCommandState(num_envs, device, force_threshold=force_threshold)
        self.steps = torch.zeros(num_envs, device=device, dtype=torch.long)
        self.start_step = torch.full_like(self.steps, -1)
        self.final_frame = torch.ones_like(self.steps)
        self.sparse = torch.zeros(num_envs, 1, 2, device=device)
        self.base_goal_xy = torch.zeros(num_envs, 2, device=device)
        self.success = torch.zeros(num_envs, device=device, dtype=torch.bool)
        self.event_steps = {
            name: torch.full_like(self.steps, -1)
            for name in ("picked_up", "arrived", "dropped")
        }

    def reset(self, env_ids, plans):
        """Replace only reset environments; other playback clocks keep running."""
        capacity = max(len(plan.sparse) for plan in plans)
        if capacity > self.sparse.shape[1]:
            sparse = self.sparse.new_zeros(len(self.steps), capacity, 2)
            sparse[:, :self.sparse.shape[1]] = self.sparse
            self.sparse = sparse
        sparse = np.zeros((len(plans), self.sparse.shape[1], 2), dtype=np.float32)
        for row, plan in zip(sparse, plans):
            row[:len(plan.sparse)] = plan.sparse
        self.sparse[env_ids] = torch.as_tensor(sparse, device=self.device)
        self.base_goal_xy[env_ids] = torch.as_tensor(
            np.stack([p.base_goal_xy for p in plans]), dtype=self.base_goal_xy.dtype, device=self.device,
        )
        self.final_frame[env_ids] = torch.tensor([p.hold_end_frame for p in plans], device=self.device)
        self.contacts.reset(env_ids)
        self.steps[env_ids] = 0
        self.start_step[env_ids] = -1
        self.success[env_ids] = False
        for values in self.event_steps.values():
            values[env_ids] = -1

    def has_playback_started(self):
        """Enter the carry-plan phase at its first playback step, until reset.

        Contact loss and zero sparse commands do not rewind this phase.
        """
        return (self.start_step >= 0) & (self.steps >= self.start_step)

    def read(self, base_position):
        """Read plan yaw and online XY goal displacement, in radians/meters."""
        elapsed = self.steps - self.start_step
        playing = self.has_playback_started()
        frames = torch.floor(elapsed * (self.step_dt * PLAN_FPS) + 1e-6).long()
        frames = torch.minimum(frames.clamp_min(0), self.final_frame)
        ids = torch.arange(len(self.steps), device=self.device)
        sparse = self.sparse[ids, frames].clone()
        sparse[:, 0] = torch.linalg.vector_norm(
            self.base_goal_xy - base_position[:, :2], dim=-1
        ).clamp_max(0.15)
        enabled = playing & ~self.contacts.dropped
        return torch.where(enabled[:, None], sparse, 0.0)

    def update(self, steps, hand_force, table_force, object_position, goal_position):
        """Advance contacts and record final-goal arrival once before termination/reset."""
        if torch.equal(steps, self.steps):
            return
        self.contacts.update(hand_force, table_force)
        new_pickup = self.contacts.picked_up & (self.start_step < 0)
        self.start_step[new_pickup] = steps[new_pickup] + self.settle_steps
        in_goal = torch.linalg.vector_norm(object_position - goal_position, dim=-1) < self.success_threshold
        self.steps.copy_(steps)
        self.success |= in_goal & self.has_playback_started()
        events = {
            "picked_up": self.contacts.picked_up,
            "arrived": self.success,
            "dropped": self.contacts.dropped,
        }
        for name, happened in events.items():
            values = self.event_steps[name]
            first = happened & (values < 0)
            values[first] = steps[first]

    def result(self, env_id):
        """Small JSON-ready outcome, independent of whether the clock finished."""
        result = {"success": bool(self.success[env_id].item())}
        for name, values in self.event_steps.items():
            step = int(values[env_id].item())
            result[name] = step >= 0
            result[f"{name}_seconds"] = step * self.step_dt if step >= 0 else None
        start = int(self.start_step[env_id].item())
        result["playback_start_seconds"] = start * self.step_dt if start >= 0 else None
        return result
