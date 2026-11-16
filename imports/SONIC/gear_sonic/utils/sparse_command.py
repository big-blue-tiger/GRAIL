"""Physical pickup and drop detection for carry-and-hold."""

import torch


class SparseCommandState:
    """Update contact state once per control step; observation reads are pure."""

    def __init__(self, num_envs, device, *, force_threshold=0.1, stable_steps=3):
        self.force_threshold = force_threshold
        self.stable_steps = stable_steps
        self.pickup_count = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.lost_contact_count = torch.zeros_like(self.pickup_count)
        self.picked_up = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.dropped = torch.zeros_like(self.picked_up)
        self.carrying = torch.zeros_like(self.picked_up)

    def reset(self, env_ids):
        for value in (self.pickup_count, self.lost_contact_count,
                      self.picked_up, self.dropped, self.carrying):
            value[env_ids] = 0

    def update(self, hand_force, table_force):
        contact = hand_force >= self.force_threshold
        lifted = contact & (table_force < self.force_threshold)
        self.pickup_count = torch.where(lifted, self.pickup_count + 1, 0)
        self.picked_up |= self.pickup_count >= self.stable_steps
        lost = self.picked_up & ~contact
        self.lost_contact_count = torch.where(lost, self.lost_contact_count + 1, 0)
        self.dropped |= self.lost_contact_count >= self.stable_steps
        self.carrying = self.picked_up & contact

    def command(self, x_yaw):
        return torch.where(self.carrying[:, None], x_yaw, 0.0)
