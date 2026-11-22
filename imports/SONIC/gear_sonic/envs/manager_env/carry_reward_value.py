"""Read Isaac Lab carry state without reference trajectory observations."""

import numpy as np
import torch

from gear_sonic.utils.carry_reward_value import (
    ACTION_FIELDS, OBSERVATION_FIELDS, PROPRIO_FIELDS, PROPRIO_HISTORY, CarryObservation,
)
from gear_sonic.utils.reference_free_plan import CarryPlannerConfig, sample_carry_plan, table_outward_normal
from gear_sonic.utils.reference_free_task import OfflineCarryTask


class IsaacCarryObservation:
    def __init__(self, wrapper, body_names, task=None):
        self.env, self.command = wrapper.env, wrapper.motion_command
        self.robot = self.env.scene["robot"]
        self.joint_action = self.env.action_manager.get_term("joint_pos")
        self.joint_ids = self.joint_action._joint_ids
        self.body_ids = self.robot.find_bodies(body_names, preserve_order=True)[0]
        self.table_size_cpu = list(wrapper.config.table_size)
        self.table_size = torch.tensor(self.table_size_cpu, device=self.env.device)
        self.layout = {
            "observation_fields": OBSERVATION_FIELDS,
            "proprio_fields": PROPRIO_FIELDS,
            "proprio_history": PROPRIO_HISTORY,
            "action_fields": ACTION_FIELDS,
            "joint_names": tuple(self.joint_action._joint_names),
            "default_joint_pos": self.robot.data.default_joint_pos[0, self.joint_ids].tolist(),
            "default_joint_vel": self.robot.data.default_joint_vel[0, self.joint_ids].tolist(),
            "body_names": tuple(body_names),
            "hand_frame_links": tuple(
                name.rsplit("/", 1)[-1] for name in self.env.scene["object_to_hand_frame_transformer"].body_names
            ),
            "contact_links": tuple(wrapper.config.contact_sensor_finger_links),
            "table_edge": wrapper.config.table_edge,
        }
        self.pack = CarryObservation(self.env.num_envs, self.env.device, self.layout["table_edge"])
        self.last_target = self.robot.data.default_joint_pos[:, self.joint_ids].clone()
        self.reset_mask = torch.ones(self.env.num_envs, dtype=torch.bool, device=self.env.device)
        self._observation = None
        self.task = task
        self.sample_plans = task is None
        if self.sample_plans:
            self.planner = CarryPlannerConfig()
            self.rng = np.random.default_rng(torch.initial_seed())
            self.task = OfflineCarryTask(
                self.env.num_envs, self.env.device, self.env.step_dt, self.planner.pickup_settle_s,
                0.1,
                wrapper.config.lift_contact_force_threshold,
            )
            self.goals = torch.zeros(self.env.num_envs, 2, 7, device=self.env.device)

    def reset(self):
        self.reset_mask.fill_(True)
        self._observation = None

    def finish_step(self, dones):
        targets = self.joint_action.processed_actions
        self.last_target.copy_(targets)
        self.reset_mask.copy_(dones)
        self._observation = None
        return targets

    def _reset_plans(self, ids, robot_quat, obj, table):
        scene = torch.cat((robot_quat, obj.root_pos_w, obj.root_quat_w, table.root_quat_w), dim=-1)
        plans = []
        for row in scene[ids].cpu().numpy():
            w, x, y, z = row[:4]
            yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            normal = table_outward_normal(row[11:15], self.table_size_cpu, [0.0, 1.0])
            plans.append(sample_carry_plan(row[4:7], row[7:11], yaw, normal, self.rng, self.planner))
        self.task.reset(ids, plans)
        goals = np.stack([
            [np.r_[p.carry_position, p.carry_quaternion], np.r_[p.final_position, p.final_quaternion]]
            for p in plans
        ])
        self.goals[ids] = torch.as_tensor(goals, device=self.env.device)

    def observe(self):
        """Pack each state once so value estimation and the next action share the same history."""
        if self._observation is None:
            self._observation = self._pack_observation()
        return self._observation

    def _pack_observation(self):
        scene = self.env.scene
        robot, obj, table = self.robot.data, scene["object"].data, scene["table"].data
        hand = scene["object_to_hand_frame_transformer"].data
        forces = scene["object_to_hand_contact_sensor"].data.force_matrix_w[:, 0]
        object_table_force = scene["object_to_table_contact_sensor"].data.force_matrix_w.norm(dim=-1).sum((1, 2))
        robot_table_force = scene["table_to_robot_contact_sensor"].data.force_matrix_w.norm(dim=-1).sum((1, 2))
        if self.sample_plans:
            reset_ids = self.reset_mask.nonzero(as_tuple=True)[0]
            if len(reset_ids):
                self._reset_plans(reset_ids, robot.body_quat_w[:, self.body_ids[0]], obj, table)
            self.task.update(
                self.env.episode_length_buf,
                forces.norm(dim=-1).sum(-1).masked_fill(self.reset_mask, 0),
                object_table_force, obj.root_pos_w, self.goals[:, 1, :3],
            )
            goals = [(goal[:, :3], goal[:, 3:]) for goal in self.goals.unbind(1)]
        else:
            goals = (self.command.get_carry_target_pose(), self.command.get_release_target_pose())

        default_target = robot.default_joint_pos[:, self.joint_ids]
        return self.pack(
            reset=self.reset_mask,
            joint_pos=(robot.joint_pos - robot.default_joint_pos)[:, self.joint_ids],
            joint_vel=(robot.joint_vel - robot.default_joint_vel)[:, self.joint_ids],
            last_target=torch.where(self.reset_mask[:, None], default_target, self.last_target),
            root_pose=(robot.root_pos_w, robot.root_quat_w),
            root_velocity=(robot.root_lin_vel_w, robot.root_ang_vel_w),
            link_poses=(robot.body_pos_w[:, self.body_ids], robot.body_quat_w[:, self.body_ids]),
            hand_pose=(hand.target_pos_w.mean(1), hand.target_quat_w[:, 0]),
            object_pose=(obj.root_pos_w, obj.root_quat_w),
            object_velocity=(obj.root_lin_vel_w, obj.root_ang_vel_w),
            bps=self.command.object_bps,
            table_pose=(table.root_pos_w, table.root_quat_w),
            table_size=self.table_size.expand(self.env.num_envs, -1),
            goals=goals,
            hand_forces=forces,
            table_contacts=torch.stack((object_table_force > 0.01, robot_table_force > 0.01), dim=-1),
            task=self.task,
            remaining=(self.env.max_episode_length - self.env.episode_length_buf) * self.env.step_dt,
        )
