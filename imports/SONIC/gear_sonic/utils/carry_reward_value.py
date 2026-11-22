"""Carry observations and the auxiliary reward and value networks."""

import torch
from torch import nn

from gear_sonic.trl.utils.kornia_transform import quaternion_to_rotation_matrix


PROPRIO_FIELDS = (
    ("joint_pos_rel", 43), ("joint_vel_rel", 43), ("projected_gravity", 3),
    ("base_ang_vel", 3), ("base_lin_vel", 3), ("last_joint_target", 43),
)
PROPRIO_HISTORY = 5
PROPRIO_DIM = sum(size for _, size in PROPRIO_FIELDS)
OBSERVATION_FIELDS = (
    ("proprio_history", PROPRIO_HISTORY * PROPRIO_DIM), ("body_pos", 42), ("body_ori", 84),
    ("object_pos_root", 3), ("object_pose_pelvis", 9), ("object_pose_hand", 9), ("object_bps", 10),
    ("object_lin_vel", 3), ("object_ang_vel", 3), ("table_pose", 9), ("table_edge_line", 12),
    ("table_size", 3), ("carry_goal", 18), ("release_goal", 18), ("hand_forces", 24),
    ("hand_object_contact", 1), ("object_table_contact", 1), ("robot_table_contact", 1),
    ("sparse_command", 2), ("base_goal_xy", 2), ("picked_up", 1), ("plan_started", 1),
    ("dropped", 1), ("success", 1), ("plan_time", 1), ("remaining_time", 1),
)
ACTION_FIELDS = (("joint_target", 43),)
OBSERVATION_DIM = sum(size for _, size in OBSERVATION_FIELDS)
REWARD_INPUT_DIM = OBSERVATION_DIM + sum(size for _, size in ACTION_FIELDS)

TABLE_EDGES = {
    "-Y": ((0.0, -0.5, 0.5), (1.0, 0.0, 0.0)),
    "+X": ((0.5, 0.0, 0.5), (0.0, 1.0, 0.0)),
    "+Y": ((0.0, 0.5, 0.5), (-1.0, 0.0, 0.0)),
    "-X": ((-0.5, 0.0, 0.5), (0.0, -1.0, 0.0)),
}


class CarryRewardValue(nn.Module):
    """Predict reward from state and action, and value from state alone."""

    def __init__(self):
        super().__init__()
        self.reward = nn.Sequential(
            nn.Linear(REWARD_INPUT_DIM, 512),
            nn.SiLU(),
            nn.Linear(512, 256),
            nn.SiLU(),
            nn.Linear(256, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )
        self.value = nn.Sequential(
            nn.Linear(OBSERVATION_DIM, 512),
            nn.SiLU(),
            nn.Linear(512, 256),
            nn.SiLU(),
            nn.Linear(256, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )

    def forward(self, reward_input):
        reward = self.reward(reward_input)
        value = self.value(reward_input[..., :OBSERVATION_DIM])
        return torch.cat((reward, value), dim=-1)


def reward_input(observation, joint_target):
    return torch.cat((observation, joint_target), dim=-1)


def _rotate(rotation, vectors):
    return (rotation @ vectors.unsqueeze(-1)).squeeze(-1)


def _position(frame, position):
    origin, rotation = frame
    return _rotate(rotation.mT, position - origin)


def _orientation(frame, rotation):
    return (frame[1].mT @ rotation)[..., :2].flatten(-2)


def _pose(frame, pose):
    return torch.cat((_position(frame, pose[0]), _orientation(frame, pose[1])), dim=-1)


def _edge_line(frame, point, direction):
    delta = point - frame[0]
    closest = delta - (delta * direction).sum(-1, keepdim=True) * direction
    return torch.cat((_rotate(frame[1].mT, closest), _rotate(frame[1].mT, direction)), dim=-1)


class CarryObservation:
    """Pack batched simulator state with world-frame positions and wxyz quaternions.

    The link list starts with the pelvis. Velocities are world-frame linear and
    angular pairs. Goals are carry and release poses in that order. Each call
    advances the five-frame proprio history by one control step.
    """

    def __init__(self, num_envs, device, table_edge):
        self.history = torch.zeros(num_envs, PROPRIO_HISTORY, PROPRIO_DIM, device=device)
        self.edge_scale, self.edge_direction = torch.tensor(TABLE_EDGES[table_edge], device=device)

    def __call__(
        self, *, reset, joint_pos, joint_vel, last_target, root_pose, root_velocity,
        link_poses, hand_pose, object_pose, object_velocity, bps, table_pose, table_size,
        goals, hand_forces, table_contacts, task, remaining,
    ):
        def world_pose(pose):
            position, quaternion = pose
            return position, quaternion_to_rotation_matrix(quaternion)

        root, links, hand, obj, table = map(
            world_pose, (root_pose, link_poses, hand_pose, object_pose, table_pose),
        )
        pelvis = links[0][:, 0], links[1][:, 0]
        pelvis_inverse = pelvis[1].mT
        frame = torch.cat((
            joint_pos, joint_vel, -pelvis_inverse[..., 2],
            _rotate(pelvis_inverse, root_velocity[1]), _rotate(pelvis_inverse, root_velocity[0]),
            last_target,
        ), dim=-1)
        self.history = torch.roll(self.history, -1, dims=1)
        self.history[:, -1] = frame
        self.history[reset] = frame[reset, None]

        pelvis_for_links = pelvis[0][:, None], pelvis[1][:, None]
        edge_point = table[0] + _rotate(table[1], table_size * self.edge_scale)
        edge_direction = _rotate(table[1], self.edge_direction)
        goal_features = []
        for goal in goals:
            goal = world_pose(goal)
            goal_features.extend((_pose(pelvis, goal), _pose(hand, goal)))

        base_goal = torch.cat((task.base_goal_xy, pelvis[0][:, 2:3]), dim=-1)
        playing = task.has_playback_started()
        task_state = torch.stack((task.contacts.picked_up, playing, task.contacts.dropped, task.success), dim=-1)
        plan_time = ((task.steps - task.start_step) * task.step_dt).masked_fill(~playing, 0)
        return torch.cat((
            self.history.flatten(1),
            _position(pelvis_for_links, links[0]).flatten(1),
            _orientation(pelvis_for_links, links[1]).flatten(1),
            _position(root, obj[0]), _pose(pelvis, obj), _pose(hand, obj), bps,
            *(_rotate(pelvis_inverse, velocity) for velocity in object_velocity),
            _pose(pelvis, table), _edge_line(pelvis, edge_point, edge_direction),
            _edge_line(hand, edge_point, edge_direction), table_size,
            *goal_features,
            _rotate(pelvis_inverse[:, None], hand_forces).flatten(1),
            (hand_forces.norm(dim=-1) > 0.01).any(-1, keepdim=True), table_contacts,
            task.contacts.command(task.read(pelvis[0])), _position(pelvis, base_goal)[:, :2],
            task_state, plan_time[:, None], remaining[:, None],
        ), dim=-1)
