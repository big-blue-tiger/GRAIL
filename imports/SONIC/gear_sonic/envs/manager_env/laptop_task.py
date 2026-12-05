"""Contact-driven G1 laptop closing. Positions are metres and angles are radians."""
from pathlib import Path
import hashlib
import json
import math

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from isaaclab.managers import CommandTerm, CommandTermCfg, SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import matrix_from_quat, quat_apply, quat_apply_inverse, quat_inv, quat_mul, yaw_quat

from gear_sonic.envs.env_utils.joint_utils import get_body_joint_indices
from gear_sonic.utils.laptop_fingers import (
    MIN_OPEN_FINGER_TOLERANCE_RAD, OPEN_FINGER_TOLERANCE_FRACTION,
    binary_commands, discounted_return_progress, grasp_gate_frames, grasp_teacher_clock, hinge_progress_reward,
    pregrasp_alignment_reward, pregrasp_reset_limit, return_pad_alignment, single_stroke_release_clock,
    withdrawal_clock_advance,
)
from gear_sonic.utils.laptop_rewards import (
    LOADED_PAD_ORIGINS, OPEN_PAD_ORIGINS, PRESS_PAD_ORIGINS,
    closed_handoff_cost, first_stroke_brake_cost, first_stroke_speed_envelope_cost,
    handoff_nonpad_cost, lid_reopening_cost,
    manipulation_arm_speed_cost, motion_quality, pelvis_tilt_cost,
    outer_pad_pair_alignment, outer_pad_seating_score, palm_up_turn_score, pregrasp_pose_potential, reference_frame,
    reference_tracking, single_stroke_pose_score, single_stroke_tempo_cost, transfer_reference_gate,
    walk_overspeed_cost, walk_velocity_score,
    withdrawal_clearance_cost,
)
from gear_sonic.envs.manager_env.mdp.observations import table_edge_line_b


TIP_LINKS = [f"{s}_hand_{f}_link" for s in ("right", "left")
             for f in ("thumb_2", "index_1", "middle_1", "palm", "thumb_1", "index_0", "middle_0", "thumb_0")]
HINGE = {"00006": (.110, 0, .01685), "00014": (.0975, 0, .01260), "00015": (.110, 0, .01785)}
GRIP = {"00006": (-.210, -.105, .00190), "00014": (-.185, -.105, .00280),
        "00015": (-.212, -.105, .00155)}
FRONT_LATERAL_TOLERANCE_M = .10
FRONT_HEADING_TOLERANCE_DEG = 15.
CLOSE_ANGLE = math.radians(10.)
WITHDRAW_ANGLE = math.radians(12.)
MIN_LOADED_CLOSE = math.radians(20.)
CLOSE_HOLD_S = .5
WITHDRAWAL_GRACE_S = 2.0
OPEN_FINGER_TRAVEL_GRACE_S = .40
COMPLETION_SETTLE_S = .5


class ReferenceBank:
    """Pack variable-length samples once. Never create this bank during independent inference."""

    def __init__(self, directory, asset_ids, body_names, device, usd_dir, sync_transfer=False,
                 track_laptop=False, track_walking=False, single_stroke=False, track_stroke_tempo=False):
        records, offsets, limits, starts, rates, assets, bases, angles = [], [], [], [], [], [], [], []
        grasp_gates, transfer_gates, close_gates = [], [], []
        base_poses, lid_angles = [], []
        measured_lid = []
        measured_tips = []
        walk_stop_frames = []
        length = 0
        self.provenance = []
        self.geometry = {}
        stances = []
        root = Path(directory)
        manifest = root / "selected.json"
        self.manifest_sha256 = None
        expected_traces = {}
        if manifest.is_file():
            contents = manifest.read_bytes()
            self.manifest_sha256 = hashlib.sha256(contents).hexdigest()
            selected = json.loads(contents)["references"]
            usd_hashes = {k:hashlib.sha256((Path(usd_dir)/(k+".usda")).read_bytes()).hexdigest() for k in asset_ids}
            files = [root / item["path"] for item in selected]
            for file,item in zip(files,selected):
                expected_traces[file] = item.get("contact_trace_sha256")
                if (item["asset"] in usd_hashes and item.get("usd_sha256") is not None
                        and item["usd_sha256"] != usd_hashes[item["asset"]]):
                    raise ValueError(f"Training articulation differs from the tested fixture for {file}")
                if hashlib.sha256(file.read_bytes()).hexdigest() != item["sha256"]:
                    raise ValueError(f"Selected reference changed at {file}")
        else:
            files = sorted(p for p in root.rglob("reference.npz") if not p.parent.name.startswith("."))
        for file in files:
            with np.load(file, allow_pickle=False) as ref:
                asset = str(ref["asset"])
                if asset not in asset_ids:
                    continue
                names = list(ref["dof_names"])
                q = ref["dof"][:, [names.index(n) for n in body_names]]
                t = ref["timestamps"]
                if len(t) < 2 or not np.allclose(np.diff(t), 1 / ref["fps"]):
                    raise ValueError(f"Invalid timestamps in {file}")
                v = np.gradient(q, t, axis=0)
                root_xyz = ref["root_trans_offset"]
                angular = (Rotation.from_quat(ref["root_rot"][1:]) *
                           Rotation.from_quat(ref["root_rot"][:-1]).inv()).as_rotvec() / np.diff(t)[:,None]
                root_velocity = np.c_[np.gradient(root_xyz,t,axis=0),
                                      np.vstack([angular[0], (angular[1:]+angular[:-1])*.5, angular[-1]])]
                travel = ref["finger_travel"] if "finger_travel" in ref else ref["hand_closure"]
                commands = binary_commands(ref)
                stages = dict(zip(ref["stage_names"].tolist(),ref["stage_frames"].tolist()))
                grasp_gates.append(grasp_gate_frames(commands, stages))
                if single_stroke:
                    near_closed, clear = (stages[name] for name in ("near_closed_hold", "clear"))
                    if not grasp_gates[-1][1] < near_closed < clear <= grasp_gates[-1][2] < len(t)-1:
                        raise ValueError(f"Invalid single-stroke close and withdrawal stages in {file}")
                    close_gates.append(near_closed)
                if sync_transfer:
                    clear, turned, load = (stages[name] for name in ("clear", "turned", "load"))
                    if not grasp_gates[-1][2] < clear < turned < load < len(t)-1:
                        raise ValueError(f"Invalid transfer teacher stages in {file}")
                    transfer_gates.append([clear, turned, load])
                frames = np.concatenate((q,v,root_xyz,ref["root_rot"][:,[3,0,1,2]],
                                         2*commands-1,travel,root_velocity),axis=1)
                if not np.isfinite(frames).all():
                    raise ValueError(f"Nonfinite reference in {file}")
                records.append(frames)
                if track_laptop:
                    reference_angle = ref["expected_angle_rad"] if "expected_angle_rad" in ref else ref["hinge_angle_rad"]
                    base_pose = np.c_[ref["base_pos"], ref["base_quat_xyzw"][:, [3, 0, 1, 2]]]
                    if (reference_angle.shape != (len(t),) or not np.isfinite(reference_angle).all()
                            or not np.isfinite(base_pose).all()):
                        raise ValueError(f"Invalid laptop reward targets in {file}")
                    lid_angles.append(reference_angle)
                    base_poses.append(base_pose)
                offsets.append(length)
                limits.append(length+len(t)-1)
                reference_hash = hashlib.sha256(file.read_bytes()).hexdigest()
                fixture = file.with_name("contact_fixture.npz")
                report = file.with_name("contact_fixture.json")
                measured_reference = json.loads(report.read_text()).get("reference_sha256") if report.is_file() else None
                contact_hash = None
                if fixture.is_file() and measured_reference == reference_hash:
                    with np.load(fixture, allow_pickle=False) as contact:
                        starts.append(pregrasp_reset_limit(ref, commands, contact))
                        if track_stroke_tempo:
                            clock, lid = contact["timestamps"], contact["hinge_angle_rad"]
                            if (len(clock) < 2 or not np.all(np.diff(clock) > 0.)
                                    or not np.isfinite(lid).all()):
                                raise ValueError(f"Invalid measured hinge timeline in {fixture}")
                            sampled = np.interp(t, clock, lid)
                            measured_lid.append(np.column_stack((sampled, np.gradient(sampled, t))))
                            rotation = Rotation.from_quat(contact["lid_quat_xyzw"]).as_matrix()
                            relative = contact["right_distal_origins"] - contact["grasp_xyz"][:, None]
                            tips = np.einsum("tni,tij->tnj", relative, rotation).reshape(len(clock), 9)
                            if not np.isfinite(tips).all():
                                raise ValueError(f"Invalid measured grasp approach in {fixture}")
                            measured_tips.append(np.stack([np.interp(t, clock, component) for component in tips.T],
                                                          axis=1).reshape(len(t), 3, 3))
                    contact_hash = hashlib.sha256(fixture.read_bytes()).hexdigest()
                    if expected_traces.get(file) and expected_traces[file]!=contact_hash:
                        raise ValueError(f"Measured reset evidence changed after qualification at {fixture}")
                else:
                    if track_stroke_tempo:
                        raise ValueError(f"Missing hash-matched measured hinge trajectory for {file}")
                    starts.append(pregrasp_reset_limit(ref, commands))
                assets.append(asset)
                rates.append(float(ref["fps"]))
                bases.append(ref["base_pos"][0])
                angles.append(float(ref["hinge_angle_rad"][0]))
                template = json.loads(file.with_name("template.json").read_text())
                if track_walking:
                    stop = template.get("walk_approach", {}).get("stop_frame")
                    if type(stop) is not int or not 0 < stop < stages["pinch"]:
                        raise ValueError(f"Invalid walking phase in {file}")
                    walk_stop_frames.append(stop)
                with np.load(file.with_name("keyframes.npz")) as authored:
                    authored_pose = authored["qpos_xyzw"][list(ref["stage_names"]).index("pregrasp")]
                stance = np.asarray(template.get("stance_offset_xy",authored_pose[:2]-np.array(template["hinge"][:2])))
                stances.append(stance)
                geometry = dict(hinge=(np.array(template["hinge"])-template["base"]).tolist(),
                                grip=template["grip"], stance=stance.tolist(),
                                stance_alignment=template.get("stance_alignment","oblique"))
                stored = self.geometry.setdefault(asset,dict(**geometry,stations=[]))
                if any(not np.allclose(stored[k],geometry[k],atol=1e-5) for k in ("grip","hinge")):
                    raise ValueError(f"Inconsistent hinge or grasp point within selected data for {asset}")
                if stored["stance_alignment"] != geometry["stance_alignment"]:
                    raise ValueError(f"Inconsistent operating stance within selected data for {asset}")
                stored["stations"].append([float(template["base"][2]),angles[-1],*stance.tolist()])
                self.provenance.append(dict(path=str(file), sha256=reference_hash, pregrasp_reset_last_frame=starts[-1]-1,
                    contact_trace_sha256=contact_hash,
                    teacher_open_gate_frame=grasp_gates[-1][0], teacher_pinch_gate_frame=grasp_gates[-1][1],
                    teacher_withdraw_gate_frame=grasp_gates[-1][2],
                    template_sha256=hashlib.sha256(file.with_name("template.json").read_bytes()).hexdigest(),
                    keyframes_sha256=hashlib.sha256(file.with_name("keyframes.npz").read_bytes()).hexdigest(),
                    asset=asset, seed=template["seed"], version=template.get("version"),
                    human_reference=template.get("human_reference"),
                    human_reference_alternates=template.get("human_reference_alternates", []),
                    code_sha=template.get("code_sha", template.get("git_sha"))))
                if sync_transfer:
                    self.provenance[-1]["teacher_transfer_gate_frames"] = dict(clear=clear, turned=turned, load=load)
                if single_stroke:
                    self.provenance[-1]["teacher_close_gate_frame"] = near_closed
                length += len(t)
        if not all(a in assets for a in asset_ids):
            raise ValueError(f"Selected references in {directory} must cover {asset_ids}")
        self.rows = torch.as_tensor(np.concatenate(records), device=device, dtype=torch.float32)
        if track_stroke_tempo:
            self.measured_lid = torch.as_tensor(np.concatenate(measured_lid), device=device, dtype=torch.float32)
            self.measured_tips = torch.as_tensor(np.concatenate(measured_tips), device=device, dtype=torch.float32)
        if track_laptop:
            self.lid_angles = torch.as_tensor(np.concatenate(lid_angles), device=device, dtype=torch.float32)
            self.base_poses = torch.as_tensor(np.concatenate(base_poses), device=device, dtype=torch.float32)
        if track_walking:
            self.walk_stop = torch.tensor(walk_stop_frames, device=device, dtype=torch.long)
        self.grasp_gates = torch.tensor(grasp_gates, device=device, dtype=torch.long)
        self.transfer_gates = torch.tensor(transfer_gates, device=device, dtype=torch.long) if sync_transfer else None
        self.close_gate = torch.tensor(close_gates, device=device, dtype=torch.long) if single_stroke else None
        self.stance = torch.as_tensor(np.asarray(stances),device=device,dtype=torch.float32)
        self.offset, self.last, self.pinch = [torch.tensor(x, device=device) for x in (offsets, limits, starts)]
        self.rate, self.base, self.angle = [torch.as_tensor(np.asarray(x), device=device, dtype=torch.float32)
                                           for x in (rates, bases, angles)]
        self.choices = [torch.tensor([i for i, a in enumerate(assets) if a == key], device=device)
                        for key in asset_ids]


class LaptopTask(CommandTerm):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.robot = env.scene["robot"]
        self.laptop = env.scene["laptop"]
        self.table = env.scene["table"]
        self.robot_anchor_body_index = self.robot.find_bodies("pelvis")[0][0]
        self.tip_ids = self.robot.find_bodies(TIP_LINKS[:3], preserve_order=True)[0]
        feet = ["left_ankle_roll_link", "right_ankle_roll_link"]
        self.foot_ids = self.robot.find_bodies(feet, preserve_order=True)[0]
        self.foot_sensor_ids = env.scene["contact_forces"].find_bodies(feet, preserve_order=True)[0]
        self.lid = self.laptop.find_bodies("lid")[0][0]
        self.body_ids = get_body_joint_indices(self.robot)
        self.body_names = [self.robot.joint_names[i] for i in self.body_ids]
        self.hands = []
        for side in ("left", "right"):
            mapping = env.cfg.config["finger_primitive"]["primitive_action_map"][side]
            ids = self.robot.find_joints(mapping["dof_names"], preserve_order=True)[0]
            self.hands.append((ids, torch.tensor(mapping["pos_0"],device=self.device),
                               torch.tensor(mapping["pos_1"],device=self.device)))
        self.asset_ids = env.cfg.config["laptop_assets"]
        self.env_ids = torch.arange(env.num_envs, device=self.device)
        self.asset_index = self.env_ids % len(self.asset_ids)
        self.axis_y = torch.zeros((env.num_envs, 3), device=self.device)
        self.axis_y[:, 1] = 1.
        self.down_dir = torch.zeros_like(self.axis_y)
        self.down_dir[:, 2] = -1.
        self.mode = env.cfg.config["laptop_mode"]
        self.independent = env.cfg.config["laptop_independent"]
        self.single_stroke = bool(env.cfg.config.get("laptop_single_stroke", False))
        self.shape_transfer = bool(env.cfg.config.get("laptop_shape_transfer", False))
        if self.single_stroke and self.shape_transfer:
            raise ValueError("A single closing stroke cannot use return-stroke shaping")
        self.return_index_bonus = float(env.cfg.config.get("laptop_return_index_bonus", 0.))
        self.unpaired_close_penalty = float(env.cfg.config.get("laptop_unpaired_close_penalty", 0.))
        for weight in (self.return_index_bonus, self.unpaired_close_penalty):
            if not 0. <= weight < math.inf or (weight and not self.shape_transfer):
                raise ValueError("Two-finger setup rewards require transfer shaping and finite, nonnegative weights")
        self.return_turn_bonus = float(env.cfg.config.get("laptop_return_turn_bonus", 0.))
        if not 0. <= self.return_turn_bonus < math.inf or (self.return_turn_bonus and not self.shape_transfer):
            raise ValueError("A return turn bonus requires transfer shaping and a finite, nonnegative weight")
        self.return_progress_weight = float(env.cfg.config.get("laptop_return_progress_weight", 0.))
        if not 0. <= self.return_progress_weight < math.inf:
            raise ValueError("Return progress requires a finite, nonnegative reward weight")
        if self.return_progress_weight:
            self.return_progress_discount = float(env.cfg.config["laptop_return_progress_discount"])
            if not self.shape_transfer or not 0. < self.return_progress_discount <= 1.:
                raise ValueError("Return progress requires transfer shaping and a discount in (0, 1]")
            self.return_potential = torch.zeros(env.num_envs, device=self.device)
            self.previous_return_potential = torch.zeros_like(self.return_potential)
        self.return_pair_alignment_weight = float(env.cfg.config.get("laptop_return_pair_alignment_weight", 0.))
        if not 0. <= self.return_pair_alignment_weight < math.inf or (
                self.return_pair_alignment_weight and not self.return_progress_weight):
            raise ValueError("Pair alignment requires return progress shaping and a finite, nonnegative weight")
        self.return_orientation_potential_weight = float(
            env.cfg.config.get("laptop_return_orientation_potential_weight", 0.)
        )
        if not 0. <= self.return_orientation_potential_weight < math.inf or (
                self.return_orientation_potential_weight and not self.return_progress_weight):
            raise ValueError("Wrist orientation requires return progress shaping and a finite, nonnegative weight")
        self.return_seating_potential_weight = float(
            env.cfg.config.get("laptop_return_seating_potential_weight", 0.)
        )
        if not 0. <= self.return_seating_potential_weight < math.inf or (
                self.return_seating_potential_weight and not self.return_progress_weight):
            raise ValueError("Pad seating requires return progress shaping and a finite, nonnegative weight")
        self.return_approach_scale_m = env.cfg.config.get("laptop_return_approach_scale_m")
        if self.return_approach_scale_m is not None:
            self.return_approach_scale_m = float(self.return_approach_scale_m)
            if not self.shape_transfer or not 0. < self.return_approach_scale_m < math.inf:
                raise ValueError("A return approach scale requires laptop_shape_transfer and a positive distance")
        first_stroke_target_deg = env.cfg.config.get("laptop_first_stroke_target_deg")
        self.first_stroke_target_rad = None
        if first_stroke_target_deg is not None:
            first_stroke_target_deg = float(first_stroke_target_deg)
            if not self.shape_transfer or not 3. < first_stroke_target_deg < 30.:
                raise ValueError("The first stroke target requires laptop_shape_transfer and an angle in (3, 30) degrees")
            self.first_stroke_target_rad = math.radians(first_stroke_target_deg)
        self.turn_lateral_margin_m = env.cfg.config.get("laptop_turn_lateral_margin_m")
        if self.turn_lateral_margin_m is not None:
            self.turn_lateral_margin_m = float(self.turn_lateral_margin_m)
            if not self.shape_transfer or not 0. < self.turn_lateral_margin_m < math.inf:
                raise ValueError("The turn lateral margin requires laptop_shape_transfer and a positive distance")
        self.sync_teacher = not self.independent and bool(env.cfg.config.get("laptop_sync_grasp_teacher", False))
        self.sync_transfer_teacher = self.sync_teacher and bool(env.cfg.config.get("laptop_sync_transfer_teacher", False))
        self.zero_teacher_hold_velocity = bool(env.cfg.config.get("laptop_zero_teacher_hold_velocity", False))
        turn_in_reach = bool(env.cfg.config.get("laptop_sync_teacher_turn_in_reach", False))
        if turn_in_reach and not self.independent and not self.sync_transfer_teacher:
            raise ValueError("Teacher turn reach gating requires laptop_sync_transfer_teacher")
        self.sync_teacher_turn_in_reach = self.sync_transfer_teacher and turn_in_reach
        sync_release = bool(env.cfg.config.get("laptop_sync_teacher_release", False))
        if sync_release and not self.independent and not self.sync_transfer_teacher:
            raise ValueError("Teacher release synchronization requires laptop_sync_transfer_teacher")
        self.sync_teacher_release = self.sync_transfer_teacher and sync_release
        if self.sync_transfer_teacher and not self.shape_transfer:
            raise ValueError("Transfer teacher synchronization requires laptop_shape_transfer")
        self.reference_rewards = not self.independent and bool(env.cfg.config.get("laptop_reference_rewards", False))
        if self.reference_rewards and not self.sync_teacher_turn_in_reach:
            raise ValueError("Reference rewards require a contact-synchronized near-lid transfer clock")
        self.walk_gait_rewards = (self.reference_rewards and self.mode == "walk_close"
                                  and bool(env.cfg.config.get("laptop_walk_gait_rewards", False)))
        self.walk_overspeed_weight = float(env.cfg.config.get("laptop_walk_overspeed_weight", 0.))
        if not self.independent and (not 0. <= self.walk_overspeed_weight < math.inf or (
                self.walk_overspeed_weight and not self.walk_gait_rewards)):
            raise ValueError("The pace penalty requires reference walking rewards and a finite, nonnegative weight")
        self.handoff_nonpad_penalty = float(env.cfg.config.get("laptop_handoff_nonpad_penalty", 0.))
        if not self.independent and (not 0. <= self.handoff_nonpad_penalty < math.inf or (
                self.handoff_nonpad_penalty and not self.reference_rewards)):
            raise ValueError("Handoff contact penalty requires reference rewards and a finite, nonnegative weight")
        self.first_stroke_brake_penalty = float(env.cfg.config.get("laptop_first_stroke_brake_penalty", 0.))
        if not self.independent and (not 0. <= self.first_stroke_brake_penalty < math.inf or (
                self.first_stroke_brake_penalty and not self.reference_rewards)):
            raise ValueError("First-stroke braking requires reference rewards and a finite, nonnegative weight")
        self.first_stroke_envelope_weight = float(env.cfg.config.get("laptop_first_stroke_envelope_weight", 0.))
        if not self.independent and (not 0. <= self.first_stroke_envelope_weight < math.inf or (
                self.first_stroke_envelope_weight and not self.reference_rewards)):
            raise ValueError("The first-stroke speed envelope requires reference rewards and a finite, nonnegative weight")
        self.lid_reopening_weight = float(env.cfg.config.get("laptop_lid_reopening_weight", 0.))
        if not self.independent and (not 0. <= self.lid_reopening_weight < math.inf or (
                self.lid_reopening_weight and (
                    self.first_stroke_target_rad is None or not self.reference_rewards))):
            raise ValueError("The reopening penalty requires reference rewards and a withdrawal target")
        self.transfer_clearance_weight = float(env.cfg.config.get("laptop_transfer_clearance_weight", 0.))
        if not self.independent and (not 0. <= self.transfer_clearance_weight < math.inf or (
                self.transfer_clearance_weight and not self.reference_rewards)):
            raise ValueError("The clearance penalty requires reference rewards and a finite, nonnegative weight")
        self.manipulation_tilt_penalty = float(env.cfg.config.get("laptop_manipulation_tilt_penalty", 0.))
        if not 0. <= self.manipulation_tilt_penalty < math.inf:
            raise ValueError("The manipulation tilt penalty must be finite and nonnegative")
        self.pose_completion_reward = bool(env.cfg.config.get("laptop_pose_completion_reward", False))
        if self.pose_completion_reward and (not self.single_stroke or self.reference_rewards):
            raise ValueError("Pose and completion rewards require the single-stroke task")
        self.manipulation_arm_speed_weight = float(env.cfg.config.get("laptop_manipulation_arm_speed_weight", 0.))
        if (not 0. <= self.manipulation_arm_speed_weight < math.inf
                or (self.manipulation_arm_speed_weight and not self.single_stroke)):
            raise ValueError("The arm speed penalty requires single-stroke closing and a finite, nonnegative weight")
        if self.reference_rewards or self.manipulation_arm_speed_weight:
            self.right_arm_indices = [i for i, name in enumerate(self.body_names)
                                      if name.startswith(("right_shoulder", "right_elbow", "right_wrist"))]
        if self.manipulation_arm_speed_weight:
            self.manipulation_arm_joint_ids = self.body_ids[self.right_arm_indices]
        self.walk_tilt_penalty = float(env.cfg.config.get("laptop_walk_tilt_penalty", 0.))
        if not 0. <= self.walk_tilt_penalty < math.inf or (self.walk_tilt_penalty and self.mode != "walk_close"):
            raise ValueError("The walk tilt penalty requires walk-close and a finite, nonnegative weight")
        self.closed_handoff_weight = float(env.cfg.config.get("laptop_closed_handoff_weight", .4))
        if not 0. <= self.closed_handoff_weight < math.inf:
            raise ValueError("The closed handoff weight must be finite and nonnegative")
        self.bank = None if self.independent else ReferenceBank(
            env.cfg.config["reference_directory"], self.asset_ids, self.body_names, self.device,
            env.cfg.config["laptop_usd_dir"], sync_transfer=self.sync_transfer_teacher,
            track_laptop=self.reference_rewards, track_walking=self.walk_gait_rewards,
            single_stroke=self.single_stroke, track_stroke_tempo=self.pose_completion_reward)
        geometry = self.bank.geometry if self.bank is not None else env.cfg.config.get("laptop_geometry")
        if geometry is None:
            geometry = {k: dict(hinge=HINGE[k], grip=GRIP[k], stance=[-.405, .035]) for k in self.asset_ids}
        self.geometry = geometry
        self.hinge, self.grip, self.stance_offset = [
            torch.as_tensor([geometry[k][f] for k in self.asset_ids],
                            dtype=torch.float32, device=self.device)[self.asset_index]
            for f in ("hinge", "grip", "stance")]
        self.use_teacher = self.bank is not None
        self.front_stance = any(geometry[key].get("stance_alignment")=="front" for key in self.asset_ids)
        if self.front_stance:
            self.require_front = torch.as_tensor(
                [geometry[key].get("stance_alignment")=="front" for key in self.asset_ids],
                device=self.device)[self.asset_index]
            self.axis_x = torch.zeros_like(self.axis_y)
            self.axis_x[:, 0] = 1.
        self.sample = torch.zeros_like(self.env_ids)
        self.start_frame = torch.zeros_like(self.env_ids)
        self.reset_step = torch.zeros_like(self.env_ids)
        self.start_base = torch.zeros_like(self.grip)
        self.start_angle = torch.zeros(env.num_envs, device=self.device)
        self.late_pregrasp_reset_fraction = float(env.cfg.config.get("laptop_late_pregrasp_reset_fraction", 0.))
        if not 0. <= self.late_pregrasp_reset_fraction <= .5:
            raise ValueError("The late pregrasp reset fraction must be between 0 and 0.5")
        self.best_angle = torch.zeros_like(self.start_angle)
        self.held = torch.zeros_like(self.env_ids)
        self.ever_grasped = torch.zeros_like(self.held, dtype=torch.bool)
        self.shape_pregrasp = bool(env.cfg.config.get("laptop_shape_pregrasp", False))
        self.guard_pregrasp_opening = bool(env.cfg.config.get("laptop_guard_pregrasp_opening", False))
        self.pregrasp_progress_weight = (
            0. if self.independent else float(env.cfg.config.get("laptop_pregrasp_progress_weight", 0.))
        )
        if not 0. <= self.pregrasp_progress_weight < math.inf:
            raise ValueError("The pregrasp progress weight must be finite and nonnegative")
        if self.pregrasp_progress_weight:
            self.pregrasp_progress_discount = float(env.cfg.config["laptop_return_progress_discount"])
            if not self.shape_pregrasp or not 0. < self.pregrasp_progress_discount <= 1.:
                raise ValueError("Pregrasp progress requires pad alignment and a discount in (0, 1]")
            self.pregrasp_potential = torch.zeros_like(self.start_angle)
            self.previous_pregrasp_potential = torch.zeros_like(self.start_angle)
            self.pregrasp_history = torch.zeros_like(self.ever_grasped)
        if self.sync_teacher:
            self.teacher_delay = torch.zeros_like(self.start_angle)
            self.teacher_advance = torch.zeros_like(self.start_angle)
            self.teacher_horizon = torch.zeros_like(self.env_ids)
            self.teacher_saw_alignment = torch.zeros_like(self.ever_grasped)
        if self.sync_transfer_teacher:
            self.teacher_saw_turn = torch.zeros_like(self.ever_grasped)
        if self.shape_pregrasp or self.sync_teacher:
            # Distal-link origins relative to the rim point in the lid frame, in
            # thumb/index/middle order. Measured with the open and loaded G1 hand.
            self.open_origins = self.grip.new_tensor(OPEN_PAD_ORIGINS)
            self.loaded_origins = self.grip.new_tensor(LOADED_PAD_ORIGINS)
            self.ready_to_close = torch.zeros_like(self.ever_grasped)
        if self.shape_transfer:
            # Index/middle origins at first measured outer-face loading, in
            # the same lid frame used for the first pinch. Thirty fixture
            # trials put each component within 6 mm of these values.
            self.press_origins = self.grip.new_tensor(PRESS_PAD_ORIGINS)
            self.may_withdraw = torch.zeros_like(self.ever_grasped)
        if self.reference_rewards:
            self.previous_joint = self.grip.new_zeros((self.num_envs, len(self.body_ids)))
            self.previous_distance = torch.zeros_like(self.grip)
            self.reward_history_valid = torch.zeros_like(self.ever_grasped)
        self.clear_steps = torch.zeros_like(self.held)
        self.released = torch.zeros_like(self.ever_grasped)
        self.second_press = torch.zeros_like(self.ever_grasped)
        if self.return_index_bonus:
            self.index_pad_seated = torch.zeros_like(self.ever_grasped)
        if self.return_turn_bonus:
            self.turned_in_reach = torch.zeros_like(self.ever_grasped)
        self.finished_under_load = torch.zeros_like(self.ever_grasped)
        if self.single_stroke:
            self.loaded_close_progress = torch.zeros_like(self.start_angle)
            self.may_withdraw = torch.zeros_like(self.ever_grasped)
            self.ever_held_closed = torch.zeros_like(self.ever_grasped)
        if self.pose_completion_reward:
            self.completion_steps = torch.zeros_like(self.held)
            self.completion_awarded = torch.zeros_like(self.ever_grasped)
            self.pose_grasp_delay = torch.zeros_like(self.start_angle)
            self.opened_after_withdrawal = torch.zeros_like(self.ever_grasped)
            self.previous_right_closed = torch.zeros_like(self.ever_grasped)
            self.air_open_started = torch.zeros_like(self.ever_grasped)
            hand_shape = (self.num_envs, len(self.hands[1][0]))
            self.right_open_target_rad = self.start_angle.new_zeros(hand_shape)
            self.right_open_tolerance_rad = self.start_angle.new_zeros(hand_shape)
        self.gripping_palm_normal = torch.zeros_like(self.axis_y)
        self.recontact_angle = torch.zeros_like(self.start_angle)
        self.pair_progress = torch.zeros_like(self.start_angle)
        self.wrist_id = self.robot.find_bodies("right_wrist_yaw_link")[0][0]
        self.used_left = torch.zeros_like(self.ever_grasped)
        self.near = torch.zeros_like(self.ever_grasped)
        self.step_id = -1
        self.metrics = {k: torch.zeros_like(self.start_angle) for k in
                        ("approached","pinched","withdrawn","two_finger_return","closed")}
        if self.single_stroke:
            self.metrics["opened_after_withdrawal"] = torch.zeros_like(self.start_angle)
        if self.late_pregrasp_reset_fraction and self.bank is not None and self.mode == "walk_close":
            self.metrics["late_pregrasp_reset"] = torch.zeros_like(self.start_angle)
        if self.return_turn_bonus:
            self.metrics["turned_in_reach"] = torch.zeros_like(self.start_angle)
        if self.return_index_bonus:
            self.metrics["index_pad_seated"] = torch.zeros_like(self.start_angle)
        if self.sync_teacher:
            self.metrics["teacher_pregrasp_delay_s"] = torch.zeros_like(self.start_angle)

    @property
    def command(self):
        return self.laptop.data.joint_pos

    @property
    def robot_anchor_quat_w(self):
        return self.robot.data.body_quat_w[:, self.robot_anchor_body_index]

    @property
    def grasp_w(self):
        return self.laptop.data.body_pos_w[:, self.lid] + quat_apply(
            self.laptop.data.body_quat_w[:, self.lid], self.grip)

    def reset_laptop_scene(self, base, angle, ids):
        local = self._env.scene.env_origins[ids]
        table = self.table.data.default_root_state[ids].clone()
        table[:, :3] = local + table.new_tensor([.14, 0., -.02])
        table[:, 2] += base[:, 2]
        if self.mode == "walk_close":
            table[:, 7:] = 0.
            self.table.write_root_state_to_sim(table, env_ids=ids)
        else:
            self.table.write_root_link_pose_to_sim(table[:, :7], env_ids=ids)

        state = self.laptop.data.default_root_state[ids].clone()
        state[:, :3] = base + local
        state[:, 2] += .001
        self.laptop.write_root_state_to_sim(state, env_ids=ids)
        self.laptop.write_joint_state_to_sim(angle[:, None], torch.zeros_like(angle[:, None]), env_ids=ids)
        self.start_base[ids] = state[:, :3]
        self.best_angle[ids] = self.start_angle[ids] = angle

    def _resample_command(self, env_ids):
        ids = self.env_ids[env_ids]
        n = len(ids)
        self.reset_step[ids] = self._env.common_step_counter
        if self.shape_pregrasp or self.sync_teacher:
            self.ready_to_close[ids] = False
        if self.shape_transfer or self.single_stroke:
            self.may_withdraw[ids] = False
        if self.sync_transfer_teacher:
            self.teacher_saw_turn[ids] = False
        if self.sync_teacher:
            self.teacher_advance[ids] = 0.
        local = self._env.scene.env_origins[ids]
        root = self.robot.data.default_root_state[ids].clone()
        joints = self.robot.data.default_joint_pos[ids].clone()
        speeds = torch.zeros_like(joints)
        travel = torch.zeros((n,2),device=self.device)
        if self.bank is not None:
            bank = self.bank
            for i, choices in enumerate(bank.choices):
                selected = ids[self.asset_index[ids] == i]
                self.sample[selected] = choices[torch.randint(len(choices), (len(selected),), device=self.device)]
            s = self.sample[ids]
            frame = torch.zeros_like(ids)
            if self.mode == "walk_close":
                frame = (torch.rand(n, device=self.device)*bank.pinch[s]).long()
                reset_draw = torch.rand(n, device=self.device)
                if self.late_pregrasp_reset_fraction:
                    # Preserve half the resets at the sector start. Use the
                    # final 0.4 s of the open-hand approach for the added states.
                    late = (reset_draw >= .5) & (reset_draw < .5 + self.late_pregrasp_reset_fraction)
                    last_open = bank.grasp_gates[s, 0]
                    end = torch.minimum(last_open + 1, bank.pinch[s])
                    start = (end - (.4 * bank.rate[s]).round().long().clamp_min(1)).clamp_min(0)
                    late_frame = start + (torch.rand(n, device=self.device) * (end - start)).long()
                    frame = torch.where(late, late_frame, frame)
                    self.metrics["late_pregrasp_reset"][ids] = late.float()
                frame[reset_draw < .5] = 0
            self.start_frame[ids] = frame
            if self.sync_teacher and (self.use_teacher or self.reference_rewards):
                gates = bank.grasp_gates[s]
                self.teacher_saw_alignment[ids] = frame>gates[:,0]
                self.teacher_delay[ids], self.teacher_horizon[ids] = grasp_teacher_clock(
                    frame.float(), torch.zeros_like(frame,dtype=torch.float32), gates, bank.last[s]-bank.offset[s],
                    self.teacher_saw_alignment[ids], torch.zeros_like(frame,dtype=torch.bool))
            self.stance_offset[ids] = bank.stance[s]
            row = bank.rows[bank.offset[s]+frame]
            joints[:, self.body_ids] = row[:, :29]
            if self.mode == "walk_close":
                speeds[:, self.body_ids] = row[:,29:58]
                root[:,7:13] = row[:,69:75]
            root[:, :7] = row[:, 58:65]
            travel = row[:,67:69]
            base, angle = bank.base[s].clone(), bank.angle[s]
        else:
            base = torch.zeros((n, 3), device=self.device)
            base[:, 2] = .75
            angle = torch.full((n,), math.radians(75.), device=self.device)
            if self.mode == "close_only":
                # The model bundle includes a single independent precontact reset pose.
                pose = self._env.cfg.config["pregrasp_pose"]
                fixture = self._env.cfg.config.get("laptop_fixture_start")
                if fixture is not None:
                    base[:] = base.new_tensor(fixture["base"])
                    angle.fill_(fixture["angle_rad"])
                root[:, :7] = root.new_tensor(pose["root_wxyz"])
                joints[:, self.body_ids] = joints.new_tensor([pose["body_rad"][k] for k in self.body_names])
                travel[:] = root.new_tensor(pose.get("finger_travel", [0.,0.]))
            else:
                cases = self._env.cfg.config.get("laptop_evaluation_cases")
                values = (torch.rand((n, 7), device=self.device) if cases is None else
                          torch.as_tensor(cases, device=self.device, dtype=root.dtype)[ids])
                base[:, :2] = (values[:, :2]-.5)*.1
                base[:, 2] = .7+.1*values[:, 2]
                angle = torch.deg2rad(60.+30.*values[:, 3])
                # Scene-only calibration: each row holds tabletop height,
                # opening angle and the corresponding feasible station XY.
                for i,key in enumerate(self.asset_ids):
                    table = self.geometry[key].get("stations", [])
                    if not table:
                        continue
                    mask = self.asset_index[ids] == i
                    data = base.new_tensor(table)
                    cost = ((base[mask,2:3]-data[:,0])/.10).square()
                    cost += ((angle[mask,None]-data[:,1])/math.radians(30)).square()
                    self.stance_offset[ids[mask]] = data[cost.argmin(1),2:4]
                distance = (1.+3.*values[:, 4]).sqrt()
                bearing = (2.*values[:, 5]-1.)*math.radians(75.)
                yaw = bearing+(2.*values[:, 6]-1.)*math.radians(6.)
                root[:, :2] = base[:, :2]+self.hinge[ids, :2]+self.stance_offset[ids]
                root[:, :2] -= distance[:, None]*torch.stack([bearing.cos(), bearing.sin()], 1)
                root[:, 3:7] = torch.stack([torch.cos(yaw/2), 0*yaw, 0*yaw, torch.sin(yaw/2)], -1)
        root[:, :3] += local
        root[:, 2] += .001
        term = self._env.action_manager.get_term("joint_pos")
        for j,(finger_ids,opening,closing) in enumerate(self.hands):
            target = torch.lerp(opening,closing,travel[:,j:j+1])
            scale = term._scale[ids][:, finger_ids]
            offset = term._offset[ids][:, finger_ids]
            joints[:, finger_ids] = target * scale + offset
            if j == 1 and self.single_stroke:
                self.right_open_target_rad[ids] = opening * scale + offset
                travel_rad = ((closing - opening) * scale).abs()
                self.right_open_tolerance_rad[ids] = (OPEN_FINGER_TOLERANCE_FRACTION * travel_rad).clamp_min(
                    MIN_OPEN_FINGER_TOLERANCE_RAD)
        self.robot.write_root_state_to_sim(root, env_ids=ids)
        self.robot.write_joint_state_to_sim(joints, speeds, env_ids=ids)
        self.reset_laptop_scene(base, angle, ids)
        self.held[ids] = 0
        if self.reference_rewards:
            self.reward_history_valid[ids] = False
        if self.pregrasp_progress_weight:
            self.pregrasp_history[ids] = False
        self.clear_steps[ids] = 0
        self.released[ids] = self.second_press[ids] = False
        if self.return_index_bonus:
            self.index_pad_seated[ids] = False
        if self.return_turn_bonus:
            self.turned_in_reach[ids] = False
        if self.return_progress_weight:
            self.return_potential[ids] = self.previous_return_potential[ids] = 0.
        self.finished_under_load[ids] = False
        if self.single_stroke:
            self.loaded_close_progress[ids] = 0.
            self.ever_held_closed[ids] = False
            self.opened_after_withdrawal[ids] = False
            self.previous_right_closed[ids] = self.air_open_started[ids] = False
        if self.pose_completion_reward:
            self.completion_steps[ids] = 0
            self.completion_awarded[ids] = False
            self.pose_grasp_delay[ids] = 0.
        self.gripping_palm_normal[ids] = 0.
        self.recontact_angle[ids] = 0.
        self.pair_progress[ids] = 0.
        self.ever_grasped[ids] = self.used_left[ids] = self.near[ids] = False

    def teacher_features(self):
        if not self.use_teacher:
            return self.start_angle.new_zeros((self.num_envs, 642))
        b, s = self.bank, self.sample
        # The initial timeout can be staggered across workers. The teacher's
        # physical clock always begins at the actual reset pose.
        elapsed = self._env.common_step_counter - self.reset_step
        time = elapsed[:, None]*self._env.step_dt + .1*torch.arange(10, device=self.device)
        frames = time*b.rate[s, None]
        if self.sync_teacher:
            frames = frames+self.teacher_advance[:,None]-self.teacher_delay[:,None]
        relative = self.start_frame[:, None]+torch.round(frames).long()
        if self.sync_teacher:
            relative = torch.minimum(relative,self.teacher_horizon[:,None])
        idx = b.offset[s, None] + relative
        row = b.rows[torch.minimum(idx, b.last[s, None])]
        heading = yaw_quat(self.robot.data.body_quat_w[:, self.robot_anchor_body_index])
        rel = quat_mul(quat_inv(heading)[:, None].expand(-1,10,-1), row[:, :, 61:65])
        ori = matrix_from_quat(rel)[..., :2].reshape(self.num_envs,10,6)
        # SONIC TrackingCommand concatenates all future positions, then all
        # velocities, before reshaping the flat command into ten 58-D blocks.
        velocity = row[:, :, 29:58]
        if self.sync_teacher and self.zero_teacher_hold_velocity:
            # Repeating a hold pose calls for a stationary target, even if
            # the original demonstration was moving through that frame.
            held = relative == self.teacher_horizon[:, None]
            velocity = velocity.masked_fill(held[..., None], 0.)
        cmd = torch.cat([row[:, :, :29].flatten(1), velocity.flatten(1)], 1).reshape(-1,10,58)
        return torch.cat([torch.cat([cmd, ori], -1).flatten(1), row[:, 0, 65:67]], -1)

    def measure(self):
        step = self._env.common_step_counter
        if self.step_id == step:
            return
        self.step_id = step
        r, l = self.robot.data, self.laptop.data
        q = l.joint_pos[:, 0]
        if self.front_stance:
            root_in_base = quat_apply_inverse(l.root_quat_w,r.root_pos_w-l.root_pos_w)
            forward_in_base = quat_apply_inverse(l.root_quat_w,quat_apply(r.root_quat_w,self.axis_x))
            self.front_lateral_error = root_in_base[:,1].abs()
            self.front_heading_error = torch.atan2(forward_in_base[:,1],forward_in_base[:,0]).abs()
            self.front_aligned = ~self.require_front | (
                (root_in_base[:,0]<0.) & (self.front_lateral_error<=FRONT_LATERAL_TOLERANCE_M)
                & (self.front_heading_error<=math.radians(FRONT_HEADING_TOLERANCE_DEG)))
        forces = self._env.scene["lid_contacts"].data.force_matrix_w[:, 0]
        mags = torch.linalg.vector_norm(forces, dim=-1)
        opposed = (forces[:, :1]*forces[:, 1:3]).sum(-1) < -.2*mags[:, :1]*mags[:, 1:3]
        lid_rotation = matrix_from_quat(l.body_quat_w[:, self.lid])
        lid_normal = lid_rotation[:, :, 2]
        normal_force = (forces[:, :3]*lid_normal[:,None]).sum(-1)
        # Force on the lid points outwards for the thumb on the screen side,
        # inwards for the index/middle fingers on its outer face.
        opposite_faces = ((normal_force[:, :1]>.5*mags[:, :1]) &
                          (normal_force[:, 1:3]<-.5*mags[:, 1:3]))
        from_grip = r.body_pos_w[:, self.tip_ids]-self.grasp_w[:, None]
        self.distance = torch.linalg.vector_norm(from_grip, dim=-1)
        command = getattr(self._env, "_finger_primitive_actions_raw", None)
        closing = command[:, 1] >= 0 if command is not None else torch.zeros_like(self.ever_grasped)
        if self.shape_pregrasp or self.shape_transfer or (self.sync_teacher and self.use_teacher):
            origins = torch.bmm(from_grip, lid_rotation)
        if self.shape_transfer:
            self.right_hand_open = ~closing
            pad_error = origins[:, 1:]-self.press_origins
            self.press_setup_error = pad_error.norm(dim=-1).amax(1)
            if self.turn_lateral_margin_m is not None:
                self.turn_lateral_error_m = pad_error[:, :, 1].abs().amax(1)
        if self.shape_pregrasp or (self.sync_teacher and (self.use_teacher or self.reference_rewards)):
            self.open_setup_error = (origins-self.open_origins).norm(dim=-1).amax(1)
            loaded_error = (origins-self.loaded_origins).norm(dim=-1).amax(1)
            self.ready_to_close &= torch.minimum(self.open_setup_error, loaded_error) < .075
            self.ready_to_close |= (self.open_setup_error < .025) & ~closing
            # The student can respond to the open-hand alignment on its next step.
            self.alignment_reward = pregrasp_alignment_reward(
                self.open_setup_error,loaded_error,closing,self.ready_to_close)
        pinch = ((mags[:, :1]>.12) & (mags[:, 1:3]>.12) & opposed & opposite_faces &
                 (self.distance[:, :1]<.07) & (self.distance[:, 1:]<.07)).any(1)
        self.two_face_contact = pinch
        if self.front_stance:
            pinch = pinch & (self.ever_grasped | self.front_aligned)
        angle_tolerance = math.radians(3.)
        self.premature_opening = torch.zeros_like(self.ever_grasped)
        if self.guard_pregrasp_opening:
            self.premature_opening = ~self.ever_grasped & (q > self.start_angle+angle_tolerance)
        allowed_pinch = (torch.minimum(self.best_angle,q) >= self.start_angle-angle_tolerance) & ~self.premature_opening
        pinch = pinch & (self.ever_grasped | allowed_pinch)
        contact_history = self._env.scene["lid_contacts"].data.force_matrix_w_history[:,:,0]
        contact_force_squared = contact_history.square().sum(-1)
        substep_contact = contact_force_squared > .12**2
        self.used_left |= substep_contact[:,:,8:].any(dim=(1,2))
        right = substep_contact[:,:,:8].any(dim=(1,2))
        self.new_pinch = pinch & ~self.ever_grasped
        self.ever_grasped |= pinch
        can_clear = q <= math.radians(30.)
        if self.single_stroke:
            self.may_withdraw |= self.ever_grasped & (q <= WITHDRAW_ANGLE)
        elif self.shape_transfer:
            self.may_withdraw |= self.ever_grasped & can_clear
        self.premature_closure = ~self.ever_grasped & (q < self.start_angle-angle_tolerance)
        # The distal fingers curl from local +X towards +Y in the G1 wrist frame.
        palm_normal = matrix_from_quat(r.body_quat_w[:, self.wrist_id])[:,:,1]
        partial = (q > math.radians(3.)) & (q < self.start_angle-math.radians(15.))
        if self.shape_transfer:
            partial &= can_clear
        withdrawal_zone = (q <= WITHDRAW_ANGLE) & (q >= -.035) if self.single_stroke else partial
        detached = self.ever_grasped & withdrawal_zone & ~right & (self.distance.min(1).values > .055)
        start_clearance = detached & (self.clear_steps==0) & ~self.released
        self.gripping_palm_normal = torch.where(start_clearance[:,None], palm_normal,self.gripping_palm_normal)
        self.clear_steps = torch.where(detached,self.clear_steps+1,0)
        clear = self.clear_steps >= math.ceil(.12/self._env.step_dt)
        if self.first_stroke_target_rad is not None:
            self.new_release = clear & ~self.released
        self.released |= clear
        if self.single_stroke:
            self.right_hand_open = ~closing
            self.air_open_started = detached & ~closing & (self.previous_right_closed | self.air_open_started)
            self.previous_right_closed = closing
            measured_fingers = r.joint_pos[:, self.hands[1][0]]
            self.right_open_error_rad = (measured_fingers - self.right_open_target_rad).abs()
            measured_open = (self.right_open_error_rad <= self.right_open_tolerance_rad).all(1)
            open_in_air = clear & self.air_open_started & measured_open
            self.new_air_open = open_in_air & ~self.opened_after_withdrawal
            self.opened_after_withdrawal |= open_in_air
        self.palm_turn_cos = (self.gripping_palm_normal*palm_normal).sum(-1)
        self.palm_up = palm_normal[:,2]
        # Contact impulses can alternate between pads within one control
        # interval. Track both load sharing and exact substep simultaneity.
        history = contact_history[:,:,:3]
        substep_normal_force = (history*lid_normal[:,None,None]).sum(-1)
        if self.shape_pregrasp:
            # Distal thumb loads the screen face, index and middle load the
            # outside. Palm and proximal contacts occurred in the failed student
            # strike but were absent before opposition in all seven tested clips.
            nonpad = contact_history[:, :, 3:8].norm(dim=-1).sum(-1)
            wrong_face = (-substep_normal_force[:, :, 0]).clamp_min(0.)
            wrong_face += substep_normal_force[:, :, 1:3].clamp_min(0.).sum(-1)
            self.unintended_load = (nonpad+wrong_face).mean(1)
        pair = (substep_normal_force[:,:,1:3] < -.08).all(2) & (history[:,:,0].norm(dim=-1) < .12)
        self.simultaneous_pair = pair.any(1)
        outer_loaded = substep_normal_force[:,:,1:3] < -.08
        thumb_free = (history[:,:,0].norm(dim=-1) < .12).all(1)
        self.pair_press = outer_loaded.any(1).all(1) & thumb_free
        turned = (self.palm_turn_cos < .5) & (self.palm_up > .15)
        second = self.released & partial & self.pair_press & turned & (not self.single_stroke)
        self.new_second_press = second & ~self.second_press
        self.recontact_angle = torch.where(self.new_second_press,q,self.recontact_angle)
        self.second_press |= second
        if self.return_turn_bonus or self.sync_teacher_turn_in_reach:
            # In the measured demonstrations the unloaded turn stays near the same lid edge.
            unloaded_turn_in_reach = (self.released & ~self.second_press & partial & ~right & turned
                                      & (self.press_setup_error < .16))
        if self.sync_teacher and (self.use_teacher or self.reference_rewards):
            self.teacher_saw_alignment |= self.ready_to_close | self.ever_grasped
            b, s = self.bank, self.sample
            elapsed = (self._env.common_step_counter-self.reset_step)*self._env.step_dt
            last = b.last[s]-b.offset[s]
            wall_frame = self.start_frame+elapsed*b.rate[s]+self.teacher_advance
            if self.sync_teacher_release:
                advance = withdrawal_clock_advance(wall_frame, self.teacher_delay, b.grasp_gates[s, 2]+1,
                                                   self.ever_grasped, self.released, q)
                self.teacher_advance += advance
                wall_frame = wall_frame+advance
            transfer_gate = None
            if self.single_stroke:
                reached_target = torch.minimum(self.best_angle, q) <= CLOSE_ANGLE
                advance, transfer_gate = single_stroke_release_clock(
                    wall_frame, self.teacher_delay, last, b.close_gate[s], b.grasp_gates[s, 2],
                    self.may_withdraw, self.released & reached_target)
                self.teacher_advance += advance
                wall_frame += advance
            elif self.sync_transfer_teacher:
                # Stay at the last applicable target until the student clears,
                # turns, and gets both pads onto the outer face in PhysX.
                turn_ready = unloaded_turn_in_reach if self.sync_teacher_turn_in_reach else (self.released & turned)
                self.teacher_saw_turn |= turn_ready | self.second_press
                transfer_gate = transfer_reference_gate(
                    last, b.transfer_gates[s], self.released, self.teacher_saw_turn, self.second_press)
            self.teacher_delay, self.teacher_horizon = grasp_teacher_clock(
                wall_frame, self.teacher_delay, b.grasp_gates[s],
                last, self.teacher_saw_alignment, self.ever_grasped,
                self.may_withdraw if self.shape_transfer else None, transfer_gate)
            if self.use_teacher:
                self.metrics["teacher_pregrasp_delay_s"] = self.teacher_delay/b.rate[s]
        self.base_shift = torch.linalg.vector_norm(l.root_pos_w-self.start_base, dim=-1)
        self.base_up = matrix_from_quat(l.root_quat_w)[:, 2, 2]
        delta = l.root_pos_w-self.table.data.root_pos_w
        self.supported = ((delta[:, 0].abs()<.20) & (delta[:, 1].abs()<.49) &
                          ((delta[:, 2]-.02).abs()<.018) & (self.base_up>.94))
        stance = self.start_base[:, :2]+self.hinge[:, :2]+self.stance_offset
        self.stance_error = torch.linalg.vector_norm(r.root_pos_w[:, :2]-stance, dim=-1)
        self.near |= (self.stance_error<.24) & (self.front_aligned if self.front_stance else True)
        self.standing = ((r.root_pos_w[:, 2]-self._env.scene.env_origins[:, 2]>.53)
                         & (r.projected_gravity_b[:, 2]<-.72))
        valid = ~self.used_left & self.supported & self.standing
        if self.front_stance:
            valid &= self.front_aligned
        if self.pregrasp_progress_weight:
            potential = pregrasp_pose_potential(
                self.stance_error, self.open_setup_error, loaded_error, closing, self.ready_to_close,
                self.ever_grasped, valid,
            )
            self.previous_pregrasp_potential = torch.where(self.pregrasp_history, self.pregrasp_potential, potential)
            self.pregrasp_potential = potential
            self.pregrasp_history.fill_(True)
        if self.return_progress_weight:
            turn = ((1.-self.palm_turn_cos)/1.5).clamp(0.,1.)*(self.palm_up+.2).clamp(0.,1.)
            proximity = torch.exp(-self.press_setup_error/.22)
            self.previous_return_potential = self.return_potential
            self.return_potential = self.released*(.25*turn+(.2+.55*turn)*proximity)
            if self.return_pair_alignment_weight:
                aligned = outer_pad_pair_alignment(pad_error)
                setup = torch.where(self.second_press, 1., (partial & thumb_free)*turn*aligned)
                self.return_potential += self.return_pair_alignment_weight*(valid & self.released)*setup
            if self.return_orientation_potential_weight:
                turning = valid & self.released & (partial | self.second_press)
                orientation = palm_up_turn_score(self.palm_turn_cos, self.palm_up)
                orientation = torch.where(self.second_press, 1., orientation)
                self.return_potential += self.return_orientation_potential_weight * turning * orientation
            if self.return_seating_potential_weight:
                orientation = palm_up_turn_score(self.palm_turn_cos, self.palm_up)
                seating = (.25 + .75 * orientation) * outer_pad_seating_score(pad_error)
                seating = torch.where(self.second_press, 1., (partial & thumb_free & ~closing) * seating)
                self.return_potential += self.return_seating_potential_weight * (valid & self.released) * seating
        if self.return_turn_bonus:
            ready = valid & unloaded_turn_in_reach
            self.new_turn_in_reach = ready & ~self.turned_in_reach
            self.turned_in_reach |= ready
            self.metrics["turned_in_reach"] = self.turned_in_reach.float()
        if self.return_index_bonus:
            # Several rollouts load the middle finger alone. Credit the missing
            # index pad only after clearance and a turn, with no thumb contact.
            index = (valid & self.released & ~self.second_press & partial & turned & thumb_free
                     & outer_loaded[:, :, 0].any(1))
            self.new_index_pad = index & ~self.index_pad_seated
            self.index_pad_seated |= index
            self.metrics["index_pad_seated"] = self.index_pad_seated.float()
        if self.single_stroke:
            # Allow the distal outer pad to finish guiding the same stroke as the thumb exits.
            guided = (outer_loaded.any(1) & (self.distance[:, 1:] < .07)).any(1)
            self.close_load = ~self.released & (pinch | (self.ever_grasped & guided))
            self.progress = (self.best_angle-q).clamp(0.,.15) * (valid & self.close_load)
            self.loaded_close_progress += self.progress
            self.finished_under_load |= (q <= WITHDRAW_ANGLE) & (self.progress > 0.)
            verified_progress = self.loaded_close_progress >= MIN_LOADED_CLOSE
            hold_started = self.finished_under_load
            self.reward_progress = self.progress
            self.metrics["opened_after_withdrawal"] = self.opened_after_withdrawal.float()
        else:
            advancing = (pinch & ~self.released) | (self.second_press & self.pair_press)
            self.progress = (self.best_angle-q).clamp(0.,.15) * (valid & advancing)
            self.reward_progress = self.progress
            if self.first_stroke_target_rad is not None:
                self.reward_progress = hinge_progress_reward(self.best_angle, q, valid & advancing, self.released,
                                                             self.first_stroke_target_rad)
            self.pair_progress += self.progress*self.second_press
            self.finished_under_load |= (valid & self.second_press & (q <= CLOSE_ANGLE)
                                         & self.pair_press & (self.progress > 0.))
            verified_progress = self.pair_progress >= math.radians(2.)
            hold_started = right | (self.held > 0)
        self.best_angle = torch.minimum(self.best_angle, q)
        closed = (valid & self.finished_under_load & verified_progress
                  & (q <= CLOSE_ANGLE) & (q >= -.035) & hold_started)
        self.held = torch.where(closed, self.held+1, 0)
        self.success = self.held >= math.ceil(CLOSE_HOLD_S/self._env.step_dt)
        if self.single_stroke:
            self.new_held_close = self.success & ~self.ever_held_closed
            self.ever_held_closed |= self.success
        if self.pose_completion_reward:
            joint_speed = r.joint_vel[:, self.body_ids].abs().amax(-1)
            quiet = ((joint_speed < math.radians(120.)) & (r.root_lin_vel_w[:, :2].norm(dim=-1) < .12)
                     & (-r.projected_gravity_b[:, 2] > math.cos(math.radians(18.))))
            settled = self.success & self.opened_after_withdrawal & open_in_air & quiet
            self.completion_steps = torch.where(settled, self.completion_steps + 1, 0)
            self.settled_after_open = self.completion_steps >= math.ceil(COMPLETION_SETTLE_S / self._env.step_dt)
            self.completion_ready = self.settled_after_open
            if self.bank is not None:
                bank, sample = self.bank, self.sample
                elapsed = (step - self.reset_step) * self._env.step_dt
                elapsed_frames = elapsed * bank.rate[sample]
                last = bank.last[sample] - bank.offset[sample]
                delay, horizon = self.pose_grasp_delay, last
                if self.sync_teacher:
                    # Keep the reference before the stroke until real opposition. From the
                    # first pinch, retain its delay and replay the measured pace without jumps.
                    self.pose_grasp_delay = torch.where(self.new_pinch, self.teacher_delay, self.pose_grasp_delay)
                    delay = torch.where(self.ever_grasped, self.pose_grasp_delay, self.teacher_delay)
                    horizon = torch.where(self.ever_grasped, last, self.teacher_horizon)
                frame = reference_frame(self.start_frame, elapsed_frames, delay, horizon)
                self.pose_reference_row = bank.offset[sample] + frame
                self.pose_reference_paused = frame == horizon
                reference_time = (bank.last[sample] - bank.offset[sample] - self.start_frame) / bank.rate[sample]
                self.completion_ready = self.completion_ready & (elapsed >= reference_time + COMPLETION_SETTLE_S)
                if self.shape_pregrasp:
                    target = bank.measured_tips[self.pose_reference_row]
                    tip_error = (origins - target).norm(dim=-1).amax(dim=-1)
                    local_error = (tip_error / .065).clamp(max=2.).square()
                    unexpected_load = .15 * (self.unintended_load - .12).clamp(0., 40.)
                    self.pregrasp_tracking_cost = (self.near & valid & ~self.ever_grasped) * (
                        .9 * local_error + unexpected_load)
            self.new_completion = self.completion_ready & ~self.completion_awarded
            self.completion_awarded |= self.completion_ready
            self.metrics["settled_after_open"] = self.settled_after_open.float()
        self.metrics["approached"] = self.near.float()
        self.metrics["pinched"] = self.ever_grasped.float()
        self.metrics["withdrawn"] = self.released.float()
        self.metrics["two_finger_return"] = self.second_press.float()
        self.metrics["closed"] = self.success.float()
        self.pinch = pinch
        if self.reference_rewards:
            self.measure_reference_rewards(q, new_contact=self.new_pinch | self.new_second_press,
                                           contact_force_squared=contact_force_squared, forces=mags)
        if self._env.cfg.config.get("capture_laptop_rollout", False):
            self.trace = self.snapshot(forces)
            self.trace["lid_tip_substep_forces_n"] = contact_history[:, :, :3].detach().clone()
            self.trace["lid_hand_peak_force_n"] = contact_force_squared.reshape(self.num_envs, -1, 2, 8).amax((1, 3)).sqrt()
            self.trace["lid_right_nonpad_peak_force_n"] = contact_force_squared[:, :, 3:8].amax((1, 2)).sqrt()

    def measure_reference_rewards(self, angle, new_contact, contact_force_squared, forces):
        env = self._env
        b, sample = self.bank, self.sample
        elapsed = (env.common_step_counter - self.reset_step) * env.step_dt * b.rate[sample]
        frame = reference_frame(self.start_frame, elapsed+self.teacher_advance, self.teacher_delay,
                                self.teacher_horizon)
        row = b.offset[sample] + frame
        target_body = b.rows[row].clone()
        held = frame == self.teacher_horizon
        target_body[:, 29:58] = target_body[:, 29:58].masked_fill(held[:, None], 0.)

        clear = b.offset[sample] + b.transfer_gates[sample, 0]
        returning = self.released & ~self.second_press
        awaiting_pad_contact = returning & (frame >= b.transfer_gates[sample, 2])
        target_angle = torch.where(returning, b.lid_angles[clear], b.lid_angles[row])
        target_angle = torch.where(self.ever_grasped, target_angle, self.start_angle)
        origin = env.scene.env_origins
        r, l = self.robot.data, self.laptop.data
        root_pose = torch.cat((r.root_pos_w - origin, r.root_quat_w), -1)
        base_pose = torch.cat((l.root_pos_w - origin, l.root_quat_w), -1)
        joint = r.joint_pos[:, self.body_ids]
        valid_history = self.reward_history_valid[:, None]
        joint_rate = torch.where(valid_history, (joint - self.previous_joint) / env.step_dt, 0.)
        old_distance = torch.where(valid_history, self.previous_distance, self.distance)
        tracking_valid = self.standing & self.supported & ~self.used_left
        if self.front_stance:
            tracking_valid &= ~self.ever_grasped | self.front_aligned

        self.reference_reward_terms = reference_tracking(
            joint, joint_rate, root_pose, base_pose, angle, target_body, b.base_poses[row], target_angle,
            self.right_arm_indices, returning, self.ever_grasped, awaiting_pad_contact, tracking_valid)
        if self.walk_gait_rewards:
            approaching = (frame < b.walk_stop[sample]) & ~self.near & tracking_valid
            actual_xy, target_xy = r.root_lin_vel_w[:, :2], target_body[:, 69:71]
            velocity_reward = walk_velocity_score(actual_xy, target_xy, approaching)
            if self.walk_overspeed_weight:
                velocity_reward -= self.walk_overspeed_weight * approaching * walk_overspeed_cost(actual_xy, target_xy)
            self.reference_reward_terms["walk_velocity"] = velocity_reward
        table_force = env.scene["table_to_robot_contact_sensor"].data.force_matrix_w.norm(dim=-1).sum((1, 2))
        self.reference_reward_terms.update(motion_quality(
            self.distance, old_distance, env.step_dt, ~self.ever_grasped | returning | new_contact,
            l.joint_vel[:, 0], contact_force_squared.amax((1, 2)).sqrt(), forces[:, 3:8].sum(-1), table_force))
        if self.handoff_nonpad_penalty:
            nonpad_peak = contact_force_squared[:, :, 3:8].amax((1, 2)).sqrt()
            self.reference_reward_terms["contact_impact"] -= self.handoff_nonpad_penalty * handoff_nonpad_cost(
                returning, nonpad_peak, l.joint_vel[:, 0])
        if self.first_stroke_brake_penalty:
            self.reference_reward_terms["lid_speed"] -= self.first_stroke_brake_penalty * first_stroke_brake_cost(
                self.ever_grasped & ~self.released, angle, l.joint_vel[:, 0])
        if self.first_stroke_envelope_weight:
            self.reference_reward_terms["lid_speed"] -= self.first_stroke_envelope_weight * first_stroke_speed_envelope_cost(
                self.ever_grasped & ~self.released, angle, l.joint_vel[:, 0])
        if self.lid_reopening_weight:
            reopening = lid_reopening_cost(angle, self.best_angle, self.first_stroke_target_rad, self.second_press)
            self.reference_reward_terms["lid_tracking"] -= self.lid_reopening_weight * self.ever_grasped * reopening
        if self.transfer_clearance_weight:
            clearance = withdrawal_clearance_cost(angle, b.lid_angles[clear])
            before_pair = self.ever_grasped & ~self.second_press
            self.reference_reward_terms["lid_tracking"] -= self.transfer_clearance_weight * before_pair * clearance
        self.previous_joint.copy_(joint)
        self.previous_distance.copy_(self.distance)
        self.reward_history_valid.fill_(True)

    def snapshot(self, forces=None):
        r, l = self.robot.data, self.laptop.data
        origin = self._env.scene.env_origins
        if forces is None:
            forces = self._env.scene["lid_contacts"].data.force_matrix_w[:, 0]
        fields = dict(root_trans_offset=r.root_pos_w-origin, root_rot=r.root_quat_w[:, [1,2,3,0]],
            dof=r.joint_pos, base_pos=l.root_pos_w-origin, base_quat_xyzw=l.root_quat_w[:, [1,2,3,0]],
            lid_pos=l.body_pos_w[:, self.lid]-origin, lid_quat_xyzw=l.body_quat_w[:, self.lid, [1,2,3,0]],
            hinge_angle_rad=l.joint_pos[:,0], hinge_speed_rad_s=l.joint_vel[:,0],
            grasp_xyz=self.grasp_w-origin, finger_forces_w=forces, standing=self.standing,
            right_distal_origins=r.body_pos_w[:, self.tip_ids]-origin[:,None],
            supported=self.supported, two_face_contact=self.two_face_contact, pinch=self.pinch,
            released=self.released, clear_steps=self.clear_steps, pair_press=self.pair_press,
            simultaneous_pair=self.simultaneous_pair, finished_under_load=self.finished_under_load,
            palm_turn_cos=self.palm_turn_cos, palm_up=self.palm_up, second_press=self.second_press,
            recontact_angle_rad=self.recontact_angle, pair_progress_rad=self.pair_progress,
            approached=self.near, grasped=self.ever_grasped,
            used_left=self.used_left, held_steps=self.held, base_shift_m=self.base_shift, base_up=self.base_up,
            ankle_xyz=r.body_pos_w[:,self.foot_ids]-origin[:,None], ankle_velocity_w=r.body_lin_vel_w[:,self.foot_ids],
            foot_force_w=self._env.scene["contact_forces"].data.net_forces_w[:,self.foot_sensor_ids],
            table_robot_force_n=self._env.scene["table_to_robot_contact_sensor"].data.force_matrix_w.norm(dim=-1).sum((1,2)),
            success=self.success,
            table_height=self.table.data.root_pos_w[:,2]-origin[:,2]+.02)
        if self.shape_pregrasp:
            fields.update(ready_to_close=self.ready_to_close, premature_closure=self.premature_closure,
                          premature_opening=self.premature_opening,
                          wrong_face_or_nonpad_load_n=self.unintended_load, open_setup_error_m=self.open_setup_error)
        if self.shape_transfer:
            fields.update(press_setup_error_m=self.press_setup_error)
        if self.single_stroke:
            fields.update(close_load=self.close_load, loaded_close_progress_rad=self.loaded_close_progress,
                          opened_after_withdrawal=self.opened_after_withdrawal, grasp_distances_m=self.distance,
                          right_open_error_rad=self.right_open_error_rad,
                          right_open_tolerance_rad=self.right_open_tolerance_rad)
        if self.pose_completion_reward:
            fields.update(settled_after_open=self.settled_after_open)
        if self.turn_lateral_margin_m is not None:
            fields.update(turn_lateral_error_m=self.turn_lateral_error_m)
        if self.return_progress_weight:
            fields.update(return_potential=self.return_potential)
        if self.return_turn_bonus:
            fields.update(turned_in_reach=self.turned_in_reach)
        if self.return_index_bonus:
            fields.update(index_pad_seated=self.index_pad_seated)
        if self.front_stance:
            fields.update(front_aligned=self.front_aligned, front_heading_error_rad=self.front_heading_error,
                          front_lateral_error_m=self.front_lateral_error)
        return {name: value.detach().clone() for name, value in fields.items()}

    def _update_metrics(self): pass
    def _update_command(self): pass


@configclass
class LaptopCommandCfg(CommandTermCfg):
    class_type = LaptopTask
    resampling_time_range = (1.e8, 1.e8)


def teacher_obs(env):
    return env.command_manager.get_term("motion").teacher_features()


def reference_quality_reward(env, name):
    task = env.command_manager.get_term("motion")
    task.measure()
    return task.reference_reward_terms[name]


def laptop_state(env):
    task = env.command_manager.get_term("motion")
    l, r = task.laptop.data, task.robot.data
    idx = task.robot_anchor_body_index
    pos, quat = r.body_pos_w[:, idx], r.body_quat_w[:, idx]
    hand = r.body_pos_w[:, task.tip_ids].mean(1)
    line = table_edge_line_b(env, "motion", [.6,1.3,.04], "-X", asset_cfg=SceneEntityCfg("hand_frames"))
    return torch.cat([line, quat_apply_inverse(quat, l.root_pos_w-pos),
                      matrix_from_quat(quat_mul(quat_inv(quat), l.root_quat_w))[..., :2].reshape(-1,6),
                      quat_apply_inverse(quat, quat_apply(l.root_quat_w, task.axis_y)),
                      l.joint_pos, l.joint_vel, quat_apply_inverse(quat, task.grasp_w-hand)], -1)


def walk_to_station_reward(env):
    """Track a distance-dependent approach velocity before the robot reaches the station."""
    t = env.command_manager.get_term("motion")
    t.measure()
    robot = t.robot.data
    station = t.start_base[:, :2] + t.hinge[:, :2] + t.stance_offset
    direction = station - robot.root_pos_w[:, :2]
    distance = direction.norm(dim=-1).clamp_min(.01)
    target_speed = ((distance - .12) * 1.2).clamp(0., .49)
    target_xy = direction * (target_speed / distance)[:, None]
    actual_xy = robot.root_lin_vel_w[:, :2]
    walking = ~t.ever_grasped & ~t.near & t.standing & t.supported & ~t.used_left
    return 2. * (walk_velocity_score(actual_xy, target_xy, walking)
                 - walking * walk_overspeed_cost(actual_xy, target_xy))


def task_reward(env):
    t = env.command_manager.get_term("motion")
    t.measure()
    if t.pose_completion_reward:
        r = t.robot.data
        manipulating = t.near | t.ever_grasped
        pelvis_up = -r.projected_gravity_b[:, 2]
        tilt = torch.where(manipulating, t.manipulation_tilt_penalty * pelvis_tilt_cost(pelvis_up),
                           t.walk_tilt_penalty * pelvis_tilt_cost(pelvis_up, 20., 35.))
        arm_cost = 0.
        if t.manipulation_arm_speed_weight:
            arm_cost = manipulating * t.manipulation_arm_speed_weight * manipulation_arm_speed_cost(
                r.joint_vel[:, t.manipulation_arm_joint_ids])
        premature_cost = 0.
        if t.shape_pregrasp:
            premature_cost = (t.premature_closure | t.premature_opening) / env.step_dt
        return (t.new_completion / env.step_dt - premature_cost - tilt - arm_cost
                - 12. * t.base_shift - 4. * (1. - t.base_up) - 15. * (~t.standing) - 8. * t.used_left)
    table_force = env.scene["table_to_robot_contact_sensor"].data.force_matrix_w.norm(dim=-1).sum((1,2))
    foot_speed = t.robot.data.body_lin_vel_w[:, t.foot_ids, :2].norm(dim=-1)
    grounded = env.scene["contact_forces"].data.net_forces_w[:, t.foot_sensor_ids, 2]>5.
    flat = torch.exp(-t.laptop.data.joint_pos[:,0].abs()/math.radians(4.))
    q = t.laptop.data.joint_pos[:,0]
    pregrasp = ~t.ever_grasped
    first_stroke = t.ever_grasped & ~t.released
    transfer = first_stroke & (q > math.radians(3.)) & (q < math.radians(30.))
    hand_clear = (t.distance.min(1).values/.08).clamp(0,1)
    second_approach = t.released & ~t.second_press
    up = (.5+.5*t.palm_up).clamp(0,1)
    outer_alignment = torch.exp(-14.*t.distance[:,1:3].mean(-1))
    transfer_reward = 3.*(t.pinch & first_stroke & ~transfer) + transfer*hand_clear
    return_reward = second_approach*up*outer_alignment
    if t.shape_transfer:
        # Reward advancing under load and keep the hand closed until there
        # is room to withdraw. Once clear, teach the unloaded wrist turn
        # and line up the two distal pads over the outer face.
        holding_pinch = t.pinch & first_stroke & ~transfer
        release_bonus = 0.
        if t.first_stroke_target_rad is not None:
            holding_pinch &= q >= math.radians(30.)
            released_in_stance = t.new_release & t.standing & t.supported & ~t.used_left
            release_score = torch.exp(-(q-t.first_stroke_target_rad).abs()/math.radians(8.))
            release_bonus = 2.*released_in_stance*release_score/env.step_dt
        transfer_reward = .6*holding_pinch + transfer*(hand_clear+.4*t.right_hand_open) + release_bonus
        turned = ((1.-t.palm_turn_cos)/1.5).clamp(0,1)
        face_up = (t.palm_up+.2).clamp(0,1)
        if t.return_progress_weight:
            term = env.termination_manager
            progress = discounted_return_progress(t.previous_return_potential, t.return_potential,
                                                  term.terminated, term.time_outs, t.return_progress_discount)
            return_reward = t.return_progress_weight*progress/env.step_dt
            return_reward -= closed_handoff_cost(second_approach, t.right_hand_open, t.closed_handoff_weight)
        else:
            pad_alignment = return_pad_alignment(t.press_setup_error, t.return_approach_scale_m)
            return_reward = second_approach*(.4*t.right_hand_open+.7*turned+.5*face_up+2.*face_up*pad_alignment)
        if t.turn_lateral_margin_m is not None:
            # Keep the released hand within reach of the same lid edge during the turn.
            excess = (t.turn_lateral_error_m-t.turn_lateral_margin_m).clamp(0., .2)
            return_reward -= 8.*second_approach*excess
        if t.return_turn_bonus:
            return_reward += t.return_turn_bonus*t.new_turn_in_reach/env.step_dt
        if t.return_index_bonus:
            return_reward += t.return_index_bonus*t.new_index_pad/env.step_dt
        if t.unpaired_close_penalty:
            # A light seating touch is fine. Closing with one finger before
            # both pads load should not collect the second-stroke reward.
            closing_rate = (-t.laptop.data.joint_vel[:,0]-math.radians(2.)).clamp(0.,3.)
            return_reward -= t.unpaired_close_penalty*second_approach*closing_rate
        return_reward += 2.*(t.new_second_press & t.standing & t.supported & ~t.used_left)/env.step_dt
    if t.shape_pregrasp:
        approach = .35*torch.exp(-2.5*t.stance_error) + t.alignment_reward
        approach -= .15*(t.unintended_load-.12).clamp(0.,80.)
        approach -= 2.*(t.premature_closure | t.premature_opening)/env.step_dt
        pinch_bonus = 3.*(t.new_pinch & t.standing & t.supported & ~t.used_left)/env.step_dt
    else:
        approach = 1.2*torch.exp(-2.5*t.stance_error)+3.*torch.exp(-18.*t.distance.mean(-1))
        pinch_bonus = 0.
    if t.front_stance:
        lateral_score = torch.exp(-8.*t.front_lateral_error)
        heading_score = .5*(1.+t.front_heading_error.cos())
        approach += .7*t.require_front*torch.exp(-3.*t.stance_error)*lateral_score*heading_score
    pregrasp_progress = 0.
    if t.pregrasp_progress_weight:
        term = env.termination_manager
        progress = discounted_return_progress(t.previous_pregrasp_potential, t.pregrasp_potential,
                                              term.terminated, term.time_outs, t.pregrasp_progress_discount)
        pregrasp_progress = (pregrasp | t.new_pinch) * t.pregrasp_progress_weight * progress / env.step_dt
    tilt_penalty = 0.
    if t.manipulation_tilt_penalty or t.walk_tilt_penalty:
        pelvis_up_z = -t.robot.data.projected_gravity_b[:, 2]
        if t.manipulation_tilt_penalty:
            tilt_penalty = t.manipulation_tilt_penalty * t.ever_grasped * pelvis_tilt_cost(pelvis_up_z)
        if t.walk_tilt_penalty:
            walking = pregrasp & ~t.near
            tilt_penalty += t.walk_tilt_penalty * walking * pelvis_tilt_cost(pelvis_up_z, 20., 35.)
    if t.single_stroke:
        valid = t.standing & t.supported & ~t.used_left
        near_closed = valid & t.finished_under_load & (q <= WITHDRAW_ANGLE)
        retreating = near_closed & ~t.released
        building_hold = (t.held > 0) & ~t.ever_held_closed
        air_open = valid & t.new_air_open
        inward = t.laptop.data.joint_vel[:, 0]
        speed_limit = torch.lerp(q.new_tensor(15.), q.new_tensor(65.),
                                 ((q - CLOSE_ANGLE) / math.radians(45.)).clamp(0., 1.))
        fast_lid = ((torch.rad2deg(-inward) - speed_limit) / 45.).clamp(0., 2.).square()
        reopen = ((q - t.best_angle - math.radians(3.)) / math.radians(12.)).clamp(0., 2.).square()
        arm_speed_penalty = 0.
        if t.manipulation_arm_speed_weight:
            manipulating = t.near | t.ever_grasped
            joint_velocity = t.robot.data.joint_vel[:, t.manipulation_arm_joint_ids]
            arm_speed_penalty = (t.manipulation_arm_speed_weight * manipulating
                                 * manipulation_arm_speed_cost(joint_velocity))
        walk_pace = walk_to_station_reward(env) if t.mode == "walk_close" else 0.
        return (pregrasp * approach + pregrasp_progress + pinch_bonus + walk_pace
                + .6 * (t.pinch & ~near_closed) + retreating * hand_clear
                + (40. * t.progress + 6. * t.new_held_close + 2. * air_open) / env.step_dt
                + (2. + flat) * building_hold - t.ever_grasped * (fast_lid + 1.2 * reopen)
                - tilt_penalty - arm_speed_penalty - 12. * t.base_shift - 4. * (1. - t.base_up)
                - 15. * (~t.standing) - 8. * t.used_left)
    return (pregrasp*approach
            +pregrasp_progress +pinch_bonus +transfer_reward
            +return_reward + (t.released & t.pair_press)*(1.-t.palm_turn_cos)
            +40.*t.reward_progress/env.step_dt + (2.+2.*flat)*(t.held>0) + (5.+3.*flat)*t.success/env.step_dt
            -tilt_penalty - 12.*t.base_shift - 4.*(1.-t.base_up) - 1.5*table_force.clamp(0,1)
            -2.*(foot_speed*grounded).sum(-1) - 15.*(~t.standing) - 8.*t.used_left)


def task_done(env):
    t = env.command_manager.get_term("motion")
    t.measure()
    finished = t.success
    if t.pose_completion_reward:
        finished = t.completion_ready
    elif t.single_stroke:
        # Keep the episode running after the hold so the hand can withdraw and open.
        finish_by = math.ceil((CLOSE_HOLD_S + WITHDRAWAL_GRACE_S) / env.step_dt)
        # Finish a late opening command only if it persists in clear air.
        finish_by = finish_by + math.ceil(OPEN_FINGER_TRAVEL_GRACE_S / env.step_dt) * t.air_open_started
        finished = finished & (t.opened_after_withdrawal | (t.held >= finish_by))
    done = finished | ~t.standing | (t.base_shift>.16) | (t.base_up<.70) | t.used_left
    # The lid should stay at its starting angle until an opposing grasp.
    return done | t.premature_closure | t.premature_opening if t.shape_pregrasp else done


def single_stroke_tracking_reward(env):
    t = env.command_manager.get_term("motion")
    t.measure()
    if t.bank is None:
        return torch.zeros_like(t.start_angle)
    r = t.robot.data
    target = t.bank.rows[t.pose_reference_row]
    target[:, 29:58] = target[:, 29:58].masked_fill(t.pose_reference_paused[:, None], 0.)
    score = single_stroke_pose_score(r.joint_pos[:, t.body_ids], r.joint_vel[:, t.body_ids],
                                     r.root_pos_w - env.scene.env_origins, r.root_quat_w, target,
                                     t.standing & t.supported & ~t.used_left)
    return score - t.pregrasp_tracking_cost if t.shape_pregrasp else score


def single_stroke_tempo_penalty(env):
    t = env.command_manager.get_term("motion")
    t.measure()
    if t.bank is None:
        return torch.zeros_like(t.start_angle)
    l = t.laptop.data
    reference_angle, reference_velocity = t.bank.measured_lid[t.pose_reference_row].unbind(-1)
    return single_stroke_tempo_cost(l.joint_pos[:, 0], l.joint_vel[:, 0], reference_angle, reference_velocity)
