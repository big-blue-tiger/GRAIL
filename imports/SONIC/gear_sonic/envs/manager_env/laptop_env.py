"""Isaac scene and observation groups shared by training and no-reference inference."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

import isaaclab.sim as sim
from isaaclab.assets import ArticulationCfg
from isaaclab.envs import mdp
from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg, RewardTermCfg, SceneEntityCfg, TerminationTermCfg
from isaaclab.sensors import ContactSensorCfg, FrameTransformerCfg
from isaaclab.sim.utils import clone
from isaaclab.terrains import TerrainImporter
from isaaclab.utils import configclass

from gear_sonic.envs.manager_env.laptop_task import (
    CLOSE_HOLD_S, FRONT_HEADING_TOLERANCE_DEG, FRONT_LATERAL_TOLERANCE_M, OPEN_FINGER_TRAVEL_GRACE_S,
    WITHDRAWAL_GRACE_S,
    LaptopCommandCfg, TIP_LINKS, laptop_state, reference_quality_reward, single_stroke_tempo_penalty,
    single_stroke_tracking_reward, task_done, task_reward, teacher_obs, walk_to_station_reward,
)
from gear_sonic.utils.laptop_fingers import MIN_OPEN_FINGER_TOLERANCE_RAD, OPEN_FINGER_TOLERANCE_FRACTION
from gear_sonic.envs.manager_env.mdp.micro_step_reward import MicroStepPenalty
from gear_sonic.envs.manager_env.modular_tracking_env_cfg import ModularTrackingEnvCfg
from gear_sonic.envs.wrapper.manager_env_wrapper import ManagerEnvWrapper
from gear_sonic.trl.utils.common import custom_instantiate


@configclass
class SceneObservation(ObservationGroupCfg):
    scene = ObservationTermCfg(func=laptop_state)
    enable_corruption = False


@configclass
class ValueObservation(SceneObservation):
    joint_pos = ObservationTermCfg(func=mdp.joint_pos_rel)
    joint_vel = ObservationTermCfg(func=mdp.joint_vel_rel)
    gravity = ObservationTermCfg(func=mdp.projected_gravity)
    angular_velocity = ObservationTermCfg(func=mdp.base_ang_vel)
    linear_velocity = ObservationTermCfg(func=mdp.base_lin_vel)


@configclass
class TeacherObservation(ObservationGroupCfg):
    frames_and_hands = ObservationTermCfg(func=teacher_obs)
    enable_corruption = False


@configclass
class LaptopRewards:
    close = RewardTermCfg(func=task_reward, weight=1.)
    action_rate = RewardTermCfg(func=mdp.action_rate_l2, weight=-.075)
    joint_acceleration = RewardTermCfg(func=mdp.joint_acc_l2, weight=-5.e-7)


@configclass
class LaptopPoseCompletionRewards(LaptopRewards):
    body_tracking = RewardTermCfg(func=single_stroke_tracking_reward, weight=1.)
    excess_closing_speed = RewardTermCfg(func=single_stroke_tempo_penalty, weight=-1.)


@configclass
class LaptopWalkingPoseCompletionRewards(LaptopPoseCompletionRewards):
    walk_to_station = RewardTermCfg(func=walk_to_station_reward, weight=1.)


@configclass
class LaptopReferenceRewards(LaptopRewards):
    motion_tracking = RewardTermCfg(func=reference_quality_reward, weight=1., params={"name": "motion_tracking"})
    base_tracking = RewardTermCfg(func=reference_quality_reward, weight=1., params={"name": "base_tracking"})
    lid_tracking = RewardTermCfg(func=reference_quality_reward, weight=1., params={"name": "lid_tracking"})
    approach_braking = RewardTermCfg(func=reference_quality_reward, weight=1., params={"name": "approach_braking"})
    lid_speed = RewardTermCfg(func=reference_quality_reward, weight=1., params={"name": "lid_speed"})
    contact_impact = RewardTermCfg(func=reference_quality_reward, weight=1., params={"name": "contact_impact"})


_ANKLES = ["left_ankle_roll_link", "right_ankle_roll_link"]


@configclass
class LaptopWalkingRewards(LaptopReferenceRewards):
    walk_velocity = RewardTermCfg(func=reference_quality_reward, weight=1., params={"name": "walk_velocity"})
    micro_step = RewardTermCfg(
        func=MicroStepPenalty,
        weight=-12.,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=_ANKLES, preserve_order=True),
            "asset_cfg": SceneEntityCfg("robot", body_names=_ANKLES, preserve_order=True),
            "min_step_length": .10,
            "min_air_time": .20,
            "min_measured_displacement": .03,
            "min_measured_air_time": .08,
        })


@configclass
class LaptopTerminations:
    time_out = TerminationTermCfg(func=mdp.time_out, time_out=True)
    task = TerminationTermCfg(func=task_done)


class LaptopLocalGround(TerrainImporter):
    """A local PhysX ground plane using the configured ground material."""

    def import_ground_plane(self, name, size=(2.e6, 2.e6)):
        from isaacsim.core.utils.stage import get_current_stage
        from pxr import UsdGeom, UsdPhysics

        path = f"{self.cfg.prim_path}/{name}"
        stage = get_current_stage()
        plane = UsdGeom.Plane.Define(stage, path)
        plane.CreateAxisAttr("Z")
        plane.CreateWidthAttr(size[0])
        plane.CreateLengthAttr(size[1])
        UsdPhysics.CollisionAPI.Apply(plane.GetPrim())
        self.terrain_prim_paths.append(path)
        if self.cfg.physics_material is not None:
            material_path = f"{self.cfg.prim_path}/physicsMaterial"
            self.cfg.physics_material.func(material_path, self.cfg.physics_material)
            sim.bind_physics_material(path, material_path, stage=stage)


@clone
def spawn_locked_table(prim_path, cfg, translation=None, orientation=None):
    """Spawn a resettable rigid table with all six motion axes locked."""
    from pxr import PhysxSchema

    spawn = sim.spawn_from_usd if isinstance(cfg, sim.UsdFileCfg) else sim.spawn_cuboid
    prim = spawn(prim_path, cfg, translation=translation, orientation=orientation)
    rigid = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
    rigid.CreateLockedPosAxisAttr(0b111)
    rigid.CreateLockedRotAxisAttr(0b111)
    return prim


class LaptopEnvCfg(ModularTrackingEnvCfg):
    @property
    def wrapper_type(self):
        return LaptopWrapper

    def __init__(self, config, actions, observations, rewards=None, **kwargs):
        # Retain the exact carry student's history and frozen decoder history.
        # Build the other groups here so carry-specific terms cannot be run.
        obs = {"_target_": observations["_target_"],
               "proprio_obs": observations["proprio_obs"], "policy_atm": observations["policy_atm"]}
        package = "gear_sonic.envs.manager_env."
        empty = lambda module: {"_target_": package + module}
        reward_class = "LaptopRewards"
        tracking_gait = False
        if config.get("laptop_pose_completion_reward", False):
            reward_class = "LaptopPoseCompletionRewards"
            if config["laptop_mode"] == "walk_close" and not config["laptop_independent"]:
                reward_class = "LaptopWalkingPoseCompletionRewards"
        elif config.get("laptop_reference_rewards", False) and not config["laptop_independent"]:
            tracking_gait = config["laptop_mode"] == "walk_close" and config.get("laptop_walk_gait_rewards", False)
            reward_class = "LaptopWalkingRewards" if tracking_gait else "LaptopReferenceRewards"
        super().__init__(config=config, actions=actions, observations=obs,
                         commands=empty("mdp.commands.CommandsCfg"),
                         rewards=empty("laptop_env." + reward_class), terminations=empty("laptop_env.LaptopTerminations"),
                         events=empty("mdp.events.EventCfg"), curriculum=empty("mdp.curriculum.CurriculumCfg"),
                         recorders=empty("mdp.recorders.RecordersCfg"))
        if config.get("laptop_single_stroke", False):
            self.rewards.action_rate = self.rewards.joint_acceleration = None
            shared_regularizers = ["action_rate_l2", "meta_action_rate_l2", "action_acc_l2", "joint_acc_l2",
                                   "feet_slip", "body_table_contact_penalty"]
            tracking_gait = config["laptop_mode"] == "walk_close"
            if tracking_gait:
                shared_regularizers.append("micro_step_penalty")
            for name in shared_regularizers:
                setattr(self.rewards, name, custom_instantiate(rewards[name], _recursive=True))
        if config.get("laptop_offline_ground", False):
            self.scene.terrain.class_type = LaptopLocalGround
        self.observations.policy = SceneObservation()
        self.observations.critic = ValueObservation()
        self.observations.privileged_obs = SceneObservation()
        if not config["laptop_independent"]:
            self.observations.teacher_features = TeacherObservation()
        self.commands.motion = LaptopCommandCfg()
        keys = config["laptop_assets"]
        paths = [str(Path(config["laptop_usd_dir"]).resolve() / (k + ".usda")) for k in keys]
        if not all(Path(f).is_file() for f in paths):
            raise FileNotFoundError(f"Build or provide the laptop USD files at {paths}")
        spawn = (sim.UsdFileCfg(usd_path=paths[0], activate_contact_sensors=True) if len(paths) == 1 else
                 sim.MultiUsdFileCfg(usd_path=paths, random_choice=False, activate_contact_sensors=True))
        solver_iterations = config.get("laptop_solver_iterations")
        if solver_iterations is not None:
            position_iterations, velocity_iterations = solver_iterations
            spawn.articulation_props = sim.ArticulationRootPropertiesCfg(
                solver_position_iteration_count=position_iterations,
                solver_velocity_iteration_count=velocity_iterations,
            )
        self.scene.laptop = ArticulationCfg(
            prim_path="{ENV_REGEX_NS}/Laptop",
            spawn=spawn,
            init_state=ArticulationCfg.InitialStateCfg(pos=(0.,0.,.751), joint_pos={"hinge": 1.309}),
            actuators={},
        )
        fixture = config.get("laptop_fixture_start")
        if fixture is not None:
            x, y, z = fixture["base"]
            self.scene.table.init_state.pos = (.14, 0., z - .02)
            self.scene.laptop.init_state.pos = (x, y, z + .001)
            self.scene.laptop.init_state.joint_pos = {"hinge": fixture["angle_rad"]}
        # The locked, repositionable table needs independent actors for its per-environment height.
        self.scene.replicate_physics = len(paths) == 1 and config["laptop_mode"] != "walk_close"
        self.scene.contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*_ankle_roll_link",
                                                    history_length=0, track_air_time=tracking_gait)
        self.scene.table.spawn.physics_material = sim.RigidBodyMaterialCfg(
            static_friction=1.15, dynamic_friction=.95, restitution=0.)
        self.scene.table.spawn.collision_props.contact_offset = .001
        self.scene.table.spawn.collision_props.rest_offset = 0.
        if config["laptop_mode"] == "walk_close":
            # A kinematic table can return to its spawn pose on the first
            # physics step. A locked rigid actor retains each reset pose.
            self.scene.table.spawn.rigid_props.kinematic_enabled = False
            self.scene.table.spawn.rigid_props.disable_gravity = True
            self.scene.table.spawn.func = spawn_locked_table
        self.scene.lid_contacts = ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Laptop/lid",
            filter_prim_paths_expr=["{ENV_REGEX_NS}/Robot/"+name for name in TIP_LINKS],
            history_length=self.decimation, track_air_time=False)
        self.scene.hand_frames = FrameTransformerCfg(
            prim_path="{ENV_REGEX_NS}/Laptop/base", target_frames=[
                FrameTransformerCfg.FrameCfg(name=name, prim_path="{ENV_REGEX_NS}/Robot/"+name)
                for name in TIP_LINKS[:3]])
        body_links = [*config["table_to_robot_contact_bodies"], *config["hand_body_contact_source_bodies"]]
        self.scene.table_to_robot_contact_sensor = ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Table",
            filter_prim_paths_expr=["{ENV_REGEX_NS}/Robot/"+link for link in body_links],
            history_length=0, track_air_time=False)
        self.scene.table_to_hand_contact_sensor = None


class LaptopWrapper(ManagerEnvWrapper):
    """The laptop command selects its own clip during precontact resets."""
    def set_is_evaluating(self, is_evaluating=True, **kwargs):
        self.is_evaluating = is_evaluating

    def resample_motion(self):
        self.reset()

    def get_env_state_dict(self):
        contract = getattr(self,"laptop_contract",None)
        return {"laptop_contract": contract} if contract is not None else {}

    def save_model_contract(self, config):
        from omegaconf import OmegaConf

        task = self.env.command_manager.get_term("motion")
        bank = task.bank
        output = Path(config.experiment_dir)
        checkpoint = Path(self.config.action_transform_module_checkpoint).resolve()
        with checkpoint.open("rb") as stream:
            base_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        code_sha = os.environ.get("LAPTOP_CODE_SHA") or subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True).strip()
        row = bank.rows[0].detach().cpu().tolist()
        action = self.env.action_manager.get_term("joint_pos")
        hand_frame_names = list(self.env.scene["hand_frames"].data.target_frame_names)
        spec = dict(code_sha=code_sha, seed=int(config.seed), mode=task.mode,
            closing_sequence="single_stroke" if task.single_stroke else "return_press",
            success_hold_s=CLOSE_HOLD_S,
            num_envs=int(config.num_envs), total_iterations=int(config.algo.config.num_learning_iterations),
            training_config_sha256=hashlib.sha256((output/"config.yaml").read_bytes()).hexdigest(),
            base_checkpoint=str(checkpoint), base_sha256=base_hash, control_hz=1/self.env.step_dt,
            assets=list(task.asset_ids), geometry=task.geometry, joint_names=task.robot.joint_names,
            usd_sha256={key:hashlib.sha256((Path(self.config.laptop_usd_dir)/(key+".usda")).read_bytes()).hexdigest()
                        for key in task.asset_ids},
            body_names=task.body_names, history_length=5, history_order="oldest first",
            default_joint_position_rad=task.robot.data.default_joint_pos[0].cpu().tolist(),
            joint_action_scale_rad=action._scale[0].cpu().tolist(),
            joint_action_offset_rad=action._offset[0].cpu().tolist(), action_clip=float(self.config.action_clip_value),
            proprio_fields=["relative joint position (43, rad)", "relative joint velocity (43, rad/s)",
                "pelvis gravity direction (3)", "pelvis angular velocity (3, rad/s)",
                "pelvis linear velocity (3, m/s)", "previous student action (66)"],
            scene_fields=["closest table edge point in pelvis (3, m)", "edge tangent in pelvis (3)",
                "closest table edge point in hand frame (3, m)", "edge tangent in hand frame (3)",
                "base position in pelvis (3, m)", "base rotation in pelvis (first two columns, row-major, 6)",
                "hinge axis in pelvis (3)", "opening angle (rad)", "angular velocity (rad/s)",
                "right distal-link centroid to grasp point in pelvis (3, m)"],
            task_frame="right-handed X into desk, Y left, Z up",
            hand_frame="mean of right thumb/index/middle distal link origins, orientation of first target in carry FrameTransformer",
            hand_frame_targets=hand_frame_names, tabletop_edge="-X; counterclockwise tangent points -Y",
            action=["SONIC pre-FSQ latent (64)", "left finger command", "right finger command"],
            hand_mapping=OmegaConf.to_container(self.config.finger_primitive, resolve=True),
            rollout_parity_fields=dict(reset_proprio_obs="Initial student history, oldest frame first",
                reset_privileged_obs="Initial live scene vector in scene_fields order",
                reset_policy_atm="Initial frozen decoder input in decoder_obs order",
                student_action="64 pre-FSQ values followed by left and right finger outputs",
                applied_joint_action="Clipped 43-D actuator input in joint_names order, before scale and offset"),
            decoder_history_length=int(config.actor_prop_history_length),
            decoder_obs=list(self.env.observation_manager._group_obs_term_names["policy_atm"]),
            decoder_obs_dimensions=[[int(n) for n in shape] for shape in
                                    self.env.observation_manager._group_obs_term_dim["policy_atm"]],
            pregrasp_pose=dict(root_wxyz=row[58:65], body_rad=dict(zip(task.body_names, row[:29])),
                               finger_travel=row[67:69]),
            references=bank.provenance, reference_manifest_sha256=bank.manifest_sha256,
            bc_end_iteration=int(config.algo.config.ppo_bc_loss_schedule.end_iteration),
            bc_min_coef=float(config.algo.config.ppo_bc_loss_schedule.bc_min_coef))
        if task.single_stroke:
            spec["withdrawal_grace_s"] = WITHDRAWAL_GRACE_S
            spec["physical_hand_opening"] = dict(
                tolerance_fraction_of_travel=OPEN_FINGER_TOLERANCE_FRACTION,
                minimum_joint_tolerance_rad=MIN_OPEN_FINGER_TOLERANCE_RAD,
                late_motor_travel_grace_s=OPEN_FINGER_TRAVEL_GRACE_S)
        solver_iterations = self.config.get("laptop_solver_iterations")
        if solver_iterations is not None:
            spec["laptop_solver_iterations"] = list(solver_iterations)
        if task.front_stance:
            spec["front_stance"] = dict(frame="laptop base", forward_axis="+X", root_x="negative",
                max_lateral_error_m=FRONT_LATERAL_TOLERANCE_M, max_heading_error_deg=FRONT_HEADING_TOLERANCE_DEG)
        if config.get("checkpoint") is not None:
            parent = Path(config.checkpoint).resolve()
            with parent.open("rb") as stream:
                spec["parent_checkpoint_sha256"] = hashlib.file_digest(stream,"sha256").hexdigest()
            spec["parent_checkpoint"] = str(parent)
            spec["resume_optimizer_and_counters"] = bool(config.get("resume") and not config.get("warm_resume",False))
        (output / "laptop_io.json").write_text(json.dumps(spec, indent=2, allow_nan=False))
        self.laptop_contract = spec
