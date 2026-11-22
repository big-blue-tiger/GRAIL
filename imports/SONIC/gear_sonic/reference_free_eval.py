"""Independent play loop for the goal-conditioned joint-micro-step student."""

import json
from pathlib import Path

from loguru import logger
from omegaconf import OmegaConf, open_dict

from gear_sonic.utils.reference_free_data import load_scene_inputs
from gear_sonic.utils.reference_free_plan import CarryPlannerConfig


MODULE = "gear_sonic.envs.manager_env.reference_free"


class _CarryRewardValueWindow:
    """Show the latest control-step predictions alongside the viewport."""

    def __init__(self, num_envs):
        import omni.ui as ui

        self._window = ui.Window("CarryRewardValue", width=510, height=460)
        self._rows = []
        with self._window.frame, ui.VStack(spacing=4):
            self._step = ui.Label("Waiting for predictions", height=24)
            with ui.HStack(height=22):
                ui.Label("Env", width=56)
                ui.Label("Reward")
                ui.Label("Value")
                ui.Label("Advantage (TD)")
            with ui.ScrollingFrame(), ui.VStack():
                for env_id in range(num_envs):
                    with ui.HStack(height=22):
                        ui.Label(str(env_id), width=56)
                        self._rows.append((ui.Label(""), ui.Label(""), ui.Label("")))

    def update(self, step, predictions):
        self._step.text = f"Control step {step}"
        for labels, row in zip(self._rows, predictions, strict=True):
            for label, number in zip(labels, row, strict=True):
                label.text = f"{number:.9g}"

    def close(self):
        self._window.destroy()


def prepare_config(config, objects, initial_pose):
    """Replace training managers with the minimal student inference environment."""
    config = OmegaConf.create(OmegaConf.to_container(config, resolve=False))
    with open_dict(config):
        manager = config.manager_env
        privileged_dim = int(config.algo.config.actor.backbone.module_config_dict.privileged_input_dim)
        if privileged_dim not in (66, 73, 79):
            raise ValueError(f"Reference-free play supports privileged input dimensions 66/73/79, got {privileged_dim}")
        carry_task = privileged_dim in (73, 79)
        privileged = manager.observations.privileged_obs
        table_terms = ("table_corners_b", "table_edge_line_b")
        active_table_terms = [name for name in table_terms if privileged.get(name) is not None]
        if len(active_table_terms) != 1:
            raise ValueError("Checkpoint requires exactly one table observation term")
        table_term_name = active_table_terms[0]
        table_term = privileged[table_term_name]
        dual_frame_edge = table_term.params.get("asset_cfg") is not None
        table_dim = 12 if table_term_name == "table_corners_b" or dual_frame_edge else 6
        expected_table_dim = privileged_dim - (67 if carry_task else 54)
        if table_dim != expected_table_dim:
            raise ValueError(
                f"Checkpoint's {privileged_dim}D actor requires {expected_table_dim} table inputs, "
                f"but {table_term_name} produces {table_dim}"
            )
        extra_terms = ("target_object_carry_poses_6d", "sparse_target_root_trajectory_command_contact_aware")
        if any((privileged.get(name) is not None) != carry_task for name in extra_terms):
            raise ValueError("Checkpoint privileged observations do not match its 66/73/79-dimensional actor")
        init_z_offset = float(manager.commands.motion.get("init_z_offset", 0.05))
        object_init_z_offset = float(manager.commands.motion.get("object_init_z_offset", init_z_offset))
        planner = OmegaConf.to_container(OmegaConf.create(config.reference_free.get("planner", {})), resolve=True)
        if carry_task:
            CarryPlannerConfig(**planner)
        table_height = config.reference_free.get("table_height")
        if table_height is not None:
            if manager.config.get("table_usd_path") is not None:
                raise ValueError("reference_free.table_height requires a cuboid table")
            # All environments use the first object's cuboid dimensions.
            table_center_z = float(table_height) - objects[0]["table_size"][2] / 2
            objects = [
                {
                    **item,
                    "table_position": [*item["table_position"][:2], table_center_z],
                    "position": [
                        *item["position"][:2],
                        item["position"][2] + (table_center_z - item["table_position"][2]),
                    ],
                }
                for item in objects
            ]
        manager.commands = {
            "_target_": "gear_sonic.envs.manager_env.mdp.commands.CommandsCfg",
            "motion": {
                "_target_": f"{MODULE}.ReferenceFreeCommandCfg",
                "objects": objects,
                "initial_pose": initial_pose,
                "init_z_offset": init_z_offset,
                "object_init_z_offset": object_init_z_offset if carry_task else 0.0,
                "carry_task": carry_task,
                "planner": planner,
                "success_threshold": config.reference_free.success_threshold,
                "debug_vis": config.reference_free.debug_vis,
            },
        }
        for name in list(manager.observations):
            if name not in ("_target_", "proprio_obs", "privileged_obs", "policy_atm"):
                del manager.observations[name]
        for name in ("proprio_obs", "privileged_obs", "policy_atm"):
            manager.observations[name].enable_corruption = False
        # Keep observation phase gates; ReferenceFreeCommand uses sparse playback
        # start as the online counterpart of the training generated-start frame.
        manager.observations.privileged_obs.target_object_poses_6d.func = "gear_sonic.envs.manager_env.mdp:target_object_poses_6d"
        table_term.params.table_size = objects[0]["table_size"]
        manager.rewards = {"_target_": "builtins.dict"}
        manager.events = {"_target_": "builtins.dict"}
        manager.curriculum = {"_target_": "builtins.dict"}
        manager.terminations = {
            "_target_": "builtins.dict",
            "time_out": {
                "_target_": "isaaclab.managers.TerminationTermCfg",
                "func": "isaaclab.envs.mdp:time_out",
                "time_out": True,
            },
        }
        if carry_task or config.reference_free.get("terminate_on_success", True):
            manager.terminations.goal_reached = {
                "_target_": "isaaclab.managers.TerminationTermCfg",
                "func": f"{MODULE}:goal_reached",
                "params": {"terminate_on_success": bool(config.reference_free.get("terminate_on_success", True))},
            }
        # The inherited success recorder queries final reference frames. Replace
        # it while retaining only the explicitly requested video recorder.
        render = manager.recorders.get("render_envs")
        manager.recorders = {
            "_target_": "gear_sonic.envs.manager_env.mdp.recorders.RecordersCfg",
            "dataset_export_mode": 0,
            "export_in_record_pre_reset": False,
            "object_position_success": {"_target_": f"{MODULE}.ReferenceFreeResultRecorderCfg"},
        }
        if render is not None:
            manager.recorders.render_envs = render
        scene = manager.config
        scene.num_envs = int(config.num_envs)
        scene.headless = bool(config.headless)
        scene.object_usd_path = [item["usd"] for item in objects]
        scene.motion_meta_info_path = None
        scene.table_size = objects[0]["table_size"]
        scene.table_position = objects[0]["table_position"]
        scene.table_quat = [1.0, 0.0, 0.0, 0.0]
        scene.table_offset = None
        scene.replicate_physics = False
        scene.multi_object_per_env = False
        scene.use_student_direct_latent = True
        scene.use_motion_hand_actions = False
        scene.student_use_motion_hand_actions = False
        if carry_task:
            scene.teacher_use_motion_hand_actions = False
            scene.enable_robot_table_contact_sensors = config.algo.config.get("carry_reward_value", False)
            scene.enable_hand_body_contact_sensors = False
    return config


def run(config):
    """Launch Isaac Lab only after routing away from the reference play path."""
    import sys

    from isaaclab.app import AppLauncher

    if config.reference_free.get("show_reward_value", False) and not config.algo.config.get("carry_reward_value", False):
        raise ValueError("reference_free.show_reward_value requires a CarryRewardValue checkpoint")

    objects, pose = load_scene_inputs(
        config.reference_free.dataset_dir, config.reference_free.initial_pose_file, int(config.num_envs)
    )
    config = prepare_config(config, objects, pose)
    # Kit must not parse Hydra overrides as its own command-line options.
    hydra_argv = sys.argv
    try:
        sys.argv = sys.argv[:1]
        launcher = AppLauncher(
            headless=bool(config.headless),
            enable_cameras=bool(config.manager_env.config.get("render_results", False)),
            device=str(config.get("device", "cuda:0")),
        )
    finally:
        sys.argv = hydra_argv
    try:
        _play(config, launcher.app)
    except Exception:
        logger.exception("Reference-free evaluation failed")
        raise
    finally:
        launcher.app.close()


def _play(config, simulation_app):
    import numpy as np
    import torch
    from isaaclab.envs import ManagerBasedRLEnv

    from gear_sonic.envs.manager_env.carry_reward_value import IsaacCarryObservation
    from gear_sonic.envs.manager_env.reference_free import ReferenceFreeEnvWrapper
    from gear_sonic.trl.utils.common import custom_instantiate
    from gear_sonic.utils import obs_utils
    from gear_sonic.utils.carry_reward_value import CarryRewardValue
    from gear_sonic.utils.common import seeding

    seeding(config.seed)
    env_cfg = custom_instantiate(config.manager_env)
    env_cfg.seed = config.seed
    env_cfg.sim.device = str(config.get("device", "cuda:0"))
    raw_env = ManagerBasedRLEnv(cfg=env_cfg)
    env = None
    carry_window = None
    results = []
    carry_predictions = []
    completed = set()
    output_dir = Path(config.manager_env.config.save_rendering_dir)
    report_path = Path(config.get("run_once_report_path") or output_dir / "reference_free_results.json")
    try:
        show_reward_value = config.reference_free.get("show_reward_value", False)
        if show_reward_value and not raw_env.sim.has_gui():
            raise ValueError("reference_free.show_reward_value requires the Isaac Sim GUI (headless=False)")
        env = ReferenceFreeEnvWrapper(raw_env, env_cfg.config)
        env.set_is_evaluating(True)
        obs = env.reset_all()
        for key, value in obs.items():
            dims, names, total = obs_utils.get_group_term_obs_shape_from_manager(
                raw_env.observation_manager, obs, key
            )
            env.config.obs.group_obs_dims[key] = dims
            env.config.obs.group_obs_names[key] = names
            env.config.obs.obs_dims[key] = total
            env.config.robot.algo_obs_dim_dict[key] = int(np.prod(value.shape[1:]))
        env.config.robot.actions_dim = 66
        expected_dim = int(config.algo.config.actor.backbone.module_config_dict.privileged_input_dim)
        actual_dim = int(np.prod(obs["privileged_obs"].shape[1:]))
        if actual_dim != expected_dim:
            raise ValueError(f"Checkpoint expects {expected_dim} privileged inputs, environment produced {actual_dim}")
        policy = custom_instantiate(
            config.algo.config.actor, env_config=env.config, algo_config=config.algo.config,
            module_dim_dict=config.algo.config.get("module_dim", {}), _resolve=False,
        ).to(env.device)
        checkpoint = torch.load(config.checkpoint, map_location=env.device, weights_only=False)
        state_dict = checkpoint.get("actor_model_state_dict", checkpoint.get("policy_state_dict"))
        if state_dict is None:
            raise ValueError("Checkpoint has neither actor_model_state_dict nor policy_state_dict")
        policy.load_state_dict(state_dict, strict=True)
        command = raw_env.command_manager.get_term("motion")
        carry_model = None
        if config.algo.config.get("carry_reward_value", False):
            carry = checkpoint.get("carry_reward_value")
            if carry is None:
                raise ValueError("Checkpoint is missing CarryRewardValue weights and observation layout")
            env.carry_observation = IsaacCarryObservation(env, carry["layout"]["body_names"], task=command.task)
            carry_model = CarryRewardValue().to(env.device).eval()
            carry_model.load_state_dict(carry["models"])
            gamma = float(config.algo.config.gamma)
            if show_reward_value:
                carry_window = _CarryRewardValueWindow(env.num_envs)
        del checkpoint, state_dict
        policy.eval()
        steps = 0
        with torch.inference_mode():
            while simulation_app.is_running():
                policy.init_rollout()
                actions = policy.rollout(obs_dict=obs)
                obs, _, dones, info = env.step({
                    "actions": policy.action_mean.detach(),
                    "obs_dict": actions["obs_dict"],
                    "action_mode": "direct_latent",
                })
                if carry_model is not None:
                    reward, value = carry_model(info["carry_reward_input"]).unbind(dim=-1)
                    next_value = carry_model.value(env.carry_observation.observe()).squeeze(-1)
                    # Done environments have already reset. Use the PPO timeout correction for truncations.
                    bootstrap_value = next_value.masked_fill(dones.bool(), 0.0)
                    bootstrap_value = torch.where(info["time_outs"], value, bootstrap_value)
                    advantage = reward + gamma * bootstrap_value - value
                    predictions = torch.stack((reward, value, advantage), dim=-1).cpu().numpy()
                    carry_predictions.append(predictions)
                    if carry_window is not None:
                        carry_window.update(steps + 1, predictions)
                for result in command.results:
                    env_id = result["env_id"]
                    if config.get("run_once", False) and env_id in completed:
                        continue
                    results.append(result)
                    completed.add(env_id)
                    logger.info(
                        "env={} object={} result={} distance={:.3f}m time={:.2f}s",
                        env_id, result["object_key"], result["termination_reason"],
                        result["final_distance"], result["elapsed_seconds"],
                    )
                command.results.clear()
                steps += 1
                if config.get("run_once", False) and len(completed) == env.num_envs:
                    break
                if config.get("max_render_steps", 0) and steps >= config.max_render_steps:
                    break
    finally:
        if carry_window is not None:
            carry_window.close()
        report_path.parent.mkdir(parents=True, exist_ok=True)
        if carry_predictions:
            output_dir.mkdir(parents=True, exist_ok=True)
            predictions = np.stack(carry_predictions)
            np.savez(
                output_dir / "reward_value.npz",
                reward=predictions[..., 0],
                value=predictions[..., 1],
                advantage=predictions[..., 2],
            )
        successes = sum(result["success"] for result in results)
        with report_path.open("w", encoding="utf-8") as stream:
            json.dump({
                "checkpoint": str(config.checkpoint),
                "success_threshold": float(config.reference_free.success_threshold),
                "num_envs": int(config.num_envs),
                "complete": len(completed) == int(config.num_envs),
                "successes": successes,
                "episodes": results,
            }, stream, indent=2, ensure_ascii=False)
        logger.info("Reference-free success: {}/{}; report: {}", successes, len(results), report_path)
        if env is not None:
            raw_env.command_manager.get_term("motion").set_debug_vis(False)
            env.end_render_results()
        raw_env.close()
