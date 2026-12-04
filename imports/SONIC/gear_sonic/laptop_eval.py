"""Run an independent no-reference laptop evaluation from a SONIC checkpoint.

From imports/SONIC run python -m gear_sonic.laptop_eval --checkpoint <last.pt>
--usd-dir <laptop-usd-directory> --out <result-directory> --cases-per-asset 100.
"""
import argparse
from collections import Counter
import hashlib
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
from omegaconf import OmegaConf


def evaluation_cases(count, seed):
    rng = np.random.default_rng(seed)
    cases = rng.random((count, 7))
    # Each full 100-case split explicitly exercises sector, height and angle extremes.
    corners = list(product((0., 1.), repeat=4))
    if count >= len(corners):
        for i, (distance, bearing, height, aperture) in enumerate(corners):
            cases[i] = [distance, bearing, height, aperture, distance, bearing, float(i % 2)]
    return cases


def run(args):
    from isaaclab.app import AppLauncher
    from gear_sonic.utils.config_utils import register_rl_resolvers

    register_rl_resolvers()
    if args.checkpoint:
        root = args.checkpoint.parent
        contract = json.loads((root / "laptop_io.json").read_text())
        for key,digest in contract.get("usd_sha256",{}).items():
            if hashlib.sha256((args.usd_dir/(key+".usda")).read_bytes()).hexdigest()!=digest:
                raise ValueError(f"Evaluation articulation differs from the checkpoint for {key}")
        cfg = OmegaConf.load(root / "config.yaml")
        cfg.experiment_dir = str(root)
    else:
        from hydra import compose, initialize_config_dir
        with initialize_config_dir(config_dir=str(Path(__file__).parent / "config"), version_base="1.1"):
            cfg = compose(config_name="base", overrides=[
                "+exp=manager/universal_token/distill/laptop_walk_close"])
        contract = dict(assets=["00006", "00014", "00015"], geometry=None, pregrasp_pose=None)
        cfg.experiment_dir = str(args.out)
    cfg.headless = True
    cfg.seed = args.seed
    cfg.num_envs = args.cases_per_asset * len(contract["assets"])
    manager = cfg.manager_env.config
    OmegaConf.set_struct(manager, False)
    manager.laptop_independent = True
    manager.laptop_assets = contract["assets"]
    manager.laptop_geometry = contract["geometry"]
    manager.laptop_usd_dir = str(args.usd_dir)
    manager.reference_directory = "/__demonstrations_disconnected__"
    manager.pregrasp_pose = contract["pregrasp_pose"]
    manager.capture_laptop_rollout = True
    manager.headless = True
    manager.experiment_dir = str(args.out)
    cases = evaluation_cases(args.cases_per_asset, args.seed)
    manager.laptop_evaluation_cases = np.repeat(cases, len(contract["assets"]), axis=0).tolist()
    if args.checkpoint:
        base = args.base_checkpoint or Path(contract["base_checkpoint"])
        with base.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != contract["base_sha256"]:
                raise ValueError("The decoder checkpoint differs from the training bundle")
        manager.action_transform_module_checkpoint = str(base)
    args.out.mkdir(parents=True, exist_ok=True)
    sys.argv = sys.argv[:1]
    launcher = AppLauncher(headless=True, device=args.device)
    try:
        evaluate(cfg, args, cases)
    finally:
        launcher.app.close()


def evaluate(cfg, args, cases):
    import torch
    from isaaclab.envs import ManagerBasedRLEnv
    from gear_sonic.envs.manager_env.laptop_env import LaptopWrapper
    from gear_sonic.envs.manager_env.laptop_task import TIP_LINKS
    from gear_sonic.trl.utils.common import custom_instantiate
    from gear_sonic.utils.common import seeding
    from gear_sonic.utils.obs_utils import get_group_term_obs_shape_from_manager

    seeding(cfg.seed)
    env_cfg = custom_instantiate(cfg.manager_env)
    env_cfg.seed = cfg.seed
    env_cfg.sim.device = args.device
    raw_env = ManagerBasedRLEnv(cfg=env_cfg)
    try:
        env = LaptopWrapper(raw_env, env_cfg.config)
        env.set_is_evaluating(True)
        obs = env.reset()
        if "teacher_features" in obs or raw_env.command_manager.get_term("motion").bank is not None:
            raise RuntimeError("Independent scene opened the teacher path")
        if obs["privileged_obs"].shape[1:] != (29,) or obs["proprio_obs"].shape[1:] != (5,161):
            raise ValueError("Student input schema mismatch")
        policy = None
        if args.checkpoint:
            for group in raw_env.observation_space:
                dims, names, total = get_group_term_obs_shape_from_manager(raw_env.observation_manager, obs, group)
                key = {"policy": "actor_obs", "critic": "critic_obs"}.get(group, group)
                env.config.obs.group_obs_dims[group] = dims
                env.config.obs.group_obs_names[group] = names
                env.config.obs.obs_dims[key] = total
                env.config.robot.algo_obs_dim_dict[key] = total
            env.config.robot.actions_dim = 66
            policy = custom_instantiate(cfg.algo.config.actor, env_config=env.config, algo_config=cfg.algo.config,
                                        module_dim_dict=cfg.algo.config.get("module_dim", {}), _resolve=False)
            with args.checkpoint.open("rb") as stream:
                checkpoint_sha256 = hashlib.file_digest(stream,"sha256").hexdigest()
                stream.seek(0)
                checkpoint = torch.load(stream, map_location=env.device, weights_only=False)
            policy.to(env.device).load_state_dict(checkpoint["policy_state_dict"], strict=True)
            policy.eval()
            del checkpoint
        task = raw_env.command_manager.get_term("motion")
        origin = raw_env.scene.env_origins
        start_position = (task.robot.data.root_pos_w-origin).detach().cpu().numpy().copy()
        start_base = (task.start_base-origin).detach().cpu().numpy().copy()
        station = start_base[:,:2]+(task.hinge[:,:2]+task.stance_offset).cpu().numpy()
        initial_angle = task.start_angle.cpu().numpy().copy()
        dt = raw_env.step_dt
        active = set(range(env.num_envs))
        frames = {}
        results = []
        max_steps = raw_env.max_episode_length + 1 if policy is not None else 8
        with torch.inference_mode():
            for step in range(max_steps):
                if policy is None:
                    action = torch.zeros((env.num_envs,66), device=env.device)
                    action[:, -2:] = -1
                else:
                    policy.init_rollout()
                    policy.rollout(obs_dict=obs)
                    action = policy.action_mean
                obs, _, done, info = env.step(dict(actions=action, obs_dict=obs, action_mode="direct_latent"))
                sample = {**task.trace, "student_action": action}
                if all(h["mode"]=="discrete" for h in env._finger_primitive_map):
                    sample["finger_command"] = (action[:,-2:] >= 0).to(torch.uint8)
                for name, tensor in sample.items():
                    frames.setdefault(name, []).append(tensor.cpu().numpy())
                for i in np.flatnonzero(done.cpu().numpy().astype(bool) | (step+1 == max_steps)):
                    if i not in active:
                        continue
                    active.remove(i)
                    key = task.asset_ids[i % len(task.asset_ids)]
                    case_id = int(i // len(task.asset_ids))
                    trace = {name: np.stack([a[i] for a in values]) for name, values in frames.items()}
                    last = {name: a[-1] for name, a in trace.items()}
                    if args.check_scene:
                        reason = "scene_check"
                    elif last["success"]:
                        reason = "closed"
                    elif last["used_left"]:
                        reason = "left_hand_contact"
                    elif not last["standing"]:
                        reason = "fall"
                    elif not last["supported"] or last["base_shift_m"]>.16:
                        reason = "base_displaced"
                    elif info["time_outs"][i]:
                        missing = next((field for field in ("approached","grasped","released","second_press")
                                        if not last[field]), "stable_close")
                        reason = "timeout_before_"+missing
                    else:
                        reason = "invalid_state"
                    file = args.out / f"{key}_{case_id:03d}.npz"
                    np.savez_compressed(file, **trace, fps=1/dt, timestamps=np.arange(1,step+2)*dt,
                        asset=key, dof_names=task.robot.joint_names, force_links=TIP_LINKS, reason=reason,
                        kind="physical_rollout", case_values=cases[case_id], seed=args.seed,
                        initial_angle_rad=initial_angle[i], initial_root_xyz=start_position[i],
                        initial_base_xyz=start_base[i], operating_station_xy=station[i])
                    results.append(dict(asset=key, case=case_id, reason=reason, trace=file.name,
                        approached=bool(trace["approached"].any()), grasped=bool(trace["grasped"].any()),
                        released=bool(trace["released"].any()), second_press=bool(trace["second_press"].any()),
                        success=bool(last["success"]), final_deg=float(np.rad2deg(last["hinge_angle_rad"]))))
                if not active:
                    break
        summary = {}
        for asset in task.asset_ids:
            rows = [r for r in results if r["asset"] == asset]
            counts = {k: sum(row[k] for row in rows) for k in ("approached","grasped","released","second_press","success")}
            summary[asset] = dict(cases=len(rows), **counts,
                rates={k: count/len(rows) for k,count in counts.items()},
                failures=dict(Counter(r["reason"] for r in rows if not r["success"])))
        report = dict(seed=args.seed, checkpoint=str(args.checkpoint) if policy else None,
                      scene_check=args.check_scene, demonstrations_loaded=task.bank is not None,
                      teacher_observation_present="teacher_features" in obs, by_asset=summary, episodes=results)
        if args.checkpoint:
            report["checkpoint_sha256"] = checkpoint_sha256
        (args.out / "evaluation.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        print(json.dumps(summary), flush=True)
    finally:
        raw_env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--checkpoint", type=Path)
    group.add_argument("--check-scene", action="store_true", help="Eight steps with an open hand for integration checks")
    parser.add_argument("--base-checkpoint", type=Path)
    parser.add_argument("--usd-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cases-per-asset", type=int, default=1)
    parser.add_argument("--seed", type=int, default=721034)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.usd_dir = args.usd_dir.resolve()
    if args.cases_per_asset < 1:
        parser.error("--cases-per-asset must be positive")
    run(args)
