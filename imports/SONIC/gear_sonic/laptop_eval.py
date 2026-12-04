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
import traceback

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


def rise_before_grasp_deg(angles_rad, grasped, initial_rad):
    first = np.flatnonzero(grasped)
    before = angles_rad[:first[0]+1] if len(first) else angles_rad
    return float(np.rad2deg(before.max()-initial_rad))


def check_sector_starts(values, root, quat_wxyz, base, station, table_height, angle_rad):
    """Verify the held-out scene using the live articulation and table state."""
    toward = station-root[:, :2]
    radius = np.linalg.norm(toward, axis=1)
    bearing = np.arctan2(toward[:, 1], toward[:, 0])
    w,x,y,z = quat_wxyz.T
    yaw = np.arctan2(2.*(w*z+x*y), 1.-2.*(y*y+z*z))
    yaw_error = yaw-bearing-np.deg2rad(6.*(2.*values[:, 6]-1.))
    errors = dict(
        base_xy_m=float(np.max(np.abs(base[:, :2]-(values[:, :2]-.5)*.1))),
        height_m=float(np.max(np.abs(table_height-(.7+.1*values[:, 2])))),
        radius_m=float(np.max(np.abs(radius-np.sqrt(1.+3.*values[:, 4])))),
        bearing_deg=float(np.max(np.abs(np.rad2deg(bearing)-75.*(2.*values[:, 5]-1.)))),
        heading_deg=float(np.max(np.abs(np.rad2deg(np.arctan2(np.sin(yaw_error),np.cos(yaw_error)))))),
        opening_deg=float(np.max(np.abs(np.rad2deg(angle_rad)-(60.+30.*values[:, 3])))))
    if any(value > (.0005 if name.endswith("_m") else .1) or not np.isfinite(value)
           for name,value in errors.items()):
        raise ValueError(f"Independent sector reset differs from requested held-out case: {errors}")
    return errors


def verified_base_checkpoint(contract, override):
    base = Path(contract["base_checkpoint"])
    if override is not None:
        base = override
    elif not base.is_file():
        # A downloaded run still records its original container mount.
        base = Path(__file__).resolve().parents[1] / "models/sonic_manipulation_base/last.pt"
    base = base.resolve()
    with base.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != contract["base_sha256"]:
            raise ValueError("The decoder checkpoint differs from the training bundle")
    return base


def read_scene_geometry(path, assets):
    geometry = json.loads(path.read_text())
    if not isinstance(geometry, dict) or set(geometry) != set(assets):
        raise ValueError("Scene geometry must contain the three calibrated laptop assets")
    for asset, scene in geometry.items():
        for key, size in (("hinge", 3), ("grip", 3), ("stance", 2)):
            values = np.asarray(scene[key], dtype=float)
            if values.shape != (size,) or not np.isfinite(values).all():
                raise ValueError(f"Invalid {key} for laptop {asset}")
        if scene.get("stance_alignment") != "front":
            raise ValueError(f"Scene geometry must describe the front operating stance for {asset}")
        stations = np.asarray(scene.get("stations", []), dtype=float)
        if stations.size and (stations.ndim != 2 or stations.shape[1] != 4 or not np.isfinite(stations).all()):
            raise ValueError(f"Invalid height, angle and station entries for {asset}")
    return geometry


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
        assets = ["00006", "00014", "00015"]
        geometry = read_scene_geometry(args.scene_geometry, assets) if args.scene_geometry is not None else None
        contract = dict(assets=assets, geometry=geometry, pregrasp_pose=None)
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
        manager.action_transform_module_checkpoint = str(verified_base_checkpoint(contract,args.base_checkpoint))
    args.out.mkdir(parents=True, exist_ok=True)
    sys.argv = sys.argv[:1]
    launcher = AppLauncher(headless=True, device=args.device)
    try:
        evaluate(cfg, args, cases)
    except Exception:
        traceback.print_exc()
        raise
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
        # The initial observation and first applied actuator command form a
        # small parity example for running the same checkpoint in another backend.
        reset_inputs = {f"reset_{name}": obs[name].detach().cpu().numpy().copy()
                        for name in ("proprio_obs", "privileged_obs", "policy_atm")}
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
            checkpoint_iteration = getattr(checkpoint.get("state"), "global_step", None)
            del checkpoint
        task = raw_env.command_manager.get_term("motion")
        origin = raw_env.scene.env_origins
        start_position = (task.robot.data.root_pos_w-origin).detach().cpu().numpy().copy()
        start_base = (task.laptop.data.root_pos_w-origin).detach().cpu().numpy().copy()
        station = start_base[:,:2]+(task.hinge[:,:2]+task.stance_offset).cpu().numpy()
        initial_angle = task.laptop.data.joint_pos[:,0].cpu().numpy().copy()
        sector_errors = None
        if task.mode == "walk_close":
            heights = (task.table.data.root_pos_w[:,2]-origin[:,2]+.02).cpu().numpy()
            sector_errors = check_sector_starts(np.repeat(cases,len(task.asset_ids),axis=0),start_position,
                task.robot.data.root_quat_w.cpu().numpy(),start_base,station,heights,initial_angle)
        dt = raw_env.step_dt
        active = set(range(env.num_envs))
        frames = {}
        results = []
        max_steps = raw_env.max_episode_length + 1 if policy is not None else 8
        action_key = "actions" if args.sample_actions else "action_mean"
        record_decoder_input = getattr(args, "record_decoder_input", False)
        with torch.inference_mode():
            for step in range(max_steps):
                if policy is None:
                    action = torch.zeros((env.num_envs,66), device=env.device)
                    action[:, -2:] = -1
                else:
                    policy.init_rollout()
                    policy_output = policy.rollout(obs_dict=obs)
                    action = policy_output[action_key]
                decoder_input = {}
                if record_decoder_input:
                    decoder_input = dict(
                        decoder_obs_before_action=obs["policy_atm"].clone(),
                        decoder_anchor_wxyz_before_action=task.robot.data.body_quat_w[:, task.robot_anchor_body_index].clone(),
                    )
                obs, _, done, info = env.step(dict(actions=action, obs_dict=obs, action_mode="direct_latent"))
                sample = {**task.trace, **decoder_input, "student_action": action, "applied_joint_action": info["env_actions"]}
                if args.sample_actions:
                    sample["finger_action_mean"] = policy_output["action_mean"][:, -2:]
                    sample["finger_action_std"] = policy_output["action_sigma"][:, -2:]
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
                    if sector_errors is not None:
                        height = .7 + .1 * cases[case_id, 2]
                        difference = np.abs(trace["table_height"] - height)
                        if not np.isfinite(difference).all() or difference.max() > .0005:
                            raise RuntimeError(f"Table height changed during {key} case {case_id}")
                    last = {name: a[-1] for name, a in trace.items()}
                    rise = rise_before_grasp_deg(trace["hinge_angle_rad"], trace["grasped"], initial_angle[i])
                    aperture_preserved = rise <= 3.
                    if args.check_scene:
                        reason = "scene_check"
                    elif not aperture_preserved:
                        reason = "premature_opening"
                    elif last["success"]:
                        reason = "closed"
                    elif last["used_left"]:
                        reason = "left_hand_contact"
                    elif not last["standing"]:
                        reason = "fall"
                    elif not last["supported"] or last["base_shift_m"]>.16:
                        reason = "base_displaced"
                    elif last.get("premature_closure", False):
                        reason = "premature_closure"
                    elif last.get("premature_opening", False):
                        reason = "premature_opening"
                    elif info["time_outs"][i]:
                        stages = ("approached", "grasped", "finished_under_load") if task.single_stroke else (
                            "approached", "grasped", "released", "second_press")
                        missing = next((field for field in stages if not last[field]), "stable_close")
                        reason = "timeout_before_"+missing
                    else:
                        reason = "invalid_state"
                    file = args.out / f"{key}_{case_id:03d}.npz"
                    hold_steps = int(np.ceil(.5/dt))
                    final_angles = trace["hinge_angle_rad"][-hold_steps:]
                    angle_held_at_end = len(final_angles)==hold_steps and np.all(
                        (final_angles<=np.deg2rad(10.)) & (final_angles>=-.035))
                    np.savez_compressed(file, **trace, fps=1/dt, timestamps=np.arange(1,step+2)*dt,
                        **{name: values[i] for name,values in reset_inputs.items()},
                        asset=key, dof_names=task.robot.joint_names, force_links=TIP_LINKS, reason=reason,
                        kind="physical_rollout", case_values=cases[case_id], seed=args.seed,
                        initial_angle_rad=initial_angle[i], initial_root_xyz=start_position[i],
                        initial_base_xyz=start_base[i], operating_station_xy=station[i])
                    results.append(dict(asset=key, case=case_id, reason=reason, trace=file.name,
                        approached=bool(trace["approached"].any()),
                        grasped=bool(trace["grasped"].any() and aperture_preserved),
                        released=bool(trace["released"].any() and aperture_preserved),
                        second_press=bool(trace["second_press"].any() and aperture_preserved),
                        rise_before_grasp_deg=rise, initial_aperture_preserved=aperture_preserved,
                        angle_held_at_end=bool(angle_held_at_end),
                        success=(reason == "closed"), final_deg=float(np.rad2deg(last["hinge_angle_rad"]))))
                    if task.single_stroke:
                        results[-1]["opened_after_withdrawal"] = bool(last["opened_after_withdrawal"]
                                                                      and aperture_preserved)
                    if "settled_after_open" in last:
                        results[-1]["settled_after_open"] = bool(last["settled_after_open"] and aperture_preserved)
                if not active:
                    break
                if (step+1)%100==0:
                    print(f"Independent rollout step {step+1}/{max_steps}, "
                          f"{len(active)}/{env.num_envs} episodes active",flush=True)
        summary = {}
        phases = ("approached", "grasped", "released", "angle_held_at_end", "success")
        phases += ("opened_after_withdrawal",) if task.single_stroke else ("second_press",)
        if task.pose_completion_reward:
            phases += ("settled_after_open",)
        for asset in task.asset_ids:
            rows = [r for r in results if r["asset"] == asset]
            counts = {k: sum(row[k] for row in rows) for k in phases}
            summary[asset] = dict(cases=len(rows), **counts,
                rates={k: count/len(rows) for k,count in counts.items()},
                failures=dict(Counter(r["reason"] for r in rows if not r["success"])))
        report = dict(seed=args.seed, checkpoint=str(args.checkpoint) if policy else None,
                      scene_check=args.check_scene, demonstrations_loaded=task.bank is not None,
                      teacher_observation_present="teacher_features" in obs,
                      closing_sequence="single_stroke" if task.single_stroke else "return_press",
                      by_asset=summary, episodes=results)
        if args.checkpoint:
            report["checkpoint_sha256"] = checkpoint_sha256
            if checkpoint_iteration is not None:
                report["checkpoint_iteration"] = int(checkpoint_iteration)
            report["action_selection"] = "sampled" if args.sample_actions else "mean"
        if sector_errors is not None:
            report["max_sector_reset_error"] = sector_errors
        if (args.checkpoint and task.mode=="walk_close" and args.cases_per_asset==100
                and set(task.asset_ids)=={"00006","00014","00015"}):
            report["full_holdout_passed"] = all(row["cases"]==100 and row["success"]>=80
                                               for row in summary.values())
        (args.out / "evaluation.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        print(json.dumps(summary), flush=True)
    finally:
        raw_env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--checkpoint", type=Path)
    group.add_argument("--check-scene", action="store_true", help="Eight steps with an open hand for integration checks")
    parser.add_argument("--scene-geometry", type=Path,
                        help="Use saved scene-only calibration for a front-stance --check-scene run")
    parser.add_argument("--base-checkpoint", type=Path)
    parser.add_argument("--usd-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cases-per-asset", type=int, default=1)
    parser.add_argument("--seed", type=int, default=721034)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--sample-actions", action="store_true",
                        help="Diagnose exploration by sampling from the checkpoint's action distribution")
    parser.add_argument("--record-decoder-input", action="store_true",
                        help="Save the raw decoder input and anchor orientation before every executed student action")
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.usd_dir = args.usd_dir.resolve()
    if args.cases_per_asset < 1:
        parser.error("--cases-per-asset must be positive")
    if args.scene_geometry is not None and not args.check_scene:
        parser.error("--scene-geometry requires --check-scene; policy runs use the checkpoint geometry")
    if args.sample_actions and not args.checkpoint:
        parser.error("--sample-actions requires --checkpoint")
    if args.record_decoder_input and not args.checkpoint:
        parser.error("--record-decoder-input requires --checkpoint")
    run(args)
