"""Check unattended hinge stability in the production Isaac walk-close scene."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np


def audit(args):
    from hydra import compose, initialize_config_dir
    from isaaclab.envs import ManagerBasedRLEnv
    from omegaconf import OmegaConf
    import torch

    from gear_sonic import laptop_eval
    from gear_sonic.trl.utils.common import custom_instantiate
    from gear_sonic.utils.config_utils import register_rl_resolvers

    # Include the two development scenes that exposed unattended GPU drift.
    affected = laptop_eval.evaluation_cases(12, 435871)[[6, 9]]
    sweep = np.array([[.5, .5, .25 * (i % 5), i / 12, 1., .5, .5] for i in range(13)])
    cases = np.concatenate((affected, sweep))
    config_dir = Path(laptop_eval.__file__).parent / "config"
    register_rl_resolvers()
    with initialize_config_dir(config_dir=str(config_dir), version_base="1.1"):
        cfg = compose(config_name="base", overrides=["+exp=manager/universal_token/distill/laptop_walk_close"])

    manager = cfg.manager_env.config
    assets = tuple(manager.laptop_assets)
    values = np.repeat(cases, len(assets), axis=0)
    cfg.num_envs = len(values)
    cfg.experiment_dir = str(args.out)
    OmegaConf.set_struct(manager, False)
    manager.experiment_dir = str(args.out)
    manager.headless = True
    manager.laptop_independent = True
    manager.laptop_usd_dir = str(args.usd_dir)
    manager.reference_directory = "/__demonstrations_disconnected__"
    manager.laptop_evaluation_cases = values.tolist()
    if args.original_solver:
        manager.laptop_solver_iterations = None

    env_cfg = custom_instantiate(cfg.manager_env)
    env_cfg.sim.device = args.device
    env_cfg.seed = 435871
    env = ManagerBasedRLEnv(cfg=env_cfg)
    try:
        env.reset()
        scene = env.scene
        laptop, robot = scene["laptop"], scene["robot"]
        table = scene["table"]

        # Leave the scene's table and laptop at their normal randomized reset.
        robot_pose = robot.data.root_state_w[:, :7].clone()
        robot_pose[:, :2] = scene.env_origins[:, :2] + robot_pose.new_tensor([-2., 1.6])
        robot.write_root_pose_to_sim(robot_pose)
        initial = laptop.data.joint_pos[:, 0].clone()
        expected = torch.deg2rad(initial.new_tensor(60 + 30 * values[:, 3]))
        table_z = scene.env_origins[:, 2] + initial.new_tensor(.7 + .1 * values[:, 2]) - .02
        if not torch.allclose(initial, expected, rtol=0., atol=1e-5):
            raise RuntimeError("Isaac reset did not apply the requested test angles")

        angles = []
        max_hand_force = torch.zeros_like(initial)
        max_table_error = (table.data.root_pos_w[:, 2] - table_z).abs()
        for _ in range(round(args.seconds / env.step_dt)):
            for _ in range(env.cfg.decimation):
                scene.write_data_to_sim()
                env.sim.step(render=False)
                scene.update(env.physics_dt)
                force = scene["lid_contacts"].data.force_matrix_w.norm(dim=-1).flatten(1).amax(1)
                torch.maximum(max_hand_force, force, out=max_hand_force)
                table_error = (table.data.root_pos_w[:, 2] - table_z).abs()
                torch.maximum(max_table_error, table_error, out=max_table_error)
            angles.append(laptop.data.joint_pos[:, 0].clone())

        angles_rad = torch.stack(angles).cpu().numpy()
        initial_rad = initial.cpu().numpy()
        drift = np.abs(np.rad2deg(angles_rad - initial_rad)).max(0)
        hand_force = max_hand_force.cpu().numpy()
        height_error = max_table_error.cpu().numpy()
        rows = [
            dict(asset=assets[i % len(assets)], case=i // len(assets),
                 initial_deg=float(np.rad2deg(initial_rad[i])), max_drift_deg=float(drift[i]),
                 max_hand_force_n=float(hand_force[i]), max_table_height_error_m=float(height_error[i]))
            for i in range(len(values))
        ]
        solver = manager.get("laptop_solver_iterations")
        passed = bool(np.isfinite(drift).all() and (drift < 3.).all() and (hand_force <= .12).all()
                      and (height_error <= .0005).all())
        report = dict(device=args.device, solver_iterations=list(solver) if solver is not None else None,
                      control_dt=env.step_dt, duration_s=len(angles) * env.step_dt,
                      max_drift_deg=float(drift.max()), max_hand_force_n=float(hand_force.max()),
                      max_table_height_error_m=float(height_error.max()),
                      cases=len(values), passed=passed)
        np.savez_compressed(args.out / "drift.npz", angles_rad=angles_rad, cases=values,
                            initial_rad=initial_rad, max_hand_force_n=hand_force,
                            max_table_height_error_m=height_error, control_dt=env.step_dt)
        (args.out / "drift.json").write_text(json.dumps({**report, "trials": rows}, indent=2, allow_nan=False))
        print(json.dumps(report, allow_nan=False), flush=True)
        return passed
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--usd-dir", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seconds", type=float, default=19.)
    parser.add_argument("--original-solver", action="store_true", help="Use the imported USD solver settings")
    args = parser.parse_args()
    if not np.isfinite(args.seconds) or args.seconds < .02:
        parser.error("--seconds must be finite and cover at least one control step")
    args.out = args.out.resolve()
    args.usd_dir = args.usd_dir.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    sys.argv = sys.argv[:1]

    from isaaclab.app import AppLauncher

    launcher = AppLauncher(headless=True, device=args.device)
    try:
        passed = audit(args)
    finally:
        launcher.app.close()
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
