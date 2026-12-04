"""Check a reference grasp with a prescribed G1 body, dynamic fingers and a free laptop.

This fixture measures whether an authored reach can transfer force to the lid.
The student is evaluated separately by gear_sonic.laptop_eval.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from gear_sonic.utils.laptop_fingers import binary_commands


def trial_data(path, dt):
    metadata = json.loads(path.with_name("template.json").read_text())
    with np.load(path) as ref:
        t = ref["timestamps"]
        time = np.minimum(np.arange(round(t[-1]/dt)+1)*dt, t[-1])
        def interpolate(values):
            return np.stack([np.interp(time,t,c) for c in values.T], axis=1)
        q = interpolate(ref["dof"])
        xyz = interpolate(ref["root_trans_offset"])
        rotation = Slerp(t, Rotation.from_quat(ref["root_rot"]))(time)
        av = (rotation[1:]*rotation[:-1].inv()).as_rotvec()/dt
        states = np.c_[xyz,rotation.as_quat()[:,[3,0,1,2]],np.gradient(xyz,dt,axis=0),np.vstack([av,av[-1]])]
        stages = dict(zip(ref["stage_names"].tolist(), ref["stage_frames"].tolist()))
        pre = stages["pregrasp"]
        return dict(path=path,asset=str(ref["asset"]),names=ref["dof_names"].tolist(),
            q=q,qd=np.gradient(q,dt,axis=0),root=states,
            hand=binary_commands(ref)[np.searchsorted(t,time,side="right")-1],
            initial_travel=ref.get("finger_travel",ref["hand_closure"])[0],
            initial_angle=ref["hinge_angle_rad"][0],base=metadata["base"],grip=metadata["grip"],
            hinge=(np.asarray(metadata["hinge"])-metadata["base"]).tolist(),
            stance=(ref["root_trans_offset"][pre,:2]-metadata["hinge"][:2]).tolist(),
            stance_alignment=metadata.get("stance_alignment","oblique"),
            mode=metadata.get("mode", "close_only"),
            single_stroke="near_closed_hold" in stages,
            ts=t,expected=ref["expected_angle_rad"])


def replay_batch(env, manager, trials, fixture_hash, offline_ground=False):
    import torch
    from gear_sonic.envs.manager_env.laptop_task import TIP_LINKS

    print(f"Resetting fixture for {len(trials)} environments",flush=True)
    env._finger_primitive_actions_raw = None
    env.reset()
    task = env.command_manager.get_term("motion")
    robot = task.robot
    def tensor(values):
        return torch.as_tensor(np.asarray(values),device=env.device,dtype=torch.float32)
    def field(name):
        return tensor([trial[name] for trial in trials])
    lengths = [len(trial["q"]) for trial in trials]
    steps = max(lengths)
    def timeline(name):
        # Shorter trials keep their final pose until the batch finishes; export
        # only samples within each original trajectory's timestamp range.
        return tensor(np.stack([np.pad(trial[name],((0,steps-length),(0,0)),mode="edge")
                                for trial,length in zip(trials,lengths)],axis=1))
    task.grip[:], task.hinge[:], task.stance_offset[:] = field("grip"), field("hinge"), field("stance")
    task.reset_laptop_scene(field("base"), field("initial_angle"), task.env_ids)
    states = timeline("root")
    states[:,:,:3] += env.scene.env_origins
    body_q, body_qd, travel = timeline("q"), timeline("qd"), timeline("hand")
    body_ids = robot.find_joints(trials[0]["names"],preserve_order=True)[0]
    term = env.action_manager.get_term("joint_pos")
    initial_travel = field("initial_travel")
    finger_ids, commands, initial_angles = [], [], []
    for j,(ids,opening,closing) in enumerate(task.hands):
        mapping = manager.finger_primitive.primitive_action_map[("left","right")[j]]
        u = travel[:,:,j:j+1].clamp(0,1)
        if mapping.get("mode","discrete") == "discrete":
            u = (u >= .5).float()
        finger_ids.extend(ids)
        commands.append(torch.lerp(opening,closing,u)*term._scale[:,ids]+term._offset[:,ids])
        initial_angles.append(torch.lerp(opening,closing,initial_travel[:,j:j+1])*term._scale[:,ids]+term._offset[:,ids])
    initial = torch.cat(initial_angles,dim=-1)
    robot.write_joint_state_to_sim(initial, torch.zeros_like(initial), joint_ids=finger_ids)
    hand_q = torch.cat(commands,dim=-1)
    frames = {}
    substep_forces = []
    substep_angles = []
    print(f"Replaying {steps} physics steps for {trials[0]['path'].parent.name}",flush=True)
    for i in range(steps):
        robot.write_root_state_to_sim(states[i])
        robot.write_joint_state_to_sim(body_q[i],body_qd[i],joint_ids=body_ids)
        robot.set_joint_position_target(body_q[i],joint_ids=body_ids)
        robot.set_joint_position_target(hand_q[i],joint_ids=finger_ids)
        env.scene.write_data_to_sim()
        env.sim.step(render=False)
        env.scene.update(env.physics_dt)
        substep_forces.append(env.scene["lid_contacts"].data.force_matrix_w[:,0].clone())
        substep_angles.append(task.laptop.data.joint_pos[:,0].clone())
        if (i+1) % env.cfg.decimation:
            continue
        env.common_step_counter += 1
        env._finger_primitive_actions_raw = 2 * travel[i] - 1
        task.measure()
        frame = task.snapshot()
        frame["finger_command"] = travel[i]
        frame["finger_target_rad"] = hand_q[i]
        for name,value in frame.items():
            frames.setdefault(name,[]).append(value)
        if (i+1) % (100*env.cfg.decimation)==0:
            print(f"Contact fixture step {i+1}/{steps}",flush=True)
    data = {name: torch.stack(values).cpu().numpy() for name,values in frames.items()}
    physics_forces = torch.stack(substep_forces).cpu().numpy()
    physics_angles = torch.stack(substep_angles).cpu().numpy()
    saved = set()
    for idx,trial in enumerate(trials):
        path = trial["path"]
        if path in saved:
            continue
        saved.add(path)
        n = lengths[idx]//env.cfg.decimation
        ts = np.arange(1,n+1)*env.step_dt
        trace = {name:values[:n,idx] for name,values in data.items()}
        np.savez_compressed(path.with_name("contact_fixture.npz"),**trace,fps=1/env.step_dt,timestamps=ts,
            physics_timestamps=np.arange(1,lengths[idx]+1)*env.physics_dt,
            physics_finger_forces_w=physics_forces[:lengths[idx],idx],physics_angle_rad=physics_angles[:lengths[idx],idx],
            asset=trial["asset"],dof_names=robot.joint_names,kind="physical_rollout",force_links=TIP_LINKS)
        report = dict(reference=str(path), reference_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            usd_sha256=hashlib.sha256((Path(manager.laptop_usd_dir)/(trial["asset"]+".usda")).read_bytes()).hexdigest(),
            fixture_sha256=fixture_hash, control_hz=1/env.step_dt, physics_hz=1/env.physics_dt,
            device=str(env.device), ground="local_physx_plane" if offline_ground else "isaac_ground_asset",
            scene_seed=env.cfg.seed, batch_size=env.num_envs, batch_env_index=idx,
            replicate_physics=env.cfg.scene.replicate_physics,
            env_origin_xyz=env.scene.env_origins[idx].cpu().tolist(),
            finger_mode=manager.finger_primitive.primitive_action_map.right.get("mode","discrete"),
            gap_to_expected_deg=float(abs(np.rad2deg(trace["hinge_angle_rad"]-np.interp(
                ts,trial["ts"],trial["expected"]))).max()), pinch_frames=int(trace["pinch"].sum()),
            pinched_before_close=bool(trace["grasped"].any()), final_angle_deg=float(np.rad2deg(trace["hinge_angle_rad"][-1])),
            max_base_shift_m=float(trace["base_shift_m"].max()),success=bool(trace["success"].any()),
            left_contact=bool(trace["used_left"].any()))
        if solver_iterations := manager.get("laptop_solver_iterations"):
            report["laptop_solver_iterations"] = list(solver_iterations)
        path.with_name("contact_fixture.json").write_text(json.dumps(report,indent=2))
        print(json.dumps(report),flush=True)


def inspect(args):
    from hydra import compose, initialize_config_dir
    from isaaclab.envs import ManagerBasedRLEnv
    from omegaconf import OmegaConf
    from gear_sonic.trl.utils.common import custom_instantiate
    from gear_sonic.utils.config_utils import register_rl_resolvers

    files = [args.reference]
    package = Path(__file__).parent
    digest = hashlib.sha256()
    digest.update(f"scene_seed={args.seed}/separate_physics={args.separate_physics}"
                  f"/device={args.device}/offline_ground={args.offline_ground}".encode())
    if args.laptop_solver_iterations is not None:
        digest.update(f"/laptop_solver_iterations={args.laptop_solver_iterations}".encode())
    for file in (Path(__file__), package/"envs/manager_env/laptop_env.py",
                 package/"envs/manager_env/laptop_task.py", package/"envs/manager_env/robots/g1.py",
                 package/"config/exp/manager/universal_token/distill/laptop_close_only.yaml"):
        digest.update(file.name.encode())
        digest.update(file.read_bytes())
    if args.reference.is_dir():
        if not args.asset:
            raise ValueError("Select an asset for directory evaluation")
        files = sorted(args.reference.glob(args.asset+"_*/reference.npz"))
        if args.first_seed is not None or args.last_seed is not None:
            first = args.first_seed if args.first_seed is not None else -float("inf")
            last = args.last_seed if args.last_seed is not None else float("inf")
            files = [p for p in files if first<=json.loads(p.with_name("template.json").read_text())["seed"]<=last]
        if not files:
            raise ValueError("No generated references in "+str(args.reference))
        digest.update((args.usd_dir/(args.asset+".usda")).read_bytes())
        fixture_hash = digest.hexdigest()
        pending = []
        for p in files:
            done = p.with_name("contact_fixture.json")
            info = json.loads(done.read_text()) if done.exists() else {}
            if (info.get("reference_sha256") != hashlib.sha256(p.read_bytes()).hexdigest()
                    or info.get("fixture_sha256") != fixture_hash or not p.with_name("contact_fixture.npz").is_file()):
                pending.append(p)
        files = pending
        if not files:
            return
    else:
        with np.load(args.reference) as ref:
            digest.update((args.usd_dir/(str(ref["asset"])+".usda")).read_bytes())
        fixture_hash = digest.hexdigest()
    register_rl_resolvers()
    with initialize_config_dir(config_dir=str(Path(__file__).parent / "config"),version_base="1.1"):
        cfg = compose(config_name="base",overrides=["+exp=manager/universal_token/distill/laptop_close_only"])
    cfg.num_envs = min(args.batch_size,len(files))
    cfg.experiment_dir = str(files[0].parent)
    manager = cfg.manager_env.config
    OmegaConf.set_struct(manager,False)
    manager.laptop_independent = True
    manager.laptop_offline_ground = args.offline_ground
    if args.laptop_solver_iterations is not None:
        manager.laptop_solver_iterations = args.laptop_solver_iterations
    first = trial_data(files[0],float(manager.sim_dt))
    key = first["asset"]
    manager.laptop_assets = [key]
    manager.laptop_single_stroke = first["single_stroke"]
    manager.laptop_mode = first["mode"]
    manager.laptop_usd_dir = str(args.usd_dir)
    geometry_keys = ("hinge","grip","stance","stance_alignment")
    manager.laptop_geometry = {key:{name:first[name] for name in geometry_keys}}
    manager.pregrasp_pose = dict(root_wxyz=first["root"][0,:7].tolist(),
        body_rad=dict(zip(first["names"],first["q"][0].tolist())),finger_travel=first["initial_travel"].tolist())
    if args.device == "cpu":
        # On CPU PhysX the tabletop stays at its spawned height. Open the
        # fixture at the requested height before the first simulation step.
        heights = [json.loads(p.with_name("template.json").read_text())["base"][2] for p in files]
        if not np.allclose(heights, first["base"][2], rtol=0., atol=1e-6):
            raise ValueError("Run CPU tabletop fixtures at one height per invocation")
        manager.laptop_fixture_start = dict(base=first["base"], angle_rad=float(first["initial_angle"]))
    env_cfg = custom_instantiate(cfg.manager_env)
    env_cfg.sim.device = args.device
    env_cfg.seed = args.seed
    if args.separate_physics:
        env_cfg.scene.replicate_physics = False
    print(f"Building {cfg.num_envs} Isaac fixture environments for {key} on {args.device}",flush=True)
    env = ManagerBasedRLEnv(cfg=env_cfg)
    print("Fixture scene ready",flush=True)
    try:
        for start in range(0,len(files),env.num_envs):
            batch = [trial_data(p,env.physics_dt) for p in files[start:start+env.num_envs]]
            if any(t["asset"]!=key or t["names"]!=first["names"] for t in batch):
                raise ValueError("Every trial in a batch must use the same laptop and robot")
            if any(t["stance_alignment"]!=first["stance_alignment"] for t in batch):
                raise ValueError("Every trial in the fixture must use the same stance alignment")
            if any((t["mode"], t["single_stroke"]) != (first["mode"], first["single_stroke"]) for t in batch):
                raise ValueError("Every trial in the fixture must use the same task and closing sequence")
            batch += [batch[-1]] * (env.num_envs-len(batch))
            replay_batch(env,manager,batch,fixture_hash,args.offline_ground)
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference",type=Path)
    p.add_argument("--usd-dir",type=Path,required=True)
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--seed",type=int,default=0,help="Isaac scene seed recorded with each measured contact trace")
    p.add_argument("--separate-physics",action="store_true",
                   help="Import each environment's USD physics directly instead of replicating the first articulation")
    p.add_argument("--laptop-solver-iterations", type=int, nargs=2, metavar=("POSITION", "VELOCITY"),
                   help="Use the same laptop articulation solver iterations as policy training")
    p.add_argument("--offline-ground", action="store_true",
                   help="Use a local PhysX ground plane with the configured friction")
    p.add_argument("--asset",choices=("00006","00014","00015"))
    p.add_argument("--first-seed",type=int,help="First seed to verify in a published batch, inclusive")
    p.add_argument("--last-seed",type=int,help="Last seed to verify in a published batch, inclusive")
    p.add_argument("--batch-size",type=int,default=16)
    args = p.parse_args()
    if args.batch_size < 1:
        p.error("--batch-size must be positive")
    if args.first_seed is not None and args.last_seed is not None and args.first_seed>args.last_seed:
        p.error("--first-seed must not exceed --last-seed")
    args.reference, args.usd_dir = args.reference.resolve(), args.usd_dir.resolve()
    from isaaclab.app import AppLauncher
    sys.argv = sys.argv[:1]
    app = AppLauncher(headless=True, device=args.device).app
    try:
        inspect(args)
    except Exception:
        import os
        import traceback
        traceback.print_exc()
        # Some Kit versions exit directly from close() and mask the error code.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    finally:
        app.close()
