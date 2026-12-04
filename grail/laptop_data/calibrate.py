"""Bench-test the passive laptop with the G1 right distal index collider in Isaac.

For each model and initial angle, measure 1 s of unsupported lid hold, then
sweep a kinematic fingertip across the outer face. This is an asset test.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def run(out, scale_source_friction=True, release_angle=3.):
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade
    from isaacsim.core.api import World
    from isaacsim.core.prims import Articulation, RigidPrim
    from isaacsim.core.utils.stage import add_reference_to_stage, get_current_stage
    from asset import ASSET_IDS, DYNAMIC_FRICTION, ROOT, STATIC_FRICTION, build

    dt = 1 / 120
    world = World(stage_units_in_meters=1., physics_dt=dt, rendering_dt=dt, device="cpu")
    stage = get_current_stage()
    tabletop = UsdGeom.Cube.Define(stage, "/World/table")
    tabletop.CreateSizeAttr(1.)
    tabletop.AddTranslateOp().Set((0, 0, .73))
    tabletop.AddScaleOp().Set((1., 2., .04))
    UsdPhysics.CollisionAPI.Apply(tabletop.GetPrim())
    material = UsdShade.Material.Define(stage, "/World/tableSurface")
    surface = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    surface.CreateStaticFrictionAttr(STATIC_FRICTION)
    surface.CreateDynamicFrictionAttr(DYNAMIC_FRICTION)
    surface.CreateRestitutionAttr(0.)
    UsdShade.MaterialBindingAPI.Apply(tabletop.GetPrim()).Bind(material, materialPurpose="physics")
    usd_dir = out / "usd"
    usd_dir.mkdir(parents=True, exist_ok=True)
    hinges = []
    positions = []
    laptops = []
    for i, key in enumerate(ASSET_IDS):
        src, = (ROOT / "data/laptop").glob("*--" + key)
        usd = usd_dir / (key + ".usda")
        hinge = build(src, usd, scale_source_friction=scale_source_friction)
        pos = np.array([0., .50 * (i - 1), .751])
        path = "/World/laptop_" + key
        add_reference_to_stage(str(usd), path)
        laptops.append(world.scene.add(Articulation(path, name="asset_" + key)))
        positions.append(pos)
        hinges.append(pos + hinge)

    robot = ROOT / "imports/SONIC/gear_sonic/data/robots/g1/g1_43dof_s3.usda"
    fingertip = UsdGeom.Xform.Define(stage, "/World/finger")
    finger_pose = fingertip.AddTranslateOp()
    finger_pose.Set((0, 0, 2))
    body = UsdPhysics.RigidBodyAPI.Apply(fingertip.GetPrim())
    body.CreateKinematicEnabledAttr(True)
    mesh = stage.DefinePrim("/World/finger/shape")
    mesh.GetReferences().AddReference(str(robot), Sdf.Path(
        "/g1_29dof_with_hand_rev_1_0/right_hand_index_1_link/visuals"))
    mesh.AddAppliedSchema("PhysxCollisionAPI")
    mesh.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(.001)
    mesh.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.)
    points = np.asarray(UsdGeom.Mesh(mesh).GetPointsAttr().Get())
    center = (points.min(0) + points.max(0)) / 2
    half_size = (points.max(0) - points.min(0)) / 2
    table_touch = [world.scene.add(RigidPrim(f"/World/laptop_{key}/lid", name="lid_" + key,
        track_contact_forces=True, contact_filter_prim_paths_expr=["/World/finger"],
        reset_xform_properties=False)) for key in ASSET_IDS]
    world.reset()
    summary = []
    for idx, (key, art) in enumerate(zip(ASSET_IDS, laptops)):
        for initial in (0., 60., 90.):
            finger_pose.Set((0, 0, 2))
            # Reset all free bases to avoid cross-trial contact.
            for i, laptop in enumerate(laptops):
                laptop.set_world_poses(positions=np.array([positions[i]]),
                                       orientations=np.array([[1., 0., 0., 0.]]))
                laptop.set_velocities(np.zeros((1, 6), dtype=np.float32))
                laptop.set_joint_velocities(np.zeros((1, 1), dtype=np.float32))
                laptop.set_joint_positions(np.deg2rad([[initial if i == idx else 0.]]))
            angles, base, contacts = [], [], []
            released = False
            for step in range(420):
                if initial and step > 120 and angles[-1] <= release_angle:
                    released = True
                if 120 <= step < 360 and initial and not released:
                    # Move the actual distal collision mesh from clear of the rim
                    # onto its outer surface and then toward the closed pose.
                    u = min(1., (step - 120) / 220.)
                    q = np.deg2rad(initial * (1 - u * u * (3 - 2*u)))
                    r = .16
                    normal = np.array([np.sin(q), 0., np.cos(q)])
                    gap = .027 * max(0., 1 - (step - 120) / 28.)
                    offset = half_size @ np.abs(normal) + gap + .001
                    tip = hinges[idx] + [-r*np.cos(q), -.105, r*np.sin(q)] + normal*offset
                    finger_pose.Set(Gf.Vec3d(*(tip - center)))
                elif step == 360 or released:
                    finger_pose.Set((0, 0, 2))
                world.step(render=False)
                angles.append(float(np.rad2deg(art.get_joint_positions()[0, 0])))
                base.append(art.get_world_poses()[0][0].copy())
                contacts.append(float(np.linalg.norm(table_touch[idx].get_contact_force_matrix(dt=dt))))
            angles, base = np.asarray(angles), np.asarray(base)
            np.savez_compressed(out / f"bench_{key}_{int(initial)}.npz",
                                time_s=np.arange(1, len(angles)+1)*dt, angle_deg=angles,
                                base_xyz=base, fingertip_force_n=contacts)
            drift = np.max(np.abs(angles[:120] - initial))
            slip = np.linalg.norm(base - positions[idx], axis=1).max()
            result = dict(asset=key, initial_deg=initial, release_angle_deg=release_angle,
                          scaled_source_friction=scale_source_friction, idle_drift_deg=float(drift),
                          last_half_second_max_deg=float(angles[-60:].max()),
                          base_excursion_m=float(slip), peak_finger_n=max(contacts))
            retained = (float(np.abs(angles[-60:] - release_angle).max()) <= 3.
                        if initial and release_angle>10 else float(np.abs(angles[-60:]).max()) <= 10.)
            result["passed"] = bool(drift < 2 and slip < .025 and retained and
                                    (not initial or max(contacts) > .1))
            summary.append(result)
            print(result, flush=True)
    (out / "bench.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    return all(row["passed"] for row in summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--release-angle",type=float,default=3.)
    parser.add_argument("--scale-source-friction", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True, "active_gpu": args.gpu,
                         "multi_gpu": False, "disable_viewport_updates": True})
    try:
        passed = run(args.out.resolve(),args.scale_source_friction,args.release_angle)
    finally:
        app.close()
    raise SystemExit(0 if passed else 1)
