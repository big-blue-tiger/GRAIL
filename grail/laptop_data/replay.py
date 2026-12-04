"""Render a Kimodo reference with the SONIC 43-DoF USD and measure fingertip geometry."""
import argparse
import json
from pathlib import Path

import numpy as np


def find_replay_video(directory, stem):
    """Prefer native Isaac Sim frames when both native and older CPU videos exist."""
    for suffix in ("_15hz_views.mp4", "_views.mp4", "_cpu_15hz_views.mp4"):
        video = directory / (stem + suffix)
        if video.is_file():
            return video
    return None


def render(reference, usd_dir, walk_preview=False, cpu=False, render_hz=None):
    import cv2
    import imageio.v2 as imageio
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

    with np.load(reference, allow_pickle=False) as arrays:
        ref = {key: arrays[key] for key in arrays.files}
    if cpu:
        from grail.laptop_data.cpu_views import CpuViews

        stage = Usd.Stage.CreateInMemory()

        def add_reference_to_stage(path, target):
            prim = stage.DefinePrim(target, "Xform")
            prim.GetReferences().AddReference(path)
            return prim
    else:
        import omni.replicator.core as rep
        from isaacsim.core.utils.stage import add_reference_to_stage, get_current_stage

        stage = get_current_stage()
    root_dir = Path(__file__).resolve().parents[2]
    robot = add_reference_to_stage(str(root_dir / "imports/SONIC/gear_sonic/data/robots/g1/g1_43dof_s3.usda"),
                                   "/World/robot")
    laptop = add_reference_to_stage(str(usd_dir / (str(ref["asset"]) + ".usda")), "/World/laptop")
    # Isaac 5.1's MaterialX backend displays red for some packaged OpenPBR
    # graphs. Use each source material's own USD Preview Surface colour.
    for prim in laptop.GetChild("Looks").GetChildren():
        material = UsdShade.Material(prim)
        preview = material.ComputeSurfaceSource()[0]
        if not preview:
            continue
        mtlx = material.GetSurfaceOutput("mtlx")
        if mtlx:
            mtlx.DisconnectSource()
        for channel, fallback in (("normal", Gf.Vec3f(0, 0, 1)), ("roughness", .45)):
            inp = preview.GetInput(channel)
            if inp and inp.HasConnectedSource():
                inp.DisconnectSource()
                inp.Set(fallback)
    transforms, rigid_prims, joints, geometry = {}, {}, [], {}

    def matrix(pos, rotation):
        return Gf.Matrix4d(1.).SetRotate(rotation).SetTranslateOnly(Gf.Vec3d(*map(float,pos)))

    def rotation_xyzw(quat):
        return Gf.Rotation(Gf.Quatd(float(quat[3]),Gf.Vec3d(*map(float,quat[:3]))))

    def frame(joint, side):
        pos = joint.GetAttribute(f"physics:localPos{side}").Get()
        quat = joint.GetAttribute(f"physics:localRot{side}").Get()
        return matrix(pos, Gf.Rotation(Gf.Quatd(quat)))

    def override_transform(prim):
        xform = UsdGeom.Xformable(prim)
        xform.ClearXformOpOrder()
        return xform.AddTransformOp(opSuffix="referencePose")

    for prim in Usd.PrimRange(robot):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            transforms[prim.GetName()] = override_transform(prim)
            rigid_prims[prim.GetName()] = prim
            if prim.GetName().endswith(("thumb_2_link", "index_1_link", "middle_1_link")):
                shape = prim.GetChild("visuals")
                points = np.asarray(UsdGeom.Mesh(shape).GetPointsAttr().Get())
                geometry[prim.GetName()] = np.c_[points, np.ones(len(points))] @ np.asarray(
                    UsdGeom.Xformable(shape).GetLocalTransformation())
        if prim.IsA(UsdPhysics.Joint):
            joint = UsdPhysics.Joint(prim)
            p0 = joint.GetBody0Rel().GetTargets()
            p1 = joint.GetBody1Rel().GetTargets()
            if p0 and p1:
                axis = prim.GetAttribute("physics:axis").Get() if prim.IsA(UsdPhysics.RevoluteJoint) else None
                joints.append((p0[0].name, p1[0].name, prim.GetName(), axis,
                               frame(prim, 0), frame(prim, 1).GetInverse()))
    ordered, visited = [], {"pelvis"}
    while joints:
        ready = [j for j in joints if j[0] in visited]
        if not ready:
            raise ValueError(f"Unconnected G1 joints {joints}")
        ordered.extend(ready)
        visited.update(j[1] for j in ready)
        joints = [j for j in joints if j[1] not in visited]
    lid = override_transform(laptop.GetChild("lid"))
    base = override_transform(laptop.GetChild("base"))
    for root in (robot, laptop):
        for prim in Usd.PrimRange(root):
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Set(False)
            if prim.IsA(UsdPhysics.Joint):
                UsdPhysics.Joint(prim).GetJointEnabledAttr().Set(False)
    # Reference replay is kinematic, so the renderer never advances dynamics.
    physical = "kind" in ref and str(ref["kind"]) == "physical_rollout"
    height = float(ref["table_height"][0] if physical else ref["base_pos"][0, 2])
    for name, pos, scale, color in (
        ("desk", (.14, 0., height - .02), (.60, 1.3, .04), (.30, .22, .14)),
        ("floor", (0., 0., -.025), (8., 8., .05), (.32, .34, .37))):
        cube = UsdGeom.Cube.Define(stage, "/World/" + name)
        cube.CreateSizeAttr(1.)
        cube.AddTranslateOp().Set(pos)
        cube.AddScaleOp().Set(scale)
        cube.CreateDisplayColorAttr([color])
    UsdLux.DomeLight.Define(stage, "/World/ambient").CreateIntensityAttr(1000.)
    sun = UsdLux.DistantLight.Define(stage, "/World/key")
    sun.AddRotateXYZOp().Set((35., -40., -20.))
    sun.CreateIntensityAttr(2400.)
    target = Gf.Vec3d(*map(float,ref["base_pos"][0]))
    views = [
        ("full", target+Gf.Vec3d(1.45,-2.0,.65), Gf.Vec3d(-.35,-.20,.76), 20.),
        ("hinge", target+Gf.Vec3d(-.04,.85,.18), target+Gf.Vec3d(0.,0.,.095), 27.),
        ("right_hand", target+Gf.Vec3d(.37,-.53,.33), target+Gf.Vec3d(0.,-.13,.12), 26.)]
    annotators = []
    camera_poses = []
    distances = [np.linalg.norm(np.asarray(eye)-np.asarray(look)) for _,eye,look,_ in views]
    original_distance = distances[0]
    for name, eye, look, focal in views:
        camera = UsdGeom.Camera.Define(stage, "/World/" + name)
        pose = camera.AddTransformOp()
        pose.Set(Gf.Matrix4d().SetLookAt(eye, look, Gf.Vec3d(0,0,1)).GetInverse())
        camera_poses.append(pose)
        camera.CreateClippingRangeAttr((.015, 15.))
        camera.CreateFocalLengthAttr(focal)
        if not cpu:
            product = rep.create.render_product(str(camera.GetPath()), (480, 384))
            rgb = rep.AnnotatorRegistry.get_annotator("rgb")
            rgb.attach(product)
            annotators.append(rgb)
    if cpu:
        rig = CpuViews(dict(rigid_prims,laptop_base=laptop.GetChild("base"),
                            laptop_lid=laptop.GetChild("lid")),stage)

    axes = dict(X=Gf.Vec3d.XAxis(), Y=Gf.Vec3d.YAxis(), Z=Gf.Vec3d.ZAxis())
    fingers = ("index_0", "index_1", "middle_0", "middle_1", "thumb_0", "thumb_1", "thumb_2")
    # SONIC's canonical hand primitive is specified in action units. The
    # joint-position action scale is .7 for flexion and .30625 for thumb_0.
    closed = np.array([1., 1.5, 1., 1.5, 0., -.7, -.7])
    metrics = {name: [] for name in geometry}
    feet = []
    root_xy = ref["root_trans_offset"][:,:2]
    from scipy.ndimage import gaussian_filter1d
    if "right_distal_origins" in ref:
        hand_center = ref["right_distal_origins"].mean(axis=1)
    elif "right_middle_pad_xyz" in ref:
        hand_center = (ref["right_thumb_pad_xyz"]+ref["right_index_pad_xyz"]+ref["right_middle_pad_xyz"])/3
    else:
        hand_center = None
    if hand_center is not None:
        # During the walk keep the close-up at the laptop; during withdrawal
        # follow the hand far enough to see the free wrist turn.
        displacement = hand_center - ref["grasp_xyz"]
        scale = np.minimum(1., .24/np.maximum(np.linalg.norm(displacement,axis=1),1e-6))
        hand_focus = gaussian_filter1d(ref["grasp_xyz"]+.55*displacement*scale[:,None],
                                       max(1.,float(ref["fps"])*.1),axis=0,mode="nearest")
    following = np.linalg.norm(root_xy[0]-ref["base_pos"][0,:2]) > .85
    if following:
        tracked_xy = gaussian_filter1d(root_xy, max(1., float(ref["fps"])*.12), axis=0, mode="nearest")
    suffix = "_cpu" if cpu else ""
    frames = np.arange(len(ref["timestamps"]))
    fps = float(ref["fps"])
    if render_hz is not None:
        if not 0. < render_hz <= fps:
            raise ValueError(f"Render frequency must be positive and at most {fps:g} Hz")
        count = min(len(frames), max(2, round(len(frames)*render_hz/fps)))
        frames = np.rint(np.linspace(0,len(frames)-1,count)).astype(int)
        fps = render_hz
        suffix += f"_{render_hz:g}hz"
    output_name = reference.stem+suffix+"_views.mp4"
    if walk_preview:
        template = json.loads(reference.with_name("template.json").read_text())
        stop = template["walk_approach"]["stop_frame"]/template["fps"]
        requested = np.arange(0.,stop,.1)
        frames = np.abs(ref["timestamps"][:,None]-requested).argmin(axis=0)
        fps = 10.
        output_name = reference.stem+suffix+"_walk_10hz.mp4"
    with imageio.get_writer(reference.with_name(output_name), fps=fps,
                            codec="libx264", ffmpeg_log_level="error", quality=8,
                            pixelformat="yuv420p",output_params=["-movflags","+faststart","-profile:v","baseline"]) as video:
        for index, i in enumerate(frames):
            sec = ref["timestamps"][i]
            if hand_center is not None:
                _, eye0, focus0, _ = views[2]
                focus = Gf.Vec3d(*map(float,hand_focus[i]))
                camera_poses[2].Set(Gf.Matrix4d().SetLookAt(focus+(eye0-focus0),focus,
                                                            Gf.Vec3d(0,0,1)).GetInverse())
            if following:
                _, eye0, focus0, _ = views[0]
                xy = tracked_xy[i]
                focus = Gf.Vec3d(*map(float,xy*.55 + ref["base_pos"][0,:2]*.45), focus0[2])
                scale = 1. + .32*max(0., np.linalg.norm(xy-ref["base_pos"][0,:2])-.6)
                distances[0] = original_distance * scale
                eye = focus+(eye0-focus0)*scale
                camera_poses[0].Set(Gf.Matrix4d().SetLookAt(eye,focus,Gf.Vec3d(0,0,1)).GetInverse())
            angles = dict(zip(ref["dof_names"], ref["dof"][i]))
            if not physical:
                for j, (side, sign) in enumerate((("left", -1), ("right", 1))):
                    if side == "right" and "right_finger_pose_rad" in ref:
                        names = list(ref["right_finger_pose_names"])
                        values = ref["right_finger_pose_rad"][i]
                        if set(names) != {f"right_hand_{finger}_joint" for finger in fingers} or len(values)!=7:
                            raise ValueError("Reference right-hand pose must cover the seven SONIC finger joints")
                        angles.update(zip(names, values))
                        continue
                    travel = float(ref["finger_travel"][i, j] if "finger_travel" in ref else ref["hand_closure"][i, j])
                    if "finger_travel" not in ref and side == "right" and "pad_contact_fraction" in ref:
                        travel *= float(ref["pad_contact_fraction"])
                    angles.update({f"{side}_hand_{f}_joint": sign * v * travel
                                   for f, v in zip(fingers, closed)})
            quat = ref["root_rot"][i]
            poses = {"pelvis": matrix(ref["root_trans_offset"][i], rotation_xyzw(quat))}
            for parent, child, name, axis, origin, inv_child in ordered:
                relative = (Gf.Matrix4d(1.).SetRotate(Gf.Rotation(axes[axis],float(np.rad2deg(angles[name]))))
                            if axis else Gf.Matrix4d(1.))
                poses[child] = inv_child * relative * origin * poses[parent]
            for name, points in geometry.items():
                world = (points @ np.asarray(poses[name]))[:, :3]
                metrics[name].append(float(np.linalg.norm(world-ref["grasp_xyz"][i], axis=1).min()))
            feet.append([poses[f"{s}_ankle_roll_link"].ExtractTranslation() for s in ("left", "right")])
            angle = np.rad2deg(ref["hinge_angle_rad"][i])
            if physical:
                quat = ref["lid_quat_xyzw"][i]
                lid_pose = matrix(ref["lid_pos"][i], rotation_xyzw(quat))
            else:
                lid_pose = matrix(ref["hinge_xyz"], Gf.Rotation(axes["Y"], angle))
            base_quat = ref["base_quat_xyzw"][i]
            base_pose = matrix(ref["base_pos"][i], rotation_xyzw(base_quat))
            if cpu:
                images = rig.render(dict(poses,laptop_base=base_pose,laptop_lid=lid_pose),
                                    camera_poses,distances,[view[3] for view in views])
            else:
                with Sdf.ChangeBlock():
                    for name, op in transforms.items():
                        op.Set(poses[name])
                    lid.Set(lid_pose)
                    base.Set(base_pose)
                rep.orchestrator.step(rt_subframes=4 if index == 0 else 1, delta_time=0., pause_timeline=True)
                images = [np.asarray(rgb.get_data())[:, :, :3].copy() for rgb in annotators]
            if physical:
                phase = "approach"
                if "opened_after_withdrawal" in ref and "close_load" in ref:
                    if ref["grasped"][i]:
                        phase = "grasped"
                    if ref["pinch"][i]:
                        phase = "pinching rim"
                    if ref["close_load"][i] and angle<=10.:
                        phase = "near closed"
                    if ref["released"][i]:
                        phase = "withdrawn"
                    if ref["opened_after_withdrawal"][i]:
                        phase = "open in air"
                else:
                    for key, label in (("grasped","after first grip"),("pinch","pinch"),
                                       ("released","withdraw / return"),("second_press","after pair load"),
                                       ("success","closed hold")):
                        if key in ref and ref[key][i]:
                            phase = label
                    if phase == "after pair load" and "pair_press" in ref and ref["pair_press"][i]:
                        phase = "two-finger load"
            else:
                phase = ref["stage_names"][np.searchsorted(ref["stage_frames"], i, side="right")-1]
            for img, view in zip(images, views):
                cv2.rectangle(img, (0,0), (img.shape[1],28), (28,28,28), -1)
                cv2.putText(img, f"{view[0]}  {phase}  {sec:.2f}s  {angle:.1f} deg", (8, 22),
                            cv2.FONT_HERSHEY_SIMPLEX, .48, (240,240,240), 1, cv2.LINE_AA)
                if cpu:
                    cv2.putText(img, "CPU hull", (402, 22), cv2.FONT_HERSHEY_SIMPLEX, .38,
                                (195,195,195), 1, cv2.LINE_AA)
            video.append_data(np.concatenate(images, axis=1))
    if not walk_preview and render_hz is None:
        stem = reference.stem if physical else ""
        geometry_file = f"{stem}{suffix}_geometry.npz".lstrip("_")
        np.savez_compressed(reference.with_name(geometry_file), timestamps=ref["timestamps"],
                            ankle_xyz=np.asarray(feet), **metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--usd-dir", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--disable-ngx", action="store_true",
                        help="Disable NVIDIA NGX initialization for headless RTX replay")
    parser.add_argument("--walk-preview", action="store_true",
                        help="Render just the walking segment at ten sampled frames per second")
    parser.add_argument("--cpu",action="store_true",help="Render a local geometric preview without RTX")
    parser.add_argument("--render-hz",type=float,help="Downsample frames while keeping the full replay")
    args = parser.parse_args()
    if args.walk_preview and args.render_hz is not None:
        parser.error("--walk-preview already sets the preview frequency")
    if args.cpu:
        render(args.reference.resolve(),args.usd_dir.resolve(),args.walk_preview,cpu=True,render_hz=args.render_hz)
        raise SystemExit(0)
    from isaacsim import SimulationApp
    config = {"headless": True, "active_gpu": args.gpu, "multi_gpu": False}
    if args.disable_ngx:
        config["extra_args"] = ["--/ngx/enabled=false", "--/rtx/ngx/enabled=false"]
    app = SimulationApp(config)
    try:
        render(args.reference.resolve(), args.usd_dir.resolve(), args.walk_preview, render_hz=args.render_hz)
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally:
        app.close()
