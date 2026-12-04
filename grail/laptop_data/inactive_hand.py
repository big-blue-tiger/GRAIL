"""Measure articulated hand/table interference and reproject the unloaded left arm."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import NamedTuple

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from grail.laptop_data.reference import G1


class HandLink(NamedTuple):
    vertices: np.ndarray
    parent: str
    joint: str | None
    parent_position: np.ndarray
    child_position: np.ndarray
    parent_rotation: np.ndarray
    child_rotation_inverse: np.ndarray
    axis: np.ndarray


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collision_meshes(usd):
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics

    root_name = Sdf.Layer.FindOrOpen(str(usd)).defaultPrim
    mask = Usd.StagePopulationMask([Sdf.Path("/"+root_name)])
    stage = Usd.Stage.OpenMasked(str(usd),mask)
    root = stage.GetDefaultPrim()
    cache = UsdGeom.XformCache()
    hand_bodies = {body.GetName(): body for body in root.GetChildren()
                   if body.GetName().startswith(("left_hand_", "right_hand_"))
                   and body.HasAPI(UsdPhysics.RigidBodyAPI)}
    joints = {}
    for body in root.GetChildren():
        for prim in body.GetChildren():
            if prim.IsA(UsdPhysics.Joint):
                joint = UsdPhysics.Joint(prim)
                children = joint.GetBody1Rel().GetTargets()
                if children and children[0].name in hand_bodies:
                    joints[children[0].name] = joint

    def rotation(attr):
        value = attr.Get()
        return Rotation.from_quat([*value.GetImaginary(), value.GetReal()]).as_matrix()

    links = {}
    for name, body in hand_bodies.items():
        body_inverse = np.asarray(cache.GetLocalToWorldTransform(body).GetInverse())
        groups = []
        for shape in Usd.PrimRange(body):
            if not shape.HasAPI(UsdPhysics.CollisionAPI) or not UsdPhysics.CollisionAPI(shape).GetCollisionEnabledAttr().Get():
                continue
            if shape.IsA(UsdGeom.Cube):
                half = .5*UsdGeom.Cube(shape).GetSizeAttr().Get()
                pts = np.array([(x,y,z) for x in (-half,half) for y in (-half,half) for z in (-half,half)])
            else:
                pts = np.unique(np.asarray(UsdGeom.Mesh(shape).GetPointsAttr().Get()),axis=0)
                pts = pts[ConvexHull(pts).vertices]
            transform = np.asarray(cache.GetLocalToWorldTransform(shape)) @ body_inverse
            groups.append(pts @ transform[:3, :3] + transform[3, :3])
        if groups:
            joint = joints[name]
            revolute = UsdPhysics.RevoluteJoint(joint.GetPrim())
            axis = np.eye(3)["XYZ".index(revolute.GetAxisAttr().Get())] if revolute else np.zeros(3)
            links[name] = HandLink(np.vstack(groups), joint.GetBody0Rel().GetTargets()[0].name,
                                  joint.GetPrim().GetName() if revolute else None,
                                  np.array(joint.GetLocalPos0Attr().Get()), np.array(joint.GetLocalPos1Attr().Get()),
                                  rotation(joint.GetLocalRot0Attr()), rotation(joint.GetLocalRot1Attr()).T, axis)
    if len(links) != 16 or not {"left_hand_palm_link", "right_hand_palm_link"} <= links.keys():
        raise ValueError("Expected eight physical links in each SONIC hand")
    return links


def wrist_pose(robot, poses, side):
    p = poses[:,:3].copy()
    r = Rotation.from_quat(poses[:,3:7]).as_matrix()
    for joint, shift, rest, axis in robot.chains[f"{side}_wrist_yaw_link"]:
        p += r @ shift
        r = r @ rest @ Rotation.from_rotvec(poses[:, 7 + joint, None] * axis).as_matrix()
    return p, r


def desk_clearance(robot, poses, links, height, hand_angles=None, sides=("left", "right")):
    transforms = {f"{side}_wrist_yaw_link": wrist_pose(robot, poses, side) for side in sides}

    def transform(name):
        if name not in transforms:
            link = links[name]
            parent_position, parent_rotation = transform(link.parent)
            rotation = parent_rotation @ link.parent_rotation
            if link.joint is not None and hand_angles is not None:
                turn = Rotation.from_rotvec(hand_angles[link.joint][:, None] * link.axis).as_matrix()
                rotation = rotation @ turn
            rotation = rotation @ link.child_rotation_inverse
            position = parent_position + parent_rotation @ link.parent_position - rotation @ link.child_position
            transforms[name] = position, rotation
        return transforms[name]

    lo, hi = np.array([-.16, -.65, height - .04]), np.array([.44, .65, height])
    clearance, vertex_distance = {}, {}
    for name, link in links.items():
        if name.split("_", 1)[0] not in sides:
            continue
        point, rotation = transform(name)
        world = link.vertices @ rotation.transpose(0, 2, 1) + point[:, None]
        # Positive means a separating axis exists. Negative vertex distance
        # proves a collider vertex lies inside the solid tabletop.
        clearance[name] = np.maximum(lo - world.max(1), world.min(1) - hi).max(1)
        vertex_distance[name] = np.maximum(lo - world, world - hi).max(2).min(1)
    return clearance, vertex_distance


def sustained_contacts(overlap, time, fps):
    edges = np.diff(np.r_[False, overlap, False].astype(int))
    runs = [(start, end) for start, end in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))
            if end - start >= 2]
    return float(sum(end - start for start, end in runs) / fps), float(time[runs[0][0]]) if runs else None


def measured(source, robot, links):
    meta = json.loads((source/"template.json").read_text())
    with np.load(source/"contact_fixture.npz",allow_pickle=False) as trace:
        positions = dict(zip(trace["dof_names"].tolist(), trace["dof"].T))
        q = np.column_stack([trace["root_trans_offset"], trace["root_rot"],
                             *[positions[name] for name in robot.names]])
        time, force, fps = trace["timestamps"], trace["table_robot_force_n"], float(trace["fps"])
        _, depth = desk_clearance(robot, q, links, meta["base"][2], positions)
        overlaps = {}
        report = dict(geometry_version=2, peak_table_force_n=float(force.max()),
                      max_left_palm_vertex_depth_m=float(max(0., -depth["left_hand_palm_link"].min())))
        for side in ("left", "right"):
            nearest = np.minimum.reduce([value for name, value in depth.items() if name.startswith(side + "_")])
            overlaps[side] = (nearest < -.002) & (force > 100.)
            duration, onset = sustained_contacts(overlaps[side], time, fps)
            report.update({f"max_{side}_hand_vertex_depth_m": float(max(0., -nearest.min())),
                           f"sustained_{side}_overlap_s": duration, f"first_{side}_sustained_s": onset})
        overlap = overlaps["left"] | overlaps["right"]
        duration, onset = sustained_contacts(overlap, time, fps)
        report.update(loaded_overlap_s=float(overlap.sum() / fps), sustained_overlap_s=duration,
                      first_sustained_s=onset)
        return report


def refine(source,target,robot,links,usd,metrics):
    if target.exists() or metrics["first_left_sustained_s"] is None:
        raise ValueError("Use a new output and a measured sustained left-hand interference")
    meta = json.loads((source/"template.json").read_text())
    source_hash = digest(source/"reference.npz")
    checked = json.loads((source/"contact_fixture.json").read_text())
    if checked["reference_sha256"]!=source_hash:
        raise ValueError("Measured contact is from a different trajectory")
    with np.load(source/"reference.npz",allow_pickle=False) as ref:
        data = dict(ref)
    q = np.c_[data["root_trans_offset"],data["root_rot"],data["dof"]]
    index = robot.names.index("left_shoulder_pitch_joint")
    stop = meta["walk_approach"]["stop_frame"]
    onset = metrics["first_left_sustained_s"]
    time = data["timestamps"]
    begin = max(time[stop],onset-.95)
    end = onset-.20
    if end < begin+.10:
        raise ValueError("Left hand collides too early for a planted-stance correction")
    u = np.clip((time-begin)/(end-begin),0.,1.)
    weight = u**3*(10.-15.*u+6.*u**2)
    covered = time>=end
    original = q[:,7+index].copy()
    for degrees in range(2,33,2):
        q[:,7+index] = original+weight*np.deg2rad(degrees)
        if q[:,7+index].max()>robot.bounds[index][1]:
            raise ValueError("Required left shoulder adjustment exceeds its joint range")
        gaps, _ = desk_clearance(robot, q[covered], links, meta["base"][2], sides=("left",))
        clearance = min(gap.min() for gap in gaps.values())
        if clearance>=.004:
            break
    else:
        raise ValueError("No relaxed shoulder pose clears the desk by four millimetres")
    data["dof"][:,index] = q[:,7+index]
    revision = "v5-left-palm-clearance"
    data["contact_revision"] = revision
    with np.load(source/"keyframes.npz",allow_pickle=False) as old:
        keyposes = old["qpos_xyzw"].copy()
    keyposes[:,7+index] += weight[meta["frames"]]*np.deg2rad(degrees)
    meta["contact_repair"] = dict(version=revision,source=str(source),source_reference_sha256=source_hash,
        source_keyframes_sha256=digest(source/"keyframes.npz"),source_template_sha256=digest(source/"template.json"),
        source_trace_sha256=digest(source/"contact_fixture.npz"),source_code_sha=meta["code_sha"],
        collision_usd_sha256=digest(usd),measured_source=metrics,left_shoulder_delta_deg=degrees,
        blend_start_s=float(begin),blend_end_s=float(end),post_blend_clearance_m=float(clearance),
        changed_body_joint="left_shoulder_pitch_joint")
    meta["code_sha"] = os.environ.get("LAPTOP_CODE_SHA") or subprocess.check_output(
        ["git","rev-parse","HEAD"],cwd=Path(__file__).parent,text=True).strip()
    target.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent,prefix=".inactive-hand-") as work:
        stage = Path(work)/target.name
        stage.mkdir()
        np.savez_compressed(stage/"reference.npz",**data)
        np.savez(stage/"keyframes.npz",qpos_xyzw=keyposes,frames=meta["frames"])
        (stage/"template.json").write_text(json.dumps(meta,indent=2,allow_nan=False))
        shutil.copy2(source/"sample.csv",stage/"sample.csv")
        shutil.copytree(source/"sample_example",stage/"sample_example")
        stage.rename(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True,nargs="+")
    parser.add_argument("--kimodo",type=Path,required=True)
    parser.add_argument("--usd",type=Path,default=Path(__file__).resolve().parents[2]/
                        "imports/SONIC/gear_sonic/data/robots/g1/g1_43dof_s3.usda")
    parser.add_argument("--refill-dir",type=Path,help="Reproject measured collisions under this versioned directory")
    parser.add_argument("--save-audit",action="store_true",help="Write the measurements and input hashes beside the trace")
    args = parser.parse_args()
    robot = G1(args.kimodo)
    links = collision_meshes(args.usd.resolve())
    usd_hash = digest(args.usd)
    for path in args.source:
        path = path.resolve()
        metrics = measured(path,robot,links)
        print(json.dumps(dict(trial=path.name,**metrics)),flush=True)
        if args.save_audit:
            result = dict(reference_sha256=digest(path/"reference.npz"),
                contact_trace_sha256=digest(path/"contact_fixture.npz"),collision_usd_sha256=usd_hash,
                audit_sha256=digest(Path(__file__)), **metrics)
            with tempfile.NamedTemporaryFile(dir=path, prefix=".hand-clearance-", mode="w", delete=False) as audit:
                json.dump(result, audit, indent=2, allow_nan=False)
            audit_path = Path(audit.name)
            audit_path.chmod(0o644)
            audit_path.replace(path/"hand_table_clearance.json")
        if args.refill_dir and metrics["first_left_sustained_s"] is not None:
            refine(path,args.refill_dir.resolve()/path.name,robot,links,args.usd,metrics)
