"""Measure unloaded left-hand/table interference and reproject the left shoulder."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from grail.laptop_data.reference import G1


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collision_meshes(usd):
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics

    root_name = Sdf.Layer.FindOrOpen(str(usd)).defaultPrim
    mask = Usd.StagePopulationMask([Sdf.Path("/"+root_name)])
    stage = Usd.Stage.OpenMasked(str(usd),mask)
    root = stage.GetDefaultPrim()
    cache = UsdGeom.XformCache()
    wrist_inv = np.asarray(cache.GetLocalToWorldTransform(root.GetChild("left_wrist_yaw_link")).GetInverse())
    meshes = {}
    for body in root.GetChildren():
        name = body.GetName()
        if not (name.startswith("left_hand_") and body.HasAPI(UsdPhysics.RigidBodyAPI)):
            continue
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
            transform = np.asarray(cache.GetLocalToWorldTransform(shape))@wrist_inv
            groups.append(pts@transform[:3,:3]+transform[3,:3])
        if groups:
            meshes[name] = np.vstack(groups)
    if len(meshes)!=8 or "left_hand_palm_link" not in meshes:
        raise ValueError("Expected the eight physical links of the SONIC left hand")
    return meshes


def desk_clearance(robot, poses, meshes, height):
    p = poses[:,:3].copy()
    r = Rotation.from_quat(poses[:,3:7]).as_matrix()
    for joint,shift,rest,axis in robot.chains["left_wrist_yaw_link"]:
        p += r@shift
        r = r@rest@Rotation.from_rotvec(poses[:,7+joint,None]*axis).as_matrix()
    lo, hi = np.array([-.16,-.65,height-.04]), np.array([.44,.65,height])
    separation = np.full(len(poses),np.inf)
    palm_vertex = None
    for name,vertices in meshes.items():
        world = vertices@r.transpose(0,2,1)+p[:,None]
        # A positive separating-axis bound certifies clearance of the entire
        # convex collider, including edges crossing between sampled vertices.
        gap = np.maximum(lo-world.max(1),world.min(1)-hi).max(1)
        separation = np.minimum(separation,gap)
        if name=="left_hand_palm_link":
            # A negative vertex bound directly witnesses solid overlap.
            # The palm is fixed to the measured wrist and has no finger DOF.
            palm_vertex = np.maximum(lo-world,world-hi).max(2).min(1)
    return separation,palm_vertex


def measured(source,robot,meshes):
    meta = json.loads((source/"template.json").read_text())
    start = meta["walk_approach"]["stop_frame"]/meta["fps"]
    with np.load(source/"contact_fixture.npz",allow_pickle=False) as trace:
        names = list(trace["dof_names"])
        columns = [names.index(name) for name in robot.names]
        q = np.c_[trace["root_trans_offset"],trace["root_rot"],trace["dof"][:,columns]]
        time,force = trace["timestamps"],trace["table_robot_force_n"]
        _,palm = desk_clearance(robot,q,meshes,meta["base"][2])
        # Require geometric evidence and sustained measured load. An isolated
        # impulse cannot trigger a change to a previously accepted trajectory.
        overlapping = (time>=start) & (palm<-.002) & (force>100.)
        edges = np.diff(np.r_[False,overlapping,False].astype(int))
        begins,ends = np.flatnonzero(edges==1),np.flatnonzero(edges==-1)
        runs = [(lo,hi) for lo,hi in zip(begins,ends) if hi-lo>=2]
        return dict(peak_table_force_n=float(force.max()),max_left_palm_vertex_depth_m=float(max(0.,-palm.min())),
            loaded_overlap_s=float(overlapping.sum()/trace["fps"]),
            sustained_overlap_s=float(sum(hi-lo for lo,hi in runs)/trace["fps"]),
            first_sustained_s=float(time[runs[0][0]]) if runs else None)


def refine(source,target,robot,meshes,usd,metrics):
    if target.exists() or metrics["first_sustained_s"] is None:
        raise ValueError("Use a new output and a measured sustained left-palm interference")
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
    onset = metrics["first_sustained_s"]
    time = data["timestamps"]
    begin = max(time[stop],onset-.95)
    end = max(begin+.10,onset-.20)
    u = np.clip((time-begin)/(end-begin),0.,1.)
    weight = u**3*(10.-15.*u+6.*u**2)
    covered = time>=end
    original = q[:,7+index].copy()
    for degrees in range(2,33,2):
        q[:,7+index] = original+weight*np.deg2rad(degrees)
        if q[:,7+index].max()>robot.bounds[index][1]:
            raise ValueError("Required left shoulder adjustment exceeds its joint range")
        gap,_ = desk_clearance(robot,q[covered],meshes,meta["base"][2])
        if gap.min()>=.004:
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
        blend_start_s=float(begin),blend_end_s=float(end),post_blend_clearance_m=float(gap.min()),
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
    meshes = collision_meshes(args.usd.resolve())
    usd_hash = digest(args.usd)
    for path in args.source:
        path = path.resolve()
        metrics = measured(path,robot,meshes)
        print(json.dumps(dict(trial=path.name,**metrics)),flush=True)
        if args.save_audit:
            result = dict(reference_sha256=digest(path/"reference.npz"),
                contact_trace_sha256=digest(path/"contact_fixture.npz"),collision_usd_sha256=usd_hash,
                audit_sha256=digest(Path(__file__)), **metrics)
            temporary = path/"left_table_clearance.pending"
            temporary.write_text(json.dumps(result,indent=2,allow_nan=False))
            temporary.replace(path/"left_table_clearance.json")
        if args.refill_dir and metrics["first_sustained_s"] is not None:
            refine(path,args.refill_dir.resolve()/path.name,robot,meshes,args.usd,metrics)
