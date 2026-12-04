"""Refine support-foot contacts in a Kimodo walk guided by GRAIL strides."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from grail.laptop_data.reference import G1, WALK_VERSIONS


# Endpoints of the sole capsule colliders in the G1 ankle-roll frame.
SOLE = np.array([[-.054,0.,-.025], [.132,0.,-.025],
                 [-.044,-.018,-.025], [-.044,.018,-.025],
                 [.100,-.026,-.025], [.100,.026,-.025]])
RADIUS = .010


def sole_heights(positions, orientations):
    return positions[:,2]+(SOLE@orientations.transpose(0,2,1))[:,:,2].min(1)-RADIUS


def support_intervals(mask, minimum):
    edges = np.diff(np.r_[False,mask,False].astype(int))
    return [(i,j) for i,j in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1))
            if j-i >= minimum]


def ease(values):
    u = np.clip(values,0.,1.)
    return u**3*(10.-15.*u+6.*u**2)


def correct_support(motion, robot, stop):
    fps = float(motion["fps"])
    poses = np.column_stack([motion["root_trans_offset"],motion["root_rot"],motion["dof"]])
    walk = poses[:stop+1]
    links = [f"{side}_ankle_roll_link" for side in ("left","right")]
    ankles, orientations = [], []
    for link in links:
        xyz, rot = map(np.stack,zip(*(robot.fk(q,link) for q in walk)))
        ankles.append(xyz)
        orientations.append(rot)
    heights = np.stack([sole_heights(xyz,rot) for xyz,rot in zip(ankles,orientations)])
    gap = heights-heights.min(axis=0)
    result = {}
    frames = np.arange(len(walk))
    width = max(2,round(.14*fps))
    for side, link in enumerate(links):
        columns = np.array([i for i,*_ in robot.chains[link]])
        lower, upper = np.asarray(robot.bounds)[columns].T
        columns += 7
        native = ankles[side]
        native_rotation = Rotation.from_matrix(orientations[side])
        speed = np.linalg.norm(np.gradient(gaussian_filter1d(native[:,:2],.055*fps,axis=0),axis=0),axis=1)*fps
        support = (gap[side]<.022) & (speed<.29)
        # The initial stance ends at the first sustained foot lift. Small
        # translation with the soles still down should not count as a step.
        first_lift = support_intervals(gap[side]>.030,max(3,round(.10*fps)))
        if first_lift:
            support[:first_lift[0][0]] = True
        spans = support_intervals(support,max(3,round(.14*fps)))
        xyz = native.copy()
        correction = np.zeros((len(walk),3))
        active = np.zeros(len(walk))
        for begin,end in spans:
            blend = ease(np.minimum(frames-begin+width,end-1+width-frames)/width)
            blend *= ease((stop-frames)/width)
            rotations = native_rotation[begin:end].as_euler("xyz")
            yaw = np.arctan2(np.sin(rotations[:,2]).mean(),np.cos(rotations[:,2]).mean())
            center = np.median(native[begin:end],axis=0)
            if begin == 0:
                center[:2] = native[0,:2]
                yaw = native_rotation[0].as_euler("xyz")[2]
            center[2] = .035
            use = blend > active
            xyz[use] = native[use]+blend[use,None]*(center-native[use])
            relative = (native_rotation.inv()*Rotation.from_euler("z",yaw)).as_rotvec()
            correction[use] = blend[use,None]*relative[use]
            active[use] = blend[use]
        orientations_target = (native_rotation*Rotation.from_rotvec(correction)).as_matrix()
        lack = np.maximum(0.,-sole_heights(xyz,orientations_target))
        xyz[:,2] += np.maximum(lack,gaussian_filter1d(lack,.055*fps))*ease((stop-frames)/width)
        for i in range(stop):
            pose = walk[i]
            old = pose[columns].copy()

            def residual(angles):
                pose[columns] = angles
                endpoint, rotation = robot.fk(pose,link)
                angular = Rotation.from_matrix(orientations_target[i].T@rotation).as_rotvec()
                return np.r_[endpoint-xyz[i],.065*angular,.001*(angles-old)]

            solved = least_squares(residual,np.clip(old,lower,upper),bounds=(lower,upper),max_nfev=36)
            pose[columns] = solved.x
        points, rotations = map(np.stack,zip(*(robot.fk(q,link) for q in walk)))
        lowest = float(sole_heights(points,rotations).min())
        if lowest < -.006:
            raise ValueError(f"{link} floor penetration remains {1000.*-lowest:.1f} mm")
        result[link] = dict(
            raw_lowest_sole_m=float(heights[side].min()),
            lowest_sole_m=lowest,
            support_intervals_frames=[[int(first),int(last)] for first,last in spans],
            max_ankle_target_error_m=float(np.linalg.norm(points-xyz,axis=1).max()))
    motion["dof"] = poses[:,7:]
    return result


def revise(source, out, kimodo):
    if out.exists() or source in out.parents:
        raise ValueError("Use a new directory for the grounded gait")
    meta = json.loads((source/"template.json").read_text())
    if meta["version"] != WALK_VERSIONS["v17"]:
        raise ValueError("Grounding expects a v17 guided walk")
    with np.load(source/"reference.npz",allow_pickle=False) as saved:
        motion = dict(saved)
    stop = meta["walk_approach"]["stop_frame"]
    contacts = correct_support(motion,G1(kimodo),stop)
    meta["walk_grounding"] = dict(source=str(source),source_version=meta["version"],
        reference_sha256=hashlib.sha256((source/"reference.npz").read_bytes()).hexdigest(),
        source_code_sha=meta["code_sha"], contacts=contacts)
    meta.update(version="v18-grounded-strides",
                code_sha=os.environ.get("LAPTOP_CODE_SHA") or subprocess.check_output(
                    ["git","rev-parse","HEAD"],cwd=Path(__file__).resolve().parent,text=True).strip(),
                generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent,prefix=".ground-") as tmp:
        stage = Path(tmp)/"trial"
        stage.mkdir()
        for name in ("keyframes.npz","sample.csv"):
            if (source/name).is_file():
                shutil.copy2(source/name,stage/name)
        (stage/"template.json").write_text(json.dumps(meta,indent=2,allow_nan=False))
        np.savez_compressed(stage/"reference.npz",**motion)
        stage.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--kimodo", type=Path, required=True)
    args = parser.parse_args()
    revise(args.source.resolve(),args.out.resolve(),args.kimodo.resolve())
