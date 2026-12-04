"""Reproject a v20 arm raise that gets too close to the open lid."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from grail.laptop_data.reference import (
    G1, ReferenceQualityError, STABLE_FRONT_VERSION, smooth_planted_raise, walk_clearances, walk_scene,
)


MARGINS_M = np.array([.015, .025])


def between_frame_clearance(robot, poses, scene, fps):
    frames = np.arange(len(poses))
    times = np.linspace(0., frames[-1], round(200*frames[-1]/fps)+1)
    sampled = np.stack([np.interp(times, frames, column) for column in poses.T], axis=1)
    sampled[:, 3:7] = Slerp(frames, Rotation.from_quat(poses[:, 3:7]))(times).as_quat()
    return walk_clearances(robot, sampled, scene).min(axis=0)


def find_clear_raise(poses, robot, metadata, fps):
    plan = metadata["walk_approach"]
    start, stop = plan["stop_frame"], plan["pregrasp_frame"]
    arm = 7 + np.array(robot.arm)
    bounds = np.asarray(robot.bounds)[robot.arm]
    scene = walk_scene(metadata)
    original = poses[start:stop+1]
    gaps = walk_clearances(robot, original, scene)
    near = np.min(gaps-MARGINS_M, axis=1) < 0.
    if not near.any():
        raise ReferenceQualityError("No near-contact frames in the planted raise")
    clock = np.linspace(0., 1., len(original))
    paths = []
    original_score = np.min(gaps-MARGINS_M, axis=1)
    unaffected = np.setdiff1d(np.arange(poses.shape[1]), arm)
    for center in (.35, .49, .62):
        profile = np.sin(np.pi*np.interp(clock, [0., center, 1.], [0., .5, 1.]))**3
        slopes = np.empty(len(arm))
        for j, joint in enumerate(arm):
            moved = original.copy()
            moved[:, joint] += .03*profile
            score = np.min(walk_clearances(robot, moved, scene)-MARGINS_M, axis=1)
            slopes[j] = (score[near]-original_score[near]).mean()
        magnitude = abs(slopes).max()
        if magnitude > 1.e-8:
            strongest = abs(slopes).argmax()
            single_joint = np.zeros(len(arm))
            single_joint[strongest] = np.sign(slopes[strongest])
            paths.append((profile, slopes/magnitude))
            paths.append((profile, single_joint))

    for amplitude in (.09, .15, .22, .29, .36):
        for profile, direction in paths:
            candidate = poses.copy()
            candidate[start+1:stop, arm] = np.clip(
                original[1:-1, arm]+profile[1:-1, None]*direction*amplitude, bounds[:, 0], bounds[:, 1])
            try:
                smooth_planted_raise(candidate, robot, metadata, fps)
            except ReferenceQualityError:
                continue
            candidate[:, unaffected] = poses[:, unaffected]
            clearance = between_frame_clearance(robot, candidate[start:stop+1], scene, fps)
            if np.all(clearance >= MARGINS_M):
                return candidate, clearance
    raise ReferenceQualityError("Could not clear the lid while keeping the planted raise within its joint limits")


def revise(source, output, kimodo):
    metadata = json.loads((source/"template.json").read_text())
    if metadata["version"] != STABLE_FRONT_VERSION or metadata["mode"] != "walk_close":
        raise ValueError("This correction expects a published v20 walking trajectory")
    if output.exists() or source in output.parents:
        raise ValueError("Use a new output directory outside the source trial")
    with np.load(source/"reference.npz", allow_pickle=False) as saved:
        data = dict(saved)
    robot = G1(kimodo)
    if data["dof_names"].tolist() != robot.names:
        raise ValueError("The source joint order differs from the G1 model")
    fps = float(data["fps"])
    poses = np.column_stack([data["root_trans_offset"], data["root_rot"], data["dof"]])
    candidate, clearance = find_clear_raise(poses, robot, metadata, fps)
    plan = metadata["walk_approach"]
    ids = np.arange(plan["stop_frame"]+1, plan["pregrasp_frame"])

    def wrists(trajectory):
        position, rotation = zip(*(robot.fk(trajectory[i], "right_wrist_yaw_link") for i in ids))
        return np.stack(position), Rotation.from_matrix(np.stack(rotation))

    before, old_rotation = wrists(poses)
    after, new_rotation = wrists(candidate)
    change = new_rotation*old_rotation.inv()
    hinge = data["hinge_xyz"]
    old_pinch = data["right_pinch_proxy_xyz"][ids]-hinge
    for name in ("right_pinch_proxy_xyz", "right_thumb_pad_xyz", "right_index_pad_xyz", "right_middle_pad_xyz"):
        data[name][ids] = after+change.apply(data[name][ids]-before)
    for name in ("right_palm_normal_xyz", "right_pinch_axis_xyz"):
        data[name][ids] = change.apply(data[name][ids])
    new_pinch = data["right_pinch_proxy_xyz"][ids]-hinge
    data["corrected_hand_angle_rad"][ids] += (np.arctan2(new_pinch[:, 2], -new_pinch[:, 0])
                                              - np.arctan2(old_pinch[:, 2], -old_pinch[:, 0]))
    data["right_ik_target_error_m"][ids] = np.linalg.norm(
        data["right_pinch_proxy_xyz"][ids]-data["right_ik_target_xyz"][ids], axis=1)
    arm = np.array(robot.arm)
    data["dof"][ids] = candidate[ids, 7:]
    data["walk_arm_correction_rad"][ids] = (data["dof"][np.ix_(ids, arm)]-data["raw_dof"][np.ix_(ids, arm)])
    data["walk_desk_lid_clearance_m"][ids] = walk_clearances(robot, candidate[ids], walk_scene(metadata))
    data["clear_raise_delta_rad"] = candidate[np.ix_(ids, arm+7)]-poses[np.ix_(ids, arm+7)]
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    metadata["raise_revision"] = dict(source=str(source), source_code_sha=metadata["code_sha"],
        input_sha256={name: digest(source/name) for name in ("template.json", "reference.npz", "keyframes.npz")},
        revised_frames=[int(ids[0]), int(ids[-1])], desk_margin_m=float(clearance[0]), lid_margin_m=float(clearance[1]))
    metadata.update(version="v21-clear-raise", generator_sha256=digest(Path(__file__)),
                    code_sha=os.environ.get("LAPTOP_CODE_SHA") or subprocess.check_output(
                        ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent, text=True).strip())
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".raise-clearance-") as scratch:
        pending = Path(scratch)/"trial"
        pending.mkdir()
        shutil.copy2(source/"keyframes.npz", pending/"keyframes.npz")
        np.savez_compressed(pending/"reference.npz", **data)
        (pending/"template.json").write_text(json.dumps(metadata, indent=2, allow_nan=False))
        pending.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--kimodo", type=Path, required=True)
    args = parser.parse_args()
    revise(args.source.resolve(), args.out.resolve(), args.kimodo.resolve())
