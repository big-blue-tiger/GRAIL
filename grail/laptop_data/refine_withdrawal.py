"""Reproject the withdrawal of an otherwise successful native Kimodo stroke."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation

from grail.laptop_data import reference


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def refine(source, target, kimodo, walk_manifest=None):
    if target.exists():
        raise ValueError(f"Use a new output path for the withdrawal revision: {target}")
    ref_path = source/"reference.npz"
    trace_path = source/"contact_fixture.npz"
    metadata_path = source/"template.json"
    meta = json.loads(metadata_path.read_text())
    report = json.loads((source/"contact_fixture.json").read_text())
    ref_hash = digest(ref_path)
    if meta.get("interaction_profile")!="easy_v3" or report["reference_sha256"]!=ref_hash:
        raise ValueError("Expected a measured easy_v3 source reference")
    stages = dict(zip(meta["stages"],meta["frames"]))
    with np.load(trace_path,allow_pickle=False) as trace:
        post = trace["timestamps"] >= stages["closed"]/meta["fps"]-.05
        contact = trace.get("two_face_contact",trace["pinch"])
        failure = (trace["base_shift_m"]>.025) | ~trace["supported"]
        if (not contact.any() or not np.any(failure & post) or np.any(failure & ~post)
                or np.rad2deg(abs(trace["hinge_angle_rad"][-1]))>10.):
            raise ValueError("The measured failure does not isolate an unsupported or moving base after closure")
    if walk_manifest:
        path = walk_manifest.parent/source.name/"reference.npz"
        if digest(path)!=meta["reused_walk"]["sha256"]:
            raise ValueError("The supplied walk manifest does not resolve the recorded source gait")
        meta["reused_walk"]["path"] = str(path)
    revision = "v4-flat-withdrawal"
    meta["contact_repair"] = dict(version=revision, source=str(source),source_reference_sha256=ref_hash,
        source_trace_sha256=digest(trace_path), source_keyframes_sha256=digest(source/"keyframes.npz"),
        native_sample_sha256=digest(source/"sample.csv"),source_template_sha256=digest(metadata_path),
        source_code_sha=meta["code_sha"], unchanged_through_frame=stages["closed"])
    meta.update(kimodo_root=str(kimodo),code_sha=os.environ.get("LAPTOP_CODE_SHA") or
                subprocess.check_output(["git","rev-parse","HEAD"],cwd=Path(__file__).parent,text=True).strip())
    with np.load(source/"keyframes.npz",allow_pickle=False) as authored:
        poses = authored["qpos_xyzw"].copy()
    robot = reference.G1(kimodo,meta["interaction_profile"])
    # The middle pad stays on the rim through the hard stop. Slide beyond
    # the base lip while keeping the wrist low, then arc up in free air.
    offsets = dict(clear=[-.091,-.011,.003],air_open=[-.118,-.021,.012],
                   spread=[-.129,-.041,.073],leave=[-.134,-.049,.087])
    for name,offset in offsets.items():
        i = meta["stages"].index(name)
        meta["offsets"][i] = offset
        lid = Rotation.from_euler("y",meta["angles"][i]).as_matrix()
        orient,pad,_,_ = reference.easy_hand_goal(meta["asset"],reference.free_wrist_pitch(name,"easy_v3"))
        point = meta["hinge"]+lid@(np.asarray(meta["grip"])+offset)
        for _ in range(4):
            robot.reach(poses[i],point,lid@orient,pad)
    target.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent,prefix=".withdrawal-") as temporary:
        out = Path(temporary)/target.name
        out.mkdir()
        shutil.copy2(source/"sample.csv",out/"sample.csv")
        shutil.copytree(source/"sample_example",out/"sample_example")
        np.savez(out/"keyframes.npz",qpos_xyzw=poses,frames=meta["frames"])
        (out/"template.json").write_text(json.dumps(meta,indent=2,allow_nan=False))
        reference.align(argparse.Namespace(out=out,kimodo=kimodo))
        with np.load(out/"reference.npz",allow_pickle=False) as aligned, np.load(ref_path,allow_pickle=False) as old:
            data = dict(aligned)
            until = stages["closed"]+1
            for key,array in data.items():
                if array.ndim and len(array)==len(old["timestamps"]):
                    array[:until] = old[key][:until]
            data["contact_revision"] = revision
        np.savez_compressed(out/"reference.npz",**data)
        out.rename(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--kimodo",type=Path,required=True)
    parser.add_argument("--walk-manifest",type=Path,help="Resolve the same qualified gait under a different local mount")
    args = parser.parse_args()
    refine(args.source.resolve(),args.out.resolve(),args.kimodo.resolve(),
           args.walk_manifest.resolve() if args.walk_manifest else None)
