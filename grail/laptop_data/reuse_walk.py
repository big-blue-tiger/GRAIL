"""Reuse a qualified gait for the identical asset, seed and table configuration."""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def selected_walks(manifest, assets, first_seed, count):
    content = manifest.read_bytes()
    manifest_hash = hashlib.sha256(content).hexdigest()
    by_asset = {asset: {} for asset in assets}
    for entry in json.loads(content)["references"]:
        asset = entry["asset"]
        if asset not in by_asset:
            continue
        path = manifest.parent/entry["path"]
        prefix, number = path.parent.name.rsplit("_",1)
        seed = int(number)
        if prefix != asset or seed in by_asset[asset]:
            raise ValueError(f"Invalid or duplicate selected walk {path}")
        if seed >= first_seed:
            by_asset[asset][seed] = dict(path=str(path),sha256=entry["sha256"],
                manifest=str(manifest),manifest_sha256=manifest_hash)
    if any(len(items)<count for items in by_asset.values()):
        raise ValueError("Too few selected walks after the first seed for the requested assets")
    return sorted((seed,asset,items[seed]) for asset,items in by_asset.items()
                  for seed in sorted(items)[:count])


def check_scene(source, asset, seed, base, theta, fps):
    path = Path(source["path"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != source["sha256"]:
        raise ValueError(f"Qualified walk checksum changed at {path}")
    metadata_path = path.with_name("template.json")
    content = metadata_path.read_bytes()
    source["template_sha256"] = hashlib.sha256(content).hexdigest()
    meta = json.loads(content)
    if ((meta["asset"],meta["seed"],meta["mode"],meta["stance_alignment"]) !=
            (asset,seed,"walk_close","front") or not np.isclose(meta["fps"],fps)
            or not np.allclose(meta["base"],base,atol=1.e-8,rtol=0.)
            or not np.isclose(meta["angles"][0],theta,atol=1.e-8,rtol=0.)):
        raise ValueError(f"The selected gait has a different scene at {path}")
    return meta


def write_segment(out, meta, robot, pregrasp):
    source = meta["reused_walk"]
    pre = meta["walk_approach"]["pregrasp_frame"]
    count = pre+meta["overlap_frames"]
    with np.load(source["path"],allow_pickle=False) as ref:
        old_pre = ref["stage_frames"][ref["stage_names"].tolist().index("pregrasp")]
        if (old_pre != pre or list(ref["dof_names"]) != robot.names
                or not np.allclose(ref["timestamps"][:count],np.arange(count)/meta["fps"])
                or np.any(ref["hand_contact"][:pre])):
            raise ValueError(f"Selected gait has incompatible timing, joints or contacts at {source['path']}")
        q = np.column_stack((ref["root_trans_offset"][:count],ref["root_rot"][:count],ref["dof"][:count]))
    pregrasp[:] = q[pre]
    start = Rotation.from_euler("z",meta["start_yaw"])
    q[:,:3] = start.inv().apply(q[:,:3]-np.r_[meta["start_xy"],0.])
    q[:,3:7] = (start.inv()*Rotation.from_quat(q[:,3:7])).as_quat()[:,[3,0,1,2]]
    folder = out/"segments/walk"
    (folder/"sample_example").mkdir(parents=True,exist_ok=True)
    np.savetxt(folder/"sample.csv",q,delimiter=",",fmt="%.17g")
    (folder/"sample_example/meta.json").write_text(json.dumps(dict(duration=count/meta["fps"],
        source_reference_sha256=source["sha256"],source="qualified walk")))
    meta["segments"].append(dict(name="walk",directory="segments/walk",source="qualified walk",
        seed=meta["seed"],expected_frames=count,fps=meta["fps"]))


def restore_stride(data, meta):
    """Keep every moving stride and its measurements bit-exact through foot plant."""
    source = meta["reused_walk"]
    stop = meta["walk_approach"]["stop_frame"]
    with np.load(source["path"],allow_pickle=False) as old:
        for key in ("root_trans_offset","root_rot","dof","raw_root_trans_offset","raw_root_rot","raw_dof",
                    "right_pinch_proxy_xyz","raw_pinch_proxy_xyz","right_ik_target_xyz","right_ik_target_error_m",
                    "right_palm_normal_xyz","right_pinch_axis_xyz","right_thumb_pad_xyz","right_index_pad_xyz",
                    "right_middle_pad_xyz","right_pad_normal_gap_m","right_pad_separation_m",
                    "corrected_hand_angle_rad","raw_angle_rad","walk_arm_correction_rad","walk_guard_delta_rad",
                    "walk_desk_lid_clearance_m","walk_raw_desk_lid_clearance_m"):
            data[key][:stop+1] = old[key][:stop+1]
    source["exact_through_frame"] = stop
    source["exact_through_time_s"] = stop/meta["fps"]
