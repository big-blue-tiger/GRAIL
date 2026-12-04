"""Compare a generated batch of Kimodo walks with the GRAIL guides they used."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from grail.laptop_data.reference import G1
from grail.laptop_data.walk_compare import gait_metrics
from grail.walk_data_tool.export_kimodo_end_frame import trajectory_qpos


def walking_profile(poses, fps, robot):
    profile = gait_metrics(poses, fps, robot)
    xy = gaussian_filter1d(poses[:, :2], .05*fps, axis=0)
    distance = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    for second in (1, 2):
        segment = distance[round((second-1)*fps):round(second*fps)]
        profile[f"second_{second}_distance_m"] = float(segment.sum()) if len(segment) else None
        profile[f"second_{second}_max_speed_m_s"] = float(segment.max()*fps) if len(segment) else None
    return profile


def quantiles(values):
    usable = [value for value in values if value is not None]
    return dict(n=len(usable), p10_p50_p90=np.quantile(usable, [.1, .5, .9]).tolist() if usable else None)


def compare_batch(batch, library, robot, selection=None):
    library_digest = sha256(library.read_bytes()).hexdigest()
    guide_profiles, trials = {}, []
    selection_digest = None
    if selection is None:
        refs = {path: None for path in sorted(batch.glob("*/reference.npz")) if not path.parent.name.startswith(".")}
    else:
        manifest = selection.read_bytes()
        selection_digest = sha256(manifest).hexdigest()
        entries = json.loads(manifest)["references"]
        refs = {batch/entry["path"]: entry for entry in entries}
        if len(refs) != len(entries):
            raise ValueError("The selection repeats a reference")
    for path, entry in refs.items():
        template = json.loads(path.with_name("template.json").read_text())
        if entry is not None:
            if template["asset"] != entry["asset"] or sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
                raise ValueError(f"The selected reference differs from its qualified entry at {path}")
            contact_digest = entry.get("contact_trace_sha256")
            if contact_digest and sha256(path.with_name("contact_fixture.npz").read_bytes()).hexdigest() != contact_digest:
                raise ValueError(f"The selected contact trace differs from its qualified entry at {path}")
        guide = template["grail_walk_guide"]
        if guide["library_sha256"] != library_digest:
            raise ValueError(f"The recorded GRAIL guide library differs at {path}")
        digest = guide["sha256"]
        if digest not in guide_profiles:
            source = library.parent/guide["library_entry"]
            if sha256(source.read_bytes()).hexdigest() != digest:
                raise ValueError(f"GRAIL guide hash mismatch at {source}")
            with np.load(source, allow_pickle=False) as data:
                fps = 1/np.median(np.diff(data["timestamps"]))
                guide_profiles[digest] = walking_profile(data["qpos_xyzw"], fps, robot)
        with np.load(path, allow_pickle=False) as data:
            if list(data["dof_names"]) != robot.names:
                raise ValueError(f"Unexpected G1 joint order at {path}")
            poses = trajectory_qpos(data)
            stop = template["walk_approach"]["stop_frame"]
            pregrasp = template["walk_approach"]["pregrasp_frame"]
            generated = walking_profile(poses[:stop+1], float(data["fps"]), robot)
        roll_pitch = Rotation.from_quat(poses[pregrasp:, 3:7]).as_euler("xyz", degrees=True)[:, :2]
        operation_tilt = float(np.linalg.norm(roll_pitch, axis=1).max())
        trials.append(dict(trial=path.parent.name, asset=template["asset"], seed=template["seed"],
                           guide=guide["motion"], guide_sha256=digest, generated=generated,
                           grail=guide_profiles[digest], manipulation_pelvis_peak_deg=operation_tilt))
    if not trials:
        raise ValueError(f"No generated references at {batch}")
    metrics = {}
    for name in ("generated", "grail"):
        metrics[name] = {key: quantiles(row[name][key] for row in trials)
                         for key in trials[0][name] if key != "step_length_m"}
    return dict(recorded_utc=datetime.now(timezone.utc).isoformat(), kind="reference_kinematics",
                library_sha256=library_digest, selection_sha256=selection_digest,
                counts=dict(Counter(row["asset"] for row in trials)),
                distinct_guides=len(guide_profiles), metrics=metrics,
                manipulation_pelvis_peak_deg=quantiles(row["manipulation_pelvis_peak_deg"] for row in trials),
                trials=trials)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--guide-library", type=Path, required=True)
    parser.add_argument("--kimodo", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--selection", type=Path, help="Audit only the references pinned by selected.json")
    args = parser.parse_args()
    report = compare_batch(args.batch, args.guide_library, G1(args.kimodo), args.selection)
    pending = args.out.with_suffix(".pending")
    pending.write_text(json.dumps(report, indent=2, allow_nan=False))
    pending.replace(args.out)
    print(json.dumps({key: value for key, value in report.items() if key != "trials"}), flush=True)
