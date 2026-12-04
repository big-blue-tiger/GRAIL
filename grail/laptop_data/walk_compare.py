"""Compare laptop approaches to the stitched GRAIL walking clips."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from grail.laptop_data.reference import G1
from grail.laptop_data.replay import find_replay_video
from grail.walk_data_tool.export_kimodo_end_frame import trajectory_qpos


def gait_metrics(poses, fps, robot):
    duration = (len(poses)-1)/fps
    xy = gaussian_filter1d(poses[:, :2], .05*fps, axis=0)
    speed = np.linalg.norm(np.diff(xy, axis=0), axis=1)*fps
    moving = speed > .18
    rotation = Rotation.from_quat(poses[:, 3:7]).as_euler("xyz", degrees=True)
    tilt = np.linalg.norm(rotation[:, :2], axis=1)
    turn = (rotation[-1, 2]-rotation[0, 2]+180.) % 360.-180.
    result = dict(duration_s=duration, distance_m=float(np.linalg.norm(xy[-1]-xy[0])),
                  turn_deg=float(turn), moving_speed_m_s=float(speed[moving].mean()) if moving.any() else 0.,
                  peak_speed_p95_m_s=float(np.quantile(speed, .95)),
                  pelvis_tilt_p95_deg=float(np.quantile(tilt, .95)))
    lengths = {}
    for side in ("left", "right"):
        ankle = np.array([robot.fk(p, f"{side}_ankle_roll_link")[0] for p in poses])
        ankle = gaussian_filter1d(ankle, .03*fps, axis=0)
        floor = np.quantile(ankle[:, 2], .15)
        swing = ankle[:, 2] > floor+.018
        edges = np.diff(np.r_[False, swing, False].astype(int))
        steps = []
        for first, end in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
            if end-first < max(2, round(.10*fps)) or first == 0 or end == len(ankle):
                continue
            excursion = float(np.linalg.norm(ankle[end, :2]-ankle[first-1, :2]))
            if excursion >= .03:
                steps.append(excursion)
        lengths[side] = steps
    left, right = (lengths[side] for side in ("left", "right"))
    steps = left+right
    result.update(step_length_m=lengths, step_count=len(steps),
                  short_step_fraction=float(np.mean(np.asarray(steps) < .12)) if steps else None,
                  left_right_mean_step_length_difference_m=abs(float(np.mean(left)-np.mean(right)))
                  if left and right else None)
    return result


def baseline_approaches(dataset, robot):
    import joblib

    output = []
    for file in sorted((dataset/"robot").glob("*.pkl")):
        video = dataset/"vis"/f"{file.stem}.mp4"
        if not video.exists():
            continue
        stop = joblib.load(dataset/"meta"/file.name)["transition_start_frame"]
        motions = joblib.load(file)
        if len(motions) != 1:
            raise ValueError(f"Expected one motion for the recorded video {video}")
        motion = next(iter(motions.values()))
        poses = trajectory_qpos(motion)
        if not 2 <= stop < len(poses):
            raise ValueError(f"Invalid walking range in {file}")
        metrics = gait_metrics(poses[:stop+1], float(motion["fps"]), robot)
        output.append(dict(clip=file.stem, **metrics))
    if not output:
        raise ValueError(f"No matched walking videos and motion data in {dataset}")
    return output


def compare_video(candidate, candidate_s, original, original_s, destination):
    import cv2

    # Keep original playback rates and freeze the first scene to arrive.
    # In a laptop replay, the first third of the frame is the full-body view.
    length = max(candidate_s, original_s)
    filters = (
        f"[0:v]trim=duration={candidate_s:.6f},crop=iw/3:ih:0:0,setsar=1,"
        "scale=854:480:force_original_aspect_ratio=decrease:force_divisible_by=2,"
        "pad=854:480:(ow-iw)/2:(oh-ih)/2,format=yuv420p,"
        f"fps=30,tpad=stop_mode=clone:stop_duration={length:.6f}[laptop];"
        f"[1:v]trim=duration={original_s:.6f},setsar=1,"
        "scale=854:480:force_original_aspect_ratio=decrease:force_divisible_by=2,"
        "pad=854:480:(ow-iw)/2:(oh-ih)/2,format=yuv420p,"
        f"fps=30,tpad=stop_mode=clone:stop_duration={length:.6f}[grail];"
        "[laptop][grail]hstack[walks];[2:v]setsar=1,format=yuv420p[labels];"
        "[labels][walks]vstack=shortest=1"
    )
    labels = np.full((34, 1708, 3), 28, dtype=np.uint8)
    for x, label in ((18, "Kimodo"), (872, "GRAIL")):
        cv2.putText(labels,label,(x,23),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),1,cv2.LINE_AA)
    with tempfile.TemporaryDirectory(dir=destination.parent,prefix=".walk-compare-") as tmp:
        banner = Path(tmp)/"labels.png"
        pending = Path(tmp)/"comparison.mp4"
        if not cv2.imwrite(str(banner),labels):
            raise RuntimeError("Could not create walking comparison labels")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(candidate), "-i", str(original),
                        "-loop", "1", "-framerate", "30", "-i", str(banner),
                        "-filter_complex_threads", "1", "-filter_complex", filters,
                        "-t", str(length), "-c:v", "libx264", "-profile:v", "baseline",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(pending)], check=True)
        pending.replace(destination)


def save_walk_guide(dataset, clip, destination):
    import joblib

    original = dataset/"robot"/f"{clip}.pkl"
    motion = next(iter(joblib.load(original).values()))
    meta = dataset/"meta"/original.name
    stop = joblib.load(meta)["transition_start_frame"]
    poses = trajectory_qpos(motion)[:stop+1]
    np.savez_compressed(destination, qpos_xyzw=poses, timestamps=np.arange(len(poses))/motion["fps"],
                        source_motion=clip, motion_sha256=hashlib.sha256(original.read_bytes()).hexdigest(),
                        metadata_sha256=hashlib.sha256(meta.read_bytes()).hexdigest())


def export_guide_library(dataset, baseline, manifest):
    directory = manifest.parent/"guides"
    directory.mkdir(parents=True,exist_ok=True)
    entries = []
    for row in baseline:
        path = directory/f'{row["clip"]}.npz'
        save_walk_guide(dataset,row["clip"],path)
        entries.append(dict(file=str(path.relative_to(manifest.parent)),
                            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                            distance_m=row["distance_m"],turn_deg=row["turn_deg"]))
    pending = manifest.with_suffix(".pending")
    pending.write_text(json.dumps(dict(guides=entries),indent=2,allow_nan=False))
    pending.replace(manifest)


def walk_frames_10hz(trial, stop):
    import cv2

    physical_video = find_replay_video(trial, "contact_fixture")
    stem = "contact_fixture" if physical_video else "reference"
    video_path = physical_video or find_replay_video(trial, "reference")
    preview_only = video_path is None
    if preview_only:
        video_path = trial/(stem+"_walk_10hz.mp4")
    with np.load(trial/(stem+".npz"), allow_pickle=False) as trace:
        time = trace["timestamps"]
        trace_fps = float(trace["fps"])
        xy = gaussian_filter1d(trace["root_trans_offset"][:, :2], .05*trace_fps, axis=0)
        speed = np.linalg.norm(np.gradient(xy, time, axis=0), axis=1)
    video = cv2.VideoCapture(str(video_path))
    # A review sheet shows precisely 10 sampled instants per full second.
    # The physics video starts on the first control step, typically at .02 s.
    try:
        images = []
        requested = np.arange(0., stop, .1)
        count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = video.get(cv2.CAP_PROP_FPS)
        expected_frames = len(requested) if preview_only else min(len(time), max(2, round(len(time)*fps/trace_fps)))
        if not video.isOpened() or count != expected_frames:
            raise ValueError(f"{stem} video does not match the trace timeline at {trial}")
        captured = requested if preview_only else time[np.rint(np.linspace(0, len(time)-1, count)).astype(int)]
        for sec in requested:
            frame = int(np.abs(captured-sec).argmin())
            i = int(np.abs(time-captured[frame]).argmin())
            video.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, img = video.read()
            if not ok:
                raise ValueError(f"Unreadable video frame at {time[i]:.3f} s in {trial}")
            full = cv2.resize(img[:, :img.shape[1]//3], (360,288), interpolation=cv2.INTER_AREA)
            cv2.rectangle(full, (0,0), (360,25), (20,20,20), -1)
            label = f"{sec:.1f}s  trace {time[i]:.2f}s  {speed[i]:.2f} m/s"
            cv2.putText(full, label, (8,18), cv2.FONT_HERSHEY_SIMPLEX, .45, (240,240,240), 1, cv2.LINE_AA)
            images.append(full)
        paths = []
        for first in range(0,len(images),10):
            row = images[first:first+10]
            row.extend([np.zeros_like(row[0])]*(10-len(row)))
            sheet = np.vstack([np.hstack(row[:5]),np.hstack(row[5:])])
            path = trial/f"walk_review_10hz_{first//10}s.jpg"
            if not cv2.imwrite(str(path), sheet):
                raise RuntimeError(f"Could not write {path}")
            paths.append(str(path))
        return paths
    finally:
        video.release()


def compare(args):
    robot = G1(args.kimodo)
    baseline = baseline_approaches(args.dataset, robot)
    if args.export_guide_library:
        export_guide_library(args.dataset,baseline,args.export_guide_library)
    if not args.trial:
        return
    quantiles = {}
    for key in baseline[0].keys()-{"clip", "step_length_m"}:
        values = [row[key] for row in baseline if row[key] is not None]
        if values:
            quantiles[key] = np.quantile(values, [.10, .50, .90]).tolist()
    results = []
    for trial in args.trial:
        meta = json.loads((trial/"template.json").read_text())
        stop = meta["walk_approach"]["stop_frame"]
        with np.load(trial/"reference.npz", allow_pickle=False) as motion:
            if list(motion["dof_names"]) != robot.names:
                raise ValueError(f"Unexpected G1 joint order in {trial}")
            metrics = gait_metrics(trajectory_qpos(motion)[:stop+1], float(motion["fps"]), robot)
        match = min(baseline, key=lambda row: (row["distance_m"]-metrics["distance_m"])**2
                    + ((row["turn_deg"]-metrics["turn_deg"])/90.)**2)
        if meta.get("reused_walk"):
            source = meta["grail_walk_guide"]["motion"]
            match = next(row for row in baseline if row["clip"] == source)
        result = dict(trial=str(trial), version=meta["version"], **metrics, matched_grail=match)
        if args.export_guide:
            save_walk_guide(args.dataset, match["clip"], args.export_guide)
        if args.frames_10hz:
            result["review_sheets_10hz"] = walk_frames_10hz(trial, metrics["duration_s"])
        if args.video:
            video = find_replay_video(trial, "contact_fixture") or find_replay_video(trial, "reference")
            if video is None:
                raise ValueError(f"Render a three-view clip before comparing {trial}")
            destination = trial/"walk_comparison.mp4"
            compare_video(video, metrics["duration_s"]+.33, args.dataset/"vis"/f'{match["clip"]}.mp4',
                          match["duration_s"]+.33, destination)
            result["comparison_video"] = str(destination)
        results.append(result)
    report = dict(grail_video_count=len(baseline), grail_quantiles=["p10", "p50", "p90"],
                  grail_metrics=quantiles, trials=results)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--kimodo", type=Path, required=True)
    parser.add_argument("--trial", type=Path, nargs="+", default=[])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--frames-10hz", action="store_true")
    parser.add_argument("--export-guide", type=Path, help="Save the closest GRAIL gait as a v17 keyframe guide")
    parser.add_argument("--export-guide-library",type=Path,help="Export GRAIL gaits and their distance/turn index")
    args = parser.parse_args()
    if not args.trial and not args.export_guide_library:
        parser.error("Provide --trial and --output, or --export-guide-library")
    if args.trial and args.output is None:
        parser.error("--trial requires --output")
    if args.export_guide is not None and len(args.trial) != 1:
        parser.error("--export-guide requires one --trial")
    compare(args)
