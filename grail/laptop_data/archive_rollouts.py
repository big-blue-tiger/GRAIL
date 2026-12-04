"""Archive independent Isaac laptop rollouts with native 15 fps RTX rendering."""
import argparse
from datetime import date
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from grail.laptop_data.inspect_policy import inspect_episode


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def select_vulkan_gpu(environment):
    """Prefer the enumerated Vulkan device with the most available memory."""
    try:
        summary = subprocess.check_output(["vulkaninfo", "--summary"], env=environment,
                                          stderr=subprocess.DEVNULL, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return 0
    memory_by_uuid = {}
    try:
        devices = subprocess.run(["nvidia-smi", "-L"], env=environment, capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return 0
    for index, uuid in re.findall(r"^GPU (\d+):.*\(UUID: GPU-([\da-fA-F-]+)\)", devices.stdout, re.MULTILINE):
        try:
            memory = subprocess.check_output(["nvidia-smi", "-i", index, "--query-gpu=memory.free",
                                             "--format=csv,noheader,nounits"], env=environment,
                                             stderr=subprocess.DEVNULL, text=True, timeout=5)
            memory_by_uuid[uuid] = int(memory.strip())
        except (OSError, ValueError, subprocess.SubprocessError):
            continue
    candidates = []
    for match in re.finditer(r"^GPU(\d+):\s*\n(.*?)(?=^GPU\d+:|\Z)", summary, re.MULTILINE | re.DOTALL):
        uuid = re.search(r"deviceUUID\s*=\s*([\da-fA-F-]+)", match[2])
        if uuid is not None and uuid[1] in memory_by_uuid:
            candidates.append((memory_by_uuid[uuid[1]], int(match[1])))
    return max(candidates, key=lambda item: item[0])[1] if candidates else 0


def render_native(trace, usd_dir, gpu, timeout=None):
    import cv2
    import numpy as np

    environment = os.environ.copy()
    # CUDA and Kit use different ordinals, so don't inherit the training CUDA mask.
    environment.pop("CUDA_VISIBLE_DEVICES", None)
    with TemporaryDirectory(prefix=".isaac-rtx-", dir=trace.parent) as runtime:
        environment["XDG_RUNTIME_DIR"] = runtime
        if gpu is None:
            gpu = select_vulkan_gpu(environment)
        subprocess.run([sys.executable, "-m", "grail.laptop_data.replay", str(trace), "--usd-dir", str(usd_dir),
                        "--gpu", str(gpu), "--disable-ngx", "--render-hz", "15"], env=environment, check=True,
                       timeout=timeout)
    movie = trace.with_name(trace.stem + "_15hz_views.mp4")
    with np.load(trace, allow_pickle=False) as rollout:
        trace_frames = len(rollout["timestamps"])
        expected_frames = min(trace_frames, max(2, round(trace_frames * 15. / float(rollout["fps"]))))
    reader = cv2.VideoCapture(str(movie))
    try:
        ok, image = reader.read()
        fps = reader.get(cv2.CAP_PROP_FPS)
        frames = int(reader.get(cv2.CAP_PROP_FRAME_COUNT))
        if not ok or image[28:].max() == 0 or abs(fps - 15.) > .01 or frames != expected_frames:
            raise ValueError(f"Invalid native Isaac Sim video for {trace}")
        renderer = dict(engine="NVIDIA Isaac Sim", graphics_api="Vulkan", capture="Omniverse Replicator RGB",
                        motion_source="Recorded Isaac Sim policy rollout", resolution_px=[image.shape[1], image.shape[0]],
                        frames=frames, sha256=digest(movie))
    finally:
        reader.release()
    return movie, renderer


def publish(directory, usd_dir, output, day, task, description, version, gpu=None):
    report_path = directory / "evaluation.json"
    report = json.loads(report_path.read_text())
    if (not report.get("checkpoint") or report["scene_check"] or report["demonstrations_loaded"]
            or report["teacher_observation_present"]):
        raise ValueError("Archive a trained policy evaluated without its reference motions")
    candidates = {}
    for episode in report["episodes"]:
        if not episode["success"]:
            continue
        asset, case = episode["asset"], episode["case"]
        trace = directory / f"{asset}_{case:03d}.npz"
        if trace.name != episode["trace"]:
            raise ValueError(f"Unexpected trace name for {asset} case {case}")
        metrics = inspect_episode(trace, episode, plot=False)
        peak = metrics.get("peak_right_arm_joint_speed_deg_s")
        # Prefer a measured open and settled hand before comparing arm speed.
        unsettled = "settled_after_open_s" in metrics and metrics["settled_after_open_s"] is None
        key = (metrics.get("air_open_s") is None, unsettled, float("inf") if peak is None else peak, case)
        if asset not in candidates or key < candidates[asset][0]:
            candidates[asset] = (key, trace, episode, metrics)

    output.mkdir(parents=True, exist_ok=True)
    for asset, (_, trace, episode, metrics) in sorted(candidates.items()):
        stem = f"{day:%Y%m%d}_{description}-{asset}_v{version:02d}"
        video_name, trace_name, report_name = (f"{stem}.{suffix}" for suffix in ("mp4", "npz", "json"))
        metadata = dict(task=task, checkpoint=report["checkpoint"],
                        checkpoint_sha256=report.get("checkpoint_sha256"),
                        checkpoint_iteration=report.get("checkpoint_iteration"),
                        evaluations_per_asset=report["by_asset"], seed=report["seed"],
                        action_selection=report.get("action_selection"), demonstrations_loaded=False,
                        episode={**episode, "trace": trace_name}, measured_metrics=metrics,
                        video=video_name, video_fps=15, npz_sha256=digest(trace),
                        source_evaluation=os.path.relpath(report_path, output))
        recorded = output / report_name
        previous = json.loads(recorded.read_text()) if recorded.exists() else None
        renderer = previous.pop("video_renderer", {}) if previous is not None else {}
        if previous is not None and previous != metadata:
            raise FileExistsError(f"Archive version already describes a different evaluation: {recorded}")

        ready = (renderer.get("capture") == "Omniverse Replicator RGB" and (output / video_name).is_file()
                 and (output / trace_name).is_file() and digest(output / trace_name) == metadata["npz_sha256"]
                 and digest(output / video_name) == renderer.get("sha256"))
        if not ready:
            with TemporaryDirectory(prefix=".laptop-rollout-", dir=output) as pending:
                stage = Path(pending)
                archived_trace = stage / trace_name
                shutil.copy2(trace, archived_trace)
                movie, metadata["video_renderer"] = render_native(archived_trace, usd_dir, gpu)
                archived_trace.replace(output / trace_name)
                movie.replace(output / video_name)
                meta_file = stage / report_name
                meta_file.write_text(json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
                meta_file.replace(recorded)
        print(output / video_name, flush=True)
    missing = sorted(report["by_asset"].keys() - candidates.keys())
    if missing:
        print(f"No successful rollouts to archive for {', '.join(missing)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--usd-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--date", required=True, type=date.fromisoformat)
    parser.add_argument("--task", required=True, choices=("close_only", "walk_close"))
    parser.add_argument("--description", required=True)
    parser.add_argument("--version", required=True, type=int)
    parser.add_argument("--gpu", type=int, help="Isaac Sim Vulkan GPU index (default selects an available GPU)")
    args = parser.parse_args()
    if Path(args.description).name != args.description or not args.description.strip() or args.version < 1:
        parser.error("Use a descriptive filename segment and a positive version")
    publish(args.directory.resolve(), args.usd_dir.resolve(), args.output.resolve(), args.date,
            args.task, args.description, args.version, args.gpu)
