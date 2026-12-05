"""Publish verified Isaac Sim videos for a fixed policy checkpoint."""
import argparse
from collections import defaultdict, deque
from datetime import date
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from grail.laptop_data.archive_rollouts import digest, render_native
from grail.laptop_data.inspect_policy import inspect_episode


ASSETS = {"close_only": ("00015",), "walk_close": ("00006", "00014", "00015")}
CASES_PER_ASSET = 100
SEEDS = {"close_only": 418207, "walk_close": 721034}


def read_evaluation(directory, checkpoint, task, iteration):
    report = json.loads((directory / "evaluation.json").read_text())
    expected = {(asset, case) for asset in ASSETS[task] for case in range(CASES_PER_ASSET)}
    episodes = report["episodes"]
    actual = {(row["asset"], row["case"]) for row in episodes}
    if (report["scene_check"] or report["demonstrations_loaded"] or report["teacher_observation_present"]
            or report["checkpoint_iteration"] != iteration or report["seed"] != SEEDS[task]
            or report["action_selection"] != ("sampled" if task == "close_only" else "mean")
            or report["checkpoint_sha256"] != digest(checkpoint)
            or set(report["by_asset"]) != set(ASSETS[task]) or actual != expected or len(episodes) != len(expected)):
        raise ValueError(f"Incomplete or mismatched checkpoint evaluation in {directory}")
    for row in episodes:
        trace = f"{row['asset']}_{row['case']:03d}.npz"
        if row["trace"] != trace or not (directory / trace).is_file():
            raise ValueError(f"Missing evaluation trace: {trace}")
    return report


def representative_cases(episodes, count):
    """Alternate assets and terminal outcomes, starting with the median final angle of each group."""
    by_asset = defaultdict(lambda: defaultdict(list))
    for episode in episodes:
        by_asset[episode["asset"]][episode["reason"]].append(episode)

    def per_asset(groups):
        queues = []
        for reason in sorted(groups, key=lambda reason: (reason != "closed", -len(groups[reason]), reason)):
            ordered = sorted(groups[reason], key=lambda episode: (episode["final_deg"], episode["case"]))
            middle = (len(ordered) - 1) / 2
            indices = sorted(range(len(ordered)), key=lambda index: abs(index - middle))
            queues.append(deque(ordered[index] for index in indices))
        while any(queues):
            for queue in queues:
                if queue:
                    yield queue.popleft()

    assets = [iter(per_asset(by_asset[key])) for key in sorted(by_asset)]
    selected = []
    while assets and len(selected) < count:
        asset = assets.pop(0)
        episode = next(asset, None)
        if episode is not None:
            selected.append(episode)
            assets.append(asset)
    if len(selected) != count:
        raise ValueError(f"Expected {count} distinct representative episodes")
    return selected


def render_episode(directory, episode, native_dir, stem, usd_dir, gpu=None):
    trace = directory / episode["trace"]
    trace_hash = digest(trace)
    movie = native_dir / f"{stem}.mp4"
    metadata = native_dir / f"{stem}.json"
    if movie.is_file() and metadata.is_file():
        record = json.loads(metadata.read_text())
        if record["trace_sha256"] == trace_hash and record["video_renderer"]["sha256"] == digest(movie):
            return movie, metadata
    with TemporaryDirectory(prefix=".native-", dir=native_dir) as workspace:
        copy = Path(workspace) / trace.name
        shutil.copy2(trace, copy)
        rendered, renderer = render_native(copy, usd_dir, gpu=gpu, timeout=600)
        record = dict(episode=episode, video=movie.name, trace_sha256=trace_hash, video_renderer=renderer,
                      motion_metrics=inspect_episode(trace, episode, plot=False))
        result = Path(workspace) / metadata.name
        result.write_text(json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
        rendered.replace(movie)
        result.replace(metadata)
    print(f"Rendered {movie.name}", flush=True)
    return movie, metadata


def publish_selected(directory, checkpoint, report, task, iteration, selected, render):
    destination = directory / "export"
    if (destination / "SHA256SUMS").is_file():
        return
    with TemporaryDirectory(prefix=".export-", dir=directory) as workspace:
        stage = Path(workspace)
        videos = []
        for episode in selected:
            movie, metadata = render(episode)
            videos.append(dict(video=movie.name, metadata=metadata.name, trace=episode["trace"],
                               asset=episode["asset"], case=episode["case"], reason=episode["reason"]))
            for file in (movie, metadata):
                shutil.copy2(file, stage / file.name)

        for episode in (selected if task == "close_only" else report["episodes"]):
            trace = episode["trace"]
            shutil.copy2(directory / trace, stage / trace)
        for source in (directory / "evaluation.json", checkpoint.parent / "laptop_io.json",
                       checkpoint.parent / "config.yaml"):
            shutil.copy2(source, stage / source.name)
        index = dict(task=task, checkpoint_iteration=iteration, checkpoint_sha256=report["checkpoint_sha256"],
                     evaluation_cases=len(report["episodes"]), native_videos=len(videos),
                     local_videos=videos, selection="Median final angle by asset and outcome, balanced across groups")
        if task == "close_only":
            index["server_render_target"] = len(report["episodes"])
        (stage / "index.json").write_text(json.dumps(index, indent=2, ensure_ascii=False) + "\n")
        hashes = "".join(f"{digest(file)}  {file.name}\n" for file in sorted(stage.iterdir()))
        (stage / "SHA256SUMS").write_text(hashes)
        stage.replace(destination)
    print(f"Ready for transfer: {destination}", flush=True)


def export(directory, checkpoint, task, iteration, day, usd_dir, gpu=None):
    report = read_evaluation(directory, checkpoint, task, iteration)
    selected = representative_cases(report["episodes"], count=10)
    native_dir = directory / "native"
    native_dir.mkdir(exist_ok=True)
    stamp = f"{day:%Y%m%d}_{'桌前合盖' if task == 'close_only' else '走路合盖'}-新版奖励-BC2000第{iteration:04d}次"

    def render(episode):
        stem = f"{stamp}-{episode['asset']}-{episode['case']:03d}_v01"
        return render_episode(directory, episode, native_dir, stem, usd_dir, gpu)

    publish_selected(directory, checkpoint, report, task, iteration, selected, render)
    if task != "close_only":
        return

    # A failed clip must not stop the remaining server renders or withhold the local selection.
    failed = []
    movies = []
    for episode in report["episodes"]:
        try:
            movie, metadata = render(episode)
            movies.append(dict(video=movie.name, metadata=metadata.name))
        except (subprocess.SubprocessError, OSError, ValueError) as error:
            print(f"Could not render {episode['trace']}: {error}", flush=True)
            failed.append(episode["trace"])
    if failed:
        raise RuntimeError(f"Rendering still incomplete for {', '.join(failed)}")
    with TemporaryDirectory(prefix=".inventory-", dir=native_dir) as workspace:
        inventory = Path(workspace) / "render_complete.json"
        inventory.write_text(json.dumps(dict(checkpoint_sha256=report["checkpoint_sha256"], videos=movies),
                                        indent=2, ensure_ascii=False) + "\n")
        inventory.replace(native_dir / inventory.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--task", choices=tuple(ASSETS), required=True)
    parser.add_argument("--iteration", type=int, required=True)
    parser.add_argument("--date", type=date.fromisoformat, required=True)
    parser.add_argument("--usd-dir", type=Path, required=True)
    parser.add_argument("--render-gpu", type=int, help="Isaac Sim Vulkan GPU index")
    args = parser.parse_args()
    export(args.directory, args.checkpoint, args.task, args.iteration, args.date, args.usd_dir, args.render_gpu)


if __name__ == "__main__":
    main()
