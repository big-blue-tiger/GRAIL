#!/usr/bin/env python3
"""复制数据集，裁剪末尾连续 drop=1 的帧及配套数据，默认输出到源目录名_no_release。"""
"""python grail/place_data_generater/migrate_no_release.py \
  --dataset-dir data/hf_dataset/data_update/data/pickup_table_slowturn_1600/ \
  --output-dir data/hf_dataset/data_update/data/pickup_table_slowturn_1600_no_release"""
import argparse, json, shutil
from pathlib import Path
import joblib
import numpy as np

def crop(value, n, keep):
    if isinstance(value, dict):
        if n and value and all(str(k).isdigit() for k in value):
            return {k: v for k, v in value.items() if int(k) < keep}
        return {k: (keep if k in {"total_frames", "num_frames", "n_frames", "length"} and v == n else
                    min(v, keep) if n and k == "place_release_start_frame" else
                    crop(v, *cuts.get(k, (n, keep)))) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return value[:keep] if len(value) == n else type(value)(crop(v, n, keep) for v in value)
    return value[:keep] if isinstance(value, np.ndarray) and value.ndim and len(value) == n else value
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--dataset-dir", type=Path, required=True)
parser.add_argument("--output-dir", type=Path)
args = parser.parse_args()
source = args.dataset_dir.resolve()
output = args.output_dir or source.with_name(source.name + "_no_release")
cuts = {}
for path in (source / "robot").rglob("*.pkl"):
    if path.name == "metadata.pkl":
        continue
    _, robot = next(iter(joblib.load(path).items()))
    n = keep = len(robot["root_trans_offset"])
    while keep and np.asarray(robot["policy_command_drop_button"][keep - 1]).item() == 1:
        keep -= 1
    # 内部 motion key 可能重复，只按唯一文件名记录裁剪长度。
    cuts[path.stem] = (n, keep)
shutil.copytree(source, output)
for path in output.rglob("*"):
    if not path.is_file() or path.relative_to(output).parts[0] in {"bps", "object_usd"}:
        continue
    n, keep = cuts.get(path.stem, (0, 0))
    if path.suffix == ".pkl":
        joblib.dump(crop(joblib.load(path), n, keep), path)
    elif path.suffix == ".json":
        path.write_text(json.dumps(crop(json.loads(path.read_text()), n, keep), ensure_ascii=False, indent=2))
    elif path.suffix == ".npy" and n:
        np.save(path, crop(np.load(path), n, keep))
    elif path.suffix == ".npz" and n:
        with np.load(path) as data: arrays = {k: crop(data[k], n, keep) for k in data.files}
        np.savez_compressed(path, **arrays)
