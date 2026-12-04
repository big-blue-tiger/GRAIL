"""Measure time and device memory for a zero-learning-rate SONIC training run."""
import argparse
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time


def used_memory(gpu):
    text = subprocess.check_output(["nvidia-smi","-i",str(gpu),"--query-gpu=memory.used",
                                    "--format=csv,noheader,nounits"],text=True)
    return int(text.strip())


def profile(args):
    sonic = Path(__file__).resolve().parents[2] / "imports/SONIC"
    args.out.mkdir(parents=True, exist_ok=False)
    log_path = args.out / "stdout.log"
    decay = args.iterations // 2
    cmd = [sys.executable, "gear_sonic/train_agent_trl.py",
           f"+exp=manager/universal_token/distill/{args.experiment}", f"num_envs={args.num_envs}",
           f"algo.config.num_learning_iterations={args.iterations}",
           f"algo.config.ppo_bc_loss_schedule.end_iteration={decay}",
           "algo.config.actor_learning_rate=0.0", "algo.config.critic_learning_rate=0.0",
           "++algo.config.adaptive_lr_min=0.0", "++algo.config.adaptive_lr_max=0.0",
           "callbacks.model_save.max_disk_usage=null", "algo.config.num_mini_batches=4",
           f"experiment_dir={args.out}/run"]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu), WANDB_MODE="offline",
               LAPTOP_REFERENCE_DIR=str(args.reference_dir), OMNI_KIT_ACCEPT_EULA="YES")
    baseline = used_memory(args.gpu)
    peak = baseline
    with log_path.open("w") as log:
        process = subprocess.Popen(cmd, cwd=sonic, env=env, stdout=log, stderr=subprocess.STDOUT)
        while process.poll() is None:
            peak = max(peak,used_memory(args.gpu))
            time.sleep(.5)
    output = log_path.read_text(errors="replace")
    seconds = [float(x) for x in re.findall(r"Iteration time:\s*([\d.]+)s",output)]
    result = dict(experiment=args.experiment, gpu=args.gpu, num_envs=args.num_envs, reference=str(args.reference_dir),
                  code_sha=env.get("LAPTOP_CODE_SHA"), command=cmd, exit_code=process.returncode,
                  baseline_mib=baseline, peak_device_used_mib=peak, peak_above_baseline_mib=peak-baseline,
                  sampling_seconds=.5, seconds_per_iteration=seconds, bc_end=decay)
    if process.returncode == 0 and len(seconds) == args.iterations:
        result.update(bc_median_s=statistics.median(seconds[1:decay]),
                      ppo_median_s=statistics.median(seconds[decay:]))
    (args.out / "profile.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)
    if len(seconds)!=args.iterations or process.returncode:
        print(output[-4000:], file=sys.stderr)
        raise SystemExit(process.returncode or 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=("laptop_close_only", "laptop_walk_close"),
                        default="laptop_close_only")
    parser.add_argument("--gpu",type=int,required=True)
    parser.add_argument("--num-envs",type=int,required=True)
    parser.add_argument("--iterations",type=int,default=8)
    parser.add_argument("--reference-dir",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    if args.iterations < 4:
        parser.error("Need at least two iterations per regime")
    args.out = args.out.resolve()
    args.reference_dir = args.reference_dir.resolve()
    profile(args)
