"""Generate versioned Kimodo laptop candidates while reusing the frozen model."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager, nullcontext
import fcntl
import hashlib
from itertools import groupby
import json
import multiprocessing
import os
from pathlib import Path
import sys

import numpy as np

from grail.laptop_data import reference


@contextmanager
def device_slot(path):
    """Let an independent Isaac evaluation reserve the same surviving device."""
    if path is None:
        yield
        return
    with path.open("a") as slot:
        fcntl.flock(slot,fcntl.LOCK_EX)
        yield


def scheduled_assets(assets, path):
    for asset in assets:
        with device_slot(path):
            yield asset


def finish_trial(opts, directory, model_name):
    partial = opts.out
    template_path = partial/"template.json"
    template = json.loads(template_path.read_text())
    try:
        if "segments" in template:
            reference.join_walk_samples(partial)
        reference.align(opts)
    except reference.ReferenceQualityError as exc:
        (partial/"rejected.json").write_text(json.dumps(dict(reason=str(exc),asset=opts.asset,seed=opts.seed)))
    template = json.loads(template_path.read_text())
    for part in [template,*template.get("segments",[])]:
        if part.get("command"):
            part["command"] = [v.replace(str(partial),str(directory)) for v in part["command"]]
    template.update(model=model_name, model_fps=opts.fps, denoising_steps=100,
                    sampling_device=opts.sampling_device, torch_version=opts.torch_version,
                    batch_code_sha=os.environ.get("LAPTOP_CODE_SHA"))
    template_path.write_text(json.dumps(template,indent=2,allow_nan=False))
    partial.rename(directory)
    status = "Rejected" if (directory/"rejected.json").exists() else "Generated"
    print(f"{status} {directory.name}",flush=True)


def generate(args, pool=None):
    sys.path.insert(0, str(args.kimodo))
    import torch
    from kimodo import load_model
    from kimodo.constraints import load_constraints_lst
    from kimodo.exports.motion_io import save_kimodo_npz
    from kimodo.exports.mujoco import MujocoQposConverter
    from kimodo.scripts.generate import get_texts_and_num_frames_from_prompt
    from kimodo.tools import seed_everything

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    slot = getattr(args,"device_lock",None)
    with device_slot(slot):
        model, resolved = load_model("Kimodo-G1-RP-v1", device=device, default_family="Kimodo",
                                     return_resolved_name=True)
    sampling_device = ("cpu" if device=="cpu" else
                       str(getattr(torch.cuda.get_device_properties(0),"uuid",os.environ.get("CUDA_VISIBLE_DEVICES",device))))
    if resolved != "kimodo-g1-rp":
        raise ValueError(f"Unexpected Kimodo model {resolved}")
    class PromptCache(torch.nn.Module):
        def __init__(self, encoder):
            super().__init__()
            self.encoder = encoder
            self.features = {}

        def forward(self, texts):
            key = tuple(texts)
            if key not in self.features:
                self.features[key] = self.encoder(texts)
            features,lengths = self.features[key]
            return features.clone(), list(lengths)

    model.text_encoder = PromptCache(model.text_encoder)
    converter = MujocoQposConverter(model.skeleton)
    version = hashlib.sha256(Path(reference.__file__).read_bytes()).hexdigest()
    guide_sha = hashlib.sha256(args.walk_guide.read_bytes()).hexdigest() if args.walk_guide else None
    guide_library = args.walk_guide is not None and args.walk_guide.suffix == ".json"
    args.out.mkdir(parents=True, exist_ok=True)
    pending = []
    if args.reuse_walk_manifest:
        work = reference.reuse_walk.selected_walks(args.reuse_walk_manifest.resolve(),args.assets,args.first_seed,args.count)
    else:
        work = ((seed,asset,None) for seed in range(args.first_seed,args.first_seed+args.count) for asset in args.assets)
    for seed, cases in groupby(work,key=lambda case:case[0]):
        for _, asset, reused in scheduled_assets(cases,slot):
            directory = args.out / f"{asset}_{seed:06d}"
            dst = directory / "reference.npz"
            rejected = directory / "rejected.json"
            if dst.exists() or rejected.exists():
                saved = json.loads((directory / "template.json").read_text())
                if (saved["generator_sha256"] != version or
                        saved["version"] != reference.WALK_VERSIONS[args.walk_version] or
                        saved.get("interaction_profile","legacy") != args.interaction_profile or
                        (saved["asset"],saved["seed"],saved["mode"]) != (asset, seed, args.mode)):
                    raise ValueError(f"{directory} is from a different template or scene")
                actual_source = saved.get("reused_walk",{})
                for key in ("sha256","manifest_sha256"):
                    if actual_source.get(key) != (reused or {}).get(key):
                        raise ValueError(f"{directory} used a different approved walk")
                if dst.exists():
                    with np.load(dst) as complete:
                        if complete["dof"].shape[0] != len(complete["timestamps"]):
                            raise ValueError(f"Incomplete trial at {dst}")
                if guide_sha is not None:
                    guide = saved["grail_walk_guide"]
                    if guide.get("library_sha256" if guide_library else "sha256") != guide_sha:
                        raise ValueError(f"{directory} used a different GRAIL guide")
                    if guide_library:
                        entry = args.walk_guide.parent/guide["library_entry"]
                        if hashlib.sha256(entry.read_bytes()).hexdigest() != guide["sha256"]:
                            raise ValueError(f"{directory} used a different GRAIL library entry")
                continue
            # All publication is by directory rename, so a power loss cannot expose
            # a partial reference to a concurrent qualification pass.
            partial = args.out / f".{directory.name}.pending"
            opts = argparse.Namespace(kimodo=args.kimodo, out=partial, asset=asset, mode=args.mode,
                                      seed=seed, fps=float(model.fps), run=False,
                                      walk_version=args.walk_version, walk_guide=args.walk_guide,
                                      interaction_profile=args.interaction_profile,reused_walk=reused,
                                      sampling_device=sampling_device,torch_version=str(torch.__version__))
            reference.prepare(opts)
            template_path = partial / "template.json"
            template = json.loads(template_path.read_text())
            segments = template.get("segments") or [dict(command=template["command"],directory=".",seed=seed)]
            for segment in segments:
                if segment.get("source") == "qualified walk":
                    continue
                folder = partial / segment["directory"]
                command = segment["command"]
                prompt = command[command.index("kimodo.scripts.generate")+1]
                duration = command[command.index("--duration")+1]
                texts, frames = get_texts_and_num_frames_from_prompt(prompt,duration,model.fps)
                if sum(frames) != segment.get("expected_frames", sum(frames)):
                    raise ValueError(f"Prompt segmentation disagrees with the authored timeline in {folder}")
                constraints = load_constraints_lst(command[command.index("--constraints")+1],model.skeleton)
                seed_everything(segment["seed"])
                with torch.inference_mode():
                    motion = model(texts,frames,constraint_lst=constraints,num_denoising_steps=100,
                                   num_samples=1,multi_prompt=True,num_transition_frames=5,
                                   post_processing=False,return_numpy=True,progress_bar=iter)
                    q = converter.dict_to_qpos(motion,device)
                actual_frames = int(q.shape[-2])
                if actual_frames != sum(frames) or actual_frames != segment.get("expected_frames",actual_frames):
                    raise ValueError(f"Kimodo produced {actual_frames} frames in {folder}")
                converter.save_csv(q,str(folder/"sample.csv"))
                save_kimodo_npz(str(folder/"sample.npz"),{
                    k:v[0] if hasattr(v,"shape") and v.ndim and v.shape[0]==1 else v for k,v in motion.items()})
                example = folder/"sample_example"
                example.mkdir(exist_ok=True)
                (example/"meta.json").write_text(json.dumps(dict(text=texts[0],duration=actual_frames/model.fps,
                                                               num_samples=1,seed=segment["seed"])))
            if pool is None:
                finish_trial(opts,directory,resolved)
            else:
                pending.append(pool.submit(finish_trial,opts,directory,resolved))
                if len(pending)>=2*args.align_workers:
                    pending.pop(0).result()
    for future in pending:
        future.result()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kimodo",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--mode",choices=("walk_close","close_only"),required=True)
    parser.add_argument("--walk-version", choices=reference.WALK_VERSIONS, default="v14")
    parser.add_argument("--interaction-profile", choices=reference.INTERACTION_PROFILES, default="legacy")
    parser.add_argument("--walk-guide", type=Path, help="GRAIL guide NPZ or library JSON exported by walk_compare")
    parser.add_argument("--reuse-walk-manifest",type=Path,
                        help="Reuse the first --count qualified walks per asset at or after --first-seed")
    parser.add_argument("--assets",choices=tuple(reference.ASSETS),nargs="+",default=tuple(reference.ASSETS))
    parser.add_argument("--first-seed",type=int,required=True)
    parser.add_argument("--count",type=int,required=True,help="Number of candidates per asset")
    parser.add_argument("--align-workers",type=int,default=0,
                        help="CPU processes to overlap alignment with GPU sampling (0 runs inline)")
    parser.add_argument("--device-lock",type=Path,
                        help="Optional shared flock file, released between native candidate samples")
    args = parser.parse_args()
    args.out, args.kimodo = args.out.resolve(), args.kimodo.resolve()
    if args.count < 1 or args.align_workers < 0 or len(set(args.assets))!=len(args.assets):
        parser.error("Use a positive count, nonnegative workers and unique assets")
    if args.mode == "close_only" and args.walk_version not in {"v14",*reference.FRONT_VERSIONS}:
        parser.error("close_only supports v14 and the front-facing versions")
    guided = args.mode == "walk_close" and args.walk_version in reference.GUIDED_WALKS
    if args.reuse_walk_manifest and (args.walk_version!="v20" or args.mode!="walk_close" or args.interaction_profile=="legacy"):
        parser.error("Qualified walk reuse requires a v20 walk_close with an easy interaction profile")
    if int(guided) != sum(p is not None for p in (args.walk_guide,args.reuse_walk_manifest)):
        parser.error("Specify one walk guide or previously qualified walk manifest for a guided walk")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".generation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        workers = (ProcessPoolExecutor(args.align_workers,mp_context=multiprocessing.get_context("spawn"))
                   if args.align_workers else nullcontext(None))
        with workers as pool:
            generate(args,pool)
