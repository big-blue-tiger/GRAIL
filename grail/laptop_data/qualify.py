"""Select training references using measured finger contacts, lid motion and body kinematics."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def assess(path, args):
    reasons = []
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with np.load(path) as ref:
        asset = str(ref["asset"])
        template = json.loads(path.with_name("template.json").read_text())
        alternate_sources = template.get("human_reference_alternates", [])
        if args.human_sha256:
            sources = [template.get("human_reference", {}), *alternate_sources]
            if args.human_sha256 not in {s.get("sha256") for s in sources} or "finger_command" not in ref:
                reasons.append("missing matching human source or explicit finger commands")
        fx = path.with_name("contact_fixture.json")
        trace_path = path.with_name("contact_fixture.npz")
        if not fx.exists() or not trace_path.exists():
            return asset, digest, ["missing contact fixture"], {}
        fixture = json.loads(fx.read_text())
        source = fixture.get("reference_sha256")
        if source != digest:
            return asset, digest, ["fixture/reference checksum mismatch"], {}
        stages = dict(zip(ref["stage_names"].tolist(), ref["stage_frames"].tolist()))
        pre, t = stages["pregrasp"], ref["timestamps"]
        dof = np.rad2deg(ref["dof"][pre:])
        names = list(ref["dof_names"])
        arm = [i for i,n in enumerate(names) if n.startswith("right_") and
               any(s in n for s in ("wrist","elbow","shoulder"))]
        wrist = [i for i in arm if "wrist" in names[i]]
        arm_speed = np.abs(np.diff(dof[:,arm],axis=0)/np.diff(t[pre:])[:,None]).max()
        metrics = dict(arm_peak_deg_s=float(arm_speed), wrist_peak_deg=float(abs(dof[:,wrist]).max()),
                       elbow_min_deg=float(dof[:,names.index("right_elbow_joint")].min()))
        with np.load(trace_path) as trace:
            fps = float(trace["fps"])
            angle = np.rad2deg(trace["hinge_angle_rad"])
            observed_pinch = trace.get("two_face_contact",trace["pinch"])
            first = np.flatnonzero(observed_pinch)
            if "turned" in stages and "second_press" not in trace:
                reasons.append("two-stage physics evidence missing")
            if "second_press" in trace:
                release = np.flatnonzero(trace["released"])
                press = np.flatnonzero(trace["second_press"])
                metrics["detached_before_return"] = bool(len(release) and len(press) and release[0]<press[0])
                metrics["two_finger_progress_deg"] = float(np.rad2deg(trace["pair_progress_rad"].max()))
                if len(press):
                    metrics["second_press_time_s"] = float(trace["timestamps"][press[0]])
                    metrics["second_press_angle_deg"] = float(angle[press[0]])
                    metrics["palm_normal_z_at_return"] = float(trace["palm_up"][press[0]])
                if not metrics["detached_before_return"] or metrics["two_finger_progress_deg"]<2.:
                    reasons.append("missing release, wrist turn or two-finger finish")
            if "finger_command" in ref:
                commands = ref["finger_command"]
                if fixture.get("finger_mode")!="discrete" or not np.isin(commands,[0,1]).all():
                    reasons.append("binary execution mismatch")
                switch = np.diff(commands[:,1].astype(int),prepend=0)
                shut, opened = np.flatnonzero(switch==1), np.flatnonzero(switch==-1)
                if len(shut)!=1 or len(opened)!=1 or opened[0]<=shut[0]:
                    reasons.append("unexpected hand switching sequence")
                else:
                    metrics["command_close_s"] = float(t[shut[0]])
                    metrics["command_open_s"] = float(t[opened[0]])
                    metrics["opening_angle_at_release_deg"] = float(np.interp(t[opened[0]],trace["timestamps"],angle))
                    rotation = Rotation.from_quat(trace["lid_quat_xyzw"])
                    times = trace["timestamps"]
                    force = trace["finger_forces_w"]
                    if "physics_timestamps" in trace:
                        pt = trace["physics_timestamps"]
                        rotation = Slerp(times,rotation)(np.clip(pt,times[0],times[-1]))
                        times, force = pt, trace["physics_finger_forces_w"]
                    dt = float(np.median(np.diff(times)))
                    loads = np.einsum("tij,tj->ti",force[:,:3],rotation.as_matrix()[:,:,2])
                    after = times>=t[opened[0]]
                    metrics["outer_support_after_open_s"] = float(((loads[:,1:]<-.12).any(1)&after).sum()*dt)
                    metrics["two_outer_pads_after_open_s"] = float(((loads[:,1:]<-.08).all(1)&after).sum()*dt)
                    metrics["three_pad_contact_s"] = float(((loads[:,0]>.12)&(loads[:,1:]<-.12).all(1)).sum()*dt)
                    if not len(first) or trace["timestamps"][first[0]] >= t[opened[0]]:
                        reasons.append("no pinch before opening hand")
                    if metrics["outer_support_after_open_s"]==0:
                        reasons.append("no outer fingertip support after opening hand")
            edges = np.diff(np.r_[0, observed_pinch, 0].astype(int))
            runs = np.flatnonzero(edges == -1)-np.flatnonzero(edges == 1)
            ankles = trace["ankle_xyz"][trace["timestamps"]>=t[pre]]
            metrics.update(peak_lid_force_n=float(np.linalg.norm(
                trace.get("physics_finger_forces_w", trace["finger_forces_w"]),axis=-1).max()),
                longest_pinch_s=float(runs.max(initial=0)/fps),
                drop_before_pinch_deg=float(np.rad2deg(ref["hinge_angle_rad"][0])-angle[:first[0]+1].min())
                if len(first) else None,
                last_half_second_max_deg=float(abs(angle[-int(np.ceil(.5*fps)):]).max()),
                ankle_excursion_m=float(np.linalg.norm(ankles[:,:,:2]-ankles[:1,:,:2],axis=-1).max()),
                max_base_shift_m=float(trace["base_shift_m"].max()))
            if not trace["success"].any() or not trace["supported"].all() or trace["used_left"].any():
                reasons.append("contact sequence or support")
    if not all(np.isfinite(v) for v in metrics.values() if v is not None):
        reasons.append("nonfinite measurement")
    limits = dict(arm_peak_deg_s=args.max_arm_speed, wrist_peak_deg=args.max_wrist_angle,
                  last_half_second_max_deg=10., max_base_shift_m=args.max_base_shift,
                  ankle_excursion_m=args.max_ankle_excursion, peak_lid_force_n=args.max_force)
    for name,limit in limits.items():
        # The IK solver adds 1e-9 rad at each numerical bound, equivalent to
        # less than 2e-6 deg/s at 30 Hz.
        tolerance = 1e-5 if name == "arm_peak_deg_s" else 0.
        if metrics[name] > limit+tolerance:
            reasons.append(name)
    if metrics["elbow_min_deg"] < -3.:
        reasons.append("elbow hyperextension")
    if metrics["drop_before_pinch_deg"] is None or metrics["drop_before_pinch_deg"]>3.:
        reasons.append("premature closure")
    if metrics["longest_pinch_s"]<.12:
        reasons.append("brief pinch")
    return asset, digest, reasons, metrics


def qualify(args):
    selected = {key: [] for key in args.assets}
    failures = Counter()
    records = []
    for path in sorted(args.directory.glob("*/reference.npz")):
        if path.parent.name.startswith("."):
            continue
        key, digest, reasons, metrics = assess(path,args)
        if key not in selected:
            continue
        entry = dict(path=str(path.relative_to(args.directory)),sha256=digest,asset=key)
        if not reasons:
            evidence = json.loads(path.with_name("contact_fixture.json").read_text())
            entry["usd_sha256"] = evidence.get("usd_sha256")
            entry["fixture_sha256"] = evidence.get("fixture_sha256")
        records.append(dict(**entry,reasons=reasons,metrics=metrics))
        failures.update(reasons)
        if not reasons and len(selected[key])<args.count:
            selected[key].append(entry)
    counts = {k:len(items) for k,items in selected.items()}
    report = dict(counts=counts,rejection_counts=dict(failures),trials=records)
    (args.directory/"qualification.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps(dict(counts=counts,rejection_counts=dict(failures))),flush=True)
    if min(counts.values())<args.count:
        raise SystemExit("Generate and check additional candidates for the underrepresented assets")
    manifest = dict(criteria={k:v for k,v in vars(args).items() if k!="directory"},
                    references=[item for group in selected.values() for item in group])
    tmp = args.directory/"selected.json.tmp"
    tmp.write_text(json.dumps(manifest,indent=2,allow_nan=False))
    tmp.replace(args.directory/"selected.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--assets",nargs="+",default=["00006","00014","00015"])
    parser.add_argument("--count",type=int,default=100)
    parser.add_argument("--human-sha256",help="Require the identified human demonstration and binary commands")
    parser.add_argument("--max-arm-speed",type=float,default=180.,help="degrees/s during manipulation")
    parser.add_argument("--max-wrist-angle",type=float,default=75.,help="degrees on any wrist axis")
    parser.add_argument("--max-base-shift",type=float,default=.025,help="metres")
    parser.add_argument("--max-ankle-excursion",type=float,default=.025,help="metres after pregrasp")
    parser.add_argument("--max-force",type=float,default=35.,help="newtons on one hand link")
    args = parser.parse_args()
    if args.count<=0:
        parser.error("--count must be positive")
    qualify(args)
