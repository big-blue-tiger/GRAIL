"""Select training references using measured finger contacts, lid motion and body kinematics."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from imports.SONIC.gear_sonic.utils.laptop_fingers import (
    MIN_OPEN_FINGER_TOLERANCE_RAD, OPEN_FINGER_TOLERANCE_FRACTION, RIGHT_HAND_JOINTS,
)


def measured_opening(trace, command_open_time):
    """Check that the right finger joints reached the open target after clearing the lid."""
    if "right_open_error_rad" in trace:
        error, tolerance = trace["right_open_error_rad"], trace["right_open_tolerance_rad"]
    else:
        # Older fixtures record physical targets in left-then-right actuator order.
        targets = trace["finger_target_rad"][:, len(RIGHT_HAND_JOINTS):]
        close_command = trace["finger_command"][:, 1] > .5
        if targets.shape != (len(trace["timestamps"]), len(RIGHT_HAND_JOINTS)) or not close_command.any():
            return None
        names = trace["dof_names"].tolist()
        ids = [names.index(joint) for joint in RIGHT_HAND_JOINTS]
        opened, closed = targets[0], targets[close_command][0]
        tolerance = np.maximum(OPEN_FINGER_TOLERANCE_FRACTION * np.abs(closed - opened),
                               MIN_OPEN_FINGER_TOLERANCE_RAD)
        error = np.abs(trace["dof"][:, ids] - opened)
    eligible = ((trace["timestamps"] >= command_open_time) & trace["opened_after_withdrawal"]
                & (trace["finger_command"][:, 1] < .5) & (trace["clear_steps"] >= np.ceil(.12 * trace["fps"])))
    events = np.flatnonzero(eligible & (error <= tolerance).all(1))
    return float(trace["timestamps"][events[0]]) if len(events) else None


def planted_raise_metrics(ref, template):
    plan = template.get("walk_approach")
    if not plan:
        return {}
    start, end = int(plan["stop_frame"]), int(plan["pregrasp_frame"])
    if not 0<=start<end<len(ref["timestamps"]):
        raise ValueError("Invalid planted arm-raise frame range")
    times = ref["timestamps"][start:end+1]
    both_arms = [i for i,name in enumerate(ref["dof_names"]) if any(
        part in name for part in ("shoulder","elbow","wrist"))]
    angles = np.rad2deg(ref["dof"][start:end+1,both_arms])
    velocity = np.diff(angles,axis=0)/np.diff(times)[:,None]
    metrics = {"planted_raise_peak_deg_s":float(np.abs(velocity).max())}
    if len(velocity)>1:
        midpoint = .5*(times[1:]+times[:-1])
        metrics["planted_raise_peak_accel_deg_s2"] = float(
            np.abs(np.diff(velocity,axis=0)/np.diff(midpoint)[:,None]).max())
    return metrics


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
        easy = "near_closed_hold" in stages
        pre, t = stages["pregrasp"], ref["timestamps"]
        dof = np.rad2deg(ref["dof"][pre:])
        names = list(ref["dof_names"])
        arm = [i for i,n in enumerate(names) if n.startswith("right_") and
               any(s in n for s in ("wrist","elbow","shoulder"))]
        wrist = [i for i in arm if "wrist" in names[i]]
        arm_speed = np.abs(np.diff(dof[:,arm],axis=0)/np.diff(t[pre:])[:,None]).max()
        metrics = dict(arm_peak_deg_s=float(arm_speed), wrist_peak_deg=float(abs(dof[:,wrist]).max()),
                       elbow_min_deg=float(dof[:,names.index("right_elbow_joint")].min()))
        if easy and template["mode"]=="walk_close":
            audit_path = path.with_name("hand_table_clearance.json")
            if not audit_path.is_file():
                audit_path = path.with_name("left_table_clearance.json")
            if audit_path.is_file():
                audit = json.loads(audit_path.read_text())
                if (audit["reference_sha256"]!=digest or
                        audit["contact_trace_sha256"]!=hashlib.sha256(trace_path.read_bytes()).hexdigest()):
                    reasons.append("hand clearance audit checksum mismatch")
                else:
                    for field in ("peak_table_force_n","max_left_palm_vertex_depth_m","sustained_overlap_s"):
                        metrics[field] = audit[field]
                    if audit.get("geometry_version") == 2:
                        for side in ("left", "right"):
                            for field in (f"max_{side}_hand_vertex_depth_m", f"sustained_{side}_overlap_s"):
                                metrics[field] = audit[field]
                            if audit[f"sustained_{side}_overlap_s"] > 0.:
                                reasons.append(f"{side} hand penetrates the table under sustained load")
                    elif getattr(args,"require_clearance_audit",False):
                        reasons.append("stale articulated hand clearance audit")
                    elif audit["sustained_overlap_s"]>0.:
                        reasons.append("left palm penetrates the table under sustained load")
            elif getattr(args,"require_clearance_audit",False):
                reasons.append("missing hand clearance audit")
        planted_frame = int(template.get("walk_approach",{}).get("stop_frame",pre))
        metrics.update(planted_raise_metrics(ref,template))
        metrics["arm_peak_deg_s"] = max(metrics["arm_peak_deg_s"],metrics.get("planted_raise_peak_deg_s",0.))
        upper = [i for i, name in enumerate(names) if any(
            token in name for token in ("shoulder", "elbow", "wrist", "waist"))]
        dt = np.diff(t[planted_frame:])
        velocity = np.diff(np.rad2deg(ref["dof"][planted_frame:, upper]), axis=0) / dt[:, None]
        acceleration = np.diff(velocity, axis=0) / (.5 * (dt[:-1] + dt[1:]))[:, None]
        operation = pre - planted_frame
        metrics.update(upper_peak_deg_s=float(abs(velocity).max(initial=0.)),
                       upper_peak_deg_s2=float(abs(acceleration).max(initial=0.)),
                       operation_upper_peak_deg_s=float(abs(velocity[operation:]).max(initial=0.)),
                       operation_upper_peak_deg_s2=float(abs(acceleration[operation:]).max(initial=0.)))
        with np.load(trace_path) as trace:
            fps = float(trace["fps"])
            angle = np.rad2deg(trace["hinge_angle_rad"])
            if "table_height" in trace and "base" in template:
                table_error = np.abs(trace["table_height"]-template["base"][2]).max()
                metrics["table_height_error_m"] = float(table_error)
                if table_error > .001:
                    reasons.append("table height differs from scene")
            if template.get("mode")=="walk_close":
                times = trace.get("physics_timestamps",trace["timestamps"])
                forces = trace.get("physics_finger_forces_w",trace["finger_forces_w"])
                before = times<t[pre]
                approach_load = np.linalg.norm(forces[before],axis=-1).max(axis=-1)
                contact = np.flatnonzero(approach_load>.12)
                metrics["peak_lid_force_before_pregrasp_n"] = float(approach_load.max(initial=0.))
                metrics["first_walk_lid_contact_s"] = float(times[before][contact[0]]) if len(contact) else None
                if len(contact):
                    reasons.append("lid contact before pregrasp")
            observed_pinch = trace.get("two_face_contact",trace["pinch"])
            first = np.flatnonzero(observed_pinch)
            metrics["first_measured_pinch_s"] = float(trace["timestamps"][first[0]]) if len(first) else None
            before_pinch = angle[:first[0]+1] if len(first) else angle
            if "physics_angle_rad" in trace and "physics_timestamps" in trace:
                time_limit = trace["timestamps"][first[0]] if len(first) else trace["timestamps"][-1]
                samples = trace["physics_timestamps"] <= time_limit+1.e-9
                if samples.any():
                    before_pinch = np.rad2deg(trace["physics_angle_rad"][samples])
            initial_angle = float(np.rad2deg(ref["hinge_angle_rad"][0]))
            metrics["rise_before_pinch_deg"] = float(before_pinch.max()-initial_angle)
            if "turned" in stages and "second_press" not in trace:
                reasons.append("two-stage physics evidence missing")
            if "second_press" in trace and not easy:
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
                    if easy:
                        closed = times>=t[stages["near_closed_hold"]]
                        before_draw = closed & (times<=t[stages["withdraw"]])
                        metrics["best_angle_at_grasp_hold_deg"] = float(np.min(np.abs(
                            np.interp(times[before_draw],trace["timestamps"],angle))))
                        late = times>=t[opened[0]]+.10
                        load = np.linalg.norm(force[:,:3],axis=2).max(axis=1)
                        metrics["peak_pad_force_after_air_open_n"] = float(load[late].max(initial=0.))
                        metrics["withdraw_time_s"] = float(t[stages["withdraw"]])
                        metrics["thumb_clear_time_s"] = float(t[stages["thumb_clear"]])
                        metrics["all_pads_clear_time_s"] = float(t[stages["clear"]])
                        for field, metric in (("released","measured_withdrawal_s"),
                                              ("opened_after_withdrawal","measured_air_open_s")):
                            if field in trace:
                                event = np.flatnonzero(trace[field])
                                metrics[metric] = float(trace["timestamps"][event[0]]) if len(event) else None
                                if not len(event):
                                    reasons.append(f"missing measured {field.replace('_', ' ')}")
                        if ("opened_after_withdrawal" in trace and
                                ("right_open_error_rad" in trace or "finger_target_rad" in trace)):
                            physical_open = measured_opening(trace,t[opened[0]])
                            metrics["physical_air_open_s"] = physical_open
                            if physical_open is None:
                                reasons.append("right fingers did not physically open in air")
                        if "loaded_close_progress_rad" in trace:
                            metrics["measured_loaded_close_progress_deg"] = float(np.rad2deg(
                                trace["loaded_close_progress_rad"].max()))
                        if metrics["best_angle_at_grasp_hold_deg"]>10.:
                            reasons.append("downstroke did not reach ten degrees before withdrawal")
                        if metrics["peak_pad_force_after_air_open_n"]>.12:
                            reasons.append("late lid contact after opening in air")
                        if not (stages["withdraw"] < stages["clear"] <= opened[0]):
                            reasons.append("hand opened before withdrawal")
                    elif metrics["outer_support_after_open_s"]==0:
                        reasons.append("no outer fingertip support after opening hand")
            edges = np.diff(np.r_[0, observed_pinch, 0].astype(int))
            runs = np.flatnonzero(edges == -1)-np.flatnonzero(edges == 1)
            ankles = trace["ankle_xyz"][trace["timestamps"]>=t[planted_frame]]
            if template.get("stance_alignment") == "front":
                operation = trace["timestamps"]>=t[pre]
                pelvis_forward = Rotation.from_quat(trace["root_rot"][operation]).as_matrix()[:,:,0]
                heading = np.rad2deg(np.arctan2(pelvis_forward[:,1],pelvis_forward[:,0]))
                root_xy = trace["root_trans_offset"][operation,:2]
                base_xy = trace["base_pos"][operation,:2]
                metrics["peak_front_heading_error_deg"] = float(np.abs(heading).max())
                metrics["peak_front_lateral_error_m"] = float(np.abs(root_xy[:,1]-base_xy[:,1]).max())
                if ((root_xy[:,0]>=base_xy[:,0]).any()
                        or metrics["peak_front_heading_error_deg"]>12.
                        or metrics["peak_front_lateral_error_m"]>.05):
                    reasons.append("operation stance is off the laptop centerline")
            metrics.update(peak_lid_force_n=float(np.linalg.norm(
                trace.get("physics_finger_forces_w", trace["finger_forces_w"]),axis=-1).max()),
                longest_pinch_s=float(runs.max(initial=0)/fps),
                drop_before_pinch_deg=float(initial_angle-angle[:first[0]+1].min())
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
    if metrics["rise_before_pinch_deg"]>3.:
        reasons.append("premature opening")
    if metrics["longest_pinch_s"]<.12:
        reasons.append("brief pinch")
    return asset, digest, reasons, metrics


def scene_parameters(template):
    scene = {"seed":template.get("seed")}
    if "base" in template:
        scene["base_xyz_m"] = template["base"]
    if "angles" in template:
        scene["initial_opening_deg"] = float(np.rad2deg(template["angles"][0]))
    if "stance_alignment" in template:
        scene["stance_alignment"] = template["stance_alignment"]
        scene["stance_heading_deg"] = float(np.rad2deg(template["stance_yaw"]))
    if template.get("mode")=="walk_close" and "stance_xy" in template and "start_xy" in template:
        toward = np.asarray(template["stance_xy"])-template["start_xy"]
        bearing = np.arctan2(toward[1],toward[0])
        scene.update(radius_m=float(np.linalg.norm(toward)),bearing_deg=float(np.rad2deg(bearing)))
        if "start_yaw" in template:
            yaw_error = template["start_yaw"]-bearing
            scene["heading_jitter_deg"] = float(np.rad2deg(np.arctan2(np.sin(yaw_error),np.cos(yaw_error))))
    return scene


def write_json(path, value):
    with NamedTemporaryFile(mode="w", dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        pending = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.close()
            pending.chmod(0o644)
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)


def qualify(args):
    output = getattr(args, "output_dir", None) or args.directory
    output.mkdir(parents=True, exist_ok=True)
    selected = {key: [] for key in args.assets}
    selected_scenes = set()
    failures = Counter()
    records = []
    paths = sorted(args.directory.glob("*/reference.npz"))
    paths.extend(sorted((args.directory/"refills").glob("*/*/reference.npz")))
    preferred = getattr(args, "prefer_profile", None)
    required = getattr(args, "require_profile", None)
    if preferred or required:
        profiles = {path: json.loads(path.with_name("template.json").read_text()).get("interaction_profile")
                    for path in paths if not path.parent.name.startswith(".")}
        paths = [path for path, profile in profiles.items() if required is None or profile == required]
        if preferred:
            paths.sort(key=lambda path: profiles[path] != preferred)
    for path in paths:
        if path.parent.name.startswith("."):
            continue
        key, digest, reasons, metrics = assess(path,args)
        if key not in selected:
            continue
        entry = dict(path=os.path.relpath(path, output),sha256=digest,asset=key)
        if not reasons:
            evidence = json.loads(path.with_name("contact_fixture.json").read_text())
            entry["usd_sha256"] = evidence.get("usd_sha256")
            entry["fixture_sha256"] = evidence.get("fixture_sha256")
            entry["contact_trace_sha256"] = hashlib.sha256(path.with_name("contact_fixture.npz").read_bytes()).hexdigest()
        template = json.loads(path.with_name("template.json").read_text())
        if "contact_repair" in template:
            original = args.directory/path.parent.name/"reference.npz"
            expected = template["contact_repair"]["source_reference_sha256"]
            if not original.exists() or hashlib.sha256(original.read_bytes()).hexdigest()!=expected:
                reasons.append("withdrawal revision source checksum mismatch")
            entry["replaces_reference_sha256"] = expected
            entry["contact_revision"] = template["contact_repair"]["version"]
        records.append(dict(**entry,scene=scene_parameters(template),reasons=reasons,metrics=metrics))
        failures.update(reasons)
        scene = (key,template["seed"])
        if not reasons and scene not in selected_scenes and len(selected[key])<args.count:
            selected[key].append(entry)
            selected_scenes.add(scene)
    counts = {k:len(items) for k,items in selected.items()}
    generation_rejections = []
    for path in sorted(args.directory.glob("*/rejected.json")):
        if path.parent.name.startswith("."):
            continue
        item = json.loads(path.read_text())
        if item["asset"] in selected:
            template = json.loads(path.with_name("template.json").read_text())
            generation_rejections.append(dict(**item,path=os.path.relpath(path, output),
                                               scene=scene_parameters(template)))
    report = dict(counts=counts,rejection_counts=dict(failures),trials=records,
                  generation_rejections=generation_rejections)
    write_json(output/"qualification.json", report)
    print(json.dumps(dict(counts=counts,rejection_counts=dict(failures),
                          generation_rejections=len(generation_rejections))),flush=True)
    if getattr(args,"report_only",False):
        return
    if min(counts.values())<args.count:
        raise SystemExit("Generate and check additional candidates for the underrepresented assets")
    manifest = dict(criteria={k:v for k,v in vars(args).items() if k not in ("directory","report_only","output_dir")},
                    references=[item for group in selected.values() for item in group])
    selected_path = output/"selected.json"
    if getattr(args, "output_dir", None) is not None and selected_path.is_file():
        if json.loads(selected_path.read_text()) != manifest:
            raise SystemExit(f"Selection already frozen in {selected_path}")
        return
    write_json(selected_path, manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--assets",nargs="+",default=["00006","00014","00015"])
    parser.add_argument("--count",type=int,default=100)
    parser.add_argument("--output-dir",type=Path,help="Freeze the selected references in a separate training directory")
    parser.add_argument("--report-only",action="store_true",help="Report batch quality without publishing selected.json")
    parser.add_argument("--require-clearance-audit",action="store_true",
                        help="Require hash-matched articulated hand/table checks in easy walking references")
    parser.add_argument("--prefer-profile",help="Prioritize qualified references from this interaction profile")
    parser.add_argument("--require-profile",help="Select only references generated with this interaction profile")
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
