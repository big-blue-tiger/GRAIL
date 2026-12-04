"""Evaluate the training reward components on recorded physics episodes."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from imports.SONIC.gear_sonic.utils.laptop_fingers import (
    binary_commands, grasp_gate_frames, grasp_teacher_clock, withdrawal_clock_advance,
)
from imports.SONIC.gear_sonic.utils.laptop_rewards import (
    LOADED_PAD_ORIGINS, OPEN_PAD_ORIGINS, PRESS_PAD_ORIGINS,
    closed_handoff_cost, first_stroke_brake_cost, handoff_nonpad_cost, motion_quality,
    outer_pad_pair_alignment, reference_frame,
    reference_tracking, transfer_reference_gate,
)


def history_forces(trace):
    control_force = np.linalg.norm(trace["finger_forces_w"], axis=-1)
    nonpad = control_force[:, 3:8].max(-1)
    if "physics_finger_forces_w" in trace:
        t = trace["timestamps"]
        step = np.searchsorted(t + 1.e-6, trace["physics_timestamps"], side="left")
        covered = step < len(t)
        magnitudes = np.linalg.norm(trace["physics_finger_forces_w"], axis=-1)
        peaks = np.zeros((len(t), 16), dtype=magnitudes.dtype)
        np.maximum.at(peaks, step[covered], magnitudes[covered])
        if np.unique(step[covered]).size == len(t):
            return peaks.reshape(-1, 2, 8).max(-1), peaks[:, 3:8].max(-1), "physics_substeps", "physics_substeps"
        raise ValueError("Physics substep archive does not cover every recorded control interval")
    if "lid_hand_peak_force_n" in trace:
        peaks = trace["lid_hand_peak_force_n"]
        if "lid_right_nonpad_peak_force_n" in trace:
            return peaks, trace["lid_right_nonpad_peak_force_n"], "physics_substeps", "physics_substeps"
        if "lid_tip_substep_forces_n" in trace:
            tip_peak = np.linalg.norm(trace["lid_tip_substep_forces_n"], axis=-1).max((1, 2))
            nonpad = np.maximum(nonpad, np.where(peaks[:, 0] > tip_peak + 1.e-4, peaks[:, 0], 0.))
        return peaks, nonpad, "physics_substeps", "lower_bound"
    return control_force.reshape(-1, 2, 8).max(axis=-1), nonpad, "control_boundary", "lower_bound"


def synchronized_frames(ref, time, angle, ready, grasped, released, near_turn, pressed, start_frame,
                        sync_teacher_release=False):
    stages = dict(zip(ref["stage_names"], ref["stage_frames"]))
    gates = torch.tensor([grasp_gate_frames(binary_commands(ref), stages)])
    transfer = torch.tensor([[stages[name] for name in ("clear", "turned", "load")]])
    last = torch.tensor([len(ref["timestamps"])-1])
    allowed_withdraw = np.maximum.accumulate(grasped & (angle <= np.deg2rad(30.)))
    ready = np.maximum.accumulate(ready | grasped | (start_frame > int(gates[0, 0])))
    turned = np.maximum.accumulate(near_turn | pressed)
    delay = torch.zeros(1)
    advance = torch.zeros_like(delay)
    frames, held = [], []
    for i, elapsed in enumerate(torch.as_tensor(time * float(ref["fps"]), dtype=torch.float32)):
        grasp = torch.tensor([grasped[i]])
        withdraw = torch.tensor([released[i]])
        wall = start_frame + elapsed.reshape(1) + advance
        if sync_teacher_release:
            catch_up = withdrawal_clock_advance(wall, delay, gates[:, 2]+1, grasp, withdraw,
                                                torch.tensor([angle[i]]))
            advance += catch_up
            wall += catch_up
        gate = transfer_reference_gate(last, transfer, withdraw,
                                       torch.tensor([turned[i]]), torch.tensor([pressed[i]]))
        delay, horizon = grasp_teacher_clock(wall, delay, gates, last,
                                             torch.tensor([ready[i]]), grasp,
                                             torch.tensor([allowed_withdraw[i]]), gate)
        frame = reference_frame(start_frame, elapsed+advance, delay, horizon)
        frames.append(int(frame[0]))
        held.append(bool((frame == horizon)[0]))
    return np.array(frames), np.array(held), stages["clear"], stages["load"]


def pose(xyz, xyzw):
    return torch.as_tensor(np.c_[xyz, xyzw[:, [3, 0, 1, 2]]], dtype=torch.float32)


def recorded_or_rebuilt_alignment(trace, lid_origins):
    if "ready_to_close" in trace:
        return trace["ready_to_close"]
    open_error = np.linalg.norm(lid_origins - OPEN_PAD_ORIGINS, axis=-1).max(axis=-1)
    loaded_error = np.linalg.norm(lid_origins - LOADED_PAD_ORIGINS, axis=-1).max(axis=-1)
    closing = trace["finger_command"][:, 1] > .5
    enter = (open_error < .025) & ~closing
    keep = np.minimum(open_error, loaded_error) < .075
    ready = np.zeros(len(lid_origins), dtype=bool)
    latched = False
    for i, (enter_now, keep_now) in enumerate(zip(enter, keep)):
        latched = (latched and keep_now) or enter_now
        ready[i] = latched
    return ready


def audit(trace, ref, start_frame=0, handoff_nonpad_penalty=0., first_stroke_brake_penalty=0.,
          sync_teacher_release=False, closed_handoff_weight=.4):
    t, angle = trace["timestamps"], trace["hinge_angle_rad"]
    dt = 1. / float(trace["fps"])
    initial = float(trace["initial_angle_rad"]) if "initial_angle_rad" in trace else float(ref["hinge_angle_rad"][start_frame])
    grasped, released, pressed = [trace[k].astype(bool) for k in ("grasped", "released", "second_press")]
    peak, nonpad_peak, force_source, nonpad_source = history_forces(trace)
    origin = trace["right_distal_origins"] - trace["grasp_xyz"][:, None]
    distance = np.linalg.norm(origin, axis=-1)
    lid_rotation = Rotation.from_quat(trace["lid_quat_xyzw"]).as_matrix()
    lid_origins = origin @ lid_rotation
    outer_setup = lid_origins[:, 1:] - PRESS_PAD_ORIGINS
    setup_error = np.linalg.norm(outer_setup, axis=-1).max(axis=-1)
    relative_pad_alignment = outer_pad_pair_alignment(torch.as_tensor(outer_setup)).numpy()
    partial = (angle > np.deg2rad(3.)) & (angle < initial - np.deg2rad(15.)) & (angle <= np.deg2rad(30.))
    turned = (trace["palm_turn_cos"] < .5) & (trace["palm_up"] > .15)
    near_turn = released & ~pressed & partial & (peak[:, 0] <= .12) & turned & (setup_error < .16)
    ready = recorded_or_rebuilt_alignment(trace, lid_origins)
    frames, held, clear, load = synchronized_frames(ref, t, angle, ready, grasped, released, near_turn, pressed,
                                                    start_frame, sync_teacher_release=sync_teacher_release)
    returning = released & ~pressed
    awaiting_pad_contact = returning & (frames >= load)
    teacher_right_closed = binary_commands(ref)[frames, 1] > .5

    names = ref["dof_names"].tolist()
    joints = trace["dof"][:, [trace["dof_names"].tolist().index(name) for name in names]]
    arm = [i for i, name in enumerate(names) if name.startswith(("right_shoulder", "right_elbow", "right_wrist"))]
    body_rate = np.diff(joints, axis=0, prepend=joints[:1]) / dt
    target_rate = np.gradient(ref["dof"], ref["timestamps"], axis=0)[frames]
    target_rate[held] = 0.
    root = pose(trace["root_trans_offset"], trace["root_rot"])
    ref_root = pose(ref["root_trans_offset"][frames], ref["root_rot"][frames])
    base = pose(trace["base_pos"], trace["base_quat_xyzw"])
    ref_base = pose(ref["base_pos"][frames], ref["base_quat_xyzw"][frames])
    target_body = torch.cat((torch.as_tensor(ref["dof"][frames]), torch.as_tensor(target_rate), ref_root), -1)
    ref_angle = ref["expected_angle_rad"] if "expected_angle_rad" in ref else ref["hinge_angle_rad"]
    target = np.where(grasped, np.where(returning, ref_angle[clear], ref_angle[frames]), initial)
    valid = trace["standing"] & trace["supported"] & ~trace["used_left"]
    if "front_aligned" in trace:
        valid &= ~grasped | trace["front_aligned"]
    terms = reference_tracking(
        torch.as_tensor(joints), torch.as_tensor(body_rate), root, base, torch.as_tensor(angle),
        target_body, ref_base, torch.as_tensor(target), arm, torch.as_tensor(returning), torch.as_tensor(grasped),
        torch.as_tensor(awaiting_pad_contact), torch.as_tensor(valid))
    old_distance = np.r_[distance[:1], distance[:-1]]
    inward_speed = ((old_distance - distance) / dt).clip(min=0.)
    new_contact = np.diff(grasped, prepend=False) | np.diff(pressed, prepend=False)
    nonpad_force = np.linalg.norm(trace["finger_forces_w"][:, 3:8], axis=-1).sum(-1)
    terms.update(motion_quality(
        torch.as_tensor(distance), torch.as_tensor(old_distance), dt, torch.as_tensor(~grasped | returning | new_contact),
        torch.as_tensor(trace["hinge_speed_rad_s"]), torch.as_tensor(peak.max(-1)), torch.as_tensor(nonpad_force),
        torch.as_tensor(trace["table_robot_force_n"])))
    handoff_cost = handoff_nonpad_cost(torch.as_tensor(returning), torch.as_tensor(nonpad_peak),
                                       torch.as_tensor(trace["hinge_speed_rad_s"]))
    terms["contact_impact"] -= handoff_nonpad_penalty * handoff_cost
    first_stroke_cost = first_stroke_brake_cost(torch.as_tensor(grasped & ~released), torch.as_tensor(angle),
                                               torch.as_tensor(trace["hinge_speed_rad_s"]))
    terms["lid_speed"] -= first_stroke_brake_penalty * first_stroke_cost
    closed_hand_cost = closed_handoff_cost(torch.as_tensor(returning),
                                         torch.as_tensor(trace["finger_command"][:, 1] < .5),
                                         closed_handoff_weight)
    values = {name: term.numpy() for name, term in terms.items()}
    values["reward_sum"] = sum(values.values())
    first_open = np.flatnonzero(~np.r_[False, grasped[:-1]] & (angle > initial + np.deg2rad(3.)))
    first_close = np.flatnonzero(~np.r_[False, grasped[:-1]] & (angle < initial - np.deg2rad(3.)))
    invalid = sorted([*first_open[:1], *first_close[:1]])

    def first(mask):
        return float(t[np.argmax(mask)]) if np.any(mask) else None

    info = {
        "frames": len(t), "duration_s": len(t) * dt, "force_source": force_source, "start_reference_frame": start_frame,
        "nonpad_force_source": nonpad_source, "handoff_nonpad_penalty": handoff_nonpad_penalty,
        "handoff_nonpad_hinge_motion": "opening_and_closing",
        "unweighted_handoff_nonpad_cost": float(handoff_cost.sum() * dt),
        "first_stroke_brake_penalty": first_stroke_brake_penalty,
        "unweighted_first_stroke_brake_cost": float(first_stroke_cost.sum() * dt),
        "closed_handoff_weight": closed_handoff_weight,
        "closed_handoff_cost": float(closed_hand_cost.sum() * dt),
        "sync_teacher_release": sync_teacher_release,
        "teacher_closed_handoff_s": float((returning & teacher_right_closed).sum() * dt),
        "first_invalid_pregrasp_s": float(t[invalid[0]]) if invalid else None,
        "first_waiting_for_pair_s": first(awaiting_pad_contact),
        "first_pinch_s": first(grasped), "withdrawal_s": first(released), "unloaded_turn_in_reach_s": first(near_turn),
        "paired_press_s": first(pressed), "closed_s": first(trace["success"]),
        "final_deg": float(np.rad2deg(angle[-1])),
        "peak_inward_speed_within_10cm_m_s": float(np.where(distance < .10, inward_speed, 0.).max()),
        "peak_lid_speed_deg_s": float(np.rad2deg(np.abs(trace["hinge_speed_rad_s"]).max())),
        "peak_hand_force_n": float(peak.max()), "peak_table_force_n": float(trace["table_robot_force_n"].max()),
        "peak_base_shift_mm": float(1000. * trace["base_shift_m"].max()),
        "pad_pair_alignment_at_first_press": float(relative_pad_alignment[np.argmax(pressed)]) if pressed.any() else None,
        "pelvis_tilt_p95_deg": float(np.percentile(np.rad2deg(
            np.arccos(Rotation.from_quat(trace["root_rot"]).as_matrix()[:, 2, 2].clip(-1., 1.))), 95)),
        "arm_rate_p95_deg_s": float(np.percentile(np.rad2deg(np.abs(body_rate[:, arm])), 95)),
        "mean_reward_per_s": {k: float(v.mean()) for k, v in values.items()},
        "worst_costs": {
            k: {"time_s": float(t[np.argmin(values[k])]), "rate": float(values[k].min())}
            for k in ("approach_braking", "lid_speed", "contact_impact")
        },
    }
    timeline = dict(time_s=t, angle_deg=np.rad2deg(angle), target_deg=np.rad2deg(target), reference_frame=frames,
                    teacher_right_closed=teacher_right_closed,
                    peak_hand_force_n=peak.max(-1), peak_table_force_n=trace["table_robot_force_n"],
                    peak_right_nonpad_force_n=nonpad_peak, handoff_nonpad_cost=handoff_cost.numpy(),
                    first_stroke_brake_cost=first_stroke_cost.numpy(),
                    closed_handoff_cost=closed_hand_cost.numpy(),
                    setup_mm=1000. * setup_error, pad_pair_alignment=relative_pad_alignment,
                    grasped=grasped, released=released, paired=pressed, **values)
    return info, timeline


def save_plot(paths, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(paths), 2, figsize=(13, 3.1 * len(paths)), squeeze=False)
    for (name, metrics, timeline), (left, right) in zip(paths, axes):
        t = timeline["time_s"]
        left.plot(t, timeline["angle_deg"], label="Measured")
        left.plot(t, timeline["target_deg"], "--", label="Reward target")
        left.set(title=name, ylabel="Lid angle (degrees)")
        right.axhline(0., color="0.7", linewidth=.8)
        for key in ("motion_tracking", "base_tracking", "lid_tracking", "approach_braking", "lid_speed", "contact_impact"):
            right.plot(t, timeline[key], label=key.replace("_", " "), linewidth=1.)
        for key, color in (("first_pinch_s", "0.50"), ("withdrawal_s", "tab:purple"), ("paired_press_s", "tab:green")):
            if metrics[key] is not None:
                for axis in (left, right):
                    axis.axvline(metrics[key], color=color, alpha=.5, linewidth=.8)
        right.set(ylabel="Reward per second")
        for axis in (left, right):
            axis.set(xlabel="Replay time (s)", xlim=(0., t[-1]))
            axis.grid(alpha=.18)
    axes[0, 0].legend(loc="lower left")
    axes[0, 1].legend(loc="lower right", fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", nargs=3, action="append", required=True, metavar=("NAME", "TRACE", "REFERENCE"))
    parser.add_argument("--plot", nargs="+", help="Clip names to display in the comparison plot")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--handoff-nonpad-penalty", type=float, default=0.)
    parser.add_argument("--first-stroke-brake-penalty", type=float, default=0.)
    parser.add_argument("--sync-teacher-release", action="store_true")
    parser.add_argument("--closed-handoff-weight", type=float, default=.4)
    args = parser.parse_args()
    if not (0. <= args.handoff_nonpad_penalty < float("inf")
            and 0. <= args.first_stroke_brake_penalty < float("inf")
            and 0. <= args.closed_handoff_weight < float("inf")):
        parser.error("Penalty weights must be finite and nonnegative")
    args.out.mkdir(parents=True, exist_ok=True)
    report, plotted = {}, []
    for name, trace, reference in args.clip:
        with np.load(trace, allow_pickle=False) as data, np.load(reference, allow_pickle=False) as ref:
            metrics, timeline = audit(data, ref, handoff_nonpad_penalty=args.handoff_nonpad_penalty,
                                      first_stroke_brake_penalty=args.first_stroke_brake_penalty,
                                      sync_teacher_release=args.sync_teacher_release,
                                      closed_handoff_weight=args.closed_handoff_weight)
        report[name] = dict(trace=trace, reference=reference, trace_sha256=hashlib.sha256(Path(trace).read_bytes()).hexdigest(),
                            reference_sha256=hashlib.sha256(Path(reference).read_bytes()).hexdigest(), **metrics)
        with (args.out / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(timeline)
            writer.writerows(zip(*timeline.values()))
        if args.plot and name in args.plot:
            plotted.append((name, metrics, timeline))
    (args.out / "reward_audit.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if plotted:
        save_plot(plotted, args.out / "reward_vs_time.png")


if __name__ == "__main__":
    main()
