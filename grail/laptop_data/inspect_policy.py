"""Summarize independent laptop policy rollouts and plot one example per outcome."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks
from scipy.spatial.transform import Rotation


def walking_steps(ankles, vertical_force, time):
    """Measure relocations between actual takeoff and touchdown during the approach."""
    loaded = vertical_force > 5.
    lengths, short_steps = [], 0
    for side in range(2):
        stance = np.flatnonzero(loaded[:, side])
        gaps = np.flatnonzero(np.diff(stance) > 1)
        before, after = stance[gaps], stance[gaps + 1]
        duration = time[after] - time[before + 1]
        distance = np.linalg.norm(ankles[after, side, :2] - ankles[before, side, :2], axis=1)
        moved = (duration >= .08) & (distance >= .03)
        lengths.append(distance[moved])
        short_steps += np.count_nonzero(moved & (duration < .20) & (distance < .10))
    left, right = lengths
    total = len(left) + len(right)
    return dict(walk_steps=total, walk_short_step_fraction=float(short_steps / total) if total else None,
                walk_lr_mean_step_difference_m=float(abs(left.mean() - right.mean()))
                if len(left) and len(right) else None)


def verify_transfer_contacts(trace, normals, distance, tip_substeps, hand_peak):
    """Recompute physical release and return from recorded substep loads."""
    q = trace["hinge_angle_rad"]
    if (tip_substeps.ndim != 4 or tip_substeps.shape[0] != len(q) or tip_substeps.shape[2:] != (3, 3)
            or tip_substeps.shape[1] == 0 or hand_peak.shape != (len(q), 2)
            or not np.isfinite(tip_substeps).all() or not np.isfinite(hand_peak).all()):
        raise ValueError("Invalid lid force history")
    normals_per_tip = np.einsum("tsij,tj->tsi", tip_substeps, normals)
    outer = normals_per_tip[:, :, 1:] < -.08
    thumb_free = np.linalg.norm(tip_substeps[:, :, 0], axis=-1) < .12
    pair = outer.any(1).all(1) & thumb_free.all(1)
    simultaneous = (outer.all(2) & thumb_free).any(1)

    single_stroke = "loaded_close_progress_rad" in trace
    if single_stroke:
        withdrawal_zone = (q >= -.035) & (q <= np.deg2rad(12.))
    else:
        withdrawal_zone = (q > np.deg2rad(3.)) & (q < trace["initial_angle_rad"]-np.deg2rad(15.))
        if "press_setup_error_m" in trace:
            withdrawal_zone &= q <= np.deg2rad(30.)
    detached = trace["grasped"] & withdrawal_zone & (hand_peak[:, 0] <= .12) & (distance.min(1) > .055)
    frame = np.arange(1, len(q)+1)
    clear_steps = frame-np.maximum.accumulate(np.where(detached, 0, frame))
    clear = clear_steps >= np.ceil(.12*float(trace["fps"]))
    released = np.maximum.accumulate(clear)
    turned = (trace["palm_turn_cos"] < .5) & (trace["palm_up"] > .15)
    second_press = np.maximum.accumulate(released & withdrawal_zone & pair & turned & ~np.bool_(single_stroke))
    used_left = np.maximum.accumulate(hand_peak[:, 1] > .12)
    measured = dict(pair_press=pair, simultaneous_pair=simultaneous, clear_steps=clear_steps,
                    released=released, second_press=second_press, used_left=used_left)
    if single_stroke:
        guided = (outer.any(1) & (distance[:, 1:] < .07)).any(1)
        closing = trace["finger_command"][:, 1] >= .5
        open_in_air = detached & ~closing
        transition = open_in_air & np.r_[False, closing[:-1]]
        frame = np.arange(1, len(q) + 1)
        opening_started = np.maximum.accumulate(np.where(transition, frame, 0))
        interruption = np.maximum.accumulate(np.where(open_in_air, 0, frame))
        measured_open = True
        if "right_open_error_rad" in trace:
            error = trace["right_open_error_rad"]
            tolerance = trace["right_open_tolerance_rad"]
            if (error.shape != (len(q), 7) or tolerance.shape != error.shape or not np.isfinite(error).all()
                    or not np.isfinite(tolerance).all() or (error < 0).any() or (tolerance <= 0).any()):
                raise ValueError("Invalid measured right-hand opening evidence")
            measured_open = (error <= tolerance).all(1)
        opened = np.maximum.accumulate(clear & (opening_started > interruption) & measured_open)
        measured.update(close_load=~released & (trace["pinch"] | (trace["grasped"] & guided)),
                        opened_after_withdrawal=opened)
    for field, expected in measured.items():
        if not np.array_equal(expected, trace[field]):
            frame = int(np.flatnonzero(expected != trace[field])[0])
            raise ValueError(f"Lid force history disagrees with {field} at control frame {frame}")


def inspect_episode(path, episode, plot):
    with np.load(path, allow_pickle=False) as trace:
        t = trace["timestamps"]
        angle = np.rad2deg(trace["hinge_angle_rad"])
        if len(t) < 1 or not np.all(np.diff(t)>0) or len(angle)!=len(t):
            raise ValueError(f"Invalid measured timeline in {path}")
        if str(trace["reason"]) != episode["reason"] or str(trace["asset"]) != episode["asset"]:
            raise ValueError(f"Episode and trace disagree at {path}")
        def first(mask):
            idx = np.flatnonzero(mask)
            return float(t[idx[0]]) if len(idx) else None

        def at_first(values, mask):
            idx = np.flatnonzero(mask)
            return float(values[idx[0]]) if len(idx) else None

        forces = trace["finger_forces_w"]
        normals = Rotation.from_quat(trace["lid_quat_xyzw"]).as_matrix()[:,:,2]
        signed = np.einsum("tij,tj->ti",forces[:,:3],normals)
        magnitude = np.linalg.norm(forces,axis=-1)
        contact_frames = np.flatnonzero((magnitude > .12).any(axis=1))
        first_frame = int(contact_frames[0]) if len(contact_frames) else None
        first_links = [] if first_frame is None else trace["force_links"][magnitude[first_frame]>.12].tolist()
        command = trace["finger_command"][:,1]
        distance = np.linalg.norm(trace["right_distal_origins"]-trace["grasp_xyz"][:,None],axis=-1)
        substeps_verified = "lid_tip_substep_forces_n" in trace
        if substeps_verified:
            verify_transfer_contacts(trace, normals, distance, trace["lid_tip_substep_forces_n"],
                                     trace["lid_hand_peak_force_n"])
        thumb_mag, outer_mag = magnitude[:, :1], magnitude[:, 1:3]
        thumb = (thumb_mag>.12) & (signed[:, :1]>.5*thumb_mag) & (distance[:, :1]<.07)
        outer = (outer_mag>.12) & (signed[:, 1:3]<-.5*outer_mag) & (distance[:, 1:3]<.07)
        opposed = (forces[:, :1]*forces[:, 1:3]).sum(-1) < -.2*thumb_mag*outer_mag
        measured_contact = (thumb & outer & opposed).any(1)
        if not np.array_equal(measured_contact, trace["two_face_contact"]):
            raise ValueError(f"Opposing fingertip forces disagree with contact flags in {path}")
        initial_deg = float(np.rad2deg(trace["initial_angle_rad"]))
        front = trace.get("front_aligned",np.ones_like(measured_contact))
        acquired = np.maximum.accumulate(measured_contact & front & (np.minimum.accumulate(angle)>=initial_deg-3.))
        in_tolerance = (angle<=10.) & (angle>=np.rad2deg(-.035))
        hold_steps = int(np.ceil(.5*float(trace["fps"])))
        angle_held_at_end = bool(len(angle)>=hold_steps and in_tolerance[-hold_steps:].all())
        if "angle_held_at_end" in episode and episode["angle_held_at_end"] != angle_held_at_end:
            raise ValueError(f"Reported final angle hold disagrees with the measured hinge in {path}")
        def longest_seconds(mask):
            edges = np.diff(np.r_[False, mask, False].astype(int))
            lengths = np.flatnonzero(edges==-1)-np.flatnonzero(edges==1)
            return float(lengths.max(initial=0)/trace["fps"])

        held_after_pinch = longest_seconds(in_tolerance & acquired & trace["standing"]
                                           & trace["supported"] & ~trace["used_left"] & front)
        if episode["success"] and held_after_pinch < .5-1e-8:
            raise ValueError(f"Reported closure lacks a supported half-second hold after a measured pinch in {path}")
        closest = int(distance.mean(axis=-1).argmin())
        tilt = np.rad2deg(np.arccos(np.clip(trace["base_up"],-1.,1.)))
        base_shift = 1000*trace["base_shift_m"]
        released, returned = trace["released"], trace["second_press"]
        pelvis = trace["root_trans_offset"]
        pelvis_up = Rotation.from_quat(trace["root_rot"]).as_matrix()[:, 2, 2]
        pelvis_tilt = np.rad2deg(np.arccos(pelvis_up.clip(-1., 1.)))
        arrivals = np.flatnonzero(trace["approached"])
        walk_end = int(arrivals[0]) + 1 if len(arrivals) else len(t)
        walk_speed = np.linalg.norm(np.diff(pelvis[:walk_end, :2], axis=0), axis=1) / np.diff(t[:walk_end])
        moving_speed = walk_speed[walk_speed > .18]
        stroke = trace["grasped"] & ~released
        stroke_angles = angle[stroke]
        reopenings, _ = find_peaks(stroke_angles, prominence=10., distance=max(1, .35 * float(trace["fps"])))
        reopening_deg = stroke_angles - np.minimum.accumulate(stroke_angles)
        turning = released & ~returned
        return_aperture = released & (angle > 3.) & (angle < initial_deg - 15.)
        if "press_setup_error_m" in trace:
            return_aperture &= angle <= 30.
        palm_ready = return_aperture & (trace["palm_turn_cos"] < .5) & (trace["palm_up"] > .15)
        loaded = return_aperture & trace["pair_press"]
        metrics = dict(asset=episode["asset"], case=episode["case"], reason=episode["reason"],
            duration_s=float(t[-1]), approached_s=first(trace["approached"]), pinch_s=first(trace["pinch"]),
            clear_s=first(released), second_press_s=first(returned),
            clear_angle_deg=at_first(angle,released), return_angle_deg=at_first(angle,returned),
            lowest_palm_turn_cos_before_return=float(trace["palm_turn_cos"][turning].min()) if turning.any() else None,
            highest_palm_normal_z_before_return=float(trace["palm_up"][turning].max()) if turning.any() else None,
            first_pair_load_after_release_s=first(released & trace["pair_press"]),
            first_return_aperture_s=first(return_aperture),
            first_palm_ready_s=first(palm_ready),
            first_pair_load_with_return_aperture_s=first(loaded),
            first_pair_load_with_ready_palm_s=first(palm_ready & loaded),
            finish_under_load_s=first(trace["finished_under_load"]), success_s=first(trace["success"]),
            initial_deg=initial_deg, min_deg=float(angle.min()),
            final_deg=float(angle[-1]), valid_hold_s=float(trace["held_steps"].max()/trace["fps"]),
            first_in_tolerance_s=first(in_tolerance), longest_in_tolerance_s=longest_seconds(in_tolerance),
            angle_held_at_end=angle_held_at_end,
            first_measured_opposition_s=first(measured_contact), supported_hold_after_pinch_s=held_after_pinch,
            two_finger_advance_deg=float(np.rad2deg(trace["pair_progress_rad"].max())),
            substep_contacts_validated=substeps_verified,
            support_preserved=bool(trace["supported"].all()),
            walk_moving_speed_m_s=float(moving_speed.mean()) if len(moving_speed) else None,
            walk_peak_speed_p95_m_s=float(np.quantile(walk_speed, .95)) if len(walk_speed) else None,
            walk_pelvis_tilt_p95_deg=float(np.quantile(pelvis_tilt[:walk_end], .95)),
            manipulation_pelvis_tilt_p95_deg=float(np.quantile(pelvis_tilt[trace["grasped"]], .95))
            if trace["grasped"].any() else None,
            first_stroke_reopenings=len(reopenings),
            first_stroke_worst_reopening_deg=float(reopening_deg.max()) if len(reopening_deg) else None,
            max_base_shift_mm=float(base_shift.max()),
            max_base_tilt_deg=float(tilt.max()), min_pelvis_height_m=float(trace["root_trans_offset"][:,2].min()),
            max_table_force_n=float(trace["table_robot_force_n"].max()),
            peak_pregrasp_palm_n=float(magnitude[~acquired,3].max(initial=0.)),
            max_left_lid_force_n=float(np.linalg.norm(forces[:,8:],axis=-1).max()),
            first_lid_contact_s=float(t[first_frame]) if first_frame is not None else None,
            first_lid_contact_links=",".join(first_links),
            first_ungrasped_drop_s=first(~trace["grasped"] & (angle < np.rad2deg(trace["initial_angle_rad"])-3.)),
            peak_thumb_inner_n=float(max(0,signed[:,0].max())),
            peak_thumb_outer_n=float(max(0,-signed[:,0].min())),
            peak_index_outer_n=float(max(0,-signed[:,1].min())),
            peak_middle_outer_n=float(max(0,-signed[:,2].min())),
            min_distal_origin_mean_to_grip_mm=float(distance[closest].mean()*1000),
            closest_s=float(t[closest]), command_at_closest=int(command[closest]),
            first_close_command_s=first(command==1), command_switches=int(np.count_nonzero(np.diff(command))))
        if "press_setup_error_m" in trace:
            pad_error = trace["press_setup_error_m"] * 1000
            metrics.update(best_pad_setup_after_release_mm=float(pad_error[released].min()) if released.any() else None,
                           best_pad_setup_with_ready_palm_mm=float(pad_error[palm_ready].min()) if palm_ready.any() else None)
        if "loaded_close_progress_rad" in trace:
            metrics.update(loaded_advance_deg=float(np.rad2deg(trace["loaded_close_progress_rad"][-1])),
                           air_open_s=first(trace["opened_after_withdrawal"]))
            if "hinge_speed_rad_s" in trace:
                closing_speed = -np.rad2deg(trace["hinge_speed_rad_s"])
                loaded = trace["close_load"] & (closing_speed > 0.)
                metrics["loaded_hinge_closing_speed_p95_deg_s"] = (
                    float(np.quantile(closing_speed[loaded], .95)) if loaded.any() else None)
            pinch_time = metrics["pinch_s"]
            finish_time = metrics["finish_under_load_s"]
            metrics["pinch_to_finish_s"] = (finish_time - pinch_time
                                           if pinch_time is not None and finish_time is not None else None)
        if "settled_after_open" in trace:
            metrics["settled_after_open_s"] = first(trace["settled_after_open"])
        if "open_setup_error_m" in trace:
            intact = ~acquired & (np.minimum.accumulate(angle)>=initial_deg-3.)
            error_mm = 1000*trace["open_setup_error_m"]
            close = np.flatnonzero(command)
            metrics.update(first_aligned_open_s=first(trace["ready_to_close"] & intact),
                           best_intact_open_setup_error_mm=float(error_mm[intact].min()) if intact.any() else None,
                           setup_error_at_first_close_mm=float(error_mm[close[0]]) if len(close) else None,
                           peak_unintended_pregrasp_load_n=float(trace["wrong_face_or_nonpad_load_n"][~acquired].max(initial=0.)))
        if "dof_names" in trace and "dof" in trace:
            names = trace["dof_names"].tolist()
            wrist = [i for i,name in enumerate(names) if name.startswith("right_wrist_")]
            arm = [i for i,name in enumerate(names) if name.startswith("right_") and
                   any(part in name for part in ("shoulder","elbow","wrist"))]
            degrees = np.rad2deg(trace["dof"])
            if wrist:
                metrics["peak_abs_right_wrist_joint_deg"] = float(np.abs(degrees[:,wrist]).max())
            if arm:
                rates = np.diff(degrees[:,arm],axis=0)/np.diff(t)[:,None]
                metrics["peak_right_arm_joint_speed_deg_s"] = float(np.abs(rates).max()) if len(rates) else None
                if "opened_after_withdrawal" in trace:
                    after_open = trace["opened_after_withdrawal"][:-1]
                    metrics["post_open_arm_peak_deg_s"] = (
                        float(np.abs(rates[after_open]).max()) if after_open.any() else None)
        if "foot_force_w" in trace and "ankle_velocity_w" in trace:
            loaded = trace["foot_force_w"][:,:,2]>5.
            slip = np.linalg.norm(trace["ankle_velocity_w"][:,:,:2],axis=2)*loaded
            travel = slip.sum(0)/float(trace["fps"])
            metrics.update(peak_loaded_ankle_speed_m_s=float(slip.max()),
                           left_loaded_ankle_travel_m=float(travel[0]),
                           right_loaded_ankle_travel_m=float(travel[1]))
            metrics.update(walking_steps(trace["ankle_xyz"][:walk_end], trace["foot_force_w"][:walk_end, :, 2],
                                         t[:walk_end]))
        if plot:
            fig,axs = plt.subplots(4,1,sharex=True,layout="constrained",figsize=(9,8))
            axs[0].plot(t,angle,color="black",label="Measured hinge")
            axs[0].axhline(10,color=".5",ls=":",lw=1)
            axs[0].set_ylabel("Angle (deg)")
            for i,name in enumerate(("Thumb","Index","Middle")):
                axs[1].plot(t,signed[:,i],label=name)
                axs[2].plot(t,1000*distance[:,i],label=name)
            axs[1].set_ylabel("Lid-normal force (N)")
            axs[2].set_ylabel("Link origin to grip (mm)")
            ax = axs[2].twinx()
            ax.step(t,command,where="post",color=".3",alpha=.45,label="Right hand command")
            ax.set_ylim(-.1,1.2)
            ax.set_yticks([0,1],labels=["Open","Close"])
            axs[3].plot(t,base_shift,label="Base displacement (mm)")
            axs[3].plot(t,tilt,label="Base tilt (deg)")
            axs[3].set_xlabel("Time (s)")
            for ax in axs:
                ax.grid(alpha=.2)
                ax.legend(loc="upper right",ncol=3,fontsize=8)
            fig.suptitle(f"{episode['asset']}  ·  {episode['reason']}")
            fig.savefig(path.with_name(path.stem+"_diagnosis.png"),dpi=140)
            plt.close(fig)
    return metrics


def inspect(directory):
    report = json.loads((directory/"evaluation.json").read_text())
    if report.get("scene_check") or report["demonstrations_loaded"] or report["teacher_observation_present"]:
        raise ValueError("Expected an independent student evaluation")
    rows, outcomes = [], set()
    for ep in report["episodes"]:
        key = (ep["asset"], ep["reason"])
        rows.append(inspect_episode(directory/ep["trace"],ep,key not in outcomes))
        outcomes.add(key)
    with (directory/"episode_metrics.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(report["by_asset"],ensure_ascii=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    inspect(p.parse_args().directory)
