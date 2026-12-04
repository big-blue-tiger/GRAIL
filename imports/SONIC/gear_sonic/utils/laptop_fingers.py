"""Physical open/close commands accompanying a continuous visual hand pose."""
import numpy as np


OPEN_FINGER_TOLERANCE_FRACTION = .20
MIN_OPEN_FINGER_TOLERANCE_RAD = .08
RIGHT_HAND_JOINTS = tuple(f"right_hand_{digit}_{link}_joint" for digit, links in
                         (("index", (0, 1)), ("middle", (0, 1)), ("thumb", (0, 1, 2)))
                         for link in links)


def binary_commands(reference):
    if "finger_command" in reference:
        commands = reference["finger_command"]
    else:
        # Historical references only recorded motor travel. Preserve the
        # project's original zero-crossing after converting [0,1] to [-1,1].
        legacy = reference["hand_closure"]
        if not np.isfinite(legacy).all():
            raise ValueError("Nonfinite legacy finger travel")
        commands = legacy >= .5
    if commands.shape != (len(reference["timestamps"]), 2) or not np.isin(commands, [0, 1]).all():
        raise ValueError("Expected a binary left/right finger command per reference frame")
    return commands.astype(np.float32)


def pregrasp_reset_limit(reference, commands, contact_trace=None):
    """Exclusive upper frame for a reset before the first measured pinch."""
    stage = reference["stage_names"].tolist().index("pinch")
    limit = int(reference["stage_frames"][stage])
    if contact_trace is not None:
        key = "two_face_contact" if "two_face_contact" in contact_trace else "pinch"
        contacts = np.flatnonzero(contact_trace[key])
        if len(contacts):
            # Contact is sampled at the end of the physics control interval.
            # Only its previous boundary is known to precede this first pinch.
            ts = contact_trace["timestamps"]
            last_clear = ts[contacts[0]-1] if contacts[0] else 0.
            first_unsafe = np.searchsorted(reference["timestamps"], last_clear+1e-9, side="right")
            return max(1, min(limit, int(first_unsafe)))
    # Unmeasured clips can reach opposition before the authored pinch keyframe.
    closing = np.flatnonzero(commands[:, 1] > 0)
    return max(1, min(limit, int(closing[0]))) if len(closing) else max(1, limit)


def grasp_gate_frames(commands, stages):
    closing = np.flatnonzero(commands[:, 1])
    last_open = max(0, int(closing[0])-1) if len(closing) else stages["pinch"]
    pinch_gate = max(last_open, stages.get("settle", stages["pinch"]))
    last_closed = max(pinch_gate, int(closing[-1])) if len(closing) else len(commands)-1
    return [last_open, pinch_gate, last_closed]


def grasp_teacher_clock(wall_frame, delay, gates, last, saw_open_alignment, grasped,
                        may_withdraw=None, transfer_gate=None):
    """Pause only overdue reference frames, keeping the entire teacher horizon on the held pose."""
    import torch

    post_grasp = last if may_withdraw is None else torch.where(may_withdraw, last, gates[:, 2])
    gate = torch.where(grasped, post_grasp, torch.where(saw_open_alignment, gates[:, 1], gates[:, 0]))
    pause = ~grasped if may_withdraw is None else ~grasped | ~may_withdraw
    horizon = last
    if transfer_gate is not None:
        gate = torch.minimum(gate, transfer_gate)
        pause |= transfer_gate < last
        horizon = transfer_gate
    overdue = wall_frame-delay >= gate
    delay = torch.where(pause, torch.maximum(delay, wall_frame-gate), delay)
    return delay, torch.where(overdue, gate, horizon)


def withdrawal_clock_advance(wall_frame, delay, opening_frame, grasped, released, angle):
    """Catch up to the paired body and open-hand labels when the release stage is due."""
    import torch

    reached_clearance = (angle > np.deg2rad(3.)) & (angle <= np.deg2rad(17.))
    ready = released | (grasped & reached_clearance)
    return torch.where(ready, (opening_frame - (wall_frame - delay)).clamp_min(0.), 0.)


def single_stroke_release_clock(wall_frame, delay, last, near_closed_frame, last_closed_frame,
                                near_closed, cleared_at_target):
    """Align the open-finger label and its body pose with a clear hand at the target angle."""
    import torch

    advance = (last_closed_frame + 1 - (wall_frame - delay)).clamp_min(0.)
    advance = torch.where(cleared_at_target, advance, 0.)
    withdrawal_gate = torch.where(cleared_at_target, last, last_closed_frame)
    return advance, torch.where(near_closed, withdrawal_gate, near_closed_frame)


def pregrasp_alignment_reward(open_error, loaded_error, closing, ready_to_close):
    """Score the open approach continuously and reward closing after alignment."""
    import torch

    seated = closing & ready_to_close
    error = torch.where(seated,loaded_error,open_error)
    proximity = 1.8*torch.exp(-18.*error)+.65*torch.exp(-65.*error)
    return proximity-.45*(closing & ~ready_to_close)+.4*seated


def return_pad_alignment(error_m, approach_scale_m=None):
    """Score the outer pad targets over the reach and at contact distance."""
    import torch

    local = torch.exp(-24.*error_m)
    if approach_scale_m is None:
        return local
    return .5*(local+torch.exp(-error_m/approach_scale_m))


def hinge_progress_reward(best_angle, angle, advancing, released, first_stroke_target_rad):
    """Credit the first pinch up to a partial close and credit the full second press."""
    import torch

    reward_angle = torch.where(released, angle, angle.clamp_min(first_stroke_target_rad))
    return (best_angle-reward_angle).clamp(0., .15)*advancing


def discounted_return_progress(previous, current, terminated, timed_out, discount):
    """Match the PPO trainer's current-state value bootstrap at timeouts."""
    import torch

    successor = torch.where(timed_out, previous, torch.where(terminated, 0., current))
    return discount*successor-previous
