"""Reward kernels shared by the Isaac laptop task and the trace audit."""
import math

import torch


OPEN_PAD_ORIGINS = ((-.048, -.034, -.028), (-.022, .020, .080), (.012, -.027, .080))
LOADED_PAD_ORIGINS = ((-.035, -.024, -.011), (-.018, .023, .050), (.017, -.022, .054))
PRESS_PAD_ORIGINS = ((.011, -.027, .022), (-.025, .016, .023))


def outer_pad_pair_alignment(pad_error):
    """Score relative placement of index and middle pads near the lid target."""
    center = pad_error.mean(dim=-2)
    span = pad_error[..., 0, :] - pad_error[..., 1, :]
    near = torch.exp(-center.norm(dim=-1) / .12)
    aligned = torch.exp(-span.square().sum(-1) / .045**2)
    return near * aligned


def palm_up_turn_score(turn_cos, palm_up):
    """Give withdrawal-phase rotation credit while the palm is still facing down."""
    return (.25 * (2. - turn_cos + palm_up)).clamp(0., 1.)


def outer_pad_seating_score(pad_error):
    """Keep a reach signal outside the local contact zone and align both pads."""
    worst_pad = pad_error.norm(dim=-1).amax(dim=-1)
    return .35 * torch.exp(-worst_pad / .20) + .65 * torch.exp(-worst_pad / .06)


def transfer_reference_gate(last, gates, released, turned, second_press):
    clear, turn, load = gates.unbind(-1)
    frame = torch.where(second_press, last, load)
    frame = torch.where(turned | second_press, frame, turn)
    return torch.where(released, frame, clear)


def reference_frame(start_frame, elapsed_frames, delay, horizon):
    return torch.minimum(start_frame + (elapsed_frames - delay).round().long(), horizon)


def rotation_score(quat, target, width):
    angle = 2. * (quat * target).sum(-1).abs().clamp(max=1.).acos()
    return torch.exp(-(angle / width).square())


def walk_velocity_score(actual_xy, target_xy, active):
    """Track the approach velocity of the pelvis while the robot is walking."""
    error_sq = (actual_xy - target_xy).square().sum(-1)
    return .4 * active * torch.exp(-error_sq / .25**2)


def walk_overspeed_cost(actual_xy, target_xy):
    """Preserve the reference pace with slack for stride timing differences."""
    excess = actual_xy.norm(dim=-1) - target_xy.norm(dim=-1) - .20
    return (excess / .35).clamp(0., 2.).square()


def pregrasp_pose_potential(stance_error, open_error, loaded_error, closing, ready, grasped, valid):
    """Score progress toward the lid-relative pad pose before opposition."""
    error = torch.where(closing & ready, torch.minimum(open_error, loaded_error), open_error)
    aligned = torch.exp(-(stance_error / .40).square() - error / .12)
    return valid * torch.where(grasped, 1., aligned)


def pelvis_tilt_cost(up_z, deadband_deg=10., full_cost_deg=30.):
    """Leave natural tilt unpenalized and charge leans before the fall gate."""
    deadband = math.cos(math.radians(deadband_deg))
    scale = deadband - math.cos(math.radians(full_cost_deg))
    return ((deadband - up_z) / scale).clamp(0., 2.).square()


def manipulation_arm_speed_cost(joint_velocity):
    """Charge right-arm bursts above the qualified manipulation pace."""
    peak = joint_velocity.abs().amax(dim=-1)
    comfortable_speed = math.radians(180.)
    return ((peak - comfortable_speed) / comfortable_speed).clamp(0., 3.).square()


def single_stroke_pose_score(joints, velocity, root, orientation, target, valid):
    """Track all 29 body joints and the reference root pose throughout the episode."""
    position_error = (joints - target[:, :29]).square().mean(-1)
    velocity_error = (velocity - target[:, 29:58]).square().mean(-1)
    root_error = (root - target[:, 58:61]).square().sum(-1)
    return valid * (3. * torch.exp(-position_error / .35**2)
                    + .6 * torch.exp(-velocity_error / 2.5**2)
                    + .8 * torch.exp(-root_error / .28**2)
                    + .6 * rotation_score(orientation, target[:, 61:65], .40))


def single_stroke_tempo_cost(angle, velocity, reference_angle, reference_velocity):
    """Use the measured reference hinge pace and penalize getting ahead of it."""
    closing = (-velocity).clamp_min(0.)
    reference_closing = (-reference_velocity).clamp_min(0.)
    excess = ((closing - reference_closing - math.radians(12.)) / math.radians(45.)).clamp(0., 4.)
    ahead = ((reference_angle - angle - math.radians(6.)) / math.radians(25.)).clamp(0., 3.)
    behind = ((angle - reference_angle - math.radians(6.)) / math.radians(25.)).clamp(0., 3.)
    return 2. * excess.square() + ahead.square() + .25 * behind.square()


def reference_tracking(
    joint, joint_velocity, root_pose, base_pose, angle, target_body, target_base,
    target_angle, right_arm_indices, returning, grasped, awaiting_pad_contact, valid,
):
    """Track the sampled body, fixed laptop base, and phase-gated hinge target."""
    arm_weight = torch.where(returning, .18, .45)
    joint_error = (joint - target_body[..., :29]).square()
    rate_error = (joint_velocity - target_body[..., 29:58]).square()
    pose_score = (1. - arm_weight) * torch.exp(-joint_error.mean(-1) / .40**2)
    pose_score += arm_weight * torch.exp(-joint_error[..., right_arm_indices].mean(-1) / .50**2)
    rate_score = torch.exp(-rate_error.mean(-1) / 2.5**2)
    root_score = torch.exp(-(root_pose[..., :3] - target_body[..., 58:61]).square().sum(-1) / .15**2)
    root_score = .65 * root_score + .35 * rotation_score(root_pose[..., 3:], target_body[..., 61:65], .35)
    base_pos_score = torch.exp(-(base_pose[..., :3] - target_base[..., :3]).square().sum(-1) / .014**2)
    base_ori_score = rotation_score(base_pose[..., 3:], target_base[..., 3:], math.radians(7.))
    hinge_score = torch.exp(-((angle - target_angle) / math.radians(9.)).square())
    # A student stopped at the second contact gate should earn limited credit
    # for maintaining the partial angle while the two pads are still unloaded.
    hinge_weight = torch.where(grasped, torch.where(awaiting_pad_contact, .35, .90), .15)
    return {
        "motion_tracking": valid * (.90 * pose_score + .20 * rate_score + .50 * root_score),
        "base_tracking": valid * (.30 * base_pos_score + .18 * base_ori_score),
        "lid_tracking": valid * hinge_weight * hinge_score,
    }


def motion_quality(distance, previous_distance, dt, approach, hinge_speed, hand_peak, nonpad, table):
    """Brake near the rim and penalize impulse peaks with a compliant deadband."""
    inward_speed = ((previous_distance - distance) / dt - .20).clamp(0., .80)
    close_to_rim = torch.exp(-(distance / .11).square())
    approach_cost = (close_to_rim * (inward_speed / .40).square()).amax(-1)
    speed_cost = ((hinge_speed.abs() - math.radians(95.)) / math.radians(100.)).clamp(0., 2.).square()
    hand_cost = ((hand_peak - 30.) / 50.).clamp(0., 2.)
    nonpad_cost = ((nonpad - 3.) / 25.).clamp(0., 2.)
    table_cost = ((table - 12.) / 120.).clamp(0., 2.)
    return {
        "approach_braking": -2. * approach * approach_cost,
        "lid_speed": -1.5 * speed_cost,
        "contact_impact": -1.5 * hand_cost - 2. * nonpad_cost - 2. * table_cost,
    }


def handoff_nonpad_cost(returning, peak_force, hinge_speed):
    """Penalize non-distal contact and hinge motion under that load during handoff."""
    excess = (peak_force - .5).clamp_min(0.)
    contact = (excess / 5.).clamp(max=1.)
    loading = (excess / 1.5).clamp(max=1.)
    hinge_motion = (hinge_speed.abs() - math.radians(2.)).clamp(0., math.radians(120.))
    return returning * (2. * contact + 12. * loading * hinge_motion)


def closed_handoff_cost(returning, right_hand_open, weight=.4):
    """Keep the right hand open between withdrawal and the two-pad press."""
    return weight * (returning & ~right_hand_open)


def first_stroke_brake_cost(first_stroke, angle, hinge_speed):
    """Penalize continued closing that threatens the clearance for withdrawal."""
    closing_speed = (-hinge_speed).clamp_min(0.)
    projected_angle = angle - .06 * closing_speed
    shortfall = ((math.radians(16.) - projected_angle) / math.radians(12.)).clamp(0., 1.)
    return 14. * first_stroke * shortfall * closing_speed.clamp(max=math.radians(150.))


def first_stroke_speed_envelope_cost(first_stroke, angle, hinge_speed):
    """Brake toward the withdrawal angle at speeds seen in the qualified fixtures."""
    angle_deg = torch.rad2deg(angle)
    limit_deg_s = (20. + 7. * (angle_deg - 20.)).clamp(0., 78.)
    limit_deg_s += 1.3 * (angle_deg - 36.).clamp(0., 14.)
    excess = (torch.rad2deg(-hinge_speed) - limit_deg_s).clamp_min(0.)
    return first_stroke * (excess / 45.).square().clamp_max(4.)


def lid_reopening_cost(angle, best_angle, withdrawal_target, returned):
    """Allow recovery to withdrawal clearance until the second press."""
    floor = torch.where(returned, best_angle, best_angle.clamp_min(withdrawal_target))
    excess_deg = torch.rad2deg(angle - floor) - 3.
    return (excess_deg / 12.).clamp(0., 3.).square()


def withdrawal_clearance_cost(angle, target_angle):
    """Keep a margin for finger clearance before the measured second press."""
    deficit_deg = torch.rad2deg(target_angle - angle) - 5.
    return (deficit_deg / 8.).clamp(0., 1.5).square()
