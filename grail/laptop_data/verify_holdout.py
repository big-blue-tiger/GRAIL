"""Recompute the full no-reference walk-and-close acceptance from saved rollouts."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from grail.laptop_data.inspect_policy import inspect_episode
from imports.SONIC.gear_sonic.laptop_eval import evaluation_cases


ASSETS = ("00006", "00014", "00015")
CASES_PER_ASSET = 100


def read_training_run(checkpoint):
    run = checkpoint.parent
    contract = json.loads((run / "laptop_io.json").read_text())
    contents = (run / "config.yaml").read_bytes()
    if hashlib.sha256(contents).hexdigest() != contract["training_config_sha256"]:
        raise ValueError("The saved training configuration differs from the model contract")
    config = yaml.safe_load(contents)
    if (contract["mode"] != "walk_close" or set(contract["assets"]) != set(ASSETS)
            or config["multi_gpu"]):
        raise ValueError("Expected a shared single-card walk-close policy and critic")
    counts = Counter(entry["asset"] for entry in contract["references"])
    if set(counts) != set(ASSETS) or any(counts[asset] < 100 for asset in ASSETS):
        raise ValueError("The shared run requires at least 100 references for each asset")
    algorithm = config["algo"]["config"]
    schedule = algorithm["ppo_bc_loss_schedule"]
    cutoff = contract["bc_end_iteration"]
    if (algorithm["actor_learning_rate"] <= 0. or algorithm["critic_learning_rate"] <= 0.
            or not schedule["enabled"] or schedule["bc_min_coef"] != 0.05
            or contract.get("bc_min_coef") != schedule["bc_min_coef"] or not schedule.get("interpolate_to_min")
            or cutoff != schedule["end_iteration"] or not 0 < cutoff <= 3000):
        raise ValueError("The actor and critic must train with a valid BC decay")
    return contract, config, counts


def verified_parent(checkpoint, contract):
    recorded = Path(contract["parent_checkpoint"])
    # Downloaded runs retain the path of the original container mount.
    relocated = checkpoint.parent.parent / recorded.parent.name / recorded.name
    parent = recorded if recorded.is_file() else relocated
    with parent.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != contract["parent_checkpoint_sha256"]:
            raise ValueError(f"The resume checkpoint differs from the training contract for {checkpoint}")
    return parent.resolve()


def verify_training_bundle(checkpoint, seed, cases):
    """Follow optimizer resumes back to the shared cold-start actor and critic."""
    checkpoint = checkpoint.absolute()
    run = checkpoint.parent
    contract, config, counts = read_training_run(checkpoint)
    cutoff = contract["bc_end_iteration"]
    if contract["total_iterations"] <= cutoff:
        raise ValueError("The final run must continue after BC reaches 0.05")
    same_training = ("base_sha256", "reference_manifest_sha256", "bc_end_iteration", "bc_min_coef")
    lineage = []
    seen = set()
    node, node_contract, node_config = checkpoint, contract, config
    while True:
        identity = node.resolve()
        if identity in seen or any(node_contract[key] != contract[key] for key in same_training):
            raise ValueError("Resume lineage changed the frozen basis, references or BC schedule")
        seen.add(identity)
        lineage.append({
            "checkpoint": str(node),
            "code_sha": node_contract["code_sha"],
            "training_config_sha256": node_contract["training_config_sha256"],
            "resumed": bool(node_config["resume"]),
        })
        if not node_config["resume"]:
            if node_config["checkpoint"] is not None or "parent_checkpoint" in node_contract:
                raise ValueError("The training lineage must begin with a fresh actor and critic")
            break
        if node_config["checkpoint"] is None or not node_contract.get("resume_optimizer_and_counters"):
            raise ValueError("A continued run must restore the optimizer and the BC iteration counter")
        node = verified_parent(node, node_contract)
        node_contract, node_config, _ = read_training_run(node)
    design_path = run / "holdout_design_audit.json"
    if design_path.is_file():
        design = json.loads(design_path.read_text())
        if (design["reference_manifest_sha256"] != contract["reference_manifest_sha256"]
                or seed != design["holdout_seed"]
                or not np.array_equal(cases, design["planned_holdout_cases"])):
            raise ValueError("Training data or held-out cases differ from the audited split")
    return {
        "code_sha": contract["code_sha"],
        "training_config_sha256": contract["training_config_sha256"],
        "reference_manifest_sha256": contract["reference_manifest_sha256"],
        "frozen_sonic_sha256": contract["base_sha256"],
        "reference_counts": dict(counts),
        "num_envs": contract["num_envs"],
        "total_iterations": contract["total_iterations"],
        "bc_end_iteration": cutoff,
        "bc_min_coef": contract["bc_min_coef"],
        "audited_holdout_design_present": design_path.is_file(),
        "training_lineage": list(reversed(lineage)),
    }


def verify_scene_flags(trace, path):
    """Check the tabletop support and frontal standing state from world poses."""
    root = trace["root_trans_offset"]
    base = trace["base_pos"]
    root_rotation = Rotation.from_quat(trace["root_rot"]).as_matrix()
    base_rotation = Rotation.from_quat(trace["base_quat_xyzw"]).as_matrix()
    root_local = np.einsum("tji,tj->ti", base_rotation, root - base)
    forward = np.einsum("tji,tj->ti", base_rotation, root_rotation[:, :, 0])
    front = ((root_local[:, 0] < 0.) & (abs(root_local[:, 1]) <= .10)
             & (abs(np.arctan2(forward[:, 1], forward[:, 0])) <= np.deg2rad(15.)))
    standing = (root[:, 2] > .53) & (root_rotation[:, 2, 2] > .72)
    supported = ((abs(base[:, 0] - .14) < .20) & (abs(base[:, 1]) < .49)
                 & (abs(base[:, 2] - trace["table_height"]) < .018) & (base_rotation[:, 2, 2] > .94))
    approached = np.maximum.accumulate(
        (np.linalg.norm(root[:, :2] - trace["operating_station_xy"], axis=1) < .24) & front)
    for field, actual in dict(front_aligned=front, standing=standing, supported=supported,
                              approached=approached).items():
        if not np.array_equal(actual, trace[field]):
            raise ValueError(f"Recorded {field} differs from the measured world poses in {path}")


def verify_closure(trace, path):
    """Replay under-load progress and the uninterrupted physical hold."""
    q = trace["hinge_angle_rad"]
    initial = trace["initial_angle_rad"]
    valid = trace["standing"] & trace["supported"] & ~trace["used_left"] & trace["front_aligned"]
    previous_best = np.minimum.accumulate(np.r_[initial, q[:-1]])
    if "loaded_close_progress_rad" in trace:
        gain = np.clip(previous_best - q, 0., .15) * (valid & trace["close_load"])
        progress = np.cumsum(gain)
        if not np.allclose(progress, trace["loaded_close_progress_rad"], atol=1.e-6, rtol=1.e-5):
            raise ValueError(f"Loaded closing progress differs from the measured hinge in {path}")
        finished = np.maximum.accumulate((q <= np.deg2rad(12.)) & (gain > 0.))
        ready = valid & (q <= np.deg2rad(10.)) & (q >= -.035) & finished & (progress >= np.deg2rad(20.))
        return verify_hold(trace, path, finished, ready, np.ones(len(q), dtype=bool))
    paired = valid & trace["second_press"] & trace["pair_press"]
    gain = np.clip(previous_best - q, 0., .15) * paired
    progress = np.cumsum(gain)
    if not np.allclose(progress, trace["pair_progress_rad"], atol=1.e-6, rtol=1.e-5):
        raise ValueError(f"Two-finger closing progress differs from the measured hinge in {path}")

    angle_ok = (q <= np.deg2rad(10.)) & (q >= -.035)
    finished = np.maximum.accumulate((q <= np.deg2rad(10.)) & (gain > 0.))
    ready = valid & angle_ok & finished & (progress >= np.deg2rad(2.))
    touch = trace["lid_hand_peak_force_n"][:, 0] > .12
    return verify_hold(trace, path, finished, ready, touch)


def verify_hold(trace, path, finished, ready, touch):
    if not np.array_equal(finished, trace["finished_under_load"]):
        raise ValueError(f"The lid did not reach the target under verified load in {path}")
    count = 0
    held = np.zeros(len(ready), dtype=np.int64)
    for i, (can_hold, loaded) in enumerate(zip(ready, touch)):
        count = count + 1 if can_hold and (loaded or count > 0) else 0
        held[i] = count
    if not np.array_equal(held, trace["held_steps"]):
        raise ValueError(f"Continuous hold differs from the saved contact record in {path}")
    raw_success = held >= int(np.ceil(.5 * float(trace["fps"])))
    if not np.array_equal(raw_success, trace["success"]):
        raise ValueError(f"The roll-out success flag disagrees with the physical hold in {path}")
    return bool(raw_success[-1])


def verify_sector_case(trace, expected, seed, path):
    if int(trace["seed"]) != seed or not np.array_equal(trace["case_values"], expected):
        raise ValueError(f"Wrong held-out scene seed or parameters in {path}")
    towards = trace["operating_station_xy"] - trace["initial_root_xyz"][:2]
    linear_errors = (
        abs(np.linalg.norm(towards) - np.sqrt(1. + 3. * expected[4])),
        np.max(np.abs(trace["table_height"] - (.7 + .1 * expected[2]))),
        np.max(np.abs(trace["initial_base_xyz"][:2] - (.1 * (expected[:2] - .5)))),
    )
    angular_errors = (
        abs(np.rad2deg(np.arctan2(towards[1], towards[0])) - 75. * (2. * expected[5] - 1.)),
        abs(np.rad2deg(float(trace["initial_angle_rad"])) - (60. + 30. * expected[3])),
    )
    if not np.isfinite(linear_errors + angular_errors).all() or max(linear_errors) > .0005 or max(angular_errors) > .1:
        raise ValueError(f"Saved starting scene differs from the held-out sector in {path}")


def verify_io_and_grasp(trace, path):
    frames = len(trace["timestamps"])
    action = trace["student_action"]
    if (trace["reset_proprio_obs"].shape != (5, 161) or trace["reset_privileged_obs"].shape != (29,)
            or action.shape != (frames, 66) or trace["applied_joint_action"].shape != (frames, 43)
            or not np.array_equal(trace["finger_command"], action[:, -2:] >= 0.)):
        raise ValueError(f"Student input or direct-latent action schema differs in {path}")
    grasped = np.flatnonzero(trace["grasped"])
    if len(grasped):
        first = int(grasped[0])
        if not (trace["two_face_contact"][first] and trace["front_aligned"][first]):
            raise ValueError(f"The first grasp lacks verified opposition at the operating stance in {path}")
    return grasped


def verify_opening_measurement(trace, contract, path):
    """Recompute finger opening error using the actual joint states and the saved action mapping."""
    settings = contract["physical_hand_opening"]
    hand = contract["hand_mapping"]["primitive_action_map"]["right"]
    names = hand["dof_names"]
    actuator_indices = [contract["joint_names"].index(name) for name in names]
    trace_order = trace["dof_names"].tolist()
    trace_indices = [trace_order.index(name) for name in names]
    scale = np.asarray(contract["joint_action_scale_rad"])[actuator_indices]
    offset = np.asarray(contract["joint_action_offset_rad"])[actuator_indices]
    opened, closed = np.asarray(hand["pos_0"]), np.asarray(hand["pos_1"])
    target = opened * scale + offset
    tolerance = np.maximum(settings["tolerance_fraction_of_travel"] * np.abs((closed - opened) * scale),
                           settings["minimum_joint_tolerance_rad"])
    error = np.abs(trace["dof"][:, trace_indices] - target)
    if (not {"right_open_error_rad", "right_open_tolerance_rad"} <= set(trace.files)
            or trace["right_open_error_rad"].shape != error.shape
            or trace["right_open_tolerance_rad"].shape != error.shape
            or not np.allclose(trace["right_open_error_rad"], error, atol=1.e-6, rtol=1.e-6)
            or not np.allclose(trace["right_open_tolerance_rad"], tolerance, atol=1.e-6, rtol=1.e-6)):
        raise ValueError(f"The raw right-hand joints disagree with the measured opening in {path}")


def rollout_quality(episodes):
    fields = ("walk_moving_speed_m_s", "walk_short_step_fraction", "walk_lr_mean_step_difference_m",
              "walk_pelvis_tilt_p95_deg", "manipulation_pelvis_tilt_p95_deg",
              "peak_right_arm_joint_speed_deg_s", "loaded_hinge_closing_speed_p95_deg_s", "pinch_to_finish_s",
              "post_open_arm_peak_deg_s", "max_base_shift_mm", "air_open_s", "settled_after_open_s")
    results = {}
    for name in fields:
        values = [row[name] for row in episodes if row.get(name) is not None]
        if values:
            results[name] = dict(cases=len(values), median=float(np.median(values)),
                                 p90=float(np.quantile(values, .90)))
    return results


def verify_holdout(directory, checkpoint):
    report = json.loads((directory / "evaluation.json").read_text())
    action_selection = report.get("action_selection")
    if (report["scene_check"] or report["demonstrations_loaded"] or report["teacher_observation_present"]
            or action_selection not in ("mean", "sampled")):
        raise ValueError("Expected no-reference evaluation using the student policy")
    if set(report["by_asset"]) != set(ASSETS):
        raise ValueError("Expected every laptop asset in the final evaluation report")
    with checkpoint.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != report["checkpoint_sha256"]:
            raise ValueError("Checkpoint does not match the evaluated weights")
    reset_errors = report.get("max_sector_reset_error", {})
    fields = {"base_xy_m", "height_m", "radius_m", "bearing_deg", "heading_deg", "opening_deg"}
    if reset_errors.keys() != fields or any(
        not np.isfinite(value) or not 0 <= value <= (.0005 if key.endswith("_m") else .1)
        for key, value in reset_errors.items()
    ):
        raise ValueError("Missing or invalid live holdout reset checks")
    seed = int(report["seed"])
    cases = evaluation_cases(CASES_PER_ASSET, seed)
    source = verify_training_bundle(checkpoint, seed, cases)
    contract = json.loads((checkpoint.parent / "laptop_io.json").read_text())
    iteration = report.get("checkpoint_iteration")
    if "physical_hand_opening" in contract or iteration is not None:
        if type(iteration) is not int or not source["bc_end_iteration"] < iteration <= source["total_iterations"]:
            raise ValueError("The evaluated checkpoint must contain updates after BC reached its floor")
    single_stroke = report.get("closing_sequence") == "single_stroke"
    expected = {(asset, case) for asset in ASSETS for case in range(CASES_PER_ASSET)}
    seen = set()
    traces = {}
    totals = {asset: Counter() for asset in ASSETS}
    failures = {asset: Counter() for asset in ASSETS}
    for episode in report["episodes"]:
        asset, case = episode["asset"], episode["case"]
        key = (asset, case)
        filename = f"{asset}_{case:03d}.npz"
        if key not in expected or key in seen or filename != episode["trace"]:
            raise ValueError(f"Unexpected or repeated held-out case {key}")
        seen.add(key)
        path = directory / filename
        metrics = inspect_episode(path, episode, plot=False)
        with np.load(path, allow_pickle=False) as trace:
            if single_stroke != ("loaded_close_progress_rad" in trace):
                raise ValueError(f"Reported closing sequence does not match the evidence in {path}")
            if "physical_hand_opening" in contract:
                verify_opening_measurement(trace, contract, path)
            verify_sector_case(trace, cases[case], seed, path)
            verify_scene_flags(trace, path)
            physical_success = verify_closure(trace, path)
            acquired = verify_io_and_grasp(trace, path)
            q = trace["hinge_angle_rad"]
            before = q[:int(acquired[0])+1] if len(acquired) else q
            initially_open = float(np.rad2deg(before.max() - trace["initial_angle_rad"])) <= 3.
            counters = dict(
                approached=bool(trace["approached"].any()),
                grasped=bool(len(acquired) and initially_open),
                released=bool(trace["released"].any() and initially_open),
                angle_held_at_end=metrics["angle_held_at_end"],
                success=bool(physical_success and initially_open),
            )
            last_phase = "opened_after_withdrawal" if single_stroke else "second_press"
            counters[last_phase] = bool(trace[last_phase].any() and initially_open)
            if "settled_after_open" in trace:
                counters["settled_after_open"] = bool(trace["settled_after_open"][-1] and initially_open)
        if any(episode[key] != value for key, value in counters.items()):
            raise ValueError(f"Reported phase counts do not match the raw episode in {path}")
        totals[asset].update(counters)
        if not counters["success"]:
            failures[asset][episode["reason"]] += 1
        traces[filename] = {"success": counters["success"], **metrics}
    if seen != expected:
        raise ValueError(f"Expected exactly 100 unique cases for each of {', '.join(ASSETS)}")

    audited = {}
    representatives = {}
    quality = {}
    for asset in ASSETS:
        summary = {
            "cases": CASES_PER_ASSET,
            **totals[asset],
            "rates": {key: value / CASES_PER_ASSET for key, value in totals[asset].items()},
            "failures": dict(failures[asset]),
        }
        if any(report["by_asset"][asset][key] != value for key, value in summary.items()):
            raise ValueError(f"Aggregate counts disagree with the verified cases for {asset}")
        audited[asset] = summary
        entries = [(name, item) for name, item in traces.items() if item["asset"] == asset]
        successful = [(name, item) for name, item in entries if item["success"]]
        complete = [(name, item) for name, item in successful if item.get("air_open_s") is not None]
        cohort = complete or successful or [(name, item) for name, item in entries
                                            if item["reason"] == failures[asset].most_common(1)[0][0]]
        cohort.sort(key=lambda entry: (entry[1]["duration_s"], entry[1]["case"]))
        representatives[asset] = cohort[len(cohort)//2][0]
        quality[asset] = rollout_quality([item for _, item in successful])
    passed = all(totals[asset]["success"] >= 80 for asset in ASSETS)
    if report["full_holdout_passed"] != passed:
        raise ValueError("Reported full holdout decision differs from the audited result")
    return {
        "checkpoint_sha256": report["checkpoint_sha256"], "checkpoint_iteration": iteration,
        "seed": seed, "action_selection": action_selection,
        "full_holdout_passed": passed,
        "live_reset_max_errors": reset_errors, "by_asset": audited,
        "representative_traces": representatives, "successful_rollout_quality": quality, "episodes": traces,
        "training_source": source,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    result = verify_holdout(args.directory, args.checkpoint)
    file = args.directory / "holdout_verification.json"
    file.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"full_holdout_passed": result["full_holdout_passed"], "by_asset": result["by_asset"]}))


if __name__ == "__main__":
    main()
