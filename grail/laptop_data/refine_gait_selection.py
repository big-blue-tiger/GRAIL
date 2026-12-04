"""Replace short-step walks with physically qualified, scene-matched spares."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from scipy.optimize import linear_sum_assignment

from grail.laptop_data.reference import G1
from grail.laptop_data.walk_batch_audit import compare_batch, walking_profile
from grail.walk_data_tool.export_kimodo_end_frame import trajectory_qpos


# Scene ranges in metres and degrees. Scaling prevents degrees dominating the match.
SCENE_RANGES = np.array([.1, .1, .1, 30., 1., 150., 12.])


def scene_state(trial):
    s = trial["scene"]
    return np.r_[s["base_xyz_m"], s["initial_opening_deg"], s["radius_m"], s["bearing_deg"],
                 s["heading_jitter_deg"]]


def spare_gait(batch, name, robot):
    ref = batch/name
    template = json.loads(ref.with_name("template.json").read_text())
    stop = template["walk_approach"]["stop_frame"]
    with np.load(ref, allow_pickle=False) as d:
        if d["dof_names"].tolist() != robot.names:
            raise ValueError(f"Unexpected G1 joint order: {ref}")
        return walking_profile(trajectory_qpos(d)[:stop+1], float(d["fps"]), robot)


def match_replacements(selected, spare, qualified, gait):
    features = np.stack([scene_state(qualified[name]) for name in selected])
    extrema = set(np.r_[features.argmin(axis=0), features.argmax(axis=0)])
    targets = [name for i, name in enumerate(selected)
               if i not in extrema and (gait[name]["short_step_fraction"] or 0.) > 0.]
    sources = sorted(name for name in spare if gait[name]["short_step_fraction"] == 0.)
    if not targets or not sources:
        return {}

    # Each spare can stay unused. A replacement must also improve the distance
    # between left and right mean step lengths, independent of the scene match.
    unmatched = 10.
    costs = np.full((len(sources), len(targets)+len(sources)), unmatched)
    for i, new in enumerate(sources):
        symmetry = gait[new]["left_right_mean_step_length_difference_m"]
        for j, old in enumerate(targets):
            old_symmetry = gait[old]["left_right_mean_step_length_difference_m"]
            if symmetry is not None and old_symmetry is not None and symmetry <= old_symmetry:
                costs[i,j] = np.linalg.norm((scene_state(qualified[new])-scene_state(qualified[old]))/SCENE_RANGES)
    spare_indices, target_indices = linear_sum_assignment(costs)
    return {targets[j]: sources[i] for i,j in zip(spare_indices,target_indices)
            if j < len(targets) and costs[i,j] < unmatched}


def refine(batch, library, kimodo, output):
    if output.exists() or batch in output.parents:
        raise ValueError("Use a new selection directory outside the baseline batch")
    baseline_bytes = (batch/"selected.json").read_bytes()
    baseline = json.loads(baseline_bytes)
    checked = json.loads((batch/"qualification.json").read_text())
    audit = json.loads((batch/"gait_selected.json").read_text())
    baseline_sha = sha256(baseline_bytes).hexdigest()
    if audit["selection_sha256"] != baseline_sha or audit["library_sha256"] != sha256(library.read_bytes()).hexdigest():
        raise ValueError("The verified gait report must match the baseline selection and guide library")

    references = baseline["references"]
    qualified = {r["path"]: r for r in checked["trials"] if not r["reasons"]}
    gait = {f"{r['trial']}/reference.npz": r["generated"] for r in audit["trials"]}
    selected = {e["path"] for e in references}
    if len(selected) != len(references) or selected != set(gait) or selected-set(qualified):
        raise ValueError("The starting selection does not match the measured qualification records")
    for e in references:
        row = qualified[e["path"]]
        if any(row[k] != e[k] for k in ("asset", "sha256", "usd_sha256", "fixture_sha256", "contact_trace_sha256")):
            raise ValueError(f"Qualification evidence changed for {e['path']}")

    robot = G1(kimodo)
    spare = set(qualified)-selected
    gait.update({name: spare_gait(batch, name, robot) for name in sorted(spare)})
    changes = {}
    for asset in sorted({e["asset"] for e in references}):
        original = [e["path"] for e in references if e["asset"] == asset]
        pool = [name for name in spare if qualified[name]["asset"] == asset]
        changes.update(match_replacements(original, pool, qualified, gait))
    if not changes:
        raise ValueError("No qualified spares improved the short steps and step-length balance")

    refined = [e if e["path"] not in changes else {k: qualified[changes[e["path"]]][k] for k in e}
               for e in references]
    if Counter(e["asset"] for e in refined) != Counter(e["asset"] for e in references):
        raise ValueError("Gait refinement changed the per-asset counts")
    for e in refined:
        fixture = (batch/e["path"]).with_name("contact_fixture.json")
        measured = json.loads(fixture.read_text())
        if (not measured["success"] or measured["left_contact"]
                or not measured["device"].startswith("cuda:") or measured["fixture_sha256"] != e["fixture_sha256"]):
            raise ValueError(f"Expected measured GPU closure in {fixture}")
    provenance = dict(baseline_selection_sha256=baseline_sha, replacements=changes,
                      script_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    selection = dict(baseline, references=refined, gait_refinement=provenance)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".gait-refine-") as work:
        stage = Path(work)/"selection"
        stage.mkdir()
        manifest = stage/"selected.json"
        manifest.write_text(json.dumps(selection, indent=2, allow_nan=False))
        result = compare_batch(batch, library, robot, manifest)
        (stage/"gait_selected.json").write_text(json.dumps(result, indent=2, allow_nan=False))
        for e in refined:
            parent = Path(e["path"]).parent
            (stage/parent).symlink_to(os.path.relpath(batch/parent, output), target_is_directory=True)
        stage.rename(output)
    return provenance


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--guide-library", type=Path, required=True)
    parser.add_argument("--kimodo", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(refine(args.batch.resolve(), args.guide_library.resolve(), args.kimodo.resolve(),
                            args.out.resolve()), indent=2), flush=True)
