"""Record the full walk-close holdout split against a frozen training selection."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from grail.laptop_data.qualify import scene_parameters, write_json
from grail.laptop_data.verify_holdout import ASSETS, CASES_PER_ASSET
from imports.SONIC.gear_sonic.laptop_eval import evaluation_cases


def case_geometry(cases):
    return np.column_stack(((cases[:, :2] - .5) * .1, .7 + .1 * cases[:, 2],
                            60. + 30. * cases[:, 3], np.sqrt(1. + 3. * cases[:, 4]),
                            75. * (2. * cases[:, 5] - 1.), 6. * (2. * cases[:, 6] - 1.)))


def audit(directory, seed):
    selection = (directory / "selected.json").read_bytes()
    entries = json.loads(selection)["references"]
    counts = Counter(entry["asset"] for entry in entries)
    if counts != {asset: CASES_PER_ASSET for asset in ASSETS}:
        raise ValueError(f"Expected 100 qualified training references for each asset, found {dict(counts)}")
    cases = evaluation_cases(CASES_PER_ASSET, seed)
    holdout = case_geometry(cases)
    tolerance = np.array([.0005, .0005, .0005, .1, .0005, .1, .1])
    seen = set()
    for entry in entries:
        reference = (directory / entry["path"]).resolve()
        if hashlib.sha256(reference.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"Training reference changed: {reference}")
        template = json.loads(reference.with_name("template.json").read_text())
        scene = scene_parameters(template)
        identity = (entry["asset"], scene["seed"])
        if identity in seen:
            raise ValueError(f"Training scene appears twice: {identity}")
        seen.add(identity)
        geometry = np.array([*scene["base_xyz_m"], scene["initial_opening_deg"], scene["radius_m"],
                             scene["bearing_deg"], scene["heading_jitter_deg"]])
        if not np.isfinite(geometry).all() or np.all(np.abs(holdout - geometry) <= tolerance, axis=1).any():
            raise ValueError(f"Training scene is invalid or overlaps the holdout for {identity}")

    return dict(reference_manifest_sha256=hashlib.sha256(selection).hexdigest(), reference_counts=dict(counts),
                holdout_seed=seed, planned_holdout_cases=cases.tolist(), training_holdout_overlap_count=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--seed", type=int, default=721034)
    args = parser.parse_args()
    result = audit(args.directory, args.seed)
    destination = args.directory / "holdout_design_audit.json"
    if destination.is_file() and json.loads(destination.read_text()) != result:
        raise SystemExit(f"Holdout design already frozen in {destination}")
    write_json(destination, result)
