#!/usr/bin/env python3
"""CLI wrapper for source-level hotspot-detector validation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

_DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_SRC = _DEFAULT_PROJECT_ROOT / "src"
if _DEFAULT_SRC.exists():
    _DEFAULT_SRC_STR = str(_DEFAULT_SRC.resolve())
    if _DEFAULT_SRC_STR not in sys.path:
        sys.path.insert(0, _DEFAULT_SRC_STR)

from hotspot_sourcelevel_metrics import ValidationConfig, config_from_args, evaluate_detector_sourcelevel


DEFAULT_DATA_ROOT = Path("/ocean/projects/phy260012p/omacias/Data_for_IceCube_Population_Project")
DEFAULT_SIM_DIR = DEFAULT_DATA_ROOT / "Sims" / "TrainingData_Augmented_200k_source_threshold_mu1"


def _positive_int(value: str) -> int:
    ivalue = int(value)
    if ivalue <= 0:
        raise argparse.ArgumentTypeError("value must be > 0")
    return ivalue


def _nonnegative_int(value: str) -> int:
    ivalue = int(value)
    if ivalue < 0:
        raise argparse.ArgumentTypeError("value must be >= 0")
    return ivalue


def _nonnegative_float(value: str) -> float:
    fvalue = float(value)
    if fvalue < 0.0:
        raise argparse.ArgumentTypeError("value must be >= 0")
    return fvalue


def _build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Source-level validation for DeepHpx hotspot detectors")
    p.add_argument("--sim-dir", type=Path, default=DEFAULT_SIM_DIR)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--outdir", type=Path, required=True)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--project-root", type=Path, default=None)
    p.add_argument("--deephpx-src-override", type=Path, default=None)

    p.add_argument("--split", type=str, default=ValidationConfig().split)
    p.add_argument("--max-maps", type=_positive_int, default=ValidationConfig().max_maps)
    p.add_argument("--subset-seed", type=int, default=ValidationConfig().subset_seed)

    p.add_argument("--score-thresholds", type=str, default=None)
    p.add_argument("--score-threshold-min", type=float, default=ValidationConfig().score_threshold_min)
    p.add_argument("--score-threshold-max", type=float, default=ValidationConfig().score_threshold_max)
    p.add_argument("--score-threshold-count", type=_positive_int, default=ValidationConfig().score_threshold_count)

    p.add_argument(
        "--source-count-cuts",
        type=str,
        default=",".join(format(v, ".6g") for v in ValidationConfig().source_count_cuts),
    )
    p.add_argument(
        "--primary-truth-min-expected-counts",
        type=_nonnegative_float,
        default=ValidationConfig().primary_truth_min_expected_counts,
    )

    p.add_argument("--candidate-mode", type=str, default=ValidationConfig().candidate_mode)
    p.add_argument("--matching-mode", type=str, default=ValidationConfig().matching_mode)
    p.add_argument("--neighbor-hops", type=_nonnegative_int, default=ValidationConfig().neighbor_hops)
    p.add_argument("--angular-radius-deg", type=float, default=ValidationConfig().angular_radius_deg)
    p.add_argument(
        "--background-exclusion-hops",
        type=_nonnegative_int,
        default=ValidationConfig().background_exclusion_hops,
    )

    p.add_argument("--batch-size", type=_positive_int, default=ValidationConfig().batch_size)
    p.add_argument("--num-workers", type=_nonnegative_int, default=ValidationConfig().num_workers)

    p.add_argument("--primary-metric", type=str, default=ValidationConfig().primary_metric)
    p.add_argument("--paperlike-fpr-target", type=float, default=ValidationConfig().paperlike_fpr_target)

    p.add_argument("--write-candidate-catalog", action="store_true", default=False)
    p.add_argument(
        "--candidate-catalog-max-maps",
        type=_positive_int,
        default=ValidationConfig().candidate_catalog_max_maps,
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = _build_argparser().parse_args(argv)
    cfg = config_from_args(args)
    summary = evaluate_detector_sourcelevel(
        checkpoint_path=args.checkpoint,
        sim_dir=args.sim_dir,
        outdir=args.outdir,
        cfg=cfg,
        device=str(args.device),
        project_root=(None if args.project_root is None else str(args.project_root)),
        deephpx_src_override=(None if args.deephpx_src_override is None else str(args.deephpx_src_override)),
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
