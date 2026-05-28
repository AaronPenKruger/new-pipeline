#!/usr/bin/env python3
"""Driver for the frozen DeepHpx embedding + sbi.NPE posterior head."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

_DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_SRC = _DEFAULT_PROJECT_ROOT / "src"
if _DEFAULT_SRC.exists():
    _DEFAULT_SRC_STR = str(_DEFAULT_SRC.resolve())
    if _DEFAULT_SRC_STR not in sys.path:
        sys.path.insert(0, _DEFAULT_SRC_STR)

from train_npe_head import NPEHeadConfig, train_npe_head  # pylint: disable=import-error


def _positive_int(value: str) -> int:
    ivalue = int(value)
    if ivalue <= 0:
        raise argparse.ArgumentTypeError("value must be > 0")
    return ivalue


def _nonnegative_float(value: str) -> float:
    fvalue = float(value)
    if fvalue < 0.0:
        raise argparse.ArgumentTypeError("value must be >= 0")
    return fvalue


def _positive_float(value: str) -> float:
    fvalue = float(value)
    if fvalue <= 0.0:
        raise argparse.ArgumentTypeError("value must be > 0")
    return fvalue


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def _build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Train an sbi.NPE posterior head on frozen DeepHpx embeddings."
    )
    p.add_argument("--sim-dir", type=Path, required=True)
    p.add_argument("--embedding-checkpoint", type=Path, required=True)
    p.add_argument("--outdir", type=Path, required=True)

    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--project-root", type=Path, default=None)
    p.add_argument("--deephpx-src-override", type=Path, default=None)

    p.add_argument("--pretrained-label", type=str, default="10A_source_threshold_mu3")
    p.add_argument("--source-count-threshold", type=float, default=3.0)
    p.add_argument("--allow-non-mu3", action="store_true")

    p.add_argument("--max-maps", type=_positive_int, default=None)
    p.add_argument("--seed", type=int, default=4698)
    p.add_argument("--batch-size-embed", type=_positive_int, default=16)

    p.add_argument("--training-batch-size", type=_positive_int, default=512)
    p.add_argument("--max-num-epochs", type=_positive_int, default=300)
    p.add_argument("--stop-after-epochs", type=_positive_int, default=30)
    p.add_argument("--validation-fraction-for-early-stopping", type=_positive_float, default=0.10)
    p.add_argument("--learning-rate", type=_positive_float, default=5.0e-4)
    p.add_argument("--clip-max-norm", type=_nonnegative_float, default=5.0)

    p.add_argument("--density-estimator", type=str, default="maf")
    p.add_argument("--hidden-features", type=_positive_int, default=128)
    p.add_argument("--num-transforms", type=_positive_int, default=8)

    p.add_argument("--num-posterior-samples", type=_positive_int, default=4096)
    p.add_argument("--num-validation-mocks", type=_positive_int, default=128)

    p.add_argument("--no-global-features", action="store_true")
    p.add_argument("--n-declination-bands", type=_positive_int, default=8)

    p.add_argument("--overwrite", action="store_true")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_argparser().parse_args(argv)

    cfg = NPEHeadConfig(
        seed=int(args.seed),
        pretrained_label=str(args.pretrained_label),
        source_count_threshold=float(args.source_count_threshold),
        require_mu3=True,
        allow_non_mu3=bool(args.allow_non_mu3),
        max_maps=args.max_maps,
        batch_size_embed=int(args.batch_size_embed),
        device=str(args.device),
        append_global_count_features=not bool(args.no_global_features),
        n_declination_bands=int(args.n_declination_bands),
        density_estimator=str(args.density_estimator),
        hidden_features=int(args.hidden_features),
        num_transforms=int(args.num_transforms),
        validation_fraction_for_early_stopping=float(args.validation_fraction_for_early_stopping),
        training_batch_size=int(args.training_batch_size),
        learning_rate=float(args.learning_rate),
        max_num_epochs=int(args.max_num_epochs),
        stop_after_epochs=int(args.stop_after_epochs),
        clip_max_norm=float(args.clip_max_norm),
        num_posterior_samples=int(args.num_posterior_samples),
        num_validation_mocks=int(args.num_validation_mocks),
        overwrite=bool(args.overwrite),
    )

    summary = train_npe_head(
        sim_dir=args.sim_dir,
        embedding_checkpoint=args.embedding_checkpoint,
        outdir=args.outdir,
        cfg=cfg,
        project_root=args.project_root,
        deephpx_src_override=args.deephpx_src_override,
    )
    print(json.dumps(_json_safe(summary), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
