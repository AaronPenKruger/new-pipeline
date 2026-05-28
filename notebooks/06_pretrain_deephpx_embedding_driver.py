#!/usr/bin/env python3
"""Bridges-2 friendly driver for paper-faithful DeepHpx embedding pretraining.

This script wraps ``src/pretrain_deephpx_embedding.py`` with the architecture
and training defaults we want for the 200k Capel-wide simulation bank.

Design choice:
- stay close to the Eckner et al. paper-inspired setup already implemented in
  the project
- expose the training budget and a few label knobs needed for HPC runs
- keep paths and defaults aligned with the existing Bridges-2 project layout
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence


DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = Path("/ocean/projects/phy260012p/omacias/Data_for_IceCube_Population_Project")
DEFAULT_SIM_DIR = DEFAULT_DATA_ROOT / "Sims" / "Capel_wide_200k"
DEFAULT_OUTDIR = (
    DEFAULT_DATA_ROOT
    / "Sims"
    / "Capel_wide_200k_embedding_pretrain_nside128_paperfaithful_recalltuned"
)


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


def _positive_float(value: str) -> float:
    fvalue = float(value)
    if fvalue <= 0.0:
        raise argparse.ArgumentTypeError("value must be > 0")
    return fvalue


def _append_project_src(project_root: Path) -> None:
    src_path = (project_root / "src").resolve()
    src_str = str(src_path)
    if src_str not in sys.path:
        sys.path.insert(0, src_str)


def _write_run_notes(
    *,
    outdir: Path,
    run_label: str,
    run_notes: str,
    project_root: Path,
    sim_dir: Path,
    maps_path: Path,
    deephpx_src: Path,
    arch: dict[str, Any],
    cfg: dict[str, Any],
    cli_args: dict[str, Any],
) -> dict[str, str]:
    payload = {
        "run_label": str(run_label),
        "run_notes": str(run_notes),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": str(project_root),
        "sim_dir": str(sim_dir),
        "maps_path": str(maps_path),
        "outdir": str(outdir),
        "deephpx_src": str(deephpx_src),
        "architecture": arch,
        "training_config": cfg,
        "cli_args": cli_args,
    }

    json_path = outdir / "run_notes.json"
    txt_path = outdir / "run_notes.txt"
    json_path.write_text(json.dumps(payload, indent=2))

    lines = [
        f"run_label: {run_label}",
        f"created_utc: {payload['created_utc']}",
        "",
        "notes:",
        str(run_notes),
        "",
        f"project_root: {project_root}",
        f"sim_dir: {sim_dir}",
        f"maps_path: {maps_path}",
        f"outdir: {outdir}",
        "",
        "architecture:",
        json.dumps(arch, indent=2),
        "",
        "training_config:",
        json.dumps(cfg, indent=2),
        "",
        "cli_args:",
        json.dumps(cli_args, indent=2, default=str),
    ]
    txt_path.write_text("\n".join(lines) + "\n")

    return {
        "run_notes_json": str(json_path),
        "run_notes_txt": str(txt_path),
    }


def _build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Paper-faithful DeepHpx hotspot pretraining + embedding export"
    )
    p.add_argument("--project-root", type=Path, default=DEFAULT_PROJECT_ROOT)
    p.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    p.add_argument("--sim-dir", type=Path, default=DEFAULT_SIM_DIR)
    p.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    p.add_argument("--device", type=str, default="cuda")

    p.add_argument("--batch-size", type=_positive_int, default=8)
    p.add_argument("--num-workers", type=_nonnegative_int, default=4)
    p.add_argument("--epochs", type=_positive_int, default=20)
    p.add_argument("--early-stopping-patience", type=_positive_int, default=6)
    p.add_argument("--lr-scheduler-patience", type=_positive_int, default=3)
    p.add_argument("--learning-rate", type=_positive_float, default=4e-4)
    p.add_argument("--weight-decay", type=_positive_float, default=1e-4)
    p.add_argument("--seed", type=int, default=4698)
    p.add_argument("--run-label", type=str, default="paperfaithful_recalltuned")
    p.add_argument(
        "--run-notes",
        type=str,
        default=(
            "Recall-oriented paper-faithful retrain. Keep the baseline DeepHpx-style "
            "backbone fixed, but use truth_top_k=8 and dilate_steps=2 to encourage "
            "better hotspot coverage before considering a larger architecture."
        ),
    )

    p.add_argument("--truth-top-k", type=_nonnegative_int, default=8)
    p.add_argument("--dilate-steps", type=_nonnegative_int, default=2)
    p.add_argument("--cache-dir", type=Path, default=None)

    p.add_argument("--amp", dest="amp", action="store_true")
    p.add_argument("--no-amp", dest="amp", action="store_false")
    p.set_defaults(amp=True)

    return p


def _resolve_maps_path(sim_dir: Path) -> Path:
    maps_zarr = sim_dir / "maps_counts.zarr"
    maps_npy = sim_dir / "maps_counts.npy"
    if maps_zarr.exists():
        return maps_zarr
    if maps_npy.exists():
        return maps_npy
    raise FileNotFoundError(
        f"Could not find maps_counts.zarr or maps_counts.npy in {sim_dir}"
    )


def _build_run_bundle(args: argparse.Namespace) -> dict[str, Any]:
    project_root = args.project_root.expanduser().resolve()
    _append_project_src(project_root)

    from pretrain_deephpx_embedding import (  # pylint: disable=import-error
        EmbeddingArchitecture,
        PretrainConfig,
        plot_training_diagnostics,
        pretrain_deephpx_embedding,
    )

    sim_dir = args.sim_dir.expanduser().resolve()
    outdir = args.outdir.expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    maps_path = _resolve_maps_path(sim_dir)
    theta_csv_path = sim_dir / "theta.csv"
    deephpx_src = project_root / "external" / "DeepHpx" / "src"

    arch = EmbeddingArchitecture(
        cheb_K=5,
        laplacian_kind="normalized",
        cheb_lmax=2.0,
        min_nside=2,
        first_hidden=16,
        max_hidden=512,
        pool="max",
        norm="batch",
        group_norm_groups=16,
        dropout=0.0,
        embedding_dim=256,
        append_input_stats=True,
        input_stats_mode="per_channel",
        embedding_mlp_hidden=(),
    )

    cfg = PretrainConfig(
        input_ordering="RING",
        target_ordering="NEST",
        log1p_inputs=False,
        standardize_inputs=True,
        train_fraction=0.8,
        val_fraction=0.1,
        seed=int(args.seed),
        batch_size=int(args.batch_size),
        num_workers=int(args.num_workers),
        learning_rate=float(args.learning_rate),
        weight_decay=float(args.weight_decay),
        max_epochs=int(args.epochs),
        early_stopping_patience=int(args.early_stopping_patience),
        min_delta=1e-4,
        grad_clip_norm=5.0,
        lr_scheduler_patience=int(args.lr_scheduler_patience),
        lr_scheduler_factor=0.5,
        amp=bool(args.amp),
        label_mode="truth_sparse",
        truth_top_k=int(args.truth_top_k),
        dilate_steps=int(args.dilate_steps),
        loss_mode="focal_dice",
        focal_gamma=2.0,
        focal_alpha=0.25,
        dice_weight=0.2,
        cache_dir=(None if args.cache_dir is None else str(args.cache_dir.expanduser().resolve())),
    )

    print("Paper-faithful architecture:")
    print(json.dumps(asdict(arch), indent=2))
    print("Training config:")
    print(json.dumps(asdict(cfg), indent=2))
    print("Run intent=recall-oriented label tuning with unchanged backbone")
    print(f"project_root={project_root}")
    print(f"sim_dir={sim_dir}")
    print(f"maps_path={maps_path}")
    print(f"outdir={outdir}")
    print(f"deephpx_src={deephpx_src}")

    rep = pretrain_deephpx_embedding(
        maps_counts_path=maps_path,
        theta_csv_path=theta_csv_path,
        outdir=outdir,
        arch=arch,
        cfg=cfg,
        device=args.device,
        project_root=project_root,
        deephpx_src_override=deephpx_src,
    )

    art = rep["artifacts"]
    history_plot_path = outdir / "06_pretrain_history_diagnostics.png"
    plot_training_diagnostics(art.history_csv, outpath=history_plot_path, show=False)
    run_notes_paths = _write_run_notes(
        outdir=outdir,
        run_label=args.run_label,
        run_notes=args.run_notes,
        project_root=project_root,
        sim_dir=sim_dir,
        maps_path=maps_path,
        deephpx_src=deephpx_src,
        arch=asdict(arch),
        cfg=asdict(cfg),
        cli_args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    )

    return {
        "artifacts": {
            "full_checkpoint": str(art.full_checkpoint),
            "embedding_checkpoint": str(art.embedding_checkpoint),
            "history_csv": str(art.history_csv),
            "metrics_json": str(art.metrics_json),
            "predictions_npz": str(art.predictions_npz),
            "diagnostic_png": str(history_plot_path),
            **run_notes_paths,
        },
        "arch": asdict(arch),
        "cfg": asdict(cfg),
    }


def main(argv: Sequence[str] | None = None) -> None:
    args = _build_argparser().parse_args(argv)
    result = _build_run_bundle(args)
    print("Run complete:")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
