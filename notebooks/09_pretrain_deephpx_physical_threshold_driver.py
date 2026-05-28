#!/usr/bin/env python3
"""Bridges-friendly driver for 09 physical-threshold DeepHpx pretraining.

Key robustness change:
- Pass the threshold-specific sparse-truth file explicitly into
  pretrain_deephpx_embedding(..., truth_sparse_path=...). This makes concurrent
  thresholded jobs safe even when they all share the same underlying maps_counts
  store through symlinks.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence


DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = Path("/ocean/projects/phy260012p/omacias/Data_for_IceCube_Population_Project")
DEFAULT_SIM_DIR = DEFAULT_DATA_ROOT / "Sims" / "TrainingData_Augmented_200k_source_threshold_mu3"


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


def _nonnegative_float(value: str) -> float:
    fvalue = float(value)
    if fvalue < 0.0:
        raise argparse.ArgumentTypeError("value must be >= 0")
    return fvalue


def _append_project_src(project_root: Path) -> None:
    src_path = (project_root / "src").resolve()
    src_str = str(src_path)
    if src_str not in sys.path:
        sys.path.insert(0, src_str)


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


def _format_threshold_tag(value: float) -> str:
    text = format(float(value), ".6g")
    text = text.replace("-", "m").replace(".", "p").replace("+", "")
    return f"mu{text}"


def _load_materialization_meta(sim_dir: Path) -> Optional[dict[str, Any]]:
    meta_path = sim_dir / "source_threshold_truth_meta.json"
    if not meta_path.exists():
        return None
    return json.loads(meta_path.read_text(encoding="utf-8"))


def _preflight_explicit_truth_inputs(
    *,
    sim_dir: Path,
    maps_path: Path,
    truth_path: Path,
    theta_path: Path,
) -> dict[str, str]:
    payload = {
        "sim_dir": str(sim_dir),
        "maps_path": str(maps_path),
        "maps_resolved_path": str(maps_path.resolve()),
        "maps_is_symlink": str(maps_path.is_symlink()),
        "truth_path": str(truth_path),
        "truth_exists": str(truth_path.exists()),
        "theta_path": str(theta_path),
        "theta_exists": str(theta_path.exists()),
    }
    print("09 explicit truth-path preflight:")
    print(json.dumps(payload, indent=2))

    if not truth_path.exists():
        raise FileNotFoundError(
            f"Missing truth_hotspot_sparse.npz in {sim_dir}. "
            "Materialize the 09 thresholded truth first."
        )

    return {
        "maps_resolved_path": str(maps_path.resolve()),
        "maps_resolved_parent": str(maps_path.resolve().parent),
        "truth_resolved_path": str(truth_path.resolve()),
        "theta_resolved_path": str(theta_path.resolve()) if theta_path.exists() else str(theta_path),
    }


def _write_run_notes(
    *,
    outdir: Path,
    run_label: str,
    run_notes: str,
    project_root: Path,
    sim_dir: Path,
    maps_path: Path,
    truth_path: Path,
    layout_preflight: dict[str, str],
    deephpx_src: Path,
    arch: dict[str, Any],
    cfg: dict[str, Any],
    cli_args: dict[str, Any],
    materialization_meta: Optional[dict[str, Any]],
) -> dict[str, str]:
    payload = {
        "run_label": str(run_label),
        "run_notes": str(run_notes),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": str(project_root),
        "sim_dir": str(sim_dir),
        "maps_path": str(maps_path),
        "truth_path": str(truth_path),
        "outdir": str(outdir),
        "layout_preflight": layout_preflight,
        "deephpx_src": str(deephpx_src),
        "architecture": arch,
        "training_config": cfg,
        "cli_args": cli_args,
        "truth_materialization_meta": materialization_meta,
    }

    json_path = outdir / "run_notes.json"
    txt_path = outdir / "run_notes.txt"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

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
        f"truth_path: {truth_path}",
        f"outdir: {outdir}",
        "",
        "layout_preflight:",
        json.dumps(layout_preflight, indent=2),
        "",
        "architecture:",
        json.dumps(arch, indent=2),
        "",
        "training_config:",
        json.dumps(cfg, indent=2),
        "",
        "truth_materialization_meta:",
        json.dumps(materialization_meta, indent=2),
        "",
        "cli_args:",
        json.dumps(cli_args, indent=2, default=str),
    ]
    txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "run_notes_json": str(json_path),
        "run_notes_txt": str(txt_path),
    }


def _build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="09 physical-threshold DeepHpx hotspot pretraining + embedding export"
    )
    p.add_argument("--project-root", type=Path, default=DEFAULT_PROJECT_ROOT)
    p.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    p.add_argument("--sim-dir", type=Path, default=DEFAULT_SIM_DIR)
    p.add_argument("--outdir", type=Path, default=None)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--source-count-threshold", type=_nonnegative_float, default=None)

    p.add_argument("--batch-size", type=_positive_int, default=8)
    p.add_argument("--num-workers", type=_nonnegative_int, default=4)
    p.add_argument("--epochs", type=_positive_int, default=20)
    p.add_argument("--early-stopping-patience", type=_positive_int, default=6)
    p.add_argument("--lr-scheduler-patience", type=_positive_int, default=3)
    p.add_argument("--learning-rate", type=_positive_float, default=4e-4)
    p.add_argument("--weight-decay", type=_positive_float, default=1e-4)
    p.add_argument("--seed", type=int, default=4698)
    p.add_argument("--run-label", type=str, default=None)
    p.add_argument("--run-notes", type=str, default=None)
    p.add_argument("--dilate-steps", type=_nonnegative_int, default=0)
    p.add_argument("--cache-dir", type=Path, default=None)

    p.add_argument("--amp", dest="amp", action="store_true")
    p.add_argument("--no-amp", dest="amp", action="store_false")
    p.set_defaults(amp=True)

    return p


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = _build_argparser().parse_args(argv)

    project_root = args.project_root.expanduser().resolve()
    data_root = args.data_root.expanduser().resolve()
    sim_dir = args.sim_dir.expanduser().resolve()
    if not sim_dir.exists():
        raise FileNotFoundError(f"Missing sim_dir: {sim_dir}")

    maps_path = _resolve_maps_path(sim_dir)
    truth_path = sim_dir / "truth_hotspot_sparse.npz"
    theta_path = sim_dir / "theta.csv"
    layout_preflight = _preflight_explicit_truth_inputs(
        sim_dir=sim_dir,
        maps_path=maps_path,
        truth_path=truth_path,
        theta_path=theta_path,
    )

    materialization_meta = _load_materialization_meta(sim_dir)
    source_count_threshold = (
        float(args.source_count_threshold)
        if args.source_count_threshold is not None
        else (
            float(materialization_meta["min_source_expected_counts"])
            if materialization_meta is not None
            else None
        )
    )
    threshold_tag = (
        _format_threshold_tag(source_count_threshold)
        if source_count_threshold is not None
        else "muunknown"
    )
    run_label = (
        str(args.run_label)
        if args.run_label is not None
        else f"09A_source_threshold_{threshold_tag}"
    )
    outdir = (
        args.outdir.expanduser().resolve()
        if args.outdir is not None
        else data_root / "Sims" / f"{sim_dir.name}_embedding_pretrain_nside128_{run_label}"
    )
    outdir.mkdir(parents=True, exist_ok=True)

    _append_project_src(project_root)
    import pretrain_deephpx_embedding as pde
    from pretrain_deephpx_embedding import EmbeddingArchitecture, PretrainConfig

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
        truth_top_k=None,
        truth_min_expected_counts=None,
        truth_threshold_target_mean_hotspots=None,
        dilate_steps=int(args.dilate_steps),
        loss_mode="focal_dice",
        focal_gamma=2.0,
        focal_alpha=0.25,
        dice_weight=0.2,
        cache_dir=(None if args.cache_dir is None else str(args.cache_dir.expanduser().resolve())),
    )

    run_notes = (
        str(args.run_notes)
        if args.run_notes is not None
        else (
            "09 physical-threshold run. Train the hotspot U-Net on thresholded sparse truth "
            "materialized from the per-source expected-count catalog, with no top-k truncation, "
            "no auto-calibration, and no dilation."
            + (
                f" Fixed threshold: source expected counts >= {source_count_threshold:.6g}."
                if source_count_threshold is not None
                else ""
            )
        )
    )

    print("09 physical-threshold architecture:")
    print(json.dumps(asdict(arch), indent=2))
    print("09 physical-threshold training config:")
    print(json.dumps(asdict(cfg), indent=2))
    if materialization_meta is not None:
        print("09 truth materialization meta:")
        print(json.dumps(materialization_meta, indent=2))

    rep = pde.pretrain_deephpx_embedding(
        maps_counts_path=maps_path,
        theta_csv_path=theta_path,
        truth_sparse_path=truth_path,
        outdir=outdir,
        arch=arch,
        cfg=cfg,
        device=str(args.device),
        project_root=str(project_root),
        deephpx_src_override=str(deephpx_src),
    )
    artifacts = rep["artifacts"]

    history_plot_path = outdir / "09_pretrain_history_diagnostics.png"
    pde.plot_training_diagnostics(artifacts.history_csv, outpath=history_plot_path, show=False)

    cli_args = vars(args).copy()
    for key, value in list(cli_args.items()):
        if isinstance(value, Path):
            cli_args[key] = str(value)

    run_note_paths = _write_run_notes(
        outdir=outdir,
        run_label=run_label,
        run_notes=run_notes,
        project_root=project_root,
        sim_dir=sim_dir,
        maps_path=maps_path,
        truth_path=truth_path,
        layout_preflight=layout_preflight,
        deephpx_src=deephpx_src,
        arch=asdict(arch),
        cfg=asdict(cfg),
        cli_args=cli_args,
        materialization_meta=materialization_meta,
    )

    summary = {
        "run_label": run_label,
        "outdir": str(outdir),
        "sim_dir": str(sim_dir),
        "maps_path": str(maps_path),
        "truth_path": str(truth_path),
        "layout_preflight": layout_preflight,
        "source_count_threshold": source_count_threshold,
        "checkpoint_unet": str(artifacts.full_checkpoint),
        "checkpoint_embedding": str(artifacts.embedding_checkpoint),
        "history_csv": str(artifacts.history_csv),
        "metrics_json": str(artifacts.metrics_json),
        "diagnostic_png": str(history_plot_path),
        **run_note_paths,
    }
    print("09 run artifacts:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
