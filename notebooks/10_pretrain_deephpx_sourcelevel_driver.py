#!/usr/bin/env python3
"""Bridges-friendly driver: 09-style pretraining plus 10-style source-level validation."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

_DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_SRC = _DEFAULT_PROJECT_ROOT / "src"
if _DEFAULT_SRC.exists():
    _DEFAULT_SRC_STR = str(_DEFAULT_SRC.resolve())
    if _DEFAULT_SRC_STR not in sys.path:
        sys.path.insert(0, _DEFAULT_SRC_STR)

from hotspot_sourcelevel_metrics import ValidationConfig, evaluate_detector_sourcelevel


DEFAULT_PROJECT_ROOT = _DEFAULT_PROJECT_ROOT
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
    raise FileNotFoundError(f"Could not find maps_counts.zarr or maps_counts.npy in {sim_dir}")


def _find_truth_source_catalog(sim_dir: Path) -> Path:
    for name in ("truth_source_catalog.npz", "source_truth_catalog.npz"):
        path = sim_dir / name
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Missing truth_source_catalog.npz in {sim_dir}. "
        "Source-level validation requires a per-source truth catalog."
    )


def _load_json_if_exists(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _format_threshold_tag(value: float) -> str:
    text = format(float(value), ".6g")
    text = text.replace("-", "m").replace(".", "p").replace("+", "")
    return f"mu{text}"


def _parse_float_list(text: Optional[str]) -> Optional[tuple[float, ...]]:
    if text is None:
        return None
    s = str(text).strip()
    if s == "":
        return None
    return tuple(float(v.strip()) for v in s.split(",") if v.strip())


def _build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="10 workflow: DeepHpx hotspot pretraining followed by source-level validation"
    )
    p.add_argument("--project-root", type=Path, default=DEFAULT_PROJECT_ROOT)
    p.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    p.add_argument("--sim-dir", type=Path, default=DEFAULT_SIM_DIR)
    p.add_argument("--outdir", type=Path, default=None)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--source-count-threshold", type=_nonnegative_float, default=None)

    # Training knobs (mirrors 09 driver)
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

    # Validation knobs
    p.add_argument("--val-max-maps", type=_positive_int, default=512)
    p.add_argument("--test-max-maps", type=_positive_int, default=1024)
    p.add_argument("--subset-seed", type=int, default=8192)
    p.add_argument("--score-thresholds", type=str, default=None)
    p.add_argument("--source-count-cuts", type=str, default="1,3,10")
    p.add_argument("--candidate-mode", type=str, default="component_peak")
    p.add_argument("--matching-mode", type=str, default="neighbor")
    p.add_argument("--neighbor-hops", type=_nonnegative_int, default=1)
    p.add_argument("--angular-radius-deg", type=float, default=None)
    p.add_argument("--background-exclusion-hops", type=_nonnegative_int, default=1)
    p.add_argument("--primary-metric", type=str, default="source_f1")
    p.add_argument("--paperlike-fpr-target", type=float, default=1e-4)
    p.add_argument("--threshold-selection-rule", type=str, default="primary_metric")
    p.add_argument("--write-candidate-catalog", action="store_true", default=False)
    return p


def _write_run_notes(
    *,
    outdir: Path,
    run_label: str,
    run_notes: str,
    project_root: Path,
    sim_dir: Path,
    maps_path: Path,
    truth_sparse_path: Path,
    truth_source_catalog_path: Path,
    deephpx_src: Path,
    train_arch: dict[str, Any],
    train_cfg: dict[str, Any],
    val_cfg: dict[str, Any],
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
        "truth_sparse_path": str(truth_sparse_path),
        "truth_source_catalog_path": str(truth_source_catalog_path),
        "outdir": str(outdir),
        "deephpx_src": str(deephpx_src),
        "training_architecture": train_arch,
        "training_config": train_cfg,
        "validation_config": val_cfg,
        "cli_args": cli_args,
        "truth_materialization_meta": materialization_meta,
    }
    json_path = outdir / "run_notes.json"
    txt_path = outdir / "run_notes.txt"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    txt_lines = [
        f"run_label: {run_label}",
        f"created_utc: {payload['created_utc']}",
        "",
        "notes:",
        str(run_notes),
        "",
        "training_config:",
        json.dumps(train_cfg, indent=2),
        "",
        "validation_config:",
        json.dumps(val_cfg, indent=2),
    ]
    txt_path.write_text("\n".join(txt_lines) + "\n", encoding="utf-8")
    return {"run_notes_json": str(json_path), "run_notes_txt": str(txt_path)}


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = _build_argparser().parse_args(argv)

    project_root = args.project_root.expanduser().resolve()
    data_root = args.data_root.expanduser().resolve()
    sim_dir = args.sim_dir.expanduser().resolve()
    if not sim_dir.exists():
        raise FileNotFoundError(f"Missing sim_dir: {sim_dir}")

    maps_path = _resolve_maps_path(sim_dir)
    truth_sparse_path = sim_dir / "truth_hotspot_sparse.npz"
    truth_source_catalog_path = _find_truth_source_catalog(sim_dir)
    theta_path = sim_dir / "theta.csv"
    if not truth_sparse_path.exists():
        raise FileNotFoundError(f"Missing truth_hotspot_sparse.npz in {sim_dir}")
    if not theta_path.exists():
        raise FileNotFoundError(f"Missing theta.csv in {sim_dir}")

    materialization_meta = _load_json_if_exists(sim_dir / "source_threshold_truth_meta.json")
    source_count_threshold = (
        float(args.source_count_threshold)
        if args.source_count_threshold is not None
        else (
            float(materialization_meta["min_source_expected_counts"])
            if materialization_meta is not None and "min_source_expected_counts" in materialization_meta
            else 1.0
        )
    )
    threshold_tag = _format_threshold_tag(source_count_threshold)
    run_label = (
        str(args.run_label)
        if args.run_label is not None
        else f"10A_source_threshold_{threshold_tag}"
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

    train_cfg = PretrainConfig(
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

    score_thresholds = _parse_float_list(args.score_thresholds)
    source_count_cuts = _parse_float_list(args.source_count_cuts)
    if source_count_cuts is None:
        source_count_cuts = (1.0, 3.0, 10.0)

    val_cfg = ValidationConfig(
        split="val",
        max_maps=int(args.val_max_maps),
        subset_seed=int(args.subset_seed),
        score_thresholds=(None if score_thresholds is None else tuple(score_thresholds)),
        source_count_cuts=tuple(float(v) for v in source_count_cuts),
        primary_truth_min_expected_counts=float(source_count_threshold),
        candidate_mode=str(args.candidate_mode),
        matching_mode=str(args.matching_mode),
        neighbor_hops=int(args.neighbor_hops),
        angular_radius_deg=(None if args.angular_radius_deg is None else float(args.angular_radius_deg)),
        background_exclusion_hops=int(args.background_exclusion_hops),
        batch_size=int(args.batch_size),
        num_workers=int(args.num_workers),
        primary_metric=str(args.primary_metric),
        paperlike_fpr_target=(None if args.paperlike_fpr_target is None else float(args.paperlike_fpr_target)),
        write_candidate_catalog=bool(args.write_candidate_catalog),
    )

    run_notes = (
        str(args.run_notes)
        if args.run_notes is not None
        else (
            "10 workflow: train the hotspot U-Net on thresholded sparse truth, then choose an "
            "operating threshold using source-level validation on the validation split and report "
            "source-level metrics on the held-out test split. "
            f"Training truth threshold: source expected counts >= {source_count_threshold:.6g}."
        )
    )

    print("10 training architecture:")
    print(json.dumps(asdict(arch), indent=2))
    print("10 training config:")
    print(json.dumps(asdict(train_cfg), indent=2))
    print("10 validation config (val sweep):")
    print(json.dumps(asdict(val_cfg), indent=2))

    rep = pde.pretrain_deephpx_embedding(
        maps_counts_path=maps_path,
        theta_csv_path=theta_path,
        truth_sparse_path=truth_sparse_path,
        outdir=outdir,
        arch=arch,
        cfg=train_cfg,
        device=str(args.device),
        project_root=str(project_root),
        deephpx_src_override=str(deephpx_src),
    )
    artifacts = rep["artifacts"]

    history_plot_path = outdir / "10_pretrain_history_diagnostics.png"
    pde.plot_training_diagnostics(artifacts.history_csv, outpath=history_plot_path, show=False)

    val_outdir = outdir / "sourcelevel_validation" / "val"
    val_summary = evaluate_detector_sourcelevel(
        checkpoint_path=artifacts.full_checkpoint,
        sim_dir=sim_dir,
        outdir=val_outdir,
        cfg=val_cfg,
        device=str(args.device),
        project_root=str(project_root),
        deephpx_src_override=str(deephpx_src),
    )

    if str(args.threshold_selection_rule) == "low_fpr" and val_summary.get("best_by_low_fpr_rule") is not None:
        selected = val_summary["best_by_low_fpr_rule"]
    else:
        selected = val_summary["best_by_primary_metric"]
    selected_threshold = float(selected["threshold"])

    test_cfg = ValidationConfig(
        split="test",
        max_maps=int(args.test_max_maps),
        subset_seed=int(args.subset_seed) + 1,
        score_thresholds=(selected_threshold,),
        source_count_cuts=tuple(float(v) for v in source_count_cuts),
        primary_truth_min_expected_counts=float(source_count_threshold),
        candidate_mode=str(args.candidate_mode),
        matching_mode=str(args.matching_mode),
        neighbor_hops=int(args.neighbor_hops),
        angular_radius_deg=(None if args.angular_radius_deg is None else float(args.angular_radius_deg)),
        background_exclusion_hops=int(args.background_exclusion_hops),
        batch_size=int(args.batch_size),
        num_workers=int(args.num_workers),
        primary_metric=str(args.primary_metric),
        paperlike_fpr_target=(None if args.paperlike_fpr_target is None else float(args.paperlike_fpr_target)),
        write_candidate_catalog=bool(args.write_candidate_catalog),
    )
    test_outdir = outdir / "sourcelevel_validation" / "test"
    test_summary = evaluate_detector_sourcelevel(
        checkpoint_path=artifacts.full_checkpoint,
        sim_dir=sim_dir,
        outdir=test_outdir,
        cfg=test_cfg,
        device=str(args.device),
        project_root=str(project_root),
        deephpx_src_override=str(deephpx_src),
    )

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
        truth_sparse_path=truth_sparse_path,
        truth_source_catalog_path=truth_source_catalog_path,
        deephpx_src=deephpx_src,
        train_arch=asdict(arch),
        train_cfg=asdict(train_cfg),
        val_cfg=asdict(val_cfg),
        cli_args=cli_args,
        materialization_meta=materialization_meta,
    )

    summary = {
        "run_label": run_label,
        "outdir": str(outdir),
        "sim_dir": str(sim_dir),
        "checkpoint_unet": str(artifacts.full_checkpoint),
        "checkpoint_embedding": str(artifacts.embedding_checkpoint),
        "history_csv": str(artifacts.history_csv),
        "metrics_json": str(artifacts.metrics_json),
        "diagnostic_png": str(history_plot_path),
        "selected_threshold": float(selected_threshold),
        "threshold_selection_rule": str(args.threshold_selection_rule),
        "selected_validation_row": selected,
        "validation_summary_json": str(val_summary.get("summary_json", Path(val_summary["threshold_sweep_csv"]).with_name(f"10_source_level_summary_val.json"))),
        "test_summary_json": str(test_summary.get("summary_json", Path(test_summary["threshold_sweep_csv"]).with_name(f"10_source_level_summary_test.json"))),
        "validation_summary": val_summary,
        "test_summary": test_summary,
        **run_note_paths,
    }
    summary_path = outdir / "10_run_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("10 run artifacts:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
