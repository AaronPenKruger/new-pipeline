#!/usr/bin/env python3
"""Batch-friendly validation diagnostics for Bridges DeepHpx pretraining runs.

This script converts the local analysis notebook into a reusable CLI workflow
that can run directly on Bridges against the training artifacts and the
simulation bank already stored on the cluster.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Optional

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = Path("/ocean/projects/phy260012p/omacias/Data_for_IceCube_Population_Project")
DEFAULT_RESULTS_DIR = (
    DEFAULT_DATA_ROOT
    / "Sims"
    / "Capel_wide_200k_embedding_pretrain_nside128_paperfaithful_recalltuned"
)
DEFAULT_SIM_DIR = DEFAULT_DATA_ROOT / "Sims" / "Capel_wide_200k"


def _parse_optional_int(value: str) -> Optional[int]:
    raw = str(value).strip().lower()
    if raw in {"none", "all", "full"}:
        return None
    ivalue = int(raw)
    if ivalue <= 0:
        raise argparse.ArgumentTypeError("value must be > 0 or one of: none, all, full")
    return ivalue


def _positive_int(value: str) -> int:
    ivalue = int(value)
    if ivalue <= 0:
        raise argparse.ArgumentTypeError("value must be > 0")
    return ivalue


def _parse_optional_float(value: str) -> Optional[float]:
    raw = str(value).strip().lower()
    if raw in {"none", "auto", "default"}:
        return None
    fvalue = float(raw)
    if fvalue < 0.0:
        raise argparse.ArgumentTypeError("value must be >= 0 or one of: none, auto, default")
    return fvalue


def _build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run artifact checks and full validation diagnostics for a DeepHpx pretraining run."
    )
    p.add_argument("--project-root", type=Path, default=DEFAULT_PROJECT_ROOT)
    p.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    p.add_argument("--sim-dir", type=Path, default=DEFAULT_SIM_DIR)
    p.add_argument("--analysis-dir", type=Path, default=None)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--n-val-eval", type=_parse_optional_int, default=None)
    p.add_argument("--eval-batch-size", type=_positive_int, default=4)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--progress-every", type=_positive_int, default=50)
    p.add_argument("--threshold-min", type=float, default=0.05)
    p.add_argument("--threshold-max", type=float, default=0.95)
    p.add_argument("--threshold-steps", type=_positive_int, default=37)
    p.add_argument("--source-min-separation-deg", type=_parse_optional_float, default=None)
    p.add_argument("--source-match-radius-deg", type=_parse_optional_float, default=None)
    return p


def load_history_csv(path: Path) -> list[dict[str, float]]:
    lines = path.read_text().strip().splitlines()
    if len(lines) < 2:
        return []
    header = [h.strip() for h in lines[0].split(",")]
    rows: list[dict[str, float]] = []
    for line in lines[1:]:
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",")]
        row: dict[str, float] = {}
        for key, value in zip(header, parts):
            try:
                row[key] = float(value)
            except Exception:
                row[key] = float("nan")
        rows.append(row)
    return rows


def infer_nside(npix: int) -> int:
    return int(round(math.sqrt(int(npix) / 12.0)))


def _best_row(history_rows: list[dict[str, float]], key: str, mode: str = "min") -> dict[str, float]:
    if mode == "min":
        return min(history_rows, key=lambda row: float(row.get(key, np.inf)))
    return max(history_rows, key=lambda row: float(row.get(key, -np.inf)))


def assess_training(
    history_rows: list[dict[str, float]],
    metrics_dict: dict[str, Any],
    cfg_dict: dict[str, Any],
) -> dict[str, Any]:
    if not history_rows:
        raise ValueError("history.csv is empty")

    final = history_rows[-1]
    final_epoch = int(final.get("epoch", len(history_rows)))
    best_epoch = int(metrics_dict.get("best_epoch", final_epoch))
    best_val_loss = float(metrics_dict.get("best_val_loss", np.nan))

    best_loss_row = _best_row(history_rows, "val_loss", mode="min")
    best_f1_row = _best_row(history_rows, "val_f1", mode="max")
    best_row = min(history_rows, key=lambda row: abs(int(row.get("epoch", 0)) - best_epoch))

    max_epochs = int(cfg_dict["max_epochs"]) if cfg_dict and "max_epochs" in cfg_dict else None
    patience = (
        int(cfg_dict["early_stopping_patience"])
        if cfg_dict and "early_stopping_patience" in cfg_dict
        else None
    )
    hit_budget = bool(max_epochs is not None and final_epoch >= max_epochs)
    likely_early_stop = bool(max_epochs is not None and final_epoch < max_epochs)
    best_near_end = bool((final_epoch - best_epoch) <= 2)

    gap_best = float(best_row.get("val_loss", np.nan) - best_row.get("train_loss", np.nan))
    gap_final = float(final.get("val_loss", np.nan) - final.get("train_loss", np.nan))
    gap_ratio = gap_best / max(float(best_row.get("train_loss", np.nan)), 1e-12) if np.isfinite(gap_best) else np.nan

    lookback = min(4, len(history_rows))
    window = history_rows[-lookback:]
    if len(window) > 1:
        window_start = float(window[0].get("val_loss", np.nan))
        window_end = float(window[-1].get("val_loss", np.nan))
        window_improvement = window_start - window_end
    else:
        window_improvement = float("nan")
    rel_window_improvement = (
        window_improvement / max(abs(best_val_loss), 1e-12) if np.isfinite(best_val_loss) else np.nan
    )
    plateaued = bool((not np.isfinite(rel_window_improvement)) or abs(rel_window_improvement) < 0.01)

    initial_lr = float(history_rows[0].get("lr", np.nan))
    final_lr = float(final.get("lr", np.nan))

    suggest_more_epochs = bool(hit_budget and best_near_end and not plateaued)
    suggest_regularization = bool(np.isfinite(gap_ratio) and gap_ratio > 0.20)

    return {
        "best_epoch": best_epoch,
        "final_epoch": final_epoch,
        "max_epochs": max_epochs,
        "patience": patience,
        "best_val_loss": best_val_loss,
        "best_val_f1": float(best_f1_row.get("val_f1", np.nan)),
        "best_val_iou": float(_best_row(history_rows, "val_iou", mode="max").get("val_iou", np.nan)),
        "final_train_loss": float(final.get("train_loss", np.nan)),
        "final_val_loss": float(final.get("val_loss", np.nan)),
        "final_val_f1": float(final.get("val_f1", np.nan)),
        "final_val_iou": float(final.get("val_iou", np.nan)),
        "hit_budget": hit_budget,
        "likely_early_stop": likely_early_stop,
        "best_near_end": best_near_end,
        "val_loss_window_improvement": window_improvement,
        "rel_val_loss_window_improvement": rel_window_improvement,
        "gap_best": gap_best,
        "gap_final": gap_final,
        "gap_ratio": gap_ratio,
        "initial_lr": initial_lr,
        "final_lr": final_lr,
        "suggest_more_epochs": suggest_more_epochs,
        "suggest_regularization": suggest_regularization,
        "amp_enabled": bool(metrics_dict.get("amp_enabled", False)),
        "device": metrics_dict.get("device", "unknown"),
        "train_seconds": float(metrics_dict.get("train_seconds", np.nan)),
        "pos_weight": metrics_dict.get("pos_weight", None),
        "best_loss_epoch_from_history": int(best_loss_row.get("epoch", best_epoch)),
        "best_f1_epoch_from_history": int(best_f1_row.get("epoch", best_epoch)),
    }


def build_working_decision(
    assessment_dict: dict[str, Any],
    full_diag_dict: Optional[dict[str, Any]],
) -> list[str]:
    lines: list[str] = []

    if assessment_dict["suggest_more_epochs"]:
        lines.append("Training budget: extend `max_epochs` modestly before touching the architecture.")
    elif assessment_dict["likely_early_stop"]:
        lines.append("Training budget: validation already plateaued enough to trip early stopping, so more epochs alone are probably low-return.")
    else:
        lines.append("Training budget: the history is borderline, so use the full validation diagnostics to decide whether a longer run is justified.")

    if assessment_dict["suggest_regularization"]:
        lines.append("Optimization view: the train/validation gap suggests regularization or label/objective changes should be tested before a larger model.")
    else:
        lines.append("Optimization view: there is no strong evidence from the loss curves alone that a larger backbone is needed yet.")

    if full_diag_dict is None:
        lines.append("Validation view: only artifact-level checks were run.")
        return lines

    if full_diag_dict["auprc"] >= max(5.0 * full_diag_dict["baseline"], 0.02):
        lines.append("Validation view: pixel-level separation is materially better than the raw class-imbalance baseline.")
    else:
        lines.append("Validation view: pixel-level separation is still only modestly above baseline.")

    source_f1 = full_diag_dict.get("source_best_f1")
    source_precision = full_diag_dict.get("source_best_precision")
    source_recall = full_diag_dict.get("source_best_recall")
    if (
        source_f1 is not None
        and source_precision is not None
        and source_recall is not None
    ):
        lines.append(
            f"Source view: after NMS + one-to-one matching, best source F1 is {source_f1:.3f} "
            f"(precision {source_precision:.3f}, recall {source_recall:.3f})."
        )

    loc_p90 = full_diag_dict.get("source_loc_p90_deg", full_diag_dict.get("loc_p90_deg"))
    count_mae = full_diag_dict.get("source_count_mae", full_diag_dict.get("count_mae"))
    count_bias = full_diag_dict.get("source_count_bias", full_diag_dict.get("count_bias"))
    raw_count_mae = full_diag_dict.get("raw_count_mae")

    if loc_p90 is not None and loc_p90 > 10.0:
        lines.append("Localization view: the 90th-percentile localization error is still broad.")
    elif loc_p90 is not None:
        lines.append("Localization view: the localization tail is reasonably controlled for a first paper-faithful run.")

    if count_mae is not None and count_mae > 1.0:
        lines.append("Multiplicity view: predicted hotspot counts are still fairly noisy.")
    elif count_mae is not None:
        lines.append("Multiplicity view: hotspot-count calibration looks usable for a first pass.")

    if count_bias is not None and abs(count_bias) > 0.5:
        lines.append("Bias view: the detector shows a noticeable count bias, so threshold tuning alone may not be enough.")

    if (
        raw_count_mae is not None
        and count_mae is not None
        and np.isfinite(raw_count_mae)
        and np.isfinite(count_mae)
        and count_mae + 1e-9 < raw_count_mae
    ):
        lines.append(
            "Postprocessing view: merging nearby peaks improves the count error, so part of the earlier multiplicity problem came from peak extraction rather than the probability field alone."
        )

    return lines


def _coerce_example_maps(
    x_example: np.ndarray,
    y_example: np.ndarray,
    p_example: np.ndarray,
    npix: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_arr = np.asarray(x_example, dtype=np.float32)
    y_arr = np.asarray(y_example, dtype=np.float32)
    p_arr = np.asarray(p_example, dtype=np.float32)

    if x_arr.ndim != 2:
        raise ValueError(f"Expected x example to have ndim=2, got shape {x_arr.shape}")

    if x_arr.shape[0] == npix:
        counts_map = np.log1p(x_arr.sum(axis=1))
    elif x_arr.shape[1] == npix:
        counts_map = np.log1p(x_arr.sum(axis=0))
    else:
        raise ValueError(f"Could not identify HEALPix axis in x example with shape {x_arr.shape}")

    truth_map = np.squeeze(y_arr)
    prob_map = np.squeeze(p_arr)

    if truth_map.shape != (npix,):
        raise ValueError(f"Expected truth map shape ({npix},), got {truth_map.shape}")
    if prob_map.shape != (npix,):
        raise ValueError(f"Expected probability map shape ({npix},), got {prob_map.shape}")

    return counts_map, truth_map, prob_map


def _prob_display_max(prob_map: np.ndarray) -> float:
    finite = prob_map[np.isfinite(prob_map)]
    if finite.size == 0:
        return 1.0
    p999 = float(np.percentile(finite, 99.9))
    p99 = float(np.percentile(finite, 99.0))
    vmax = max(p999, p99, float(finite.max()), 1e-6)
    return min(vmax, 1.0)


def _write_csv_rows(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def _write_metric_table(path: Path, rows: list[dict[str, Any]]) -> None:
    _write_csv_rows(path, ["section", "metric", "value"], rows)


def _write_markdown_metric_table(path: Path, rows: list[dict[str, Any]]) -> None:
    lines = [
        "| Section | Metric | Value |",
        "|---|---|---|",
    ]
    for row in rows:
        lines.append(f"| {row['section']} | {row['metric']} | {row['value']} |")
    path.write_text("\n".join(lines) + "\n")


def _jsonable(value: Any) -> Any:
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    return value


def _save_training_plot(
    history: list[dict[str, float]],
    assessment: dict[str, Any],
    outpath: Path,
) -> None:
    epochs = np.array([int(row.get("epoch", i + 1)) for i, row in enumerate(history)], dtype=np.int64)
    train_loss = np.array([float(row.get("train_loss", np.nan)) for row in history], dtype=np.float64)
    val_loss = np.array([float(row.get("val_loss", np.nan)) for row in history], dtype=np.float64)
    val_precision = np.array([float(row.get("val_precision", np.nan)) for row in history], dtype=np.float64)
    val_recall = np.array([float(row.get("val_recall", np.nan)) for row in history], dtype=np.float64)
    val_f1 = np.array([float(row.get("val_f1", np.nan)) for row in history], dtype=np.float64)
    val_iou = np.array([float(row.get("val_iou", np.nan)) for row in history], dtype=np.float64)
    lr = np.array([float(row.get("lr", np.nan)) for row in history], dtype=np.float64)
    epoch_seconds = np.array([float(row.get("epoch_seconds", np.nan)) for row in history], dtype=np.float64)
    elapsed_hours = np.array([float(row.get("elapsed_seconds", np.nan)) / 3600.0 for row in history], dtype=np.float64)

    fig, ax = plt.subplots(2, 2, figsize=(14, 9))

    ax[0, 0].plot(epochs, train_loss, color="tab:blue", linewidth=2.4, label="train_loss")
    ax[0, 0].plot(epochs, val_loss, color="tab:orange", linewidth=2.2, label="val_loss")
    ax[0, 0].axvline(
        assessment["best_epoch"],
        color="black",
        linestyle="--",
        linewidth=1.2,
        label=f"best epoch {assessment['best_epoch']}",
    )
    ax[0, 0].set_title("Training vs Validation Loss")
    ax[0, 0].set_xlabel("Epoch")
    ax[0, 0].set_ylabel("Loss")
    ax[0, 0].grid(True, alpha=0.3)
    ax[0, 0].legend(loc="best")

    ax[0, 1].plot(epochs, val_precision, color="tab:green", linewidth=1.8, label="val_precision")
    ax[0, 1].plot(epochs, val_recall, color="tab:red", linewidth=1.8, label="val_recall")
    ax[0, 1].plot(epochs, val_f1, color="tab:purple", linewidth=2.6, label="val_f1")
    ax[0, 1].plot(epochs, val_iou, color="tab:brown", linewidth=2.0, label="val_iou")
    ax[0, 1].axvline(assessment["best_epoch"], color="black", linestyle="--", linewidth=1.2)
    ax[0, 1].set_title("Validation Pixel Metrics @ Fixed Threshold")
    ax[0, 1].set_xlabel("Epoch")
    ax[0, 1].set_ylabel("Metric value")
    ax[0, 1].grid(True, alpha=0.3)
    ax[0, 1].legend(loc="best")

    ax[1, 0].plot(epochs, lr, color="tab:cyan", linewidth=2.4)
    ax[1, 0].axvline(assessment["best_epoch"], color="black", linestyle="--", linewidth=1.2)
    ax[1, 0].set_title("Learning Rate Schedule (ReduceLROnPlateau)")
    ax[1, 0].set_xlabel("Epoch")
    ax[1, 0].set_ylabel("Learning rate")
    ax[1, 0].set_yscale("log")
    ax[1, 0].grid(True, alpha=0.3)

    ax[1, 1].plot(epochs, epoch_seconds / 60.0, color="tab:olive", linewidth=2.0, label="epoch minutes")
    ax[1, 1].plot(epochs, elapsed_hours, color="tab:gray", linewidth=2.4, label="elapsed hours")
    ax[1, 1].axvline(assessment["best_epoch"], color="black", linestyle="--", linewidth=1.2)
    ax[1, 1].set_title("Runtime Diagnostics")
    ax[1, 1].set_xlabel("Epoch")
    ax[1, 1].set_ylabel("Minutes / Hours")
    ax[1, 1].grid(True, alpha=0.3)
    ax[1, 1].legend(loc="best")

    fig.suptitle(
        f"Pretraining History Summary (best epoch={assessment['best_epoch']}, final epoch={assessment['final_epoch']})",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(outpath, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _save_prediction_examples(pred_examples: Any, analysis_dir: Path) -> Optional[Path]:
    x = np.asarray(pred_examples["x"])
    y = np.asarray(pred_examples["y"])
    p = np.asarray(pred_examples["p"])
    idx = np.asarray(pred_examples["idx"])

    n_examples = min(4, p.shape[0])
    npix = int(np.squeeze(p[0]).shape[0])

    try:
        import healpy as hp

        fig = plt.figure(figsize=(14, 3.8 * n_examples))
        for j in range(n_examples):
            counts_map, truth_map, prob_map = _coerce_example_maps(x[j], y[j], p[j], npix=npix)
            prob_vmax = _prob_display_max(prob_map)

            hp.mollview(
                counts_map,
                nest=True,
                fig=fig.number,
                sub=(n_examples, 3, 3 * j + 1),
                hold=True,
                title=f"val idx {int(idx[j])}: log1p total counts",
                cbar=False,
            )
            hp.mollview(
                truth_map,
                nest=True,
                fig=fig.number,
                sub=(n_examples, 3, 3 * j + 2),
                hold=True,
                title="truth hotspot mask",
                min=0.0,
                max=1.0,
                cbar=False,
            )
            hp.mollview(
                prob_map,
                nest=True,
                fig=fig.number,
                sub=(n_examples, 3, 3 * j + 3),
                hold=True,
                title=f"predicted hotspot probability\nmax={prob_map.max():.2e}",
                min=0.0,
                max=prob_vmax,
                cbar=False,
            )

        outpath = analysis_dir / "07_prediction_examples.png"
        fig.savefig(outpath, dpi=180, bbox_inches="tight")
        plt.close(fig)
        return outpath
    except Exception:
        fig, ax = plt.subplots(n_examples, 3, figsize=(14, 3 * n_examples), squeeze=False)
        for j in range(n_examples):
            counts_map, truth_map, prob_map = _coerce_example_maps(x[j], y[j], p[j], npix=npix)
            truth_map = truth_map.astype(bool)

            ax[j, 0].plot(np.sort(counts_map)[::-1], color="tab:blue")
            ax[j, 0].set_title(f"val idx {int(idx[j])}: sorted log1p counts")
            ax[j, 0].set_xlabel("pixel rank")
            ax[j, 0].set_ylabel("log1p counts")

            ax[j, 1].hist(prob_map[~truth_map], bins=40, alpha=0.7, label="background", color="tab:gray")
            if truth_map.any():
                ax[j, 1].hist(prob_map[truth_map], bins=40, alpha=0.7, label="truth-positive", color="tab:orange")
            ax[j, 1].set_title("Probability separation")
            ax[j, 1].set_xlabel("predicted probability")
            ax[j, 1].legend(loc="best")

            ax[j, 2].plot(np.sort(prob_map)[::-1], color="tab:red")
            ax[j, 2].set_title(f"truth positives = {int(truth_map.sum())}")
            ax[j, 2].set_xlabel("pixel rank")
            ax[j, 2].set_ylabel("predicted probability")

        fig.tight_layout()
        outpath = analysis_dir / "07_prediction_examples_fallback.png"
        fig.savefig(outpath, dpi=180, bbox_inches="tight")
        plt.close(fig)
        return outpath


def _format_run_assessment(
    assessment: dict[str, Any],
    arch: dict[str, Any],
    cfg: dict[str, Any],
) -> str:
    selected_arch = {
        key: arch.get(key)
        for key in [
            "cheb_K",
            "first_hidden",
            "max_hidden",
            "pool",
            "norm",
            "embedding_dim",
            "embedding_mlp_hidden",
        ]
        if arch
    }

    selected_cfg = {
        key: cfg.get(key)
        for key in [
            "batch_size",
            "learning_rate",
            "weight_decay",
            "max_epochs",
            "early_stopping_patience",
            "lr_scheduler_patience",
            "label_mode",
            "truth_top_k",
            "dilate_steps",
            "amp",
        ]
        if cfg
    }

    recommendation_lines: list[str] = []
    if assessment["suggest_more_epochs"]:
        recommendation_lines.append(
            "Training was still improving at the epoch budget. A modest epoch increase is worth testing before changing the architecture."
        )
    elif assessment["likely_early_stop"]:
        recommendation_lines.append(
            "The run stopped before the budget, which usually means validation loss plateaued long enough to trigger early stopping. More epochs alone are unlikely to buy much."
        )
    else:
        recommendation_lines.append(
            "The run is in a gray zone. Use the plots and the full validation diagnostics before extending training."
        )

    if assessment["suggest_regularization"]:
        recommendation_lines.append(
            "There is a noticeable train/validation gap near the best epoch. Prefer regularization or label/objective changes before making the network wider."
        )
    else:
        recommendation_lines.append(
            "The saved history does not show a strong train/validation gap, so architecture changes are not yet clearly justified from the loss curves alone."
        )

    if (
        np.isfinite(assessment["initial_lr"])
        and np.isfinite(assessment["final_lr"])
        and assessment["final_lr"] < assessment["initial_lr"]
    ):
        recommendation_lines.append(
            "The LR scheduler stepped down during training, so the run had some room to settle late in training."
        )

    report_lines = [
        f"Best epoch: {assessment['best_epoch']}",
        f"Final epoch: {assessment['final_epoch']}",
        f"Best val_loss: {assessment['best_val_loss']:.6g}",
        f"Best val_f1: {assessment['best_val_f1']:.4f}",
        f"Best val_iou: {assessment['best_val_iou']:.4f}",
        f"Final val_loss: {assessment['final_val_loss']:.6g}",
        f"Final val_f1: {assessment['final_val_f1']:.4f}",
        f"AMP enabled in run: {assessment['amp_enabled']}",
        f"Training time [hours]: {assessment['train_seconds'] / 3600.0:.2f}",
    ]
    if selected_arch:
        report_lines.append(f"Architecture: {selected_arch}")
    if selected_cfg:
        report_lines.append(f"Training config: {selected_cfg}")
    report_lines.extend(recommendation_lines)
    return "\n".join(report_lines)


def _collect_metric_rows(
    *,
    assessment: dict[str, Any],
    full_diag_summary: dict[str, Any],
    arch: dict[str, Any],
    cfg: dict[str, Any],
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    def add(section: str, metric: str, value: Any) -> None:
        rows.append({"section": section, "metric": metric, "value": _jsonable(value)})

    for key in [
        "best_epoch",
        "final_epoch",
        "best_val_loss",
        "best_val_f1",
        "best_val_iou",
        "final_train_loss",
        "final_val_loss",
        "final_val_f1",
        "final_val_iou",
        "initial_lr",
        "final_lr",
        "amp_enabled",
        "train_seconds",
    ]:
        add("training_assessment", key, assessment.get(key))

    for key in [
        "n_eval_maps",
        "nside",
        "pixel_size_deg",
        "baseline",
        "best_threshold",
        "best_precision",
        "best_recall",
        "best_f1",
        "best_iou",
        "auprc",
        "raw_count_mae",
        "raw_count_bias",
        "raw_loc_median_deg",
        "raw_loc_p90_deg",
        "source_min_separation_deg",
        "source_match_radius_deg",
        "source_best_threshold",
        "source_best_precision",
        "source_best_recall",
        "source_best_f1",
        "source_count_mae",
        "source_count_bias",
        "source_loc_median_deg",
        "source_loc_p90_deg",
        "count_mae",
        "count_bias",
        "loc_median_deg",
        "loc_p90_deg",
    ]:
        add("full_validation", key, full_diag_summary.get(key))

    for key in ["cheb_K", "first_hidden", "max_hidden", "pool", "norm", "embedding_dim"]:
        if key in arch:
            add("architecture", key, arch.get(key))

    for key in [
        "batch_size",
        "learning_rate",
        "weight_decay",
        "max_epochs",
        "early_stopping_patience",
        "lr_scheduler_patience",
        "label_mode",
        "truth_top_k",
        "dilate_steps",
        "amp",
    ]:
        if key in cfg:
            add("train_config", key, cfg.get(key))

    add("run_args", "device", args.device)
    add("run_args", "n_val_eval", args.n_val_eval)
    add("run_args", "eval_batch_size", args.eval_batch_size)
    add("run_args", "num_workers", args.num_workers)
    add("run_args", "progress_every", args.progress_every)
    add("run_args", "threshold_min", args.threshold_min)
    add("run_args", "threshold_max", args.threshold_max)
    add("run_args", "threshold_steps", args.threshold_steps)
    add("run_args", "source_min_separation_deg", args.source_min_separation_deg)
    add("run_args", "source_match_radius_deg", args.source_match_radius_deg)
    return rows


def _write_artifact_inventory(path: Path, artifacts: dict[str, Any]) -> None:
    rows = [{"artifact": key, "path": str(value)} for key, value in artifacts.items()]
    _write_csv_rows(path, ["artifact", "path"], rows)


def _load_pretrained_unet(
    checkpoint_path: Path,
    *,
    project_root: Path,
    deephpx_src: Path,
    device: str,
):
    import torch

    if device == "auto":
        device_t = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device_t = torch.device(device)

    import pretrain_deephpx_embedding as pde

    pde._require_deephpx(project_root=project_root, deephpx_src_override=deephpx_src)

    bundle = torch.load(checkpoint_path, map_location=device_t)
    arch_obj = pde.EmbeddingArchitecture(**bundle["arch"])
    nsides = list(bundle["nsides"])
    channels_per_res = list(bundle["channels_per_res"])
    in_channels = int(bundle["in_channels"])
    cache_dir = checkpoint_path.parent / "cache"

    laplacians = pde._build_or_load_scaled_laplacians(
        nsides=nsides,
        arch=arch_obj,
        cache_dir=cache_dir,
        device=device_t,
        nest=True,
    )

    unet = pde.HealpixUNet(
        laplacians=laplacians,
        nsides=nsides,
        in_channels=in_channels,
        channels_per_res=channels_per_res,
        arch=arch_obj,
    ).to(device_t)

    unet.load_state_dict(bundle["state_dict"])
    unet.eval()
    return unet, bundle, device_t


def run(args: argparse.Namespace) -> dict[str, Any]:
    project_root = args.project_root.expanduser().resolve()
    results_dir = args.results_dir.expanduser().resolve()
    sim_dir = args.sim_dir.expanduser().resolve()
    analysis_dir = (
        args.analysis_dir.expanduser().resolve()
        if args.analysis_dir is not None
        else (results_dir / "bridges_validation_analysis")
    )
    analysis_dir.mkdir(parents=True, exist_ok=True)

    src_dir = project_root / "src"
    deephpx_src = project_root / "external" / "DeepHpx" / "src"
    for path in (src_dir, deephpx_src):
        path_str = str(path.resolve())
        if path_str not in sys.path:
            sys.path.insert(0, path_str)

    metrics_path = results_dir / "metrics.json"
    history_path = results_dir / "history.csv"
    pred_path = results_dir / "predictions_val_examples.npz"
    prep_path = results_dir / "preprocessing.json"
    embed_ckpt_path = results_dir / "checkpoint_embedding.pt"
    unet_ckpt_path = results_dir / "checkpoint_unet.pt"

    required_paths = [
        metrics_path,
        history_path,
        pred_path,
        prep_path,
        embed_ckpt_path,
        unet_ckpt_path,
        sim_dir,
    ]
    missing = [str(path) for path in required_paths if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required paths:\n" + "\n".join(missing))

    import torch
    from torch.utils.data import DataLoader
    import healpy as hp
    import pretrain_deephpx_embedding as pde
    from deephpx.graph import neighbors_8

    metrics = json.loads(metrics_path.read_text())
    history = load_history_csv(history_path)
    preprocessing = json.loads(prep_path.read_text())
    pred_examples = np.load(pred_path)
    checkpoint_bundle = torch.load(embed_ckpt_path, map_location="cpu")

    arch = checkpoint_bundle.get("arch", {})
    cfg = checkpoint_bundle.get("cfg", {})
    assessment = assess_training(history, metrics, cfg)

    run_assessment_text = _format_run_assessment(assessment, arch, cfg)
    (analysis_dir / "07_run_assessment.txt").write_text(run_assessment_text + "\n")

    training_plot_path = analysis_dir / "07_training_diagnostics.png"
    _save_training_plot(history, assessment, training_plot_path)
    sample_plot_path = _save_prediction_examples(pred_examples, analysis_dir)

    unet, unet_bundle, device_t = _load_pretrained_unet(
        unet_ckpt_path,
        project_root=project_root,
        deephpx_src=deephpx_src,
        device=args.device,
    )
    unet_cfg = unet_bundle["cfg"]
    prep = unet_bundle["preprocessing"]

    sim_dir_resolved, maps_path = pde._resolve_sim_dir_and_maps_path(sim_dir)
    maps_counts = pde._open_maps_counts_any(maps_path)

    n_samples = int(maps_counts.shape[0])
    in_channels = int(maps_counts.shape[1])
    npix = int(maps_counts.shape[2])
    nside = infer_nside(npix)
    pixel_size_deg = float(np.degrees(np.sqrt(4.0 * np.pi / (12.0 * nside * nside))))

    split = pde._make_split_indices(
        n_samples,
        train_fraction=float(unet_cfg["train_fraction"]),
        val_fraction=float(unet_cfg["val_fraction"]),
        seed=int(unet_cfg["seed"]),
    )

    map_mean = np.asarray(prep["map_channel_mean"], dtype=np.float32)
    map_std = np.asarray(prep["map_channel_std"], dtype=np.float32)
    reorder_raw = prep.get("reorder_ring_to_nest", None)
    reorder_idx = None if reorder_raw is None else np.asarray(reorder_raw, dtype=np.int64)

    nbytes = (npix + 7) // 8
    labels_path = results_dir / "cache" / f"hotspot_labels_{unet_cfg['label_mode']}_packbits_nside{nside}_npix{npix}.dat"
    if not labels_path.exists():
        raise FileNotFoundError(f"Missing cached labels file: {labels_path}")
    labels_packbits = np.memmap(labels_path, mode="r", dtype=np.uint8, shape=(n_samples, nbytes))

    val_indices = np.asarray(split.val, dtype=np.int64)
    if args.n_val_eval is not None:
        val_indices = val_indices[: min(int(args.n_val_eval), val_indices.size)]

    val_ds = pde.SimMapHotspotDataset(
        maps_counts,
        labels_packbits,
        val_indices,
        npix=npix,
        in_channels=in_channels,
        map_channel_mean=map_mean,
        map_channel_std=map_std,
        log1p_inputs=bool(unet_cfg["log1p_inputs"]),
        reorder_index=reorder_idx,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=int(args.eval_batch_size),
        shuffle=False,
        num_workers=max(0, int(args.num_workers)),
        pin_memory=(device_t.type == "cuda"),
        drop_last=False,
        persistent_workers=(int(args.num_workers) > 0),
    )

    probs_chunks: list[np.ndarray] = []
    truth_chunks: list[np.ndarray] = []
    idx_chunks: list[np.ndarray] = []
    n_batches = len(val_loader)
    n_eval_maps = len(val_ds)
    inference_t0 = time.time()
    print(
        f"[validate] starting inference: device={device_t} maps={n_eval_maps} "
        f"batch_size={int(args.eval_batch_size)} batches={n_batches} "
        f"num_workers={int(args.num_workers)}"
    )

    with torch.inference_mode():
        for batch_idx, (xb, yb, ib) in enumerate(val_loader, start=1):
            xb = xb.to(device_t, non_blocking=True)
            logits = unet(xb)
            probs = torch.sigmoid(logits).squeeze(-1).detach().cpu().numpy().astype(np.float32)
            truth = yb.squeeze(-1).detach().cpu().numpy().astype(np.uint8)
            probs_chunks.append(probs)
            truth_chunks.append(truth)
            idx_chunks.append(ib.detach().cpu().numpy().astype(np.int64))
            if (
                batch_idx == 1
                or batch_idx == n_batches
                or (int(args.progress_every) > 0 and batch_idx % int(args.progress_every) == 0)
            ):
                done_maps = min(batch_idx * int(args.eval_batch_size), n_eval_maps)
                elapsed = max(time.time() - inference_t0, 1e-9)
                maps_per_sec = done_maps / elapsed
                eta_seconds = max(0.0, (n_eval_maps - done_maps) / max(maps_per_sec, 1e-9))
                print(
                    f"[validate] inference batch {batch_idx}/{n_batches} "
                    f"maps={done_maps}/{n_eval_maps} elapsed={elapsed/60.0:.1f}m "
                    f"rate={maps_per_sec:.2f} maps/s eta={eta_seconds/60.0:.1f}m"
                )

    inference_seconds = float(time.time() - inference_t0)
    print(f"[validate] inference complete in {inference_seconds/60.0:.1f} minutes")

    val_probs = np.concatenate(probs_chunks, axis=0)
    val_true = np.concatenate(truth_chunks, axis=0)
    val_global_idx = np.concatenate(idx_chunks, axis=0)
    print(
        f"[validate] concatenated arrays: probs_shape={tuple(val_probs.shape)} "
        f"truth_shape={tuple(val_true.shape)}"
    )

    threshold_grid = np.linspace(
        float(args.threshold_min),
        float(args.threshold_max),
        int(args.threshold_steps),
    )

    def _pixel_stats_at_threshold(probs: np.ndarray, truth: np.ndarray, threshold: float) -> dict[str, float]:
        pred = probs >= float(threshold)
        tru = truth.astype(bool)
        tp = int(np.logical_and(pred, tru).sum())
        fp = int(np.logical_and(pred, ~tru).sum())
        fn = int(np.logical_and(~pred, tru).sum())
        precision = tp / (tp + fp + 1e-12)
        recall = tp / (tp + fn + 1e-12)
        f1 = 2.0 * precision * recall / (precision + recall + 1e-12)
        iou = tp / (tp + fp + fn + 1e-12)
        return {
            "threshold": float(threshold),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "iou": float(iou),
        }

    def _pr_curve_hist(probs: np.ndarray, truth: np.ndarray, n_bins: int = 512):
        pflat = probs.reshape(-1)
        yflat = truth.reshape(-1).astype(np.uint8)

        bins = np.linspace(0.0, 1.0, int(n_bins) + 1)
        pos_hist, _ = np.histogram(pflat[yflat == 1], bins=bins)
        all_hist, _ = np.histogram(pflat, bins=bins)
        neg_hist = all_hist - pos_hist

        tp = np.cumsum(pos_hist[::-1]).astype(np.float64)
        fp = np.cumsum(neg_hist[::-1]).astype(np.float64)
        total_pos = float(max(1, pos_hist.sum()))

        recall = tp / total_pos
        precision = tp / np.maximum(1.0, tp + fp)
        thresholds = bins[:-1][::-1]

        recall_curve = np.concatenate([[0.0], recall])
        precision_curve = np.concatenate([[1.0], precision])
        auprc = float(np.trapz(precision_curve, recall_curve))
        return thresholds, precision, recall, auprc

    print(
        f"[validate] starting threshold sweep: thresholds={int(args.threshold_steps)} "
        f"pixel_count={int(val_probs.size)}"
    )
    threshold_t0 = time.time()
    sweep = [_pixel_stats_at_threshold(val_probs, val_true, t) for t in threshold_grid]
    best_row = max(sweep, key=lambda row: row["f1"])
    best_threshold = float(best_row["threshold"])
    threshold_seconds = float(time.time() - threshold_t0)
    print(f"[validate] threshold sweep complete in {threshold_seconds/60.0:.1f} minutes")

    thr = np.array([row["threshold"] for row in sweep], dtype=np.float32)
    prec = np.array([row["precision"] for row in sweep], dtype=np.float32)
    rec = np.array([row["recall"] for row in sweep], dtype=np.float32)
    f1v = np.array([row["f1"] for row in sweep], dtype=np.float32)
    iouv = np.array([row["iou"] for row in sweep], dtype=np.float32)

    _pr_t, pr_prec, pr_rec, auprc = _pr_curve_hist(val_probs, val_true, n_bins=512)
    baseline = float(val_true.mean())

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].plot(thr, f1v, color="tab:blue", linewidth=2.5, label="F1")
    ax[0].plot(thr, iouv, color="tab:orange", linewidth=2.2, label="IoU")
    ax[0].plot(thr, prec, color="tab:green", linewidth=1.8, alpha=0.9, label="Precision")
    ax[0].plot(thr, rec, color="tab:red", linewidth=1.8, alpha=0.9, label="Recall")
    ax[0].axvline(best_threshold, color="black", linestyle="--", linewidth=1.2, label=f"best F1 t={best_threshold:.2f}")
    ax[0].set_xlabel("Probability threshold")
    ax[0].set_ylabel("Metric value")
    ax[0].set_title(f"Threshold Sweep on Validation Pixels (n_maps={val_probs.shape[0]})")
    ax[0].grid(True, alpha=0.3)
    ax[0].legend(loc="best")

    ax[1].plot(pr_rec, pr_prec, color="tab:blue", linewidth=2.3, label=f"PR curve (AUPRC ~ {auprc:.4f})")
    ax[1].axhline(baseline, color="tab:gray", linestyle="--", linewidth=1.2, label=f"baseline = {baseline:.4e}")
    ax[1].set_xlabel("Recall")
    ax[1].set_ylabel("Precision")
    ax[1].set_title("Precision-Recall Curve (validation pixels)")
    ax[1].set_xlim(0.0, 1.0)
    ax[1].set_ylim(0.0, 1.02)
    ax[1].grid(True, alpha=0.3)
    ax[1].legend(loc="best")
    fig.suptitle(
        f"Validation Threshold Diagnostics (best threshold={best_threshold:.2f}, positive fraction={baseline:.4e})",
        y=1.03,
    )
    plt.tight_layout()
    threshold_pr_path = analysis_dir / "07_threshold_sweep_pr.png"
    fig.savefig(threshold_pr_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    threshold_rows = [
        {
            "threshold": float(row["threshold"]),
            "precision": float(row["precision"]),
            "recall": float(row["recall"]),
            "f1": float(row["f1"]),
            "iou": float(row["iou"]),
            "is_best_f1_threshold": int(abs(float(row["threshold"]) - best_threshold) < 1e-12),
        }
        for row in sweep
    ]
    threshold_table_path = analysis_dir / "07_threshold_sweep_metrics.csv"
    _write_csv_rows(
        threshold_table_path,
        ["threshold", "precision", "recall", "f1", "iou", "is_best_f1_threshold"],
        threshold_rows,
    )

    neigh = neighbors_8(int(nside), nest=True)

    def _pix_to_unit_vectors(pix: np.ndarray) -> np.ndarray:
        pix = np.asarray(pix, dtype=np.int64)
        if pix.size == 0:
            return np.empty((0, 3), dtype=np.float64)
        return np.vstack(hp.pix2vec(int(nside), pix, nest=True)).T.astype(np.float64)

    def _build_peak_candidate_cache(prob_map: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        prob_f32 = prob_map.astype(np.float32, copy=False)
        lm = pde._local_maxima_mask(prob_f32, neigh, strict=True)
        pix = np.where(lm)[0].astype(np.int64)
        if pix.size == 0:
            return (
                np.empty((0,), dtype=np.int64),
                np.empty((0,), dtype=np.float32),
                np.empty((0, 3), dtype=np.float64),
            )
        scores = prob_f32[pix].astype(np.float32, copy=False)
        order = np.argsort(scores)[::-1]
        pix = pix[order]
        scores = scores[order]
        vec = _pix_to_unit_vectors(pix)
        return pix, scores, vec

    def _select_raw_peaks(
        candidate_pix: np.ndarray,
        candidate_scores: np.ndarray,
        candidate_vec: np.ndarray,
        threshold: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        if candidate_pix.size == 0:
            return np.empty((0,), dtype=np.int64), np.empty((0, 3), dtype=np.float64)
        keep = candidate_scores >= float(threshold)
        if not np.any(keep):
            return np.empty((0,), dtype=np.int64), np.empty((0, 3), dtype=np.float64)
        return candidate_pix[keep], candidate_vec[keep]

    def _select_nms_peaks(
        candidate_pix: np.ndarray,
        candidate_scores: np.ndarray,
        candidate_vec: np.ndarray,
        threshold: float,
        min_separation_cos: Optional[float],
    ) -> tuple[np.ndarray, np.ndarray]:
        pix, vec = _select_raw_peaks(candidate_pix, candidate_scores, candidate_vec, threshold)
        if pix.size <= 1 or min_separation_cos is None:
            return pix, vec

        selected_pix: list[int] = []
        selected_vec = np.empty((0, 3), dtype=np.float64)
        for idx in range(pix.size):
            if selected_vec.size > 0:
                dots = selected_vec @ vec[idx]
                if np.any(dots > float(min_separation_cos)):
                    continue
            selected_pix.append(int(pix[idx]))
            selected_vec = np.concatenate([selected_vec, vec[idx : idx + 1]], axis=0)
        return np.asarray(selected_pix, dtype=np.int64), selected_vec

    def _nearest_truth_errors_deg(truth_vec: np.ndarray, pred_vec: np.ndarray) -> np.ndarray:
        if truth_vec.shape[0] == 0 or pred_vec.shape[0] == 0:
            return np.empty((0,), dtype=np.float64)
        cos = np.clip(truth_vec @ pred_vec.T, -1.0, 1.0)
        best_cos = np.max(cos, axis=1)
        return np.degrees(np.arccos(best_cos))

    def _greedy_one_to_one_match(
        truth_vec: np.ndarray,
        pred_vec: np.ndarray,
        match_radius_cos: float,
    ) -> tuple[int, int, int, np.ndarray]:
        n_truth = int(truth_vec.shape[0])
        n_pred = int(pred_vec.shape[0])
        if n_truth == 0 or n_pred == 0:
            return 0, n_pred, n_truth, np.empty((0,), dtype=np.float64)

        cos = np.clip(truth_vec @ pred_vec.T, -1.0, 1.0)
        truth_idx, pred_idx = np.where(cos >= float(match_radius_cos))
        if truth_idx.size == 0:
            return 0, n_pred, n_truth, np.empty((0,), dtype=np.float64)

        order = np.argsort(cos[truth_idx, pred_idx])[::-1]
        truth_used = np.zeros(n_truth, dtype=bool)
        pred_used = np.zeros(n_pred, dtype=bool)
        matched_cos: list[float] = []
        for order_idx in order:
            i = int(truth_idx[order_idx])
            j = int(pred_idx[order_idx])
            if truth_used[i] or pred_used[j]:
                continue
            truth_used[i] = True
            pred_used[j] = True
            matched_cos.append(float(cos[i, j]))

        matched = len(matched_cos)
        if matched == 0:
            return 0, n_pred, n_truth, np.empty((0,), dtype=np.float64)

        err_deg = np.degrees(
            np.arccos(np.clip(np.asarray(matched_cos, dtype=np.float64), -1.0, 1.0))
        )
        return matched, int(n_pred - matched), int(n_truth - matched), err_deg

    truth_sparse_path = pde._find_truth_sparse_candidate(Path(sim_dir_resolved))
    raw_count_mae = None
    raw_count_bias = None
    raw_loc_median = None
    raw_loc_p90 = None
    source_min_separation_deg = None
    source_match_radius_deg = None
    source_best_threshold = None
    source_best_precision = None
    source_best_recall = None
    source_best_f1 = None
    source_count_mae = None
    source_count_bias = None
    source_loc_median = None
    source_loc_p90 = None
    count_mae = None
    count_bias = None
    loc_median = None
    loc_p90 = None
    source_threshold_sweep_path = None
    source_threshold_table_path = None
    count_localization_path = None
    cache_build_seconds = None
    source_sweep_seconds = None
    localization_seconds = None

    if truth_sparse_path is not None:
        print("[validate] preparing source-level truth and peak caches")
        localization_t0 = time.time()
        truth = pde._load_truth_sparse(truth_sparse_path)
        indptr = np.asarray(truth["indptr"], dtype=np.int64)
        truth_indices_all = np.asarray(truth["indices"], dtype=np.int64)
        truth_values_all = np.asarray(truth["values"], dtype=np.float32)

        truth_nest = None
        if "nest" in truth:
            truth_nest = bool(int(np.asarray(truth["nest"]).reshape(-1)[0]))
        if truth_nest is False:
            truth_indices_all = hp.ring2nest(int(nside), truth_indices_all.astype(np.int64, copy=False))

        use_k = None if unet_cfg.get("truth_top_k") is None else int(unet_cfg["truth_top_k"])
        source_min_separation_deg = (
            float(args.source_min_separation_deg)
            if args.source_min_separation_deg is not None
            else float(1.5 * pixel_size_deg)
        )
        source_match_radius_deg = (
            float(args.source_match_radius_deg)
            if args.source_match_radius_deg is not None
            else float(max(2.0 * pixel_size_deg, source_min_separation_deg))
        )
        source_min_separation_cos = (
            None
            if source_min_separation_deg <= 0.0
            else float(np.cos(np.deg2rad(source_min_separation_deg)))
        )
        source_match_radius_cos = float(np.cos(np.deg2rad(source_match_radius_deg)))
        map_progress_every = max(1, int(args.progress_every) * int(args.eval_batch_size))

        def _truth_peak_pixels(sim_idx: int) -> np.ndarray:
            a = int(indptr[sim_idx])
            b = int(indptr[sim_idx + 1])
            if b <= a:
                return np.empty((0,), dtype=np.int64)
            pix = truth_indices_all[a:b]
            if use_k is not None and pix.size > use_k:
                vals = truth_values_all[a:b]
                sel = pde._topk_indices(vals, use_k)
                pix = pix[sel]
            pix = pix[(pix >= 0) & (pix < npix)]
            return np.asarray(pix, dtype=np.int64)

        print(
            f"[validate] source postprocessing defaults: min_separation={source_min_separation_deg:.3f} deg "
            f"match_radius={source_match_radius_deg:.3f} deg"
        )

        cache_t0 = time.time()
        truth_cache: list[tuple[np.ndarray, np.ndarray]] = []
        candidate_cache: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for j, sim_idx in enumerate(val_global_idx):
            truth_pix = _truth_peak_pixels(int(sim_idx))
            truth_cache.append((truth_pix, _pix_to_unit_vectors(truth_pix)))
            candidate_cache.append(_build_peak_candidate_cache(val_probs[j]))
            done_maps = j + 1
            if (
                done_maps == 1
                or done_maps == len(val_global_idx)
                or (done_maps % map_progress_every == 0)
            ):
                elapsed = max(time.time() - cache_t0, 1e-9)
                maps_per_sec = done_maps / elapsed
                eta_seconds = max(0.0, (len(val_global_idx) - done_maps) / max(maps_per_sec, 1e-9))
                print(
                    f"[validate] cache build map {done_maps}/{len(val_global_idx)} "
                    f"elapsed={elapsed/60.0:.1f}m rate={maps_per_sec:.2f} maps/s "
                    f"eta={eta_seconds/60.0:.1f}m"
                )
        cache_build_seconds = float(time.time() - cache_t0)
        print(f"[validate] cache build complete in {cache_build_seconds/60.0:.1f} minutes")

        raw_pred_counts: list[int] = []
        truth_counts: list[int] = []
        raw_loc_errors_deg: list[float] = []

        for truth_entry, cand_entry in zip(truth_cache, candidate_cache):
            truth_pix, truth_vec = truth_entry
            cand_pix, cand_scores, cand_vec = cand_entry
            raw_pred_pix, raw_pred_vec = _select_raw_peaks(cand_pix, cand_scores, cand_vec, best_threshold)
            raw_pred_counts.append(int(raw_pred_pix.size))
            truth_counts.append(int(truth_pix.size))
            raw_loc_errors_deg.extend(_nearest_truth_errors_deg(truth_vec, raw_pred_vec).tolist())

        raw_pred_counts_arr = np.asarray(raw_pred_counts, dtype=np.int64)
        truth_counts_arr = np.asarray(truth_counts, dtype=np.int64)
        raw_loc_errors_deg_arr = np.asarray(raw_loc_errors_deg, dtype=np.float64)
        raw_count_mae = float(np.mean(np.abs(raw_pred_counts_arr - truth_counts_arr)))
        raw_count_bias = float(np.mean(raw_pred_counts_arr - truth_counts_arr))
        if raw_loc_errors_deg_arr.size > 0:
            raw_loc_median = float(np.median(raw_loc_errors_deg_arr))
            raw_loc_p90 = float(np.percentile(raw_loc_errors_deg_arr, 90))

        print(
            f"[validate] starting source-level threshold sweep: thresholds={int(args.threshold_steps)} "
            f"min_separation={source_min_separation_deg:.3f} deg match_radius={source_match_radius_deg:.3f} deg"
        )
        source_sweep_t0 = time.time()
        source_sweep_rows: list[dict[str, float]] = []
        threshold_log_every = max(1, len(threshold_grid) // 6)
        for threshold_idx, threshold in enumerate(threshold_grid, start=1):
            tp_total = 0
            pred_total = 0
            truth_total = 0
            abs_count_error_total = 0.0
            count_bias_total = 0.0

            for truth_entry, cand_entry in zip(truth_cache, candidate_cache):
                truth_pix, truth_vec = truth_entry
                cand_pix, cand_scores, cand_vec = cand_entry
                pred_pix, pred_vec = _select_nms_peaks(
                    cand_pix,
                    cand_scores,
                    cand_vec,
                    float(threshold),
                    source_min_separation_cos,
                )
                matched, _, _, _ = _greedy_one_to_one_match(
                    truth_vec,
                    pred_vec,
                    source_match_radius_cos,
                )
                pred_count = int(pred_pix.size)
                truth_count = int(truth_pix.size)
                tp_total += matched
                pred_total += pred_count
                truth_total += truth_count
                count_diff = pred_count - truth_count
                abs_count_error_total += abs(count_diff)
                count_bias_total += count_diff

            precision_src = tp_total / pred_total if pred_total > 0 else 0.0
            recall_src = tp_total / truth_total if truth_total > 0 else 0.0
            f1_src = (
                2.0 * precision_src * recall_src / (precision_src + recall_src + 1e-12)
                if (precision_src + recall_src) > 0.0
                else 0.0
            )
            source_sweep_rows.append(
                {
                    "threshold": float(threshold),
                    "source_precision": float(precision_src),
                    "source_recall": float(recall_src),
                    "source_f1": float(f1_src),
                    "source_tp": int(tp_total),
                    "source_fp": int(pred_total - tp_total),
                    "source_fn": int(truth_total - tp_total),
                    "source_count_mae": float(abs_count_error_total / max(1, len(truth_cache))),
                    "source_count_bias": float(count_bias_total / max(1, len(truth_cache))),
                    "mean_predicted_sources": float(pred_total / max(1, len(truth_cache))),
                }
            )
            if (
                threshold_idx == 1
                or threshold_idx == len(threshold_grid)
                or threshold_idx % threshold_log_every == 0
            ):
                elapsed = max(time.time() - source_sweep_t0, 1e-9)
                thr_per_sec = threshold_idx / elapsed
                eta_seconds = max(0.0, (len(threshold_grid) - threshold_idx) / max(thr_per_sec, 1e-9))
                print(
                    f"[validate] source sweep threshold {threshold_idx}/{len(threshold_grid)} "
                    f"elapsed={elapsed/60.0:.1f}m rate={thr_per_sec:.2f} thr/s "
                    f"eta={eta_seconds/60.0:.1f}m"
                )

        source_sweep_seconds = float(time.time() - source_sweep_t0)
        source_best_row = max(
            source_sweep_rows,
            key=lambda row: (
                float(row["source_f1"]),
                float(row["source_precision"]),
                float(row["source_recall"]),
            ),
        )
        source_best_threshold = float(source_best_row["threshold"])
        source_best_precision = float(source_best_row["source_precision"])
        source_best_recall = float(source_best_row["source_recall"])
        source_best_f1 = float(source_best_row["source_f1"])
        print(
            f"[validate] source-level threshold sweep complete in {source_sweep_seconds/60.0:.1f} minutes "
            f"(best source threshold={source_best_threshold:.3f})"
        )

        source_thr = np.array([row["threshold"] for row in source_sweep_rows], dtype=np.float32)
        source_prec = np.array([row["source_precision"] for row in source_sweep_rows], dtype=np.float32)
        source_rec = np.array([row["source_recall"] for row in source_sweep_rows], dtype=np.float32)
        source_f1_arr = np.array([row["source_f1"] for row in source_sweep_rows], dtype=np.float32)
        source_mae_arr = np.array([row["source_count_mae"] for row in source_sweep_rows], dtype=np.float32)
        source_bias_arr = np.array([row["source_count_bias"] for row in source_sweep_rows], dtype=np.float32)

        fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
        ax[0].plot(source_thr, source_f1_arr, color="tab:blue", linewidth=2.4, label="Source F1")
        ax[0].plot(source_thr, source_prec, color="tab:green", linewidth=1.8, label="Source precision")
        ax[0].plot(source_thr, source_rec, color="tab:red", linewidth=1.8, label="Source recall")
        ax[0].axvline(best_threshold, color="tab:gray", linestyle="--", linewidth=1.2, label=f"best pixel-F1 t={best_threshold:.2f}")
        ax[0].axvline(source_best_threshold, color="black", linestyle=":", linewidth=1.4, label=f"best source-F1 t={source_best_threshold:.2f}")
        ax[0].set_xlabel("Probability threshold")
        ax[0].set_ylabel("Metric value")
        ax[0].set_title("Source-Level Precision / Recall After Peak Merging")
        ax[0].grid(True, alpha=0.3)
        ax[0].legend(loc="best")

        ax[1].plot(source_thr, source_mae_arr, color="tab:purple", linewidth=2.2, label="Count MAE")
        ax[1].plot(source_thr, source_bias_arr, color="tab:orange", linewidth=1.9, label="Count bias")
        ax[1].axhline(0.0, color="tab:gray", linestyle="--", linewidth=1.0)
        ax[1].axvline(best_threshold, color="tab:gray", linestyle="--", linewidth=1.2)
        ax[1].axvline(source_best_threshold, color="black", linestyle=":", linewidth=1.4)
        ax[1].set_xlabel("Probability threshold")
        ax[1].set_ylabel("Count diagnostic")
        ax[1].set_title("Source Count Calibration vs Threshold")
        ax[1].grid(True, alpha=0.3)
        ax[1].legend(loc="best")
        fig.suptitle(
            f"Source-Level Threshold Sweep (min sep={source_min_separation_deg:.2f} deg, match radius={source_match_radius_deg:.2f} deg)",
            y=1.03,
        )
        plt.tight_layout()
        source_threshold_sweep_path = analysis_dir / "07_source_threshold_sweep.png"
        fig.savefig(source_threshold_sweep_path, dpi=180, bbox_inches="tight")
        plt.close(fig)

        source_threshold_rows = [
            {
                "threshold": float(row["threshold"]),
                "source_precision": float(row["source_precision"]),
                "source_recall": float(row["source_recall"]),
                "source_f1": float(row["source_f1"]),
                "source_tp": int(row["source_tp"]),
                "source_fp": int(row["source_fp"]),
                "source_fn": int(row["source_fn"]),
                "source_count_mae": float(row["source_count_mae"]),
                "source_count_bias": float(row["source_count_bias"]),
                "mean_predicted_sources": float(row["mean_predicted_sources"]),
                "is_best_source_f1_threshold": int(
                    abs(float(row["threshold"]) - float(source_best_threshold)) < 1e-12
                ),
                "is_best_pixel_f1_threshold": int(abs(float(row["threshold"]) - float(best_threshold)) < 1e-12),
            }
            for row in source_sweep_rows
        ]
        source_threshold_table_path = analysis_dir / "07_source_threshold_sweep_metrics.csv"
        _write_csv_rows(
            source_threshold_table_path,
            [
                "threshold",
                "source_precision",
                "source_recall",
                "source_f1",
                "source_tp",
                "source_fp",
                "source_fn",
                "source_count_mae",
                "source_count_bias",
                "mean_predicted_sources",
                "is_best_source_f1_threshold",
                "is_best_pixel_f1_threshold",
            ],
            source_threshold_rows,
        )

        print(
            f"[validate] starting detailed source diagnostics at threshold={source_best_threshold:.3f}"
        )
        source_pred_counts: list[int] = []
        source_loc_errors_deg: list[float] = []
        detail_t0 = time.time()
        for j, (truth_entry, cand_entry) in enumerate(zip(truth_cache, candidate_cache)):
            truth_pix, truth_vec = truth_entry
            cand_pix, cand_scores, cand_vec = cand_entry
            pred_pix, pred_vec = _select_nms_peaks(
                cand_pix,
                cand_scores,
                cand_vec,
                source_best_threshold,
                source_min_separation_cos,
            )
            source_pred_counts.append(int(pred_pix.size))
            _, _, _, matched_err_deg = _greedy_one_to_one_match(
                truth_vec,
                pred_vec,
                source_match_radius_cos,
            )
            source_loc_errors_deg.extend(matched_err_deg.tolist())

            done_maps = j + 1
            if (
                done_maps == 1
                or done_maps == len(val_global_idx)
                or (done_maps % map_progress_every == 0)
            ):
                elapsed = max(time.time() - detail_t0, 1e-9)
                maps_per_sec = done_maps / elapsed
                eta_seconds = max(0.0, (len(val_global_idx) - done_maps) / max(maps_per_sec, 1e-9))
                print(
                    f"[validate] detailed source map {done_maps}/{len(val_global_idx)} "
                    f"elapsed={elapsed/60.0:.1f}m rate={maps_per_sec:.2f} maps/s "
                    f"eta={eta_seconds/60.0:.1f}m"
                )

        source_pred_counts_arr = np.asarray(source_pred_counts, dtype=np.int64)
        source_loc_errors_deg_arr = np.asarray(source_loc_errors_deg, dtype=np.float64)
        source_count_mae = float(np.mean(np.abs(source_pred_counts_arr - truth_counts_arr)))
        source_count_bias = float(np.mean(source_pred_counts_arr - truth_counts_arr))
        if source_loc_errors_deg_arr.size > 0:
            source_loc_median = float(np.median(source_loc_errors_deg_arr))
            source_loc_p90 = float(np.percentile(source_loc_errors_deg_arr, 90))

        count_mae = source_count_mae
        count_bias = source_count_bias
        loc_median = source_loc_median
        loc_p90 = source_loc_p90

        fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.8))
        truth_display_max = int(max(np.max(truth_counts_arr), 1))
        pred_display_cap = int(
            max(
                truth_display_max,
                np.percentile(source_pred_counts_arr, 99) if source_pred_counts_arr.size > 0 else 1,
                1,
            )
        )
        pred_display_cap = min(max(pred_display_cap, truth_display_max), 30)
        pred_binned = np.minimum(source_pred_counts_arr, pred_display_cap)
        overflow_maps = int(np.sum(source_pred_counts_arr > pred_display_cap))
        count_heatmap = np.zeros((pred_display_cap + 1, truth_display_max + 1), dtype=np.int64)
        for truth_count, pred_count in zip(truth_counts_arr, pred_binned):
            count_heatmap[int(pred_count), int(min(truth_count, truth_display_max))] += 1

        im = ax[0].imshow(count_heatmap, origin="lower", aspect="auto", cmap="magma")
        diag_max = min(truth_display_max, pred_display_cap)
        ax[0].plot(np.arange(diag_max + 1), np.arange(diag_max + 1), "--", color="white", linewidth=1.2)
        ax[0].set_xlabel("Truth source count per map")
        ax[0].set_ylabel("Predicted source count per map after NMS")
        ax[0].set_xticks(np.arange(truth_display_max + 1))
        if pred_display_cap <= 15:
            ax[0].set_yticks(np.arange(pred_display_cap + 1))
        count_title = (
            f"Source Count Calibration at best source threshold={source_best_threshold:.2f}\n"
            f"MAE={source_count_mae:.3f}, bias={source_count_bias:.3f}, source F1={source_best_f1:.3f}"
        )
        if overflow_maps > 0:
            count_title += f"\n(top row includes {overflow_maps} maps above display cap {pred_display_cap})"
        ax[0].set_title(count_title)
        stats_box = (
            f"precision={source_best_precision:.3f}\n"
            f"recall={source_best_recall:.3f}\n"
            f"match radius={source_match_radius_deg:.2f} deg"
        )
        ax[0].text(
            0.98,
            0.03,
            stats_box,
            transform=ax[0].transAxes,
            ha="right",
            va="bottom",
            fontsize=9,
            bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
        )
        cbar = fig.colorbar(im, ax=ax[0], fraction=0.046, pad=0.04)
        cbar.set_label("validation maps")

        if source_loc_errors_deg_arr.size > 0:
            ax[1].hist(source_loc_errors_deg_arr, bins=30, color="tab:orange", alpha=0.85)
            ax[1].axvline(source_loc_median, color="tab:blue", linestyle="--", linewidth=1.4, label=f"median={source_loc_median:.3f} deg")
            ax[1].axvline(source_loc_p90, color="tab:red", linestyle=":", linewidth=1.4, label=f"p90={source_loc_p90:.3f} deg")
            ax[1].set_xlabel("Matched source angular error [deg]")
            ax[1].set_ylabel("Frequency")
            ax[1].set_title(
                f"One-to-One Localization Error\nmatched within {source_match_radius_deg:.2f} deg"
            )
            ax[1].grid(True, alpha=0.3)
            ax[1].legend(loc="best")
        else:
            ax[1].text(0.5, 0.5, "No matched source pairs", ha="center", va="center")
            ax[1].set_axis_off()

        topk_note = "" if use_k is None else f", truth capped at top-k={use_k}"
        fig.suptitle(
            f"Validation Source Diagnostics (n_maps={val_probs.shape[0]}, min sep={source_min_separation_deg:.2f} deg{topk_note})",
            y=1.03,
        )
        plt.tight_layout()
        count_localization_path = analysis_dir / "07_peak_count_localization.png"
        fig.savefig(count_localization_path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        localization_seconds = float(time.time() - localization_t0)
        print(
            f"[validate] source count / localization diagnostics complete in {localization_seconds/60.0:.1f} minutes"
        )

    full_diag_summary = {
        "n_eval_maps": int(val_probs.shape[0]),
        "nside": int(nside),
        "pixel_size_deg": float(pixel_size_deg),
        "baseline": float(baseline),
        "best_threshold": float(best_threshold),
        "best_precision": float(best_row["precision"]),
        "best_recall": float(best_row["recall"]),
        "best_f1": float(best_row["f1"]),
        "best_iou": float(best_row["iou"]),
        "auprc": float(auprc),
        "raw_count_mae": raw_count_mae,
        "raw_count_bias": raw_count_bias,
        "raw_loc_median_deg": raw_loc_median,
        "raw_loc_p90_deg": raw_loc_p90,
        "source_min_separation_deg": source_min_separation_deg,
        "source_match_radius_deg": source_match_radius_deg,
        "source_best_threshold": source_best_threshold,
        "source_best_precision": source_best_precision,
        "source_best_recall": source_best_recall,
        "source_best_f1": source_best_f1,
        "source_count_mae": source_count_mae,
        "source_count_bias": source_count_bias,
        "source_loc_median_deg": source_loc_median,
        "source_loc_p90_deg": source_loc_p90,
        "count_mae": count_mae,
        "count_bias": count_bias,
        "loc_median_deg": loc_median,
        "loc_p90_deg": loc_p90,
    }

    full_diag_path = analysis_dir / "07_full_validation_summary.json"
    full_diag_path.write_text(json.dumps(full_diag_summary, indent=2))

    summary_table_rows = _collect_metric_rows(
        assessment=assessment,
        full_diag_summary=full_diag_summary,
        arch=arch,
        cfg=cfg,
        args=args,
    )
    summary_table_csv_path = analysis_dir / "07_summary_metrics_table.csv"
    summary_table_md_path = analysis_dir / "07_summary_metrics_table.md"
    _write_metric_table(summary_table_csv_path, summary_table_rows)
    _write_markdown_metric_table(summary_table_md_path, summary_table_rows)

    decision_lines = build_working_decision(assessment, full_diag_summary)
    working_decision_path = analysis_dir / "07_working_decision.md"
    working_decision_path.write_text(
        "## Working Decision\n\n" + "\n".join([f"- {line}" for line in decision_lines]) + "\n"
    )

    artifact_inventory = {
        "training_plot": training_plot_path,
        "sample_plot": sample_plot_path,
        "threshold_pr_plot": threshold_pr_path,
        "source_threshold_sweep_plot": source_threshold_sweep_path,
        "count_localization_plot": count_localization_path,
        "run_assessment_txt": analysis_dir / "07_run_assessment.txt",
        "summary_metrics_csv": summary_table_csv_path,
        "summary_metrics_md": summary_table_md_path,
        "threshold_sweep_csv": threshold_table_path,
        "source_threshold_sweep_csv": source_threshold_table_path,
        "full_validation_summary_json": full_diag_path,
        "working_decision_md": working_decision_path,
    }
    artifact_inventory_csv_path = analysis_dir / "07_artifact_inventory.csv"
    _write_artifact_inventory(artifact_inventory_csv_path, artifact_inventory)

    summary = {
        "results_dir": str(results_dir),
        "sim_dir": str(sim_dir_resolved),
        "analysis_dir": str(analysis_dir),
        "device": str(device_t),
        "n_val_eval": (None if args.n_val_eval is None else int(args.n_val_eval)),
        "eval_batch_size": int(args.eval_batch_size),
        "num_workers": int(args.num_workers),
        "progress_every": int(args.progress_every),
        "training_plot": str(training_plot_path),
        "sample_plot": (None if sample_plot_path is None else str(sample_plot_path)),
        "threshold_pr_plot": str(threshold_pr_path),
        "source_threshold_sweep_plot": (
            None if source_threshold_sweep_path is None else str(source_threshold_sweep_path)
        ),
        "count_localization_plot": (None if count_localization_path is None else str(count_localization_path)),
        "run_assessment_txt": str(analysis_dir / "07_run_assessment.txt"),
        "summary_metrics_csv": str(summary_table_csv_path),
        "summary_metrics_md": str(summary_table_md_path),
        "threshold_sweep_csv": str(threshold_table_path),
        "source_threshold_sweep_csv": (
            None if source_threshold_table_path is None else str(source_threshold_table_path)
        ),
        "artifact_inventory_csv": str(artifact_inventory_csv_path),
        "full_validation_summary_json": str(full_diag_path),
        "working_decision_md": str(working_decision_path),
        "timing": {
            "inference_seconds": inference_seconds,
            "threshold_sweep_seconds": threshold_seconds,
            "cache_build_seconds": cache_build_seconds,
            "source_threshold_sweep_seconds": source_sweep_seconds,
            "localization_seconds": localization_seconds,
        },
        "assessment": assessment,
        "full_validation": full_diag_summary,
    }
    (analysis_dir / "07_validation_job_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    args = _build_argparser().parse_args()
    summary = run(args)
    print("Validation complete:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
