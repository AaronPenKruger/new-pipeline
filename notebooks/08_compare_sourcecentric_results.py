#!/usr/bin/env python3
"""Compare the first-wave 08A source-centric pretraining experiments.

This script reads each run's training metrics and 07 source-aware validation
summary, writes a short comparison table, and applies the agreed promotion rule:

- primary metric: source_best_f1
- tie-breakers: lower source_count_mae, lower |source_count_bias|,
  lower source_loc_p90_deg
- promote only if the winner beats the control by:
  * +0.02 absolute source_best_f1
  * at least 10% lower source_count_mae
  * no more than +0.2 deg worse source_loc_p90_deg
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


DEFAULT_DATA_ROOT = Path("/ocean/projects/phy260012p/omacias/Data_for_IceCube_Population_Project")
DEFAULT_RUNS_ROOT = DEFAULT_DATA_ROOT / "Sims"
DEFAULT_SIM_BASENAME = "Capel_wide_200k"
VALIDATION_SUBDIR = "bridges_validation_analysis"

RUN_SPECS: List[Dict[str, str]] = [
    {"preset": "control", "run_label": "08A_control_paperfaithful"},
    {"preset": "crisp", "run_label": "08A_sparse_threshold_crisp"},
    {"preset": "buffered", "run_label": "08A_sparse_threshold_buffered"},
]

TABLE_COLUMNS = [
    "preset",
    "run_label",
    "best_val_loss",
    "source_best_threshold",
    "source_best_precision",
    "source_best_recall",
    "source_best_f1",
    "source_count_mae",
    "source_count_bias",
    "source_loc_p90_deg",
]


def _float_or_none(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except Exception:
        return None


def _load_json(path: Path) -> Dict[str, Any]:
    try:
        return json.loads(path.read_text())
    except Exception as exc:  # pragma: no cover - thin wrapper
        raise RuntimeError(f"Failed to read JSON from {path}: {exc}") from exc


def _default_run_dir(*, runs_root: Path, sim_basename: str, run_label: str) -> Path:
    return runs_root / f"{sim_basename}_embedding_pretrain_nside128_{run_label}"


def _markdown_table(rows: Iterable[Dict[str, Any]], columns: List[str]) -> str:
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for row in rows:
        parts = []
        for col in columns:
            value = row.get(col)
            if isinstance(value, float):
                parts.append(f"{value:.6g}")
            elif value is None:
                parts.append("")
            else:
                parts.append(str(value))
        lines.append("| " + " | ".join(parts) + " |")
    return "\n".join(lines) + "\n"


def _write_csv(path: Path, rows: List[Dict[str, Any]], columns: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _ranking_key(row: Dict[str, Any]) -> tuple[float, float, float, float]:
    f1 = _float_or_none(row.get("source_best_f1"))
    mae = _float_or_none(row.get("source_count_mae"))
    bias = _float_or_none(row.get("source_count_bias"))
    loc = _float_or_none(row.get("source_loc_p90_deg"))
    return (
        -(f1 if f1 is not None else float("-inf")),
        mae if mae is not None else float("inf"),
        abs(bias) if bias is not None else float("inf"),
        loc if loc is not None else float("inf"),
    )


def _build_decision_lines(
    *,
    winner: Dict[str, Any],
    control: Dict[str, Any],
    improvement_f1: Optional[float],
    mae_reduction_fraction: Optional[float],
    loc_regression_deg: Optional[float],
    promote: bool,
) -> List[str]:
    lines = [
        (
            f"Winner by source-level selection is `{winner['run_label']}` "
            f"(preset `{winner['preset']}`) with source_best_f1={winner['source_best_f1']:.3f}, "
            f"source_count_mae={winner['source_count_mae']:.3f}, "
            f"source_loc_p90_deg={winner['source_loc_p90_deg']:.3f}."
        ),
        (
            f"Control reference is `{control['run_label']}` with source_best_f1={control['source_best_f1']:.3f}, "
            f"source_count_mae={control['source_count_mae']:.3f}, "
            f"source_loc_p90_deg={control['source_loc_p90_deg']:.3f}."
        ),
    ]

    if improvement_f1 is not None:
        lines.append(f"Absolute source_best_f1 improvement over control: {improvement_f1:+.3f}.")
    if mae_reduction_fraction is not None:
        lines.append(f"Relative source_count_mae reduction over control: {100.0 * mae_reduction_fraction:+.1f}%.")
    if loc_regression_deg is not None:
        lines.append(f"Localization p90 change over control: {loc_regression_deg:+.3f} deg.")

    if promote:
        if winner["preset"] == "crisp":
            lines.append("Decision: promote the crisp thresholded target. The main issue was target sharpness rather than architecture.")
        elif winner["preset"] == "buffered":
            lines.append("Decision: promote the buffered thresholded target. Source-thresholding helped, and a small positional buffer still adds value.")
        else:
            lines.append("Decision: the control still wins the wave, but it also satisfies the promotion thresholds. This would be unusual and worth a quick manual sanity check.")
    else:
        if winner["preset"] == "control":
            lines.append("Decision: the control remains best. The current source-thresholding idea did not beat the baseline enough, so stop 08A and move to 08B only if we still need stronger source-level recovery.")
        else:
            lines.append("Decision: the thresholded variant won the ranking, but not by enough to satisfy the promotion rule. Keep the control as the downstream default and treat this as evidence for opening an 08B second-head experiment instead.")

    return lines


def _build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Compare 08A source-centric pretraining experiments")
    p.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--sim-basename", type=str, default=DEFAULT_SIM_BASENAME)
    return p


def main() -> None:
    args = _build_argparser().parse_args()
    runs_root = args.runs_root.expanduser().resolve()
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else runs_root / "08A_sourcecentric_summary"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    for spec in RUN_SPECS:
        run_dir = _default_run_dir(
            runs_root=runs_root,
            sim_basename=args.sim_basename,
            run_label=spec["run_label"],
        )
        metrics_path = run_dir / "metrics.json"
        summary_path = run_dir / VALIDATION_SUBDIR / "07_full_validation_summary.json"

        if not run_dir.exists():
            raise FileNotFoundError(f"Missing run directory: {run_dir}")
        if not metrics_path.exists():
            raise FileNotFoundError(f"Missing training metrics: {metrics_path}")
        if not summary_path.exists():
            raise FileNotFoundError(
                f"Missing 07 validation summary for {spec['run_label']}: {summary_path}"
            )

        metrics = _load_json(metrics_path)
        summary = _load_json(summary_path)
        row = {
            "preset": spec["preset"],
            "run_label": spec["run_label"],
            "best_val_loss": _float_or_none(metrics.get("best_val_loss")),
            "source_best_threshold": _float_or_none(summary.get("source_best_threshold")),
            "source_best_precision": _float_or_none(summary.get("source_best_precision")),
            "source_best_recall": _float_or_none(summary.get("source_best_recall")),
            "source_best_f1": _float_or_none(summary.get("source_best_f1")),
            "source_count_mae": _float_or_none(summary.get("source_count_mae")),
            "source_count_bias": _float_or_none(summary.get("source_count_bias")),
            "source_loc_p90_deg": _float_or_none(summary.get("source_loc_p90_deg")),
            "run_dir": str(run_dir),
            "metrics_json": str(metrics_path),
            "validation_summary_json": str(summary_path),
        }
        rows.append(row)

    ordered_rows = sorted(rows, key=_ranking_key)
    winner = dict(ordered_rows[0])
    control = next((dict(row) for row in rows if row["preset"] == "control"), None)
    if control is None:
        raise RuntimeError("Control row is missing from comparison")

    improvement_f1 = None
    mae_reduction_fraction = None
    loc_regression_deg = None
    if winner.get("source_best_f1") is not None and control.get("source_best_f1") is not None:
        improvement_f1 = float(winner["source_best_f1"]) - float(control["source_best_f1"])
    if winner.get("source_count_mae") is not None and control.get("source_count_mae") is not None:
        control_mae = float(control["source_count_mae"])
        if control_mae > 0:
            mae_reduction_fraction = (control_mae - float(winner["source_count_mae"])) / control_mae
    if winner.get("source_loc_p90_deg") is not None and control.get("source_loc_p90_deg") is not None:
        loc_regression_deg = float(winner["source_loc_p90_deg"]) - float(control["source_loc_p90_deg"])

    passes_f1 = bool(improvement_f1 is not None and improvement_f1 >= 0.02)
    passes_mae = bool(mae_reduction_fraction is not None and mae_reduction_fraction >= 0.10)
    passes_loc = bool(loc_regression_deg is not None and loc_regression_deg <= 0.2)
    promote = bool(winner["preset"] != "control" and passes_f1 and passes_mae and passes_loc)

    comparison_rows = [{key: row.get(key) for key in TABLE_COLUMNS} for row in rows]
    comparison_csv = output_dir / "08A_comparison_table.csv"
    comparison_md = output_dir / "08A_comparison_table.md"
    _write_csv(comparison_csv, comparison_rows, TABLE_COLUMNS)
    comparison_md.write_text(_markdown_table(comparison_rows, TABLE_COLUMNS))

    decision_lines = _build_decision_lines(
        winner=winner,
        control=control,
        improvement_f1=improvement_f1,
        mae_reduction_fraction=mae_reduction_fraction,
        loc_regression_deg=loc_regression_deg,
        promote=promote,
    )
    working_decision_path = output_dir / "08A_working_decision.md"
    working_decision_path.write_text(
        "## 08A Working Decision\n\n" + "\n".join([f"- {line}" for line in decision_lines]) + "\n"
    )

    selection_summary = {
        "runs_root": str(runs_root),
        "output_dir": str(output_dir),
        "sim_basename": str(args.sim_basename),
        "selection_metric": "source_best_f1",
        "tie_breakers": [
            "source_count_mae",
            "abs(source_count_bias)",
            "source_loc_p90_deg",
        ],
        "promotion_rule": {
            "min_absolute_source_best_f1_gain_vs_control": 0.02,
            "min_relative_source_count_mae_reduction_vs_control": 0.10,
            "max_source_loc_p90_deg_regression_vs_control": 0.2,
        },
        "winner": {key: winner.get(key) for key in TABLE_COLUMNS},
        "control": {key: control.get(key) for key in TABLE_COLUMNS},
        "ranking_order": [row["run_label"] for row in ordered_rows],
        "improvement_vs_control": {
            "source_best_f1": improvement_f1,
            "source_count_mae_reduction_fraction": mae_reduction_fraction,
            "source_loc_p90_deg_change": loc_regression_deg,
        },
        "promotion_checks": {
            "passes_f1_gain": passes_f1,
            "passes_count_mae_reduction": passes_mae,
            "passes_localization_guardrail": passes_loc,
        },
        "promote_to_downstream_sbi": promote,
        "recommended_run_label": winner["run_label"] if promote else control["run_label"],
        "next_step": (
            "Use the promoted 08A checkpoint as the preferred pretrained encoder for downstream SBI."
            if promote
            else "Keep the control checkpoint as the downstream default and open an 08B plan only if stronger source-level detection is still required."
        ),
        "rows": rows,
    }
    summary_json = output_dir / "08A_selection_summary.json"
    summary_json.write_text(json.dumps(selection_summary, indent=2))

    print(f"Wrote comparison CSV: {comparison_csv}")
    print(f"Wrote comparison Markdown: {comparison_md}")
    print(f"Wrote selection summary: {summary_json}")
    print(f"Wrote working decision: {working_decision_path}")
    print()
    print("Winner:")
    print(
        f"  {winner['run_label']} "
        f"(source_best_f1={winner['source_best_f1']:.3f}, "
        f"source_count_mae={winner['source_count_mae']:.3f}, "
        f"source_loc_p90_deg={winner['source_loc_p90_deg']:.3f})"
    )
    if promote:
        print("Promotion rule: PASSED")
    else:
        print("Promotion rule: NOT PASSED")


if __name__ == "__main__":
    main()
