#!/usr/bin/env python3
"""Build 10-style thresholded hotspot truth from a per-source catalog.

This is intentionally kept compatible with the 09 materialization convention so
that training continues to consume `truth_hotspot_sparse.npz`, while the
simulation bank also preserves `truth_source_catalog.npz` for source-level
validation.

Input catalog semantics
-----------------------
The source catalog is expected to store one entry per effective source used by
simulation, with at least:
  - indptr, indices, values
and optionally ra/dec/z and provenance metadata.

This script thresholds on the per-source expected total counts proxy stored in
`values`, then unions the surviving source pixels into a sparse hotspot mask.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np


DEFAULT_DATA_ROOT = Path("/ocean/projects/phy260012p/omacias/Data_for_IceCube_Population_Project")
DEFAULT_SOURCE_SIM_DIR = DEFAULT_DATA_ROOT / "Sims" / "TrainingData_Augmented_200k"


def _nonnegative_float(value: str) -> float:
    fvalue = float(value)
    if fvalue < 0.0:
        raise argparse.ArgumentTypeError("value must be >= 0")
    return fvalue


def _format_threshold_tag(value: float) -> str:
    text = format(float(value), ".6g")
    text = text.replace("-", "m").replace(".", "p").replace("+", "")
    return f"mu{text}"


def _find_maps_path(sim_dir: Path) -> Path:
    maps_zarr = sim_dir / "maps_counts.zarr"
    maps_npy = sim_dir / "maps_counts.npy"
    if maps_zarr.exists():
        return maps_zarr
    if maps_npy.exists():
        return maps_npy
    raise FileNotFoundError(f"Could not find maps_counts.zarr or maps_counts.npy in {sim_dir}")


def _find_source_catalog_path(sim_dir: Path) -> Path:
    candidates = [
        sim_dir / "truth_source_catalog.npz",
        sim_dir / "source_truth_catalog.npz",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Could not find truth_source_catalog.npz in {sim_dir}. "
        "Regenerate or merge the bank with source-catalog export enabled first."
    )


def _remove_path(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.is_dir():
        shutil.rmtree(path)


def _paths_resolve_same(src: Path, dst: Path) -> bool:
    try:
        return src.expanduser().resolve() == dst.expanduser().resolve()
    except FileNotFoundError:
        return False


def _safe_link(src: Path, dst: Path, *, overwrite: bool) -> None:
    if dst.exists() or dst.is_symlink():
        if _paths_resolve_same(src, dst):
            return
        if not overwrite:
            raise FileExistsError(f"Refusing to overwrite existing path: {dst}")
        _remove_path(dst)
    dst.symlink_to(src, target_is_directory=src.is_dir())


def _write_sparse_truth_from_source_catalog(
    *,
    source_catalog_path: Path,
    truth_out_path: Path,
    threshold: float,
) -> Dict[str, Any]:
    with np.load(source_catalog_path, allow_pickle=False) as z:
        for key in ("indptr", "indices", "values"):
            if key not in z:
                raise KeyError(f"source catalog missing key '{key}': {source_catalog_path}")
        indptr = np.asarray(z["indptr"], dtype=np.int64)
        pix_all = np.asarray(z["indices"], dtype=np.int64)
        val_all = np.asarray(z["values"], dtype=np.float32)
        nside = int(np.asarray(z["nside"]).reshape(-1)[0]) if "nside" in z else None
        npix = int(np.asarray(z["npix"]).reshape(-1)[0]) if "npix" in z else None
        nest = bool(np.asarray(z["nest"]).reshape(-1)[0]) if "nest" in z else None
        value_kind = (
            str(np.asarray(z["value_kind"]).reshape(-1)[0])
            if "value_kind" in z
            else "source_expected_counts_total"
        )
        source_store_min = (
            float(np.asarray(z["source_store_min_expected_counts"]).reshape(-1)[0])
            if "source_store_min_expected_counts" in z
            else 0.0
        )
        catalog_semantics = (
            str(np.asarray(z["catalog_semantics"]).reshape(-1)[0])
            if "catalog_semantics" in z
            else "unspecified"
        )

    n_sims = int(indptr.size - 1)
    if n_sims <= 0:
        raise ValueError("source catalog implies zero simulations")

    truth_indptr = [0]
    truth_indices: list[int] = []
    truth_values: list[float] = []
    retained_sources_per_map = np.zeros((n_sims,), dtype=np.int32)
    retained_pixels_per_map = np.zeros((n_sims,), dtype=np.int32)

    for sim_idx in range(n_sims):
        a = int(indptr[sim_idx])
        b = int(indptr[sim_idx + 1])
        if b <= a:
            truth_indptr.append(len(truth_indices))
            continue

        pix = pix_all[a:b]
        vals = val_all[a:b]
        keep = vals >= float(threshold)
        retained_sources_per_map[sim_idx] = int(np.count_nonzero(keep))
        if not np.any(keep):
            truth_indptr.append(len(truth_indices))
            continue

        pix = pix[keep]
        vals = np.asarray(vals[keep], dtype=np.float32)

        order = np.argsort(pix, kind="mergesort")
        pix_sorted = pix[order]
        vals_sorted = vals[order]
        uniq_pix, first_idx = np.unique(pix_sorted, return_index=True)
        agg_vals = np.add.reduceat(vals_sorted.astype(np.float64), first_idx).astype(np.float32)

        order_desc = np.argsort(agg_vals.astype(np.float64))[::-1]
        uniq_pix = uniq_pix[order_desc]
        agg_vals = agg_vals[order_desc]

        retained_pixels_per_map[sim_idx] = int(uniq_pix.size)
        truth_indices.extend(uniq_pix.astype(np.uint32).tolist())
        truth_values.extend(agg_vals.astype(np.float32).tolist())
        truth_indptr.append(len(truth_indices))

    np.savez_compressed(
        truth_out_path,
        indptr=np.asarray(truth_indptr, dtype=np.int64),
        indices=np.asarray(truth_indices, dtype=np.uint32),
        values=np.asarray(truth_values, dtype=np.float32),
        nside=np.int64(nside if nside is not None else -1),
        npix=np.int64(npix if npix is not None else -1),
        nest=np.bool_(False if nest is None else nest),
        source_count_threshold=np.float32(threshold),
        source_catalog_path=np.asarray(str(source_catalog_path)),
        source_catalog_value_kind=np.asarray(value_kind),
        source_store_min_expected_counts=np.float32(source_store_min),
        catalog_semantics=np.asarray(catalog_semantics),
        truth_construction_mode=np.asarray("per_source_threshold_then_pixel_union"),
    )

    return {
        "n_sims": int(n_sims),
        "positive_pixels_total": int(len(truth_indices)),
        "positive_maps": int(np.count_nonzero(retained_pixels_per_map > 0)),
        "retained_sources_per_map_mean": float(np.mean(retained_sources_per_map)),
        "retained_sources_per_map_p90": float(np.percentile(retained_sources_per_map, 90)),
        "retained_pixels_per_map_mean": float(np.mean(retained_pixels_per_map)),
        "retained_pixels_per_map_median": float(np.median(retained_pixels_per_map)),
        "retained_pixels_per_map_p90": float(np.percentile(retained_pixels_per_map, 90)),
        "retained_pixels_nonzero_fraction": float(np.mean(retained_pixels_per_map > 0)),
    }


def _build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Materialize thresholded truth_hotspot_sparse.npz from source-catalog truth"
    )
    p.add_argument("--source-sim-dir", type=Path, default=DEFAULT_SOURCE_SIM_DIR)
    p.add_argument("--outdir", type=Path, default=None)
    p.add_argument("--min-source-expected-counts", type=_nonnegative_float, required=True)
    p.add_argument("--overwrite", action=argparse.BooleanOptionalAction, default=False)
    return p


def _load_existing_payload(meta_out_path: Path) -> Optional[Dict[str, Any]]:
    if not meta_out_path.exists():
        return None
    try:
        return json.loads(meta_out_path.read_text(encoding="utf-8"))
    except Exception:
        return None


def main() -> None:
    args = _build_argparser().parse_args()
    source_sim_dir = args.source_sim_dir.expanduser().resolve()
    threshold = float(args.min_source_expected_counts)
    threshold_tag = _format_threshold_tag(threshold)
    outdir = (
        args.outdir.expanduser().resolve()
        if args.outdir is not None
        else source_sim_dir.parent / f"{source_sim_dir.name}_source_threshold_{threshold_tag}"
    )

    if not source_sim_dir.exists():
        raise FileNotFoundError(f"Missing source sim dir: {source_sim_dir}")

    source_catalog_path = _find_source_catalog_path(source_sim_dir)
    maps_path = _find_maps_path(source_sim_dir)
    theta_path = source_sim_dir / "theta.csv"
    meta_path = source_sim_dir / "meta.json"
    if not theta_path.exists():
        raise FileNotFoundError(f"Missing theta.csv in {source_sim_dir}")

    outdir.mkdir(parents=True, exist_ok=True)
    truth_out_path = outdir / "truth_hotspot_sparse.npz"
    meta_out_path = outdir / "source_threshold_truth_meta.json"

    link_targets = {
        maps_path.name: maps_path,
        theta_path.name: theta_path,
        source_catalog_path.name: source_catalog_path,
    }
    if meta_path.exists():
        link_targets[meta_path.name] = meta_path

    for name, src in link_targets.items():
        _safe_link(src, outdir / name, overwrite=bool(args.overwrite))

    existing_payload = _load_existing_payload(meta_out_path)
    if (
        existing_payload is not None
        and truth_out_path.exists()
        and not bool(args.overwrite)
        and str(existing_payload.get("source_sim_dir")) == str(source_sim_dir)
        and float(existing_payload.get("min_source_expected_counts")) == float(threshold)
    ):
        print(json.dumps(existing_payload, indent=2))
        return

    if truth_out_path.exists() and not bool(args.overwrite):
        raise FileExistsError(f"Refusing to overwrite existing truth file: {truth_out_path}")
    if truth_out_path.exists():
        _remove_path(truth_out_path)
    if meta_out_path.exists():
        if not bool(args.overwrite):
            raise FileExistsError(f"Refusing to overwrite existing metadata file: {meta_out_path}")
        _remove_path(meta_out_path)

    t0 = time.time()
    summary = _write_sparse_truth_from_source_catalog(
        source_catalog_path=source_catalog_path,
        truth_out_path=truth_out_path,
        threshold=threshold,
    )
    elapsed_seconds = float(time.time() - t0)

    payload = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_sim_dir": str(source_sim_dir),
        "outdir": str(outdir),
        "maps_path": str(maps_path),
        "theta_path": str(theta_path),
        "source_catalog_path": str(source_catalog_path),
        "truth_hotspot_sparse_path": str(truth_out_path),
        "trainer_truth_sparse_path": str(truth_out_path),
        "min_source_expected_counts": float(threshold),
        "threshold_tag": threshold_tag,
        "elapsed_seconds": elapsed_seconds,
        "summary": summary,
    }
    meta_out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
