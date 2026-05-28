#!/usr/bin/env python3
"""Chunked CPU driver for the Capel-wide simulation bank.

This replaces the notebook-only workflow in `05_generate_sims_capel_wide_driver.ipynb`
with a Slurm-friendly command line interface that can:

1. Generate one simulation chunk at a time under `<outdir>/chunks/chunk_XXXXX/`
2. Merge completed chunks back into a single final bank in `<outdir>/`

The chunked layout is designed for HPC job arrays, where each array task handles one
independent chunk. Seeds are tied to the *global* simulation id so results are stable
even if the chunk size changes.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import math
import os
import shutil
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = Path("/mnt/my-ssd/Data_for_IceCube_Population_Project")
DEFAULT_REAL_MAPS_NPZ = DEFAULT_DATA_ROOT / "Results" / "icecube10y_counts_maps.npz"
DEFAULT_OUTDIR = DEFAULT_DATA_ROOT / "Sims" / "Capel_wide_200k"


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


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _append_project_src(project_root: Path) -> None:
    src_path = (project_root / "src").resolve()
    src_str = str(src_path)
    if src_str not in sys.path:
        sys.path.insert(0, src_str)


def _load_project_modules(project_root: Path):
    _append_project_src(project_root)
    data_to_maps = importlib.import_module("data_to_maps")
    simlib = importlib.import_module("generate_sims_capel_wide")
    return data_to_maps, simlib


def _resolve_chunk_index(chunk_index_arg: Optional[int]) -> int:
    if chunk_index_arg is not None:
        return int(chunk_index_arg)
    env_value = os.environ.get("SLURM_ARRAY_TASK_ID")
    if env_value is None:
        raise ValueError("chunk_index was not provided and SLURM_ARRAY_TASK_ID is not set.")
    return int(env_value)


def _chunk_count(total_sims: int, chunk_size: int) -> int:
    return int(math.ceil(int(total_sims) / int(chunk_size)))


def _chunk_bounds(total_sims: int, chunk_size: int, chunk_index: int) -> Tuple[int, int]:
    if chunk_index < 0:
        raise ValueError("chunk_index must be >= 0")
    start = int(chunk_index) * int(chunk_size)
    stop = min(start + int(chunk_size), int(total_sims))
    if start >= int(total_sims):
        raise ValueError(
            f"chunk_index={chunk_index} is out of range for total_sims={total_sims}, chunk_size={chunk_size}"
        )
    return start, stop


def _chunk_dir(outdir: Path, chunk_index: int) -> Path:
    return outdir / "chunks" / f"chunk_{chunk_index:05d}"


def _maps_filename(output_format: str) -> str:
    return "maps_counts.zarr" if output_format == "zarr" else "maps_counts.npy"


def _chunk_paths(
    chunk_dir: Path,
    output_format: str,
    truth_store: bool,
    truth_source_store: bool = False,
) -> Dict[str, Path]:
    paths = {
        "maps_counts": chunk_dir / _maps_filename(output_format),
        "theta_csv": chunk_dir / "theta.csv",
        "meta": chunk_dir / "meta.json",
    }
    if truth_store:
        paths["truth_hotspot_sparse"] = chunk_dir / "truth_hotspot_sparse.npz"
    if truth_source_store:
        paths["truth_source_catalog"] = chunk_dir / "truth_source_catalog.npz"
    return paths


def _chunk_is_complete(
    chunk_dir: Path,
    output_format: str,
    truth_store: bool,
    truth_source_store: bool = False,
) -> bool:
    paths = _chunk_paths(chunk_dir, output_format, truth_store, truth_source_store)
    return all(path.exists() for path in paths.values())


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _open_output_array(
    *,
    path: Path,
    output_format: str,
    shape: Tuple[int, int, int],
    zarr_chunk_sims: int,
):
    if output_format == "npy":
        return np.lib.format.open_memmap(path, mode="w+", dtype=np.int32, shape=shape)

    try:
        import zarr  # type: ignore
    except Exception as exc:  # pragma: no cover - dependency availability is environment-specific
        raise ImportError("zarr is required when output_format='zarr'.") from exc

    compressor = None
    try:
        from numcodecs import Blosc  # type: ignore

        compressor = Blosc(cname="zstd", clevel=5, shuffle=Blosc.BITSHUFFLE)
    except Exception:
        compressor = None

    chunks = (max(1, int(zarr_chunk_sims)), int(shape[1]), int(shape[2]))
    try:
        return zarr.open(
            str(path),
            mode="w",
            shape=shape,
            chunks=chunks,
            dtype=np.uint32,
            compressor=compressor,
        )
    except TypeError:
        return zarr.open(
            str(path),
            mode="w",
            shape=shape,
            chunks=chunks,
            dtype=np.uint32,
        )


def _open_input_array(path: Path):
    if path.suffix == ".npy":
        return np.load(path, mmap_mode="r")

    try:
        import zarr  # type: ignore
    except Exception as exc:  # pragma: no cover - dependency availability is environment-specific
        raise ImportError("zarr is required to read maps_counts.zarr.") from exc

    obj = zarr.open(str(path), mode="r")
    if hasattr(obj, "keys") and "maps_counts" in obj:
        obj = obj["maps_counts"]
    return obj


def _copy_maps_in_batches(src, dst, dst_start: int, batch_sims: int) -> None:
    n_local = int(src.shape[0])
    for local_start in range(0, n_local, int(batch_sims)):
        local_stop = min(local_start + int(batch_sims), n_local)
        dst[dst_start + local_start : dst_start + local_stop] = np.asarray(src[local_start:local_stop])


def _count_csv_rows(path: Path) -> Tuple[List[str], int]:
    with path.open("r", newline="", encoding="utf-8") as fin:
        reader = csv.DictReader(fin)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        count = sum(1 for _ in reader)
        return list(reader.fieldnames), int(count)


def _ordered_union(field_groups: Sequence[Sequence[str]]) -> List[str]:
    out: List[str] = []
    for fields in field_groups:
        for field in fields:
            if field not in out:
                out.append(field)
    return out


def _normalize_theta_row(row: Dict[str, str], source_kind: str) -> Dict[str, str]:
    out = dict(row)
    if source_kind == "prepend":
        if "global_sim_id" not in out and "sim_id" in out:
            out["global_sim_id"] = out["sim_id"]
        out.setdefault("chunk_index", "")
        out.setdefault("chunk_local_sim_id", "")
        out.setdefault("theta_seed", "")
    return out


def _merge_sparse_npz_records(
    source_records: Sequence[Dict[str, Any]],
    *,
    path_key: str,
    final_path: Path,
) -> Optional[Path]:
    expected = [rec.get(path_key) for rec in source_records]
    if not any(path is not None for path in expected):
        return None

    if any(path is None or not Path(path).exists() for path in expected):
        raise FileNotFoundError(
            f"Expected {path_key} for every source record, but at least one is missing."
        )

    indptr_merged: List[int] = [0]
    indices_parts: List[np.ndarray] = []
    values_parts: List[np.ndarray] = []
    extra_fields: Dict[str, np.ndarray] = {}

    for rec in source_records:
        path = Path(rec[path_key])
        with np.load(path, allow_pickle=False) as sparse_npz:
            indptr = np.asarray(sparse_npz["indptr"], dtype=np.int64)
            indices = np.asarray(sparse_npz["indices"])
            values = np.asarray(sparse_npz["values"], dtype=np.float32)
            nnz_offset = int(indptr_merged[-1])
            indptr_merged.extend((indptr[1:] + nnz_offset).tolist())
            indices_parts.append(indices)
            values_parts.append(values)

            for key in sparse_npz.files:
                if key in {"indptr", "indices", "values"}:
                    continue
                value = np.asarray(sparse_npz[key])
                if key not in extra_fields:
                    extra_fields[key] = value
                    continue
                if not np.array_equal(extra_fields[key], value):
                    raise ValueError(
                        f"Sparse-truth metadata mismatch for key '{key}' while merging {path_key}: "
                        f"{path}"
                    )

    payload: Dict[str, np.ndarray] = {
        "indptr": np.asarray(indptr_merged, dtype=np.int64),
        "indices": (
            np.concatenate(indices_parts)
            if indices_parts
            else np.asarray([], dtype=np.uint32)
        ),
        "values": (
            np.concatenate(values_parts)
            if values_parts
            else np.asarray([], dtype=np.float32)
        ),
    }
    payload.update(extra_fields)
    np.savez_compressed(final_path, **payload)
    return final_path


def _build_real_map_metadata(data_to_maps, real_maps_npz: Path) -> Dict[str, Any]:
    real_maps_npz = real_maps_npz.expanduser().resolve()
    return data_to_maps.read_real_map_metadata(real_maps_npz)


def _build_sim_cfg(simlib, args: argparse.Namespace, real_maps_npz: Path, real_meta: Dict[str, Any], n_sims: int):
    sim_cfg = simlib.SmokeSimConfig(
        n_sims=int(n_sims),
        seed=int(args.seed_base),
        nside=int(args.nside),
        nest=bool(args.nest),
        output_format=str(args.output_format),
        zarr_chunk_sims=int(args.zarr_chunk_sims),
        truth_store=bool(args.truth_store),
        truth_topk=(None if args.truth_topk < 0 else int(args.truth_topk)),
        truth_min_expected_counts=float(args.truth_min_expected_counts),
        time_years=float(real_meta["livetime_years_total"]),
        energy_edges_GeV=tuple(np.asarray(real_meta["E_edges_GeV"], dtype=float).tolist()),
        real_maps_npz=str(real_maps_npz),
        enforce_match_real_maps=True,
        sources_to_draw=int(args.sources_to_draw),
        energy_grid_per_decade=int(args.energy_grid_per_decade),
        reco_batch_size=int(args.reco_batch_size),
        astro_psf_mode=str(args.astro_psf_mode),
        fixed_psf_sigma_deg=float(args.fixed_psf_sigma_deg),
        atmo_psf_mode=str(args.atmo_psf_mode),
        conventional_model=str(args.conventional_model),
        include_prompt=bool(args.include_prompt),
    )
    return sim_cfg


def _run_sanity_check_if_requested(simlib, sim_cfg) -> None:
    report = simlib.run_sanity_checks(
        energy_edges_GeV=np.asarray(sim_cfg.energy_edges_GeV, dtype=float),
        nside_quick=16,
        sources_to_draw_quick=300,
        time_years_quick=1.0,
        rng_seed=123,
    )
    print("[sanity]", report)


def run_chunk(args: argparse.Namespace) -> int:
    project_root = Path(args.project_root).expanduser().resolve()
    outdir = Path(args.outdir).expanduser().resolve()
    real_maps_npz = Path(args.real_maps_npz).expanduser().resolve()
    chunk_index = _resolve_chunk_index(args.chunk_index)
    total_sims = int(args.total_sims)
    chunk_size = int(args.chunk_size)
    global_sim_id_offset = int(args.global_sim_id_offset)
    local_start, local_stop = _chunk_bounds(total_sims=total_sims, chunk_size=chunk_size, chunk_index=chunk_index)
    start = int(global_sim_id_offset + local_start)
    stop = int(global_sim_id_offset + local_stop)
    local_n_sims = int(local_stop - local_start)
    n_chunks = _chunk_count(total_sims=total_sims, chunk_size=chunk_size)

    data_to_maps, simlib = _load_project_modules(project_root)
    simlib._require_sim_deps()

    real_meta = _build_real_map_metadata(data_to_maps, real_maps_npz)
    sim_cfg = _build_sim_cfg(simlib, args, real_maps_npz, real_meta, n_sims=local_n_sims)
    prior_cfg = simlib.TightPriorConfig()
    truth_source_store = bool(args.truth_source_store)
    truth_source_min_expected_counts = float(args.truth_source_min_expected_counts)

    chunk_dir = _chunk_dir(outdir, chunk_index)
    paths = _chunk_paths(
        chunk_dir,
        sim_cfg.output_format,
        sim_cfg.truth_store,
        truth_source_store,
    )

    if (
        _chunk_is_complete(
            chunk_dir,
            sim_cfg.output_format,
            sim_cfg.truth_store,
            truth_source_store,
        )
        and args.skip_existing
    ):
        print(f"[chunk {chunk_index}] already complete at {chunk_dir}; skipping.")
        print(json.dumps({k: str(v) for k, v in paths.items()}, indent=2))
        return 0

    if chunk_dir.exists():
        if args.overwrite_chunk or args.skip_existing:
            if args.skip_existing and not args.overwrite_chunk:
                print(f"[chunk {chunk_index}] found incomplete chunk directory at {chunk_dir}; regenerating it.")
            shutil.rmtree(chunk_dir)
        else:
            raise FileExistsError(
                f"Chunk directory already exists: {chunk_dir}\n"
                "Use --overwrite-chunk to replace it or --skip-existing to reuse completed chunks."
            )

    chunk_dir.mkdir(parents=True, exist_ok=True)

    if args.run_sanity_check:
        _run_sanity_check_if_requested(simlib, sim_cfg)

    energy_edges = np.asarray(sim_cfg.energy_edges_GeV, dtype=float)
    if energy_edges.ndim != 1 or energy_edges.size < 2:
        raise ValueError("energy_edges_GeV must be 1D with at least two edges.")

    b_bins = int(energy_edges.size - 1)
    if b_bins != 5:
        raise ValueError(f"DeepHpx compatibility requires exactly 5 reconstructed-energy bins; got {b_bins}.")
    npix = int(12 * int(sim_cfg.nside) * int(sim_cfg.nside))

    maps_out = _open_output_array(
        path=paths["maps_counts"],
        output_format=sim_cfg.output_format,
        shape=(local_n_sims, b_bins, npix),
        zarr_chunk_sims=sim_cfg.zarr_chunk_sims,
    )

    truth_indptr: List[int] = [0]
    truth_indices: List[int] = []
    truth_values: List[float] = []
    truth_source_indptr: List[int] = [0]
    truth_source_indices: List[int] = []
    truth_source_values: List[float] = []

    atmo_cfg = simlib.AtmosphereConfig(
        nside=int(sim_cfg.nside),
        time_years=float(sim_cfg.time_years),
        energy_bin_edges_GeV=energy_edges,
        conventional_model=str(sim_cfg.conventional_model),
        include_prompt=bool(sim_cfg.include_prompt),
        psf_mode=str(sim_cfg.atmo_psf_mode),
    )
    atmo = simlib.make_atmo_expected_counts_maps(atmo_cfg)
    cosmo = simlib.CosmologyGrid()

    fieldnames = [
        "sim_id",
        "global_sim_id",
        "chunk_index",
        "chunk_local_sim_id",
        "theta_seed",
        "n0_Mpc3",
        "log10_n0",
        "L_TeV_s",
        "log10_L_TeV_s",
        "L_erg_s",
        "gamma",
        "p1",
        "p2",
        "zc",
        "seed_catalog",
        "seed_astro",
        "seed_atmo",
        "expected_astro_total",
        "expected_atmo_total",
        "astro_events_total",
        "astro_events_kept",
        "atmo_events_total",
        "atmo_events_kept",
    ]

    progress_every = max(1, min(100, local_n_sims // 10 if local_n_sims >= 10 else 1))
    wall_t0 = time.time()
    started_utc = _utc_now()

    with paths["theta_csv"].open("w", newline="", encoding="utf-8") as fcsv:
        writer = csv.DictWriter(fcsv, fieldnames=fieldnames)
        writer.writeheader()

        for chunk_local_sim_id, global_sim_id in enumerate(range(start, stop)):
            theta_seed = int(args.seed_base) + int(global_sim_id)
            theta_rng = np.random.default_rng(theta_seed)
            th = simlib.sample_theta(theta_rng, prior_cfg)

            emin = float(energy_edges[0])
            emax = float(energy_edges[-1])
            spec = simlib.SpectrumParams(
                gamma=float(th["gamma"]),
                Emin=emin,
                Emax=emax,
                L=float(th["L_erg_s"]),
            )

            fz_fn = (
                lambda zz, _p1=th["p1"], _p2=th["p2"], _zc=th["zc"]:
                simlib.fz_capel(zz, _p1, _p2, _zc, normalize=True)
            )
            pop = simlib.PopulationParams(n0=float(th["n0_Mpc3"]), fz_fn=fz_fn)

            seed_catalog = 10_000_000 + int(global_sim_id)
            seed_astro = 20_000_000 + int(global_sim_id)
            seed_atmo = 30_000_000 + int(global_sim_id)

            astro_cfg = simlib.AstroConfig(
                time_years=float(sim_cfg.time_years),
                nside=int(sim_cfg.nside),
                psf_mode=str(sim_cfg.astro_psf_mode),
                fixed_psf_sigma_deg=float(sim_cfg.fixed_psf_sigma_deg),
                sources_to_draw=int(sim_cfg.sources_to_draw),
                energy_grid_per_decade=int(sim_cfg.energy_grid_per_decade),
                energy_bin_edges_GeV=energy_edges,
                scale_to_full_population=True,
                rng_seed_catalog=seed_catalog,
            )

            astro = simlib.make_expected_counts_maps(spec=spec, pop=pop, cosmo=cosmo, cfg=astro_cfg)
            astro_counts = simlib.poissonize_astro_reco(
                astro,
                reco_energy_edges_GeV=energy_edges,
                rng_seed=seed_astro,
                batch_size=int(sim_cfg.reco_batch_size),
            )
            atmo_counts = simlib.poissonize_atmo_reco(
                atmo,
                reco_energy_edges_GeV=energy_edges,
                rng_seed=seed_atmo,
                batch_size=int(sim_cfg.reco_batch_size),
            )

            total = (
                np.asarray(astro_counts["maps_counts_reco"], dtype=np.int32)
                + np.asarray(atmo_counts["maps_counts_reco"], dtype=np.int32)
            )
            if total.shape != (b_bins, npix):
                raise RuntimeError(f"Unexpected map shape {total.shape}; expected {(b_bins, npix)}")

            truth_hotspot = None
            if sim_cfg.truth_store:
                truth_hotspot = np.asarray(astro["maps_mean_prepsf"], dtype=np.float64).sum(axis=0)

            source_truth_pixels = None
            source_truth_values_arr = None
            if truth_source_store:
                source_truth_pixels_raw = astro.get("pix_src")
                if source_truth_pixels_raw is not None:
                    source_truth_pixels = np.asarray(source_truth_pixels_raw, dtype=np.int64)
                else:
                    if "ra" not in astro or "dec" not in astro:
                        raise KeyError(
                            "Astro catalog is missing both 'pix_src' and the fallback 'ra'/'dec' arrays needed "
                            "to build truth_source_catalog.npz."
                        )
                    import healpy as hp  # type: ignore

                    source_ra = np.asarray(astro["ra"], dtype=np.float64)
                    source_dec = np.asarray(astro["dec"], dtype=np.float64)
                    source_theta = (np.pi / 2.0) - source_dec
                    source_truth_pixels = hp.ang2pix(
                        int(sim_cfg.nside),
                        source_theta,
                        source_ra,
                    ).astype(np.int64, copy=False)
                source_truth_values_arr = (
                    np.asarray(astro["mu_per_bin"], dtype=np.float64).sum(axis=1)
                    * float(astro.get("scale_factor", 1.0))
                )
                keep_sources = source_truth_values_arr >= truth_source_min_expected_counts
                source_truth_pixels = source_truth_pixels[keep_sources]
                source_truth_values_arr = np.asarray(
                    source_truth_values_arr[keep_sources],
                    dtype=np.float32,
                )

            if sim_cfg.nest:
                import healpy as hp  # type: ignore

                total = np.stack([hp.reorder(total[b], r2n=True) for b in range(b_bins)], axis=0).astype(
                    np.int32,
                    copy=False,
                )
                if truth_hotspot is not None:
                    truth_hotspot = hp.reorder(truth_hotspot, r2n=True).astype(np.float64, copy=False)
                if source_truth_pixels is not None:
                    source_truth_pixels = hp.ring2nest(
                        int(sim_cfg.nside),
                        source_truth_pixels.astype(np.int64, copy=False),
                    ).astype(np.int64, copy=False)

            if sim_cfg.output_format == "npy":
                maps_out[chunk_local_sim_id] = total
            else:
                if np.any(total < 0):
                    raise RuntimeError("Counts map contains negative values; cannot store as uint32 in zarr.")
                maps_out[chunk_local_sim_id] = np.asarray(total, dtype=np.uint32)

            if truth_hotspot is not None:
                idx = np.flatnonzero(truth_hotspot >= float(sim_cfg.truth_min_expected_counts))
                if idx.size > 0:
                    vals = truth_hotspot[idx]
                    topk = sim_cfg.truth_topk
                    if topk is not None and int(topk) > 0 and idx.size > int(topk):
                        sel = np.argpartition(vals, -int(topk))[-int(topk):]
                        idx = idx[sel]
                        vals = vals[sel]
                        order = np.argsort(vals)[::-1]
                        idx = idx[order]
                        vals = vals[order]
                    truth_indices.extend(idx.astype(np.int64).tolist())
                    truth_values.extend(vals.astype(np.float32).tolist())
                truth_indptr.append(len(truth_indices))

            if source_truth_pixels is not None and source_truth_values_arr is not None:
                if source_truth_pixels.size > 0:
                    order = np.argsort(source_truth_values_arr.astype(np.float64))[::-1]
                    source_truth_pixels = source_truth_pixels[order]
                    source_truth_values_arr = source_truth_values_arr[order]
                    truth_source_indices.extend(source_truth_pixels.astype(np.uint32).tolist())
                    truth_source_values.extend(source_truth_values_arr.astype(np.float32).tolist())
                truth_source_indptr.append(len(truth_source_indices))

            writer.writerow(
                {
                    "sim_id": int(global_sim_id),
                    "global_sim_id": int(global_sim_id),
                "chunk_index": int(chunk_index),
                "chunk_local_sim_id": int(chunk_local_sim_id),
                "theta_seed": int(theta_seed),
                    "n0_Mpc3": th["n0_Mpc3"],
                    "log10_n0": th["log10_n0"],
                    "L_TeV_s": th["L_TeV_s"],
                    "log10_L_TeV_s": th["log10_L_TeV_s"],
                    "L_erg_s": th["L_erg_s"],
                    "gamma": th["gamma"],
                    "p1": th["p1"],
                    "p2": th["p2"],
                    "zc": th["zc"],
                    "seed_catalog": int(seed_catalog),
                    "seed_astro": int(seed_astro),
                    "seed_atmo": int(seed_atmo),
                    "expected_astro_total": float(np.asarray(astro["maps_mean_prepsf"]).sum()),
                    "expected_atmo_total": float(np.asarray(atmo["maps_mean_prepsf"]).sum()),
                    "astro_events_total": int(astro_counts["n_events_total"]),
                    "astro_events_kept": int(astro_counts["n_events_kept"]),
                    "atmo_events_total": int(atmo_counts["n_events_total"]),
                    "atmo_events_kept": int(atmo_counts["n_events_kept"]),
                }
            )

            done = int(chunk_local_sim_id) + 1
            if done == local_n_sims or done % progress_every == 0:
                elapsed = time.time() - wall_t0
                rate = done / max(elapsed, 1e-9)
                print(
                    f"[chunk {chunk_index}] {done}/{local_n_sims} sims complete "
                    f"(global {global_sim_id}, {rate:.3f} sims/s)"
                )

    if sim_cfg.output_format == "npy":
        maps_out.flush()

    truth_sparse_written = None
    if sim_cfg.truth_store:
        truth_sparse_written = paths["truth_hotspot_sparse"]
        np.savez_compressed(
            truth_sparse_written,
            indptr=np.asarray(truth_indptr, dtype=np.int64),
            indices=np.asarray(truth_indices, dtype=np.int64),
            values=np.asarray(truth_values, dtype=np.float32),
            nside=np.int64(sim_cfg.nside),
            npix=np.int64(npix),
            nest=np.bool_(sim_cfg.nest),
        )

    truth_source_catalog_written = None
    if truth_source_store:
        truth_source_catalog_written = paths["truth_source_catalog"]
        np.savez_compressed(
            truth_source_catalog_written,
            indptr=np.asarray(truth_source_indptr, dtype=np.int64),
            indices=np.asarray(truth_source_indices, dtype=np.uint32),
            values=np.asarray(truth_source_values, dtype=np.float32),
            nside=np.int64(sim_cfg.nside),
            npix=np.int64(npix),
            nest=np.bool_(sim_cfg.nest),
            value_kind=np.asarray("source_expected_counts_total"),
            source_store_min_expected_counts=np.float32(truth_source_min_expected_counts),
            scale_factor_applied=np.bool_(True),
        )

    elapsed_seconds = float(time.time() - wall_t0)
    sim_cfg_payload = asdict(sim_cfg)
    sim_cfg_payload.update(
        {
            "truth_source_store": bool(truth_source_store),
            "truth_source_min_expected_counts": float(truth_source_min_expected_counts),
        }
    )
    meta = {
        "sim_cfg": sim_cfg_payload,
        "prior": asdict(prior_cfg),
        "uses_reco_energy_smearing": True,
        "livetime_years_total": float(sim_cfg.time_years),
        "livetime_days_total": float(sim_cfg.time_years * 365.25),
        "paths": {
            "maps_counts": str(paths["maps_counts"]),
            "theta_csv": str(paths["theta_csv"]),
            "truth_hotspot_sparse": (str(truth_sparse_written) if truth_sparse_written is not None else None),
            "truth_source_catalog": (
                str(truth_source_catalog_written)
                if truth_source_catalog_written is not None
                else None
            ),
        },
        "derived": {
            "B": int(b_bins),
            "npix": int(npix),
            "nside": int(sim_cfg.nside),
            "energy_edges_GeV": energy_edges.tolist(),
            "nest": bool(sim_cfg.nest),
        },
        "reco_pipeline": {
            "uses_reco_energy_smearing": True,
            "irf_method": "R2021IRF.sample_energy",
            "no_additional_psf_jitter": True,
        },
        "real_maps_match": {
            "real_maps_npz": str(real_maps_npz),
            "livetime_days_total": float(real_meta["livetime_days_total"]),
            "livetime_years_total": float(real_meta["livetime_years_total"]),
            "seasons_found": [str(s) for s in np.asarray(real_meta["seasons_found"]).tolist()],
            "season_livetime_days": np.asarray(real_meta["season_livetime_days"], dtype=float).tolist(),
            "energy_edges_match_exact": True,
            "nside_match": bool(int(sim_cfg.nside) == int(real_meta["nside"])),
            "nest_match": bool(bool(sim_cfg.nest) == bool(real_meta["nest"])),
            "mismatches_when_not_enforced": {},
        },
        "chunk": {
            "chunk_index": int(chunk_index),
            "n_chunks_total": int(n_chunks),
            "chunk_size_requested": int(chunk_size),
            "local_chunk_sim_start": int(local_start),
            "local_chunk_sim_stop": int(local_stop),
            "global_sim_id_start": int(start),
            "global_sim_id_stop": int(stop),
            "global_sim_id_count": int(local_n_sims),
            "total_sims_requested": int(total_sims),
            "global_sim_id_offset": int(global_sim_id_offset),
            "theta_seed_base": int(args.seed_base),
            "seed_formula": {
                "theta_seed": "seed_base + global_sim_id",
                "seed_catalog": "10_000_000 + global_sim_id",
                "seed_astro": "20_000_000 + global_sim_id",
                "seed_atmo": "30_000_000 + global_sim_id",
            },
        },
        "generation": {
            "started_utc": started_utc,
            "elapsed_seconds": elapsed_seconds,
            "sims_per_second": (float(local_n_sims) / elapsed_seconds if elapsed_seconds > 0 else None),
            "project_root": str(project_root),
            "hostname": os.uname().nodename if hasattr(os, "uname") else None,
        },
        "notes": {
            "L_units": "We sample L in TeV/s (Capel Table II), convert to erg/s for the map generator.",
            "evolution": "Uses Capel Eq.(4): (1+z)^p1 / (1+z/zc)^p2, normalized to f(0)=1.",
            "output_format": f"Chunk maps are stored as {_maps_filename(sim_cfg.output_format)}.",
        },
    }
    _write_json(paths["meta"], meta)

    print(
        json.dumps(
            {
                "chunk_index": int(chunk_index),
                "chunk_dir": str(chunk_dir),
                "global_sim_id_start": int(start),
                "global_sim_id_stop": int(stop),
                "paths": {k: str(v) for k, v in paths.items()},
            },
            indent=2,
        )
    )
    return 0


def merge_chunks(args: argparse.Namespace) -> int:
    outdir = Path(args.outdir).expanduser().resolve()
    chunks_root = outdir / "chunks"
    if not chunks_root.exists():
        raise FileNotFoundError(f"Chunk directory does not exist: {chunks_root}")

    prepend_sim_dir = Path(args.prepend_sim_dir).expanduser().resolve() if args.prepend_sim_dir is not None else None
    if prepend_sim_dir is not None and prepend_sim_dir == outdir:
        raise ValueError("prepend_sim_dir must be different from outdir to avoid overwriting the source bank.")

    chunk_dirs = sorted(path for path in chunks_root.iterdir() if path.is_dir() and path.name.startswith("chunk_"))
    if not chunk_dirs:
        raise FileNotFoundError(f"No chunk directories found under: {chunks_root}")

    prepend_record = None
    prepend_count = 0
    source_records = []
    if prepend_sim_dir is not None:
        prepend_meta_path = prepend_sim_dir / "meta.json"
        prepend_theta_path = prepend_sim_dir / "theta.csv"
        prepend_maps_path_zarr = prepend_sim_dir / "maps_counts.zarr"
        prepend_maps_path_npy = prepend_sim_dir / "maps_counts.npy"
        prepend_maps_path = prepend_maps_path_zarr if prepend_maps_path_zarr.exists() else prepend_maps_path_npy
        prepend_truth_path = prepend_sim_dir / "truth_hotspot_sparse.npz"
        prepend_truth_source_path = prepend_sim_dir / "truth_source_catalog.npz"

        if not prepend_theta_path.exists():
            raise FileNotFoundError(f"prepend_sim_dir is missing theta.csv: {prepend_theta_path}")
        if not prepend_maps_path.exists():
            raise FileNotFoundError(
                f"prepend_sim_dir is missing maps_counts.zarr/maps_counts.npy: {prepend_sim_dir}"
            )

        prepend_meta = json.loads(prepend_meta_path.read_text(encoding="utf-8")) if prepend_meta_path.exists() else {}
        prepend_fieldnames, prepend_count_theta = _count_csv_rows(prepend_theta_path)
        prepend_maps = _open_input_array(prepend_maps_path)
        prepend_count_maps = int(prepend_maps.shape[0])
        if prepend_count_theta != prepend_count_maps:
            raise ValueError(
                f"prepend_sim_dir has {prepend_count_theta} theta rows but {prepend_count_maps} maps: {prepend_sim_dir}"
            )
        prepend_count = int(prepend_count_maps)
        prepend_record = {
            "source_kind": "prepend",
            "chunk_index": None,
            "start": 0,
            "stop": int(prepend_count),
            "count": int(prepend_count),
            "meta": prepend_meta,
            "maps_path": prepend_maps_path.resolve(),
            "theta_path": prepend_theta_path.resolve(),
            "truth_path": (prepend_truth_path.resolve() if prepend_truth_path.exists() else None),
            "truth_source_path": (
                prepend_truth_source_path.resolve()
                if prepend_truth_source_path.exists()
                else None
            ),
            "fieldnames": prepend_fieldnames,
            "sim_dir": prepend_sim_dir,
        }
        source_records.append(prepend_record)

    records = []
    for chunk_dir in chunk_dirs:
        meta_path = chunk_dir / "meta.json"
        theta_path = chunk_dir / "theta.csv"
        if not meta_path.exists() or not theta_path.exists():
            continue

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        chunk_info = meta.get("chunk", {})
        start = int(chunk_info["global_sim_id_start"])
        stop = int(chunk_info["global_sim_id_stop"])
        count = int(chunk_info["global_sim_id_count"])
        maps_path = Path(meta["paths"]["maps_counts"]).expanduser().resolve()
        truth_path_str = meta["paths"].get("truth_hotspot_sparse")
        truth_path = Path(truth_path_str).expanduser().resolve() if truth_path_str else None
        truth_source_path_str = meta["paths"].get("truth_source_catalog")
        truth_source_path = (
            Path(truth_source_path_str).expanduser().resolve()
            if truth_source_path_str
            else None
        )
        fieldnames, theta_count = _count_csv_rows(theta_path)
        if theta_count != count:
            raise ValueError(
                f"Chunk theta row count mismatch for chunk_index={chunk_info['chunk_index']}: "
                f"theta rows={theta_count}, maps={count}"
            )
        records.append(
            {
                "source_kind": "chunk",
                "chunk_dir": chunk_dir,
                "chunk_index": int(chunk_info["chunk_index"]),
                "start": start,
                "stop": stop,
                "count": count,
                "meta": meta,
                "maps_path": maps_path,
                "theta_path": theta_path.resolve(),
                "truth_path": truth_path,
                "truth_source_path": truth_source_path,
                "fieldnames": fieldnames,
            }
        )

    if not records:
        raise RuntimeError(f"No complete chunk metadata found under: {chunks_root}")

    records.sort(key=lambda rec: rec["start"])

    expected_start = int(prepend_count)
    for rec in records:
        if rec["start"] != expected_start:
            raise ValueError(
                f"Chunk coverage gap or overlap before chunk_index={rec['chunk_index']}: "
                f"expected start {expected_start}, found {rec['start']}"
            )
        expected_start = rec["stop"]

    total_sims_merged = int(expected_start)
    if args.expected_total_sims is not None and total_sims_merged != int(args.expected_total_sims):
        raise ValueError(
            f"Merged chunks cover {total_sims_merged} simulations, expected {int(args.expected_total_sims)}"
        )

    source_records.extend(records)
    first_meta = records[0]["meta"] if prepend_record is None else (records[0]["meta"] if records else prepend_record["meta"])
    first_sim_cfg = dict(first_meta["sim_cfg"])
    derived = dict(first_meta["derived"])
    output_format = str(args.output_format or first_sim_cfg["output_format"]).lower()
    b_bins = int(derived["B"])
    npix = int(derived["npix"])

    for rec in source_records:
        arr = _open_input_array(rec["maps_path"])
        if tuple(arr.shape[1:]) != (b_bins, npix):
            raise ValueError(
                f"Map shape mismatch for source {rec['maps_path']}: "
                f"expected (*, {b_bins}, {npix}), got {tuple(arr.shape)}"
            )
        rec_meta = rec.get("meta") or {}
        rec_derived = rec_meta.get("derived") or {}
        if rec_derived:
            if int(rec_derived.get("B", b_bins)) != b_bins or int(rec_derived.get("npix", npix)) != npix:
                raise ValueError(f"Derived metadata mismatch for source {rec['maps_path']}")
            if bool(rec_derived.get("nest", derived.get("nest"))) != bool(derived.get("nest")):
                raise ValueError(f"NEST ordering mismatch for source {rec['maps_path']}")
            if int(rec_derived.get("nside", derived.get("nside"))) != int(derived.get("nside")):
                raise ValueError(f"NSIDE mismatch for source {rec['maps_path']}")
            rec_edges = rec_derived.get("energy_edges_GeV")
            base_edges = derived.get("energy_edges_GeV")
            if rec_edges is not None and base_edges is not None:
                if not np.allclose(np.asarray(rec_edges, dtype=float), np.asarray(base_edges, dtype=float)):
                    raise ValueError(f"Energy-edge mismatch for source {rec['maps_path']}")

    final_maps_path = outdir / _maps_filename(output_format)
    final_theta_path = outdir / "theta.csv"
    final_meta_path = outdir / "meta.json"
    final_truth_path = outdir / "truth_hotspot_sparse.npz"
    final_truth_source_path = outdir / "truth_source_catalog.npz"

    paths_to_check = [final_maps_path, final_theta_path, final_meta_path]
    if bool(first_sim_cfg.get("truth_store", False)):
        paths_to_check.append(final_truth_path)
    if bool(first_sim_cfg.get("truth_source_store", False)):
        paths_to_check.append(final_truth_source_path)
    if not args.overwrite_final:
        for path in paths_to_check:
            if path.exists():
                raise FileExistsError(f"Refusing to overwrite existing file: {path}")

    outdir.mkdir(parents=True, exist_ok=True)
    if args.overwrite_final:
        for path in paths_to_check:
            if path.is_dir():
                shutil.rmtree(path, ignore_errors=True)
            elif path.exists():
                path.unlink()

    merged_maps = _open_output_array(
        path=final_maps_path,
        output_format=output_format,
        shape=(total_sims_merged, b_bins, npix),
        zarr_chunk_sims=int(args.zarr_chunk_sims),
    )

    merge_t0 = time.time()
    for rec in source_records:
        chunk_maps = _open_input_array(rec["maps_path"])
        if int(chunk_maps.shape[0]) != int(rec["count"]):
            raise ValueError(
                f"Map length mismatch for source {rec['maps_path']}: "
                f"shape[0]={chunk_maps.shape[0]} vs count={rec['count']}"
            )
        _copy_maps_in_batches(
            src=chunk_maps,
            dst=merged_maps,
            dst_start=int(rec["start"]),
            batch_sims=int(args.copy_batch_sims),
        )
        if rec["source_kind"] == "prepend":
            print(f"[merge] copied existing bank into [{rec['start']}:{rec['stop']})")
        else:
            print(
                f"[merge] copied chunk {rec['chunk_index']:05d} "
                f"into [{rec['start']}:{rec['stop']})"
            )

    if output_format == "npy":
        merged_maps.flush()

    final_fieldnames = _ordered_union([rec["fieldnames"] for rec in source_records])
    with final_theta_path.open("w", newline="", encoding="utf-8") as fout:
        writer = csv.DictWriter(fout, fieldnames=final_fieldnames)
        writer.writeheader()
        for rec in source_records:
            with rec["theta_path"].open("r", newline="", encoding="utf-8") as fin:
                reader = csv.DictReader(fin)
                for row in reader:
                    normalized_row = _normalize_theta_row(row, rec["source_kind"])
                    writer.writerow({field: normalized_row.get(field, "") for field in final_fieldnames})

    truth_written = _merge_sparse_npz_records(
        source_records,
        path_key="truth_path",
        final_path=final_truth_path,
    )
    truth_source_written = _merge_sparse_npz_records(
        source_records,
        path_key="truth_source_path",
        final_path=final_truth_source_path,
    )

    final_meta = dict(first_meta)
    final_sim_cfg = dict(first_sim_cfg)
    final_sim_cfg["n_sims"] = int(total_sims_merged)
    final_sim_cfg["output_format"] = output_format
    final_sim_cfg["zarr_chunk_sims"] = int(args.zarr_chunk_sims)
    final_meta["sim_cfg"] = final_sim_cfg
    final_meta["paths"] = {
        "maps_counts": str(final_maps_path),
        "theta_csv": str(final_theta_path),
        "truth_hotspot_sparse": (str(truth_written) if truth_written is not None else None),
        "truth_source_catalog": (
            str(truth_source_written) if truth_source_written is not None else None
        ),
    }
    final_meta["merge"] = {
        "merged_at_utc": _utc_now(),
        "elapsed_seconds": float(time.time() - merge_t0),
        "n_chunks": len(records),
        "chunk_indices": [int(rec["chunk_index"]) for rec in records],
        "chunk_dir": str(chunks_root),
        "copy_batch_sims": int(args.copy_batch_sims),
        "prepended_existing_bank": (str(prepend_sim_dir) if prepend_sim_dir is not None else None),
        "prepended_existing_count": int(prepend_count),
    }
    final_meta["chunking"] = {
        "chunked_generation": True,
        "global_sim_id_start": 0,
        "global_sim_id_stop": int(total_sims_merged),
        "global_sim_id_count": int(total_sims_merged),
    }
    if prepend_sim_dir is not None:
        final_meta["legacy_prepend"] = {
            "sim_dir": str(prepend_sim_dir),
            "n_sims": int(prepend_count),
        }
    final_meta.pop("chunk", None)
    _write_json(final_meta_path, final_meta)

    print(
        json.dumps(
            {
                "total_sims_merged": int(total_sims_merged),
                "maps_counts": str(final_maps_path),
                "theta_csv": str(final_theta_path),
                "meta": str(final_meta_path),
                "truth_hotspot_sparse": (str(truth_written) if truth_written is not None else None),
            },
            indent=2,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--project-root", type=Path, default=DEFAULT_PROJECT_ROOT)
    common.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    common.add_argument("--real-maps-npz", type=Path, default=DEFAULT_REAL_MAPS_NPZ)
    common.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)

    run_p = subparsers.add_parser("run-chunk", parents=[common], help="Generate one chunk of simulations.")
    run_p.add_argument("--total-sims", type=_positive_int, required=True)
    run_p.add_argument("--chunk-size", type=_positive_int, required=True)
    run_p.add_argument("--chunk-index", type=_nonnegative_int, default=None)
    run_p.add_argument("--global-sim-id-offset", type=_nonnegative_int, default=0)
    run_p.add_argument("--seed-base", type=_nonnegative_int, default=4698)
    run_p.add_argument("--nside", type=_positive_int, default=128)
    run_p.add_argument("--output-format", choices=("zarr", "npy"), default="zarr")
    run_p.add_argument("--zarr-chunk-sims", type=_positive_int, default=1)
    run_p.add_argument("--truth-topk", type=int, default=64, help="Use -1 to disable top-k truncation.")
    run_p.add_argument("--truth-min-expected-counts", type=float, default=0.0)
    run_p.add_argument(
        "--truth-source-store",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Write per-source expected-count truth for 09-style physical-threshold experiments.",
    )
    run_p.add_argument(
        "--truth-source-min-expected-counts",
        type=float,
        default=0.0,
        help="Storage floor for the per-source truth export. Keep this below any planned 09 threshold.",
    )
    run_p.add_argument("--sources-to-draw", type=_positive_int, default=2000)
    run_p.add_argument("--energy-grid-per-decade", type=_positive_int, default=6)
    run_p.add_argument("--reco-batch-size", type=_positive_int, default=200_000)
    run_p.add_argument("--astro-psf-mode", type=str, default="fixed_event")
    run_p.add_argument("--fixed-psf-sigma-deg", type=_positive_float, default=1.0)
    run_p.add_argument("--atmo-psf-mode", type=str, default="none")
    run_p.add_argument("--conventional-model", type=str, default="honda2006")
    run_p.add_argument("--nest", action=argparse.BooleanOptionalAction, default=True)
    run_p.add_argument("--truth-store", action=argparse.BooleanOptionalAction, default=True)
    run_p.add_argument("--include-prompt", action=argparse.BooleanOptionalAction, default=False)
    run_p.add_argument("--run-sanity-check", action=argparse.BooleanOptionalAction, default=False)
    run_p.add_argument("--skip-existing", action=argparse.BooleanOptionalAction, default=True)
    run_p.add_argument("--overwrite-chunk", action=argparse.BooleanOptionalAction, default=False)
    run_p.set_defaults(func=run_chunk)

    merge_p = subparsers.add_parser("merge", parents=[common], help="Merge finished chunks into one final bank.")
    merge_p.add_argument("--expected-total-sims", type=_positive_int, default=None)
    merge_p.add_argument("--prepend-sim-dir", type=Path, default=None)
    merge_p.add_argument("--output-format", choices=("zarr", "npy"), default=None)
    merge_p.add_argument("--zarr-chunk-sims", type=_positive_int, default=1)
    merge_p.add_argument("--copy-batch-sims", type=_positive_int, default=8)
    merge_p.add_argument("--overwrite-final", action=argparse.BooleanOptionalAction, default=False)
    merge_p.set_defaults(func=merge_chunks)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
