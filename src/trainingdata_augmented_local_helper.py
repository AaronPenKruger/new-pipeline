#!/usr/bin/env python3
"""Local notebook helpers for generating TrainingData_Augmented_200k with progress bars."""

from __future__ import annotations

import concurrent.futures as cf
import importlib.util
import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Optional

from tqdm.auto import tqdm


DEFAULT_PROJECT_ROOT = Path("/home/oamacias/MEGA/GRAND_projects/IceCube_Population_Project")
DEFAULT_DATA_ROOT = Path("/mnt/my-ssd/Data_for_IceCube_Population_Project")
DEFAULT_REAL_MAPS_NPZ = DEFAULT_DATA_ROOT / "Results" / "icecube10y_counts_maps.npz"
DEFAULT_OUTDIR = DEFAULT_DATA_ROOT / "Sims" / "TrainingData_Augmented_200k"
DEFAULT_LOCAL_CPU_COUNT = max(1, int(os.cpu_count() or 1))


def load_chunk_driver(project_root: str | Path = DEFAULT_PROJECT_ROOT) -> ModuleType:
    project_root = Path(project_root).expanduser().resolve()
    driver_path = project_root / "notebooks" / "05_generate_sims_capel_wide_driver.py"
    if not driver_path.exists():
        raise FileNotFoundError(f"Missing driver script: {driver_path}")

    module_name = "icecube_05_generate_sims_capel_wide_driver"
    if module_name in sys.modules:
        return sys.modules[module_name]

    spec = importlib.util.spec_from_file_location(module_name, driver_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load import spec for {driver_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def local_cpu_summary(reserve_cpus: int = 0) -> dict[str, int]:
    total = max(1, int(os.cpu_count() or 1))
    reserved = max(0, int(reserve_cpus))
    recommended = max(1, total - reserved)
    return {
        "total_cpus": total,
        "reserved_cpus": reserved,
        "recommended_workers": recommended,
    }


def _configure_worker_environment() -> None:
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"


def _mean_or_none(values: list[float]) -> Optional[float]:
    if not values:
        return None
    return float(sum(values) / float(len(values)))


def _chunk_elapsed_seconds_from_meta(chunk_dir: Path) -> Optional[float]:
    meta_path = chunk_dir / "meta.json"
    if not meta_path.exists():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        generation = meta.get("generation") or {}
        elapsed = generation.get("elapsed_seconds")
        return None if elapsed is None else float(elapsed)
    except Exception:
        return None


def inspect_augmented_chunk_progress(
    *,
    project_root: str | Path = DEFAULT_PROJECT_ROOT,
    outdir: str | Path = DEFAULT_OUTDIR,
    total_sims: int = 200_000,
    chunk_size: int = 3_000,
    output_format: str = "zarr",
    truth_store: bool = False,
    truth_source_store: bool = True,
) -> dict[str, Any]:
    driver = load_chunk_driver(project_root)
    outdir = Path(outdir).expanduser().resolve()
    n_chunks = int(math.ceil(int(total_sims) / int(chunk_size)))

    completed: list[int] = []
    pending: list[int] = []
    completed_elapsed_seconds: list[float] = []

    for chunk_index in range(n_chunks):
        chunk_dir = driver._chunk_dir(outdir, int(chunk_index))
        is_complete = driver._chunk_is_complete(
            chunk_dir,
            str(output_format),
            bool(truth_store),
            bool(truth_source_store),
        )
        if is_complete:
            completed.append(int(chunk_index))
            elapsed = _chunk_elapsed_seconds_from_meta(chunk_dir)
            if elapsed is not None:
                completed_elapsed_seconds.append(float(elapsed))
        else:
            pending.append(int(chunk_index))

    return {
        "outdir": str(outdir),
        "n_chunks": int(n_chunks),
        "completed_count": int(len(completed)),
        "pending_count": int(len(pending)),
        "completed_chunk_indices": completed,
        "pending_chunk_indices": pending,
        "completed_chunk_elapsed_seconds": completed_elapsed_seconds,
    }


def _run_chunk_worker(payload: dict[str, Any]) -> dict[str, Any]:
    _configure_worker_environment()
    driver = load_chunk_driver(payload["project_root"])
    args = SimpleNamespace(**payload["args"])
    started = time.time()
    driver.run_chunk(args)
    return {
        "chunk_index": int(args.chunk_index),
        "elapsed_seconds": float(time.time() - started),
    }


def _build_worker_payload(*, project_root: Path, args: SimpleNamespace) -> dict[str, Any]:
    return {
        "project_root": project_root,
        "args": vars(args).copy(),
    }


def generate_augmented_chunks_local(
    *,
    project_root: str | Path = DEFAULT_PROJECT_ROOT,
    data_root: str | Path = DEFAULT_DATA_ROOT,
    real_maps_npz: str | Path = DEFAULT_REAL_MAPS_NPZ,
    outdir: str | Path = DEFAULT_OUTDIR,
    total_sims: int = 200_000,
    chunk_size: int = 3_000,
    seed_base: int = 4698,
    nside: int = 128,
    output_format: str = "zarr",
    zarr_chunk_sims: int = 1,
    truth_store: bool = False,
    truth_topk: int = -1,
    truth_min_expected_counts: float = 0.0,
    truth_source_store: bool = True,
    truth_source_min_expected_counts: float = 0.0,
    sources_to_draw: int = 2000,
    energy_grid_per_decade: int = 6,
    reco_batch_size: int = 200_000,
    astro_psf_mode: str = "fixed_event",
    fixed_psf_sigma_deg: float = 1.0,
    atmo_psf_mode: str = "none",
    conventional_model: str = "honda2006",
    include_prompt: bool = False,
    nest: bool = True,
    run_sanity_check: bool = False,
    skip_existing: bool = True,
    overwrite_chunk: bool = False,
    max_workers: Optional[int] = None,
    reserve_cpus: int = 0,
    max_wall_hours: Optional[float] = None,
    progress_poll_seconds: float = 1.0,
) -> dict[str, Any]:
    _ = load_chunk_driver(project_root)
    project_root = Path(project_root).expanduser().resolve()
    data_root = Path(data_root).expanduser().resolve()
    real_maps_npz = Path(real_maps_npz).expanduser().resolve()
    outdir = Path(outdir).expanduser().resolve()

    if not real_maps_npz.exists():
        raise FileNotFoundError(f"Missing real maps file: {real_maps_npz}")

    cpu_info = local_cpu_summary(reserve_cpus=reserve_cpus)
    requested_workers = (
        int(max_workers)
        if max_workers is not None
        else int(cpu_info["recommended_workers"])
    )
    requested_workers = max(1, requested_workers)

    progress_before = inspect_augmented_chunk_progress(
        project_root=project_root,
        outdir=outdir,
        total_sims=total_sims,
        chunk_size=chunk_size,
        output_format=output_format,
        truth_store=truth_store,
        truth_source_store=truth_source_store,
    )
    pending_chunk_indices = list(progress_before["pending_chunk_indices"])
    n_chunks = int(progress_before["n_chunks"])
    completed_elapsed_seconds = list(progress_before["completed_chunk_elapsed_seconds"])

    if not pending_chunk_indices:
        summary = {
            "outdir": str(outdir),
            "total_sims": int(total_sims),
            "chunk_size": int(chunk_size),
            "n_chunks": int(n_chunks),
            "completed_all_chunks": True,
            "workers_used": 0,
            "total_cpus": int(cpu_info["total_cpus"]),
            "pending_chunks_after": 0,
            "elapsed_seconds": 0.0,
        }
        print(summary)
        return summary

    actual_workers = int(min(requested_workers, len(pending_chunk_indices)))
    started = time.time()
    deadline = (
        None
        if max_wall_hours is None
        else float(started + (float(max_wall_hours) * 3600.0))
    )
    launched_due_to_budget_stop = False
    run_chunk_seconds: list[float] = []

    progress = tqdm(
        total=n_chunks,
        initial=int(progress_before["completed_count"]),
        desc="Generating chunks",
        unit="chunk",
    )

    pending_iter = iter(pending_chunk_indices)
    ctx = mp.get_context("spawn")
    futures: dict[cf.Future[dict[str, Any]], int] = {}

    def average_chunk_seconds() -> Optional[float]:
        combined = list(completed_elapsed_seconds) + list(run_chunk_seconds)
        return _mean_or_none(combined)

    def can_launch_more() -> bool:
        nonlocal launched_due_to_budget_stop
        if deadline is None:
            return True
        now = time.time()
        avg_seconds = average_chunk_seconds()
        if avg_seconds is None:
            if now >= deadline:
                launched_due_to_budget_stop = True
                return False
            return True
        if now + avg_seconds <= deadline:
            return True
        launched_due_to_budget_stop = True
        return False

    def submit_next(executor: cf.ProcessPoolExecutor) -> bool:
        if not can_launch_more():
            return False
        try:
            chunk_index = int(next(pending_iter))
        except StopIteration:
            return False
        args = SimpleNamespace(
            project_root=project_root,
            data_root=data_root,
            real_maps_npz=real_maps_npz,
            outdir=outdir,
            total_sims=int(total_sims),
            chunk_size=int(chunk_size),
            chunk_index=int(chunk_index),
            global_sim_id_offset=0,
            seed_base=int(seed_base),
            nside=int(nside),
            output_format=str(output_format),
            zarr_chunk_sims=int(zarr_chunk_sims),
            truth_topk=int(truth_topk),
            truth_min_expected_counts=float(truth_min_expected_counts),
            truth_source_store=bool(truth_source_store),
            truth_source_min_expected_counts=float(truth_source_min_expected_counts),
            truth_store=bool(truth_store),
            sources_to_draw=int(sources_to_draw),
            energy_grid_per_decade=int(energy_grid_per_decade),
            reco_batch_size=int(reco_batch_size),
            astro_psf_mode=str(astro_psf_mode),
            fixed_psf_sigma_deg=float(fixed_psf_sigma_deg),
            atmo_psf_mode=str(atmo_psf_mode),
            conventional_model=str(conventional_model),
            nest=bool(nest),
            include_prompt=bool(include_prompt),
            run_sanity_check=bool(run_sanity_check and chunk_index == 0),
            skip_existing=bool(skip_existing),
            overwrite_chunk=bool(overwrite_chunk),
        )
        future = executor.submit(
            _run_chunk_worker,
            _build_worker_payload(project_root=project_root, args=args),
        )
        futures[future] = int(chunk_index)
        return True

    with cf.ProcessPoolExecutor(max_workers=actual_workers, mp_context=ctx) as executor:
        while len(futures) < actual_workers and submit_next(executor):
            pass

        while futures:
            done, _ = cf.wait(
                list(futures.keys()),
                timeout=float(progress_poll_seconds),
                return_when=cf.FIRST_COMPLETED,
            )

            if not done:
                avg_seconds = average_chunk_seconds()
                pending_remaining = max(0, n_chunks - progress.n)
                postfix = {
                    "running": len(futures),
                    "workers": actual_workers,
                }
                if avg_seconds is not None:
                    postfix["avg_chunk_min"] = f"{avg_seconds/60.0:.1f}"
                    postfix["eta_hr"] = f"{pending_remaining * avg_seconds / 3600.0:.1f}"
                if deadline is not None:
                    postfix["budget_left_hr"] = f"{max(0.0, deadline - time.time()) / 3600.0:.1f}"
                progress.set_postfix(postfix)
                continue

            for future in done:
                chunk_index = futures.pop(future)
                result = future.result()
                run_chunk_seconds.append(float(result["elapsed_seconds"]))
                progress.update(1)
                avg_seconds = average_chunk_seconds()
                pending_remaining = max(0, n_chunks - progress.n)
                postfix = {
                    "last_chunk": chunk_index,
                    "workers": actual_workers,
                }
                if avg_seconds is not None:
                    postfix["avg_chunk_min"] = f"{avg_seconds/60.0:.1f}"
                    postfix["eta_hr"] = f"{pending_remaining * avg_seconds / 3600.0:.1f}"
                if deadline is not None:
                    postfix["budget_left_hr"] = f"{max(0.0, deadline - time.time()) / 3600.0:.1f}"
                progress.set_postfix(postfix)

            while len(futures) < actual_workers and submit_next(executor):
                pass

    progress.close()

    progress_after = inspect_augmented_chunk_progress(
        project_root=project_root,
        outdir=outdir,
        total_sims=total_sims,
        chunk_size=chunk_size,
        output_format=output_format,
        truth_store=truth_store,
        truth_source_store=truth_source_store,
    )

    elapsed_seconds = float(time.time() - started)
    summary = {
        "outdir": str(outdir),
        "total_sims": int(total_sims),
        "chunk_size": int(chunk_size),
        "n_chunks": int(n_chunks),
        "total_cpus": int(cpu_info["total_cpus"]),
        "workers_requested": int(requested_workers),
        "workers_used": int(actual_workers),
        "max_wall_hours": (None if max_wall_hours is None else float(max_wall_hours)),
        "completed_chunks_before": int(progress_before["completed_count"]),
        "completed_chunks_after": int(progress_after["completed_count"]),
        "pending_chunks_after": int(progress_after["pending_count"]),
        "completed_all_chunks": bool(progress_after["pending_count"] == 0),
        "nightly_budget_stop": bool(launched_due_to_budget_stop and progress_after["pending_count"] > 0),
        "elapsed_seconds": elapsed_seconds,
        "avg_chunk_seconds_observed": average_chunk_seconds(),
        "truth_store": bool(truth_store),
        "truth_source_store": bool(truth_source_store),
    }
    print(summary)
    return summary


def merge_augmented_bank_local(
    *,
    project_root: str | Path = DEFAULT_PROJECT_ROOT,
    data_root: str | Path = DEFAULT_DATA_ROOT,
    outdir: str | Path = DEFAULT_OUTDIR,
    expected_total_sims: Optional[int] = 200_000,
    output_format: str = "zarr",
    zarr_chunk_sims: int = 1,
    copy_batch_sims: int = 8,
    overwrite_final: bool = True,
) -> dict[str, Any]:
    driver = load_chunk_driver(project_root)
    project_root = Path(project_root).expanduser().resolve()
    data_root = Path(data_root).expanduser().resolve()
    outdir = Path(outdir).expanduser().resolve()

    args = SimpleNamespace(
        project_root=project_root,
        data_root=data_root,
        outdir=outdir,
        prepend_sim_dir=None,
        expected_total_sims=(
            None if expected_total_sims is None else int(expected_total_sims)
        ),
        output_format=str(output_format),
        zarr_chunk_sims=int(zarr_chunk_sims),
        copy_batch_sims=int(copy_batch_sims),
        overwrite_final=bool(overwrite_final),
    )

    started = time.time()
    driver.merge_chunks(args)
    summary = {
        "outdir": str(outdir),
        "expected_total_sims": (
            None if expected_total_sims is None else int(expected_total_sims)
        ),
        "elapsed_seconds": float(time.time() - started),
    }
    print(summary)
    return summary
