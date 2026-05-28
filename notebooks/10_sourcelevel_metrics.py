#!/usr/bin/env python3
"""Source-level validation utilities for IceCube hotspot detectors.

This module adapts the point-source detection logic of Eckner et al. (2025)
to the current IceCube hotspot-detector pipeline:

- threshold the detector score map;
- turn suprathreshold regions into candidate source peaks;
- match candidate peaks to truth sources with one-to-one assignment;
- report source-level completeness / purity / F1 together with a
  paper-like background-pixel false-positive rate.

Design notes
------------
1. The *primary* source-level candidate representation uses one peak per
   connected suprathreshold hotspot component. This avoids double-counting
   extended PSF-smeared blobs.
2. A paper-like background-pixel false-positive rate is still computed from
   the raw suprathreshold pixel mask on pixels that are sufficiently far from
   truth sources.
3. Matching defaults to the paper-style HEALPix rule: same pixel or one-hop
   neighbors, with one-to-one assignment of truth sources.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np

try:
    import healpy as hp
except Exception as e:  # pragma: no cover
    raise ImportError("Please `pip install healpy`.") from e

import torch


def _maybe_add_project_src(project_root: Optional[str | Path]) -> None:
    if project_root is None:
        return
    import sys

    src = Path(project_root).expanduser().resolve() / "src"
    src_str = str(src)
    if src.exists() and src_str not in sys.path:
        sys.path.insert(0, src_str)


@dataclass(frozen=True)
class ValidationConfig:
    split: str = "val"  # train|val|test|all
    max_maps: Optional[int] = 1024
    subset_seed: int = 8192

    # Detector score thresholds to sweep. If None, use linspace below.
    score_thresholds: Optional[Tuple[float, ...]] = None
    score_threshold_min: float = 0.05
    score_threshold_max: float = 0.95
    score_threshold_count: int = 19

    # Primary source-level truth cuts (expected counts proxy).
    source_count_cuts: Tuple[float, ...] = (1.0, 3.0, 10.0)
    primary_truth_min_expected_counts: float = 1.0

    # Candidate extraction.
    candidate_mode: str = "component_peak"  # component_peak|local_max|pixel

    # Matching.
    matching_mode: str = "neighbor"  # neighbor|angular|hybrid
    neighbor_hops: int = 1
    angular_radius_deg: Optional[float] = None
    background_exclusion_hops: int = 1

    # Inference batching.
    batch_size: int = 8
    num_workers: int = 0

    # Threshold selection.
    primary_metric: str = "source_f1"
    paperlike_fpr_target: Optional[float] = 1.0e-4

    # Output / diagnostics.
    write_candidate_catalog: bool = False
    candidate_catalog_max_maps: int = 64


@dataclass(frozen=True)
class LoadedTruthCatalog:
    path: Path
    n_maps: int
    nside: int
    npix: int
    nest: bool
    indptr: np.ndarray
    pix: np.ndarray
    values: np.ndarray
    ra_rad: np.ndarray
    dec_rad: np.ndarray
    z: Optional[np.ndarray]
    meta: Dict[str, Any]


@dataclass(frozen=True)
class CandidateMap:
    pix: np.ndarray
    score: np.ndarray
    size: np.ndarray


@dataclass(frozen=True)
class ThresholdRow:
    threshold: float
    split: str
    n_maps: int
    pixel_bg_fpr: float
    pixel_bg_pred_fraction: float
    mean_predicted_pixels_per_map: float
    mean_candidates_per_map: float
    mean_fp_candidates_per_map: float
    mean_localization_deg: float
    median_localization_deg: float
    p90_localization_deg: float
    selected_by_primary_metric: bool = False
    selected_by_low_fpr_rule: bool = False


# -----------------------------------------------------------------------------
# Small helpers
# -----------------------------------------------------------------------------


def _parse_score_thresholds(cfg: ValidationConfig) -> np.ndarray:
    if cfg.score_thresholds is not None and len(cfg.score_thresholds) > 0:
        thr = np.asarray(cfg.score_thresholds, dtype=float)
    else:
        thr = np.linspace(
            float(cfg.score_threshold_min),
            float(cfg.score_threshold_max),
            int(cfg.score_threshold_count),
            dtype=float,
        )
    thr = np.unique(np.clip(thr, 0.0, 1.0))
    if thr.size <= 0:
        raise ValueError("No score thresholds requested.")
    return thr


def _cut_key(cut: float) -> str:
    text = format(float(cut), ".6g").replace("-", "m").replace(".", "p").replace("+", "")
    return f"mu_ge_{text}"


def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


# -----------------------------------------------------------------------------
# Pretrain / model loading helpers
# -----------------------------------------------------------------------------


def _load_pretrain_module(
    *,
    project_root: Optional[str | Path],
    deephpx_src_override: Optional[str | Path],
):
    _maybe_add_project_src(project_root)
    import pretrain_deephpx_embedding as pde

    pde._require_deephpx(project_root=project_root, deephpx_src_override=deephpx_src_override)
    return pde


@dataclass(frozen=True)
class LoadedUNet:
    unet: torch.nn.Module
    device: torch.device
    bundle: Dict[str, Any]
    pde: Any


def load_pretrained_unet(
    checkpoint_path: str | Path,
    *,
    device: str = "auto",
    project_root: Optional[str | Path] = None,
    deephpx_src_override: Optional[str | Path] = None,
) -> LoadedUNet:
    checkpoint_path = Path(checkpoint_path).expanduser().resolve()
    pde = _load_pretrain_module(project_root=project_root, deephpx_src_override=deephpx_src_override)

    if device == "auto":
        device_t = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device_t = torch.device(device)

    bundle = torch.load(checkpoint_path, map_location=device_t)
    arch = pde.EmbeddingArchitecture(**bundle["arch"])
    nsides = [int(v) for v in bundle["nsides"]]
    channels_per_res = [int(v) for v in bundle["channels_per_res"]]
    cache_dir = checkpoint_path.parent / "cache"
    laplacians = pde._build_or_load_scaled_laplacians(
        nsides=nsides,
        arch=arch,
        cache_dir=cache_dir,
        device=device_t,
        nest=True,
    )
    unet = pde.HealpixUNet(
        laplacians=laplacians,
        nsides=nsides,
        in_channels=int(bundle["in_channels"]),
        channels_per_res=channels_per_res,
        arch=arch,
    ).to(device_t)
    unet.load_state_dict(bundle["state_dict"])
    unet.eval()
    return LoadedUNet(unet=unet, device=device_t, bundle=bundle, pde=pde)


# -----------------------------------------------------------------------------
# Map / truth loading
# -----------------------------------------------------------------------------


def _resolve_maps_path(sim_dir: Path) -> Path:
    maps_zarr = sim_dir / "maps_counts.zarr"
    maps_npy = sim_dir / "maps_counts.npy"
    if maps_zarr.exists():
        return maps_zarr
    if maps_npy.exists():
        return maps_npy
    raise FileNotFoundError(f"Could not find maps_counts.zarr or maps_counts.npy in {sim_dir}")


def _resolve_truth_source_catalog_path(sim_dir: Path) -> Path:
    for name in ("truth_source_catalog.npz", "source_truth_catalog.npz"):
        cand = sim_dir / name
        if cand.exists():
            return cand
    raise FileNotFoundError(
        f"Could not find truth_source_catalog.npz in {sim_dir}. "
        "Source-level validation requires a per-source catalog. "
        "Regenerate or provide a simulation bank with truth_source_catalog.npz."
    )


def load_truth_source_catalog(truth_path: str | Path, *, target_nest: bool = True) -> LoadedTruthCatalog:
    truth_path = Path(truth_path).expanduser().resolve()
    with np.load(truth_path, allow_pickle=False) as zf:
        indptr = np.asarray(zf["indptr"], dtype=np.int64)
        pix = None
        for key in ("indices", "source_pixel", "pix"):
            if key in zf:
                pix = np.asarray(zf[key], dtype=np.int64)
                break
        if pix is None:
            raise KeyError(f"No source-pixel field found in {truth_path}")

        values = None
        for key in ("values", "mu_total", "source_expected_counts_total"):
            if key in zf:
                values = np.asarray(zf[key], dtype=np.float32)
                break
        if values is None:
            raise KeyError(f"No source-brightness field found in {truth_path}")

        ra = None
        for key in ("ra_rad", "ra", "source_ra_rad"):
            if key in zf:
                ra = np.asarray(zf[key], dtype=np.float64)
                break
        dec = None
        for key in ("dec_rad", "dec", "source_dec_rad"):
            if key in zf:
                dec = np.asarray(zf[key], dtype=np.float64)
                break
        z_arr = None
        for key in ("z", "source_z"):
            if key in zf:
                z_arr = np.asarray(zf[key], dtype=np.float64)
                break

        nside = int(np.asarray(zf["nside"]).reshape(-1)[0]) if "nside" in zf else -1
        npix = int(np.asarray(zf["npix"]).reshape(-1)[0]) if "npix" in zf else (12 * nside * nside)
        nest = bool(int(np.asarray(zf["nest"]).reshape(-1)[0])) if "nest" in zf else False

        meta: Dict[str, Any] = {}
        for key in (
            "value_kind",
            "source_store_min_expected_counts",
            "truth_construction_mode",
            "catalog_semantics",
            "scale_factor",
        ):
            if key in zf:
                arr = np.asarray(zf[key])
                if arr.size == 1:
                    meta[key] = arr.reshape(-1)[0].item() if hasattr(arr.reshape(-1)[0], "item") else arr.reshape(-1)[0]
                else:
                    meta[key] = arr.tolist()

    if indptr.ndim != 1 or indptr.size < 2:
        raise ValueError(f"Invalid indptr in {truth_path}")

    n_maps = int(indptr.size - 1)

    if ra is None or dec is None:
        theta, phi = hp.pix2ang(nside, pix, nest=nest)
        ra = np.mod(phi, 2.0 * np.pi)
        dec = (np.pi / 2.0) - theta

    if target_nest and not nest:
        pix = hp.ring2nest(nside, pix.astype(np.int64, copy=False)).astype(np.int64, copy=False)
        nest = True

    return LoadedTruthCatalog(
        path=truth_path,
        n_maps=n_maps,
        nside=nside,
        npix=npix,
        nest=nest,
        indptr=indptr,
        pix=pix,
        values=np.asarray(values, dtype=np.float32),
        ra_rad=np.asarray(ra, dtype=np.float64),
        dec_rad=np.asarray(dec, dtype=np.float64),
        z=(None if z_arr is None else np.asarray(z_arr, dtype=np.float64)),
        meta=meta,
    )


@dataclass(frozen=True)
class LoadedMaps:
    maps: Any
    n_samples: int
    in_channels: int
    npix: int
    nside: int


def load_maps(sim_dir: str | Path, *, pde: Any) -> LoadedMaps:
    sim_dir = Path(sim_dir).expanduser().resolve()
    maps_path = _resolve_maps_path(sim_dir)
    maps = pde._open_maps_counts_any(maps_path)
    if len(maps.shape) != 3:
        raise ValueError(f"Expected maps_counts with shape (N,B,npix); got {maps.shape}")
    n_samples = int(maps.shape[0])
    in_channels = int(maps.shape[1])
    npix = int(maps.shape[2])
    nside = int(pde._infer_nside_from_npix(npix))
    return LoadedMaps(maps=maps, n_samples=n_samples, in_channels=in_channels, npix=npix, nside=nside)


# -----------------------------------------------------------------------------
# Split selection
# -----------------------------------------------------------------------------


def _choose_split_indices(n_samples: int, cfg_pretrain: Dict[str, Any], split_name: str, *, pde: Any) -> np.ndarray:
    if split_name == "all":
        return np.arange(n_samples, dtype=np.int64)

    split = pde._make_split_indices(
        n_samples,
        train_fraction=float(cfg_pretrain["train_fraction"]),
        val_fraction=float(cfg_pretrain["val_fraction"]),
        seed=int(cfg_pretrain["seed"]),
    )
    if split_name == "train":
        return np.asarray(split.train, dtype=np.int64)
    if split_name == "val":
        return np.asarray(split.val, dtype=np.int64)
    if split_name == "test":
        return np.asarray(split.test, dtype=np.int64)
    raise ValueError(f"Unknown split: {split_name}")


def _subsample_indices(indices: np.ndarray, *, max_maps: Optional[int], seed: int) -> np.ndarray:
    indices = np.asarray(indices, dtype=np.int64)
    if max_maps is None or indices.size <= int(max_maps):
        return indices.copy()
    rng = np.random.default_rng(int(seed))
    keep = rng.choice(indices, size=int(max_maps), replace=False)
    keep = np.asarray(np.sort(keep), dtype=np.int64)
    return keep


# -----------------------------------------------------------------------------
# Geometry helpers
# -----------------------------------------------------------------------------


def build_neighbors_8(nside: int, *, nest: bool = True) -> np.ndarray:
    ipix = np.arange(hp.nside2npix(int(nside)), dtype=np.int64)
    neigh = hp.get_all_neighbours(int(nside), ipix, nest=bool(nest))
    neigh = np.asarray(neigh, dtype=np.int64).T
    if neigh.ndim != 2 or neigh.shape[1] != 8:
        raise RuntimeError(f"Unexpected neighbor shape {neigh.shape}")
    return neigh


def _dilate_pixel_mask(mask: np.ndarray, neigh: np.ndarray, hops: int) -> np.ndarray:
    out = mask.astype(bool, copy=True)
    if hops <= 0:
        return out
    for _ in range(int(hops)):
        idx = np.flatnonzero(out)
        if idx.size <= 0:
            break
        nb = neigh[idx].reshape(-1)
        nb = nb[nb >= 0]
        out[nb] = True
    return out


def _dilate_pixels(pix: np.ndarray, neigh: np.ndarray, hops: int, npix: int) -> np.ndarray:
    mask = np.zeros((int(npix),), dtype=bool)
    if pix.size > 0:
        mask[np.asarray(pix, dtype=np.int64)] = True
    mask = _dilate_pixel_mask(mask, neigh, hops)
    return np.flatnonzero(mask).astype(np.int64)


def _angular_separation_deg(ra1: float, dec1: float, ra2: np.ndarray, dec2: np.ndarray) -> np.ndarray:
    sin_d1 = math.sin(dec1)
    cos_d1 = math.cos(dec1)
    sin_d2 = np.sin(dec2)
    cos_d2 = np.cos(dec2)
    cosang = sin_d1 * sin_d2 + cos_d1 * cos_d2 * np.cos(ra1 - ra2)
    cosang = np.clip(cosang, -1.0, 1.0)
    return np.rad2deg(np.arccos(cosang))


def _candidate_ra_dec_from_pix(nside: int, pix: np.ndarray, *, nest: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    theta, phi = hp.pix2ang(int(nside), np.asarray(pix, dtype=np.int64), nest=bool(nest))
    return np.mod(phi, 2.0 * np.pi), (np.pi / 2.0) - theta


# -----------------------------------------------------------------------------
# Candidate extraction
# -----------------------------------------------------------------------------


def _local_max_mask(score: np.ndarray, neigh: np.ndarray) -> np.ndarray:
    safe = neigh.copy()
    safe[safe < 0] = 0
    nbv = score[safe]
    if np.any(neigh < 0):
        nbv = nbv.copy()
        nbv[neigh < 0] = -np.inf
    return score > np.max(nbv, axis=1)


def _extract_component_peak_candidates(score: np.ndarray, tau: float, neigh: np.ndarray) -> CandidateMap:
    positive = np.asarray(score >= float(tau), dtype=bool)
    pos_idx = np.flatnonzero(positive)
    if pos_idx.size <= 0:
        return CandidateMap(
            pix=np.empty((0,), dtype=np.int64),
            score=np.empty((0,), dtype=np.float32),
            size=np.empty((0,), dtype=np.int32),
        )

    visited = np.zeros_like(positive, dtype=bool)
    cand_pix: List[int] = []
    cand_score: List[float] = []
    cand_size: List[int] = []

    for start in pos_idx:
        if visited[int(start)]:
            continue
        stack = [int(start)]
        visited[int(start)] = True
        comp: List[int] = []
        while stack:
            p = stack.pop()
            comp.append(p)
            nb = neigh[p]
            nb = nb[nb >= 0]
            for q in nb.tolist():
                iq = int(q)
                if positive[iq] and not visited[iq]:
                    visited[iq] = True
                    stack.append(iq)
        comp_arr = np.asarray(comp, dtype=np.int64)
        peak_local = int(np.argmax(score[comp_arr]))
        peak_pix = int(comp_arr[peak_local])
        cand_pix.append(peak_pix)
        cand_score.append(float(score[peak_pix]))
        cand_size.append(int(comp_arr.size))

    order = np.argsort(np.asarray(cand_score, dtype=float))[::-1]
    return CandidateMap(
        pix=np.asarray(cand_pix, dtype=np.int64)[order],
        score=np.asarray(cand_score, dtype=np.float32)[order],
        size=np.asarray(cand_size, dtype=np.int32)[order],
    )


def _extract_local_max_candidates(score: np.ndarray, tau: float, neigh: np.ndarray) -> CandidateMap:
    positive = np.asarray(score >= float(tau), dtype=bool)
    lm = _local_max_mask(score, neigh)
    pix = np.flatnonzero(positive & lm).astype(np.int64)
    if pix.size <= 0 and np.any(positive):
        return _extract_component_peak_candidates(score, tau, neigh)
    score_pix = np.asarray(score[pix], dtype=np.float32)
    order = np.argsort(score_pix.astype(float))[::-1]
    return CandidateMap(
        pix=pix[order],
        score=score_pix[order],
        size=np.ones((pix.size,), dtype=np.int32),
    )


def _extract_pixel_candidates(score: np.ndarray, tau: float) -> CandidateMap:
    pix = np.flatnonzero(score >= float(tau)).astype(np.int64)
    score_pix = np.asarray(score[pix], dtype=np.float32)
    order = np.argsort(score_pix.astype(float))[::-1]
    return CandidateMap(
        pix=pix[order],
        score=score_pix[order],
        size=np.ones((pix.size,), dtype=np.int32),
    )


def extract_candidates(score: np.ndarray, tau: float, neigh: np.ndarray, *, mode: str) -> CandidateMap:
    if mode == "component_peak":
        return _extract_component_peak_candidates(score, tau, neigh)
    if mode == "local_max":
        return _extract_local_max_candidates(score, tau, neigh)
    if mode == "pixel":
        return _extract_pixel_candidates(score, tau)
    raise ValueError(f"Unknown candidate mode: {mode}")


# -----------------------------------------------------------------------------
# Matching
# -----------------------------------------------------------------------------


def _neighbor_match_lookup(truth_pix: np.ndarray, neigh: np.ndarray, hops: int, npix: int) -> Dict[int, List[int]]:
    lookup: Dict[int, List[int]] = {}
    for it, pix in enumerate(np.asarray(truth_pix, dtype=np.int64)):
        allowed = _dilate_pixels(np.asarray([pix], dtype=np.int64), neigh, hops, npix)
        for q in allowed.tolist():
            lookup.setdefault(int(q), []).append(int(it))
    return lookup


@dataclass(frozen=True)
class MatchResult:
    cand_to_truth: np.ndarray
    truth_to_cand: np.ndarray
    separations_deg: np.ndarray


def match_candidates_to_truth(
    *,
    candidate_pix: np.ndarray,
    candidate_score: np.ndarray,
    truth_pix: np.ndarray,
    truth_ra: np.ndarray,
    truth_dec: np.ndarray,
    truth_mu: np.ndarray,
    nside: int,
    npix: int,
    neigh: np.ndarray,
    matching_mode: str,
    neighbor_hops: int,
    angular_radius_deg: Optional[float],
) -> MatchResult:
    n_cand = int(candidate_pix.size)
    n_truth = int(truth_pix.size)
    cand_to_truth = -np.ones((n_cand,), dtype=np.int64)
    truth_to_cand = -np.ones((n_truth,), dtype=np.int64)
    sep_out = np.full((n_cand,), np.nan, dtype=np.float64)

    if n_cand <= 0 or n_truth <= 0:
        return MatchResult(cand_to_truth=cand_to_truth, truth_to_cand=truth_to_cand, separations_deg=sep_out)

    use_neighbor = matching_mode in ("neighbor", "hybrid")
    use_angular = matching_mode in ("angular", "hybrid")
    if use_angular and (angular_radius_deg is None or angular_radius_deg <= 0.0):
        raise ValueError("angular matching requested but angular_radius_deg is not positive")

    cand_ra, cand_dec = _candidate_ra_dec_from_pix(nside, candidate_pix, nest=True)
    lookup = _neighbor_match_lookup(truth_pix, neigh, max(0, int(neighbor_hops)), npix) if use_neighbor else {}

    order = np.argsort(np.asarray(candidate_score, dtype=float))[::-1]
    matched_truth = np.zeros((n_truth,), dtype=bool)

    for ii in order.tolist():
        ipix = int(candidate_pix[ii])
        candidates: List[int] = []
        if use_neighbor:
            candidates.extend(lookup.get(ipix, []))
        if use_angular:
            sep = _angular_separation_deg(float(cand_ra[ii]), float(cand_dec[ii]), truth_ra, truth_dec)
            ang_ok = np.flatnonzero(sep <= float(angular_radius_deg)).astype(np.int64)
            candidates.extend(ang_ok.tolist())
        if not candidates:
            continue

        uniq = np.unique(np.asarray(candidates, dtype=np.int64))
        uniq = uniq[~matched_truth[uniq]]
        if uniq.size <= 0:
            continue

        sep = _angular_separation_deg(float(cand_ra[ii]), float(cand_dec[ii]), truth_ra[uniq], truth_dec[uniq])
        order_local = np.lexsort((-truth_mu[uniq].astype(np.float64), sep))
        best = int(uniq[int(order_local[0])])
        matched_truth[best] = True
        cand_to_truth[ii] = best
        truth_to_cand[best] = int(ii)
        sep_out[ii] = float(_angular_separation_deg(float(cand_ra[ii]), float(cand_dec[ii]), truth_ra[[best]], truth_dec[[best]])[0])

    return MatchResult(cand_to_truth=cand_to_truth, truth_to_cand=truth_to_cand, separations_deg=sep_out)


# -----------------------------------------------------------------------------
# Prediction helper
# -----------------------------------------------------------------------------


def _iter_preprocessed_batches(
    maps_counts: Any,
    indices: np.ndarray,
    *,
    batch_size: int,
    log1p_inputs: bool,
    map_mean: np.ndarray,
    map_std: np.ndarray,
    reorder_idx: Optional[np.ndarray],
) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    indices = np.asarray(indices, dtype=np.int64)
    batch_size = max(1, int(batch_size))
    for start in range(0, indices.size, batch_size):
        sl = indices[start : start + batch_size]
        x = np.asarray(maps_counts[sl], dtype=np.float32)  # (bs,B,npix)
        if reorder_idx is not None:
            x = x[..., reorder_idx]
        if log1p_inputs:
            x = np.log1p(x)
        x = (x - map_mean.reshape(1, -1, 1)) / (map_std.reshape(1, -1, 1) + 1.0e-6)
        x = np.swapaxes(x, 1, 2)  # (bs,npix,B)
        yield sl, x


# -----------------------------------------------------------------------------
# Evaluation core
# -----------------------------------------------------------------------------


def _truth_slice(catalog: LoadedTruthCatalog, map_index: int) -> slice:
    a = int(catalog.indptr[int(map_index)])
    b = int(catalog.indptr[int(map_index) + 1])
    return slice(a, b)


@dataclass
class _CutAccumulator:
    n_truth: int = 0
    n_matched: int = 0
    n_candidates: int = 0
    n_fp_candidates: int = 0
    n_maps_with_truth: int = 0
    sum_candidates: float = 0.0
    sum_fp_candidates: float = 0.0
    sum_count_bias: float = 0.0
    sum_abs_count_error: float = 0.0
    loc_separations_deg: List[float] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.loc_separations_deg is None:
            self.loc_separations_deg = []


@dataclass
class _ThresholdAccumulator:
    threshold: float
    n_maps: int = 0
    n_background_pixels: int = 0
    n_background_pixels_firing: int = 0
    n_predicted_pixels: int = 0
    n_pixels_total: int = 0
    cut_acc: Dict[str, _CutAccumulator] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.cut_acc is None:
            self.cut_acc = {}



def evaluate_detector_sourcelevel(
    *,
    checkpoint_path: str | Path,
    sim_dir: str | Path,
    outdir: str | Path,
    cfg: ValidationConfig = ValidationConfig(),
    device: str = "auto",
    project_root: Optional[str | Path] = None,
    deephpx_src_override: Optional[str | Path] = None,
) -> Dict[str, Any]:
    outdir = Path(outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    loaded = load_pretrained_unet(
        checkpoint_path,
        device=device,
        project_root=project_root,
        deephpx_src_override=deephpx_src_override,
    )
    pde = loaded.pde
    bundle = loaded.bundle

    sim_dir = Path(sim_dir).expanduser().resolve()
    maps_loaded = load_maps(sim_dir, pde=pde)
    truth_path = _resolve_truth_source_catalog_path(sim_dir)
    truth = load_truth_source_catalog(truth_path, target_nest=True)

    if truth.n_maps != maps_loaded.n_samples:
        raise ValueError(
            f"truth_source_catalog has {truth.n_maps} maps but maps_counts has {maps_loaded.n_samples}"
        )
    if truth.npix != maps_loaded.npix:
        raise ValueError(f"truth npix={truth.npix} does not match maps npix={maps_loaded.npix}")

    neigh = build_neighbors_8(maps_loaded.nside, nest=True)
    thresholds = _parse_score_thresholds(cfg)
    selected_indices = _choose_split_indices(
        maps_loaded.n_samples,
        cfg_pretrain=bundle["cfg"],
        split_name=str(cfg.split),
        pde=pde,
    )
    selected_indices = _subsample_indices(
        selected_indices,
        max_maps=cfg.max_maps,
        seed=int(cfg.subset_seed) + int(bundle["cfg"]["seed"]),
    )
    if selected_indices.size <= 0:
        raise ValueError(f"No maps selected for split={cfg.split}")

    preprocessing = bundle["preprocessing"]
    reorder_idx = preprocessing.get("reorder_ring_to_nest")
    if reorder_idx is not None:
        reorder_idx = np.asarray(reorder_idx, dtype=np.int64)
    map_mean = np.asarray(preprocessing["map_channel_mean"], dtype=np.float32)
    map_std = np.asarray(preprocessing["map_channel_std"], dtype=np.float32)
    log1p_inputs = bool(bundle["cfg"].get("log1p_inputs", False))

    store_floor = float(truth.meta.get("source_store_min_expected_counts", 0.0) or 0.0)
    requested_cut_values = tuple(sorted(set(float(v) for v in cfg.source_count_cuts)))
    cut_values = tuple(v for v in requested_cut_values if v + 1.0e-12 >= store_floor)
    primary_cut = max(float(cfg.primary_truth_min_expected_counts), store_floor)
    if primary_cut not in cut_values:
        cut_values = tuple(sorted(set(cut_values + (primary_cut,))))
    if len(cut_values) <= 0:
        cut_values = (primary_cut,)

    accs = [_ThresholdAccumulator(threshold=float(tau)) for tau in thresholds.tolist()]
    cand_catalog_rows: List[Dict[str, Any]] = []

    batch_iter = _iter_preprocessed_batches(
        maps_loaded.maps,
        selected_indices,
        batch_size=int(cfg.batch_size),
        log1p_inputs=log1p_inputs,
        map_mean=map_mean,
        map_std=map_std,
        reorder_idx=reorder_idx,
    )

    with torch.no_grad():
        for sl_indices, xb_np in batch_iter:
            xb = torch.from_numpy(xb_np).to(loaded.device)
            logits = loaded.unet(xb)
            probs = torch.sigmoid(logits).detach().cpu().numpy()[..., 0]  # (bs,npix)

            for bi in range(probs.shape[0]):
                global_idx = int(sl_indices[bi])
                prob = np.asarray(probs[bi], dtype=np.float32)

                ts = _truth_slice(truth, global_idx)
                truth_pix_all = np.asarray(truth.pix[ts], dtype=np.int64)
                truth_ra_all = np.asarray(truth.ra_rad[ts], dtype=np.float64)
                truth_dec_all = np.asarray(truth.dec_rad[ts], dtype=np.float64)
                truth_mu_all = np.asarray(truth.values[ts], dtype=np.float32)

                for acc in accs:
                    tau = float(acc.threshold)
                    pred_pix_mask = prob >= tau
                    acc.n_maps += 1
                    acc.n_predicted_pixels += int(np.count_nonzero(pred_pix_mask))
                    acc.n_pixels_total += int(prob.size)

                    for cut in cut_values:
                        key = _cut_key(cut)
                        if key not in acc.cut_acc:
                            acc.cut_acc[key] = _CutAccumulator()
                        cut_acc = acc.cut_acc[key]

                        truth_keep = truth_mu_all >= float(cut)
                        truth_pix = truth_pix_all[truth_keep]
                        truth_ra = truth_ra_all[truth_keep]
                        truth_dec = truth_dec_all[truth_keep]
                        truth_mu = truth_mu_all[truth_keep]

                        cut_acc.n_truth += int(truth_pix.size)
                        if truth_pix.size > 0:
                            cut_acc.n_maps_with_truth += 1

                        bg_mask = np.ones((maps_loaded.npix,), dtype=bool)
                        if truth_pix.size > 0:
                            truth_mask = np.zeros((maps_loaded.npix,), dtype=bool)
                            truth_mask[truth_pix] = True
                            truth_mask = _dilate_pixel_mask(truth_mask, neigh, int(cfg.background_exclusion_hops))
                            bg_mask = ~truth_mask
                        acc.n_background_pixels += int(np.count_nonzero(bg_mask))
                        acc.n_background_pixels_firing += int(np.count_nonzero(pred_pix_mask & bg_mask))

                        cand = extract_candidates(prob, tau, neigh, mode=str(cfg.candidate_mode))
                        cut_acc.n_candidates += int(cand.pix.size)
                        cut_acc.sum_candidates += float(cand.pix.size)

                        match = match_candidates_to_truth(
                            candidate_pix=cand.pix,
                            candidate_score=cand.score,
                            truth_pix=truth_pix,
                            truth_ra=truth_ra,
                            truth_dec=truth_dec,
                            truth_mu=truth_mu,
                            nside=maps_loaded.nside,
                            npix=maps_loaded.npix,
                            neigh=neigh,
                            matching_mode=str(cfg.matching_mode),
                            neighbor_hops=int(cfg.neighbor_hops),
                            angular_radius_deg=(None if cfg.angular_radius_deg is None else float(cfg.angular_radius_deg)),
                        )
                        n_matched = int(np.count_nonzero(match.cand_to_truth >= 0))
                        n_fp = int(cand.pix.size - n_matched)
                        cut_acc.n_matched += n_matched
                        cut_acc.n_fp_candidates += n_fp
                        cut_acc.sum_fp_candidates += float(n_fp)

                        truth_count = int(truth_pix.size)
                        pred_count = int(cand.pix.size)
                        if truth_count > 0:
                            cut_acc.sum_count_bias += float(pred_count - truth_count) / float(truth_count)
                            cut_acc.sum_abs_count_error += float(abs(pred_count - truth_count))

                        matched_sep = match.separations_deg[np.isfinite(match.separations_deg)]
                        if matched_sep.size > 0:
                            cut_acc.loc_separations_deg.extend(matched_sep.astype(float).tolist())

                        if cfg.write_candidate_catalog and acc.threshold == thresholds[0] and global_idx < int(cfg.candidate_catalog_max_maps):
                            for ic in range(cand.pix.size):
                                cand_catalog_rows.append({
                                    "map_index": global_idx,
                                    "threshold": tau,
                                    "cut": float(cut),
                                    "candidate_pix": int(cand.pix[ic]),
                                    "candidate_score": float(cand.score[ic]),
                                    "candidate_size": int(cand.size[ic]),
                                    "matched_truth": int(match.cand_to_truth[ic]),
                                    "separation_deg": (None if not np.isfinite(match.separations_deg[ic]) else float(match.separations_deg[ic])),
                                })

    rows: List[Dict[str, Any]] = []
    for acc in accs:
        row: Dict[str, Any] = {
            "threshold": float(acc.threshold),
            "split": str(cfg.split),
            "n_maps": int(acc.n_maps),
            "pixel_bg_fpr": float(acc.n_background_pixels_firing / max(acc.n_background_pixels, 1)),
            "pixel_bg_pred_fraction": float(acc.n_predicted_pixels / max(acc.n_pixels_total, 1)),
            "mean_predicted_pixels_per_map": float(acc.n_predicted_pixels / max(acc.n_maps, 1)),
        }
        loc_primary: List[float] = []
        fp_primary_mean = 0.0
        cand_primary_mean = 0.0
        for cut in cut_values:
            key = _cut_key(cut)
            ca = acc.cut_acc[key]
            precision = float(ca.n_matched / max(ca.n_candidates, 1))
            recall = float(ca.n_matched / max(ca.n_truth, 1))
            f1 = float(2.0 * precision * recall / max(precision + recall, 1.0e-12))
            contamination = float(ca.n_fp_candidates / max(ca.n_candidates, 1))
            count_bias_mean = float(ca.sum_count_bias / max(ca.n_maps_with_truth, 1))
            count_mae = float(ca.sum_abs_count_error / max(ca.n_maps_with_truth, 1))
            loc = np.asarray(ca.loc_separations_deg, dtype=np.float64)
            row[f"n_truth__{key}"] = int(ca.n_truth)
            row[f"n_matched__{key}"] = int(ca.n_matched)
            row[f"n_candidates__{key}"] = int(ca.n_candidates)
            row[f"n_fp_candidates__{key}"] = int(ca.n_fp_candidates)
            row[f"source_precision__{key}"] = precision
            row[f"source_recall__{key}"] = recall
            row[f"source_f1__{key}"] = f1
            row[f"candidate_contamination__{key}"] = contamination
            row[f"mean_candidates_per_map__{key}"] = float(ca.sum_candidates / max(acc.n_maps, 1))
            row[f"mean_fp_candidates_per_map__{key}"] = float(ca.sum_fp_candidates / max(acc.n_maps, 1))
            row[f"count_bias_mean__{key}"] = count_bias_mean
            row[f"count_mae__{key}"] = count_mae
            row[f"localization_mean_deg__{key}"] = (None if loc.size <= 0 else float(np.mean(loc)))
            row[f"localization_median_deg__{key}"] = (None if loc.size <= 0 else float(np.median(loc)))
            row[f"localization_p90_deg__{key}"] = (None if loc.size <= 0 else float(np.percentile(loc, 90.0)))
            if math.isclose(float(cut), primary_cut, rel_tol=0.0, abs_tol=1.0e-12):
                loc_primary = loc.astype(float).tolist()
                fp_primary_mean = float(ca.sum_fp_candidates / max(acc.n_maps, 1))
                cand_primary_mean = float(ca.sum_candidates / max(acc.n_maps, 1))

        locp = np.asarray(loc_primary, dtype=np.float64)
        row["mean_candidates_per_map"] = cand_primary_mean
        row["mean_fp_candidates_per_map"] = fp_primary_mean
        row["mean_localization_deg"] = (float(np.mean(locp)) if locp.size > 0 else float("nan"))
        row["median_localization_deg"] = (float(np.median(locp)) if locp.size > 0 else float("nan"))
        row["p90_localization_deg"] = (float(np.percentile(locp, 90.0)) if locp.size > 0 else float("nan"))
        rows.append(row)

    primary_key = f"{cfg.primary_metric}__{_cut_key(primary_cut)}"
    best_idx = int(np.nanargmax(np.asarray([float(r.get(primary_key, float("nan"))) for r in rows], dtype=float)))
    rows[best_idx]["selected_by_primary_metric"] = True

    low_fpr_idx: Optional[int] = None
    if cfg.paperlike_fpr_target is not None:
        eligible = [
            (i, r)
            for i, r in enumerate(rows)
            if float(r["pixel_bg_fpr"]) <= float(cfg.paperlike_fpr_target)
        ]
        if eligible:
            vals = np.asarray([float(r.get(f"source_recall__{_cut_key(primary_cut)}", 0.0)) for _i, r in eligible], dtype=float)
            low_fpr_idx = int(eligible[int(np.nanargmax(vals))][0])
            rows[low_fpr_idx]["selected_by_low_fpr_rule"] = True

    sweep_csv = outdir / f"10_source_level_threshold_sweep_{cfg.split}.csv"
    _ensure_parent(sweep_csv)
    if rows:
        fieldnames = list(rows[0].keys())
        with sweep_csv.open("w", newline="", encoding="utf-8") as fcsv:
            writer = csv.DictWriter(fcsv, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow(row)

    summary_json = outdir / f"10_source_level_summary_{cfg.split}.json"
    summary = {
        "checkpoint_path": str(Path(checkpoint_path).expanduser().resolve()),
        "sim_dir": str(sim_dir),
        "truth_source_catalog_path": str(truth.path),
        "split": str(cfg.split),
        "n_maps_evaluated": int(selected_indices.size),
        "selected_indices": selected_indices.tolist(),
        "validation_config": asdict(cfg),
        "catalog_meta": truth.meta,
        "source_catalog_store_floor": float(store_floor),
        "requested_source_count_cuts": [float(v) for v in requested_cut_values],
        "effective_source_count_cuts": [float(v) for v in cut_values],
        "threshold_sweep_csv": str(sweep_csv),
        "summary_json": str(summary_json),
        "best_by_primary_metric": rows[best_idx],
        "best_by_low_fpr_rule": (None if low_fpr_idx is None else rows[low_fpr_idx]),
        "threshold_rows": rows,
    }

    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    plot_path = outdir / f"10_source_level_diagnostics_{cfg.split}.png"
    _plot_threshold_diagnostics(
        rows=rows,
        primary_cut=primary_cut,
        primary_metric=str(cfg.primary_metric),
        outpath=plot_path,
    )
    summary["diagnostic_png"] = str(plot_path)
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if cfg.write_candidate_catalog and cand_catalog_rows:
        cat_csv = outdir / f"10_source_level_candidates_{cfg.split}.csv"
        with cat_csv.open("w", newline="", encoding="utf-8") as fcsv:
            fieldnames = list(cand_catalog_rows[0].keys())
            writer = csv.DictWriter(fcsv, fieldnames=fieldnames)
            writer.writeheader()
            for row in cand_catalog_rows:
                writer.writerow(row)
        summary["candidate_catalog_csv"] = str(cat_csv)
        summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary


# -----------------------------------------------------------------------------
# Plotting / selection helpers
# -----------------------------------------------------------------------------


def _plot_threshold_diagnostics(*, rows: Sequence[Dict[str, Any]], primary_cut: float, primary_metric: str, outpath: Path) -> None:
    import matplotlib.pyplot as plt

    if not rows:
        fig = plt.figure(figsize=(6, 4))
        plt.text(0.5, 0.5, "No rows", ha="center", va="center")
        plt.tight_layout()
        fig.savefig(outpath, dpi=160)
        plt.close(fig)
        return

    tau = np.asarray([float(r["threshold"]) for r in rows], dtype=float)
    cut_key = _cut_key(primary_cut)
    recall = np.asarray([float(r.get(f"source_recall__{cut_key}", np.nan)) for r in rows], dtype=float)
    precision = np.asarray([float(r.get(f"source_precision__{cut_key}", np.nan)) for r in rows], dtype=float)
    f1 = np.asarray([float(r.get(f"source_f1__{cut_key}", np.nan)) for r in rows], dtype=float)
    fpr = np.asarray([float(r.get("pixel_bg_fpr", np.nan)) for r in rows], dtype=float)
    count_bias = np.asarray([float(r.get(f"count_bias_mean__{cut_key}", np.nan)) for r in rows], dtype=float)

    fig = plt.figure(figsize=(14, 4.2))

    ax1 = fig.add_subplot(1, 3, 1)
    ax1.plot(np.clip(fpr, 1.0e-12, None), recall, marker="o")
    ax1.set_xscale("log")
    ax1.set_xlabel("Background-pixel false-positive rate")
    ax1.set_ylabel(f"Source recall ({cut_key})")
    ax1.set_title("ROC-like curve")

    ax2 = fig.add_subplot(1, 3, 2)
    ax2.plot(tau, precision, marker="o", label="precision")
    ax2.plot(tau, recall, marker="o", label="recall")
    ax2.plot(tau, f1, marker="o", label=primary_metric)
    ax2.set_xlabel("Score threshold")
    ax2.set_ylabel("Metric value")
    ax2.set_title(f"Source metrics ({cut_key})")
    ax2.legend(loc="best")

    ax3 = fig.add_subplot(1, 3, 3)
    ax3.plot(tau, count_bias, marker="o")
    ax3.axhline(0.0, linestyle="--", linewidth=1.0)
    ax3.set_xlabel("Score threshold")
    ax3.set_ylabel("Mean source-count bias")
    ax3.set_title(f"Count bias ({cut_key})")

    fig.tight_layout()
    fig.savefig(outpath, dpi=180)
    plt.close(fig)


# -----------------------------------------------------------------------------
# CLI helpers
# -----------------------------------------------------------------------------


def parse_float_list(text: Optional[str]) -> Optional[Tuple[float, ...]]:
    if text is None:
        return None
    s = str(text).strip()
    if s == "":
        return None
    return tuple(float(v.strip()) for v in s.split(",") if v.strip() != "")


def config_from_args(args: Any) -> ValidationConfig:
    thr = parse_float_list(getattr(args, "score_thresholds", None))
    cuts = parse_float_list(getattr(args, "source_count_cuts", None))
    return ValidationConfig(
        split=str(args.split),
        max_maps=(None if args.max_maps is None else int(args.max_maps)),
        subset_seed=int(args.subset_seed),
        score_thresholds=(None if thr is None else tuple(float(v) for v in thr)),
        score_threshold_min=float(args.score_threshold_min),
        score_threshold_max=float(args.score_threshold_max),
        score_threshold_count=int(args.score_threshold_count),
        source_count_cuts=(ValidationConfig().source_count_cuts if cuts is None else tuple(float(v) for v in cuts)),
        primary_truth_min_expected_counts=float(args.primary_truth_min_expected_counts),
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
        candidate_catalog_max_maps=int(args.candidate_catalog_max_maps),
    )
