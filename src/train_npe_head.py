"""Frozen-embedding Neural Posterior Estimation head for IceCube simulations."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:  # pragma: no cover
    from sbi.utils import BoxUniform


@dataclass(frozen=True)
class NPEHeadConfig:
    seed: int = 4698

    # Default first experiment: 10A mu3
    pretrained_label: str = "10A_source_threshold_mu3"
    source_count_threshold: float = 3.0
    require_mu3: bool = True
    allow_non_mu3: bool = False

    # Global train-pool / external coverage-validation / final test split
    train_fraction: float = 0.80
    val_fraction: float = 0.10
    max_maps: Optional[int] = None

    # Embedding materialization
    batch_size_embed: int = 16
    num_workers: int = 0
    device: str = "auto"

    # Theta handling
    theta_columns: Tuple[str, ...] = (
        "log10_n0",
        "log10_L_TeV_s",
        "gamma",
        "p1",
        "p2",
        "zc",
    )
    use_d_parameterization: bool = True

    # Standardization
    standardize_theta: bool = True
    standardize_x: bool = True

    # Additional summaries
    append_global_count_features: bool = True
    global_feature_mode: str = "counts_energy_and_declination"
    n_declination_bands: int = 8

    # NPE density estimator
    density_estimator: str = "maf"
    hidden_features: int = 128
    num_transforms: int = 8

    # NPE optimization and internal early stopping.
    # This validation fraction is applied only within train_pool.
    validation_fraction_for_early_stopping: float = 0.10
    training_batch_size: int = 512
    learning_rate: float = 5.0e-4
    max_num_epochs: int = 300
    stop_after_epochs: int = 30
    clip_max_norm: Optional[float] = 5.0

    # Validation diagnostics on external coverage-validation split
    num_posterior_samples: int = 4096
    num_validation_mocks: int = 128
    coverage_levels: Tuple[float, ...] = (0.50, 0.68, 0.90, 0.95)

    # Output behavior
    save_embedding_bank: bool = True
    overwrite: bool = False


@dataclass(frozen=True)
class NPEHeadArtifacts:
    outdir: Path
    config_json: Path
    bank_meta_json: Path
    theta_columns_json: Path
    embedding_bank: Path
    global_features_bank: Optional[Path]
    x_sbi_bank: Path
    theta_bank: Path
    split_npz: Path
    normalization_json: Path
    npe_training_meta_json: Path
    density_estimator_pt: Path
    posterior_pt: Path
    diagnostics_json: Path
    posterior_samples_npz: Path
    plots_dir: Path


_MU3_TOKENS = ("source_threshold_mu3", "threshold_mu3", "mu3")
_DECLINATION_BAND_CACHE: Dict[Tuple[int, bool, int], np.ndarray] = {}


def _make_artifacts(outdir: Path, *, global_features: bool = True) -> NPEHeadArtifacts:
    return NPEHeadArtifacts(
        outdir=outdir,
        config_json=outdir / "config.json",
        bank_meta_json=outdir / "bank_meta.json",
        theta_columns_json=outdir / "theta_columns.json",
        embedding_bank=outdir / "embeddings.npy",
        global_features_bank=(outdir / "global_features.npy" if global_features else None),
        x_sbi_bank=outdir / "x_sbi.npy",
        theta_bank=outdir / "theta_sbi.npy",
        split_npz=outdir / "split_indices.npz",
        normalization_json=outdir / "normalization.json",
        npe_training_meta_json=outdir / "npe_training_meta.json",
        density_estimator_pt=outdir / "density_estimator.pt",
        posterior_pt=outdir / "posterior.pt",
        diagnostics_json=outdir / "diagnostics.json",
        posterior_samples_npz=outdir / "posterior_samples_val.npz",
        plots_dir=outdir / "plots",
    )


def _json_safe(obj: Any) -> Any:
    if is_dataclass(obj):
        return _json_safe(asdict(obj))
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().numpy().tolist()
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def write_json(path: str | Path, payload: Any) -> None:
    """Write a JSON file with project-friendly conversion for numpy and Paths."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(payload), indent=2, sort_keys=True), encoding="utf-8")


def _read_json_if_exists(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve_device(device: str) -> torch.device:
    if str(device) == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(str(device))


def _torch_load(path: str | Path, *, map_location: Any = None) -> Any:
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:  # Older torch.
        return torch.load(path, map_location=map_location)


def _path_contains_mu3(path: Path) -> bool:
    text = str(path).lower()
    return any(token in text for token in _MU3_TOKENS)


def _is_close_threshold(value: Any, threshold: float) -> bool:
    try:
        return bool(np.isclose(float(value), float(threshold), rtol=0.0, atol=1.0e-6))
    except Exception:
        return False


def enforce_mu3_consistency(
    *,
    sim_dir: Path,
    embedding_checkpoint: Path,
    cfg: NPEHeadConfig,
) -> Dict[str, Any]:
    """Require the default frozen baseline to point at the 10A mu3 assets."""
    sim_dir = Path(sim_dir).expanduser().resolve()
    embedding_checkpoint = Path(embedding_checkpoint).expanduser().resolve()

    sim_dir_contains_mu3 = _path_contains_mu3(sim_dir)
    checkpoint_path_contains_mu3 = _path_contains_mu3(embedding_checkpoint)

    metadata_threshold: Optional[float] = None
    sim_meta_threshold_ok: Optional[bool] = None
    source_meta = _read_json_if_exists(sim_dir / "source_threshold_truth_meta.json")
    if source_meta is not None and "min_source_expected_counts" in source_meta:
        metadata_threshold = float(source_meta["min_source_expected_counts"])
        sim_meta_threshold_ok = _is_close_threshold(metadata_threshold, cfg.source_count_threshold)

    run_notes = _read_json_if_exists(embedding_checkpoint.parent / "run_notes.json")
    run_notes_label_contains_mu3: Optional[bool] = None
    run_notes_threshold: Optional[float] = None
    run_notes_truth_threshold: Optional[float] = None
    run_notes_ok: Optional[bool] = None
    if run_notes is not None:
        run_label = str(run_notes.get("run_label", ""))
        run_notes_label_contains_mu3 = "mu3" in run_label.lower()
        if "source_count_threshold" in run_notes:
            run_notes_threshold = float(run_notes["source_count_threshold"])
        elif isinstance(run_notes.get("cli_args"), dict) and "source_count_threshold" in run_notes["cli_args"]:
            value = run_notes["cli_args"]["source_count_threshold"]
            if value is not None:
                run_notes_threshold = float(value)

        truth_meta = run_notes.get("truth_materialization_meta")
        if isinstance(truth_meta, dict) and "min_source_expected_counts" in truth_meta:
            run_notes_truth_threshold = float(truth_meta["min_source_expected_counts"])

        threshold_checks = [
            _is_close_threshold(v, cfg.source_count_threshold)
            for v in (run_notes_threshold, run_notes_truth_threshold)
            if v is not None
        ]
        explicit_bad_threshold = bool(threshold_checks) and not any(threshold_checks)
        run_notes_ok = bool(run_notes_label_contains_mu3 or any(threshold_checks))
        if explicit_bad_threshold:
            run_notes_ok = False

    meta = {
        "required_pretrained_label": cfg.pretrained_label,
        "required_source_count_threshold": float(cfg.source_count_threshold),
        "allow_non_mu3": bool(cfg.allow_non_mu3),
        "sim_dir_contains_mu3": bool(sim_dir_contains_mu3),
        "checkpoint_path_contains_mu3": bool(checkpoint_path_contains_mu3),
        "metadata_threshold": metadata_threshold,
        "sim_metadata_threshold_ok": sim_meta_threshold_ok,
        "run_notes_label_contains_mu3": run_notes_label_contains_mu3,
        "run_notes_source_count_threshold": run_notes_threshold,
        "run_notes_truth_min_source_expected_counts": run_notes_truth_threshold,
        "run_notes_ok": run_notes_ok,
        "passed": True,
        "warning": None,
    }

    if cfg.allow_non_mu3:
        meta["warning"] = "allow_non_mu3=True"
        return meta
    if not cfg.require_mu3:
        return meta

    checks = [sim_dir_contains_mu3, checkpoint_path_contains_mu3]
    if sim_meta_threshold_ok is not None:
        checks.append(sim_meta_threshold_ok)
    if run_notes_ok is not None:
        checks.append(run_notes_ok)

    if not all(bool(v) for v in checks):
        meta["passed"] = False
        message = (
            "Default NPE run requires the 10A mu3 pretrained embedding. "
            "The provided sim_dir or checkpoint does not look like mu3. "
            "Pass --allow-non-mu3 only if this is intentional."
        )
        raise ValueError(message)

    return meta


def load_theta_for_sbi(
    theta_csv_path: str | Path,
    cfg: NPEHeadConfig,
) -> Tuple[np.ndarray, List[str], Dict[str, Any]]:
    import pandas as pd

    theta_csv_path = Path(theta_csv_path).expanduser().resolve()
    if not theta_csv_path.exists():
        raise FileNotFoundError(f"Missing theta CSV: {theta_csv_path}")

    df = pd.read_csv(theta_csv_path)
    input_cols = list(cfg.theta_columns)
    missing = [c for c in input_cols if c not in df.columns]
    if missing:
        raise ValueError(f"theta.csv is missing required columns: {missing}")

    theta_in = df.loc[:, input_cols].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(theta_in)):
        bad = np.argwhere(~np.isfinite(theta_in))
        raise ValueError(f"theta.csv contains NaN or inf entries, first bad index={bad[0].tolist()}")

    if cfg.use_d_parameterization:
        p1 = theta_in[:, input_cols.index("p1")]
        p2 = theta_in[:, input_cols.index("p2")]
        d = p2 - p1
        out_cols = [
            "log10_n0",
            "log10_L_TeV_s",
            "gamma",
            "p1",
            "d_p2_minus_p1",
            "zc",
        ]
        theta_out = np.column_stack(
            [
                theta_in[:, input_cols.index("log10_n0")],
                theta_in[:, input_cols.index("log10_L_TeV_s")],
                theta_in[:, input_cols.index("gamma")],
                p1,
                d,
                theta_in[:, input_cols.index("zc")],
            ]
        )
    else:
        out_cols = input_cols
        theta_out = theta_in

    if not np.all(np.isfinite(theta_out)):
        raise ValueError("Transformed theta contains NaN or inf entries.")

    metadata = {
        "theta_columns_input": input_cols,
        "theta_columns_output": out_cols,
        "use_d_parameterization": bool(cfg.use_d_parameterization),
        "physical_reconstruction_note": (
            "If using d parameterization, p2 = p1 + d_p2_minus_p1."
        ),
    }
    return theta_out.astype(np.float32), out_cols, metadata


def make_split_indices(
    n: int,
    cfg: NPEHeadConfig,
) -> Dict[str, np.ndarray]:
    n = int(n)
    if n <= 0:
        raise ValueError("n must be positive.")
    if not (0.0 < float(cfg.train_fraction) < 1.0):
        raise ValueError("cfg.train_fraction must be in (0, 1).")
    if not (0.0 < float(cfg.val_fraction) < 1.0):
        raise ValueError("cfg.val_fraction must be in (0, 1).")
    if float(cfg.train_fraction) + float(cfg.val_fraction) >= 1.0:
        raise ValueError("cfg.train_fraction + cfg.val_fraction must be < 1.")

    rng = np.random.default_rng(int(cfg.seed))
    idx = np.arange(n, dtype=np.int64)
    rng.shuffle(idx)

    n_train = int(math.floor(n * float(cfg.train_fraction)))
    n_val = int(math.floor(n * float(cfg.val_fraction)))
    n_test = n - n_train - n_val
    if min(n_train, n_val, n_test) <= 0:
        raise ValueError(
            f"Empty split for n={n}: train={n_train}, val={n_val}, test={n_test}"
        )

    splits = {
        "train": np.asarray(idx[:n_train], dtype=np.int64),
        "val": np.asarray(idx[n_train : n_train + n_val], dtype=np.int64),
        "test": np.asarray(idx[n_train + n_val :], dtype=np.int64),
    }

    all_idx = np.concatenate([splits["train"], splits["val"], splits["test"]])
    if len(np.unique(all_idx)) != n or set(all_idx.tolist()) != set(range(n)):
        raise RuntimeError("Internal split error: indices are not disjoint and exhaustive.")
    return splits


def open_maps_counts(sim_dir: str | Path) -> Any:
    sim_dir = Path(sim_dir).expanduser().resolve()
    maps_zarr = sim_dir / "maps_counts.zarr"
    maps_npy = sim_dir / "maps_counts.npy"

    if maps_zarr.exists():
        try:
            import zarr  # type: ignore
        except Exception as exc:  # pragma: no cover
            raise ImportError(
                "zarr is required to read maps_counts.zarr. Install zarr and numcodecs."
            ) from exc
        obj = zarr.open(str(maps_zarr), mode="r")
        if hasattr(obj, "keys") and "maps_counts" in obj:
            obj = obj["maps_counts"]
        maps = obj
    elif maps_npy.exists():
        maps = np.load(maps_npy, mmap_mode="r")
    else:
        raise FileNotFoundError(f"Could not find maps_counts.zarr or maps_counts.npy in {sim_dir}")

    shape = getattr(maps, "shape", None)
    if shape is None or len(shape) != 3:
        raise ValueError(f"Expected maps_counts shape (N, B, npix), got {shape}")
    return maps


def _infer_nside_from_npix(npix: int) -> int:
    nside_f = math.sqrt(float(npix) / 12.0)
    nside = int(round(nside_f))
    if 12 * nside * nside != int(npix):
        raise ValueError(f"npix={npix} is not a valid HEALPix pixel count")
    return nside


def infer_map_geometry(
    sim_dir: Path,
    maps: Any,
) -> Dict[str, Any]:
    sim_dir = Path(sim_dir).expanduser().resolve()
    shape = tuple(int(v) for v in getattr(maps, "shape"))
    if len(shape) != 3:
        raise ValueError(f"Expected maps_counts shape (N, B, npix), got {shape}")

    n_samples, n_energy_bins, npix = shape
    meta = _read_json_if_exists(sim_dir / "meta.json") or {}
    derived = meta.get("derived", {}) if isinstance(meta.get("derived"), dict) else {}

    nside = int(derived.get("nside", meta.get("nside", _infer_nside_from_npix(npix))))
    if int(npix) != 12 * nside * nside:
        raise ValueError(f"npix={npix} is inconsistent with nside={nside}")

    if "nest" in derived:
        nest = bool(derived["nest"])
        nest_source = "meta.derived.nest"
    elif "nest" in meta:
        nest = bool(meta["nest"])
        nest_source = "meta.nest"
    else:
        nest = False
        nest_source = "default_false"

    energy_edges = derived.get("energy_edges_GeV", meta.get("energy_edges_GeV"))
    return {
        "n_samples": int(n_samples),
        "n_energy_bins": int(n_energy_bins),
        "npix": int(npix),
        "nside": int(nside),
        "nest": bool(nest),
        "nest_source": nest_source,
        "energy_edges_GeV": (None if energy_edges is None else list(energy_edges)),
    }


def _bundle_cfg_get(bundle: Dict[str, Any], key: str, default: Any = None) -> Any:
    cfg = bundle.get("cfg", {})
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def _get_preprocessing(bundle: Dict[str, Any]) -> Dict[str, Any]:
    pre = bundle.get("preprocessing")
    if pre is None:
        pre = bundle.get("preprocess")
    if not isinstance(pre, dict):
        raise ValueError("Embedding checkpoint bundle is missing preprocessing metadata.")
    return pre


def _get_first_present(mapping: Dict[str, Any], keys: Sequence[str]) -> Any:
    for key in keys:
        if key in mapping:
            return mapping[key]
    return None


def _get_channel_stats(preprocessing: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    mean = _get_first_present(
        preprocessing,
        ("map_channel_mean", "channel_mean", "mean"),
    )
    std = _get_first_present(
        preprocessing,
        ("map_channel_std", "channel_std", "std"),
    )
    if mean is None or std is None:
        raise ValueError(
            "Checkpoint preprocessing is missing per-channel mean/std arrays."
        )
    return np.asarray(mean, dtype=np.float32), np.asarray(std, dtype=np.float32)


def _get_reorder_index(preprocessing: Dict[str, Any]) -> Optional[np.ndarray]:
    reorder = _get_first_present(
        preprocessing,
        ("reorder_ring_to_nest", "ring_to_nest", "reorder_index"),
    )
    if reorder is None:
        return None
    arr = np.asarray(reorder, dtype=np.int64)
    if arr.size == 0:
        return None
    return arr


def _bundle_log1p_inputs(bundle: Dict[str, Any], preprocessing: Dict[str, Any]) -> bool:
    if "log1p_inputs" in preprocessing:
        return bool(preprocessing["log1p_inputs"])
    return bool(_bundle_cfg_get(bundle, "log1p_inputs", False))


def prepare_map_tensor_for_embedding(
    x_bpix: np.ndarray,
    bundle: Dict[str, Any],
    device: torch.device,
) -> torch.Tensor:
    x = np.asarray(x_bpix, dtype=np.float32).copy()
    if x.ndim != 2:
        raise ValueError(f"Expected one map with shape (B, npix), got {x.shape}")
    n_channels, npix = int(x.shape[0]), int(x.shape[1])

    preprocessing = _get_preprocessing(bundle)
    mean, std = _get_channel_stats(preprocessing)
    if mean.shape != (n_channels,) or std.shape != (n_channels,):
        raise ValueError(
            "Channel mismatch between map and checkpoint preprocessing: "
            f"map has B={n_channels}, mean shape={mean.shape}, std shape={std.shape}"
        )

    if _bundle_log1p_inputs(bundle, preprocessing):
        x = np.log1p(x)

    std_safe = np.where(std <= 1.0e-6, 1.0e-6, std)
    x = (x - mean.reshape(-1, 1)) / std_safe.reshape(-1, 1)

    reorder = _get_reorder_index(preprocessing)
    if reorder is not None:
        if reorder.shape != (npix,):
            raise ValueError(
                f"RING-to-NEST reorder length {reorder.shape} does not match npix={npix}"
            )
        x = x[:, reorder]

    x = np.swapaxes(x, 0, 1)  # (B, npix) -> (npix, B)
    return torch.as_tensor(x, dtype=torch.float32, device=device).unsqueeze(0)


def _declination_band_indices(nside: int, nest: bool, n_declination_bands: int) -> np.ndarray:
    key = (int(nside), bool(nest), int(n_declination_bands))
    cached = _DECLINATION_BAND_CACHE.get(key)
    if cached is not None:
        return cached

    try:
        import healpy as hp  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise ImportError("healpy is required to compute declination-band count features.") from exc

    npix = 12 * int(nside) * int(nside)
    pix = np.arange(npix, dtype=np.int64)
    theta, _phi = hp.pix2ang(int(nside), pix, nest=bool(nest))
    sin_dec = np.cos(theta)
    edges = np.linspace(-1.0, 1.0, int(n_declination_bands) + 1)
    bands = np.digitize(sin_dec, edges[1:-1], right=False).astype(np.int64)
    bands = np.clip(bands, 0, int(n_declination_bands) - 1)
    _DECLINATION_BAND_CACHE[key] = bands
    return bands


def compute_global_features(
    x_bpix: np.ndarray,
    *,
    nside: int,
    nest: bool,
    n_declination_bands: int,
) -> np.ndarray:
    x = np.asarray(x_bpix, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"Expected x_bpix shape (B, npix), got {x.shape}")
    if int(n_declination_bands) <= 0:
        raise ValueError("n_declination_bands must be positive.")

    n_channels, npix = int(x.shape[0]), int(x.shape[1])
    expected_npix = 12 * int(nside) * int(nside)
    if npix != expected_npix:
        raise ValueError(f"Map npix={npix} is inconsistent with nside={nside}")

    total_per_energy = np.sum(x, axis=1)
    total_all = np.asarray([np.sum(total_per_energy)], dtype=np.float64)
    bands = _declination_band_indices(int(nside), bool(nest), int(n_declination_bands))

    band_counts = np.zeros((n_channels, int(n_declination_bands)), dtype=np.float64)
    for band in range(int(n_declination_bands)):
        mask = bands == band
        band_counts[:, band] = np.sum(x[:, mask], axis=1)

    features = np.concatenate(
        [
            total_per_energy,
            np.log1p(total_per_energy),
            total_all,
            np.log1p(total_all),
            band_counts.reshape(-1),
        ]
    ).astype(np.float32)

    if not np.all(np.isfinite(features)):
        raise ValueError("Global count features contain NaN or inf values.")
    return features


def _guard_overwrite(paths: Sequence[Optional[Path]], cfg: NPEHeadConfig) -> None:
    if cfg.overwrite:
        return
    existing = [str(p) for p in paths if p is not None and Path(p).exists()]
    if existing:
        preview = ", ".join(existing[:5])
        raise FileExistsError(
            f"Refusing to overwrite existing NPE outputs: {preview}. Pass overwrite=True or --overwrite."
        )


def materialize_sbi_bank(
    *,
    sim_dir: str | Path,
    embedding_checkpoint: str | Path,
    outdir: str | Path,
    cfg: NPEHeadConfig,
    project_root: Optional[str | Path] = None,
    deephpx_src_override: Optional[str | Path] = None,
) -> Dict[str, Any]:
    sim_dir = Path(sim_dir).expanduser().resolve()
    embedding_checkpoint = Path(embedding_checkpoint).expanduser().resolve()
    outdir = Path(outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    artifacts = _make_artifacts(outdir, global_features=cfg.append_global_count_features)

    _guard_overwrite(
        [
            artifacts.embedding_bank,
            artifacts.global_features_bank,
            artifacts.x_sbi_bank,
            artifacts.theta_bank,
            artifacts.theta_columns_json,
            artifacts.bank_meta_json,
        ],
        cfg,
    )

    mu3_check = enforce_mu3_consistency(
        sim_dir=sim_dir,
        embedding_checkpoint=embedding_checkpoint,
        cfg=cfg,
    )

    maps = open_maps_counts(sim_dir)
    geometry = infer_map_geometry(sim_dir, maps)
    theta_sbi_all, theta_columns, theta_meta = load_theta_for_sbi(sim_dir / "theta.csv", cfg)

    n_maps = int(geometry["n_samples"])
    if theta_sbi_all.shape[0] != n_maps:
        raise ValueError(
            f"theta.csv has {theta_sbi_all.shape[0]} rows but maps_counts has {n_maps} maps."
        )
    n_selected = n_maps if cfg.max_maps is None else min(int(cfg.max_maps), n_maps)
    if n_selected <= 0:
        raise ValueError("Selected zero maps; cfg.max_maps must be positive when set.")

    device_t = _resolve_device(cfg.device)
    from pretrain_deephpx_embedding import load_pretrained_embedding_net

    embedding_net, bundle = load_pretrained_embedding_net(
        embedding_checkpoint,
        device=str(device_t),
        project_root=project_root,
        deephpx_src_override=deephpx_src_override,
    )
    embedding_net.eval()
    for param in embedding_net.parameters():
        param.requires_grad_(False)

    preprocessing = _get_preprocessing(bundle)
    reorder = _get_reorder_index(preprocessing)
    log1p_applied = _bundle_log1p_inputs(bundle, preprocessing)
    if geometry.get("nest_source") == "default_false" and reorder is None:
        geometry["nest"] = True
        geometry["nest_source"] = "checkpoint_preprocessing_no_ring_to_nest_reorder"

    if cfg.append_global_count_features and cfg.global_feature_mode != "counts_energy_and_declination":
        raise ValueError(
            f"Unsupported global_feature_mode={cfg.global_feature_mode!r}; "
            "only 'counts_energy_and_declination' is implemented."
        )

    batch_size = max(1, int(cfg.batch_size_embed))
    embedding_chunks: List[np.ndarray] = []
    global_features: List[np.ndarray] = []
    next_progress = 1000

    print(f"[npe-bank] Materializing {n_selected} maps on device={device_t}")
    with torch.inference_mode():
        for start in range(0, n_selected, batch_size):
            stop = min(start + batch_size, n_selected)
            tensors: List[torch.Tensor] = []
            for i in range(start, stop):
                x_bpix = np.asarray(maps[i], dtype=np.float32)
                tensors.append(prepare_map_tensor_for_embedding(x_bpix, bundle, device_t))
                if cfg.append_global_count_features:
                    global_features.append(
                        compute_global_features(
                            x_bpix,
                            nside=int(geometry["nside"]),
                            nest=bool(geometry["nest"]),
                            n_declination_bands=int(cfg.n_declination_bands),
                        )
                    )
            xb = torch.cat(tensors, dim=0)
            z = embedding_net(xb)
            z_np = z.detach().cpu().numpy()
            if z_np.ndim > 2:
                z_np = z_np.reshape(z_np.shape[0], -1)
            embedding_chunks.append(z_np.astype(np.float32))

            processed = stop
            if processed >= next_progress or processed == n_selected:
                print(f"[npe-bank] processed {processed}/{n_selected} maps")
                while next_progress <= processed:
                    next_progress += 1000

    embeddings = np.concatenate(embedding_chunks, axis=0).astype(np.float32)
    if not np.all(np.isfinite(embeddings)):
        raise ValueError("Embeddings contain NaN or inf values.")

    global_arr: Optional[np.ndarray]
    if cfg.append_global_count_features:
        global_arr = np.stack(global_features, axis=0).astype(np.float32)
        if not np.all(np.isfinite(global_arr)):
            raise ValueError("Global features contain NaN or inf values.")
        x_sbi = np.concatenate([embeddings, global_arr], axis=1).astype(np.float32)
    else:
        global_arr = None
        x_sbi = embeddings

    theta_sbi = theta_sbi_all[:n_selected].astype(np.float32)
    if not np.all(np.isfinite(theta_sbi)):
        raise ValueError("theta_sbi contains NaN or inf values.")
    if not np.all(np.isfinite(x_sbi)):
        raise ValueError("x_sbi contains NaN or inf values.")

    if cfg.save_embedding_bank:
        np.save(artifacts.embedding_bank, embeddings)
        if global_arr is not None and artifacts.global_features_bank is not None:
            np.save(artifacts.global_features_bank, global_arr)
    np.save(artifacts.x_sbi_bank, x_sbi)
    np.save(artifacts.theta_bank, theta_sbi)

    theta_columns_payload = {
        "theta_columns": theta_columns,
        "metadata": theta_meta,
    }
    write_json(artifacts.theta_columns_json, theta_columns_payload)

    bank_meta = {
        "maps_shape": list(getattr(maps, "shape")),
        "selected_n": int(n_selected),
        "nside": int(geometry["nside"]),
        "npix": int(geometry["npix"]),
        "n_energy_bins": int(geometry["n_energy_bins"]),
        "nest": bool(geometry["nest"]),
        "nest_source": geometry.get("nest_source"),
        "energy_edges_GeV": geometry.get("energy_edges_GeV"),
        "embedding_dim": int(embeddings.shape[1]),
        "global_feature_dim": int(0 if global_arr is None else global_arr.shape[1]),
        "x_sbi_dim": int(x_sbi.shape[1]),
        "theta_dim": int(theta_sbi.shape[1]),
        "theta_columns": theta_columns,
        "theta_metadata": theta_meta,
        "mu3_consistency": mu3_check,
        "checkpoint_preprocessing_included_ring_to_nest_reorder": bool(reorder is not None),
        "checkpoint_preprocessing_reorder_missing": bool(reorder is None),
        "log1p_applied": bool(log1p_applied),
        "global_count_features_appended": bool(cfg.append_global_count_features),
        "global_feature_mode": cfg.global_feature_mode,
        "n_declination_bands": int(cfg.n_declination_bands),
        "embedding_checkpoint": str(embedding_checkpoint),
        "sim_dir": str(sim_dir),
    }
    write_json(artifacts.bank_meta_json, bank_meta)

    print(
        "[npe-bank] final shapes: "
        f"embeddings={embeddings.shape}, "
        f"global_features={None if global_arr is None else global_arr.shape}, "
        f"x_sbi={x_sbi.shape}, theta_sbi={theta_sbi.shape}"
    )
    return {
        "artifacts": artifacts,
        "embeddings": embeddings,
        "global_features": global_arr,
        "x_sbi": x_sbi,
        "theta_sbi": theta_sbi,
        "theta_columns": theta_columns,
        "theta_metadata": theta_meta,
        "bank_meta": bank_meta,
        "mu3_consistency": mu3_check,
    }


def standardize_train_apply_all(
    arr: np.ndarray,
    train_idx: np.ndarray,
    eps: float = 1.0e-6,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    data = np.asarray(arr, dtype=np.float64)
    train_idx = np.asarray(train_idx, dtype=np.int64)
    if data.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {data.shape}")
    if train_idx.size == 0:
        raise ValueError("train_idx is empty.")

    mean = np.mean(data[train_idx], axis=0)
    std = np.std(data[train_idx], axis=0)
    std = np.where(std < float(eps), float(eps), std)
    out = ((data - mean.reshape(1, -1)) / std.reshape(1, -1)).astype(np.float32)
    if not np.all(np.isfinite(out)):
        raise ValueError("Standardized array contains NaN or inf values.")

    meta = {
        "mean": mean.tolist(),
        "std": std.tolist(),
        "eps": float(eps),
        "computed_on": "train_split_only",
    }
    return out, meta


def _identity_standardization(arr: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
    data = np.asarray(arr, dtype=np.float32)
    if data.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {data.shape}")
    if not np.all(np.isfinite(data)):
        raise ValueError("Array contains NaN or inf values.")
    dim = int(data.shape[1])
    return data.copy(), {
        "mean": [0.0] * dim,
        "std": [1.0] * dim,
        "eps": 0.0,
        "computed_on": "identity_standardization_disabled",
    }


def inverse_standardize(
    arr_std: np.ndarray,
    norm_meta: Dict[str, Any],
) -> np.ndarray:
    arr = np.asarray(arr_std, dtype=np.float64)
    mean = np.asarray(norm_meta["mean"], dtype=np.float64)
    std = np.asarray(norm_meta["std"], dtype=np.float64)
    out = arr * std.reshape(1, -1) + mean.reshape(1, -1) if arr.ndim == 2 else arr * std + mean
    return out.astype(arr.dtype, copy=False)


def build_box_prior_from_standardized_theta(
    theta_train_std: torch.Tensor,
    margin: float = 0.05,
) -> Tuple["BoxUniform", Dict[str, Any]]:
    from sbi.utils import BoxUniform

    if theta_train_std.ndim != 2:
        raise ValueError(f"Expected theta_train_std shape (N, D), got {tuple(theta_train_std.shape)}")
    low = torch.min(theta_train_std, dim=0).values
    high = torch.max(theta_train_std, dim=0).values
    width = high - low
    if torch.any(width <= 0):
        bad = torch.nonzero(width <= 0).flatten().cpu().numpy().tolist()
        raise ValueError(f"Cannot build BoxUniform prior: zero width theta dimensions {bad}")

    low_m = low - float(margin) * width
    high_m = high + float(margin) * width
    prior = BoxUniform(low=low_m, high=high_m)
    meta = {
        "low": low_m.detach().cpu().numpy().tolist(),
        "high": high_m.detach().cpu().numpy().tolist(),
        "margin": float(margin),
        "space": "standardized_theta",
    }
    return prior, meta


def _density_estimator_for_sbi(cfg: NPEHeadConfig) -> Tuple[Any, Dict[str, Any]]:
    meta = {
        "requested": cfg.density_estimator,
        "hidden_features": int(cfg.hidden_features),
        "num_transforms": int(cfg.num_transforms),
        "builder": None,
        "fallback_warning": None,
    }
    try:
        from sbi.utils import posterior_nn
    except Exception as exc:
        meta["builder"] = "string"
        meta["fallback_warning"] = (
            f"sbi.utils.posterior_nn unavailable ({exc}); using density_estimator string."
        )
        print(f"[npe-train] {meta['fallback_warning']}")
        return cfg.density_estimator, meta

    candidates = [
        {
            "model": cfg.density_estimator,
            "hidden_features": int(cfg.hidden_features),
            "num_transforms": int(cfg.num_transforms),
        },
        {"model": cfg.density_estimator, "hidden_features": int(cfg.hidden_features)},
        {"model": cfg.density_estimator},
    ]
    last_error: Optional[Exception] = None
    for kwargs in candidates:
        try:
            meta["builder"] = "sbi.utils.posterior_nn"
            meta["builder_kwargs"] = kwargs
            return posterior_nn(**kwargs), meta
        except TypeError as exc:
            last_error = exc

    meta["builder"] = "string"
    meta["fallback_warning"] = (
        f"posterior_nn rejected configured kwargs ({last_error}); using density_estimator string."
    )
    print(f"[npe-train] {meta['fallback_warning']}")
    return cfg.density_estimator, meta


def train_sbi_npe(
    *,
    theta_std: np.ndarray,
    x_std: np.ndarray,
    splits: Dict[str, np.ndarray],
    cfg: NPEHeadConfig,
    outdir: Path,
) -> Dict[str, Any]:
    try:
        from sbi.inference import NPE
    except ImportError as exc:
        raise ImportError(
            "train_sbi_npe requires an sbi version that exposes "
            "`from sbi.inference import NPE`. The installed sbi appears to use "
            "an older API. Please upgrade sbi in the training environment; this "
            "pipeline intentionally does not fall back to SNPE aliases."
        ) from exc

    outdir = Path(outdir).expanduser().resolve()
    artifacts = _make_artifacts(outdir, global_features=cfg.append_global_count_features)

    np.random.seed(int(cfg.seed))
    torch.manual_seed(int(cfg.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(cfg.seed))

    train_idx = np.asarray(splits["train"], dtype=np.int64)
    theta_train = torch.as_tensor(theta_std[train_idx], dtype=torch.float32)
    x_train = torch.as_tensor(x_std[train_idx], dtype=torch.float32)

    prior, prior_meta = build_box_prior_from_standardized_theta(theta_train)
    density_arg, density_builder_meta = _density_estimator_for_sbi(cfg)

    inference = NPE(
        prior=prior,
        density_estimator=density_arg,
    )
    inference.append_simulations(theta_train, x_train)

    full_kwargs = {
        "training_batch_size": int(cfg.training_batch_size),
        "learning_rate": float(cfg.learning_rate),
        "validation_fraction": float(cfg.validation_fraction_for_early_stopping),
        "max_num_epochs": int(cfg.max_num_epochs),
        "stop_after_epochs": int(cfg.stop_after_epochs),
    }
    if cfg.clip_max_norm is not None:
        full_kwargs["clip_max_norm"] = float(cfg.clip_max_norm)

    fallback_kwargs: List[Dict[str, Any]] = [
        dict(full_kwargs),
        {
            "training_batch_size": int(cfg.training_batch_size),
            "learning_rate": float(cfg.learning_rate),
            "validation_fraction": float(cfg.validation_fraction_for_early_stopping),
            "max_num_epochs": int(cfg.max_num_epochs),
            "stop_after_epochs": int(cfg.stop_after_epochs),
        },
        {
            "training_batch_size": int(cfg.training_batch_size),
            "validation_fraction": float(cfg.validation_fraction_for_early_stopping),
            "max_num_epochs": int(cfg.max_num_epochs),
            "stop_after_epochs": int(cfg.stop_after_epochs),
        },
        {
            "training_batch_size": int(cfg.training_batch_size),
            "max_num_epochs": int(cfg.max_num_epochs),
            "stop_after_epochs": int(cfg.stop_after_epochs),
        },
        {},
    ]

    density_estimator = None
    train_kwargs_used: Dict[str, Any] = {}
    train_fallback_index = -1
    last_type_error: Optional[TypeError] = None
    for fallback_index, kwargs in enumerate(fallback_kwargs):
        try:
            if fallback_index > 0:
                print(f"[npe-train] Retrying sbi.NPE.train with fallback #{fallback_index}: {kwargs}")
            density_estimator = inference.train(**kwargs)
            train_kwargs_used = kwargs
            train_fallback_index = fallback_index
            break
        except TypeError as exc:
            last_type_error = exc
            print(f"[npe-train] sbi.NPE.train rejected kwargs fallback #{fallback_index}: {exc}")

    if density_estimator is None:
        raise TypeError("sbi.NPE.train rejected all keyword sets.") from last_type_error

    posterior = inference.build_posterior(density_estimator)

    torch.save(density_estimator, artifacts.density_estimator_pt)
    torch.save(posterior, artifacts.posterior_pt)

    training_meta = {
        "global_train_fraction": float(cfg.train_fraction),
        "global_external_val_fraction": float(cfg.val_fraction),
        "global_test_fraction": float(1.0 - cfg.train_fraction - cfg.val_fraction),
        "sbi_internal_validation_fraction": float(cfg.validation_fraction_for_early_stopping),
        "effective_optimization_fraction_approx": float(
            cfg.train_fraction * (1.0 - cfg.validation_fraction_for_early_stopping)
        ),
        "effective_internal_earlystop_fraction_approx": float(
            cfg.train_fraction * cfg.validation_fraction_for_early_stopping
        ),
        "stop_after_epochs": int(cfg.stop_after_epochs),
        "max_num_epochs": int(cfg.max_num_epochs),
        "learning_rate": float(cfg.learning_rate),
        "training_batch_size": int(cfg.training_batch_size),
        "clip_max_norm": (None if cfg.clip_max_norm is None else float(cfg.clip_max_norm)),
        "density_estimator": cfg.density_estimator,
        "hidden_features": int(cfg.hidden_features),
        "num_transforms": int(cfg.num_transforms),
        "density_estimator_builder": density_builder_meta,
        "early_stopping_metric": "internal_sbi_validation_loss",
        "external_validation_usage": "posterior_diagnostics_only_after_training",
        "test_usage": "not_used",
        "train_kwargs_used": train_kwargs_used,
        "train_fallback_index": int(train_fallback_index),
        "prior": prior_meta,
        "train_split_size": int(train_idx.size),
    }
    write_json(artifacts.npe_training_meta_json, training_meta)

    return {
        "inference": inference,
        "density_estimator": density_estimator,
        "posterior": posterior,
        "prior_meta": prior_meta,
        "training_meta": training_meta,
    }


def _dict_by_parameter(columns: Sequence[str], values: np.ndarray) -> Dict[str, Any]:
    return {str(col): _json_safe(values[:, i]) for i, col in enumerate(columns)}


def _aggregate_by_parameter(columns: Sequence[str], values: np.ndarray) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for i, col in enumerate(columns):
        v = np.asarray(values[:, i], dtype=np.float64)
        out[str(col)] = {
            "mean": float(np.mean(v)),
            "median": float(np.median(v)),
            "std": float(np.std(v)),
            "per_mock": v.tolist(),
        }
    return out


def _plot_validation_diagnostics(
    *,
    plots_dir: Path,
    theta_columns: Sequence[str],
    ranks: np.ndarray,
    coverage_by_parameter: Dict[str, Dict[str, float]],
    coverage_levels: Sequence[float],
    mean_errors: np.ndarray,
    num_posterior_samples: int,
) -> Dict[str, Any]:
    plots_dir.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib

        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        return {"plots_skipped": True, "plots_error": f"matplotlib unavailable: {exc}"}

    try:
        for j, col in enumerate(theta_columns):
            fig, ax = plt.subplots(figsize=(5, 3.2))
            ax.hist(ranks[:, j], bins=20, range=(0, num_posterior_samples), color="#4c78a8")
            ax.set_xlabel("rank")
            ax.set_ylabel("count")
            ax.set_title(str(col))
            fig.tight_layout()
            fig.savefig(plots_dir / f"rank_hist_{col}.png", dpi=150)
            plt.close(fig)

            empirical = [
                float(coverage_by_parameter[str(col)][str(float(alpha))])
                for alpha in coverage_levels
            ]
            fig, ax = plt.subplots(figsize=(5, 3.2))
            ax.plot(coverage_levels, empirical, marker="o", color="#54a24b")
            ax.plot([0, 1], [0, 1], color="#888888", linestyle="--", linewidth=1)
            ax.set_xlabel("nominal coverage")
            ax.set_ylabel("empirical coverage")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_title(str(col))
            fig.tight_layout()
            fig.savefig(plots_dir / f"coverage_{col}.png", dpi=150)
            plt.close(fig)

            fig, ax = plt.subplots(figsize=(5, 3.2))
            ax.hist(mean_errors[:, j], bins=30, color="#e45756")
            ax.axvline(0.0, color="#222222", linestyle="--", linewidth=1)
            ax.set_xlabel("posterior mean residual")
            ax.set_ylabel("count")
            ax.set_title(str(col))
            fig.tight_layout()
            fig.savefig(plots_dir / f"residuals_{col}.png", dpi=150)
            plt.close(fig)
    except Exception as exc:  # pragma: no cover
        return {"plots_skipped": True, "plots_error": f"plotting failed: {exc}"}

    return {"plots_skipped": False, "plots_error": None}


def evaluate_npe_head(
    *,
    posterior: Any,
    theta_std: np.ndarray,
    x_std: np.ndarray,
    splits: Dict[str, np.ndarray],
    theta_columns: Sequence[str],
    cfg: NPEHeadConfig,
    outdir: Path,
) -> Dict[str, Any]:
    outdir = Path(outdir).expanduser().resolve()
    artifacts = _make_artifacts(outdir, global_features=cfg.append_global_count_features)
    artifacts.plots_dir.mkdir(parents=True, exist_ok=True)

    val_idx = np.asarray(splits["val"], dtype=np.int64)
    if val_idx.size == 0:
        raise ValueError("External coverage-validation split is empty.")

    rng = np.random.default_rng(int(cfg.seed) + 123)
    n_use = min(int(cfg.num_validation_mocks), int(val_idx.size))
    selected = np.asarray(rng.choice(val_idx, size=n_use, replace=False), dtype=np.int64)
    selected.sort()

    torch.manual_seed(int(cfg.seed) + 456)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(cfg.seed) + 456)

    theta_true = np.asarray(theta_std[selected], dtype=np.float32)
    samples_all = np.empty(
        (n_use, int(cfg.num_posterior_samples), theta_true.shape[1]),
        dtype=np.float32,
    )

    for j, idx in enumerate(selected):
        x_i = torch.as_tensor(x_std[int(idx)], dtype=torch.float32)
        samples_i = posterior.sample((int(cfg.num_posterior_samples),), x=x_i)
        samples_all[j] = samples_i.detach().cpu().numpy().astype(np.float32)
        print(f"[npe-val] sampled posterior {j + 1}/{n_use} for validation idx={int(idx)}")

    if not np.all(np.isfinite(samples_all)):
        raise ValueError("Validation posterior samples contain NaN or inf values.")

    np.savez_compressed(
        artifacts.posterior_samples_npz,
        idx=selected,
        theta_true_std=theta_true,
        samples_std=samples_all,
        theta_columns=np.asarray(list(theta_columns)),
    )

    sample_mean = np.mean(samples_all, axis=1)
    sample_median = np.median(samples_all, axis=1)
    sample_std = np.std(samples_all, axis=1)
    mean_errors = sample_mean - theta_true
    median_errors = sample_median - theta_true
    ranks = np.sum(samples_all < theta_true[:, None, :], axis=1).astype(np.int64)
    abs_z = np.abs(theta_true - sample_mean) / np.maximum(sample_std, 1.0e-6)

    coverage_by_parameter: Dict[str, Dict[str, float]] = {}
    for p, col in enumerate(theta_columns):
        coverage_by_parameter[str(col)] = {}
        for alpha in cfg.coverage_levels:
            lower_q = (1.0 - float(alpha)) / 2.0
            upper_q = 1.0 - lower_q
            lower = np.quantile(samples_all[:, :, p], lower_q, axis=1)
            upper = np.quantile(samples_all[:, :, p], upper_q, axis=1)
            covered = (theta_true[:, p] >= lower) & (theta_true[:, p] <= upper)
            coverage_by_parameter[str(col)][str(float(alpha))] = float(np.mean(covered))

    rank_histograms: Dict[str, Any] = {}
    for p, col in enumerate(theta_columns):
        counts, edges = np.histogram(
            ranks[:, p],
            bins=20,
            range=(0, int(cfg.num_posterior_samples)),
        )
        rank_histograms[str(col)] = {
            "counts": counts.astype(int).tolist(),
            "bin_edges": edges.tolist(),
            "ranks": ranks[:, p].astype(int).tolist(),
        }

    plot_meta = _plot_validation_diagnostics(
        plots_dir=artifacts.plots_dir,
        theta_columns=theta_columns,
        ranks=ranks,
        coverage_by_parameter=coverage_by_parameter,
        coverage_levels=cfg.coverage_levels,
        mean_errors=mean_errors,
        num_posterior_samples=int(cfg.num_posterior_samples),
    )

    diagnostics = {
        "split_used": "external_coverage_validation",
        "split_not_used": ["train", "test"],
        "num_validation_mocks_used": int(n_use),
        "num_posterior_samples": int(cfg.num_posterior_samples),
        "coverage_levels": [float(v) for v in cfg.coverage_levels],
        "coverage_by_parameter": coverage_by_parameter,
        "rank_histograms": rank_histograms,
        "mean_error_by_parameter": _aggregate_by_parameter(theta_columns, mean_errors),
        "median_error_by_parameter": _aggregate_by_parameter(theta_columns, median_errors),
        "posterior_std_by_parameter": _aggregate_by_parameter(theta_columns, sample_std),
        "abs_z_score_by_parameter": _aggregate_by_parameter(theta_columns, abs_z),
        "selected_validation_indices": selected.astype(int).tolist(),
        **plot_meta,
    }
    write_json(artifacts.diagnostics_json, diagnostics)
    return diagnostics


def _validation_protocol(cfg: NPEHeadConfig) -> Dict[str, Any]:
    return {
        "global_split": "train_pool / external_coverage_validation / final_test",
        "global_train_fraction": float(cfg.train_fraction),
        "global_external_val_fraction": float(cfg.val_fraction),
        "global_test_fraction": float(1.0 - cfg.train_fraction - cfg.val_fraction),
        "sbi_internal_validation_fraction_from_train_pool": float(
            cfg.validation_fraction_for_early_stopping
        ),
        "early_stopping_patience_epochs": int(cfg.stop_after_epochs),
        "hard_epoch_cap": int(cfg.max_num_epochs),
        "external_validation_used_for": "posterior diagnostics only",
        "test_used_for": "not used in train_npe_head",
    }


def train_npe_head(
    *,
    sim_dir: str | Path,
    embedding_checkpoint: str | Path,
    outdir: str | Path,
    cfg: NPEHeadConfig = NPEHeadConfig(),
    project_root: Optional[str | Path] = None,
    deephpx_src_override: Optional[str | Path] = None,
) -> Dict[str, Any]:
    sim_dir = Path(sim_dir).expanduser().resolve()
    embedding_checkpoint = Path(embedding_checkpoint).expanduser().resolve()
    outdir = Path(outdir).expanduser().resolve()
    if not sim_dir.exists():
        raise FileNotFoundError(f"sim_dir does not exist: {sim_dir}")
    if not embedding_checkpoint.exists():
        raise FileNotFoundError(f"embedding checkpoint does not exist: {embedding_checkpoint}")

    outdir.mkdir(parents=True, exist_ok=True)
    artifacts = _make_artifacts(outdir, global_features=cfg.append_global_count_features)
    _guard_overwrite(
        [
            artifacts.config_json,
            artifacts.bank_meta_json,
            artifacts.theta_columns_json,
            artifacts.embedding_bank,
            artifacts.global_features_bank,
            artifacts.x_sbi_bank,
            artifacts.theta_bank,
            artifacts.split_npz,
            artifacts.normalization_json,
            artifacts.npe_training_meta_json,
            artifacts.density_estimator_pt,
            artifacts.posterior_pt,
            artifacts.diagnostics_json,
            artifacts.posterior_samples_npz,
        ],
        cfg,
    )

    mu3_check = enforce_mu3_consistency(
        sim_dir=sim_dir,
        embedding_checkpoint=embedding_checkpoint,
        cfg=cfg,
    )

    config_payload = {
        "NPEHeadConfig": asdict(cfg),
        "frozen_encoder": True,
        "pretrained_label": cfg.pretrained_label,
        "source_count_threshold": float(cfg.source_count_threshold),
        "require_mu3": bool(cfg.require_mu3),
        "allow_non_mu3": bool(cfg.allow_non_mu3),
        "sim_dir": str(sim_dir),
        "embedding_checkpoint": str(embedding_checkpoint),
        "project_root": (None if project_root is None else str(Path(project_root).expanduser().resolve())),
        "deephpx_src_override": (
            None
            if deephpx_src_override is None
            else str(Path(deephpx_src_override).expanduser().resolve())
        ),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "validation_protocol": _validation_protocol(cfg),
        "mu3_consistency": mu3_check,
    }
    write_json(artifacts.config_json, config_payload)

    bank = materialize_sbi_bank(
        sim_dir=sim_dir,
        embedding_checkpoint=embedding_checkpoint,
        outdir=outdir,
        cfg=cfg,
        project_root=project_root,
        deephpx_src_override=deephpx_src_override,
    )
    theta_sbi = np.asarray(bank["theta_sbi"], dtype=np.float32)
    x_sbi = np.asarray(bank["x_sbi"], dtype=np.float32)
    theta_columns = list(bank["theta_columns"])

    splits = make_split_indices(int(theta_sbi.shape[0]), cfg)
    np.savez(
        artifacts.split_npz,
        train=splits["train"],
        val=splits["val"],
        test=splits["test"],
    )

    if cfg.standardize_theta:
        theta_std, theta_norm = standardize_train_apply_all(theta_sbi, splits["train"])
    else:
        theta_std, theta_norm = _identity_standardization(theta_sbi)
    if cfg.standardize_x:
        x_std, x_norm = standardize_train_apply_all(x_sbi, splits["train"])
    else:
        x_std, x_norm = _identity_standardization(x_sbi)

    train_result = train_sbi_npe(
        theta_std=theta_std,
        x_std=x_std,
        splits=splits,
        cfg=cfg,
        outdir=outdir,
    )

    normalization = {
        "theta_normalization": theta_norm,
        "x_normalization": x_norm,
        "theta": theta_norm,
        "x": x_norm,
        "prior": train_result["prior_meta"],
        "use_d_parameterization": bool(cfg.use_d_parameterization),
        "theta_columns_transformed": theta_columns,
        "physical_reconstruction_note": (
            "For physical p2, use p2 = p1 + d_p2_minus_p1."
        ),
    }
    write_json(artifacts.normalization_json, normalization)

    diagnostics = evaluate_npe_head(
        posterior=train_result["posterior"],
        theta_std=theta_std,
        x_std=x_std,
        splits=splits,
        theta_columns=theta_columns,
        cfg=cfg,
        outdir=outdir,
    )

    summary = {
        "outdir": str(outdir),
        "artifacts": asdict(artifacts),
        "n_selected": int(theta_sbi.shape[0]),
        "theta_shape": list(theta_sbi.shape),
        "x_sbi_shape": list(x_sbi.shape),
        "split_sizes": {name: int(idx.size) for name, idx in splits.items()},
        "theta_columns": theta_columns,
        "mu3_consistency": mu3_check,
        "validation_protocol": _validation_protocol(cfg),
        "diagnostics": {
            "split_used": diagnostics.get("split_used"),
            "num_validation_mocks_used": diagnostics.get("num_validation_mocks_used"),
            "num_posterior_samples": diagnostics.get("num_posterior_samples"),
            "plots_skipped": diagnostics.get("plots_skipped"),
        },
    }
    return _json_safe(summary)


def sample_posterior_for_observation(
    *,
    posterior_path: str | Path,
    normalization_json: str | Path,
    x_obs: np.ndarray,
    num_samples: int = 10000,
    device: str = "auto",
) -> Dict[str, Any]:
    device_t = _resolve_device(device)
    posterior = _torch_load(Path(posterior_path).expanduser().resolve(), map_location=device_t)
    if hasattr(posterior, "to"):
        try:
            posterior = posterior.to(device_t)
        except Exception:
            pass

    norm = json.loads(Path(normalization_json).expanduser().resolve().read_text(encoding="utf-8"))
    x_norm = norm.get("x_normalization", norm.get("x"))
    theta_norm = norm.get("theta_normalization", norm.get("theta"))
    if x_norm is None or theta_norm is None:
        raise ValueError("normalization_json is missing x/theta normalization metadata.")

    x_arr = np.asarray(x_obs, dtype=np.float64)
    if x_arr.ndim != 1:
        raise ValueError(f"x_obs must be a 1D final x_sbi vector, got shape {x_arr.shape}")
    x_mean = np.asarray(x_norm["mean"], dtype=np.float64)
    x_std = np.asarray(x_norm["std"], dtype=np.float64)
    if x_arr.shape[0] != x_mean.shape[0]:
        raise ValueError(f"x_obs length {x_arr.shape[0]} does not match training x dim {x_mean.shape[0]}")

    x_obs_std = ((x_arr - x_mean) / x_std).astype(np.float32)
    x_t = torch.as_tensor(x_obs_std, dtype=torch.float32, device=device_t)
    with torch.inference_mode():
        samples_std = posterior.sample((int(num_samples),), x=x_t)
    samples_std_np = samples_std.detach().cpu().numpy()
    samples_transformed = inverse_standardize(samples_std_np, theta_norm)

    columns_transformed = list(norm.get("theta_columns_transformed", []))
    samples_physical = samples_transformed
    columns_physical = list(columns_transformed)
    if bool(norm.get("use_d_parameterization", False)):
        if "p1" not in columns_transformed or "d_p2_minus_p1" not in columns_transformed:
            raise ValueError("Cannot reconstruct p2: transformed columns are missing p1 or d.")
        p1_idx = columns_transformed.index("p1")
        d_idx = columns_transformed.index("d_p2_minus_p1")
        p2 = samples_transformed[:, p1_idx] + samples_transformed[:, d_idx]
        insert_at = d_idx + 1
        samples_physical = np.insert(samples_transformed, insert_at, p2, axis=1)
        columns_physical.insert(insert_at, "p2")

    return {
        "samples_transformed": samples_transformed,
        "samples_physical_with_p2": samples_physical,
        "columns_transformed": columns_transformed,
        "columns_physical": columns_physical,
    }


__all__ = [
    "NPEHeadConfig",
    "NPEHeadArtifacts",
    "train_npe_head",
    "enforce_mu3_consistency",
    "load_theta_for_sbi",
    "make_split_indices",
    "open_maps_counts",
    "infer_map_geometry",
    "prepare_map_tensor_for_embedding",
    "compute_global_features",
    "materialize_sbi_bank",
    "standardize_train_apply_all",
    "inverse_standardize",
    "build_box_prior_from_standardized_theta",
    "train_sbi_npe",
    "evaluate_npe_head",
    "sample_posterior_for_observation",
    "write_json",
]
