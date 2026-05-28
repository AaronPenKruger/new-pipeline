from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from pretrain_deephpx_embedding import (
    EmbeddingArchitecture,
    PretrainConfig,
    _compute_truth_sparse_labels_packbits,
    _label_cache_matches_cfg,
    _unpackbits_mask,
    load_history_csv,
    load_pretrained_embedding_net,
    plot_training_diagnostics,
    pretrain_deephpx_embedding,
)


def _write_toy_sim_dir(root: Path, *, n: int = 24, nside: int = 4, B: int = 5) -> tuple[Path, Path]:
    root.mkdir(parents=True, exist_ok=True)

    npix = 12 * nside * nside
    rng = np.random.default_rng(123)

    # maps_counts.zarr (N, B, npix)
    try:
        import zarr  # type: ignore
    except Exception as e:
        raise RuntimeError("zarr is required for this test") from e

    z = zarr.open(
        str(root / "maps_counts.zarr"),
        mode="w",
        shape=(n, B, npix),
        chunks=(1, B, npix),
        dtype=np.uint32,
    )
    for i in range(n):
        # Low-count toy maps with one bright pixel region varying per sample.
        m = rng.poisson(0.3, size=(B, npix)).astype(np.uint32)
        pix0 = (11 * i) % npix
        for b in range(B):
            m[b, pix0] = np.uint32(50 + 5 * b)
        z[i] = m

    # Sparse truth hotspots (CSR-like), already in NEST ordering.
    indptr = [0]
    indices = []
    values = []
    for i in range(n):
        pix0 = (11 * i) % npix
        pix1 = (pix0 + 7) % npix
        indices.extend([pix0, pix1])
        values.extend([100.0, 40.0])
        indptr.append(len(indices))

    np.savez_compressed(
        root / "truth_hotspot_sparse.npz",
        indptr=np.asarray(indptr, dtype=np.int64),
        indices=np.asarray(indices, dtype=np.int64),
        values=np.asarray(values, dtype=np.float32),
        nside=np.int64(nside),
        npix=np.int64(npix),
        nest=np.bool_(True),
    )

    # meta + theta.csv (theta kept for compatibility)
    meta = {
        "derived": {
            "nside": int(nside),
            "npix": int(npix),
            "nest": False,
        }
    }
    (root / "meta.json").write_text(json.dumps(meta, indent=2))

    theta_csv = root / "theta.csv"
    with theta_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["sim_id", "dummy"])
        writer.writeheader()
        for i in range(n):
            writer.writerow({"sim_id": i, "dummy": float(i)})

    return root, theta_csv


def _ensure_deephpx_test_src() -> Path:
    deephpx_src = PROJECT_ROOT / "external" / "DeepHpx" / "src"
    if not deephpx_src.exists():
        pytest.skip(f"DeepHpx external source not found at {deephpx_src}")
    if str(deephpx_src) not in sys.path:
        sys.path.insert(0, str(deephpx_src))
    return deephpx_src


def _load_toy_truth(sim_dir: Path) -> dict[str, np.ndarray]:
    truth_path = sim_dir / "truth_hotspot_sparse.npz"
    with np.load(truth_path, allow_pickle=False) as z:
        return {
            "indptr": np.asarray(z["indptr"], dtype=np.int64),
            "indices": np.asarray(z["indices"], dtype=np.int64),
            "values": np.asarray(z["values"], dtype=np.float32),
            "nside": np.asarray(z["nside"]),
            "npix": np.asarray(z["npix"]),
            "nest": np.asarray(z["nest"]),
        }


def test_truth_sparse_threshold_fixed_and_auto(tmp_path: Path) -> None:
    _ensure_deephpx_test_src()
    sim_dir, _ = _write_toy_sim_dir(tmp_path / "toy_thresholds")
    truth = _load_toy_truth(sim_dir)
    npix = int(np.asarray(truth["npix"]).reshape(-1)[0])
    nside = int(np.asarray(truth["nside"]).reshape(-1)[0])
    indices = np.arange(24, dtype=np.int64)
    calib_indices = np.arange(16, dtype=np.int64)

    fixed_cfg = PretrainConfig(
        label_mode="truth_sparse",
        truth_top_k=None,
        truth_min_expected_counts=60.0,
        truth_threshold_target_mean_hotspots=None,
        dilate_steps=0,
        seed=11,
        calib_n_maps=8,
    )
    fixed_cache = tmp_path / "fixed_labels.dat"
    fixed_meta_path = tmp_path / "fixed_labels.json"
    fixed_bits, fixed_meta = _compute_truth_sparse_labels_packbits(
        truth=truth,
        indices=indices,
        calib_indices=calib_indices,
        npix=npix,
        nside=nside,
        reorder_index=None,
        cfg=fixed_cfg,
        cache_path=fixed_cache,
        cache_meta_path=fixed_meta_path,
    )
    fixed_mask = _unpackbits_mask(np.asarray(fixed_bits[0]), npix=npix)
    assert int(fixed_mask.sum()) == 1
    assert fixed_meta["truth_threshold_mode"] == "fixed"
    assert float(fixed_meta["truth_min_expected_counts"]) == pytest.approx(60.0)

    auto_cfg = PretrainConfig(
        label_mode="truth_sparse",
        truth_top_k=None,
        truth_min_expected_counts=None,
        truth_threshold_target_mean_hotspots=1,
        dilate_steps=0,
        seed=11,
        calib_n_maps=8,
    )
    auto_cache = tmp_path / "auto_labels.dat"
    auto_meta_path = tmp_path / "auto_labels.json"
    auto_bits, auto_meta = _compute_truth_sparse_labels_packbits(
        truth=truth,
        indices=indices,
        calib_indices=calib_indices,
        npix=npix,
        nside=nside,
        reorder_index=None,
        cfg=auto_cfg,
        cache_path=auto_cache,
        cache_meta_path=auto_meta_path,
    )
    auto_mask = _unpackbits_mask(np.asarray(auto_bits[0]), npix=npix)
    assert int(auto_mask.sum()) == 1
    assert auto_meta["truth_threshold_mode"] == "auto"
    assert float(auto_meta["truth_min_expected_counts"]) == pytest.approx(100.0)
    assert int(auto_meta["calib_n_maps"]) == 8


def test_truth_sparse_cache_signature_tracks_threshold_settings(tmp_path: Path) -> None:
    _ensure_deephpx_test_src()
    sim_dir, _ = _write_toy_sim_dir(tmp_path / "toy_signature")
    truth = _load_toy_truth(sim_dir)
    npix = int(np.asarray(truth["npix"]).reshape(-1)[0])
    nside = int(np.asarray(truth["nside"]).reshape(-1)[0])
    indices = np.arange(24, dtype=np.int64)
    calib_indices = np.arange(16, dtype=np.int64)

    cfg = PretrainConfig(
        label_mode="truth_sparse",
        truth_top_k=None,
        truth_min_expected_counts=None,
        truth_threshold_target_mean_hotspots=1,
        dilate_steps=0,
        seed=17,
        calib_n_maps=8,
    )
    _, meta = _compute_truth_sparse_labels_packbits(
        truth=truth,
        indices=indices,
        calib_indices=calib_indices,
        npix=npix,
        nside=nside,
        reorder_index=None,
        cfg=cfg,
        cache_path=tmp_path / "sig_labels.dat",
        cache_meta_path=tmp_path / "sig_labels.json",
    )

    assert _label_cache_matches_cfg(meta, cfg)

    changed_threshold_cfg = PretrainConfig(
        label_mode="truth_sparse",
        truth_top_k=None,
        truth_min_expected_counts=None,
        truth_threshold_target_mean_hotspots=2,
        dilate_steps=0,
        seed=17,
        calib_n_maps=8,
    )
    assert not _label_cache_matches_cfg(meta, changed_threshold_cfg)

    changed_fixed_cfg = PretrainConfig(
        label_mode="truth_sparse",
        truth_top_k=None,
        truth_min_expected_counts=60.0,
        truth_threshold_target_mean_hotspots=None,
        dilate_steps=0,
        seed=17,
        calib_n_maps=8,
    )
    assert not _label_cache_matches_cfg(meta, changed_fixed_cfg)


def test_truth_sparse_threshold_with_dilation_produces_valid_mask(tmp_path: Path) -> None:
    _ensure_deephpx_test_src()
    sim_dir, _ = _write_toy_sim_dir(tmp_path / "toy_dilation")
    truth = _load_toy_truth(sim_dir)
    npix = int(np.asarray(truth["npix"]).reshape(-1)[0])
    nside = int(np.asarray(truth["nside"]).reshape(-1)[0])
    indices = np.arange(24, dtype=np.int64)

    cfg = PretrainConfig(
        label_mode="truth_sparse",
        truth_top_k=None,
        truth_min_expected_counts=60.0,
        truth_threshold_target_mean_hotspots=None,
        dilate_steps=1,
        seed=23,
        calib_n_maps=8,
    )

    bits, meta = _compute_truth_sparse_labels_packbits(
        truth=truth,
        indices=indices,
        calib_indices=indices[:16],
        npix=npix,
        nside=nside,
        reorder_index=None,
        cfg=cfg,
        cache_path=tmp_path / "dilated_labels.dat",
        cache_meta_path=tmp_path / "dilated_labels.json",
    )

    mask = _unpackbits_mask(np.asarray(bits[0]), npix=npix)
    assert meta["truth_threshold_mode"] == "fixed"
    assert float(meta["truth_min_expected_counts"]) == pytest.approx(60.0)
    assert int(mask.sum()) > 1
    assert int(mask.sum()) <= npix
    assert set(np.unique(mask).tolist()).issubset({0, 1})


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_hotspot_pretrain_end_to_end(tmp_path: Path) -> None:
    deephpx_src = PROJECT_ROOT / "external" / "DeepHpx" / "src"
    if not deephpx_src.exists():
        pytest.skip(f"DeepHpx external source not found at {deephpx_src}")

    sim_dir, theta_csv = _write_toy_sim_dir(tmp_path / "toy_sim")
    outdir = tmp_path / "pretrain_out"

    arch = EmbeddingArchitecture(
        cheb_K=3,
        min_nside=2,
        first_hidden=4,
        max_hidden=16,
        embedding_dim=16,
        append_input_stats=True,
    )
    cfg = PretrainConfig(
        label_mode="truth_sparse",
        truth_top_k=1,
        dilate_steps=0,
        batch_size=4,
        max_epochs=2,
        early_stopping_patience=2,
        learning_rate=5e-4,
        num_workers=0,
        seed=7,
        train_fraction=0.7,
        val_fraction=0.2,
        input_ordering="RING",
        target_ordering="NEST",
        amp=False,
    )

    result = pretrain_deephpx_embedding(
        maps_counts_path=sim_dir,  # pass sim_dir directly
        theta_csv_path=theta_csv,
        outdir=outdir,
        arch=arch,
        cfg=cfg,
        device="auto",
        project_root=PROJECT_ROOT,
        deephpx_src_override=deephpx_src,
    )

    art = result["artifacts"]
    for p in (
        art.full_checkpoint,
        art.embedding_checkpoint,
        art.preprocessing_json,
        art.history_csv,
        art.metrics_json,
        art.predictions_npz,
    ):
        assert Path(p).exists(), f"missing artifact: {p}"

    metrics = json.loads(Path(art.metrics_json).read_text())
    assert "best_epoch" in metrics
    assert "best_val_loss" in metrics
    assert "label_meta" in metrics

    hist = load_history_csv(art.history_csv)
    assert len(hist) >= 1
    assert np.isfinite(float(hist[-1]["val_loss"]))

    diag_png = plot_training_diagnostics(art.history_csv, outpath=outdir / "diag.png", show=False)
    assert diag_png is not None and Path(diag_png).exists()

    emb_net, bundle = load_pretrained_embedding_net(
        art.embedding_checkpoint,
        device="auto",
        project_root=PROJECT_ROOT,
        deephpx_src_override=deephpx_src,
    )
    assert emb_net is not None
    assert int(bundle["nside"]) == 4

    # Forward smoke test for exported embedding.
    npix = int(bundle["npix"])
    in_ch = int(bundle["in_channels"])
    x = np.zeros((1, npix, in_ch), dtype=np.float32)
    import torch

    with torch.no_grad():
        z = emb_net(torch.from_numpy(x))
    assert int(z.shape[0]) == 1
    assert int(z.shape[1]) == int(arch.embedding_dim)
