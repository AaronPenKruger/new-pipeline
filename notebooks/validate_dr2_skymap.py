from pathlib import Path
import numpy as np
import healpy as hp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
INFILE = ROOT / "data/Results/icetracks_dr2_counts_maps.npz"
OUTDIR = ROOT / "outputs/dr2_validation"
OUTDIR.mkdir(parents=True, exist_ok=True)

if not INFILE.exists():
    raise FileNotFoundError(f"Missing DR2 map file: {INFILE}")

with np.load(INFILE, allow_pickle=False) as z:
    maps_counts = z["maps_counts"]
    E_edges_GeV = z["E_edges_GeV"]
    nside = int(z["nside"])
    nest = bool(z["nest"])

B, npix = maps_counts.shape
expected_npix = hp.nside2npix(nside)

if npix != expected_npix:
    raise ValueError(f"Map npix={npix}, but NSIDE={nside} expects {expected_npix}")

total_map = maps_counts.sum(axis=0).astype(float)

print("DR2 sky map sanity check")
print("Input:", INFILE)
print("NSIDE:", nside)
print("NEST:", nest)
print("B energy bins:", B)
print("NPIX:", npix)
print("Total counts:", int(total_map.sum()))
print("Nonzero pixels:", int(np.count_nonzero(total_map)))
print("Max pixel count:", int(total_map.max()))
print()

def label_energy(lo, hi):
    lo_TeV = lo / 1e3
    hi_TeV = hi / 1e3
    if hi_TeV < 1000:
        return f"{lo_TeV:.1f}-{hi_TeV:.1f} TeV"
    return f"{lo_TeV/1000:.2f}-{hi_TeV/1000:.2f} PeV"

def save_mollview(map_values, title, unit, outpath):
    plt.figure(figsize=(10, 6))
    hp.mollview(
        map_values,
        nest=nest,
        title=title,
        unit=unit,
        hold=True,
    )
    hp.graticule()
    plt.savefig(outpath, dpi=200, bbox_inches="tight")
    plt.close()
    print("Wrote:", outpath)

# Total sky map, log-scaled to make sparse and dense regions visible
save_mollview(
    np.log10(total_map + 1.0),
    "IceTracks-DR2 total counts map",
    "log10(1 + counts)",
    OUTDIR / "dr2_skymap_total_logcounts.png",
)

# Total sky map, raw counts
save_mollview(
    total_map,
    "IceTracks-DR2 total counts map",
    "counts",
    OUTDIR / "dr2_skymap_total_counts.png",
)

# One map per energy bin
for i in range(B):
    m = maps_counts[i].astype(float)
    label = label_energy(E_edges_GeV[i], E_edges_GeV[i + 1])
    print(f"Energy bin {i}: {label}, counts={int(m.sum())}, nonzero_pixels={int(np.count_nonzero(m))}")

    save_mollview(
        np.log10(m + 1.0),
        f"IceTracks-DR2 counts map: {label}",
        "log10(1 + counts)",
        OUTDIR / f"dr2_skymap_Ebin{i}_logcounts.png",
    )

print()
print("Done.")
