from pathlib import Path
import numpy as np
import pandas as pd
import healpy as hp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DR2 = ROOT / "data/raw/IceTracks_DR2/dataverse_files"
MAPFILE = ROOT / "data/Results/icetracks_dr2_counts_maps.npz"
OUTDIR = ROOT / "outputs/dr2_validation"
OUTDIR.mkdir(parents=True, exist_ok=True)

event_cols = [
    "run", "event", "subevent", "MJD_days",
    "log10_E_GeV", "AngErr_deg", "RA_deg", "Dec_deg",
    "Azimuth_deg", "Zenith_deg"
]

# Match the map energy range: 10 TeV to 10 PeV
E_edges_GeV = np.logspace(4.0, 7.0, 6)
logE_edges = np.log10(E_edges_GeV)

dec_edges = np.linspace(-90, 90, 37)
dec_centers = 0.5 * (dec_edges[:-1] + dec_edges[1:])

# Raw-event declination histogram
raw_dec_all = []

for event_file in sorted((DR2 / "events").glob("*.csv")):
    df = pd.read_csv(event_file, comment="#", sep=r"\s+", header=None, names=event_cols)
    b = np.searchsorted(logE_edges, df["log10_E_GeV"].to_numpy(), side="right") - 1
    keep = (b >= 0) & (b < len(E_edges_GeV) - 1)
    raw_dec_all.append(df.loc[keep, "Dec_deg"].to_numpy())

raw_dec_all = np.concatenate(raw_dec_all)
raw_counts, _ = np.histogram(raw_dec_all, bins=dec_edges)

# Map-based declination histogram
with np.load(MAPFILE, allow_pickle=False) as z:
    maps_counts = z["maps_counts"]
    nside = int(z["nside"])
    nest = bool(z["nest"])

total_map = maps_counts.sum(axis=0)
npix = total_map.size
pix = np.arange(npix)
theta, phi = hp.pix2ang(nside, pix, nest=nest)
map_dec = 90.0 - np.rad2deg(theta)

map_counts = np.zeros_like(raw_counts, dtype=float)
bin_index = np.searchsorted(dec_edges, map_dec, side="right") - 1
valid = (bin_index >= 0) & (bin_index < len(map_counts))

for i in range(len(map_counts)):
    m = valid & (bin_index == i)
    map_counts[i] = total_map[m].sum()

print("Raw selected events:", int(raw_counts.sum()))
print("Map selected events:", int(map_counts.sum()))
print("Max absolute bin difference:", int(np.max(np.abs(raw_counts - map_counts))))
print()

for lo, hi, r, m in zip(dec_edges[:-1], dec_edges[1:], raw_counts, map_counts):
    print(f"Dec {lo:6.1f} to {hi:6.1f}: raw={int(r):8d} map={int(m):8d} diff={int(m-r):6d}")

plt.figure(figsize=(9, 5))
plt.step(dec_centers, raw_counts, where="mid", label="Raw event table")
plt.step(dec_centers, map_counts, where="mid", linestyle="--", label="HEALPix map")
plt.xlabel("Declination [deg]")
plt.ylabel("Selected DR2 event counts")
plt.title("DR2 raw events vs HEALPix map declination check")
plt.legend()
plt.tight_layout()

out = OUTDIR / "dr2_raw_vs_map_declination.png"
plt.savefig(out, dpi=200)
plt.close()

print("Wrote:", out)
