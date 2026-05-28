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

# Sum over energy bins to get one total-count sky map
total_map = maps_counts.sum(axis=0)

# Get declination for each HEALPix pixel
pix = np.arange(npix)
theta, phi = hp.pix2ang(nside, pix, nest=nest)
dec_deg = 90.0 - np.rad2deg(theta)

# Bin counts by declination
dec_edges = np.linspace(-90.0, 90.0, 37)  # 5-degree bins
dec_centers = 0.5 * (dec_edges[:-1] + dec_edges[1:])

counts_dec = np.zeros(len(dec_centers), dtype=float)
pixels_dec = np.zeros(len(dec_centers), dtype=int)

bin_index = np.searchsorted(dec_edges, dec_deg, side="right") - 1
valid = (bin_index >= 0) & (bin_index < len(dec_centers))

for i in range(len(dec_centers)):
    m = valid & (bin_index == i)
    counts_dec[i] = total_map[m].sum()
    pixels_dec[i] = int(m.sum())

# Counts per pixel helps separate geometry from detector acceptance
counts_per_pixel = counts_dec / np.maximum(pixels_dec, 1)

print("DR2 counts vs declination")
print("Input:", INFILE)
print("NSIDE:", nside)
print("NEST:", nest)
print("Total counts:", int(total_map.sum()))
print()

for lo, hi, c, cpp in zip(dec_edges[:-1], dec_edges[1:], counts_dec, counts_per_pixel):
    print(f"Dec {lo:6.1f} to {hi:6.1f} deg : counts={int(c):8d}  counts/pixel={cpp:10.4f}")

csv_path = OUTDIR / "dr2_counts_vs_declination.csv"
with csv_path.open("w") as f:
    f.write("dec_min_deg,dec_max_deg,dec_center_deg,counts,n_pixels,counts_per_pixel\n")
    for lo, hi, cen, c, n, cpp in zip(dec_edges[:-1], dec_edges[1:], dec_centers, counts_dec, pixels_dec, counts_per_pixel):
        f.write(f"{lo},{hi},{cen},{int(c)},{int(n)},{cpp}\n")

# Plot raw counts vs declination
plt.figure(figsize=(9, 5))
plt.step(dec_centers, counts_dec, where="mid")
plt.xlabel("Declination [deg]")
plt.ylabel("DR2 event counts")
plt.title("IceTracks-DR2 counts vs declination")
plt.tight_layout()
png_counts = OUTDIR / "dr2_counts_vs_declination.png"
plt.savefig(png_counts, dpi=200)
plt.close()

# Plot counts per HEALPix pixel vs declination
plt.figure(figsize=(9, 5))
plt.step(dec_centers, counts_per_pixel, where="mid")
plt.xlabel("Declination [deg]")
plt.ylabel("Counts per HEALPix pixel")
plt.title("IceTracks-DR2 counts per pixel vs declination")
plt.tight_layout()
png_cpp = OUTDIR / "dr2_counts_per_pixel_vs_declination.png"
plt.savefig(png_cpp, dpi=200)
plt.close()

print()
print("Wrote:", csv_path)
print("Wrote:", png_counts)
print("Wrote:", png_cpp)
