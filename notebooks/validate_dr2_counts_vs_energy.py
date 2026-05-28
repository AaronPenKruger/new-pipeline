from pathlib import Path
import numpy as np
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
    livetime_years = float(z["livetime_years_total"])

counts_per_bin = maps_counts.sum(axis=1)

# Make human-readable energy-bin labels in TeV/PeV
labels = []
for lo, hi in zip(E_edges_GeV[:-1], E_edges_GeV[1:]):
    lo_TeV = lo / 1e3
    hi_TeV = hi / 1e3

    if hi_TeV < 1000:
        labels.append(f"{lo_TeV:.1f}–{hi_TeV:.1f} TeV")
    else:
        labels.append(f"{lo_TeV/1000:.2f}–{hi_TeV/1000:.2f} PeV")

print("DR2 counts vs reconstructed-energy bin")
print("Input:", INFILE)
print("NSIDE:", nside)
print("NEST:", nest)
print("Livetime years:", livetime_years)
print()

for label, count in zip(labels, counts_per_bin):
    print(f"{label:24s} {int(count):10d}")

print()
print("Total selected counts:", int(counts_per_bin.sum()))

# Save CSV summary
csv_path = OUTDIR / "dr2_counts_vs_energy.csv"
with csv_path.open("w") as f:
    f.write("bin_index,E_min_GeV,E_max_GeV,label,counts\n")
    for i, (lo, hi, label, count) in enumerate(zip(E_edges_GeV[:-1], E_edges_GeV[1:], labels, counts_per_bin)):
        f.write(f"{i},{lo},{hi},{label},{int(count)}\n")

# Plot
x = np.arange(len(counts_per_bin))

plt.figure(figsize=(9, 5))
plt.bar(x, counts_per_bin)
plt.yscale("log")
plt.xticks(x, labels, rotation=30, ha="right")
plt.ylabel("DR2 event counts")
plt.xlabel("Reconstructed-energy bin")
plt.title("IceTracks-DR2 counts vs reconstructed-energy bin")
plt.tight_layout()

png_path = OUTDIR / "dr2_counts_vs_energy.png"
plt.savefig(png_path, dpi=200)
plt.close()

print("Wrote:", csv_path)
print("Wrote:", png_path)
