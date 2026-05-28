from pathlib import Path
import numpy as np
import pandas as pd
import healpy as hp

ROOT = Path(__file__).resolve().parents[1]
DR2 = ROOT / "data/raw/IceTracks_DR2/dataverse_files"
MAPFILE = ROOT / "data/Results/icetracks_dr2_counts_maps.npz"

event_cols = [
    "run", "event", "subevent", "MJD_days",
    "log10_E_GeV", "AngErr_deg", "RA_deg", "Dec_deg",
    "Azimuth_deg", "Zenith_deg"
]

with np.load(MAPFILE, allow_pickle=False) as z:
    saved_map = z["maps_counts"]
    E_edges_GeV = z["E_edges_GeV"]
    nside = int(z["nside"])
    nest = bool(z["nest"])

B, npix = saved_map.shape
logE_edges = np.log10(E_edges_GeV)

rebuilt = np.zeros_like(saved_map, dtype=np.int64)

for event_file in sorted((DR2 / "events").glob("*.csv")):
    df = pd.read_csv(
        event_file,
        comment="#",
        sep=r"\s+",
        header=None,
        names=event_cols,
    )

    b = np.searchsorted(logE_edges, df["log10_E_GeV"].to_numpy(), side="right") - 1
    keep = (b >= 0) & (b < B)

    dfk = df.loc[keep]
    bk = b[keep].astype(np.int64)

    ra_rad = np.deg2rad(dfk["RA_deg"].to_numpy())
    dec_rad = np.deg2rad(dfk["Dec_deg"].to_numpy())
    theta = 0.5 * np.pi - dec_rad
    phi = np.mod(ra_rad, 2.0 * np.pi)

    pix_ring = hp.ang2pix(nside, theta, phi, nest=False)
    pix = hp.ring2nest(nside, pix_ring) if nest else pix_ring

    flat = bk * npix + pix
    counts = np.bincount(flat, minlength=B * npix).reshape(B, npix)
    rebuilt += counts

diff = rebuilt - saved_map

print("Saved total:", int(saved_map.sum()))
print("Rebuilt total:", int(rebuilt.sum()))
print("Total diff:", int(diff.sum()))
print("Max abs pixel diff:", int(np.max(np.abs(diff))))
print("Number of differing pixels:", int(np.count_nonzero(diff)))

if np.array_equal(rebuilt, saved_map):
    print("PASS: rebuilt map exactly matches saved DR2 map.")
else:
    print("WARNING: rebuilt map does not exactly match saved DR2 map.")
