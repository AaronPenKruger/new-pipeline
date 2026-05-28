from pathlib import Path
import numpy as np
import pandas as pd
import healpy as hp

ROOT = Path.home() / "New_pipeline"
DR2 = ROOT / "data/raw/IceTracks_DR2/dataverse_files"
OUT = ROOT / "data/Results/icetracks_dr2_counts_maps.npz"
OUT.parent.mkdir(parents=True, exist_ok=True)

print("Project root:", ROOT)
print("DR2 root:", DR2)
print("Output:", OUT)

if not DR2.exists():
    raise FileNotFoundError(f"Missing DR2 directory: {DR2}")

E_edges_GeV = np.logspace(4.0, 7.0, 6)
logE_edges = np.log10(E_edges_GeV)

nside = 128
nest = True
npix = hp.nside2npix(nside)
B = len(E_edges_GeV) - 1

event_cols = [
    "run", "event", "subevent", "MJD_days",
    "log10_E_GeV", "AngErr_deg", "RA_deg", "Dec_deg",
    "Azimuth_deg", "Zenith_deg"
]

maps_counts = np.zeros((B, npix), dtype=np.int64)
season_names = []
season_event_counts = []
season_kept_counts = []
season_livetime_days = []

event_files = sorted((DR2 / "events").glob("*.csv"))
if not event_files:
    raise FileNotFoundError(f"No event CSV files found in {DR2 / 'events'}")

for event_file in event_files:
    season = event_file.stem
    uptime_file = DR2 / "uptime" / event_file.name

    if not uptime_file.exists():
        raise FileNotFoundError(f"Missing matching uptime file for {season}: {uptime_file}")

    season_names.append(season)

    df = pd.read_csv(
        event_file,
        comment="#",
        sep=r"\s+",
        header=None,
        names=event_cols,
    )

    n_total = len(df)
    season_event_counts.append(n_total)

    b = np.searchsorted(logE_edges, df["log10_E_GeV"].to_numpy(), side="right") - 1
    keep = (b >= 0) & (b < B)

    dfk = df.loc[keep].copy()
    bk = b[keep].astype(np.int64)
    season_kept_counts.append(len(dfk))

    ra_rad = np.deg2rad(dfk["RA_deg"].to_numpy())
    dec_rad = np.deg2rad(dfk["Dec_deg"].to_numpy())
    theta = 0.5 * np.pi - dec_rad
    phi = np.mod(ra_rad, 2.0 * np.pi)

    pix_ring = hp.ang2pix(nside, theta, phi, nest=False)
    pix = hp.ring2nest(nside, pix_ring) if nest else pix_ring

    flat = bk * npix + pix
    counts = np.bincount(flat, minlength=B * npix).reshape(B, npix)
    maps_counts += counts

    up = pd.read_csv(uptime_file, comment="#", sep=r"\s+", header=None)
    days = float((up[1] - up[0]).sum())
    season_livetime_days.append(days)

    print(
        f"{season:12s} total={n_total:8d} "
        f"kept_10TeV_10PeV={len(dfk):8d} "
        f"livetime_days={days:8.2f}"
    )

livetime_days_total = float(np.sum(season_livetime_days))
livetime_years_total = livetime_days_total / 365.25

np.savez_compressed(
    OUT,
    maps_counts=maps_counts.astype(np.int64),
    E_edges_GeV=E_edges_GeV.astype(float),
    nside=np.int64(nside),
    nest=np.bool_(nest),
    livetime_days_total=np.float64(livetime_days_total),
    livetime_years_total=np.float64(livetime_years_total),
    seasons_found=np.array(season_names),
    season_event_counts=np.array(season_event_counts, dtype=np.int64),
    season_kept_counts=np.array(season_kept_counts, dtype=np.int64),
    season_livetime_days=np.array(season_livetime_days, dtype=float),
)

print()
print("Wrote:", OUT)
print("maps_counts shape:", maps_counts.shape)
print("total raw events:", int(np.sum(season_event_counts)))
print("total events in selected energy range:", int(maps_counts.sum()))
print("livetime days:", livetime_days_total)
print("livetime years:", livetime_years_total)
print("energy edges GeV:", E_edges_GeV)
