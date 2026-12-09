#!/usr/bin/env python3
"""Peak SOHO/EPHIN Level-3 proton intensities (Kuehl et al. 2020 L3I product, detectors A-C, active anticoincidence)
for every event. Input: 10-min accumulation-weighted means of the 1-min L3I files (agg_ephin_l3i.py).
Window: flare start to NOAA maximum + 24 h, cut at the next flare of the list. Peak: 30-min running mean.
Output: data/input/ephin_windows.csv.gz (event windows, 10 min) and data/input/ephin_peaks.csv."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
AGG = Path(sys.argv[1])
CH = ["P4", "P8", "P25", "P41"]
E = {"P4": (4.3, 7.8), "P8": (7.8, 25.0), "P25": (25.0, 40.9), "P41": (40.9, 53.0)}
e = pd.read_csv(ROOT / "data/input/events_final.csv")
for c in ("t_start", "tmax", "begin"):
    e[c] = pd.to_datetime(e[c], utc=True, format="mixed")
e = e.sort_values("t_start").reset_index(drop=True)
cache = {}
def series(a, b):
    ys = range(a.year, b.year + 1)
    for y in ys:
        if y not in cache:
            f = AGG / f"{y}.csv.gz"
            cache[y] = pd.read_csv(f, index_col=0, parse_dates=True) if f.exists() else None
    d = [cache[y] for y in ys if cache[y] is not None]
    if not d: return None
    d = pd.concat(d)
    return d[(d.index >= a) & (d.index <= b)]
rows, wins = [], []
for i, r in e.iterrows():
    t0 = r.t_start
    t1 = r.tmax + pd.Timedelta(hours=24)
    if i + 1 < len(e):
        t1 = min(t1, e.t_start[i + 1])
    tb = t0 - pd.Timedelta(hours=6)
    d = series(tb, t1)
    rec = dict(noaa_id=r.noaa_id, ep_t0=t0, ep_t1=t1)
    if d is None or len(d) == 0:
        rec["ep_cov"] = 0.0; rows.append(rec); continue
    pre, w = d[d.index < t0], d[d.index >= t0]
    full = pd.date_range(t0.floor("10min"), t1, freq="10min")
    w = w.reindex(full)
    rec["ep_cov"] = float(w.P8.notna().mean())
    near = w.loc[(w.index >= r.tmax - pd.Timedelta(hours=3)) & (w.index <= r.tmax + pd.Timedelta(hours=3))]
    rec["ep_cov_noaamax"] = float(near.P8.notna().mean()) if len(near) else 0.0
    rec["ep_ring_off"] = int(w.ring.fillna(0).max() > 0)
    for c in CH:
        s = w[c].rolling(3, min_periods=2, center=True).mean()
        rec[f"{c}_bg"] = float(pre[c].median()) if len(pre) else np.nan
        if s.notna().sum() == 0: continue
        k = s.idxmax()
        rec[f"{c}_pk"] = float(s.max()); rec[f"{c}_tpk"] = k
    # >10 MeV integral-equivalent from P8, P25, P41 (power-law interpolation over each channel; 10-53 MeV only)
    if rec.get("P8_pk", 0) > 0 and rec.get("P41_pk", 0) > 0:
        g = -np.log(rec["P41_pk"] / rec["P8_pk"]) / np.log(np.sqrt(40.9 * 53) / np.sqrt(7.8 * 25))
        rec["ep_gamma"] = g
    wins.append(pd.DataFrame({"noaa_id": r.noaa_id, "t": w.index.strftime("%Y-%m-%dT%H:%M"),
                              **{c: w[c].values for c in CH}}).dropna(subset=["P8"]))
    rows.append(rec)
o = pd.DataFrame(rows)
o.to_csv(ROOT / "data/input/ephin_peaks.csv", index=False, float_format="%.5g")
pd.concat(wins).to_csv(ROOT / "data/input/ephin_windows.csv.gz", index=False, float_format="%.4e", compression={"method": "gzip", "mtime": 0})
print(len(o), "events;", (o.ep_cov > 0.7).sum(), "with coverage > 70 %")
print(o[["ep_cov", "ep_cov_noaamax", "P8_pk", "P25_pk", "P41_pk", "ep_gamma"]].describe().round(3).to_string())
