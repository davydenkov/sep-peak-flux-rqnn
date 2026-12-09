#!/usr/bin/env python3
"""Numbers of the revised text that were typed by hand in the first version: sample counts, the exponent of the
refitted power law, quintile residuals, the interaction term, the events below the vertex of the parabola,
the alpha term, the EPHIN coverage, and the scores against the GOES target for the same events (from goes_ref)."""
from paths import *
import json, sys
import numpy as np, pandas as pd
e = pd.read_csv(INP / "events_final.csv"); e["begin"] = pd.to_datetime(e.begin, utc=True, format="mixed"); e = e.sort_values("begin").reset_index(drop=True)
n0 = pd.read_csv(INP / "events_noaa.csv")
q = pd.read_csv(RES / "xrs_features.csv"); pr = pd.read_csv(RES / "prior_flare.csv"); F = pd.read_csv(RES / "forecasts_loyo.csv")
ok = q.x_int.notna().to_numpy(); y = ylog(e); lx = np.log10(q.x_int.to_numpy())
M = {}
f = lambda v, d=2: f"{v:.{d}f}".replace("-", "$-$")
M["NNoaa"] = str(len(n0)); M["NEph"] = str(len(e)); M["NScore"] = str(int(ok.sum())); M["NDrop"] = str(len(n0) - len(e))
for c in (23, 24, 25):
    M[f"NCyc{'ABC'[c - 23]}"] = str(int(((e.cycle == c).to_numpy() & ok).sum()))
M["FirstDate"] = e.begin.min().strftime("%-d %B %Y"); M["LastDate"] = e.begin.max().strftime("%-d %B %Y")
L = json.load(open(RES / "lin.json")); M["LinB"], M["LinLo"], M["LinHi"] = f(L["b"][1]), f(L["lo"][1]), f(L["hi"][1])
r = y - F.balch_fit.to_numpy(); qs = pd.qcut(lx[ok], 5, labels=False)
M["QuintRes"] = ", ".join(("$+$" if v >= 0 else "$-$") + f"{abs(v):.2f}" for v in pd.Series(r[ok]).groupby(qs).mean())
# interaction of fluence and connection in a linear law, one year left out
yrs = e.year.to_numpy(); c = e.connect.to_numpy()
def loyo(cols):
    p = np.full(len(y), np.nan)
    for v in np.unique(yrs):
        te, tr = (yrs == v) & ok, (yrs != v) & ok
        if te.any():
            A = np.column_stack([np.ones(tr.sum())] + [k[tr] for k in cols]); b = np.linalg.lstsq(A, y[tr], rcond=None)[0]
            p[te] = np.column_stack([np.ones(te.sum())] + [k[te] for k in cols]) @ b
    return np.abs(p - y)[ok].mean()
M["IntNo"] = f"{loyo([lx, c]):.3f}"; M["IntYes"] = f"{loyo([lx, c, lx * c]):.3f}"
Qd = json.load(open(RES / "quad.json"))["b"]; vx = -Qd[1] / 2 / Qd[2]
below = ok & (lx < vx) & (Qd[2] > 0)
M["NBelowVertex"] = str(int(below.sum()))
cls = e.hek_class[below].tolist()
order = lambda s: "ABCMX".index(s[0]) * 100 + float(s[1:])
M["BelowLo"], M["BelowHi"] = (min(cls, key=order), max(cls, key=order)) if cls else ("--", "--")
M["NBig"] = str(int((e[TARGET].to_numpy() >= BIG[1])[ok].sum())); M["NBigLow"] = str(int((e[TARGET].to_numpy() >= BIG[0])[ok].sum()))
M["BigLo"], M["BigHi"] = f"{BIG[0]:g}", f"{BIG[1]:g}"; M["Trunc"] = f"{TRUNC:g}"
x = pr.x_pf.to_numpy(); M["NAlpha"] = str(int(((x > .08) & ok).sum())); M["NNoPrior"] = str(int((np.isnan(x) & ok).sum()))
M["MedCov"] = f"{np.median(e.ep_cov) * 100:.0f}"
gam = e.ep_gamma.to_numpy(); M["GamMed"] = f"{np.median(gam):.1f}"; M["GamLo"] = f"{np.percentile(gam, 5):.1f}"; M["GamHi"] = f"{np.percentile(gam, 95):.1f}"
dt = (pd.to_datetime(e.P8_tpk, utc=True) - pd.to_datetime(e.tmax, utc=True, format="mixed")).dt.total_seconds() / 3600
M["TpkMed"] = f"{np.median(np.abs(dt)):.1f}"; M["TpkWithin"] = f"{(np.abs(dt) <= 6).mean() * 100:.0f}"
O = json.load(open(RES / "published_offsets.json")); M["OffBalch"] = f(O["balch"]); M["OffGarcia"] = f(O["garcia"])
# first version (GOES target) on the same events, for the comparison in the text
G = Path = None
try:
    g = pd.read_csv(RES / "first_version_goes" / "forecasts_loyo.csv")   # first version, target GOES >10 MeV
    g = e[["noaa_id"]].merge(g, on="noaa_id", how="left")
    for k, n in (("balch", "GBalch"), ("balch_fit", "GFit"), ("vqr:G3x", "GRq"), ("vqr:Q_balch", "GQb"), ("clim:none", "GClim")):
        if k in g:
            m = ok & g[k].notna().to_numpy(); M[f"{n}Mae"] = f"{np.abs(g[k] - g.y).to_numpy()[m].mean():.3f}"
    M["GN"] = str(int((ok & g.y.notna().to_numpy()).sum()))
except FileNotFoundError:
    pass
json.dump({"macros": M}, open(RES / "text_numbers.json", "w"), indent=1); print(json.dumps(M, indent=1))
