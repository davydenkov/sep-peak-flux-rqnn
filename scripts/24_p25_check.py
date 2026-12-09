#!/usr/bin/env python3
"""Check of the main results with the EPHIN 25-40.9 MeV channel as target (measured peak intensity, P25_pk):
recalibrated Balch relation, refitted and parabolic fluence laws, climatology, a random forest with twelve inputs,
VQR with fluence and connection, one year left out; bias by time of maximum. Writes p25_check.json (macros P25*)."""
from paths import *
import json
import numpy as np, pandas as pd
import adv_lib as A
from scipy.stats import wilcoxon
e = A.load(); q = pd.read_csv(RES / "xrs_features.csv"); pr = pd.read_csv(RES / "prior_flare.csv")
e["log_flu"] = np.log10(q.x_int.to_numpy()); e["log_flux"] = np.log10(q.x_max.to_numpy())
ok = e.log_flu.notna().to_numpy(); d = e[ok].reset_index(drop=True)
y = np.log10(d.P25_pk.to_numpy()); yr = d.year.to_numpy()
xpf = pr.x_pf.to_numpy()[ok]; al = np.where(xpf > .08, (xpf / .167) ** 1.146, 1.0); al = np.where(np.isnan(al), 1.0, al)
raw = 1 + np.log10(al) + .82 * (d.log_flu.to_numpy() - np.log10(.00987)); x = d.log_flu.to_numpy()
P = {k: np.full(len(y), np.nan) for k in ("clim", "balch", "fit", "quad", "rf", "vqr")}
G3 = A.GROUPS["G3_full"]
for v in np.unique(yr):
    te, tr = yr == v, yr != v
    P["clim"][te] = np.median(y[tr]); P["balch"][te] = raw[te] + np.mean(y[tr] - raw[tr])
    P["fit"][te] = np.polyval(np.polyfit(x[tr], y[tr], 1), x[te]); P["quad"][te] = np.polyval(np.polyfit(x[tr], y[tr], 2), x[te])
    P["rf"][te] = A.make("rf", G3, 0).fit(d[tr], y[tr]).predict(d[te])
    P["vqr"][te] = np.mean([A.make("vqr", ["log_flu", "connect"], s).fit(d[tr], y[tr]).predict(d[te]) for s in range(3)], axis=0)
mae = {k: float(np.abs(p - y).mean()) for k, p in P.items()}
rng = np.random.default_rng(3); ii = rng.integers(0, len(y), (4000, len(y)))
def pair(a, b):
    dd = np.abs(P[a] - y) - np.abs(P[b] - y); bs = dd[ii].mean(1)
    return f"{dd.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]".replace("-", "$-$").replace("+", "$+$"), float(wilcoxon(dd).pvalue)
rise = ((pd.to_datetime(d.P25_tpk, utc=True) - pd.to_datetime(q.t_peak[ok].to_numpy(), utc=True)).dt.total_seconds() / 3600).to_numpy()
M = {"PTwoN": str(len(y))}
for k, n in (("clim", "Clim"), ("balch", "Balch"), ("fit", "Fit"), ("quad", "Quad"), ("rf", "Rf"), ("vqr", "Vqr")):
    M[f"PTwo{n}Mae"] = f"{mae[k]:.3f}"
for a, b, n in (("vqr", "balch", "VqrBalch"), ("vqr", "fit", "VqrFit"), ("balch", "clim", "BalchClim"), ("quad", "fit", "QuadFit")):
    M[f"PTwo{n}"], M[f"PTwo{n}P"] = pair(a, b)[0], f"{pair(a, b)[1]:.2f}"
for lab, m in (("Early", rise <= 12), ("Late", rise > 24)):
    M[f"PTwo{lab}Bias"] = f"{(P['balch'] - y)[m].mean():+.2f}".replace("-", "$-$").replace("+", "$+$"); M[f"PTwo{lab}N"] = str(int(m.sum()))
print(json.dumps(M, indent=1)); json.dump({"macros": M}, open(RES / "p25_check.json", "w"), indent=1)
