#!/usr/bin/env python3
"""The operational GOES >10 MeV peak flux against the SOHO/EPHIN peak intensities of the same events.
Tests the side-penetration effect described by Smart and Shea (1999), Posner (2007) and Kuehl et al. (2021): if protons above
~80-100 MeV enter the GOES channel through its passive shielding, the GOES/EPHIN ratio grows with the hardness of the spectrum.
Hardness: the EPHIN spectral index gamma from the ratio of the measured 7.8-25 and 40.9-53 MeV maxima (independent of GOES).
Only measured quantities are compared: the EPHIN flux is the sum of the measured channels 7.8-53 MeV, nothing is extrapolated.
Also: the fluence law and the published Balch relation fitted to either target on the same events. Writes figure 5 and goes_ephin.json."""
from paths import *
import json
import numpy as np, pandas as pd, matplotlib
from scipy.stats import spearmanr, pearsonr
matplotlib.use("Agg"); import matplotlib.pyplot as plt
e = pd.read_csv(INP / "events_final.csv"); e["begin"] = pd.to_datetime(e.begin, utc=True, format="mixed"); e = e.sort_values("begin").reset_index(drop=True)
q = pd.read_csv(RES / "xrs_features.csv"); pr = pd.read_csv(RES / "prior_flare.csv")
ok = q.x_int.notna().to_numpy(); lx = np.log10(q.x_int.to_numpy())
G = np.log10(e.peak_pfu.to_numpy())                     # operational GOES >10 MeV, pfu = 1/(cm2 s sr)
g = e.ep_gamma.to_numpy()

# Measured EPHIN proton flux 7.8-53 MeV: sum of the three measured channel intensities times their widths
# (no spectral model, no interpolation or extrapolation beyond the measured channels)
W = np.array([25 - 7.8, 40.9 - 25, 53 - 40.9])
I = e[["P8_pk", "P25_pk", "P41_pk"]].to_numpy()
J53 = I @ W
r53 = G - np.log10(J53)
y8 = np.log10(e.P8_pk.to_numpy())
M = {}
M["GeN"] = str(len(e)); M["GeR"] = f"{pearsonr(G, y8)[0]:.2f}"
b = np.polyfit(y8, G, 1); M["GeSlope"] = f"{b[0]:.2f}"
for k, r in (("Ft", r53),):
    rho, p = spearmanr(g, r); M[f"GeRho{k}"] = f"{rho:.2f}".replace("-", "$-$"); M[f"GeP{k}"] = f"{p:.1e}"
lo, hi = np.percentile(g, [33.3, 66.7]); hard, soft = g <= lo, g >= hi
M["GeGamLo"], M["GeGamHi"] = f"{lo:.1f}", f"{hi:.1f}"
for k, r in (("Ft", r53),):
    M[f"GeHard{k}"] = f"{np.median(r[hard]):.2f}"; M[f"GeSoft{k}"] = f"{np.median(r[soft]):.2f}"
    M[f"GeDiff{k}"] = f"{np.median(r[hard]) - np.median(r[soft]):.2f}"
    M[f"GeMaxFac{k}"] = f"{10 ** (np.max(r) - np.median(r[soft])):.0f}"
# fluence law on both targets, same events
for k, yy in (("Goes", G), ("Eph", y8), ("EphTwo", np.log10(e.P25_pk.to_numpy()))):
    bb = np.polyfit(lx[ok], yy[ok], 1); rng = np.random.default_rng(7); n = ok.sum(); ii = rng.integers(0, n, (3000, n))
    bs = np.array([np.polyfit(lx[ok][i], yy[ok][i], 1)[0] for i in ii])
    M[f"Exp{k}"] = f"{bb[0]:.2f}"; M[f"Exp{k}Lo"] = f"{np.percentile(bs, 2.5):.2f}"; M[f"Exp{k}Hi"] = f"{np.percentile(bs, 97.5):.2f}"
    M[f"Rx{k}"] = f"{pearsonr(lx[ok], yy[ok])[0]:.2f}"
# residual of the fluence law fitted to GOES, against the hardness: contamination enters the derived relation
bg = np.polyfit(lx[ok], G[ok], 1); rg = G - np.polyval(bg, lx)
be = np.polyfit(lx[ok], y8[ok], 1); re_ = y8 - np.polyval(be, lx)
for k, r in (("Goes", rg), ("Eph", re_)):
    rho, p = spearmanr(g[ok], r[ok]); M[f"ResGam{k}"] = f"{rho:.2f}".replace("-", "$-$"); M[f"ResGam{k}P"] = f"{p:.3f}"
# published Balch on its own (GOES) target, same events, for reference
xpf = pr.x_pf.to_numpy(); al = np.where(xpf > .08, (xpf / .167) ** 1.146, 1.0); al = np.where(np.isnan(al), 1.0, al)
pb = 1 + np.log10(al) + .82 * (lx - np.log10(.00987)); a_ = np.abs(pb - G)[ok]
M["BalchGoesMae"] = f"{a_.mean():.3f}"; M["BalchGoesBias"] = f"{(pb - G)[ok].mean():.2f}".replace("-", "$-$"); M["BalchGoesR"] = f"{pearsonr(pb[ok], G[ok])[0]:.2f}"
M["ClimGoesMae"] = f"{np.abs(G[ok] - np.median(G[ok])).mean():.3f}"
print(json.dumps(M, indent=1))
pd.DataFrame({"noaa_id": e.noaa_id, "goes_log_pfu": G, "ephin_log_j8_53": np.log10(J53), "gamma": g, "r53": r53}).to_csv(RES / "goes_ephin.csv", index=False)
json.dump({"macros": M}, open(RES / "goes_ephin.json", "w"), indent=1)

# Figure 5
C1, C2, C3, INK, MUTE = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b", "#52514e"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6, "axes.edgecolor": MUTE, "xtick.color": MUTE, "ytick.color": MUTE, "axes.labelcolor": INK, "legend.frameon": False, "ps.fonttype": 42, "pdf.fonttype": 42})
f, A = plt.subplots(1, 2, figsize=(7.2, 3.0))
a = A[0]
mid = ~hard & ~soft
for m, mk, col, lab in ((soft, "o", C1, rf"Soft, $\gamma \geq$ {hi:.1f}"), (mid, "s", C3, "Intermediate"), (hard, "^", C2, rf"Hard, $\gamma \leq$ {lo:.1f}")):
    a.scatter(J53[m], 10 ** G[m], marker=mk, s=16, facecolor="none" if mk == "o" else col, edgecolor=col, lw=.8, label=lab, zorder=3)
gg = np.array([3, 3e4]); a.plot(gg, gg, color=INK, lw=.9, label="Equality")
a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel(r"EPHIN 7.8$-$53 MeV flux at maximum, measured (cm$^{-2}$ s$^{-1}$ sr$^{-1}$)"); a.set_ylabel(r"GOES $>$10 MeV peak (pfu)"); a.legend(loc="upper left", fontsize=7)
a = A[1]
a.scatter(g, r53, marker="o", s=14, facecolor="none", edgecolor=C1, lw=.8, zorder=3)
bins = np.percentile(g, [0, 20, 40, 60, 80, 100]); c_, m1, m2 = [], [], []
for i in range(5):
    s = (g >= bins[i]) & (g <= bins[i + 1]); c_.append(np.median(g[s])); m2.append(np.median(r53[s]))
a.plot(c_, m2, color=INK, lw=1.4, marker="D", ms=3.5, label="Quintile medians")
a.axhline(0, color=MUTE, lw=.7); a.set_xlabel(r"EPHIN spectral index $\gamma$ (7.8$-$25 vs 40.9$-$53 MeV)"); a.set_ylabel(r"$\log_{10}$(GOES / EPHIN)"); a.legend(loc="upper right", fontsize=7)
f.tight_layout(); f.savefig(FIG / "fig1.pdf", bbox_inches="tight"); f.savefig(FIG / "fig1.eps", bbox_inches="tight")
