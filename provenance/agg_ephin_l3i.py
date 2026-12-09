import sys, subprocess, io, numpy as np, pandas as pd
TAR = sys.argv[1]; OUT = sys.argv[2]
import os
for y in range(int(sys.argv[3]), int(sys.argv[4])):
    if os.path.exists(f"{OUT}/{y}.csv.gz"): continue
    p = subprocess.run(["tar", "xzOf", TAR, f"1min/{y}.l3i"], capture_output=True)
    d = pd.read_csv(io.BytesIO(p.stdout), sep=r"\s+", comment="#", header=None, usecols=range(20),
                    names=["yr","mo","dy","doy","hh","mm","st","acc","P4","P8","P25","P41","s4","s8","s25","s41","e4","e8","e25","e41"])
    d = d[(d.st >= 0) & ((d.st & (8 | 16 | 32)) == 0) & (d.acc > 0)]
    t = pd.to_datetime(dict(year=d.yr, month=d.mo, day=d.dy, hour=d.hh, minute=d.mm), utc=True)
    for c in ("P4","P8","P25","P41"):
        d[c] = d[c].where(d[c] >= 0)
    d.index = t
    w = d.acc
    g = pd.DataFrame({c: (d[c] * w) for c in ("P4","P8","P25","P41")})
    g["w"] = w; g["n"] = 1; g["fm"] = ((d.st & 129) > 0).astype(int); g["ring"] = ((d.st & 2) > 0).astype(int)
    r = g.resample("10min").sum(min_count=1)
    for c in ("P4","P8","P25","P41"):
        r[c] = r[c] / r["w"]
    r = r[r.n > 0]
    r[["P4","P8","P25","P41","n","fm","ring"]].to_csv(f"{OUT}/{y}.csv.gz", float_format="%.4e")
    print(y, len(d), len(r), flush=True)
