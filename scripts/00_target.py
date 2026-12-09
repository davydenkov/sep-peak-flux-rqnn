#!/usr/bin/env python3
"""Event sample and target of the revised study. The NOAA list (events_noaa.csv) is used only to identify the events and
their flares; the target is the peak intensity measured by SOHO/EPHIN (Level 3, Kuehl et al. 2020), whose proton
channels are defined by an active anticoincidence. Events without EPHIN coverage of the event window are dropped."""
from paths import *
import numpy as np, pandas as pd
e = pd.read_csv(INP / "events_noaa.csv"); p = pd.read_csv(INP / "ephin_peaks.csv")
d = e.merge(p, on="noaa_id", how="left")
ok = (d.ep_cov >= .5) & (d.ep_cov_noaamax >= .5) & (d.P8_pk > 0) & (d.P25_pk > 0)
print("events", len(d), "with EPHIN", int(ok.sum()))
print("dropped:", " ".join(d.noaa_id[~ok].str[5:]))
d[ok].reset_index(drop=True).to_csv(INP / "events_final.csv", index=False)
