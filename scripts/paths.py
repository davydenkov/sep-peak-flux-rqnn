"""Common locations of the repository and the target of the forecasts."""
import os, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
INP = ROOT / "data" / "input"
RES = ROOT / "results"
LTX = RES / "latex"
FIG = ROOT / "figures"
NPROC = int(os.environ.get("NPROC", "8"))
sys.path.insert(0, str(ROOT / "rqnn"))
# Target: peak SOHO/EPHIN differential intensity, 1/(cm2 s sr MeV). P8_pk: 7.8-25 MeV (main), P25_pk: 25-41 MeV (check).
TARGET = os.environ.get("TARGET", "P8_pk")
TMAX = TARGET.replace("_pk", "_tpk")
# Intensity levels used to describe large events (about 100 and 1000 pfu above 10 MeV for P8, see Section 3).
# Lower limit above which the sample is taken as complete in the EPHIN intensity (GOES >= 10 pfu for practically all events).
TRUNC = {"P8_pk": 2.0, "P25_pk": 0.15}[TARGET]
BIG = {"P8_pk": (5.0, 50.0), "P25_pk": (0.5, 5.0)}[TARGET]


def ylog(d):
    return np.log10(d[TARGET].to_numpy(dtype=float))
