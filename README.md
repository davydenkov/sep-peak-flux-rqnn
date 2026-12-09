# sep-peak-flux-rqnn

Data and code for the paper

> I. Davydenkov, *Peak Proton Intensity of Solar Energetic Particle Events from Soft X-Ray Flares:
> The Garcia–Balch Relations Re-Derived with SOHO/EPHIN Data and Compared with Quantum Regression*,
> submitted to **Solar Physics** (Springer), revised version.

**Revision.** The first version used the NOAA GOES >10 MeV integral channel as the target. Its passive
shielding lets high-energy protons enter from all sides (Smart and Shea 1999; Posner 2007; Kühl et al. 2020),
so the target is now the peak intensity of **SOHO/EPHIN Level 3** (active anticoincidence), 7.8–25 MeV
(`TARGET=P8_pk`, default) or 25–40.9 MeV (`TARGET=P25_pk`). Only measured EPHIN values are used; no
spectrum is interpolated or extrapolated. The NOAA list only identifies the events. The circuits are now
simulated in NumPy with an adjoint gradient (`rqnn/rqnn_np.py`, checked by `rqnn/validate_np.py`).
Forecasts of the first version are kept in `results/first_version_goes/` for comparison.

```bash
pip install -r requirements.txt
FAST=1 bash run_all.sh     # keeps the committed model predictions, a few minutes
bash run_all.sh            # also retrains all models, several hours on 2 cores
```

## Main results (reference run, 102 events, one year left out, target EPHIN 7.8–25 MeV)

| Model | MAE (dex) |
|---|---|
| Climatology | 0.647 |
| Garcia (2004), constant recalibrated | 0.744 |
| Balch (2008), constant recalibrated | 0.550 |
| Fluence law, refitted | 0.547 |
| VQR, 12 inputs | 0.549 |
| VQR, fluence and connection | 0.535 |
| Random forest, 12 inputs | 0.527 |
| Parabolic fluence law | 0.520 |

GOES vs EPHIN on the same events: GOES/EPHIN ratio grows with spectral hardness (Spearman −0.53),
fluence-law exponent 0.83 for GOES and 0.64 [0.45, 0.87] for EPHIN.
VQR vs recalibrated Balch: −0.001 [−0.048, +0.044] dex (12 inputs), −0.015 [−0.045, +0.015] dex (2 inputs).

## Repository layout

```
data/input/events_noaa.csv       112 NOAA events with all inputs (first version)
data/input/events_final.csv      103 events with EPHIN coverage (written by 00_target.py)
data/input/ephin_peaks.csv       EPHIN L3 peak intensities, times, coverage, spectral index
data/input/ephin_windows.csv.gz  10-min EPHIN L3 intensities in each event window
data/input/xrs_windows.csv.gz    1-min GOES XRS series around each flare used
data/input/flares_regions.csv    flare catalogue rows of the same active regions
data/input/omni_early_proton.csv >10 MeV flux 1, 3, 6 h after the NOAA begin (OMNI hourly)
data/input/goes_proton_windows.csv.gz  >10 MeV proxy series from GOES channels
data/input/ephin_early.csv       SOHO/EPHIN proton intensities around the begin time
rqnn/                            RQNN simulator and model classes
scripts/                         pipeline steps 00-23
results/                         numerical results and LaTeX tables
figures/                         Fig. 1-5 (PDF and EPS)
provenance/                      scripts that produced data/input (see below)
```

`rqnn/validate_simulator.py` checks the state-vector simulator against PennyLane. It is
not part of the pipeline and needs `pennylane` in addition.

## Flux scale

All X-ray quantities are on the operational GOES scale used before GOES-16, on which the
Balch and Garcia relations were calibrated. Reprocessed and GOES-R fluxes are multiplied
by 0.70 (1–8 Å) and 0.85 (0.5–4 Å). `xrs_windows.csv.gz` keeps the fluxes as archived;
the scaling is applied in `01_xrs_features.py`, and `flux_rescaled_from_true` in the event
table records the decision for each flare.

The HEK entry of the X2.3 flare of 6 June 2000 is a fragment 10 minutes after the true
maximum, so step 1 uses the GOES light curve (14:58, 15:25, and 15:40 UT). The flare of
17 June 2003 falls in a data gap, which leaves 102 of the 103 EPHIN events in the scores.

## Data provenance (requires network and local caches)

`data/input/events_final.csv` was built by `provenance/01_events.py` to `04_features.py`. `provenance/extract_xrs_windows.py` reduced a
local GOES cache (3.6 GB) to `xrs_windows.csv.gz`, and `extract_protons.py` and
`extract_ephin_early.py` did the same for the proton data. `provenance/agg_ephin_l3i.py` averages the 1-min EPHIN L3I files of the whole mission to 10 min, and
`provenance/03d_ephin_peak.py` measures the peaks and writes the EPHIN input files. These scripts depend on local caches
and are not needed to reproduce the paper.

Public sources:

* NOAA SWPC Solar Proton Events: <https://www.ngdc.noaa.gov/stp/space-weather/interplanetary-data/solar-proton-events/SEP%20page%20code.html>
* GOES XRS 1-min data, NOAA NCEI: <https://www.ncei.noaa.gov/data/goes-space-environment-monitor/access/>
* Heliophysics Event Knowledgebase: <https://www.lmsal.com/hek/>
* SOHO/LASCO CME catalogue: <https://cdaw.gsfc.nasa.gov/CME_list/>
* SOHO/EPHIN Level 3 (Kühl 2022), University of Kiel: <http://www2.physik.uni-kiel.de/SOHO/phpeph/EPHIN.htm>
* OMNI and ACE EPAM through CDAWeb: <https://cdaweb.gsfc.nasa.gov/>

## Main columns of `events_final.csv`

| Column | Meaning |
|---|---|
| `noaa_id`, `begin`, `tmax`, `peak_pfu` | NOAA event, begin and maximum times, peak >10 MeV flux |
| `t_start, t_peak, t_end`, `hek_class`, `score` | flare times, class, peak flux / 10⁻⁸ W m⁻² |
| `lon_w`, `lat`, `region` | flare location (west positive) and NOAA region |
| `connect` | Parker connection factor |
| `log_flux, log_flu, log_rise, log_dur` | flare inputs; `log_flu` is the triangular proxy |
| `cme_v, cme_w` | CME speed and width, only if within 60 min of the flare peak |
| `DE4_rise` | rise of 175–315 keV electrons in ACE EPAM |
| `imf_align_mean, imf_stability, imf_theta_deg` | field direction in the 6 h before the flare |
| `cycle, year` | solar cycle and calendar year used for the folds |

## Licence

Code: MIT. Derived data and results: CC BY 4.0. External data remain under the terms of
their providers (U.S. Government works).

## Citation

See `CITATION.cff`.
