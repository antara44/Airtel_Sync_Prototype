# Airtel_Sync_Prototype

Team SpectrumSync, Airtel SYNC 2026, Network Track, Case 1 "Stadium Surge".

The intelligence layer: **CNN-LSTM predictive provisioning + Bandit Convex Optimisation**, following ARENA (Zanzi et al., [arXiv:2010.09467](https://arxiv.org/abs/2010.09467)). The website in `docs/` runs the trained network in the browser, with no server.

## Results

Leave-one-match-out over 10 San Siro matches: each is predicted by a model that never saw it. Weighted absolute error, mean over matches.

| Method | 2 h window | 15 min ahead | 1 h ahead | Break error (median) |
|---|---|---|---|---|
| **CNN-LSTM** | **19.1%** | **13.3%** | **17.9%** | 12.5% |
| Attendance-scaled template | 27.2% | 27.2% | 27.3% | 9.4% |
| Last value | 55.6% | 22.1% | 51.1% | 11.4% |
| Ordinary day | 70.6% | 70.0% | 70.4% | 86.2% |

It beats the last value 15 min ahead in 10 of 10 matches and the template over 2 h in 8 of 10. It does **not** beat either on the break epoch itself. A sustained +20% surge passes 78% into the 15-minute forecast (earlier model: 35%).

This is cross-validation, not a fresh test: four matches were scored once with an earlier model, and six helped choose the configuration. The gate in `scripts/06_retrain.py` was written before the run, and passes. The earlier model and its separate 4-match backtest are kept in `artifacts/match_model.pt` and `match_results.json`.

On 22 live cells (14 LTE 1800, 8 NR 3500), CNN-LSTM beats LSTM, ConvLSTM and ARIMA, as in the paper's Table I, and the per-cell ARENA networks beat persistence on 22 of 22.

## Data

| Dataset | Used for | Licence |
|---|---|---|
| Telecom Italia Milan, [O-RAN SC copy](https://lf-o-ran-sc.atlassian.net/wiki/spaces/SIM/pages/13435002/Simulated+datasets) of [doi:10.7910/DVN/EGZHFV](https://doi.org/10.7910/DVN/EGZHFV) | Match forecaster | ODbL 1.0 |
| Live 2G/4G/5G counters, [Zenodo 17815388](https://zenodo.org/records/17815388) | Table I, per-cell networks | CC BY 4.0 |
| Match dates, kick-offs, attendances: Wikipedia 2013-14 [Milan](https://en.wikipedia.org/wiki/2013%E2%80%9314_AC_Milan_season) and [Inter](https://en.wikipedia.org/wiki/2013%E2%80%9314_Inter_Milan_season) seasons, FBref (Ajax), ESPN (Italy-Germany: 49,000; Wikipedia says 40,000) | Event context | |

`data/` holds the reduced extracts. The Milan extract is a derived database and stays under ODbL 1.0.

## Differences from the paper

- Its operator traces are private, so public data is used. Its Table I and figures are not expected to match numerically.
- The deployed model is the paper's chosen CNN-LSTM with the autoencoder context code added, driven by match phases; it forecasts the change from the last measurement. The paper's 2D-CNN was compared with the earlier model only.
- BCO defaults to the two-point estimator (paper's ref. 28) with several probes per epoch and per-site local feedback. Eq. 10's one-point form is selectable and is unstable at this scale.
- Training augments matches with gain only loosely tied to attendance, noise, surges, arrival shifts, and time stretching, because cricket innings are longer than football halves.
- Not reproduced: walk-forward retraining.

## Limits

- The absolute user level is scaled to 40% share × 18% online; the model supplies timing, shape and zones.
- The policy comparison and the 22-site BCO ring are simulated, not field evidence.
- "Measured floor" was added after forecast-only provisioning with the earlier model did worse than reactive on the derby.
- The demo adds simulated step-to-step crowd variation (11.6%, measured in the real matches), because time stretching smooths a real crowd.
- Keeping every cell awake still gives the fewest overloads; the forecast's benefit is fewer cells awake.
- CoW tilt is displayed but does not change simulated capacity.
- No public cricket-stadium or Airtel counters exist, so this is trained on football and must be retrained on Airtel counters before real use.

## Run it

    python -m venv .venv
    .venv\Scripts\pip install -r requirements.txt
    python -m http.server 8765 --directory docs      # website only
    python -m pytest -q tests
    python scripts/03_train_cells.py                 # ~40 min CPU
    python scripts/04_train_match.py                 # ~20 min CPU, earlier model
    python scripts/05_export_cells.py
    python scripts/06_retrain.py                     # ~25 min CPU, live progress, resumable
    python scripts/07_export_site.py                 # models -> docs/

`scripts/01` and `02` rebuild `data/` from the raw sources (1.3 GB Milan; put Zenodo's Dataset_03.zip at `data_raw/z_Dataset_03.zip`).
`docs/index.html` also opens directly from disk, without internet.

GitHub Pages: Settings → Pages → Deploy from a branch → `main`, `/docs`.
