# Airtel_Sync_Prototype

Team SpectrumSync, Airtel SYNC 2026, Network Track, Case 1 "Stadium Surge".

The intelligence layer: **CNN-LSTM predictive provisioning + Bandit Convex Optimisation**, following ARENA (Zanzi et al., [arXiv:2010.09467](https://arxiv.org/abs/2010.09467)). The website in `docs/` runs the trained network in the browser, with no server.

## Results

Held-out test: 4 San Siro matches never used in training or tuning. Weighted absolute error over the 2 h window.

| Model | 2 h window | 15 min ahead | Break error (median) |
|---|---|---|---|
| CNN-LSTM (deployed) | 29.7% | 24.0% | 10.7% |
| ARENA 2D-CNN | 28.2% | 20.7% | 5.1% |
| Persistence | 55.7% | 21.1% | 9.3% |
| Attendance-scaled template | 33.4% | 33.4% | 16.7% |
| Ordinary-day profile | 72.1% | 71.6% | 87.5% |

The go-live gate (beat persistence and the ordinary-day profile over the window; median break error ≤ 25%) was written before the test was scored, and **passes**. Persistence is better 15 minutes ahead, and slightly better on the break.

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
- The deployed model is the paper's chosen CNN-LSTM with the autoencoder context code added, driven by match phases. The paper's 2D-CNN is trained as a comparison.
- BCO defaults to the two-point estimator (paper's ref. 28) with several probes per epoch and per-site local feedback. Eq. 10's one-point form is selectable and is unstable at this scale.
- Training augments matches by attendance gain (Section IV-A) and by time stretching, because cricket innings are longer than football halves.
- Not reproduced: walk-forward retraining.

## Limits

- The absolute user level is scaled to 40% share × 18% online; the model supplies timing, shape and zones.
- The policy comparison and the 22-site BCO ring are simulated, not field evidence.
- "Measured floor" was added after forecast-only provisioning did worse than reactive on the derby.
- CoW tilt is displayed but does not change simulated capacity.
- No public cricket-stadium or Airtel counters exist, so this is trained on football and must be retrained on Airtel counters before real use.

## Run it

    python -m venv .venv
    .venv\Scripts\pip install -r requirements.txt
    python -m http.server 8765 --directory docs      # website only
    python -m pytest -q tests
    python scripts/03_train_cells.py                 # ~40 min CPU
    python scripts/04_train_match.py                 # ~20 min CPU, also exports docs/model.js
    python scripts/05_export_cells.py

`scripts/01` and `02` rebuild `data/` from the raw sources (1.3 GB Milan; put Zenodo's Dataset_03.zip at `data_raw/z_Dataset_03.zip`).
`docs/index.html` also opens directly from disk, without internet.

GitHub Pages: Settings → Pages → Deploy from a branch → `main`, `/docs`.
