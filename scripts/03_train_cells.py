"""Paper VI-A and VI-B on 22 real 15-min live cells (Zenodo 17815388).
A. Table I: LSTM / CNN-LSTM / ConvLSTM / ARIMA(5,1,0); 6 days in, next day out; 60/40 in time.
B. ArenaNet, one per cell: users, DL volume, QoS -> users and RB utilisation for the next 8 epochs.
C. n-tilde: users that saturate a cell in ordinary use (input to Eq 12)."""
import json, pathlib, sys, time, warnings
import numpy as np, pandas as pd, torch
from torch import nn
R = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R))
from arena.models import ArenaNet, CNNLSTMNet, ConvLSTMNet, LSTMNet
warnings.filterwarnings("ignore")
torch.set_num_threads(8)

d = pd.read_csv(R / "data" / "live_cells_15min.csv.gz", parse_dates=["Timestamp"])
full = pd.date_range(d.Timestamp.min().ceil("D"), d.Timestamp.max().floor("D"), freq="15min")[:-1]
T = len(full) // 96 * 96
full = full[:T]
X = {}
for c, g in d.groupby("cell"):
    X[c] = g.set_index("Timestamp")[["users", "vol", "act", "rb"]].reindex(full).interpolate(limit_direction="both").fillna(0)
cells = sorted(X)
days, cut = T // 96, int(T // 96 * .6)
print(len(cells), "cells", days, "days; train days", cut)

# ---------- A ----------
def windows(a, lo, hi):      # targets = days lo..hi-1, inputs = the 6 days before
    a = a.reshape(-1, 96)
    return np.stack([a[k - 6:k] for k in range(lo, hi)]), np.stack([a[k] for k in range(lo, hi)])

mx = {c: X[c].users.values[:cut * 96].max() for c in cells}
tr = [windows(X[c].users.values / mx[c], 6, cut) for c in cells]
te = [windows(X[c].users.values / mx[c], cut, days) for c in cells]
xa, ya = (torch.tensor(np.concatenate(v), dtype=torch.float32) for v in zip(*tr))
xb, yb = (torch.tensor(np.concatenate(v), dtype=torch.float32) for v in zip(*te))
res = {"meta": dict(cells=len(cells), days=days, train_days=cut), "table1": []}
for J, F in ((200, 64), (300, 128), (400, 256)):
    for M in (LSTMNet, CNNLSTMNet, ConvLSTMNet):
        torch.manual_seed(0); t0 = time.time()
        m = M(6, J, F); opt = torch.optim.Adam(m.parameters(), 1e-3)
        for ep in range(12):
            for ix in torch.randperm(len(xa)).split(64):
                opt.zero_grad(); l = nn.functional.mse_loss(m(xa[ix]), ya[ix]); l.backward(); opt.step()
        with torch.no_grad():
            e = torch.cat([m(b) for b in xb.split(128)]) - yb
        r = dict(model=M.__name__[:-3], J=J, F=F, mse=float((e ** 2).mean()), max_abs=float(e.abs().amax(1).mean()))
        res["table1"].append(r); print(r, round(time.time() - t0), "s", flush=True)
from statsmodels.tsa.arima.model import ARIMA
err = []
for c in cells[::3]:
    a = X[c].users.values / mx[c]
    for k in range(cut, days, 8):
        err.append(ARIMA(a[(k - 6) * 96:k * 96], order=(5, 1, 0)).fit().forecast(96) - a[k * 96:(k + 1) * 96])
err = np.array(err)
res["table1"].append(dict(model="ARIMA", J=0, F=0, mse=float((err ** 2).mean()), max_abs=float(np.abs(err).max(1).mean())))
e = (xb[:, -1] - yb)
res["table1"].append(dict(model="Yesterday (naive)", J=0, F=0, mse=float((e ** 2).mean()), max_abs=float(e.abs().amax(1).mean())))
print(res["table1"][-2:], flush=True)

# ---------- B, C ----------
TAU = 8
res["cells"] = []
for c in cells:
    v = X[c].copy()
    v["qos"] = np.where(v.act > 0, v.vol * 8 / 900 / v.act.clip(lower=1), 0)        # Mbps per active user
    f = v[["users", "vol", "qos"]].values; y = np.stack([v.users.values, v.rb.values], 1)
    n = cut * 96
    fm, ym = f[:n].max(0) + 1e-9, np.array([y[:n, 0].max() + 1e-9, 100.])
    f, yn = f / fm, y / ym
    idx = np.arange(TAU, T - TAU)
    A = torch.tensor(np.stack([f[i - TAU:i].T for i in idx]), dtype=torch.float32)
    B = torch.tensor(np.stack([yn[i:i + TAU].T.ravel() for i in idx]), dtype=torch.float32)
    k = int((idx + TAU <= n).sum())
    k2 = int((idx < n + TAU).sum())
    torch.manual_seed(0)
    m = ArenaNet(3, TAU, 2 * TAU); opt = torch.optim.Adam(m.parameters(), 1e-4)
    for ep in range(50):
        m.train()
        for ix in torch.randperm(k).split(128):
            opt.zero_grad(); l = nn.functional.mse_loss(m(A[ix]), B[ix]); l.backward(); opt.step()
    m.eval()
    with torch.no_grad():
        p = torch.cat([m(b) for b in A[k2:].split(512)])
    e = (p - B[k2:]).numpy()
    last = np.concatenate([np.repeat(yn[idx[k2:] - 1][:, [0]], TAU, 1), np.repeat(yn[idx[k2:] - 1][:, [1]], TAU, 1)], 1)
    en = last - B[k2:].numpy()
    # C: RB% = a + b * users on ordinary operation (below the cell's 99th percentile load)
    u, rb = y[:n, 0], y[:n, 1]
    ok = rb < np.quantile(rb, .99)
    b1, a1 = np.polyfit(u[ok], rb[ok], 1)
    r = dict(cell=c, mse=float((e ** 2).mean()), mse_persist=float((en ** 2).mean()),
             mae_rb=float(np.abs(e[:, TAU:]).mean() * 100), mae_rb_persist=float(np.abs(en[:, TAU:]).mean() * 100),
             n_tilde=float((100 - a1) / b1) if b1 > 0 else None, slope=float(b1), intercept=float(a1),
             r2=float(np.corrcoef(u, rb)[0, 1] ** 2))
    res["cells"].append(r); print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
json.dump(res, open(R / "artifacts" / "live_cells.json", "w"), indent=1)
