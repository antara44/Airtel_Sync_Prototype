"""Deck slide 5: CNN-LSTM predictive provisioning, trained on 6 San Siro matches, held-out backtest on 4.
GATE, fixed before any test result was seen. Go live only if, on the held-out matches,
 (1) MAE beats persistence, (2) MAE beats the ordinary-day profile, and
 (3) median error of the break-epoch forecast made 1 h ahead is <= 25 %.
The attendance-scaled template is also reported as the strongest simple competitor; not part of the gate."""
import base64, json, pathlib, sys
import numpy as np, torch
from torch import nn
R = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R))
from arena import match as M
from arena.models import ArenaNet, MatchForecaster, SAE
torch.set_num_threads(8)
ms, z, base, zones = M.load()
train = [m for m in ms if m["t0"] < M.SPLIT]
test = [m for m in ms if m["t0"] >= M.SPLIT]
assert len(train) == 6 and len(test) == 4
print({k: len(v) for k, v in zones.items()}, zones)
EV = {m["name"]: M.event(m, z, base) for m in ms}
scale = np.max([EV[m["name"]][1].max(0) for m in train], axis=0)


def dataset(sel, n_aug, rng):
    Xs, Ys, Cs = [], [], []
    for m in sel:
        mins, y, b = EV[m["name"]]
        for k in range(n_aug + 1):
            if k == 0:
                mi, yy, bb, dur, att = mins, y, b, M.FOOT, m["att"]
            else:   # paper IV-A: the pattern repeats "with a gain factor dependent on the number of attendees"
                g = rng.uniform(.4, 3.) * 44000 / m["att"] if rng.random() < .5 else rng.uniform(.5, 2.)
                att = m["att"] * g
                if att > 130_000: g *= 130_000 / att; att = 130_000
                dur = (rng.uniform(40, 230), rng.uniform(15, 60), rng.uniform(40, 230)) if k % 2 else M.FOOT
                mi, yy, bb = M.warp(y, b, mins, dur) if k % 2 else (mins, y, b)
                yy = bb + (yy - bb) * g
            X, Y = M.windows(M.channels(yy, bb, mi, dur, att, scale), yy, scale)
            Xs.append(X); Ys.append(Y); Cs.append(np.repeat(M.context(att, m["comp"], m["t0"])[None], len(X), 0))
    # ordinary days teach the model what "no match" looks like
    for d in ("2013-11-05", "2013-11-13", "2013-11-17", "2013-11-20", "2013-11-30"):
        import pandas as pd
        t = pd.date_range(d + " 12:00", periods=44, freq="15min")
        y, b = z.loc[t].values, base.loc[t].values
        X, Y = M.windows(M.channels(y, b, np.full(44, -9999.), M.FOOT, 0, scale), y, scale)
        Xs.append(X); Ys.append(Y); Cs.append(np.zeros((len(X), 6)))
    f = lambda v: torch.tensor(np.concatenate(v), dtype=torch.float32)
    return f(Xs), f(Ys), f(Cs)


def fit_sae(C, seed):
    torch.manual_seed(seed)
    s = SAE(6); o = torch.optim.Adam(s.parameters(), 1e-2)
    U = torch.unique(C, dim=0)
    for _ in range(400):
        r, zc = s(U); l = nn.functional.mse_loss(r, U) + 1e-3 * zc.abs().mean()
        o.zero_grad(); l.backward(); o.step()
    return s


class Arena2D(nn.Module):          # VI-B network on the same windows, for comparison
    def __init__(s, c):
        super().__init__(); s.n = ArenaNet(c, M.PAST + M.TAU, M.TAU * 2, 1)
    def forward(s, x, code): return s.n(x, code).view(-1, M.TAU, 2)


def fit(sel, kind, n_aug, epochs, seed=0):
    X, Y, C = dataset(sel, n_aug, np.random.default_rng(seed))
    sae = fit_sae(C, seed)
    with torch.no_grad(): code = sae.e(C)
    torch.manual_seed(seed)
    net = MatchForecaster(X.shape[1]) if kind == "CNN-LSTM" else Arena2D(X.shape[1])
    lr = 1e-3 if kind == "CNN-LSTM" else 1e-4
    o = torch.optim.Adam(net.parameters(), lr)
    for ep in range(epochs):
        net.train()
        for g in o.param_groups: g["lr"] = lr * (1 if ep < epochs * .7 else .2)
        for ix in torch.randperm(len(X)).split(128):
            l = nn.functional.mse_loss(net(X[ix], code[ix]), Y[ix])
            o.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); o.step()
    return net.eval(), sae


def predict(model, m):
    net, sae = model
    mins, y, b = EV[m["name"]]
    X, Y = M.windows(M.channels(y, b, mins, M.FOOT, m["att"], scale), y, scale)
    c = torch.tensor(M.context(m["att"], m["comp"], m["t0"])[None], dtype=torch.float32)
    with torch.no_grad():
        p = net(torch.tensor(X, dtype=torch.float32), sae.e(c).expand(len(X), 1)).numpy()
    return np.maximum(p, 0) * scale, Y * scale, X


def template(sel, m):
    num = np.mean([(EV[t["name"]][1] - EV[t["name"]][2]) / t["att"] for t in sel], axis=0)
    _, y, b = EV[m["name"]]
    return b + num * m["att"]


def score(p, y):
    return float(np.abs(p - y).sum() / np.abs(y).sum() * 100)        # WAPE %


def compare(sel, hold, models):
    out = {}
    for m in hold:
        mins, y, b = EV[m["name"]]
        T = template(sel, m); r = {}
        for k, mod in models.items():
            p, Y, X = predict(mod, m); r[k] = p
        org = np.arange(M.PAST, len(y) - M.TAU + 1)
        Y = np.stack([y[i:i + M.TAU] for i in org])
        r["Persistence"] = np.stack([np.repeat(y[i - 1:i], M.TAU, 0) for i in org])
        r["Ordinary-day profile"] = np.stack([b[i:i + M.TAU] for i in org])
        r["Attendance template"] = np.stack([T[i:i + M.TAU] for i in org])
        bi = int(np.argmax(M.phases(mins, M.FOOT)[2]))               # break epoch
        o = bi - 4 - M.PAST; assert o >= 0
        #                                          # forecast issued 4 epochs earlier
        out[m["name"]] = {k: dict(wape=score(v, Y), wape_1=score(v[:, 0], Y[:, 0]), wape_4=score(v[:, 3], Y[:, 3]),
                                  brk=float((v[o, 4].sum() / y[bi].sum() - 1) * 100)) for k, v in r.items()}
    return out


def mean(d, k, f): return float(np.mean([v[k][f] for v in d.values()]))


if __name__ == "__main__":
    (R / "artifacts").mkdir(exist_ok=True)
    res = dict(zones={k: [int(i) for i in v] for k, v in zones.items()}, scale=scale.tolist(),
               split=dict(train=[m["name"] for m in train], test=[m["name"] for m in test]), cv=[])
    # ---- tuning by leave-one-match-out on the 6 training matches only ----
    best = None
    for n_aug, ep in ((0, 60), (12, 12), (30, 8), (30, 14)):
        w, br = [], []
        for h in train:
            sel = [t for t in train if t is not h]
            c = compare(sel, [h], {"CNN-LSTM": fit(sel, "CNN-LSTM", n_aug, ep)})
            w.append(c[h["name"]]["CNN-LSTM"]["wape"]); br.append(abs(c[h["name"]]["CNN-LSTM"]["brk"]))
        r = dict(aug=n_aug, epochs=ep, wape=float(np.mean(w)), brk=float(np.median(br)))
        res["cv"].append(r); print(r, flush=True)
        if best is None or r["wape"] < best["wape"]: best = r
    res["chosen"] = best
    final = fit(train, "CNN-LSTM", best["aug"], best["epochs"])
    a2d = fit(train, "ARENA 2D-CNN", best["aug"], 50 if best["aug"] < 5 else 20)
    res["test"] = compare(train, test, {"CNN-LSTM": final, "ARENA 2D-CNN": a2d})
    T = res["test"]
    res["summary"] = {k: {f: mean(T, k, f) for f in ("wape", "wape_1", "wape_4")} | {"brk": float(np.median([abs(v[k]["brk"]) for v in T.values()]))}
                      for k in next(iter(T.values()))}
    S = res["summary"]
    res["gate"] = dict(beats_persistence=S["CNN-LSTM"]["wape"] < S["Persistence"]["wape"],
                       beats_profile=S["CNN-LSTM"]["wape"] < S["Ordinary-day profile"]["wape"],
                       break_error_ok=S["CNN-LSTM"]["brk"] <= 25)
    res["gate"]["pass"] = all(res["gate"].values())
    json.dump(res, open(R / "artifacts" / "match_results.json", "w"), indent=1)
    net, sae = final
    torch.save(dict(net=net.state_dict(), sae=sae.state_dict(), scale=scale), R / "artifacts" / "match_model.pt")
    print(json.dumps(S, indent=1)); print(res["gate"])
    print({n: round(v["CNN-LSTM"]["brk"], 1) for n, v in T.items()})
    # ---- export for the browser ----
    W, buf = {}, b""
    for pre, sd in (("net.", net.state_dict()), ("sae.", sae.e.state_dict())):
        for k, v in sd.items():
            W[pre + k] = [len(buf) // 4, list(v.shape)]; buf += v.numpy().astype("<f4").tobytes()
    web = R / "docs"; web.mkdir(exist_ok=True)
    ev = {n: dict(mins=e[0].tolist(), y=e[1].round(2).tolist(), b=e[2].round(2).tolist()) for n, e in EV.items()}
    p, _, X = predict(final, test[-1])
    c = M.context(test[-1]["att"], test[-1]["comp"], test[-1]["t0"])
    parity = dict(x=X[5].tolist(), c=c.tolist(), y=(p[5] / scale).tolist())
    meta = dict(weights=W, scale=scale.tolist(), past=M.PAST, tau=M.TAU, att=M.ATT, foot=M.FOOT, events=ev, parity=parity,
                matches=[{k: v for k, v in m.items() if k != "t0"} | dict(test=m["t0"] >= M.SPLIT, wknd=bool(m["t0"].dayofweek >= 5)) for m in ms], results=res)
    lc = R / "artifacts" / "live_cells.json"
    if lc.exists(): meta["cells"] = json.load(open(lc))
    (web / "model.js").write_text("window.MODEL=" + json.dumps(meta) + ";\nwindow.MODEL.bin='" + base64.b64encode(buf).decode() + "';\n")
    print("exported", len(buf) // 4, "weights")
