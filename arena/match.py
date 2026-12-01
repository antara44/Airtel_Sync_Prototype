"""San Siro match windows: features, augmentation. Phases are expressed on the match clock, so the
same network can be driven by a cricket schedule (innings 1 / innings break / innings 2)."""
import json
import pathlib
import numpy as np
import pandas as pd

R = pathlib.Path(__file__).resolve().parents[1]
PAST, TAU, ATT = 16, 8, 80_000
START = -480                                     # minutes; leaves 4 h of history before the first pre-match forecast
SPLIT = pd.Timestamp("2013-12-05")               # 6 train matches before, 4 held out after
FOOT = (47, 15, 48)                              # minutes: half 1, break, half 2


def load():
    m = json.load(open(R / "data" / "matches.json"))
    for x in m:
        x["t0"] = pd.Timestamp(x["date"] + " " + x["ko"])
    s = pd.read_csv(R / "data" / "sansiro_squares_15min.csv.gz", index_col=0, parse_dates=True)
    s.columns = s.columns.astype(int)
    day = pd.Series(s.index.normalize(), s.index)
    mdays = {x["t0"].normalize() for x in m}
    train = s[(s.index < SPLIT)]
    ordinary = train[~day[train.index].isin(mdays).values]
    ev = pd.concat([train[x["t0"] - pd.Timedelta("45min"): x["t0"] + pd.Timedelta("135min")] for x in m if x["t0"] < SPLIT])
    ctl = ordinary.between_time("20:00", "23:00").mean()
    ratio = ev.mean() / ctl
    zones = dict(bowl=list(ratio[ratio > 7].index), outside=list(ratio[(ratio > 2.3) & (ratio <= 7)].index))
    z = pd.DataFrame({k: s[v].sum(axis=1) for k, v in zones.items()})
    key = lambda i: (i.dayofweek >= 5) * 96 + i.hour * 4 + i.minute // 15
    o = z.loc[ordinary.index]
    prof = o.groupby(key(o.index)).mean()
    base = pd.DataFrame(prof.loc[key(z.index)].values, index=z.index, columns=z.columns)
    return m, z, base, zones


def phases(mins, dur):
    """mins: start minute of each 15-min epoch relative to the match start. -> (5, n) coverage channels."""
    mins = np.asarray(mins, float)
    a, b, c = dur
    cov = lambda lo, hi: np.clip(np.minimum(mins + 15, hi) - np.maximum(mins, lo), 0, 15) / 15
    e = a + b + c
    pre = cov(-180, 0) * np.clip(1 + mins / 180, 0, 1)
    post = cov(e, e + 180) * np.clip(1 - (mins - e) / 180, 0, 1)
    return np.stack([pre, cov(0, a), cov(a, a + b), cov(a + b, e), post])


def context(att, comp, t0):
    return np.array([att / ATT, comp == "league", comp == "cup", comp == "international",
                     t0.dayofweek >= 5, t0.hour / 24], float)


def warp(y, base, mins, dur):
    """Re-time a football event to durations `dur` (rates are interpolated, not summed)."""
    a, b, c = FOOT
    e = a + b + c
    src = np.array([START, 0, a, a + b, e, e + 180])
    d0, d1, d2 = dur
    dst = np.array([START, 0, d0, d0 + d1, d0 + d1 + d2, d0 + d1 + d2 + 180])
    new = np.arange(START, dst[-1] - 7.5, 15)
    at = np.interp(new + 7.5, dst, src)
    ex = np.stack([np.interp(at, mins + 7.5, (y - base)[:, k]) for k in range(y.shape[1])], 1)
    b0 = np.stack([np.interp(np.minimum(new, mins[-1]), mins, base[:, k]) for k in range(y.shape[1])], 1)
    return new, np.maximum(b0 + ex, 0), b0


def event(m, z, base):
    t = pd.date_range(m["t0"] - pd.Timedelta(minutes=-START), m["t0"] + pd.Timedelta("289min"), freq="15min")
    return np.arange(len(t)) * 15. + START, z.loc[t].values, base.loc[t].values


def channels(y, base, mins, dur, att, scale):
    """(11, n): 2 observed, 2 ordinary-day, 5 phases, event size, (past mask added per window)."""
    p = phases(mins, dur)
    on = (p.sum(0) > 0) * att / ATT
    return np.concatenate([(y / scale).T, (base / scale).T, p, on[None]])


def windows(ch, y, scale):
    X, Y = [], []
    n = ch.shape[1]
    for i in range(PAST, n - TAU + 1):
        w = ch[:, i - PAST:i + TAU].copy()
        w[:2, PAST:] = 0
        mask = np.zeros((1, PAST + TAU))
        mask[0, :PAST] = 1
        X.append(np.concatenate([w, mask]))
        Y.append((y / scale)[i:i + TAU])
    return np.array(X), np.array(Y)
