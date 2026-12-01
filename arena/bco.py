"""Bandit Convex Optimisation, Section V-C.
Primal: x <- P[x - a * g_hat]             (Eq 10), g_hat built from measured values only
Dual:   lam <- [lam + mu * shortfall(x)]+ (Eq 11), shortfall = observed QoS violation
The learner never sees demand. mode="one" is Eq 10's one-point estimate. The default "two" uses
the two-evaluation estimate of the paper's ref [28] (Duchi et al.): a match has only ~30 epochs.
Each 15-min epoch holds K short probe pairs, averaged before the single retune.
"""
import numpy as np


class BCO:
    def __init__(s, n, lo=-1., hi=1., a=.12, mu=.1, delta=.15, nb=3, K=6, hor=6, mode="two", seed=0):
        s.n, s.lo, s.hi, s.a, s.mu, s.delta, s.nb, s.K, s.hor, s.mode = n, lo, hi, a, mu, delta, nb, K, hor, mode
        s.x = np.zeros(n)
        s.lam = np.zeros(n)
        s.t = 0
        s.r = np.random.default_rng(seed)

    def step(s, measure):
        """measure(x) -> (per-cell cost, per-cell shortfall). Each cell's estimate uses only what it
        and its ring neighbours measured: same expectation, far lower variance than one global sum."""
        x = np.clip(s.x, s.lo + s.delta, s.hi - s.delta)     # shrunk set keeps the probe feasible
        g, q = np.zeros(s.n), np.zeros(s.n)
        for _ in range(s.K):
            u = s.r.choice([-1., 1.], s.n)
            c1, q1 = measure(x + s.delta * u)
            L, qq = c1 + s.lam * q1, q1
            if s.mode == "two":
                c2, q2 = measure(x - s.delta * u)
                L, qq = (L - c2 - s.lam * q2) / 2, (q1 + q2) / 2
            g += sum(np.roll(L, k) for k in range(-s.nb, s.nb + 1)) / s.delta * u / s.K
            q += qq / s.K
        s.t += 1
        step = s.a / (1 + s.t / s.hor) ** .5
        x = x - step * np.clip(g, -1, 1)
        x = x - x.mean()                                     # a common offset moves nobody
        s.x = np.clip(x, s.lo + s.delta, s.hi - s.delta)
        s.lam = np.clip(s.lam + s.mu * q, 0, 10)
        return s.x


class Plant:
    """What the bandit acts on. Cells sit round a ring; each user picks the cell with the best
    coverage + offset/power bias x. Returns measured quantities only."""
    def __init__(s, pos, cap, hot, temp=.6, width=.06):
        s.pos, s.cap, s.temp, s.width = np.asarray(pos, float), np.asarray(cap, float), temp, width
        s.hot = np.asarray(hot, float)                       # demand per angular bin, Gbps

    def load(s, x):
        ang = np.arange(len(s.hot)) / len(s.hot)
        d = np.abs(ang[:, None] - s.pos[None])
        d = np.minimum(d, 1 - d)
        w = np.exp(-(d / s.width) ** 2 / 2 + x[None] / s.temp)
        w /= w.sum(1, keepdims=True)
        return (w * s.hot[:, None]).sum(0) / s.cap

    def measure(s, x):
        l = s.load(x)
        short = np.maximum(0, 1 - 1 / np.maximum(l, 1e-9))   # unserved share
        return l ** 2 * s.cap / s.cap.mean(), short
