"""Retrain the match forecaster so that it reacts to live measurements. Live progress in the terminal.

    python scripts/06_retrain.py            run, or resume an interrupted run
    python scripts/06_retrain.py --fresh    archive the old run and start again
    python scripts/06_retrain.py --quick    two-minute check of the whole pipeline (separate folder)

Everything goes to runs/retrain/ and is saved after every epoch. The deployed model (artifacts/,
docs/) is never modified by this script.

PROTOCOL, fixed before the first run
 1. Choose one of three configurations by leave-one-match-out on the 6 original training matches.
 2. Leave-one-match-out over all 10 matches with that configuration. In every fold the held-out match is
    excluded from zone selection, scaling and training. The 4 matches of the first backtest have been
    looked at before, so this is cross-validation, not a fresh test; the 6 tuning matches also took part
    in step 1. Ordinary-day profiles use all non-match days, including later ones.
 3. Fit the final model on all 10 matches.
GATE, all required, on the 10 held-out predictions
 G1 2 h error below persistence            G2 2 h error below the ordinary-day profile
 G3 2 h error below the attendance template
 G4 median break error, 1 h ahead, <= 25 %
 G5 sustained +20 % in the last hour moves the 15 min forecast by at least half of that (median)
 G6 the same moves the 1 h forecast by at least 30 % of that (median)
Reported but not required: beating persistence 15 min ahead.
"""
import argparse, ctypes, datetime as dt, hashlib, json, os, pathlib, sys, time, traceback
import numpy as np, pandas as pd, torch
from torch import nn
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.progress import BarColumn, Progress, TextColumn
from rich.table import Table
from rich.text import Text

R = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R))
from arena import match as M
from arena.models import MatchForecaster, SAE

ap = argparse.ArgumentParser()
ap.add_argument("--fresh", action="store_true")
ap.add_argument("--quick", action="store_true")
A = ap.parse_args()
torch.set_num_threads(max(1, min(8, (os.cpu_count() or 4) - 1)))

EPOCHS, N_AUG, BATCH, LR = (2, 2, 128, 1e-3) if A.quick else (40, 24, 128, 1e-3)
CONFIGS = {
    # name: residual = forecast the change from the last measurement; strength scales noise and surges
    "direct": dict(residual=False, strength=1.0),
    "residual": dict(residual=True, strength=1.0),
    "residual-strong": dict(residual=True, strength=1.6),
}
OUT = R / "runs" / ("retrain_quick" if A.quick else "retrain")
(OUT / "checkpoints").mkdir(parents=True, exist_ok=True) if not A.fresh else None
if A.fresh:
    if OUT.exists():
        OUT.rename(OUT.with_name(OUT.name + "_old_" + dt.datetime.now().strftime("%Y%m%d_%H%M%S")))
    (OUT / "checkpoints").mkdir(parents=True)

SETUP = dict(epochs=EPOCHS, n_aug=N_AUG, batch=BATCH, lr=LR, configs=CONFIGS,
             code=hashlib.sha256(b"".join(p.read_bytes().replace(b"\r\n", b"\n") for p in (
                 pathlib.Path(__file__), R / "arena" / "match.py", R / "arena" / "models.py"))).hexdigest()[:12])


# ---------------------------------------------------------------- saving
def save_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf8")
    os.replace(tmp, path)


def save_pt(path, obj):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def append(name, obj):
    with open(OUT / name, "a", encoding="utf8") as f:
        f.write(json.dumps(obj) + "\n")


# ---------------------------------------------------------------- data
ms = json.load(open(R / "data" / "matches.json"))
for m in ms:
    m["t0"] = pd.Timestamp(m["date"] + " " + m["ko"])
ORIG6 = [m for m in ms if m["t0"] < M.SPLIT]
SQ = pd.read_csv(R / "data" / "sansiro_squares_15min.csv.gz", index_col=0, parse_dates=True)
SQ.columns = SQ.columns.astype(int)
MD = {m["t0"].normalize() for m in ms}
ORD = SQ[~pd.Series(SQ.index.normalize(), SQ.index).isin(MD).values & (SQ.index < pd.Timestamp("2013-12-23"))]
QUIET = ["2013-11-05", "2013-11-13", "2013-11-17", "2013-11-20", "2013-11-30", "2013-12-10", "2013-12-14"]


class Fold:
    """Zones, ordinary profile and scale computed without the held-out match."""
    def __init__(s, sel):
        s.sel = sel
        ev = pd.concat([SQ[m["t0"] - pd.Timedelta("45min"): m["t0"] + pd.Timedelta("135min")] for m in sel])
        ratio = ev.mean() / ORD.between_time("20:00", "23:00").mean()
        s.zones = dict(bowl=[int(i) for i in ratio[ratio > 7].index],
                       outside=[int(i) for i in ratio[(ratio > 2.3) & (ratio <= 7)].index])
        assert all(s.zones.values()), "a zone is empty"
        s.z = pd.DataFrame({k: SQ[v].sum(axis=1) for k, v in s.zones.items()})
        key = lambda i: (i.day_of_week >= 5) * 96 + i.hour * 4 + i.minute // 15
        o = s.z.loc[ORD.index]
        prof = o.groupby(key(o.index)).mean()
        s.base = pd.DataFrame(prof.loc[key(s.z.index)].values, index=s.z.index, columns=s.z.columns)
        s.ev = {m["name"]: M.event(m, s.z, s.base) for m in ms}
        s.scale = np.max([s.ev[m["name"]][1].max(0) for m in sel], axis=0)

    def template(s, m):
        num = np.mean([(s.ev[t["name"]][1] - s.ev[t["name"]][2]) / t["att"] for t in s.sel], axis=0)
        return s.ev[m["name"]][2] + num * m["att"]


def disturb(ex, mins, rng, k):
    """Arrival-time shift, correlated noise and surges: things the clock and attendance cannot predict."""
    n = len(mins)
    s_all, s_pre = rng.uniform(-15, 15) * k, rng.uniform(-40, 40) * k
    shift = s_all + (s_pre - s_all) * np.clip(-mins / 60, 0, 1)
    ex = np.stack([np.interp(mins + shift, mins, ex[:, z]) for z in range(2)], 1)
    e = np.zeros((n, 2))
    for i in range(1, n):
        e[i] = .7 * e[i - 1] + rng.normal(0, .08 * k) + rng.normal(0, .05 * k, 2)
    f = np.exp(e)
    for _ in range(rng.integers(0, 3)):
        a, d = rng.integers(8, n - 2), rng.integers(1, 9)
        f[a:a + d] *= 1 + rng.uniform(-.35, .7) * min(k, 1.3)
    return ex * f


def dataset(fold, cfg, seed):
    rng = np.random.default_rng(seed)
    X, Y, C, Wt = [], [], [], []
    for m in fold.sel:
        mins, y, b = fold.ev[m["name"]]
        for k in range(N_AUG + 1):
            dur, mi, yy, bb, att = M.FOOT, mins, y, b, m["att"]
            if k:
                g = rng.uniform(.35, 2.4)
                if k % 2:
                    dur = (rng.uniform(40, 230), rng.uniform(15, 60), rng.uniform(40, 230))
                    mi, yy, bb = M.warp(y, b, mins, dur)
                yy = np.maximum(bb + disturb(yy - bb, mi, rng, cfg["strength"]) * g, 0)
                # the attendance the model is told is only a rough guide to the real crowd
                att = float(np.clip(m["att"] * g * np.exp(rng.normal(0, .3)), 5000, 130_000))
            x, t = M.windows(M.channels(yy, bb, mi, dur, att, fold.scale), yy, fold.scale)
            X.append(x); Y.append(t)
            C.append(np.repeat(M.context(att, m["comp"], m["t0"])[None], len(x), 0))
            Wt.append(np.full(len(x), 1 / ((yy / fold.scale).mean() + .05)))      # small crowds count too
    for d in QUIET:
        t = pd.date_range(d + " 12:00", periods=44, freq="15min")
        y, b = fold.z.loc[t].values, fold.base.loc[t].values
        x, q = M.windows(M.channels(y, b, np.full(44, -9999.), M.FOOT, 0, fold.scale), y, fold.scale)
        X.append(x); Y.append(q); C.append(np.zeros((len(x), 6))); Wt.append(np.full(len(x), 2.))
    f = lambda v: torch.tensor(np.concatenate(v), dtype=torch.float32)
    return f(X), f(Y), f(C), f(Wt)


def forward(net, x, code, residual):
    out = net(x, code)
    return out + x[:, :2, M.PAST - 1].unsqueeze(1) if residual else out


# ---------------------------------------------------------------- evaluation
def predict(net, sae, fold, m, cfg, y=None):
    mins, y0, b = fold.ev[m["name"]]
    y = y0 if y is None else y
    x, _ = M.windows(M.channels(y, b, mins, M.FOOT, m["att"], fold.scale), y, fold.scale)
    c = torch.tensor(M.context(m["att"], m["comp"], m["t0"])[None], dtype=torch.float32)
    with torch.no_grad():
        x = torch.tensor(x, dtype=torch.float32)
        p = forward(net, x, sae.e(c).expand(len(x), 1), cfg["residual"]).numpy()
    return np.maximum(p, 0) * fold.scale


def respond(net, sae, fold, m, cfg, k):
    """Raise the last k measurements by 20 %: what share of that appears in the forecast?"""
    mins, y, b = fold.ev[m["name"]]
    base = predict(net, sae, fold, m, cfg)
    r1, r4 = [], []
    for j in range(len(base)):
        i = j + M.PAST
        if not -60 <= mins[i] <= 110:
            continue
        y2 = y.copy(); y2[i - k:i] *= 1.2
        p = predict(net, sae, fold, m, cfg, y2)[j]
        rel = (p.sum(1) / np.maximum(base[j].sum(1), 1e-9) - 1) / .2
        r1.append(rel[0]); r4.append(rel[3])
    return float(np.median(r1)), float(np.median(r4))


def evaluate(net, sae, fold, m, cfg):
    net.eval()
    mins, y, b = fold.ev[m["name"]]
    T, org = fold.template(m), np.arange(M.PAST, len(y) - M.TAU + 1)
    Y = np.stack([y[i:i + M.TAU] for i in org])
    P = {"model": predict(net, sae, fold, m, cfg),
         "persistence": np.stack([np.repeat(y[i - 1:i], M.TAU, 0) for i in org]),
         "profile": np.stack([b[i:i + M.TAU] for i in org]),
         "template": np.stack([T[i:i + M.TAU] for i in org])}
    bi = int(np.argmax(M.phases(mins, M.FOOT)[2])); o = bi - 4 - M.PAST
    assert o >= 0
    wape = lambda p, q: float(np.abs(p - q).sum() / q.sum() * 100)
    s1, s4 = respond(net, sae, fold, m, cfg, 4)
    return dict(match=m["name"], att=m["att"],
                err={k: dict(h2=wape(p, Y), m15=wape(p[:, 0], Y[:, 0]), h1=wape(p[:, 3], Y[:, 3]),
                             brk=float((p[o, 4].sum() / y[bi].sum() - 1) * 100)) for k, p in P.items()},
                react15=s1, react60=s4, react15_single=respond(net, sae, fold, m, cfg, 1)[0])


# ---------------------------------------------------------------- terminal UI
def con_height():
    try:
        return os.get_terminal_size().lines
    except OSError:
        return 50


class UI:
    def __init__(s, jobs):
        s.jobs, s.done, s.t0, s.seen = jobs, 0, time.time(), 0
        s.stage, s.job, s.note = "", "", ""
        s.loss, s.rows, s.logs, s.gate = [], [], [], None
        s.ep, s.batch, s.batches, s.lr = 0, 0, 1, LR
        s.all = Progress(TextColumn("[bold]Whole run "), BarColumn(None), TextColumn("{task.percentage:>5.1f}%"), expand=True)
        s.cur = Progress(TextColumn("[bold]This model"), BarColumn(None, complete_style="red"), TextColumn("{task.percentage:>5.1f}%"), expand=True)
        s.a, s.c = s.all.add_task("", total=jobs * EPOCHS), s.cur.add_task("", total=EPOCHS)

    def log(s, t):
        line = f"{dt.datetime.now():%H:%M:%S}  {t}"
        s.logs = (s.logs + [line])[-4:]
        with open(OUT / "log.txt", "a", encoding="utf8") as f:
            f.write(f"{dt.date.today()} {line}\n")

    def spark(s):
        v = s.loss[-60:]
        if not v:
            return ""
        a, b = min(v), max(v)
        return "".join("▁▂▃▄▅▆▇█"[int((q - a) / (b - a + 1e-12) * 7)] for q in v)

    def __rich__(s):
        frac = s.ep + s.batch / max(1, s.batches)
        s.all.update(s.a, completed=min(s.jobs * EPOCHS, s.done * EPOCHS + (frac if s.done < s.jobs else 0)))
        s.cur.update(s.c, completed=min(EPOCHS, frac))
        el = time.time() - s.t0
        worked = s.done * EPOCHS + frac - s.seen
        left = (s.jobs * EPOCHS - s.done * EPOCHS - frac) * el / worked if worked > .5 and s.done < s.jobs else (0 if s.done >= s.jobs else None)
        hms = lambda q: str(dt.timedelta(seconds=int(q)))
        top = Text.assemble((s.stage + "\n", "bold red"), f"{s.job}\n",
                            f"Model {min(s.done + 1, s.jobs)}/{s.jobs}   epoch {min(s.ep + 1, EPOCHS)}/{EPOCHS}   batch {s.batch}/{s.batches}   "
                            f"elapsed {hms(el)}   left {'about ' + hms(left) if left is not None else 'estimating...'}")
        ls = Text.assemble("Training loss ", (f"{s.loss[-1]:.5f}" if s.loss else "-", "bold"), f"   {s.spark()}")
        t = Table(expand=True, header_style="bold", title="Held-out results (error over next 2 h; lower is better)", title_style="bold")
        for c, j in (("Run", "left"), ("Held-out match", "left"), ("Model", "right"), ("Last value", "right"), ("Template", "right"), ("15 min", "right"), ("Break", "right"), ("Reacts", "right")):
            t.add_column(c, justify=j, no_wrap=True)
        h = con_height()
        for st, r in s.rows[-max(2, min(12, h - (24 if s.gate is None else 34))):]:
            e = r["err"]; good = e["model"]["h2"] < min(e["persistence"]["h2"], e["template"]["h2"])
            t.add_row(st, r["match"], Text(f"{e['model']['h2']:.1f}%", "green" if good else "yellow"), f"{e['persistence']['h2']:.1f}%",
                      f"{e['template']['h2']:.1f}%", f"{e['model']['m15']:.1f}%", f"{e['model']['brk']:+.0f}%", f"{r['react15'] * 100:.0f}%")
        parts = [Panel(top, title="SpectrumSync retraining", border_style="red"), s.all, s.cur, ls, t]
        if s.gate:
            parts.append(Panel("\n".join(f"{'PASS' if ok else 'FAIL'}  {n}: {v}" for n, ok, v in s.gate), title="Gate", border_style="red"))
        parts += [Panel("\n".join(s.logs) or " ", title="Log", border_style="dim"),
                  Text(f"Saving after every epoch to {OUT.relative_to(R)}  |  Ctrl+C stops safely, rerun to resume", style="dim")]
        return Group(*parts)


# ---------------------------------------------------------------- training
def fit(ui, live, tag, sel, cfg, seed):
    """Train one model, resuming from its last saved epoch."""
    path = OUT / "checkpoints" / f"{tag}.pt"
    fold = Fold(sel)
    ui.ep, ui.batch, ui.loss = 0, 0, []
    ui.note = "preparing data"; live.refresh()
    X, Y, C, Wt = dataset(fold, cfg, seed)
    torch.manual_seed(seed)
    sae = SAE(6); net = MatchForecaster(X.shape[1])
    if cfg["residual"]:
        nn.init.zeros_(net.o.weight); nn.init.zeros_(net.o.bias)      # starts exactly as persistence
    opt = torch.optim.Adam(net.parameters(), LR)
    start = 0
    if path.exists():
        k = torch.load(path, weights_only=True)
        net.load_state_dict(k["net"]); sae.load_state_dict(k["sae"]); opt.load_state_dict(k["opt"])
        start, ui.loss = k["epoch"], list(k["loss"])
        if start:
            ui.log(f"{tag}: resumed at epoch {start}/{EPOCHS}")
    else:
        so, U = torch.optim.Adam(sae.parameters(), 1e-2), torch.unique(C, dim=0)
        for _ in range(400):
            r, zc = sae(U); l = nn.functional.mse_loss(r, U) + 1e-3 * zc.abs().mean()
            so.zero_grad(); l.backward(); so.step()
    with torch.no_grad():
        code = sae.e(C)
    ui.batches = int(np.ceil(len(X) / BATCH)); ui.ep = start
    for ep in range(start, EPOCHS):
        net.train(); t0, tot = time.time(), 0.
        g = torch.Generator().manual_seed(seed * 1000 + ep)              # same order after a resume
        lr = float(LR * (.02 + .98 * .5 * (1 + np.cos(np.pi * ep / EPOCHS))))
        for q in opt.param_groups:
            q["lr"] = lr
        for b, ix in enumerate(torch.randperm(len(X), generator=g).split(BATCH)):
            e = nn.functional.smooth_l1_loss(forward(net, X[ix], code[ix], cfg["residual"]), Y[ix], beta=.05, reduction="none")
            l = (e.mean((1, 2)) * Wt[ix]).mean()
            opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()
            tot += l.item() * len(ix); ui.batch = b + 1
            if not np.isfinite(tot):
                raise RuntimeError(f"{tag}: loss is not finite at epoch {ep + 1}")
        ui.loss.append(tot / len(X)); ui.ep, ui.batch = ep + 1, 0
        save_pt(path, dict(net=net.state_dict(), sae=sae.state_dict(), opt=opt.state_dict(), epoch=ep + 1, loss=ui.loss,
                           scale=torch.tensor(fold.scale), zones=fold.zones, cfg=cfg))
        append("epochs.jsonl", dict(tag=tag, epoch=ep + 1, loss=ui.loss[-1], lr=float(lr), seconds=round(time.time() - t0, 1)))
        save_json(OUT / "progress.json", dict(stage=ui.stage, job=ui.job, model=ui.done + 1, of=ui.jobs, epoch=ep + 1, epochs=EPOCHS,
                                               loss=ui.loss[-1], updated=f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}"))
    net.eval()
    return net, sae, fold


def run_fold(ui, live, res, group, sel, hold, cfg_name, seed):
    key = f"{group}|{cfg_name}|{hold['name']}"
    if key not in res["folds"]:
        tag = key.replace("|", "__").replace(" ", "-")
        ui.job = f"Configuration '{cfg_name}', holding out {hold['name']} ({hold['att']:,} fans)"
        net, sae, fold = fit(ui, live, tag, sel, CONFIGS[cfg_name], seed)
        res["folds"][key] = evaluate(net, sae, fold, hold, CONFIGS[cfg_name])
        save_json(OUT / "results.json", res)
        ui.log(f"{hold['name']}: model {res['folds'][key]['err']['model']['h2']:.1f}%, last value {res['folds'][key]['err']['persistence']['h2']:.1f}%, reacts {res['folds'][key]['react15'] * 100:.0f}%")
    ui.done += 1; ui.ep = ui.batch = 0
    ui.rows.append(({"direct": "tune A", "residual": "tune B", "residual-strong": "tune C"}[cfg_name] if group == "tune" else "all 10", res["folds"][key]))
    return res["folds"][key]


def main(ui, live, res):
    folds6, folds10 = ORIG6[:2] if A.quick else ORIG6, ms[-2:] if A.quick else ms
    ui.stage = "Stage 1 of 4: choosing a configuration (6 original training matches)"
    tune = {}
    for c in CONFIGS:
        rs = [run_fold(ui, live, res, "tune", [m for m in ORIG6 if m is not h], h, c, 1) for h in folds6]
        tune[c] = dict(h2=float(np.mean([r["err"]["model"]["h2"] for r in rs])), react15=float(np.median([r["react15"] for r in rs])))
        ui.log(f"configuration {c}: mean error {tune[c]['h2']:.1f}%, reacts {tune[c]['react15'] * 100:.0f}%")
    ok = [c for c in tune if tune[c]["react15"] >= .5] or list(tune)
    best = min(ok, key=lambda c: tune[c]["h2"])
    res["tuning"], res["chosen"] = tune, best
    save_json(OUT / "results.json", res); ui.log(f"chosen: {best}")

    ui.stage = "Stage 2 of 4: leave-one-match-out over all matches"
    rs = [run_fold(ui, live, res, "all", [m for m in ms if m is not h], h, best, 2) for h in folds10]

    ui.stage, ui.job = "Stage 3 of 4: final model on all 10 matches", f"Configuration '{best}'"
    net, sae, fold = fit(ui, live, "final", ms, CONFIGS[best], 3)
    ui.done += 1
    save_pt(OUT / "final_model.pt", dict(net=net.state_dict(), sae=sae.state_dict(), scale=torch.tensor(fold.scale), zones=fold.zones, cfg=CONFIGS[best]))

    ui.stage, ui.job = "Stage 4 of 4: gate and comparison with the current model", ""
    mean = lambda k, f: float(np.mean([r["err"][k][f] for r in rs]))
    med = lambda f: float(np.median([r[f] for r in rs]))
    S = {k: {f: mean(k, f) for f in ("h2", "m15", "h1")} | {"brk": float(np.median([abs(r["err"][k]["brk"]) for r in rs]))} for k in rs[0]["err"]}
    S["react15"], S["react60"], S["react15_single"] = med("react15"), med("react60"), med("react15_single")
    gate = [("G1 beats last value", S["model"]["h2"] < S["persistence"]["h2"], f"{S['model']['h2']:.1f}% vs {S['persistence']['h2']:.1f}%"),
            ("G2 beats ordinary day", S["model"]["h2"] < S["profile"]["h2"], f"vs {S['profile']['h2']:.1f}%"),
            ("G3 beats attendance template", S["model"]["h2"] < S["template"]["h2"], f"vs {S['template']['h2']:.1f}%"),
            ("G4 break error <= 25%", S["model"]["brk"] <= 25, f"{S['model']['brk']:.1f}%"),
            ("G5 reacts at 15 min >= 50%", S["react15"] >= .5, f"{S['react15'] * 100:.0f}%"),
            ("G6 reacts at 1 h >= 30%", S["react60"] >= .3, f"{S['react60'] * 100:.0f}%")]
    res["summary"], res["gate"] = S, [dict(name=n, ok=bool(o), value=v) for n, o, v in gate]
    res["gate_pass"] = all(o for _, o, _ in gate)
    # the current model, same reaction test, on its own four held-out matches
    k = torch.load(R / "artifacts" / "match_model.pt", weights_only=False)
    old, osae = MatchForecaster(11), SAE(6)
    old.load_state_dict(k["net"]); osae.load_state_dict(k["sae"]); old.eval()
    of = Fold(ORIG6)
    _, of.z, of.base, of.zones = M.load()
    of.ev = {m["name"]: M.event(m, of.z, of.base) for m in ms}; of.scale = np.asarray(k["scale"])
    o = [respond(old, osae, of, m, dict(residual=False), 4) for m in ms if m["t0"] >= M.SPLIT]
    res["current_model_reaction"] = dict(react15=float(np.median([q[0] for q in o])), react60=float(np.median([q[1] for q in o])))
    res["finished"] = f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}"
    save_json(OUT / "results.json", res)
    ui.gate = gate + [("(info) beats last value at 15 min", S["model"]["m15"] < S["persistence"]["m15"], f"{S['model']['m15']:.1f}% vs {S['persistence']['m15']:.1f}%"),
                      ("(info) reaction vs current model", S["react15"] > res["current_model_reaction"]["react15"], f"{S['react15'] * 100:.0f}% vs {res['current_model_reaction']['react15'] * 100:.0f}%")]
    ui.stage = "FINISHED: gate " + ("PASSED" if res["gate_pass"] else "NOT passed") + (" (quick check, numbers mean nothing)" if A.quick else "")
    ui.log("finished; results.json and final_model.pt saved")


if __name__ == "__main__":
    for st in (sys.stdout, sys.stderr):
        try:
            st.reconfigure(encoding="utf8")
        except Exception:
            pass
    con = Console()
    rp = OUT / "results.json"
    res = json.loads(rp.read_text(encoding="utf8")) if rp.exists() else dict(setup=SETUP, folds={})
    if res["setup"] != SETUP:
        con.print("[red]The script or settings changed since this run started, so results would be mixed.[/]\nRun again with --fresh (the old run is kept, renamed).")
        sys.exit(2)
    save_json(rp, res)
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)       # stay awake while this runs only
    n = 3 * 2 + 2 + 1 if A.quick else 3 * 6 + 10 + 1
    ui = UI(n); ui.log("resumed" if res["folds"] else "started")
    ui.seen = len(res["folds"]) * EPOCHS
    code = 0
    with Live(ui, console=con, refresh_per_second=2, screen=False, vertical_overflow="ellipsis") as live:
        try:
            main(ui, live, res)
        except KeyboardInterrupt:
            ui.stage = "STOPPED safely. Run the same command to resume."; ui.log("stopped by user"); code = 130
        except Exception:
            ui.stage = "ERROR, see error.txt. Finished work is saved."
            (OUT / "error.txt").write_text(traceback.format_exc(), encoding="utf8"); ui.log("error: " + traceback.format_exc().strip().splitlines()[-1]); code = 1
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
    con.print()
    con.print(f"Results folder:{OUT.relative_to(R)}")
    sys.exit(code)
