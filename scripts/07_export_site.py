"""runs/retrain -> website. Every match is served with the model that never saw it (leave-one-match-out)."""
import base64, importlib.util, json, pathlib, shutil, sys
import numpy as np, torch
R = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R))
sys.argv = ["06_retrain.py"]                                   # reuse the training code's Fold / predict
spec = importlib.util.spec_from_file_location("retrain", R / "scripts" / "06_retrain.py")
T = importlib.util.module_from_spec(spec); spec.loader.exec_module(T)
M = T.M
RUN = R / "runs" / "retrain"
res = json.load(open(RUN / "results.json", encoding="utf8"))
assert res["finished"] and res["gate_pass"] and res["setup"] == T.SETUP, "run not finished, gate failed, or code changed"
cfg = T.CONFIGS[res["chosen"]]
out = R / "docs" / "models"
out.mkdir(exist_ok=True)

index, steps, leak, file = None, [], 0., {}
for n, m in enumerate(T.ms):
    fold = T.Fold([q for q in T.ms if q is not m])
    k = torch.load(RUN / "checkpoints" / f"all__{res['chosen']}__{m['name'].replace(' ', '-')}.pt", weights_only=True)
    assert k["epoch"] == T.EPOCHS and np.allclose(k["scale"].numpy(), fold.scale)
    net, sae = T.MatchForecaster(11), T.SAE(6)
    net.load_state_dict(k["net"]); sae.load_state_dict(k["sae"]); net.eval()
    W, buf = {}, b""
    for pre, sd in (("net.", net.state_dict()), ("sae.", sae.e.state_dict())):
        for key, v in sd.items():
            W[pre + key] = [len(buf) // 4, list(v.shape)]; buf += v.numpy().astype("<f4").tobytes()
    assert index in (None, W); index = W
    mins, y, b = fold.ev[m["name"]]
    c = M.context(m["att"], m["comp"], m["t0"])
    X, _ = M.windows(M.channels(y, b, mins, M.FOOT, m["att"], fold.scale), y, fold.scale)
    P = T.predict(net, sae, fold, m, cfg)
    # leakage, one sample at a time so that batching cannot cause rounding differences
    for i in (30, 40):
        one = lambda yy: T.forward(net, torch.tensor(M.windows(M.channels(yy, b, mins, M.FOOT, m["att"], fold.scale), yy, fold.scale)[0][i - M.PAST:i - M.PAST + 1], dtype=torch.float32),
                                   sae.e(torch.tensor(c[None], dtype=torch.float32)), cfg["residual"])
        y2 = y.copy(); y2[i:] *= 7
        with torch.no_grad():
            leak = max(leak, float((one(y) - one(y2)).abs().max()))
    tpl = np.mean([(fold.ev[q["name"]][1] - fold.ev[q["name"]][2]) / q["att"] for q in fold.sel], axis=0)
    peak = np.mean([(fold.ev[q["name"]][1] - fold.ev[q["name"]][2]).sum(1).max() / q["att"] for q in fold.sel])
    on = (mins >= 0) & (mins < 110)                             # real step-to-step wobble around the mean match shape
    ratio = np.log(y.sum(1)[on] / (b + tpl * m["att"]).sum(1)[on])
    steps.append(float(np.std(np.diff(ratio))))
    j = 20
    d = dict(name=m["name"], scale=fold.scale.tolist(), residual=cfg["residual"], tpl=tpl.tolist(), peak=float(peak),
             event=dict(mins=mins.tolist(), y=y.round(2).tolist(), b=b.round(2).tolist()),
             parity=dict(x=X[j].tolist(), c=c.tolist(), y=(P[j] / fold.scale).tolist()), bin=base64.b64encode(buf).decode())
    file[m["name"]] = f"m{n}.js"
    (out / f"m{n}.js").write_text("(window.FOLDS=window.FOLDS||{})[" + json.dumps(m["name"]) + "]=" + json.dumps(d) + ";\n")
noise = float(np.mean(steps))
print("leak:", leak, "| real step variation per match:", np.round(steps, 3), "mean", round(noise, 3))
assert leak == 0
fr = [res["folds"][f"all|{res['chosen']}|{m['name']}"] for m in T.ms]
meta = dict(weights=index, past=M.PAST, tau=M.TAU, att=M.ATT, foot=M.FOOT, noise=round(noise, 3), files=file,
            matches=[{k: v for k, v in m.items() if k != "t0"} | dict(wknd=bool(m["t0"].day_of_week >= 5)) for m in T.ms],
            results=dict(summary=res["summary"], gate=res["gate"], gate_pass=res["gate_pass"], folds=fr, tuning=res["tuning"], chosen=res["chosen"]))
(R / "docs" / "model.js").write_text("window.MODEL=" + json.dumps(meta) + ";\n")
shutil.copy(RUN / "results.json", R / "artifacts" / "retrain_results.json")
shutil.copy(RUN / "final_model.pt", R / "artifacts" / "final_model.pt")
