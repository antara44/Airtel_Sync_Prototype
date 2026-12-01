/* Trained network inference + BCO + capacity arithmetic. No dependencies, no server. */
(function () {
  const M = window.MODEL, E = window.ENGINE = {};
  let cur = null, F = null;                                  // active model: the one that never saw this match
  const cache = {};
  E.load = name => cache[name] = cache[name] || new Promise((ok, no) => {
    if (window.FOLDS && FOLDS[name]) return ok();
    const t = document.createElement('script'); t.src = 'models/' + M.files[name] + '?v=3'; t.onload = () => ok();
    t.onerror = () => { delete cache[name]; no(new Error('could not load model for ' + name)); };
    document.head.appendChild(t);
  });
  E.use = name => {
    cur = FOLDS[name];
    if (!cur.F) { const raw = atob(cur.bin), by = new Uint8Array(raw.length); for (let i = 0; i < raw.length; i++) by[i] = raw.charCodeAt(i); cur.F = new Float32Array(by.buffer); delete cur.bin; }
    F = cur.F; E.peakPerFan = cur.peak; return cur;
  };
  const W = n => { const [o, s] = M.weights[n]; return F.subarray(o, o + s.reduce((a, b) => a * b, 1)); };
  const S = n => M.weights[n][1];
  const PAST = M.past, TAU = M.tau, N = PAST + TAU;

  /* ---------- network: SAE encoder -> Conv1d x2 -> LSTM(200) -> FC ---------- */
  function dense(n, x) {
    const w = W(n + '.weight'), b = W(n + '.bias'), [o, i] = S(n + '.weight'), y = new Float64Array(o);
    for (let r = 0; r < o; r++) { let s = b[r]; for (let c = 0; c < i; c++) s += w[r * i + c] * x[c]; y[r] = s; }
    return y;
  }
  E.encode = ctx => dense('sae.2', dense('sae.0', ctx).map(v => Math.max(0, v)))[0];
  function conv(n, X) {                                     // X: channels of arrays
    const w = W(n + '.weight'), b = W(n + '.bias'), [o, i, k] = S(n + '.weight'), T = X[0].length, out = [];
    for (let r = 0; r < o; r++) {
      const y = new Float64Array(T);
      for (let t = 0; t < T; t++) {
        let s = b[r];
        for (let c = 0; c < i; c++) for (let j = 0; j < k; j++) {
          const q = t + j - 1; if (q >= 0 && q < T) s += w[(r * i + c) * k + j] * X[c][q];
        }
        y[t] = s > 0 ? s : 0;
      }
      out.push(y);
    }
    return out;
  }
  function lstm(X) {
    const wi = W('net.l.weight_ih_l0'), wh = W('net.l.weight_hh_l0'), bi = W('net.l.bias_ih_l0'), bh = W('net.l.bias_hh_l0');
    const [H4, I] = S('net.l.weight_ih_l0'), H = H4 / 4, T = X[0].length, out = [];
    let h = new Float64Array(H), c = new Float64Array(H); const sg = v => 1 / (1 + Math.exp(-v));
    for (let t = 0; t < T; t++) {
      const g = new Float64Array(H4);
      for (let r = 0; r < H4; r++) {
        let s = bi[r] + bh[r];
        for (let q = 0; q < I; q++) s += wi[r * I + q] * X[q][t];
        for (let q = 0; q < H; q++) s += wh[r * H + q] * h[q];
        g[r] = s;
      }
      const nh = new Float64Array(H), nc = new Float64Array(H);
      for (let k = 0; k < H; k++) {
        nc[k] = sg(g[H + k]) * c[k] + sg(g[k]) * Math.tanh(g[2 * H + k]);
        nh[k] = sg(g[3 * H + k]) * Math.tanh(nc[k]);
      }
      h = nh; c = nc; out.push(h);
    }
    return out;
  }
  E.run = function (X, ctx) {                               // X: 11 x 24 -> 8 x 2 (normalised)
    const code = E.encode(ctx), H = lstm(conv('net.c.2', conv('net.c.0', [...X, new Float64Array(N).fill(code)])));
    return H.slice(PAST).map(h => Array.from(dense('net.o', h)).map((v, z) => v + (cur.residual ? X[z][PAST - 1] : 0)));   // change from the last measurement
  };
  E.parity = () => {
    const p = E.run(cur.parity.x, cur.parity.c); let d = 0;
    p.forEach((r, i) => r.forEach((v, j) => d = Math.max(d, Math.abs(Math.max(0, v) - cur.parity.y[i][j]))));
    return d;
  };

  /* ---------- features (mirror of arena/match.py) ---------- */
  E.phases = function (mins, [a, b, c]) {
    const cov = (m, lo, hi) => Math.min(15, Math.max(0, Math.min(m + 15, hi) - Math.max(m, lo))) / 15, e = a + b + c;
    const cl = v => Math.min(1, Math.max(0, v));
    return [mins.map(m => cov(m, -180, 0) * cl(1 + m / 180)), mins.map(m => cov(m, 0, a)), mins.map(m => cov(m, a, a + b)),
      mins.map(m => cov(m, a + b, e)), mins.map(m => cov(m, e, e + 180) * cl(1 - (m - e) / 180))];
  };
  E.context = (att, comp, wknd, hour) => [att / M.att, +(comp === 'league'), +(comp === 'cup'), +(comp === 'international'), +wknd, hour / 24];
  E.forecast = function (i, y, b, ph, att, ctx) {           // y,b: arrays of [bowl, outside] activity; issue at epoch i
    const s = cur.scale, X = Array.from({ length: 11 }, () => new Float64Array(N));
    for (let t = 0; t < N; t++) {
      const k = i - PAST + t;
      for (let z = 0; z < 2; z++) { X[z][t] = t < PAST ? y[k][z] / s[z] : 0; X[2 + z][t] = b[k][z] / s[z]; }
      let on = 0; for (let p = 0; p < 5; p++) { X[4 + p][t] = ph[p][k]; on += ph[p][k]; }
      X[9][t] = on > 0 ? att / M.att : 0; X[10][t] = t < PAST ? 1 : 0;
    }
    return E.run(X, ctx).map(r => r.map((v, z) => Math.max(0, v) * s[z]));
  };
  const interp = (x, X, Y) => {
    if (x <= X[0]) return Y[0]; const n = X.length; if (x >= X[n - 1]) return Y[n - 1];
    let i = 1; while (X[i] < x) i++; const f = (x - X[i - 1]) / (X[i] - X[i - 1]); return Y[i - 1] + f * (Y[i] - Y[i - 1]);
  };
  E.warp = function (ev, dur) {                             // real football trace -> cricket schedule
    const [a, b, c] = M.foot, e = a + b + c, S0 = ev.mins[0], [d0, d1, d2] = dur, D = d0 + d1 + d2;
    const src = [S0, 0, a, a + b, e, e + 180], dst = [S0, 0, d0, d0 + d1, D, D + 180], mins = [], ex = [], base = [];
    const mid = ev.mins.map(m => m + 7.5);
    for (let m = S0; m < D + 172.5; m += 15) {
      const at = interp(m + 7.5, dst, src); mins.push(m);
      ex.push([0, 1].map(z => interp(at, mid, ev.y.map((r, i) => r[z] - ev.b[i][z]))));
      base.push([0, 1].map(z => interp(Math.min(m, ev.mins[ev.mins.length - 1]), ev.mins, ev.b.map(r => r[z]))));
    }
    return { mins, ex, base };
  };

  /* ---------- BCO (mirror of arena/bco.py) ---------- */
  E.rng = s => () => { s |= 0; s = s + 0x6D2B79F5 | 0; let t = Math.imul(s ^ s >>> 15, 1 | s); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
  E.plantLoad = function (x, hot, cap) {
    const n = x.length, B = hot.length, L = new Float64Array(n);
    for (let h = 0; h < B; h++) {
      const w = new Float64Array(n); let s = 0;
      for (let k = 0; k < n; k++) { let d = Math.abs(h / B - k / n); d = Math.min(d, 1 - d); w[k] = Math.exp(-((d / .06) ** 2) / 2 + x[k] / .6); s += w[k]; }
      for (let k = 0; k < n; k++) L[k] += w[k] / s * hot[h];
    }
    return L.map((v, k) => v / cap[k]);
  };
  E.BCO = class {
    constructor(n, o = {}) { Object.assign(this, { n, a: .12, mu: .1, delta: .15, nb: 3, K: 6, hor: 6, mode: 'two', t: 0 }, o); this.x = new Float64Array(n); this.lam = new Float64Array(n); this.r = E.rng(o.seed || 1); }
    step(measure) {
      const { n, delta: D, K, nb } = this, cl = v => Math.max(-1 + D, Math.min(1 - D, v)), x = this.x.map(cl), g = new Float64Array(n), q = new Float64Array(n);
      for (let k = 0; k < K; k++) {
        const u = x.map(() => this.r() < .5 ? -1 : 1), A = measure(x.map((v, i) => v + D * u[i]));
        let L = A.cost.map((c, i) => c + this.lam[i] * A.short[i]), s = A.short;
        if (this.mode === 'two') { const B = measure(x.map((v, i) => v - D * u[i])); L = L.map((v, i) => (v - B.cost[i] - this.lam[i] * B.short[i]) / 2); s = s.map((v, i) => (v + B.short[i]) / 2); }
        for (let i = 0; i < n; i++) { let t = 0; for (let j = -nb; j <= nb; j++) t += L[(i + j + n) % n]; g[i] += t / D * u[i] / K; q[i] += s[i] / K; }
      }
      const st = this.a / Math.sqrt(1 + ++this.t / this.hor);
      let y = x.map((v, i) => v - st * Math.max(-1, Math.min(1, g[i]))); const m = y.reduce((a, b) => a + b) / n;
      this.x = y.map(v => cl(v - m)); this.lam = this.lam.map((v, i) => Math.max(0, Math.min(10, v + this.mu * q[i])));
    }
  };
  E.measure = (hot, cap) => x => { const l = E.plantLoad(x, hot, cap), m = cap.reduce((a, b) => a + b) / cap.length; return { cost: l.map((v, i) => v * v * cap[i] / m), short: l.map(v => Math.max(0, 1 - 1 / Math.max(v, 1e-9))) }; };

  /* ---------- capacity (mirror of arena/network.py) ---------- */
  E.sizing = p => {
    const u = p.fans * p.share * p.active, u5 = u * p.p5, u4 = u - u5, r = v => Math.ceil(+v.toFixed(9));
    const g5 = u5 * p.r5 / 1e3, g4 = u4 * p.r4 / 1e3, n4 = r(g4 * 1e3 / (p.b4 * p.eta4 * p.load)), n5 = r(g5 * 1e3 / (p.b5 * p.eta5 * p.load));
    return { u, u5, u4, g5, g4, n4, n5, x4: n4 - 12, x5: n5 - 8 };
  };
})();
