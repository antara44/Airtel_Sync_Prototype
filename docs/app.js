(function () {
  const E = ENGINE, M = MODEL, R = M.results, $ = id => document.getElementById(id), f = (v, d = 1) => Number(v).toFixed(d);
  const COL = { act: '#1d1d1f', fc: '#e40000', alt: '#2563eb', tpl: '#8a8f98' };

  /* ---------- parameters: everything editable, all have defaults ---------- */
  const P = {
    Crowd: [['fans', 'Fans in stadium', 100000, 1000], ['share', 'Airtel share', .4, .01], ['p5', '5G phones', .7, .01], ['active', 'Online at peak', .18, .01], ['r5', 'Mbps per 5G user', 5, .5], ['r4', 'Mbps per 4G user', 3, .5], ['bowl', 'Bowl share (0 = learned)', .8, .05], ['noise', 'Crowd variation per step (simulated)', M.noise, .02], ['seed', 'Variation seed', 1, 1]],
    'Match clock': [['t0', 'First ball (min after 00:00)', 1050, 15], ['d0', 'Innings 1 (min)', 210, 15], ['d1', 'Innings break (min)', 30, 15], ['d2', 'Innings 2 (min)', 90, 15]],
    Radio: [['b5', '5G MHz', 100, 10], ['eta5', '5G η (bps/Hz)', 10, .1], ['b4', '4G MHz', 70, 5], ['eta4', '4G η (bps/Hz)', 2.5, .1], ['load', 'Load ceiling', .8, .05], ['attach', '5G attach success', 1, .05]],
    'Cells (5G / 4G)': [['in5', 'In-bowl 5G', 16, 1], ['in4', 'In-bowl 4G', 27, 1], ['vip5', 'VIP 5G', 1, 1], ['mac5', 'Macro 5G', 8, 1], ['mac4', 'Macro + small cell 4G', 12, 1], ['con5', 'Concourse 5G', 4, 1], ['con4', 'Concourse 4G', 1, 1], ['cow15', 'CoW 1 5G', 2, 1], ['cow14', 'CoW 1 4G', 4, 1], ['cow25', 'CoW 2 5G', 1, 1], ['cow24', 'CoW 2 4G', 3, 1], ['m64', 'M6 4G', 2, 1]],
    'Uplink / TDD': [['ul5', 'UL Mbps per 5G user', 1, .1], ['ul4', 'UL Mbps per 4G user', .5, .1], ['ulx', 'Break UL multiplier', 2, .1], ['dlx', 'Break DL factor', .6, .05], ['dp', 'δUL live play', .25, .05], ['db', 'δUL innings break', .55, .05], ['eui', 'ηUL in-bowl', 7, .25], ['euo', 'ηUL macro / CoW', 5, .25], ['ulc', 'UL Mbps per 4G cell', 84, 1]],
    'BCO': [['a', 'Step size a', .12, .02], ['K', 'Probe pairs / epoch', 6, 1], ['delta', 'Probe size δ', .15, .05], ['reh', 'Rehearsal epochs before match', 30, 10], ['hot', 'Hot stand position (0-1)', .3, .05], ['hots', 'Hot stand intensity', 1.5, .25]],
    'Provisioning': [['spare', 'Safety margin on forecast', .15, .05], ['floor', 'Minimum cells awake', .3, .05]]
  };
  const V = {}, DEF = {};
  for (const g in P) {
    const d = document.createElement('details'); if (g === 'Crowd' || g === 'Match clock') d.open = true;
    d.innerHTML = `<summary>${g}</summary>` + P[g].map(([k, l, v, s]) => { V[k] = DEF[k] = v; return `<label>${l}<input type="number" id="p_${k}" value="${v}" step="${s}"></label>`; }).join('');
    $('params').appendChild(d);
  }
  $('params').addEventListener('change', e => {
    const k = e.target.id.slice(2), v = parseFloat(e.target.value); if (!(k in V)) return;
    if (!isFinite(v) || v < 0) { e.target.value = V[k]; return; }
    V[k] = v; e.target.classList.toggle('mod', v !== DEF[k]); start();
  });
  $('defaults').onclick = () => { for (const k in DEF) { V[k] = DEF[k]; const el = $('p_' + k); el.value = V[k]; el.classList.remove('mod'); } start(); };
  M.matches.forEach(m => { $('src').add(new Option(`${m.name} (${m.att.toLocaleString()})`, m.name)); $('bm').add(new Option(`${m.name} ${m.date}`, m.name)); });
  $('src').value = 'Inter-Milan derby'; $('bm').value = 'Inter-Milan derby';

  /* ---------- simulation state ---------- */
  let S = null, timer = null;
  const clock = m => { const t = ((V.t0 + m) % 1440 + 1440) % 1440; return String(Math.floor(t / 60)).padStart(2, '0') + ':' + String(Math.round(t % 60)).padStart(2, '0'); };
  const dur = () => [V.d0, V.d1, V.d2];
  const toUsers = () => V.share * V.active / E.peakPerFan;                       // activity -> concurrent Airtel users

  let token = 0;
  async function start() {
    stop(); const my = ++token, name = $('src').value;
    try { await E.load(name); } catch (e) { $('now').textContent = e.message; return; }
    if (my === token) begin(name);
  }
  function begin(name) {
    const src = M.matches.find(m => m.name === name), w = E.warp(E.use(name).event, dur());
    // real held-out match, re-timed to the cricket clock and scaled by attendance
    const g = V.fans / src.att, rnd = E.rng(Math.round(V.seed) * 7919 + 13), sg = V.noise * Math.sqrt(.85),
      gauss = () => Math.sqrt(-2 * Math.log(1 - rnd())) * Math.cos(2 * Math.PI * rnd());
    let e = 0;
    // stretching smooths a real crowd, so variation of the measured real size is added back
    const y = w.ex.map((r, i) => { e = .7 * e + sg * gauss(); return r.map((v, z) => Math.max(0, w.base[i][z] + v * g) * Math.exp(e)); });
    const ph = E.phases(w.mins, dur());
    S = { ...w, name, y, y0: y.map(q => q.slice()), sh: [], marks: [], pend: [], ph, i: M.past + 4, mult: 1, hold: 0, gate: 0, cow1: true, override: 'auto', log: [], rows: [], used: {}, ctx: E.context(V.fans, $('comp').value, true, V.t0 / 60) };
    S.bco = new E.BCO(22, { a: V.a, K: Math.max(1, Math.round(V.K)), delta: V.delta, mode: $('mode').value, seed: 7 });
    // rehearsal (league-match rehearsals): bandit learns on a typical 60%-load bowl
    const c = siteCap(1); for (let k = 0; k < V.reh; k++) S.bco.step(E.measure(hotspot(c.reduce((a, b) => a + b) * .6), c));
    say('Ready', `Schedule ${clock(0)} first ball · ${clock(V.d0)} break · ${clock(V.d0 + V.d1 + V.d2)} end. BCO pre-trained on ${V.reh} rehearsal epochs.`);
    S.fc = fc(); S.plan = plan(); render();
  }
  function hotspot(total) {
    const h = Array.from({ length: 66 }, (_, k) => { let d = Math.abs(k / 66 - V.hot % 1); d = Math.min(d, 1 - d); return 1 + V.hots * Math.exp(-((d / .12) ** 2) / 2); });
    const s = h.reduce((a, b) => a + b); return h.map(v => v * total / s);
  }
  // raw (100% load) bowl capacity carried by the 22 in-bowl sites, Gbps
  const siteCap = k => Array(22).fill(Math.max(.01, (V.in5 * V.b5 * V.eta5 + V.in4 * V.b4 * V.eta4) / 1e3 / 22 * k));
  const base = k => S.base[Math.min(k, S.base.length - 1)];
  function pad(i) {                                                              // arrays long enough for an 8-epoch look-ahead
    const b = [], ph = S.ph.map(p => p.slice()); for (let k = 0; k < i + M.tau; k++) { b.push(base(k)); ph.forEach(p => { if (p[k] === undefined) p[k] = 0; }); }
    return { b, ph };
  }
  function fc() { E.use(S.name); const { b, ph } = pad(S.i); return E.forecast(S.i, S.y, b, ph, V.fans, S.ctx); }

  /* activity [bowl,outside] -> Gbps per zone and layer (capacity arithmetic) */
  function offered(a, brk, sh = 0) {                                              // sh: share of bowl users who moved outside
    const k = toUsers(); let u = a.map(v => v * k);
    if (V.bowl > 0) { const t = u[0] + u[1]; u = [t * V.bowl * (1 - sh), t * (1 - V.bowl) + t * V.bowl * sh]; }
    const dl = 1 + (V.dlx - 1) * brk, ul = 1 + (V.ulx - 1) * brk;
    const z = u.map(n => { const n5 = n * V.p5 * V.attach, fall = n * V.p5 * (1 - V.attach), n4 = n * (1 - V.p5) + fall;
      return { n, g5: n5 * V.r5 / 1e3 * dl, g4: n4 * V.r4 / 1e3 * dl, ul: (n5 * V.ul5 + n4 * V.ul4) / 1e3 * ul }; });
    return { z, users: u[0] + u[1], ul: z[0].ul + z[1].ul, dl: z.reduce((s, q) => s + q.g5 + q.g4, 0) };
  }
  const cells = () => ({ b5: V.in5 + V.vip5 + V.mac5, b4: V.in4 + V.mac4, o5: V.con5 + (S.cow1 ? V.cow15 : 0) + V.cow25, o4: V.con4 + (S.cow1 ? V.cow14 : 0) + V.cow24 + V.m64 });
  const c5 = d => V.b5 * V.eta5 / 1e3 * (1 - d) / .75, c4 = () => V.b4 * V.eta4 / 1e3;   // Gbps at 100% load
  function ulCap(d) { const c = cells(), inn = V.in5 + V.vip5 + V.con5; return ((inn * V.eui + Math.max(0, c.b5 + c.o5 - inn) * V.euo) * V.b5 * d * V.load + (c.b4 + c.o4 - V.m64) * V.ulc) / 1e3; }
  function dlOK(o, d) { const c = cells(); return o.dl <= ((c.b5 + c.o5) * c5(d) + (c.b4 + c.o4 - V.m64) * c4()) * V.load; }

  /* decision taken from a demand estimate for the coming epoch(s) */
  function decide(est, brk, sh = []) {
    const o = est.map((a, k) => offered(a, brk[k], sh[k])), c = cells(), worst = key => Math.max(...o.map(key));
    let d = V.dp, why = 'uplink fits at the live-play split';
    if (worst(q => q.ul) > ulCap(V.dp)) {
      if (o.every(q => dlOK(q, V.db))) { d = V.db; why = `forecast uplink ${f(worst(q => q.ul))} > ${f(ulCap(V.dp))} Gbps and downlink still fits`; }
      else why = 'uplink is short but downlink would not fit: QoS protects payments, bulk uploads slow';
    }
    const need = (g, cap, n) => Math.min(n, Math.max(Math.ceil(n * Math.min(1, V.floor)), Math.ceil(g * (1 + V.spare) / (cap * V.load) - 1e-9)));
    const p = { d, why, b5: need(worst(q => q.z[0].g5), c5(d), c.b5), b4: need(worst(q => q.z[0].g4), c4(), c.b4), o5: need(worst(q => q.z[1].g5), c5(d), c.o5), o4: need(worst(q => q.z[1].g4), c4(), c.o4) };
    const out = worst(q => (q.z[1].g5 + q.z[1].g4)) / Math.max(1e-9, (c.o5 * c5(d) + c.o4 * c4()) * V.load), bl = worst(q => q.z[0].g5 + q.z[0].g4) / Math.max(1e-9, (c.b5 * c5(d) + c.b4 * c4()) * V.load);
    p.tilt = bl > out + .05 ? 'inward (bowl rim)' : 'outward (gates)'; return p;
  }
  const brkAt = k => S.ph[2][k] || 0;
  function plan() {
    const full = { ...cells(), tilt: 'outward (gates)' };
    if (S.override === 'play') return { ...full, d: V.dp, why: 'war room: live-play profile', tilt: 'inward (bowl rim)' };
    if (S.override === 'break') return { ...full, d: V.db, why: 'war room: innings-break profile' };
    if (S.override === 'egress') return { ...full, d: V.dp, why: 'war room: egress profile, everything awake' };
    const est = S.fc.slice(0, 2), bk = [brkAt(S.i), brkAt(S.i + 1)], sh = [0, 0], was = S.sh[S.i - 1] || 0; if ($('guard').checked) { est.push(S.y[S.i - 1]); bk.push(brkAt(S.i - 1)); sh.push(was); }
    const p = $('useF').checked ? decide(est, bk, sh) : decide([S.y[S.i - 1]], [brkAt(S.i - 1)], [was]);
    if (!$('useF').checked) p.why = 'forecast off: reacting to the last epoch. ' + p.why; return p;
  }
  function outcome(a, brk, p, sh = 0) {
    const o = offered(a, brk, sh), L = (g, n, c) => n > 0 ? g / (n * c) : (g > 0 ? 9 : 0), l = { b5: L(o.z[0].g5, p.b5, c5(p.d)), b4: L(o.z[0].g4, p.b4, c4()), o5: L(o.z[1].g5, p.o5, c5(p.d)), o4: L(o.z[1].g4, p.o4, c4()) };
    const g = { b5: o.z[0].g5, b4: o.z[0].g4, o5: o.z[1].g5, o4: o.z[1].g4 }; let sv = 0; for (const k in g) sv += g[k] / Math.max(1, l[k]);
    return { o, l, served: o.dl ? sv / o.dl : 1, ul: o.ul / ulCap(p.d), awake: p.b5 + p.b4 + p.o5 + p.o4, over: Math.max(...Object.values(l)) > V.load + .011 };
  }
  function step() {
    if (!S) return;
    E.use(S.name);
    if (S.i >= S.y.length) { stop(); return say(clock(S.mins[S.mins.length - 1]), 'Match day complete.'); }
    let a = S.y[S.i].slice(); if (S.hold > 0) { a = a.map(v => v * S.mult); S.hold--; if (!S.hold) S.mult = 1; }
    let sh = 0; if (S.gate > 0) { const m = a[0] * .25; a = [a[0] - m, a[1] + m]; sh = .25; S.gate--; }
    S.sh[S.i] = sh; S.pend = [];
    S.y[S.i] = a;                                                                // what the counters will report
    const b = brkAt(S.i), p = S.plan, full = cells();
    // plans may name more cells than survive a CoW failure
    const cl = q => ({ ...q, b5: Math.min(q.b5, full.b5), b4: Math.min(q.b4, full.b4), o5: Math.min(q.o5, full.o5), o4: Math.min(q.o4, full.o4) });
    const r = outcome(a, b, cl(p), sh), re = outcome(a, b, cl(decide([S.y[S.i - 1]], [brkAt(S.i - 1)], [S.sh[S.i - 1] || 0])), sh), fx = outcome(a, b, { ...full, d: V.dp }, sh);
    const cap = siteCap(1), hb = hotspot(Math.max(0, (r.o.z[0].g5 + r.o.z[0].g4) * cap.reduce((x, y) => x + y) / Math.max(.01, (full.b5 * c5(V.dp) + full.b4 * c4())))), ms = E.measure(hb, cap);
    if ($('useB').checked) S.bco.step(ms);
    S.ring = E.plantLoad(S.bco.x, hb, cap); S.ring0 = E.plantLoad(new Float64Array(22), hb, cap);
    S.rows.push({ i: S.i, r, re, fx, p, f1: S.fc[0] });
    say(clock(S.mins[S.i]), `${Math.round(r.o.users).toLocaleString()} users · δUL ${p.d} · ${r.awake} cells awake · peak load ${f(Math.max(...Object.values(r.l)) * 100, 0)}%${r.over ? ' ⚠ above ceiling' : ''}`);
    S.i++; if (S.i < S.y.length) { S.fc = fc(); S.plan = plan(); } else stop(); render();
  }
  function say(t, m) { S.log.unshift([t, m]); S.log.length = Math.min(S.log.length, 60); }
  function stop() { clearInterval(timer); timer = null; $('play').textContent = '▶ Play'; }
  ['sAct', 'sFut', 'sOne'].forEach(k => $(k).onchange = () => render());
  $('step').onclick = step; $('reset').onclick = start; $('src').onchange = $('comp').onchange = $('mode').onchange = start;
  $('play').onclick = () => { if (timer) return stop(); $('play').textContent = '❚❚ Pause'; timer = setInterval(step, +$('speed').value); };
  $('speed').onchange = () => { if (timer) { stop(); $('play').click(); } };
  $('toBreak').onclick = () => { const t = S.mins.findIndex((_, k) => brkAt(k) > 0) - 1; stop(); while (S.i < t) step(); };
  $('useF').onchange = $('guard').onchange = () => { S.plan = plan(); render(); };
  document.querySelectorAll('[data-ov]').forEach(b => b.onclick = () => { S.override = b.dataset.ov; say(clock(S.mins[Math.min(S.i, S.mins.length - 1)]), 'War room profile: ' + b.textContent); S.plan = plan(); render(); });
  document.querySelectorAll('[data-ev]').forEach(b => b.onclick = () => {
    if (!S || S.i >= S.y.length) return;
    const t = clock(S.mins[S.i]), ev = b.dataset.ev, spike = Math.max(-100, Math.min(500, parseFloat($('spike').value) || 0));
    let name = '', msg = '';
    if (ev === 'wicket') { $('spike').value = spike; S.mult = 1 + spike / 100; S.hold = 2; name = `Wicket ${spike >= 0 ? '+' : ''}${spike}%`; msg = `demand ${spike >= 0 ? '+' : ''}${spike}% for the next 2 steps. The model finds out one step later.`; }
    if (ev === 'gate') { S.gate = 3; name = 'Gate rush'; msg = '25% of bowl users move outside for the next 3 steps. Total users stay the same: watch the Outside bars.'; }
    if (ev === 'cow') { S.cow1 = !S.cow1; name = S.cow1 ? 'CoW 1 back' : 'CoW 1 down'; msg = S.cow1 ? 'CoW 1 restored.' : 'CoW 1 failed. Capacity drops, users do not: watch the Outside bars.'; S.flash = true; S.plan = plan(); }
    S.marks.push({ i: S.i, t: name }); S.pend.push(`${name}: ${msg}`); say(t, `Injected: ${name}, ${msg}`); render();
  });

  /* ---------- drawing ---------- */
  function chart(el, { x, series, marks = [], band, ymax, unit = '', labels }) {
    const w = el.clientWidth || 640, h = +el.dataset.h || 230, L = 46, B = 24, T = 10, Rr = 10;
    const all = series.flatMap(s => s.y.filter(v => v != null)), top = (ymax || Math.max(1e-9, ...all)) * 1.08;
    const X = k => L + (w - L - Rr) * k / Math.max(1, x.length - 1), Y = v => h - B - (h - B - T) * Math.min(v, top) / top;
    let s = ''; const dg = top < 5 ? 1 : 0;
    for (let g = 0; g <= 4; g++) { const v = top * g / 4; s += `<line x1="${L}" x2="${w - Rr}" y1="${Y(v)}" y2="${Y(v)}" class="grid"/><text x="${L - 6}" y="${Y(v) + 4}" text-anchor="end">${v >= 1000 ? f(v / 1000) + 'k' : f(v, dg)}</text>`; }
    if (band && band[0] >= 0) s += `<rect x="${X(band[0])}" y="${T}" width="${Math.max(2, X(band[1]) - X(band[0]))}" height="${h - B - T}" class="band"/>`;
    const st = Math.max(1, Math.ceil(x.length / 10)); x.forEach((t, k) => { if (k % st === 0) s += `<text x="${X(k)}" y="${h - 6}" text-anchor="middle">${t}</text>`; });
    marks.forEach(m => { if (m.y != null) s += `<line x1="${L}" x2="${w - Rr}" y1="${Y(m.y)}" y2="${Y(m.y)}" stroke="${m.c}" stroke-dasharray="5 4"/><text x="${w - Rr}" y="${Y(m.y) - 4}" text-anchor="end" style="fill:${m.c}">${m.t}</text>`; if (m.x != null && m.x >= 0) s += `<line x1="${X(m.x)}" x2="${X(m.x)}" y1="${T}" y2="${h - B}" stroke="${m.c || '#888'}" stroke-dasharray="2 3"/>` + (m.t && m.y == null ? `<text x="${X(m.x) + (m.x > x.length * .85 ? -4 : 4)}" y="${T + 10 + 13 * (m.row || 0)}" text-anchor="${m.x > x.length * .85 ? 'end' : 'start'}" style="fill:${m.c};font-weight:600">${m.t}</text>` : ''); });
    series.forEach(q => { let d = '', up = true; q.y.forEach((v, k) => { if (v == null) { up = true; return; } d += (up ? 'M' : 'L') + f(X(k)) + ' ' + f(Y(v)); up = false; }); s += `<path d="${d}" fill="none" stroke="${q.c}" stroke-width="${q.w || 2}" ${q.dash ? 'stroke-dasharray="6 4"' : ''}/>`; if (q.dots) q.y.forEach((v, k) => { if (v != null) s += `<circle cx="${f(X(k))}" cy="${f(Y(v))}" r="4" fill="#fff" stroke="${q.c}" stroke-width="2"/>`; }); });
    el.innerHTML = `<svg viewBox="0 0 ${w} ${h}" width="100%" height="${h}" role="img">${s}</svg><div class="legend">${series.map(q => `<span><b style="background:${q.c}"></b>${q.n}</span>`).join('')}</div>`;
  }
  const tile = (k, v, n, bad) => `<div class="tile ${bad ? 'bad' : ''}"><span>${k}</span><strong>${v}</strong><em>${n}</em></div>`;
  function render() {
    if (!S) return; E.use(S.name); const u = toUsers(), n = S.y.length, done = S.i, x = S.mins.map(clock), from = M.past - 2, sl = a => a.slice(from);
    const act = S.y.map((r, k) => k < done ? (r[0] + r[1]) * u : null), fut = S.y.map(() => null), one = S.y.map(() => null);
    if (done < n) S.fc.forEach((r, k) => { if (done + k < n) fut[done + k] = (r[0] + r[1]) * u; });
    S.rows.forEach(r => one[r.i] = (r.f1[0] + r.f1[1]) * u);
    const a0 = S.mins.findIndex((_, k) => brkAt(k) > 0), a1 = S.mins.findIndex((_, k) => k > a0 && !brkAt(k)), z = E.sizing(V);
    // three overlaid curves on one chart, each can be hidden
    const peakU = v => v.reduce((m, q) => q == null ? m : Math.max(m, q), 0), ymax = Math.max(z.u, peakU(S.y.map(r => (r[0] + r[1]) * u)), peakU(fut), peakU(one));
    const curves = [['sOne', 'What it had said 15 min ahead', COL.alt, one, 2.5, 1, 0], ['sAct', 'Measured users', COL.act, act, 2.5, 0, 0], ['sFut', 'CNN-LSTM, next 2 h (live)', COL.fc, fut, 3.5, 0, 1]].filter(c => $(c[0]).checked);
    const total = q => q[0] + q[1], d0 = S.y.findIndex((q, k) => k < done && Math.abs(total(q) - total(S.y0[k])) > 1e-6);
    $('lgGhost').hidden = d0 < 0; if (d0 >= 0) curves.push([0, 'Without the injection', '#b45309', S.y0.map((q, k) => k >= d0 - 1 && k < done ? total(q) * u : null), 3, 0, 1]);
    chart($('cMain'), { x: sl(x), band: [a0 - from, a1 - from], ymax, marks: [{ y: z.u, c: '#8a8f98', t: `Planned peak ${Math.round(z.u).toLocaleString()}` }, { x: done < n ? done - from : null }, ...S.marks.map((m, k) => ({ x: m.i - from, t: m.t, c: '#7c3aed', row: k % 4 }))], series: curves.map(([, t, c, y, w, dash, dots]) => ({ n: t, c, y: sl(y), w, dash, dots })) });
    const er = S.rows.reduce((q, r) => { const a = S.y[r.i], t = a[0] + a[1], l = S.y[r.i - 1]; q[0] += Math.abs(r.f1[0] + r.f1[1] - t); q[1] += Math.abs(l[0] + l[1] - t); q[2] += t; return q; }, [0, 0, 0]);
    $('err').innerHTML = er[2] ? `Error so far, 15 min ahead: <b style="color:${COL.alt}">CNN-LSTM ${f(er[0] / er[2] * 100)}%</b> vs <b>repeating the last value ${f(er[1] / er[2] * 100)}%</b>` : 'Blue is the forecast made 15 min earlier: compare it with black.';
    const over = done >= n;
    $('pend').innerHTML = over ? '<b>Match day over. Press Reset to inject again.</b>' : S.pend.length ? S.pend.join('<br>') + '<br><b>Takes effect when you press Step 15 min.</b>' : 'Click an event, then Step 15 min.';
    $('pend').classList.toggle('on', S.pend.length > 0 || over);
    document.querySelectorAll('[data-ev]').forEach(b => b.disabled = over); $('step').disabled = $('play').disabled = over;
    $('loads').classList.remove('flash'); if (S.flash) { void $('loads').offsetWidth; $('loads').classList.add('flash'); if (!S.pend.length) S.flash = false; }
    const last = S.rows[S.rows.length - 1], p = S.plan, c = cells();
    $('now').textContent = done < n ? clock(S.mins[done]) : 'END';
    const nx = done < n ? offered(S.fc[0], brkAt(done)) : null, pk = done < n ? S.fc.reduce((m, r, k) => r[0] + r[1] > m[0] ? [r[0] + r[1], k] : m, [0, 0]) : null;
    $('dec').innerHTML = done < n ? tile('Next 15 min', Math.round(nx.users).toLocaleString() + ' users', `${f(nx.dl)} Gbps DL · ${f(nx.ul)} UL`) + tile('Peak in next 2 h', Math.round(pk[0] * u).toLocaleString(), 'at ' + clock(S.mins[done] + 15 * pk[1])) + tile('TDD ratio δUL', p.d, p.why) + tile('CoW tilt', p.tilt, 'set ahead of the epoch') + tile('Cells awake', `${p.b5 + p.o5} 5G · ${p.b4 + p.o4} 4G`, `sleeping: ${Math.max(0, c.b5 + c.o5 - p.b5 - p.o5)} 5G, ${Math.max(0, c.b4 + c.o4 - p.b4 - p.o4)} 4G`) : tile('Match day', 'complete', 'reset to run again');
    if (last) {
      const l = last.r.l; $('loads').innerHTML = [['Bowl 5G', l.b5], ['Bowl 4G', l.b4], ['Outside 5G', l.o5], ['Outside 4G', l.o4], ['Uplink vs 80% cap', last.r.ul]].map(([k, v], i) => { const lim = i < 4 ? V.load : 1; return `<div class="bar"><span>${k}</span><div><i style="width:${Math.min(100, v * 100)}%;background:${v > 1 ? '#b00020' : v > lim + .011 ? '#d97706' : '#15803d'}"></i><u style="left:${lim * 100}%"></u></div><b>${f(v * 100, 0)}%</b></div>`; }).join('');
    } else $('loads').innerHTML = '<p class="mute">Press Step to run the first epoch.</p>';
    const sum = k => { const q = S.rows.map(r => r[k]); return q.length ? { ov: q.filter(v => v.over).length * 15, sv: q.reduce((a, v) => a + v.served * v.o.dl, 0) / q.reduce((a, v) => a + v.o.dl, 0) * 100, ul: q.filter(v => v.ul > 1.001).length * 15, aw: q.reduce((a, v) => a + v.awake, 0) / q.length } : null; };
    $('cmp').innerHTML = S.rows.length ? '<tr><th></th><th>Min above ceiling</th><th>DL served</th><th>Min UL short</th><th>Avg cells awake</th></tr>' + [['This run (your settings)', 'r'], ['Reactive: copy last epoch', 're'], ['Fixed: all cells on, δUL ' + V.dp, 'fx']].map(([t, k]) => { const s = sum(k); return `<tr><td>${t}</td><td>${s.ov}</td><td>${f(s.sv)}%</td><td>${s.ul}</td><td>${f(s.aw, 0)}</td></tr>`; }).join('') : '';
    ring(); $('log').innerHTML = S.log.map(([t, m]) => `<li><b>${t}</b> ${m}</li>`).join('');
    document.querySelectorAll('[data-ov]').forEach(b => b.classList.toggle('on', b.dataset.ov === S.override));
    document.querySelector('[data-ev=cow]').textContent = S.cow1 ? 'Fail CoW 1' : 'Restore CoW 1';
    $('siz').innerHTML = `Peak ${Math.round(z.u).toLocaleString()} users, ${f(z.g5 + z.g4, 2)} Gbps → needs <b>${z.n5} 5G</b> and <b>${z.n4} 4G</b> cells → <b>${z.x5 >= 0 ? '+' : ''}${z.x5} 5G, ${z.x4 >= 0 ? '+' : ''}${z.x4} 4G</b>`;
  }
  function ring() {
    const L = S.ring || Array(22).fill(0), L0 = S.ring0 || L; let s = '<ellipse cx="170" cy="120" rx="150" ry="100" class="stand"/><ellipse cx="170" cy="120" rx="88" ry="52" class="pitch"/>';
    L.forEach((v, k) => { const t = k / 22 * 2 * Math.PI - Math.PI / 2, x = 170 + 122 * Math.cos(t), y = 120 + 78 * Math.sin(t), c = v > 1 ? '#b00020' : v > V.load ? '#d97706' : '#15803d'; s += `<circle cx="${f(x)}" cy="${f(y)}" r="11" fill="${c}"/><text x="${f(x)}" y="${f(y + 3.5)}" text-anchor="middle" class="dot">${f(v * 100, 0)}</text><text x="${f(170 + 160 * Math.cos(t))}" y="${f(123 + 112 * Math.sin(t))}" text-anchor="middle" class="off">${S.bco.x[k] >= 0 ? '+' : ''}${f(S.bco.x[k], 1)}</text>`; });
    $('ring').innerHTML = `<svg viewBox="-12 -8 364 256" width="100%">${s}</svg>`;
    $('ringt').innerHTML = S.ring ? `Busiest site <b>${f(Math.max(...L) * 100, 0)}%</b> with BCO vs <b>${f(Math.max(...L0) * 100, 0)}%</b> without. Outer numbers: learned offset/power bias.` : 'Runs with the first step.';
  }

  /* ---------- backtest tab ---------- */
  let bLoaded = '';
  function back() {
    if (bLoaded !== $('bm').value) return;
    const fo = E.use(bLoaded), TPL = fo.tpl;
    const m = M.matches.find(q => q.name === $('bm').value), ev = fo.event, att = +$('ba').value || m.att, comp = $('bc').value, n = ev.mins.length, ph = E.phases(ev.mins, M.foot);
    $('bt').min = M.past; $('bt').max = n - M.tau; const i = +$('bt').value, [hh, mm] = m.ko.split(':').map(Number), tm = k => { const t = hh * 60 + mm + k; return String(Math.floor(t / 60) % 24).padStart(2, '0') + ':' + String(t % 60).padStart(2, '0'); };
    const ctx = E.context(att, comp, m.wknd, hh), p = E.forecast(i, ev.y, ev.b, ph, att, ctx), sum = r => r[0] + r[1], N = () => Array(n).fill(null), fc = N(), ps = N(), tp = N(); let e = [0, 0, 0], d = 0;
    p.forEach((r, k) => { const y = ev.y[i + k], t = ev.b[i + k].map((b, z) => b + TPL[i + k][z] * att), q = ev.y[i - 1]; fc[i + k] = sum(r); ps[i + k] = sum(q); tp[i + k] = sum(t); for (let z = 0; z < 2; z++) { e[0] += Math.abs(r[z] - y[z]); e[1] += Math.abs(q[z] - y[z]); e[2] += Math.abs(t[z] - y[z]); d += y[z]; } });
    const fr = M.past - 2, sl = a => a.slice(fr);
    chart($('cBack'), { x: sl(ev.mins.map(tm)), band: [ev.mins.indexOf(45) - fr, ev.mins.indexOf(60) - fr], marks: [{ x: i - fr }], series: [{ n: 'Actual (Telecom Italia)', c: COL.act, y: sl(ev.y.map(sum)) }, { n: 'CNN-LSTM', c: COL.fc, y: sl(fc), w: 3 }, { n: 'Persistence', c: COL.alt, y: sl(ps), dash: 1 }, { n: 'Attendance template', c: COL.tpl, y: sl(tp), dash: 1 }] });
    $('bi').textContent = tm(ev.mins[i]); $('bs').innerHTML = tile('CNN-LSTM error, this 2 h', f(e[0] / d * 100) + '%', 'weighted absolute') + tile('Persistence', f(e[1] / d * 100) + '%', 'last value held') + tile('Attendance template', f(e[2] / d * 100) + '%', 'mean match × attendance') + tile('SAE context code', f(E.encode(ctx), 3), 'model never trained on this match');
  }
  async function bsel() { const want = $('bm').value; await E.load(want); if (want !== $('bm').value) return; bLoaded = want; const m = M.matches.find(q => q.name === $('bm').value); $('ba').value = m.att; $('bc').value = m.comp; $('bt').min = M.past; $('bt').max = 65; $('bt').value = 31; back(); }
  $('bm').onchange = bsel; $('bt').oninput = $('ba').onchange = $('bc').onchange = back;

  /* ---------- evidence tab ---------- */
  const Sx = R.summary, C = window.CELLRES, NM = { model: 'CNN-LSTM', persistence: 'Last value', template: 'Attendance template', profile: 'Ordinary day' };
  $('gate').innerHTML = R.gate.map(g => tile((g.ok ? '✓ ' : '✗ ') + g.name.slice(3), g.value, g.ok ? 'pass' : 'fail', !g.ok)).join('') + tile('Go-live gate', R.gate_pass ? 'PASS' : 'FAIL', '10 matches, each held out in turn', !R.gate_pass);
  $('tTest').innerHTML = '<tr><th>Method</th><th>2 h window</th><th>15 min ahead</th><th>1 h ahead</th><th>Break, median</th></tr>' + Object.keys(NM).map(k => `<tr><td>${NM[k]}</td>${['h2', 'm15', 'h1', 'brk'].map(q => `<td>${f(Sx[k][q])}%</td>`).join('')}</tr>`).join('');
  $('tMatch').innerHTML = '<tr><th>Held-out match</th><th>Fans</th><th>CNN-LSTM</th><th>Template</th><th>Last value</th><th>15 min</th><th>Break</th><th>Reacts</th></tr>' + R.folds.map(r => `<tr><td>${r.match}</td><td>${r.att.toLocaleString()}</td><td>${f(r.err.model.h2)}%</td><td>${f(r.err.template.h2)}%</td><td>${f(r.err.persistence.h2)}%</td><td>${f(r.err.model.m15)}%</td><td>${f(r.err.model.brk)}%</td><td>${f(r.react15 * 100, 0)}%</td></tr>`).join('');
  $('tT1').innerHTML = '<tr><th>Model</th><th>J / F</th><th>MSE</th><th>Max abs error</th></tr>' + C.table1.map(r => `<tr><td>${r.model}</td><td>${r.J ? r.J + ' / ' + r.F : ''}</td><td>${f(r.mse, 4)}</td><td>${f(r.max_abs, 3)}</td></tr>`).join('');
  const win = C.cells.filter(c => c.mse < c.mse_persist).length;
  $('cellt').innerHTML = `<b>${win} of ${C.cells.length}</b> per-cell ARENA networks beat persistence on the last 40% of days.`;
  $('tCell').innerHTML = '<tr><th>Live cell</th><th>ARENA MSE</th><th>Persistence MSE</th><th>RB error</th><th>ñ: users to saturate</th><th>Fit R²</th></tr>' + C.cells.map(c => `<tr><td>${c.cell}</td><td>${f(c.mse, 4)}</td><td>${f(c.mse_persist, 4)}</td><td>${f(c.mae_rb)} pts</td><td>${c.n_tilde ? f(c.n_tilde, 0) : ''}</td><td>${f(c.r2, 2)}</td></tr>`).join('');
  $('cv').innerHTML = '<tr><th>Configuration</th><th>Error, 2 h</th><th>Reacts</th></tr>' + Object.entries(R.tuning).map(([k, r]) => `<tr><td>${k}${k === R.chosen ? ' ← chosen' : ''}</td><td>${f(r.h2)}%</td><td>${f(r.react15 * 100, 0)}%</td></tr>`).join('');

  document.querySelectorAll('nav button').forEach(b => b.onclick = () => { document.querySelectorAll('nav button').forEach(q => q.classList.toggle('on', q === b)); document.querySelectorAll('main > section').forEach(s => s.hidden = s.id !== b.dataset.t); if (b.dataset.t === 'live') render(); else if (b.dataset.t === 'back') back(); });
  window.onresize = () => { render(); if (!$('back').hidden) back(); };
  start().then(() => { if (S) { E.use(S.name); $('parity').textContent = E.parity().toExponential(1); } }); bsel(); window.APP = { V, step, start, get S() { return S; } };
})();
