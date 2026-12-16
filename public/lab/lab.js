// 学習済みの RTMDet-Ins-tiny が出した「マスク特徴 8×52×140」と「牛ごとの 169 個の数」で、
// 動的畳み込み（1×1 を 3 層）をブラウザの中で計算し直す。
// 計算の決まりは mmdetection 3.3.0 の RTMDetInsHead._mask_predict_by_feat_single と同じ：
//   入力 10 チャネル = [相対座標 x, y ; 特徴 8]、相対座標 = (中心 − 格子点) / (8 × stride)、格子点 = 添字 × 8
//   169 個の並び = W1(8×10) | W2(8×8) | W3(1×8) | b1(8) | b2(8) | b3(1)
(async function () {
  const $ = id => document.getElementById(id);
  const root = $('lab');
  if (!root) return;
  const base = '/lab/';
  const [L, buf] = await Promise.all([
    fetch(base + 'lab.json').then(r => r.json()),
    fetch(base + 'feat.bin').then(r => r.arrayBuffer()),
  ]);
  const F = new Float32Array(buf);
  const C = L.feat.c, FH = L.feat.h, FW = L.feat.w, S = L.feat.stride, N = FH * FW;
  const IW = L.image.w, IH = L.image.h;
  const img = new Image();
  img.src = base + 'cows.jpg';
  await img.decode();
  const dets = L.dets;

  // ---- 動的畳み込み ----
  function parse(k) {
    return { W1: k.slice(0, 80), W2: k.slice(80, 144), W3: k.slice(144, 152), b1: k.slice(152, 160), b2: k.slice(160, 168), b3: k[168] };
  }
  const P = dets.map(d => parse(d.kernel));
  // mode: 'normal' | 'nocoord' | 'nofeat'
  function maskLogits(i, mode, cx, cy) {
    const d = dets[i], p = P[i], out = new Float32Array(N);
    const sc = 1 / (8 * d.stride);
    const z = new Float32Array(10), h1 = new Float32Array(8), h2 = new Float32Array(8);
    for (let y = 0; y < FH; y++) {
      for (let x = 0; x < FW; x++) {
        const n = y * FW + x;
        z[0] = mode === 'nocoord' ? 0 : (cx - x * S) * sc;
        z[1] = mode === 'nocoord' ? 0 : (cy - y * S) * sc;
        for (let c = 0; c < C; c++) z[2 + c] = mode === 'nofeat' ? 0 : F[c * N + n];
        for (let o = 0; o < 8; o++) {
          let s = p.b1[o];
          for (let j = 0; j < 10; j++) s += p.W1[o * 10 + j] * z[j];
          h1[o] = s > 0 ? s : 0;
        }
        for (let o = 0; o < 8; o++) {
          let s = p.b2[o];
          for (let j = 0; j < 8; j++) s += p.W2[o * 8 + j] * h1[j];
          h2[o] = s > 0 ? s : 0;
        }
        let s = p.b3;
        for (let j = 0; j < 8; j++) s += p.W3[j] * h2[j];
        out[n] = s;
      }
    }
    return out;
  }

  // ---- 1/8 の格子 → 画像の画素（PyTorch の bilinear, align_corners=False, ×8） ----
  function axis(nOut, nIn) {
    const i0 = new Int32Array(nOut), i1 = new Int32Array(nOut), w = new Float32Array(nOut);
    for (let o = 0; o < nOut; o++) {
      let s = (o + 0.5) / S - 0.5;
      if (s < 0) s = 0;
      const a = Math.min(Math.floor(s), nIn - 1);
      i0[o] = a; i1[o] = Math.min(a + 1, nIn - 1); w[o] = s - a;
    }
    return { i0, i1, w };
  }
  const AX = axis(IW, FW), AY = axis(IH, FH);
  function upsample(lg, fn) {
    for (let y = 0; y < IH; y++) {
      const y0 = AY.i0[y] * FW, y1 = AY.i1[y] * FW, wy = AY.w[y];
      for (let x = 0; x < IW; x++) {
        const x0 = AX.i0[x], x1 = AX.i1[x], wx = AX.w[x];
        const v = (1 - wy) * ((1 - wx) * lg[y0 + x0] + wx * lg[y0 + x1]) + wy * ((1 - wx) * lg[y1 + x0] + wx * lg[y1 + x1]);
        fn(y * IW + x, v);
      }
    }
  }

  // ---- 検算：PyTorch の値と比べる ----
  const chk = maskLogits(0, 'normal', dets[0].prior[0], dets[0].prior[1]);
  const c1 = chk[(FH >> 1) * FW + (FW >> 1)], c2 = chk[3 * FW + 7];
  $('lab-check').innerHTML = `検算（牛 #0、格子の 2 点）：PyTorch <b>${dets[0].check[0].toFixed(4)}</b>・<b>${dets[0].check[1].toFixed(3)}</b> ／ この画面 <b>${c1.toFixed(4)}</b>・<b>${c2.toFixed(3)}</b>`;

  // ふつうのマスク（全部の牛）を先に作っておく
  const own = dets.map((d, i) => maskLogits(i, 'normal', d.prior[0], d.prior[1]));

  // ---- 画面 ----
  const cv = $('lab-cv'), ctx = cv.getContext('2d');
  cv.width = IW; cv.height = IH;
  const css = getComputedStyle(document.documentElement);
  const shu = hex(css.getPropertyValue('--shu').trim() || '#b0412b');
  function hex(h) { const m = h.replace('#', ''); return [0, 2, 4].map(i => parseInt(m.slice(i, i + 2), 16)); }

  const st = { i: 0, mode: 'normal', cx: dets[0].prior[0], cy: dets[0].prior[1], prob: false, others: true, drag: false };
  // ?i=2&mode=nocoord&c=640,192 で始めの状態を指定できる（リンクで状態を渡すため）
  const q = new URLSearchParams(location.search);
  if (q.has('i')) { const i = +q.get('i'); if (dets[i]) { st.i = i; st.cx = dets[i].prior[0]; st.cy = dets[i].prior[1]; } }
  if (['normal', 'nocoord', 'nofeat'].includes(q.get('mode'))) st.mode = q.get('mode');
  if (q.has('c')) { const [x, y] = q.get('c').split(',').map(Number); if (isFinite(x) && isFinite(y)) { st.cx = x; st.cy = y; } }
  root.querySelectorAll('[data-mode]').forEach(x => x.setAttribute('aria-pressed', x.dataset.mode === st.mode));

  function draw() {
    ctx.drawImage(img, 0, 0);
    const im = ctx.getImageData(0, 0, IW, IH), px = im.data;
    const lg = maskLogits(st.i, st.mode, st.cx, st.cy);
    if (st.others) {
      // ほかの牛のふつうのマスクの縁を細い白で
      const on = new Uint8Array(IW * IH);
      for (let j = 0; j < dets.length; j++) if (j !== st.i) upsample(own[j], (k, v) => { if (v > 0) on[k] = 1; });
      for (let y = 1; y < IH - 1; y++) for (let x = 1; x < IW - 1; x++) {
        const k = y * IW + x;
        if (on[k] && (!on[k - 1] || !on[k + 1] || !on[k - IW] || !on[k + IW])) { px[4 * k] = 255; px[4 * k + 1] = 255; px[4 * k + 2] = 255; }
      }
    }
    upsample(lg, (k, v) => {
      let a;
      if (st.prob) a = 0.75 / (1 + Math.exp(-v));
      else a = v > 0 ? 0.58 : 0;
      if (a > 0.004) {
        px[4 * k] = px[4 * k] * (1 - a) + shu[0] * a;
        px[4 * k + 1] = px[4 * k + 1] * (1 - a) + shu[1] * a;
        px[4 * k + 2] = px[4 * k + 2] * (1 - a) + shu[2] * a;
      }
    });
    ctx.putImageData(im, 0, 0);
    // 箱と中心
    const d = dets[st.i];
    ctx.lineWidth = 2; ctx.strokeStyle = 'rgba(255,255,255,.9)'; ctx.setLineDash([6, 4]);
    ctx.strokeRect(d.box[0], d.box[1], d.box[2] - d.box[0], d.box[3] - d.box[1]);
    ctx.setLineDash([]);
    ctx.beginPath(); ctx.arc(st.cx, st.cy, 9, 0, 7); ctx.fillStyle = '#fff'; ctx.fill(); ctx.lineWidth = 3; ctx.strokeStyle = '#111'; ctx.stroke();
    ctx.font = '600 15px "IBM Plex Mono", monospace'; ctx.fillStyle = '#fff'; ctx.strokeStyle = '#111'; ctx.lineWidth = 3;
    for (let j = 0; j < dets.length; j++) {
      const t = '#' + j, x = dets[j].box[0] + 3, y = dets[j].box[1] + 15;
      ctx.strokeText(t, x, y); ctx.fillText(t, x, y);
    }
    // 読み取り
    const mine = own[st.i];
    let area = 0, onOthers = 0, onSelf = 0;
    for (let n = 0; n < N; n++) {
      if (lg[n] <= 0) continue;
      area++;
      if (mine[n] > 0) { onSelf++; continue; }
      for (let j = 0; j < dets.length; j++) if (j !== st.i && own[j][n] > 0) { onOthers++; break; }
    }
    const moved = Math.hypot(st.cx - d.prior[0], st.cy - d.prior[1]) > 0.5;
    $('lab-read').innerHTML =
      `牛 <b>#${st.i}</b>（点数 ${d.score.toFixed(2)}、担当の点の stride ${d.stride} → 相対座標の物差し ${8 * d.stride} 画素）` +
      `${moved ? `、中心を (${Math.round(st.cx)}, ${Math.round(st.cy)}) に動かした` : ''}<br>` +
      `マスク：1/8 の格子で <b>${area}</b> 個（ふつうの自分のマスクは ${own[st.i].reduce((a, v) => a + (v > 0), 0)} 個）` +
      `、そのうちほかの牛のマスクの上 <b>${onOthers}</b> 個${area ? `（${(100 * onOthers / area).toFixed(0)}%）` : ''}`;
    drawKernel();
  }

  // ---- 169 個の数を表で ----
  const kc = $('lab-kernel');
  function drawKernel() {
    const p = P[st.i];
    const parts = [['W¹ 8×10', p.W1, 8, 10], ['b¹', p.b1, 8, 1], ['W² 8×8', p.W2, 8, 8], ['b²', p.b2, 8, 1], ['W³', p.W3, 1, 8], ['b³', [p.b3], 1, 1]];
    if (!kc.dataset.built) {
      kc.innerHTML = parts.map((q, i) => `<figure><canvas id="kc${i}"></canvas><figcaption>${q[0]}</figcaption></figure>`).join('') +
        '<figure><figcaption>W¹ の列＝ x, y（相対座標）, f1…f8（特徴）。朱は正、藍は負。各表の中で最大の絶対値に合わせた濃さ。</figcaption></figure>';
      kc.dataset.built = 1;
    }
    const cell = 14, ai = hex(css.getPropertyValue('--ai').trim() || '#284e6e'), paper = hex(css.getPropertyValue('--paper').trim() || '#f4efe4');
    parts.forEach((q, i) => {
      const c = $('kc' + i), [_, v, r, cl] = q;
      c.width = cl * cell; c.height = r * cell;
      const g = c.getContext('2d');
      const mx = Math.max(1e-9, ...Array.from(v, Math.abs));
      for (let a = 0; a < r; a++) for (let b = 0; b < cl; b++) {
        const t = v[a * cl + b] / mx, col = t > 0 ? shu : ai, s = Math.abs(t);
        g.fillStyle = `rgb(${paper.map((pv, k) => Math.round(pv * (1 - s) + col[k] * s)).join(',')})`;
        g.fillRect(b * cell, a * cell, cell, cell);
      }
      if (i === 0) { g.strokeStyle = 'rgba(0,0,0,.5)'; g.beginPath(); g.moveTo(2 * cell, 0); g.lineTo(2 * cell, r * cell); g.stroke(); }
    });
  }

  // ---- マスク特徴 8 チャネル ----
  const pr = $('lab-protos');
  pr.innerHTML = Array.from({ length: C }, (_, c) => `<figure><canvas id="pc${c}" width="${FW}" height="${FH}"></canvas><figcaption>f${c + 1}</figcaption></figure>`).join('');
  for (let c = 0; c < C; c++) {
    const g = $('pc' + c).getContext('2d'), im = g.createImageData(FW, FH);
    let lo = Infinity, hi = -Infinity;
    for (let n = 0; n < N; n++) { const v = F[c * N + n]; if (v < lo) lo = v; if (v > hi) hi = v; }
    for (let n = 0; n < N; n++) {
      const t = (F[c * N + n] - lo) / (hi - lo || 1), v = Math.round(250 - 225 * t);
      im.data[4 * n] = v; im.data[4 * n + 1] = v - 6 * (1 - t); im.data[4 * n + 2] = v - 16 * (1 - t); im.data[4 * n + 3] = 255;
    }
    g.putImageData(im, 0, 0);
  }

  // ---- 操作 ----
  function toCanvas(e) {
    const r = cv.getBoundingClientRect();
    return [(e.clientX - r.left) * IW / r.width, (e.clientY - r.top) * IH / r.height];
  }
  cv.addEventListener('pointerdown', e => {
    const [x, y] = toCanvas(e);
    const r = cv.getBoundingClientRect(), tol = 16 * IW / r.width;
    if (Math.hypot(x - st.cx, y - st.cy) < tol) { st.drag = true; cv.setPointerCapture(e.pointerId); return; }
    // 箱の中で、担当の点が一番近い牛を選ぶ
    let best = -1, bd = Infinity;
    dets.forEach((d, j) => {
      if (x < d.box[0] || x > d.box[2] || y < d.box[1] || y > d.box[3]) return;
      const dd = Math.hypot(x - d.prior[0], y - d.prior[1]);
      if (dd < bd) { bd = dd; best = j; }
    });
    if (best >= 0) { st.i = best; st.cx = dets[best].prior[0]; st.cy = dets[best].prior[1]; draw(); }
  });
  let pending = false;
  cv.addEventListener('pointermove', e => {
    if (!st.drag) return;
    [st.cx, st.cy] = toCanvas(e);
    st.cx = Math.max(0, Math.min(IW, st.cx)); st.cy = Math.max(0, Math.min(IH, st.cy));
    if (!pending) { pending = true; requestAnimationFrame(() => { pending = false; draw(); }); }
  });
  cv.addEventListener('pointerup', () => { st.drag = false; });
  cv.addEventListener('pointercancel', () => { st.drag = false; });
  root.querySelectorAll('[data-mode]').forEach(b => b.addEventListener('click', () => {
    st.mode = b.dataset.mode;
    root.querySelectorAll('[data-mode]').forEach(x => x.setAttribute('aria-pressed', x === b));
    draw();
  }));
  $('lab-prob').addEventListener('change', e => { st.prob = e.target.checked; draw(); });
  $('lab-oth').addEventListener('change', e => { st.others = e.target.checked; draw(); });
  $('lab-reset').addEventListener('click', () => { const d = dets[st.i]; st.cx = d.prior[0]; st.cy = d.prior[1]; draw(); });
  $('lab-jump').addEventListener('click', () => {
    // 同じ 169 個のまま、中心だけを別の牛（次の番号）の担当の点へ
    const j = (st.i + 1) % dets.length; st.cx = dets[j].prior[0]; st.cy = dets[j].prior[1]; draw();
  });
  draw();
  root.classList.add('ready');
})();
