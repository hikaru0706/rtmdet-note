// mAP のページ：5 個の検出の当たり・外れを切り替えると、適合率・再現率の曲線と AP が変わる
// AP の計算は pycocotools の COCOeval と同じ（右から最大で単調にし、再現率 0, 0.01, …, 1 の 101 点で読む）
(function () {
  const root = document.getElementById('aplab');
  if (!root) return;
  const SCORES = [0.92, 0.85, 0.71, 0.58, 0.40];
  const st = { hits: [1, 1, 0, 1, 0], n: 3, msg: '' };
  const NS = 'http://www.w3.org/2000/svg';

  function calc() {
    let c = 0;
    const P = [], R = [];
    st.hits.forEach((h, i) => { c += h; P.push(c / (i + 1)); R.push(c / st.n); });
    const M = P.slice();
    for (let i = M.length - 2; i >= 0; i--) M[i] = Math.max(M[i], M[i + 1]);
    const q = [];
    for (let k = 0; k <= 100; k++) {
      const i = R.findIndex(r => r >= k / 100 - 1e-12);
      q.push(i < 0 ? 0 : M[i]);
    }
    return { P, R, q, ap: q.reduce((a, b) => a + b, 0) / 101 };
  }

  const fr = (a, b) => `${a}/${b}`;
  function draw() {
    const { P, R, q, ap } = calc();
    // 表
    let c = 0;
    document.getElementById('ap-rows').innerHTML = st.hits.map((h, i) => {
      c += h;
      return `<tr><td class="num">${i + 1}</td><td class="num">${SCORES[i].toFixed(2)}</td>` +
        `<td><button class="hm${h ? ' hit' : ''}" data-i="${i}" aria-pressed="${!!h}">${h ? '○ 当たり' : '× 外れ'}</button></td>` +
        `<td class="num">${fr(c, i + 1)}=${P[i].toFixed(2)}</td><td class="num">${fr(c, st.n)}=${R[i].toFixed(2)}</td></tr>`;
    }).join('');
    // 曲線
    const svg = document.getElementById('ap-pr');
    const L = 44, T = 20, W = 260, H = 182;
    const X = r => L + r * W, Y = p => T + (1 - p) * H;
    let area = `M${X(0)},${Y(0)}`;
    for (let k = 0; k <= 100; k++) area += ` L${X(k / 100)},${Y(q[k])} L${X(Math.min(1, (k + 1) / 100))},${Y(q[k])}`;
    area += ` L${X(1)},${Y(0)} Z`;
    let line = '';
    for (let k = 0; k <= 100; k++) line += `${k ? ' L' : 'M'}${X(k / 100)},${Y(q[k])} L${X(Math.min(1, (k + 1) / 100))},${Y(q[k])}`;
    let s = `<path d="${area}" style="fill:var(--shu-soft);stroke:none"/>`;
    s += `<path d="${line}" style="fill:none;stroke:var(--shu);stroke-width:1.8"/>`;
    s += `<path d="M${X(0)},${Y(1)} L${X(0)},${Y(0)} L${X(1)},${Y(0)}" class="ln"/>`;
    [0, 0.5, 1].forEach(v => {
      s += `<text x="${X(v)}" y="${Y(0) + 15}" font-size="11" text-anchor="middle" class="mono">${v}</text>`;
      s += `<text x="${L - 6}" y="${Y(v) + 4}" font-size="11" text-anchor="end" class="mono">${v}</text>`;
      if (v) s += `<path d="M${X(0)},${Y(v)} L${X(1)},${Y(v)}" class="ln2"/>`;
    });
    s += `<text x="${X(0.5)}" y="${Y(0) + 30}" font-size="12" text-anchor="middle">再現率 R</text>`;
    s += `<text x="12" y="${Y(0.5)}" font-size="12" text-anchor="middle" transform="rotate(-90 12 ${Y(0.5)})">適合率 P</text>`;
    // 1 つずつ下りたときの点（ならす前の値）
    P.forEach((p, i) => {
      s += `<circle cx="${X(R[i])}" cy="${Y(p)}" r="4.5" style="fill:${st.hits[i] ? 'var(--ink)' : 'var(--paper)'};stroke:var(--ink);stroke-width:1.4"/>`;
      s += `<text x="${X(R[i]) + 7}" y="${Y(p) - 6}" font-size="11" class="mono">${i + 1}</text>`;
    });
    svg.innerHTML = s;
    document.getElementById('ap-read').innerHTML =
      `AP = <b>${ap.toFixed(3)}</b>（朱の面積。101 点で読んだ適合率の平均）／ 最後の再現率 <b>${R[R.length - 1].toFixed(2)}</b>` +
      (st.msg ? `／ ${st.msg}` : '');
    root.querySelectorAll('[data-n]').forEach(b => b.setAttribute('aria-pressed', +b.dataset.n === st.n));
  }

  root.addEventListener('click', e => {
    const b = e.target.closest('button');
    if (!b) return;
    st.msg = '';
    if (b.dataset.i !== undefined) {
      const i = +b.dataset.i;
      const nh = st.hits.reduce((a, x) => a + x, 0);
      if (!st.hits[i] && nh >= st.n) st.msg = `正解は ${st.n} 個なので、当たりは ${st.n} 個まで`;
      else st.hits[i] = 1 - st.hits[i];
    } else if (b.dataset.n) {
      st.n = +b.dataset.n;
      // 正解を減らしたら、多すぎる当たりを下から外れにする
      for (let i = st.hits.length - 1, nh = st.hits.reduce((a, x) => a + x, 0); i >= 0 && nh > st.n; i--) if (st.hits[i]) { st.hits[i] = 0; nh--; }
    } else if (b.dataset.preset) {
      st.hits = b.dataset.preset.split(',').map(Number); st.n = 3;
    }
    draw();
  });
  draw();
})();

// mAP のページ：TP・FP・FN の実例。牛の写真の一部（元の写真の x 360〜930、y 115〜395）に、正解 5 頭と検出 7 個
// 当て方は COCOeval.evaluateImg と同じ（点数の高い順に、まだ当たっていない正解のうち IoU が最大のもの、しきい値以上）。tools/verify.py と同じ数
(function () {
  const root = document.getElementById('tflab');
  if (!root) return;
  const OX = 360, OY = 115;
  const GT = { A: [388, 136, 486, 226], B: [456, 199, 569, 297], C: [593, 163, 722, 254], D: [790, 170, 867, 261], E: [801, 281, 905, 382] };
  // 名前・クラス・点数・箱・ラベルの位置（上 t / 下 b）・説明の手がかり
  const DETS = [
    { n: '①', c: '牛', s: 0.93, b: [596, 160, 724, 257], at: 't' },
    { n: '②', c: '牛', s: 0.88, b: [385, 139, 489, 229], at: 't' },
    { n: '③', c: '牛', s: 0.81, b: [612, 172, 738, 264], at: 'b', hint: '同じ牛に 2 つ目' },
    { n: '④', c: '牛', s: 0.74, b: [820, 292, 922, 392], at: 't', hint: '位置のずれ' },
    { n: '⑦', c: '馬', s: 0.70, b: [788, 172, 869, 263], at: 't' },
    { n: '⑤', c: '牛', s: 0.62, b: [612, 318, 690, 376], at: 't' },
    { n: '⑥', c: '牛', s: 0.55, b: [388, 136, 569, 297], at: 'b', hint: '2 頭をまとめた箱' }];
  const st = { iou: 0.5, thr: 0 };
  const NS = 'http://www.w3.org/2000/svg';
  const iou = (a, b) => {
    const w = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])), h = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1])), i = w * h;
    const ar = z => (z[2] - z[0]) * (z[3] - z[1]);
    return i / (ar(a) + ar(b) - i);
  };

  function judge() {
    const used = {}, out = [];
    for (const d of DETS) { // DETS は点数の高い順
      const best = Object.entries(GT).map(([g, gb]) => [g, iou(d.b, gb)]).sort((x, y) => y[1] - x[1])[0];
      const r = { d, best };
      if (d.c !== '牛') { r.v = 'skip'; r.why = '「馬」と答えた箱。牛の表では数えない（馬の表で FP）'; }
      else if (d.s < st.thr) { r.v = 'off'; r.why = '点数がしきい値より低いので、出していない'; }
      else {
        let g = null, bi = Math.min(st.iou, 1 - 1e-10);
        for (const [k, gb] of Object.entries(GT)) { if (used[k]) continue; const u = iou(d.b, gb); if (u >= bi) { g = k; bi = u; } }
        if (g) { used[g] = d.n; r.v = 'tp'; r.why = `牛 ${g} に当たり`; }
        else {
          r.v = 'fp';
          if (best[1] === 0) r.why = 'どの牛とも重ならない（草だけ）';
          else if (best[1] >= st.iou && used[best[0]]) r.why = `牛 ${best[0]} には ${used[best[0]]} が先に当たっている（同じ牛に 2 つ目）`;
          else r.why = `一番重なる牛 ${best[0]} とも IoU ${best[1].toFixed(2)} で、${st.iou} に届かない` + (d.hint ? `（${d.hint}）` : '');
        }
      }
      out.push(r);
    }
    return { out, fn: Object.keys(GT).filter(g => !used[g]) };
  }

  const el = (tag, attrs, text) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (text) e.textContent = text; return e; };
  function tag(svg, x, y, text, fill, below) {
    const t = el('text', { x: x + 4, y: 0, 'font-size': 13, style: 'fill:var(--paper);font-weight:700' }, text);
    svg.appendChild(t);
    const w = t.getBBox().width + 8, h = 17;
    const ty = below ? y : y - h;
    t.setAttribute('y', ty + 13);
    svg.insertBefore(el('rect', { x, y: ty, width: w, height: h, style: `fill:${fill}` }), t);
  }

  function draw() {
    const { out, fn } = judge();
    const svg = document.getElementById('tf-svg');
    svg.textContent = '';
    svg.appendChild(el('image', { href: '/lab/tpfp.jpg', x: 0, y: 0, width: 570, height: 280 }));
    for (const [g, b] of Object.entries(GT)) {
      svg.appendChild(el('rect', { x: b[0] - OX, y: b[1] - OY, width: b[2] - b[0], height: b[3] - b[1], style: 'fill:none;stroke:#f4efe4;stroke-width:1.8;stroke-dasharray:6 4' }));
    }
    const C = { tp: 'var(--ai)', fp: 'var(--shu)', off: 'var(--muted)', skip: 'var(--muted)' };
    for (const r of out) {
      const b = r.d.b, x = b[0] - OX, y = b[1] - OY;
      svg.appendChild(el('rect', { x, y, width: b[2] - b[0], height: b[3] - b[1],
        style: `fill:none;stroke:${C[r.v]};stroke-width:${r.v === 'off' ? 1.5 : 2.6}` + (r.v === 'off' || r.v === 'skip' ? ';stroke-dasharray:3 3' : '') }));
    }
    for (const r of out) { // ラベルは箱のあとに描いて、線に隠れないようにする
      const b = r.d.b, x = b[0] - OX, below = r.d.at === 'b';
      const lab = `${r.d.n} ${r.d.c === '牛' ? '' : r.d.c + ' '}${r.d.s.toFixed(2)}` + (r.v === 'tp' ? ' TP' : r.v === 'fp' ? ' FP' : '');
      tag(svg, x, below ? b[3] - OY + 1 : b[1] - OY - 1, lab, C[r.v], below);
    }
    for (const [g, b] of Object.entries(GT)) {
      tag(svg, b[0] - OX + 2, b[3] - OY - 2, fn.includes(g) ? `${g} 見落とし（FN）` : g, fn.includes(g) ? 'var(--shu)' : 'var(--ink)', false);
    }
    // 表
    const V = { tp: '<b class="tp">TP</b>', fp: '<b class="fp">FP</b>', off: '数えない', skip: '数えない' };
    document.getElementById('tf-rows').innerHTML = out.map(r =>
      `<tr${r.v === 'off' || r.v === 'skip' ? ' class="off"' : ''}><td>${r.d.n}${r.d.c === '牛' ? '' : ' ' + r.d.c}</td><td class="num">${r.d.s.toFixed(2)}</td>` +
      `<td class="num">${r.best[1] > 0 ? `${r.best[0]} ${r.best[1].toFixed(2)}` : 'なし'}</td><td class="why">${V[r.v]}　${r.why}</td></tr>`).join('');
    const tp = out.filter(r => r.v === 'tp').length, fp = out.filter(r => r.v === 'fp').length;
    document.getElementById('tf-read').innerHTML =
      `TP <b>${tp}</b>・FP <b>${fp}</b>・FN <b>${fn.length}</b>（見落とし：${fn.length ? fn.map(g => '牛 ' + g).join('・') : 'なし'}）` +
      ` → 適合率 ${tp}/${tp + fp} = <b>${tp + fp ? (tp / (tp + fp)).toFixed(2) : '―'}</b>・再現率 ${tp}/5 = <b>${(tp / 5).toFixed(2)}</b>`;
    root.querySelectorAll('[data-iou]').forEach(b => b.setAttribute('aria-pressed', +b.dataset.iou === st.iou));
    document.getElementById('tf-stv').textContent = st.thr.toFixed(2);
  }

  root.querySelectorAll('[data-iou]').forEach(b => b.addEventListener('click', () => { st.iou = +b.dataset.iou; draw(); }));
  document.getElementById('tf-st').addEventListener('input', e => { st.thr = +e.target.value; draw(); });
  draw();
})();
