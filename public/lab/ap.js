// トップの「AP とは何か」：5 個の検出の当たり・外れを切り替えると、適合率・再現率の曲線と AP が変わる
// AP の計算は pycocotools の COCOeval と同じ（右から最大で単調にし、再現率 0, 0.01, …, 1 の 101 点で読む）
(function () {
  const root = document.getElementById('ap');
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
    const L = 44, T = 12, W = 260, H = 190;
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
