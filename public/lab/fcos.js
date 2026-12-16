// FCOS のページの 2 つの実験
//  1) どの点が正例になるか：箱を動かすと、段ごとの正例の点・あいまいな点・center-ness が変わる
//     決まりは論文 3.1〜3.3 節と mmdetection 3.3.0 の FCOSHead._get_targets_single と同じ
//  2) 学習済みの重みで見る：公開の FCOS 2 つ（論文の版・改良版）が牛の写真に出した「牛の点数」と center-ness
(function () {
  const css = getComputedStyle(document.documentElement);
  const col = (n, d) => (css.getPropertyValue(n).trim() || d);
  const hex = h => { const m = h.replace('#', ''); return [0, 2, 4].map(i => parseInt(m.slice(i, i + 2), 16)); };

  // ---------------- 1) 正例の決まり ----------------
  const geo = document.getElementById('fg');
  if (geo) {
    const cv = document.getElementById('fg-cv'), g = cv.getContext('2d');
    const W = 640, H = 480; cv.width = W; cv.height = H;
    const LV = [ // 段・stride・担当する距離の範囲（max(l,t,r,b) がこの中なら、その段の正例になれる）
      { name: 'P3', s: 8, lo: 0, hi: 64 }, { name: 'P4', s: 16, lo: 64, hi: 128 }, { name: 'P5', s: 32, lo: 128, hi: 256 },
      { name: 'P6', s: 64, lo: 256, hi: 512 }, { name: 'P7', s: 128, lo: 512, hi: Infinity }];
    const boxes = [{ x: 60, y: 50, w: 300, h: 230, c: col('--shu', '#b0412b'), n: 'A' }, { x: 320, y: 250, w: 110, h: 90, c: col('--ai', '#284e6e'), n: 'B' }];
    const st = { lv: 0, fpn: true, cs: false, ctr: true, drag: null };
    const ink = hex(col('--ink', '#23201b'));

    // 1 つの段の、全部の点の割り当て
    function assign(L, fpn, cs) {
      const nx = Math.ceil(W / L.s), ny = Math.ceil(H / L.s), out = [];
      for (let iy = 0; iy < ny; iy++) for (let ix = 0; ix < nx; ix++) {
        const px = (ix + 0.5) * L.s, py = (iy + 0.5) * L.s; // mmdetection の点（offset 0.5）
        let best = -1, bestA = Infinity, cand = 0;
        boxes.forEach((b, k) => {
          const l = px - b.x, t = py - b.y, r = b.x + b.w - px, bt = b.y + b.h - py;
          if (Math.min(l, t, r, bt) <= 0) return; // 箱の外
          if (cs) { // center sampling：箱の中心から 1.5 stride の正方形（箱からはみ出す分は切る）の中だけ
            const cx = b.x + b.w / 2, cy = b.y + b.h / 2, rad = 1.5 * L.s;
            const x0 = Math.max(cx - rad, b.x), x1 = Math.min(cx + rad, b.x + b.w), y0 = Math.max(cy - rad, b.y), y1 = Math.min(cy + rad, b.y + b.h);
            if (!(px > x0 && px < x1 && py > y0 && py < y1)) return;
          }
          const m = Math.max(l, t, r, bt);
          if (fpn && !(m >= L.lo && m <= L.hi)) return; // この段の担当の大きさではない
          cand++;
          const a = b.w * b.h;
          if (a < bestA) { bestA = a; best = k; }
        });
        let ctr = 0;
        if (best >= 0) {
          const b = boxes[best], l = px - b.x, t = py - b.y, r = b.x + b.w - px, bt = b.y + b.h - py;
          ctr = Math.sqrt((Math.min(l, r) / Math.max(l, r)) * (Math.min(t, bt) / Math.max(t, bt)));
        }
        out.push({ px, py, k: best, amb: cand > 1, ctr });
      }
      return out;
    }

    function draw() {
      const fpn = st.fpn, L = fpn ? LV[st.lv] : LV[1];
      g.fillStyle = col('--paper2', '#ece5d6'); g.fillRect(0, 0, W, H);
      const pts = assign(L, fpn, st.cs);
      const dotR = Math.max(2.4, Math.min(7, L.s * 0.3));
      for (const p of pts) {
        if (p.k < 0) { g.fillStyle = `rgba(${ink[0]},${ink[1]},${ink[2]},.2)`; g.beginPath(); g.arc(p.px, p.py, Math.max(0.8, dotR * 0.45), 0, 7); g.fill(); continue; }
        const c = hex(boxes[p.k].c), a = st.ctr ? 0.15 + 0.85 * p.ctr : 0.9;
        g.fillStyle = `rgba(${c[0]},${c[1]},${c[2]},${a})`;
        g.beginPath(); g.arc(p.px, p.py, st.ctr ? dotR * (0.6 + 0.6 * p.ctr) : dotR, 0, 7); g.fill();
        if (p.amb) { g.strokeStyle = `rgb(${ink[0]},${ink[1]},${ink[2]})`; g.lineWidth = 1.4; g.beginPath(); g.arc(p.px, p.py, dotR + 2.5, 0, 7); g.stroke(); }
      }
      boxes.forEach(b => {
        g.strokeStyle = b.c; g.lineWidth = 2; g.strokeRect(b.x, b.y, b.w, b.h);
        g.fillStyle = b.c; g.fillRect(b.x + b.w - 9, b.y + b.h - 9, 9, 9);
        g.font = '600 14px "IBM Plex Mono", monospace'; g.fillText(`${b.n}  ${Math.round(b.w)}×${Math.round(b.h)}`, b.x + 4, b.y - 6 < 12 ? b.y + 16 : b.y - 6);
      });
      // 全段の集計
      const rows = (fpn ? LV : [LV[1]]).map(LL => {
        const ps = assign(LL, fpn, st.cs);
        const nA = ps.filter(p => p.k === 0).length, nB = ps.filter(p => p.k === 1).length, nm = ps.filter(p => p.amb).length;
        const pos = nA + nB;
        return `<tr${LL === L ? ' class="me"' : ''}><td>${LL.name}</td><td class="num">${LL.s}</td><td class="num">${fpn ? (LL.hi === Infinity ? `${LL.lo}〜` : `${LL.lo}〜${LL.hi}`) : '制限なし'}</td><td class="num">${nA}</td><td class="num">${nB}</td><td class="num">${nm}${pos ? `（${Math.round(100 * nm / pos)}%）` : ''}</td></tr>`;
      }).join('');
      document.getElementById('fg-tab').innerHTML = rows;
    }

    const toXY = e => { const r = cv.getBoundingClientRect(); return [(e.clientX - r.left) * W / r.width, (e.clientY - r.top) * H / r.height]; };
    cv.addEventListener('pointerdown', e => {
      const [x, y] = toXY(e), tol = 14 * W / cv.getBoundingClientRect().width;
      for (let k = boxes.length - 1; k >= 0; k--) {
        const b = boxes[k];
        if (Math.abs(x - (b.x + b.w)) < tol && Math.abs(y - (b.y + b.h)) < tol) { st.drag = { k, mode: 'size', x, y, b: { ...b } }; break; }
        if (x > b.x && x < b.x + b.w && y > b.y && y < b.y + b.h) { st.drag = { k, mode: 'move', x, y, b: { ...b } }; break; }
      }
      if (st.drag) cv.setPointerCapture(e.pointerId);
    });
    let pend = false;
    cv.addEventListener('pointermove', e => {
      if (!st.drag) return;
      const [x, y] = toXY(e), d = st.drag, b = boxes[d.k];
      if (d.mode === 'move') {
        b.x = Math.max(0, Math.min(W - b.w, d.b.x + x - d.x)); b.y = Math.max(0, Math.min(H - b.h, d.b.y + y - d.y));
      } else {
        b.w = Math.max(16, Math.min(W - b.x, d.b.w + x - d.x)); b.h = Math.max(16, Math.min(H - b.y, d.b.h + y - d.y));
      }
      if (!pend) { pend = true; requestAnimationFrame(() => { pend = false; draw(); }); }
    });
    const up = () => { st.drag = null; };
    cv.addEventListener('pointerup', up); cv.addEventListener('pointercancel', up);
    geo.querySelectorAll('[data-lv]').forEach(b => b.addEventListener('click', () => {
      st.lv = +b.dataset.lv; geo.querySelectorAll('[data-lv]').forEach(x => x.setAttribute('aria-pressed', x === b)); draw();
    }));
    document.getElementById('fg-fpn').addEventListener('change', e => {
      // FPN なしは P4 だけの 1 段（論文の表 1・表 2 と同じ）。段のボタンは P4 だけを押した形にして止める
      st.fpn = e.target.checked;
      geo.querySelectorAll('[data-lv]').forEach(x => {
        x.disabled = !st.fpn; x.style.opacity = st.fpn ? '' : '.45';
        x.setAttribute('aria-pressed', st.fpn ? (+x.dataset.lv === st.lv) : (x.dataset.lv === '1'));
      });
      draw();
    });
    document.getElementById('fg-cs').addEventListener('change', e => { st.cs = e.target.checked; draw(); });
    document.getElementById('fg-ctr').addEventListener('change', e => { st.ctr = e.target.checked; draw(); });
    document.getElementById('fg-same').addEventListener('click', () => {
      Object.assign(boxes[0], { x: 120, y: 120, w: 200, h: 170 }); Object.assign(boxes[1], { x: 230, y: 170, w: 200, h: 170 }); draw();
    });
    document.getElementById('fg-reset').addEventListener('click', () => {
      Object.assign(boxes[0], { x: 60, y: 50, w: 300, h: 230 }); Object.assign(boxes[1], { x: 320, y: 250, w: 110, h: 90 }); draw();
    });
    draw();
  }

  // ---------------- 2) 学習済みの重みで見る ----------------
  const real = document.getElementById('fr');
  if (real) {
    const cv = document.getElementById('fr-cv'), g = cv.getContext('2d');
    const st = { model: 'paper', lv: 0, map: 'prod' };
    const data = {};
    const img = new Image(); img.src = '/lab/cows.jpg';
    Promise.all([fetch('/lab/fcos_paper.json').then(r => r.json()), fetch('/lab/fcos.json').then(r => r.json()), img.decode()]).then(([a, b]) => {
      data.paper = a; data.improved = b;
      cv.width = a.image.w; cv.height = a.image.h;
      draw();
    });
    const ai = hex(col('--ai', '#284e6e'));
    function draw() {
      const D = data[st.model]; if (!D) return;
      const L = D.levels[st.lv], s = L.stride;
      g.drawImage(img, 0, 0);
      g.fillStyle = 'rgba(244,239,228,.55)'; g.fillRect(0, 0, cv.width, cv.height); // 写真を薄くして、点の値を見やすく
      let n = 0;
      for (let y = 0; y < L.h; y++) for (let x = 0; x < L.w; x++) {
        const k = y * L.w + x, cw = L.cow[k], ct = L.ctr[k];
        let v;
        if (st.map === 'cow') v = cw;
        else if (st.map === 'ctr') v = cw > 0.05 ? ct : 0; // center-ness は物体の上でだけ学習しているので、牛の点数 0.05 以上の点だけ
        else v = cw * ct;
        if (v > 0.05) n++;
        if (v <= 0.02) continue;
        g.fillStyle = `rgba(${ai[0]},${ai[1]},${ai[2]},${Math.min(0.9, 0.12 + v * 1.4)})`;
        g.fillRect(x * s, y * s, s, s);
      }
      // この段から出た最終の検出
      g.lineWidth = 2; g.font = '600 13px "IBM Plex Mono", monospace';
      for (const d of D.dets) {
        const here = d.level === L.name;
        g.strokeStyle = here ? '#111' : 'rgba(0,0,0,.35)'; g.setLineDash(here ? [] : [4, 4]);
        g.strokeRect(d.box[0], d.box[1], d.box[2] - d.box[0], d.box[3] - d.box[1]);
        if (here) {
          const px = (d.point[0] + 0.5) * s, py = (d.point[1] + 0.5) * s;
          g.setLineDash([]); g.fillStyle = '#fff'; g.beginPath(); g.arc(px, py, 5, 0, 7); g.fill(); g.strokeStyle = '#111'; g.stroke();
        }
      }
      g.setLineDash([]);
      const nd = D.dets.filter(d => d.level === L.name).length;
      const label = { cow: '牛の点数', ctr: 'center-ness（牛の点数 0.05 以上の点）', prod: '牛の点数 × center-ness' }[st.map];
      document.getElementById('fr-read').innerHTML =
        `${st.model === 'paper' ? '論文の版' : '改良版'}・${L.name}（stride ${s}、${L.w}×${L.h} 点、担当 ${L.range[0]}〜${L.range[1] ?? ''}）：${label} が 0.05 より大きい点 <b>${n}</b> 個` +
        `／この段から出た最終の検出（点数×center-ness ${D.show} 以上）<b>${nd}</b> 個（実線の箱、白い点がそれを出した点）`;
    }
    real.querySelectorAll('[data-m]').forEach(b => b.addEventListener('click', () => {
      st.model = b.dataset.m; real.querySelectorAll('[data-m]').forEach(x => x.setAttribute('aria-pressed', x === b)); draw();
    }));
    real.querySelectorAll('[data-rl]').forEach(b => b.addEventListener('click', () => {
      st.lv = +b.dataset.rl; real.querySelectorAll('[data-rl]').forEach(x => x.setAttribute('aria-pressed', x === b)); draw();
    }));
    real.querySelectorAll('[data-map]').forEach(b => b.addEventListener('click', () => {
      st.map = b.dataset.map; real.querySelectorAll('[data-map]').forEach(x => x.setAttribute('aria-pressed', x === b)); draw();
    }));
  }
})();
