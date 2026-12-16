#!/usr/bin/env python3
"""FCOS のページの手計算の数字を出す（標準ライブラリだけ）。public/lab/fcos.js の正例の決まりと同じ計算。"""
import math

W, H = 640, 480
LV = [('P3', 8, 0, 64), ('P4', 16, 64, 128), ('P5', 32, 128, 256), ('P6', 64, 256, 512), ('P7', 128, 512, math.inf)]


def assign(boxes, L, fpn=True, cs=False):
    name, s, lo, hi = L
    nx, ny = math.ceil(W / s), math.ceil(H / s)
    cnt = [0] * len(boxes); amb = 0
    for iy in range(ny):
        for ix in range(nx):
            px, py = (ix + .5) * s, (iy + .5) * s
            best, ba, cand = -1, math.inf, 0
            for k, (x, y, w, h) in enumerate(boxes):
                l, t, r, b = px - x, py - y, x + w - px, y + h - py
                if min(l, t, r, b) <= 0: continue
                if cs:
                    cx, cy, rad = x + w / 2, y + h / 2, 1.5 * s
                    if not (max(cx - rad, x) < px < min(cx + rad, x + w) and max(cy - rad, y) < py < min(cy + rad, y + h)): continue
                m = max(l, t, r, b)
                if fpn and not (lo <= m <= hi): continue
                cand += 1
                if w * h < ba: ba, best = w * h, k
            if best >= 0: cnt[best] += 1
            amb += cand > 1
    return cnt, amb


def table(title, boxes, cs=False):
    print('==', title, boxes, 'center sampling' if cs else '')
    for L in LV:
        c, a = assign(boxes, L, True, cs)
        if sum(c): print(f'  {L[0]}: A {c[0]}  B {c[1]}  あいまい {a} ({100 * a / max(1, sum(c)):.0f}%)')
    c, a = assign(boxes, LV[1], False, cs)
    print(f'  FPN なし（P4 だけ）: A {c[0]}  B {c[1]}  あいまい {a} ({100 * a / max(1, sum(c)):.0f}%)')


table('はじめの配置', [(60, 50, 300, 230), (320, 250, 110, 90)])
table('はじめの配置', [(60, 50, 300, 230), (320, 250, 110, 90)], cs=True)
table('同じ大きさで重ねる', [(120, 120, 200, 170), (230, 170, 200, 170)])

print('== center-ness（横だけずらす。縦は真ん中）')
for f in [.5, .25, .1]:
    v = min(f, 1 - f) / max(f, 1 - f)
    print(f'  左から幅の {f:.0%} の点: 平方根なし {v:.3f}  平方根あり {math.sqrt(v):.3f}')

print('== 出力の数（1 点あたり）')
print('  FCOS: 80 + 4 + 1 =', 80 + 4 + 1, ' / アンカー 9 個: 9 × (80 + 4) =', 9 * (80 + 4), ' 比', round(9 * 84 / 84, 1), '（center-ness を除く）')
n = sum(math.ceil(800 / s) * math.ceil(1344 / s) for s in (8, 16, 32, 64, 128))
print('  800×1344 の入力の点の数（P3〜P7）:', n, ' アンカー 9 個なら', 9 * n)
