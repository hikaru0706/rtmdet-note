#!/usr/bin/env python3
"""本文に書く数値を計算して確かめる（標準ライブラリだけ）。  python3 tools/verify.py"""
import json, math, pathlib

R = pathlib.Path(__file__).resolve().parent


def bce(p, y):
    return -(y * math.log(p) + (1 - y) * math.log(1 - p))


print('== 分類コスト（式 2）: CE(P, Y) × (Y − P)^2 ==')
for P, iou in [(0.9, 0.9), (0.9, 0.3), (0.3, 0.9), (0.3, 0.3)]:
    hard = bce(P, 1.0) * (1.0 - P) ** 2
    soft = bce(P, iou) * (iou - P) ** 2
    print(f'P={P} IoU={iou}: 2 値 {hard:.4f}  ソフト {soft:.4f}  回帰 -logIoU×3 {-3 * math.log(iou):.3f}'
          f'  合計(2値) {hard - 3 * math.log(iou):.3f}  合計(ソフト) {soft - 3 * math.log(iou):.3f}')

print('== −log IoU と GIoU 損失 1−IoU（箱が重なるとき GIoU≈IoU の近似ではない。範囲だけ） ==')
for iou in [0.95, 0.9, 0.7, 0.5, 0.3, 0.1, 0.05, 0.01]:
    print(f'IoU={iou}: -log={-math.log(iou):.3f}  ×3={-3 * math.log(iou):.3f}  1-IoU={1 - iou:.2f}')

print('== 柔らかい中心の事前分布 10^(d−3)（d は段の幅で割った距離） ==')
for d in [0, 1, 2, 2.5, 3, 3.5, 4, 5]:
    print(f'd={d}: {10 ** (d - 3):.4g}')

print('== dynamic k ==')
for ious in [[0.82, 0.8, 0.77, 0.74, 0.7, 0.66, 0.61, 0.55, 0.48, 0.4, 0.31, 0.22, 0.15],
             [0.42, 0.35, 0.3, 0.22, 0.15, 0.1, 0.05, 0.03, 0, 0, 0, 0, 0]]:
    print(f'sum={sum(ious):.2f} -> k={max(1, int(sum(ious)))}')

print('== 畳み込みのパラメータ数（C=96） ==')
C = 96
print('3x3 通常', 9 * C * C, ' 5x5 通常', 25 * C * C, ' 5x5 dw + 1x1 pw', 25 * C + C * C,
      ' 比', round(25 * C * C / (25 * C + C * C), 1))
print('受容野（stride 1 で k×k を n 回重ねる）: 3x3 は 1+2n、5x5 は 1+4n')

print('== 動的畳み込み ==')
w = [(8 + 2) * 8, 8 * 8, 8 * 1]; b = [8, 8, 1]
print('重み', w, '和', sum(w), ' バイアス', b, '和', sum(b), ' 合計', sum(w) + sum(b), ' 層ごと', [w[i] + b[i] for i in range(3)])
macs = sum(w)
print('1 画素の積和', macs, ' 80x80 で', macs * 6400, ' 100 個で', macs * 6400 * 100)
mrcnn = 4 * 9 * 256 * 256
print('Mask R-CNN の 3x3x256 を 4 層: 1 画素', mrcnn, ' 14x14 で', mrcnn * 196, ' 比', round(mrcnn * 196 / (macs * 6400)))
print('パラメータ: Mask R-CNN の 4 層 conv', 4 * (9 * 256 * 256 + 256))

print('== 点の数（640×640） ==', sum((640 // s) ** 2 for s in (8, 16, 32)))
print('== 相対座標の物差し 8×stride ==', {s: 8 * s for s in (8, 16, 32)})

M = json.loads((R / 'measure.json').read_text())
P = M['params']
print('== パラメータ（実測） ==')
for k in ['ins_total', 'det_total', 'backbone', 'neck', 'head', 'det_head', 'cls_tower', 'kernel_tower', 'mask_feat_head', 'rtm_cls', 'rtm_reg', 'rtm_kernel']:
    print(k, P[k], f'{P[k] / 1e6:.3f}M')
print('det: backbone %.1f%% neck %.1f%% head %.1f%%' % tuple(100 * P[k] / P['det_total'] for k in ['backbone', 'neck', 'det_head']))
print('ins: backbone %.1f%% neck %.1f%% head %.1f%%' % tuple(100 * P[k] / P['ins_total'] for k in ['backbone', 'neck', 'head']))
print('ins/det - 1 = %.1f%%' % (100 * P['ins_over_det']))
for a, b in [(4.8, 5.6), (8.99, 10.2), (24.7, 27.6), (52.3, 57.4), (94.9, 102.7)]:
    print(f'論文の表 2・3: {a}->{b} +{100 * (b / a - 1):.1f}%')
G = M['gpu']
print('== 時間（実測） ==')
print({k: round(v, 3) for k, v in G.items() if isinstance(v, float)})
print('重複をやめた差: graph head %.3f→%.3f (%.0f%%)  graph all %.3f→%.3f (%.0f%%)' % (
    G['graph_head_fp16_ms'], G['graph_head_dedup_fp16_ms'], 100 * (1 - G['graph_head_dedup_fp16_ms'] / G['graph_head_fp16_ms']),
    G['graph_all_fp16_ms'], G['graph_all_dedup_fp16_ms'], 100 * (1 - G['graph_all_dedup_fp16_ms'] / G['graph_all_fp16_ms'])))
for K, d in G['mask_by_K'].items():
    print(K, {k: round(v, 3) for k, v in d.items()})

L = json.loads((R.parent / 'public/lab/leak.json').read_text())['total']
print('== 牛の実験 ==', L, ' 増え方 ×%.1f' % (L['nocoord_px'] / L['own_px']))

# ---- mAP のページ（/map）の例（pycocotools の COCOeval と同じ 101 点の補間） ----
def ap101(hits, ngt):
    c, P, R = 0, [], []
    for i, h in enumerate(hits, 1):
        c += h; P.append(c / i); R.append(c / ngt)
    for i in range(len(P) - 2, -1, -1):  # 右から見て、それより右で一番高い適合率に置き換える
        P[i] = max(P[i], P[i + 1])
    tot = 0
    for k in range(101):
        idx = next((i for i, r in enumerate(R) if r >= k / 100), None)  # searchsorted(side='left') と同じ
        tot += P[idx] if idx is not None else 0
    return tot / 101


print('== AP の例（101 点） ==')
for hits, n in [((1, 1, 0, 1, 0), 3), ((0, 1, 1, 0, 1), 3), ((1, 1, 1, 0, 0), 3), ((1, 1, 0, 1, 0), 4), ((0, 0, 1, 1, 1), 3)]:
    print(hits, '正解', n, 'AP', round(ap101(hits, n), 3))
