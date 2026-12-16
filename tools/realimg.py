#!/usr/bin/env python3
"""公開の RTMDet-Ins-tiny（COCO）を CC0 の牛の写真に当て、ページの実験に使う数値と図を書き出す。

出力（public/lab/）:
  cows.jpg        入力（切り抜き・パディング前の画像そのもの）
  feat.bin        マスク特徴 8×h×w（float32, C 順）
  lab.json        検出（箱・点数・ラベル・事前点・段の幅・169 個の数）と形
  leak.json       相対座標を 0 にしたときの漏れの集計
使い方:  python tools/realimg.py
"""
import json, pathlib

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import measure

ROOT = pathlib.Path(__file__).resolve().parent
OUT = ROOT.parent / 'public' / 'lab'
CROP = (120, 280, 1240, 680)  # x1, y1, x2, y2（元の 1280×853 の中）
SCORE = 0.3


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    model, cfg = measure.build('rtmdet-ins_tiny_8xb32-300e_coco.py', ROOT / 'weights/rtmdet-ins_tiny_coco.pth')
    h = model.bbox_head
    img = cv2.imread(str(ROOT / 'img/cattle.jpg'))  # BGR
    x1, y1, x2, y2 = CROP
    img = img[y1:y2, x1:x2].copy()
    H, W = img.shape[:2]
    Hp, Wp = (H + 31) // 32 * 32, (W + 31) // 32 * 32
    cv2.imwrite(str(OUT / 'cows.jpg'), img, [cv2.IMWRITE_JPEG_QUALITY, 86])

    dp = cfg.model.data_preprocessor
    mean = np.array(dp.mean, np.float32); std = np.array(dp.std, np.float32)
    assert not dp.get('bgr_to_rgb', False)
    pad = np.full((Hp, Wp, 3), 114, np.uint8); pad[:H, :W] = img
    t = torch.from_numpy(((pad.astype(np.float32) - mean) / std).transpose(2, 0, 1))[None]
    meta = dict(img_shape=(H, W), ori_shape=(H, W), pad_shape=(Hp, Wp), scale_factor=(1.0, 1.0))
    with torch.no_grad():
        feats = model.extract_feat(t)
        cls, reg, ker, mf = h(feats)
        res = h.predict_by_feat(cls, reg, ker, mf, batch_img_metas=[meta], rescale=False)[0]
    keep = res.scores > SCORE
    res = res[keep]
    from mmdet.datasets import CocoDataset
    names = CocoDataset.METAINFO['classes']
    print('検出', len(res), [round(float(s), 3) for s in res.scores], res.labels.tolist())

    mf = mf[0]  # (8, h, w)
    fh, fw = mf.shape[-2:]
    mf.numpy().astype('<f4').tofile(OUT / 'feat.bin')

    # ページ側（JS）で同じ計算をして答え合わせするため、PyTorch の出力も 1 つ残す
    with torch.no_grad():
        logits = h._mask_predict_by_feat_single(mf, res.kernels, res.priors)  # (K, fh, fw)
        zero = mask_with_coord(h, mf, res.kernels, res.priors, mode='zero')
    dets = []
    for i in range(len(res)):
        dets.append(dict(
            box=[round(float(v), 1) for v in res.bboxes[i]], score=round(float(res.scores[i]), 4),
            label=int(res.labels[i]), prior=[float(v) for v in res.priors[i][:2]], stride=float(res.priors[i][2]),
            kernel=[float(v) for v in res.kernels[i]],
            check=[float(logits[i, fh // 2, fw // 2]), float(logits[i, 3, 7])]))

    # ---- 漏れの集計：相対座標を 0 にすると、マスクは他の牛へどれだけ出るか ----
    own = logits > 0  # sigmoid > 0.5
    noc = zero > 0
    leak = []
    for i in range(len(res)):
        others = torch.zeros_like(own[0])
        for j in range(len(res)):
            if j != i:
                others |= own[j]
        others &= ~own[i]
        a = int(noc[i].sum())
        leak.append(dict(i=i, own_px=int(own[i].sum()), nocoord_px=a,
                         own_on_others=int((own[i] & others).sum()),
                         nocoord_on_others=int((noc[i] & others).sum()),
                         nocoord_on_self=int((noc[i] & own[i]).sum())))
    tot = {k: sum(d[k] for d in leak) for k in ['own_px', 'nocoord_px', 'own_on_others', 'nocoord_on_others', 'nocoord_on_self']}
    # 「別の牛の上に出たマスクの画素の割合」
    tot['own_frac_on_others'] = tot['own_on_others'] / max(tot['own_px'], 1)
    tot['nocoord_frac_on_others'] = tot['nocoord_on_others'] / max(tot['nocoord_px'], 1)
    tot['n_inst_nocoord_hits_other'] = sum(1 for d in leak if d['nocoord_on_others'] > 0)

    lab = dict(image=dict(w=W, h=H, pad_w=Wp, pad_h=Hp, crop=CROP), feat=dict(c=int(mf.shape[0]), h=int(fh), w=int(fw), stride=8),
               weight_nums=h.weight_nums, bias_nums=h.bias_nums, classes=[names[d['label']] for d in dets] if names else None,
               dets=dets)
    (OUT / 'lab.json').write_text(json.dumps(lab, separators=(',', ':')))
    (OUT / 'leak.json').write_text(json.dumps(dict(per_instance=leak, total=tot), ensure_ascii=False, indent=1))
    print(json.dumps(tot, ensure_ascii=False, indent=1))
    print('feat', mf.shape, 'pad', (Hp, Wp))


def mask_with_coord(h, mask_feat, kernels, priors, mode='zero'):
    """相対座標の 2 チャネルを 0 にして、同じ動的畳み込みを通す"""
    K = kernels.shape[0]
    hh, ww = mask_feat.shape[-2:]
    x = torch.cat([torch.zeros(K, 2, hh, ww), mask_feat[None].expand(K, -1, -1, -1)], 1).reshape(1, -1, hh, ww)
    ws, bs = h.parse_dynamic_params(kernels)
    for i, (w, b) in enumerate(zip(ws, bs)):
        x = F.conv2d(x, w, bias=b, groups=K)
        if i < len(ws) - 1:
            x = F.relu(x)
    return x.reshape(K, hh, ww)


if __name__ == '__main__':
    main()
