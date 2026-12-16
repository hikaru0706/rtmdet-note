#!/usr/bin/env python3
"""公開の FCOS（R-50、center sampling・norm・centerness on reg・GIoU の改良版、COCO 38.7）を
RTMDet の実験と同じ牛の写真に当て、段ごとの「牛の点数」と center-ness を書き出す。

出力: public/lab/fcos.json
使い方:  python -I tools/fcos_real.py [paper|improved]   （mmdetection 3.3.0 が入った環境で）
"""
import json, pathlib, sys

import cv2
import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from realimg import CROP  # 実験のページと同じ切り抜き

ROOT = pathlib.Path(__file__).resolve().parent
OUT = ROOT.parent / 'public' / 'lab'
# 2 つの公開の重み: 論文の版（center-ness は分類の枝、center sampling なし、IoU 損失、COCO 36.6）と改良版（38.7）
MODELS_ = {
    'paper': ('fcos_r50-caffe_fpn_gn-head_1x_coco.py', 'weights/fcos_r50_paper_coco.pth', 'fcos_paper.json'),
    'improved': ('fcos_r50-caffe_fpn_gn-head-center-normbbox-centeronreg-giou_1x_coco.py', 'weights/fcos_r50_improved_coco.pth', 'fcos.json'),
}
WHICH = sys.argv[1] if len(sys.argv) > 1 else 'improved'
CFG, _ck, OUTNAME = MODELS_[WHICH]
CKPT = ROOT / _ck
SHOW = 0.3   # 結果として数える点数（点数 × center-ness）


def build():
    import mmdet
    from mmengine.config import Config
    from mmengine.registry import init_default_scope
    from mmengine.runner import load_checkpoint
    cfg = Config.fromfile(str(pathlib.Path(mmdet.__file__).parent / '.mim/configs/fcos' / CFG))
    cfg.model.backbone.init_cfg = None
    init_default_scope('mmdet')
    from mmdet.registry import MODELS
    model = MODELS.build(cfg.model)
    load_checkpoint(model, str(CKPT), map_location='cpu', logger='silent')
    return model.eval(), cfg


def iou(a, b):
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    ar = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return inter / (ar(a)[:, None] + ar(b)[None, :] - inter)


def ap(boxes, scores, gt, thr):
    """1 枚の画像の AP（COCO と同じ 101 点の補間）。gt に一度だけ当てられる。"""
    o = np.argsort(-scores); boxes = boxes[o]
    used = np.zeros(len(gt), bool); tp = []
    for b in boxes:
        if len(gt) == 0: tp.append(0); continue
        u = iou(b[None], gt)[0]; u[used] = -1; j = int(u.argmax())
        if u[j] >= thr: used[j] = True; tp.append(1)
        else: tp.append(0)
    tp = np.array(tp, float); ctp = np.cumsum(tp); prec = ctp / np.arange(1, len(tp) + 1); rec = ctp / max(1, len(gt))
    for i in range(len(prec) - 2, -1, -1): prec[i] = max(prec[i], prec[i + 1])
    return float(np.mean([prec[rec >= r].max() if (rec >= r).any() else 0 for r in np.linspace(0, 1, 101)]))


def main():
    model, cfg = build()
    h = model.bbox_head
    from mmdet.datasets import CocoDataset
    COW = CocoDataset.METAINFO['classes'].index('cow')

    img = cv2.imread(str(ROOT / 'img/cattle.jpg'))
    x1, y1, x2, y2 = CROP
    img = img[y1:y2, x1:x2].copy()
    H, W = img.shape[:2]
    Hp, Wp = (H + 31) // 32 * 32, (W + 31) // 32 * 32
    dp = cfg.model.data_preprocessor
    mean = np.array(dp.mean, np.float32); std = np.array(dp.std, np.float32)
    assert not dp.get('bgr_to_rgb', False)
    pad = np.zeros((Hp, Wp, 3), np.float32); pad[:H, :W] = img  # FCOS の設定は 0 で埋める（Pad の既定）
    t = torch.from_numpy(((pad - mean) / std).transpose(2, 0, 1).copy())[None]
    meta = dict(img_shape=(H, W), ori_shape=(H, W), pad_shape=(Hp, Wp), scale_factor=(1.0, 1.0))

    with torch.no_grad():
        feats = model.extract_feat(t)
        cls, reg, ctr = h(feats)
        res = h.predict_by_feat(cls, reg, ctr, batch_img_metas=[meta], rescale=False)[0]
        # center-ness をかけない場合（sigmoid がほぼ 1 になる大きな値に置き換える）
        res_cls = h.predict_by_feat(cls, reg, [torch.full_like(z, 30.0) for z in ctr], batch_img_metas=[meta], rescale=False)[0]
    # 仮の正解：RTMDet-Ins-tiny が同じ写真で見つけた 14 頭（lab.json）
    gt = np.array([d['box'] for d in json.load(open(OUT / 'lab.json'))['dets']], float)
    evals = {}
    for name, r_ in [('cls', res_cls), ('cls_x_ctr', res)]:
        m = r_.labels == COW
        bb, ss = r_.bboxes[m].numpy(), r_.scores[m].numpy()
        evals[name] = dict(ap50=round(ap(bb, ss, gt, .5), 3), ap75=round(ap(bb, ss, gt, .75), 3), n=int(len(bb)))
    print('仮の正解に対する AP', evals)
    pts = h.prior_generator.grid_priors([c.shape[-2:] for c in cls], dtype=torch.float32, device='cpu')

    levels, allbox, allinfo = [], [], []
    for li, (c, r, z, p, s, rr) in enumerate(zip(cls, reg, ctr, pts, h.strides, h.regress_ranges)):
        fh, fw = c.shape[-2:]
        cow = c[0, COW].sigmoid().numpy()
        cen = z[0, 0].sigmoid().numpy()
        d = r[0].permute(1, 2, 0).reshape(-1, 4).numpy()  # 画素の単位（norm_on_bbox なので推論では stride がかかっている）
        p = p.numpy()
        box = np.stack([p[:, 0] - d[:, 0], p[:, 1] - d[:, 1], p[:, 0] + d[:, 2], p[:, 1] + d[:, 3]], 1)
        allbox.append(box)
        allinfo += [(li, k) for k in range(len(p))]
        levels.append(dict(name=f'P{li + 3}', stride=int(s), h=int(fh), w=int(fw),
                           range=[max(0, int(rr[0])), None if rr[1] > 1e6 else int(rr[1])],
                           cow=[round(float(v), 3) for v in cow.reshape(-1)],
                           ctr=[round(float(v), 3) for v in cen.reshape(-1)],
                           # ページ（JS）は丸めた値で数えるので、同じく丸めた値で数える
                           n_cls05=int((cow.round(3) > 0.05).sum()), n_prod05=int((cow.round(3) * cen.round(3) > 0.05).sum())))
    allbox = np.concatenate(allbox); cows = np.concatenate([np.array(L['cow']) for L in levels]); ctrs = np.concatenate([np.array(L['ctr']) for L in levels])

    keep = (res.labels == COW) & (res.scores > SHOW)
    fb = res.bboxes[keep].numpy(); fs = res.scores[keep].numpy()
    dets = []
    for b, sc in zip(fb, fs):
        k = int(np.abs(allbox - b[None]).sum(1).argmin())  # この箱を出した点
        li, kk = allinfo[k]
        L = levels[li]
        dets.append(dict(box=[round(float(v), 1) for v in b], score=round(float(sc), 3), level=L['name'],
                         point=[int(kk % L['w']), int(kk // L['w'])], cow=float(cows[k]), ctr=float(ctrs[k])))
    print('結果（点数×center-ness >', SHOW, '）', len(dets), '頭', [d['level'] for d in dets])

    # center-ness は箱の良さを表すか：牛の点数 0.3 以上の点について、出した箱と最終の箱の最大 IoU を center-ness で分ける
    quality = {}
    for thr in (0.05, 0.3):
        sel = cows > thr
        best = iou(allbox[sel], fb).max(1) if len(fb) else np.zeros(sel.sum())
        bins = []
        for lo, hi in [(0, .2), (.2, .4), (.4, .6), (.6, .8), (.8, 1.01)]:
            m = (ctrs[sel] >= lo) & (ctrs[sel] < hi)
            bins.append(dict(lo=lo, hi=min(hi, 1.0), n=int(m.sum()), mean_iou=round(float(best[m].mean()), 3) if m.any() else None,
                             mean_cow=round(float(cows[sel][m].mean()), 3) if m.any() else None))
        corr = float(np.corrcoef(ctrs[sel], best)[0, 1])
        corr_cls = float(np.corrcoef(cows[sel], best)[0, 1])
        corr_prod = float(np.corrcoef(cows[sel] * ctrs[sel], best)[0, 1])
        # 点数の高い順に並べた上位の点のうち、箱が良い（IoU 0.7 以上）割合
        def top_good(score, n):
            o = np.argsort(-score)[:n]; return round(float((best[o] >= 0.7).mean()), 3)
        nt = max(1, int(sel.sum()) // 4)
        quality[str(thr)] = dict(bins=bins, corr_ctr=round(corr, 3), corr_cls=round(corr_cls, 3), corr_prod=round(corr_prod, 3), n=int(sel.sum()),
                                 top=nt, top_good_cls=top_good(cows[sel], nt), top_good_prod=top_good(cows[sel] * ctrs[sel], nt))
        print('牛 >', thr, '点', int(sel.sum()), '相関 ctr', round(corr, 3), 'cls', round(corr_cls, 3), 'prod', round(corr_prod, 3), '上位', nt, '良い割合 cls', quality[str(thr)]['top_good_cls'], 'prod', quality[str(thr)]['top_good_prod'])
        for bb in bins: print('   ', bb)

    out = dict(image=dict(w=W, h=H, pad_w=Wp, pad_h=Hp), model=CFG, show=SHOW,
               levels=levels, dets=dets, quality=quality, ap_vs_rtmdet=evals)
    (OUT / OUTNAME).write_text(json.dumps(out, ensure_ascii=False, separators=(',', ':')))
    print('書き出し', OUT / OUTNAME, (OUT / OUTNAME).stat().st_size, 'bytes')
    for L in levels:
        print(L['name'], L['h'], 'x', L['w'], 'range', L['range'], '牛>0.05', L['n_cls05'], '積>0.05', L['n_prod05'])


if __name__ == '__main__':
    main()
