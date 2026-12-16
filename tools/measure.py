#!/usr/bin/env python3
"""RTMDet-Ins-tiny（mmdetection 3.3.0 の公開設定・COCO の公開重み）の形・パラメータ数・時間を測る。

使い方（mmdet が入った python で）:
    python tools/measure.py --out tools/measure.json
GPU の時間は batch 1・640×640・中央値。ほかの処理が GPU を使っていると値がぶれる。
"""
import argparse, json, pathlib, statistics, time

import torch
import torch.nn.functional as F
from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmengine.runner import load_checkpoint

ROOT = pathlib.Path(__file__).resolve().parent


def build(cfg_name, ckpt=None):
    import mmdet
    cfg_dir = pathlib.Path(mmdet.__file__).parent / '.mim/configs/rtmdet'
    cfg = Config.fromfile(str(cfg_dir / cfg_name))
    cfg.model.backbone.init_cfg = None
    init_default_scope('mmdet')
    from mmdet.registry import MODELS
    model = MODELS.build(cfg.model)
    if ckpt:
        load_checkpoint(model, str(ckpt), map_location='cpu', logger='silent')
    return model.eval(), cfg


def nparams(m):
    # 共有されたパラメータは 1 回だけ数える（parameters() は重複を除く）
    return sum(p.numel() for p in m.parameters())


def timeit(fn, n=200, warm=30):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record(); torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    return statistics.median(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(ROOT / 'measure.json'))
    ap.add_argument('--no-gpu', action='store_true')
    a = ap.parse_args()
    R = {}

    ins, cfg = build('rtmdet-ins_tiny_8xb32-300e_coco.py', ROOT / 'weights/rtmdet-ins_tiny_coco.pth')
    det, _ = build('rtmdet_tiny_8xb32-300e_coco.py')
    h = ins.bbox_head

    # ---- パラメータ数 ----
    P = {
        'ins_total': nparams(ins), 'det_total': nparams(det),
        'backbone': nparams(ins.backbone), 'neck': nparams(ins.neck), 'head': nparams(h),
        'cls_tower': nparams(h.cls_convs), 'reg_tower_extra': sum(p.numel() for p in h.reg_convs.parameters()
                                                                  if not any(p is q for q in h.cls_convs.parameters())),
        'kernel_tower': nparams(h.kernel_convs), 'rtm_cls': nparams(h.rtm_cls), 'rtm_reg': nparams(h.rtm_reg),
        'rtm_kernel': nparams(h.rtm_kernel), 'mask_feat_head': nparams(h.mask_head),
        'num_gen_params': h.num_gen_params, 'weight_nums': h.weight_nums, 'bias_nums': h.bias_nums,
        'det_head': nparams(det.bbox_head),
    }
    P['ins_over_det'] = P['ins_total'] / P['det_total'] - 1
    R['params'] = P

    # ---- 共有の確認 ----
    R['sharing'] = {
        'reg_convs_is_cls_convs': [h.reg_convs[i] is h.cls_convs[i] for i in range(3)],
        'cls_conv_weight_shared_across_levels': [h.cls_convs[i][0].conv is h.cls_convs[0][0].conv for i in range(3)],
        'cls_bn_shared_across_levels': [h.cls_convs[i][0].bn is h.cls_convs[0][0].bn for i in range(3)],
        'kernel_conv_shared_across_levels': [h.kernel_convs[i][0].conv is h.kernel_convs[0][0].conv for i in range(3)],
        'det_reg_convs_is_cls_convs': [det.bbox_head.reg_convs[i] is det.bbox_head.cls_convs[i] for i in range(3)],
        'stacked_convs': h.stacked_convs, 'feat_channels': h.feat_channels,
        'test_cfg': {k: (v if not hasattr(v, 'to_dict') else v.to_dict()) for k, v in cfg.model.test_cfg.items()},
    }

    # ---- 形（640×640） ----
    x = torch.randn(1, 3, 640, 640)
    with torch.no_grad():
        c = ins.backbone(x); n = ins.neck(c); o = h(n)
    R['shapes'] = {
        'backbone': [list(t.shape) for t in c], 'neck': [list(t.shape) for t in n],
        'cls': [list(t.shape) for t in o[0]], 'reg': [list(t.shape) for t in o[1]],
        'kernel': [list(t.shape) for t in o[2]], 'mask_feat': list(o[3].shape),
        'num_priors': sum(t.shape[-1] * t.shape[-2] for t in o[0]),
    }
    # ブロックの数（backbone の各 stage の CSP 層の中の blocks）
    R['blocks'] = {name: len(getattr(ins.backbone, name)[-2].blocks) if hasattr(getattr(ins.backbone, name)[-2], 'blocks') else None
                   for name in ['stage1', 'stage2', 'stage3', 'stage4']}
    R['backbone_stage_modules'] = {name: [type(m).__name__ for m in getattr(ins.backbone, name)]
                                   for name in ['stem', 'stage1', 'stage2', 'stage3', 'stage4']}
    blk = ins.backbone.stage2[1].blocks[0]
    R['block_example'] = str(blk)

    # ---- 動的畳み込みの計算量（1 インスタンス、マスク特徴 80×80） ----
    hw = R['shapes']['mask_feat'][2] * R['shapes']['mask_feat'][3]
    macs_px = sum(h.weight_nums)  # 1×1 conv の積和は重みの数と同じ
    R['dynconv'] = {'macs_per_pixel': macs_px, 'pixels': hw, 'macs_per_instance': macs_px * hw,
                    'macs_100': macs_px * hw * 100}

    # ---- 2 つの実装（groups=K と einsum）が同じ値か ----
    K = 37
    kern = torch.randn(K, h.num_gen_params) * 0.1
    pri = torch.cat([torch.rand(K, 2) * 640, torch.full((K, 2), 8.0)], 1)
    with torch.no_grad():
        m1 = h._mask_predict_by_feat_single(o[3][0], kern, pri)
        m2 = dyn_einsum(h, o[3][0], kern, pri)
    R['einsum_vs_grouped_maxabs'] = float((m1 - m2).abs().max())

    # ---- GPU の時間 ----
    if not a.no_gpu and torch.cuda.is_available():
        R['gpu'] = gpu_times(ins, h)
        R['gpu']['device'] = torch.cuda.get_device_name(0)
        R['gpu']['torch'] = torch.__version__

    pathlib.Path(a.out).write_text(json.dumps(R, ensure_ascii=False, indent=1))
    print(json.dumps(R, ensure_ascii=False, indent=1))


def dyn_einsum(h, mask_feat, kernels, priors):
    """_mask_predict_by_feat_single と同じ計算を、行列の積（einsum）で書いたもの"""
    K = kernels.shape[0]
    Hh, Ww = mask_feat.shape[-2:]
    coord = h.prior_generator.single_level_grid_priors((Hh, Ww), level_idx=0, device=mask_feat.device)  # (HW, 2)
    rel = (priors[:, None, :2] - coord[None]) / (priors[:, None, 2:3] * 8)  # (K, HW, 2)
    f = mask_feat.reshape(mask_feat.shape[0], -1).T  # (HW, 8)
    x = torch.cat([rel, f[None].expand(K, -1, -1)], -1)  # (K, HW, 10)
    ws, bs = [], []
    i = 0
    for wn in h.weight_nums:
        ws.append(kernels[:, i:i + wn]); i += wn
    for bn in h.bias_nums:
        bs.append(kernels[:, i:i + bn]); i += bn
    for li, (w, b) in enumerate(zip(ws, bs)):
        cout = b.shape[1]
        w = w.reshape(K, cout, -1)  # (K, cout, cin)
        x = torch.einsum('kpi,koi->kpo', x, w) + b[:, None, :]
        if li < len(ws) - 1:
            x = F.relu(x)
    return x.reshape(K, Hh, Ww)


def gpu_times(ins, h):
    dev = 'cuda'
    ins = ins.to(dev)
    x = torch.randn(1, 3, 640, 640, device=dev)
    T = {}
    with torch.no_grad():
        c = ins.backbone(x); n = ins.neck(c)
        T['backbone_ms'] = timeit(lambda: ins.backbone(x))
        T['neck_ms'] = timeit(lambda: ins.neck(c))
        T['head_ms'] = timeit(lambda: h(n))
        T['head_dedup_ms'] = timeit(lambda: head_dedup(h, n))
        T['mask_feat_head_ms'] = timeit(lambda: h.mask_head(n))
        T['all_fp32_ms'] = timeit(lambda: h(ins.neck(ins.backbone(x))))
        with torch.autocast('cuda', dtype=torch.float16):
            T['all_fp16_ms'] = timeit(lambda: h(ins.neck(ins.backbone(x))))
            T['head_fp16_ms'] = timeit(lambda: h(n))
            T['head_dedup_fp16_ms'] = timeit(lambda: head_dedup(h, n))
        # CUDA Graph で起動のすき間を除いた、GPU の計算そのものの時間
        for name, fn, fp16 in [('graph_all_fp32_ms', lambda: h(ins.neck(ins.backbone(x))), False),
                               ('graph_all_fp16_ms', lambda: h(ins.neck(ins.backbone(x))), True),
                               ('graph_head_fp16_ms', lambda: h(n), True),
                               ('graph_head_dedup_fp16_ms', lambda: head_dedup(h, n), True),
                               ('graph_all_dedup_fp16_ms', lambda: head_dedup(h, ins.neck(ins.backbone(x))), True)]:
            T[name] = graph_time(fn, fp16)
        # 重複をやめても出力が同じか
        a1 = h(n); a2 = head_dedup(h, n)
        T['dedup_same_output'] = all(torch.equal(p, q) for p, q in zip(a1[0] + a1[1] + a1[2], a2[0] + a2[1] + a2[2]))
        mf = h.mask_head(n)[0]
        T['mask_by_K'] = {}
        for K in [1, 10, 30, 100]:
            kern = torch.randn(K, h.num_gen_params, device=dev) * 0.1
            pri = torch.cat([torch.rand(K, 2, device=dev) * 640, torch.full((K, 2), 8.0, device=dev)], 1)
            t_dyn = timeit(lambda: h._mask_predict_by_feat_single(mf, kern, pri))
            t_ein = timeit(lambda: dyn_einsum(h, mf, kern, pri))
            ml = h._mask_predict_by_feat_single(mf, kern, pri)
            t_up = timeit(lambda: (F.interpolate(ml.unsqueeze(0), scale_factor=8, mode='bilinear').sigmoid() > 0.5))
            t_up1080 = timeit(lambda: (F.interpolate(ml.unsqueeze(0), size=(1080, 1920), mode='bilinear').sigmoid() > 0.5), n=50, warm=5)
            T['mask_by_K'][K] = {'dynconv_ms': t_dyn, 'einsum_ms': t_ein, 'upsample640_ms': t_up, 'upsample1080p_ms': t_up1080,
                                 'upsample640_float_MB': K * 640 * 640 * 4 / 1e6, 'upsample1080p_float_MB': K * 1920 * 1080 * 4 / 1e6}
    return T


def graph_time(fn, fp16):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s), torch.autocast('cuda', dtype=torch.float16, enabled=fp16):
        for _ in range(5):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g), torch.autocast('cuda', dtype=torch.float16, enabled=fp16):
        fn()
    return timeit(g.replay)


def head_dedup(h, feats):
    """mmdet の RTMDetInsSepBNHead.forward から、cls と同じ塔をもう一度通す reg の計算だけを除いたもの"""
    mask_feat = h.mask_head(feats)
    cls_scores, bbox_preds, kernel_preds = [], [], []
    for idx, (x, stride) in enumerate(zip(feats, h.prior_generator.strides)):
        cls_feat = x
        for layer in h.cls_convs[idx]:
            cls_feat = layer(cls_feat)
        kernel_feat = x
        for layer in h.kernel_convs[idx]:
            kernel_feat = layer(kernel_feat)
        cls_scores.append(h.rtm_cls[idx](cls_feat))
        kernel_preds.append(h.rtm_kernel[idx](kernel_feat))
        bbox_preds.append(F.relu(h.rtm_reg[idx](cls_feat)) * stride[0])
    return tuple(cls_scores), tuple(bbox_preds), tuple(kernel_preds), mask_feat


if __name__ == '__main__':
    main()
