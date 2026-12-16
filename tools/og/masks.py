"""OG 画像用：14 頭すべてのふつうのマスクを写真に塗る（lab.json と feat.bin から、lab.js と同じ計算）。"""
import json, pathlib
import numpy as np
from PIL import Image

R = pathlib.Path(__file__).resolve().parents[2]
L = json.load(open(R / 'public/lab/lab.json'))
C, H, W, S = L['feat']['c'], L['feat']['h'], L['feat']['w'], L['feat']['stride']
F = np.fromfile(R / 'public/lab/feat.bin', dtype='<f4').reshape(C, H, W)
img = Image.open(R / 'public/lab/cows.jpg').convert('RGB')
IW, IH = img.size


def logits(d):
    k = np.array(d['kernel'], dtype=np.float64)
    W1, W2, W3 = k[:80].reshape(8, 10), k[80:144].reshape(8, 8), k[144:152].reshape(1, 8)
    b1, b2, b3 = k[152:160], k[160:168], k[168:169]
    ys, xs = np.mgrid[0:H, 0:W]
    sc = 1 / (8 * d['stride'])
    z = np.concatenate([((d['prior'][0] - xs * S) * sc)[None], ((d['prior'][1] - ys * S) * sc)[None], F], 0).reshape(10, -1)
    h1 = np.maximum(W1 @ z + b1[:, None], 0)
    h2 = np.maximum(W2 @ h1 + b2[:, None], 0)
    return (W3 @ h2 + b3[:, None]).reshape(H, W)


def up(a, oh, ow):  # PyTorch の bilinear, align_corners=False
    def ax(n_out, n_in):
        s = np.clip((np.arange(n_out) + .5) / S - .5, 0, None)
        i0 = np.minimum(np.floor(s).astype(int), n_in - 1)
        return i0, np.minimum(i0 + 1, n_in - 1), s - i0
    y0, y1, wy = ax(oh, a.shape[0]); x0, x1, wx = ax(ow, a.shape[1])
    top = a[y0][:, x0] * (1 - wx) + a[y0][:, x1] * wx
    bot = a[y1][:, x0] * (1 - wx) + a[y1][:, x1] * wx
    return top * (1 - wy[:, None]) + bot * wy[:, None]


px = np.asarray(img).astype(np.float64)
shu = np.array([176, 65, 43.])
edge = np.zeros((IH, IW), bool)
for d in L['dets']:
    m = up(logits(d), IH, IW) > 0
    px[m] = px[m] * .45 + shu * .55
    e = m & ~(np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1))
    edge |= e
px[edge] = 255
Image.fromarray(px.clip(0, 255).astype(np.uint8)).save(pathlib.Path(__file__).parent / 'cows_masks.jpg', quality=90)
print('ok', IW, IH)
