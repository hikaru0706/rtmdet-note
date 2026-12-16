# RTMDet を読む（rtmdet-note）

RTMDet（arXiv:2212.07784）と RTMDet-Ins の動的畳み込みを、式・公開の実装（mmdetection 3.3.0）・手元の実測で読むサイト。前提として FCOS（arXiv:1904.01355）のページ `/fcos` もある。

- 公開: https://rtmdet-note.web.app （Firebase `fukuoka-cs-study` の Hosting サイト `rtmdet-note`、相乗り）
- 会社・案件のコードや名前は載せない。使うのは論文・公開の mmdetection・公開の重み・自分の計測だけ。

## 作り

- `src/*.html` … 各ページの本文（1 行目と 2 行目のコメントが title と description）
- `src/_head.html` … 共通の head（フォント・KaTeX・マクロ）
- `build.py` … `src` → `public`（ナビ・前後リンク・OGP、最後に ops の seo.py）。`--no-seo` で seo.py を飛ばす
- `public/style.css` … 見た目（紙・墨・朱・藍、精読ノートの体裁）
- `public/lab/` … 実験のページのデータと JS（`lab.json`・`feat.bin`・`cows.jpg`・`leak.json`・`lab.js`）、FCOS のページの JS とデータ（`fcos.js`・`fcos.json`・`fcos_paper.json`）

## 数字を作り直す

Python は mmdetection 3.3.0 が入った環境で（`-I` で実行）。

- `tools/measure.py` → `tools/measure.json`（パラメータ数・形・共有・GPU の時間）
- `tools/realimg.py` → `public/lab/*`（牛の写真で特徴と 169 個の数を書き出す）。重みは `tools/weights/rtmdet-ins_tiny_coco.pth`（download.openmmlab.com の `rtmdet-ins_tiny_8xb32-300e_coco_20221130_151727-ec670f7e.pth`、gitignore）
- `tools/verify.py` … 本文の手計算の数字（コスト・dynamic k・積和）を標準ライブラリだけで出す
- `tools/fcos_real.py [paper|improved]` → `public/lab/fcos_paper.json`・`fcos.json`（公開の FCOS 2 つを同じ牛の写真に当て、段ごとの牛の点数・center-ness・検出、center-ness の有無での AP）。重みは `tools/weights/fcos_r50_paper_coco.pth`（`fcos_r50_caffe_fpn_gn-head_1x_coco-821213aa.pth`）と `fcos_r50_improved_coco.pth`（`fcos_center-normbbox-centeronreg-giou_r50_caffe_fpn_gn-head_1x_coco-0a0d75a8.pth`）
- `tools/verify_fcos.py` … FCOS のページの正例の点の数（`fcos.js` と同じ決まり）・center-ness の例・出力の数
- `tools/og/masks.py` → `og.html` を headless Chrome で 1200×630 に撮って `public/og.png`

## 公開

```
python3 build.py
npx firebase-tools deploy --only hosting   # サンドボックスの外で
```
