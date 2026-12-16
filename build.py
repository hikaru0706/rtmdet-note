#!/usr/bin/env python3
"""src/<slug>.html（本文だけ）に、頭・メニュー・前後のページ・足を付けて public/ に書き出す。
各原稿の先頭は <!--title: …--> <!--desc: …-->。最後に ops の seo.py を走らせる。"""
import pathlib, re, subprocess, sys

ROOT = pathlib.Path(__file__).parent
PUB = ROOT / 'public'
SITE = 'https://rtmdet-note.web.app'
NAME = 'RTMDet を読む'
SUB = '実時間の検出とインスタンス分割を、式と実装と実測で'
# (slug, メニューの名前, ページの短い名前)
ORDER = [('index', 'トップ', '全体像'), ('map', 'mAP', 'mAP（評価の数字）'), ('fcos', 'FCOS', 'FCOS（前提）'), ('kouzou', '構造', '構造'), ('wariate', '割り当て', 'ラベル割り当てと損失'),
         ('doteki', '動的畳み込み', '動的畳み込み'), ('jikken', '実験', '学習済みの重みで試す'),
         ('kunren', '学習', '学習の工夫'), ('suiron', '推論', '推論と実装'), ('bunken', '文献', '読む順と文献')]
HEAD = (ROOT / 'src/_head.html').read_text(encoding='utf-8')


def url(slug):
    return '/' if slug == 'index' else f'/{slug}'


def header(cur):
    links = ''.join(f'<a href="{url(s)}"{" aria-current=\"page\"" if s == cur else ""}>{n}</a>' for s, n, _ in ORDER)
    return f'<header class="site"><div class="wrap"><a class="logo" href="/">{NAME}<span>{SUB}</span></a><nav>{links}</nav></div></header>'


def pager(cur):
    i = [s for s, _, _ in ORDER].index(cur)
    prev = f'<a href="{url(ORDER[i - 1][0])}"><small>← 前へ</small>{ORDER[i - 1][2]}</a>' if i > 0 else ''
    nxt = f'<a class="next" href="{url(ORDER[i + 1][0])}"><small>次へ →</small>{ORDER[i + 1][2]}</a>' if i + 1 < len(ORDER) else ''
    return f'<nav class="pager">{prev}{nxt}</nav>'


FOOTER = (f'<footer><div class="wrap">{NAME} ・ 論文は Lyu ほか「RTMDet: An Empirical Study of Designing Real-Time Object Detectors」'
          '（<a href="https://arxiv.org/abs/2212.07784">arXiv:2212.07784</a> v2）。実装は mmdetection 3.3.0、実測は RTX 5070 と PyTorch 2.10 で行いました。'
          '論文の数字と、ここで測った数字は分けて書いています。<br>牛の写真：「Cattle in a Pasture」Alabama Extension（ACES・Justin Miller）、CC0 1.0、Wikimedia Commons。'
          '<br>関連：<a href="https://manabi-no-note.web.app/sentan/">先端技術ノート</a>（画像認識・LLM・GPU を論文の数式で）・'
          '<a href="https://kalman-note.web.app/">カルマンフィルタ・ノート</a></div></footer>')


def split_top(tex, sep='\\qquad'):
    """\\qquad で並べた式を、波かっこ・\\begin…\\end の外側でだけ切る"""
    parts, depth, env, i, start = [], 0, 0, 0, 0
    while i < len(tex):
        if tex.startswith('\\begin{', i) or (tex.startswith('\\left', i) and not tex[i + 5:i + 6].isalpha()): env += 1
        elif tex.startswith('\\end{', i) or (tex.startswith('\\right', i) and not tex[i + 6:i + 7].isalpha()): env -= 1
        c = tex[i]
        if c == '\\' and i + 1 < len(tex) and tex[i + 1] in '{}':
            i += 2; continue
        if c == '{': depth += 1
        elif c == '}': depth -= 1
        elif depth == 0 and env == 0 and tex.startswith(sep, i) and not tex[i + len(sep):i + len(sep) + 1].isalpha():
            parts.append(tex[start:i]); i += len(sep); start = i; continue
        i += 1
    parts.append(tex[start:])
    return [q.strip() for q in parts if q.strip()]


def eq_rows(body):
    """<div class="eq"> の中の式を 1 行ずつ <div class="eqrow"> にし、\\qquad の区切りで分ける（スマホで折り返す）"""
    def one_div(m):
        rows = []
        for tex in re.findall(r'\$\$(.*?)\$\$', m.group(1), re.S):
            rows.append('<div class="eqrow">' + ' '.join(f'$${q}$$' for q in split_top(tex)) + '</div>')
        return '<div class="eq">' + ''.join(rows) + '</div>'
    return re.sub(r'<div class="eq">(.*?)</div>', one_div, body, flags=re.S)


def write(slug, text):
    out = PUB / ('index.html' if slug == 'index' else f'{slug}.html')
    old = out.read_text(encoding='utf-8') if out.exists() else ''
    # add-pv.py・grow.py が足した行は、作り直しても残す
    for k in re.findall(r'<nav class="sister-sites".*?</nav>', old, re.S):
        text = text.replace('</body>', k + '</body>', 1)
    for k in re.findall(r'<script async src="https://unei-dash\.web\.app/pv\.js"[^>]*></script>', old):
        text = text.replace('</body>', k + '\n</body>', 1)
    out.write_text(text, encoding='utf-8')


def build(seo=True):
    for slug, _, short in ORDER:
        src = (ROOT / 'src' / f'{slug}.html').read_text(encoding='utf-8')
        meta = dict(re.findall(r'<!--(title|desc): (.*?)-->', src))
        body = eq_rows(re.sub(r'<!--(title|desc): .*?-->\n?', '', src))
        title = meta['title'] if slug == 'index' else f'{meta["title"]}｜{NAME}'
        html = f'''<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<meta name="description" content="{meta['desc']}">
<link rel="canonical" href="{SITE}{url(slug)}">
<meta property="og:title" content="{title}">
<meta property="og:description" content="{meta['desc']}">
<meta property="og:type" content="{'website' if slug == 'index' else 'article'}">
<meta property="og:url" content="{SITE}{url(slug)}">
<meta property="og:image" content="{SITE}/og.png">
{HEAD}</head>
<body>
{header(slug)}
<main class="wrap">
{body}
{pager(slug)}
</main>
{FOOTER}
</body>
</html>
'''
        write(slug, html)
    print('built', len(ORDER), 'pages')
    if seo:
        subprocess.run([sys.executable, str(pathlib.Path.home() / 'personal/hikaru-apps-ops/scripts/seo.py'), str(PUB),
                        '--base', SITE, '--name', NAME, '--color', '#b0412b', '--sub', SUB, '--noslash'], check=True)


if __name__ == '__main__':
    build(seo='--no-seo' not in sys.argv)
