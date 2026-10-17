"""DAGの図を描く。

矢印は docs/dag_model.txt（DAGitty形式）から読み込む。このスクリプトが持つのは
配置・曲線の形・ラベルだけで、矢印の定義を二重に持たない。
年齢・性別・人種・州は矢印の向き先がほぼ同じなので、図では1つの箱にまとめる。

描く前に図の重なりを検査し、1つでも見つかれば図を出力せずに終了する（check_geometry）。
  - 矢印が、両端以外の箱・楕円を通っている
  - 同じ箱に入る矢印の先端どうしが近すぎる
  - 2本の矢印がほぼ同じ場所を並走している
  - ラベルが箱・楕円や他の矢印に重なっている

使い方: python src/make_dag_figure.py
出力: outputs/figures/dag.svg（cairosvg があれば dag.png も）
"""
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "docs" / "dag_model.txt"
OUT_DIR = ROOT / "outputs" / "figures"

W, H = 2160, 1270
DY = 60  # 見出しのぶん図全体を下げる
FONT = "Noto Sans CJK JP, Noto Sans CJK TC, sans-serif"

# 図でまとめるノード（モデル上の名前 → 図上の名前）
GROUP = {"Age": "Demog", "Sex": "Demog", "Race": "Demog", "State": "Demog"}

# 配置: 名前 → (x, y, 形, 幅or横半径, 高さor縦半径, 種類, 表示ラベル)
# x は時間の順序（左ほど早い）。すべての矢印が左から右へ流れるように置く
# 種類: main=アウトカム・曝露の測定値 / main_latent=曝露の真の状態（測定されていない）
#       adjusted=揃える / stratified=層に分けて比べる（効果修飾因子）
#       latent=測定されていない / plain=その他（揃えない）
LAYOUT = {
    "Demog":            (130, 560, "rect", 190, 96, "adjusted", ["年齢・性別", "人種・州"]),
    "ChildSES":         (330, 260, "ell", 105, 36, "latent", ["子ども時代の", "家庭のSES"]),
    "ACE":              (420, 560, "rect", 190, 76, "stratified", ["ACE", "（層に分ける）"]),
    "PriorCareSeeking": (680, 345, "ell", 122, 38, "latent", ["過去からの", "受診習慣・健康意識"]),
    "ChronicDisease":   (830, 130, "ell", 98, 28, "latent", ["実際の慢性疾患"]),
    "EarlySES":         (700, 800, "ell", 112, 38, "latent", ["うつ病より前の", "成人期SES"]),
    "Depression":       (960, 560, "rect", 200, 72, "main_latent", ["うつ病の既往", "（曝露の真の状態）"]),
    "DepressionDx":     (1200, 330, "rect", 210, 72, "main", ["うつ病の診断歴", "（曝露の測定値）"]),
    "SelfRatedHealth":  (1440, 670, "ell", 92, 28, "plain", ["主観的健康感"]),
    "HealthBehavior":   (1440, 790, "ell", 76, 28, "plain", ["健康行動"]),
    "CurrentSES":       (1440, 930, "ell", 112, 38, "plain", ["回答時点のSES", "（所得・保険など）"]),
    "PreventiveCare":   (1730, 560, "rect", 184, 72, "main", ["予防医療行動", "（アウトカム）"]),
    "ChronicDx":        (1990, 200, "rect", 200, 66, "adjusted", ["診断された慢性疾患", "（必要性の測定値）"]),
}

# 時間帯の見出し（x, 文言）
TIME_BANDS = [
    (130, "属性"), (375, "子ども時代（〜18歳）"), (740, "成人期（うつ病より前）"),
    (960, "生涯のどこか（発症）"), (1200, "生涯のどこか（診断）"), (1450, "回答時点"),
    (1730, "過去1年"), (1990, "回答時点の申告"),
]

# 矢印の始点・終点を箱の縁の決まった位置にする（同じ箱に出入りする矢印を散らすため）
# 書いていない矢印は、相手の方向（曲線なら最初・最後の制御点の方向）で縁と交わる点を使う
START = {
    ("Demog", "CurrentSES"): (160, 608),
    ("Demog", "PreventiveCare"): (95, 608),
    ("Depression", "DepressionDx"): (1030, 524),
    ("Depression", "PreventiveCare"): (1060, 560),
    ("Depression", "SelfRatedHealth"): (1060, 584),
    ("Depression", "HealthBehavior"): (1040, 596),
    ("Depression", "CurrentSES"): (1000, 596),
    ("DepressionDx", "PreventiveCare"): (1305, 352),
    ("PreventiveCare", "ChronicDx"): (1806, 524),
}
END = {
    ("Demog", "Depression"): (895, 596),
    ("ACE", "Depression"): (860, 560),
    ("EarlySES", "Depression"): (950, 596),
    ("ChronicDisease", "Depression"): (925, 524),
    ("PriorCareSeeking", "DepressionDx"): (1095, 330),
    ("Depression", "DepressionDx"): (1150, 366),
    ("PriorCareSeeking", "PreventiveCare"): (1638, 532),
    ("Depression", "PreventiveCare"): (1638, 560),
    ("SelfRatedHealth", "PreventiveCare"): (1638, 584),
    ("DepressionDx", "PreventiveCare"): (1670, 524),
    ("ChronicDisease", "PreventiveCare"): (1740, 524),
    ("HealthBehavior", "PreventiveCare"): (1676, 596),
    ("CurrentSES", "PreventiveCare"): (1730, 596),
    ("Demog", "PreventiveCare"): (1822, 578),
    ("ACE", "ChronicDisease"): (790, 155.6),
    ("Demog", "ChronicDisease"): (732, 130),
    ("EarlySES", "CurrentSES"): (1328, 930),
    ("Demog", "CurrentSES"): (1400, 965.5),
    ("ChronicDisease", "ChronicDx"): (1890, 182),
    ("PriorCareSeeking", "ChronicDx"): (1890, 214),
    ("PreventiveCare", "ChronicDx"): (1960, 233),
}

# 曲線にする矢印の制御点（書いていない矢印は直線）
CURVES = {
    ("Demog", "ChronicDisease"): [(100, 60)],
    ("Demog", "Depression"): [(560, 700)],
    ("Demog", "CurrentSES"): [(420, 1080)],
    ("Demog", "PreventiveCare"): [(300, 1240), (2060, 1160)],
    ("ChronicDisease", "SelfRatedHealth"): [(1050, 450)],
    ("ChildSES", "EarlySES"): [(600, 520)],
    ("ACE", "ChronicDisease"): [(480, 180)],
    ("ACE", "HealthBehavior"): [(900, 800)],
    ("EarlySES", "CurrentSES"): [(1100, 940)],
    ("ChronicDisease", "ChronicDx"): [(1400, 60)],
    ("ChronicDisease", "PreventiveCare"): [(1700, 170)],
    ("PriorCareSeeking", "ChronicDx"): [(1300, 200)],
    ("PreventiveCare", "ChronicDx"): [(1840, 330)],
}

# 強調する矢印: (種類, ラベル, ラベル位置, 文字揃え)
# main=推定したい格差 / measure=診断（真の状態 → 測定値） / detect=検出 / plain=ラベルだけ付ける
EMPHASIS = {
    ("Depression", "PreventiveCare"): ("main", "推定したい格差", (1420, 548), "middle"),
    ("Depression", "DepressionDx"): ("measure", "診断", (1080, 450), "end"),
    ("ChronicDisease", "ChronicDx"): ("measure", "診断", (1400, 88), "middle"),
    ("PriorCareSeeking", "DepressionDx"): ("detect", "検出", (930, 320), "middle"),
    ("PriorCareSeeking", "ChronicDx"): ("detect", "検出", (1321, 268), "middle"),
    ("PreventiveCare", "ChronicDx"): ("detect", "検出（健診で見つかる）", (1880, 420), "start"),
    ("DepressionDx", "PreventiveCare"): ("plain", "治療のための通院", (1500, 425), "start"),
}

EDGE_STYLE = {
    "main": 'stroke="#000" stroke-width="4"',
    "measure": 'stroke="#000" stroke-width="2.2"',
    "detect": 'stroke="#000" stroke-width="2.2" stroke-dasharray="8 5"',
    "plain": 'stroke="#6b6b6b" stroke-width="1.4"',
}

# 重なりの検査のしきい値（px）
NODE_MARGIN = 8      # 矢印と、両端以外の箱・楕円との最小距離
HEAD_GAP = 24        # 同じ箱に入る矢印の先端どうしの最小距離
PARALLEL_GAP = 6     # これより近い点が続くと「並走」とみなす
PARALLEL_RUN = 30    # この長さ（px）以上近いまま続くと並走とみなす（浅い角度の交差も含む）
LABEL_PAD = 3        # ラベルの外側の余白


def read_edges(path):
    edges = []
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\s*(\w+)\s*->\s*(\w+)\s*$", line)
        if m:
            a, b = (GROUP.get(x, x) for x in m.groups())
            if (a, b) not in edges:
                edges.append((a, b))
    return edges


def check_config(edges):
    names = {n for e in edges for n in e}
    missing = names - LAYOUT.keys()
    if missing:
        sys.exit(f"配置が未定義のノード: {sorted(missing)}（LAYOUT に追加する）")
    stale = (set(CURVES) | set(EMPHASIS) | set(START) | set(END)) - set(edges)
    if stale:
        sys.exit(f"モデルに存在しない矢印の設定: {sorted(stale)}（CURVES / EMPHASIS / START / END を直す）")
    for ports, idx in ((START, 0), (END, 1)):
        for e, pt in ports.items():
            if not on_boundary(pt, e[idx]):
                sys.exit(f"矢印 {e[0]}→{e[1]} の端点 {pt} が {e[idx]} の縁にない")


def on_boundary(pt, nid, tol=2):
    return inside_node(pt, nid, tol) and not inside_node(pt, nid, -tol)


def boundary(nid, toward):
    x, y, shape, a, b, _, _ = LAYOUT[nid]
    dx, dy = toward[0] - x, toward[1] - y
    if shape == "ell":
        t = 1 / math.sqrt((dx / a) ** 2 + (dy / b) ** 2)
    else:
        t = min((a / 2) / abs(dx) if dx else 1e9, (b / 2) / abs(dy) if dy else 1e9)
    return (x + dx * t, y + dy * t)


def edge_geometry(a, b):
    """矢印の始点・制御点・終点を返す（描画と検査で同じものを使う）。"""
    ctrl = CURVES.get((a, b), [])
    p0 = START.get((a, b)) or boundary(a, ctrl[0] if ctrl else END.get((a, b), LAYOUT[b][:2]))
    p3 = END.get((a, b)) or boundary(b, ctrl[-1] if ctrl else p0)
    return p0, ctrl, p3


def sample(p0, ctrl, p3, n=240):
    pts = [p0, *ctrl, p3]
    out = []
    for i in range(n + 1):
        t = i / n
        q = pts
        while len(q) > 1:  # de Casteljau
            q = [((1 - t) * u[0] + t * v[0], (1 - t) * u[1] + t * v[1]) for u, v in zip(q, q[1:])]
        out.append(q[0])
    return out


def inside_node(pt, nid, margin):
    x, y, shape, a, b, _, _ = LAYOUT[nid]
    dx, dy = pt[0] - x, pt[1] - y
    if shape == "ell":
        return (dx / (a + margin)) ** 2 + (dy / (b + margin)) ** 2 < 1
    return abs(dx) < a / 2 + margin and abs(dy) < b / 2 + margin


def label_box(lab, xy, anchor, size=14):
    w = sum(size if ord(c) > 0x2E80 else size * 0.6 for c in lab)
    x0 = {"start": xy[0], "middle": xy[0] - w / 2, "end": xy[0] - w}[anchor]
    return (x0 - LABEL_PAD, xy[1] - size - LABEL_PAD, x0 + w + LABEL_PAD, xy[1] + 4 + LABEL_PAD)


def check_geometry(edges):
    problems = []
    curves = {e: sample(*edge_geometry(*e)) for e in edges}
    # 1. 矢印が両端以外の箱・楕円を通る
    for (a, b), pts in curves.items():
        for nid in LAYOUT:
            if nid in (a, b):
                continue
            if any(inside_node(p, nid, NODE_MARGIN) for p in pts):
                problems.append(f"矢印 {a}→{b} が {nid} に重なる")
    # 2. 同じ箱に入る矢印の先端が近すぎる
    heads = {}
    for (a, b), pts in curves.items():
        heads.setdefault(b, []).append(((a, b), pts[-1]))
    for b, hs in heads.items():
        for i in range(len(hs)):
            for j in range(i + 1, len(hs)):
                (e1, p1), (e2, p2) = hs[i], hs[j]
                if math.dist(p1, p2) < HEAD_GAP:
                    problems.append(f"{b} に入る矢印の先端が近い: {e1[0]}→ と {e2[0]}→（{math.dist(p1, p2):.0f}px）")
    # 3. 2本の矢印の並走（共有するノードの近くは除く）
    es = list(curves)
    for i in range(len(es)):
        for j in range(i + 1, len(es)):
            e1, e2 = es[i], es[j]
            shared = set(e1) & set(e2)
            run = best = 0.0
            prev = None
            for p in curves[e1]:
                near = (not any(inside_node(p, n, 40) for n in shared)
                        and min(math.dist(p, q) for q in curves[e2]) < PARALLEL_GAP)
                run = run + (math.dist(p, prev) if prev else 0) if near else 0.0
                prev = p if near else None
                best = max(best, run)
            if best >= PARALLEL_RUN:
                problems.append(f"矢印 {e1[0]}→{e1[1]} と {e2[0]}→{e2[1]} が並走している")
    # 4. ラベルが箱・楕円や他の矢印に重なる
    for e, (_, lab, xy, anchor) in EMPHASIS.items():
        x0, y0, x1, y1 = label_box(lab, xy, anchor)
        corners = [(x, y) for x in (x0, (x0 + x1) / 2, x1) for y in (y0, (y0 + y1) / 2, y1)]
        for nid in LAYOUT:
            if any(inside_node(c, nid, 0) for c in corners):
                problems.append(f"ラベル「{lab}」が {nid} に重なる")
        for e2, pts in curves.items():
            if e2 != e and any(x0 < p[0] < x1 and y0 < p[1] < y1 for p in pts):
                problems.append(f"ラベル「{lab}」が矢印 {e2[0]}→{e2[1]} に重なる")
    return problems


def text(x, y, s, size, weight="400", anchor="middle", halo=False):
    out = []
    if halo:
        out.append(f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" font-weight="{weight}" '
                   f'text-anchor="{anchor}" fill="#fff" stroke="#fff" stroke-width="6" stroke-linejoin="round">{s}</text>')
    out.append(f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" font-weight="{weight}" '
               f'text-anchor="{anchor}" fill="#000">{s}</text>')
    return out


def node_shape(x, y, shape, a, b, kind):
    if shape == "rect":
        rx = 12 if kind in ("adjusted", "stratified") else 2
        sw = {"adjusted": 2.5, "stratified": 1.8, "main": 3.5, "main_latent": 3.5}.get(kind, 1.5)
        dash = ' stroke-dasharray="9 5"' if kind == "main_latent" else ""
        out = f'<rect x="{x - a / 2}" y="{y - b / 2}" width="{a}" height="{b}" rx="{rx}" fill="#fff" stroke="#000" stroke-width="{sw}"{dash}/>'
        if kind == "stratified":  # 二重線
            out += f'<rect x="{x - a / 2 + 5}" y="{y - b / 2 + 5}" width="{a - 10}" height="{b - 10}" rx="{rx - 4}" fill="none" stroke="#000" stroke-width="1.2"/>'
        return out
    dash = ' stroke-dasharray="6 4"' if kind == "latent" else ""
    return f'<ellipse cx="{x}" cy="{y}" rx="{a}" ry="{b}" fill="#fff" stroke="#000" stroke-width="1.5"{dash}/>'


def build_svg(edges):
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
           "<defs>",
           '<marker id="a" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#3a3a3a"/></marker>',
           '<marker id="am" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#000"/></marker>',
           "</defs>", f'<rect width="{W}" height="{H}" fill="#fff"/>']
    out += text(40, 44, "うつ病歴による予防医療行動の格差のDAG", 22, "700", "start")
    out.append(f'<text x="40" y="72" font-family="{FONT}" font-size="14" fill="#444">'
               "推定対象: 年齢・性別・人種・州・慢性疾患が同じ人どうしでの、ACE群ごとの、うつ病歴による予防医療行動の差（格差）。"
               "うつ病歴は診断歴（ADDEPEV3）で測る。矢印は docs/dag_model.txt から生成</text>")
    for x, label in TIME_BANDS:
        out.append(f'<text x="{x}" y="{DY + 48}" font-family="{FONT}" font-size="13" fill="#555" text-anchor="middle">{label}</text>')
    out.append(f'<line x1="40" y1="{DY + 58}" x2="{W - 40}" y2="{DY + 58}" stroke="#bbb" stroke-width="1"/>')
    out.append(f'<text x="{W - 40}" y="{DY + 30}" font-family="{FONT}" font-size="12" fill="#555" text-anchor="end">時間の順序（おおよそ） →</text>')
    out.append(f'<g transform="translate(0,{DY})">')
    labels = []
    for a, b in edges:
        p0, ctrl, p3 = edge_geometry(a, b)
        d = f"M{p0[0]:.1f},{p0[1]:.1f} "
        d += {0: "L", 1: "Q", 2: "C"}[len(ctrl)] + " ".join(f"{cx},{cy}" for cx, cy in ctrl)
        d += f" {p3[0]:.1f},{p3[1]:.1f}"
        kind, lab, lxy, anchor = EMPHASIS.get((a, b), ("plain", None, None, None))
        marker = "am" if kind == "main" else "a"
        out.append(f'<path d="{d}" fill="none" {EDGE_STYLE[kind]} marker-end="url(#{marker})"/>')
        if lab:
            labels += text(lxy[0], lxy[1], lab, 14, "400" if kind == "plain" else "700", anchor, halo=True)
    out += labels
    for nid, (x, y, shape, a, b, kind, lines) in LAYOUT.items():
        out.append(node_shape(x, y, shape, a, b, kind))
        for i, line in enumerate(lines):
            yy = y + (i - (len(lines) - 1) / 2) * 20 + 6
            bold = kind in ("main", "main_latent", "stratified") and i == 0
            out += text(x, round(yy, 1), line, 16 if i == 0 else 14, "700" if bold else "400")
    out.append("</g>")
    ly = H - 72
    nodes_leg = [("rect", "main_latent", "曝露（真の状態、測定されていない）"), ("rect", "main", "曝露の測定値・アウトカム"),
                 ("rect", "adjusted", "主解析で揃える変数"), ("rect", "stratified", "層に分けて比べる変数（効果修飾因子）"),
                 ("ell", "latent", "測定されていない変数"), ("ell", "plain", "その他の変数（揃えない）")]
    for i, (shape, kind, label) in enumerate(nodes_leg):
        x0 = 40 + i * 350
        out.append(node_shape(x0 + 26, ly - 1, shape, 52 if shape == "rect" else 26, 30 if shape == "rect" else 15, kind))
        out.append(f'<text x="{x0 + 64}" y="{ly + 5}" font-family="{FONT}" font-size="14" fill="#000">{label}</text>')
    ly2 = H - 28
    edges_leg = [("main", "推定したい格差"), ("measure", "診断（真の状態 → 測定値）"),
                 ("detect", "検出（真の状態以外が測定値を動かす）"), ("plain", "その他の因果の仮定")]
    for i, (kind, label) in enumerate(edges_leg):
        x0 = 40 + i * 525
        out.append(f'<line x1="{x0}" y1="{ly2 - 5}" x2="{x0 + 52}" y2="{ly2 - 5}" {EDGE_STYLE[kind]}/>')
        out.append(f'<text x="{x0 + 64}" y="{ly2}" font-family="{FONT}" font-size="14" fill="#000">{label}</text>')
    out.append("</svg>")
    return "\n".join(out)


def main():
    edges = read_edges(MODEL)
    check_config(edges)
    problems = check_geometry(edges)
    if problems:
        print("図の重なりが見つかったため出力しない（LAYOUT / CURVES / EMPHASIS を直す）:")
        print("\n".join(f"  - {p}" for p in problems))
        sys.exit(1)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    svg_path = OUT_DIR / "dag.svg"
    svg_path.write_text(build_svg(edges), encoding="utf-8")
    print(f"出力: {svg_path}（矢印 {len(edges)} 本、重なりの検査: 問題なし）")
    try:
        import cairosvg
        cairosvg.svg2png(url=str(svg_path), write_to=str(OUT_DIR / "dag.png"), scale=1.5)
        print(f"出力: {OUT_DIR / 'dag.png'}")
    except ImportError:
        print("cairosvg がないため PNG は出力しない（pip install cairosvg）")


if __name__ == "__main__":
    main()
