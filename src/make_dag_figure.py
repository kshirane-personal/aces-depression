"""DAGの図を描く。

矢印は docs/dag_model.txt（DAGitty形式）から読み込む。このスクリプトが持つのは
配置・曲線の形・ラベルだけで、矢印の定義を二重に持たない。
年齢・性別・人種・州は矢印の向き先がほぼ同じなので、図では1つの箱にまとめる。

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

W, H = 2120, 1180
DY = 60  # 見出しのぶん図全体を下げる
FONT = "Noto Sans CJK JP, Noto Sans CJK TC, sans-serif"

# 図でまとめるノード（モデル上の名前 → 図上の名前）
GROUP = {"Age": "Demog", "Sex": "Demog", "Race": "Demog", "State": "Demog"}

# 配置: 名前 → (x, y, 形, 幅or横半径, 高さor縦半径, 種類, 表示ラベル)
# x は時間の順序（左ほど早い）。すべての矢印が左から右へ流れるように置く
# 種類: main=アウトカム・曝露の測定値 / main_latent=曝露の真の状態（測定されていない）
#       adjusted=揃える / latent=測定されていない / plain=その他
LAYOUT = {
    "Demog":            (130, 470, "rect", 190, 96, "adjusted", ["年齢・性別", "人種・州"]),
    "ChildSES":         (300, 250, "ell", 105, 36, "latent", ["子ども時代の", "家庭のSES"]),
    "ACE":              (430, 470, "ell", 98, 38, "plain", ["ACE", "（効果修飾因子）"]),
    "ChronicDisease":   (690, 110, "ell", 98, 28, "latent", ["実際の慢性疾患"]),
    "PriorCareSeeking": (700, 290, "ell", 122, 38, "latent", ["過去からの", "受診習慣・健康意識"]),
    "EarlySES":         (690, 690, "ell", 112, 38, "latent", ["うつ病より前の", "成人期SES"]),
    "Depression":       (940, 470, "rect", 200, 72, "main_latent", ["うつ病の既往", "（曝露の真の状態）"]),
    "DepressionDx":     (1190, 300, "rect", 210, 72, "main", ["うつ病の診断歴", "（曝露の測定値）"]),
    "SelfRatedHealth":  (1440, 610, "ell", 92, 28, "plain", ["主観的健康感"]),
    "HealthBehavior":   (1440, 730, "ell", 76, 28, "plain", ["健康行動"]),
    "CurrentSES":       (1440, 860, "ell", 112, 38, "plain", ["回答時点のSES", "（所得・保険など）"]),
    "PreventiveCare":   (1710, 470, "rect", 184, 72, "main", ["予防医療行動", "（アウトカム）"]),
    "ChronicDx":        (1950, 200, "rect", 200, 66, "adjusted", ["診断された慢性疾患", "（必要性の測定値）"]),
}

# 時間帯の見出し（x, 文言）
TIME_BANDS = [
    (130, "属性"), (365, "子ども時代（〜18歳）"), (695, "成人期（うつ病より前）"),
    (940, "生涯のどこか（発症）"), (1190, "生涯のどこか（診断）"), (1440, "回答時点"),
    (1710, "過去1年"), (1950, "回答時点の申告"),
]

# 曲線にする矢印の制御点（書いていない矢印は直線）
CURVES = {
    ("Demog", "ChronicDisease"): [(120, 80)],
    ("Demog", "Depression"): [(560, 590)],
    ("Demog", "CurrentSES"): [(650, 990)],
    ("Demog", "PreventiveCare"): [(380, 1100), (1830, 1100)],
    ("ACE", "HealthBehavior"): [(1000, 820)],
    ("EarlySES", "CurrentSES"): [(1000, 800)],
    ("ChronicDisease", "PreventiveCare"): [(1520, 170)],
    ("ChronicDisease", "SelfRatedHealth"): [(1280, 520)],
    ("PriorCareSeeking", "ChronicDx"): [(1400, 200)],
    ("ChronicDisease", "ChronicDx"): [(1450, 80)],
}

# 強調する矢印: (種類, ラベル, ラベル位置, 文字揃え)
# main=推定したい格差 / measure=診断（真の状態 → 測定値） / detect=検出
EMPHASIS = {
    ("Depression", "PreventiveCare"): ("main", "推定したい格差", (1325, 452), "middle"),
    ("Depression", "DepressionDx"): ("measure", "診断", (1035, 375), "end"),
    ("ChronicDisease", "ChronicDx"): ("measure", "診断", (1384, 98), "middle"),
    ("PriorCareSeeking", "DepressionDx"): ("detect", "検出", (900, 280), "middle"),
    ("PriorCareSeeking", "ChronicDx"): ("detect", "検出", (1560, 240), "middle"),
    ("PreventiveCare", "ChronicDx"): ("detect", "検出（健診で見つかる）", (1800, 330), "start"),
    ("DepressionDx", "PreventiveCare"): ("plain", "治療のための通院", (1480, 375), "start"),
}

EDGE_STYLE = {
    "main": 'stroke="#000" stroke-width="4"',
    "measure": 'stroke="#000" stroke-width="2.2"',
    "detect": 'stroke="#000" stroke-width="2.2" stroke-dasharray="8 5"',
    "plain": 'stroke="#6b6b6b" stroke-width="1.4"',
}


def read_edges(path):
    edges = []
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\s*(\w+)\s*->\s*(\w+)\s*$", line)
        if m:
            a, b = (GROUP.get(x, x) for x in m.groups())
            if (a, b) not in edges:
                edges.append((a, b))
    return edges


def check(edges):
    names = {n for e in edges for n in e}
    missing = names - LAYOUT.keys()
    if missing:
        sys.exit(f"配置が未定義のノード: {sorted(missing)}（LAYOUT に追加する）")
    stale = (set(CURVES) | set(EMPHASIS)) - set(edges)
    if stale:
        sys.exit(f"モデルに存在しない矢印の設定: {sorted(stale)}（CURVES / EMPHASIS を直す）")


def boundary(nid, toward):
    x, y, shape, a, b, _, _ = LAYOUT[nid]
    dx, dy = toward[0] - x, toward[1] - y
    if shape == "ell":
        t = 1 / math.sqrt((dx / a) ** 2 + (dy / b) ** 2)
    else:
        t = min((a / 2) / abs(dx) if dx else 1e9, (b / 2) / abs(dy) if dy else 1e9)
    return (x + dx * t, y + dy * t)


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
        rx = 12 if kind == "adjusted" else 2
        sw = {"adjusted": 2.5, "main": 3.5, "main_latent": 3.5}.get(kind, 1.5)
        dash = ' stroke-dasharray="9 5"' if kind == "main_latent" else ""
        return f'<rect x="{x - a / 2}" y="{y - b / 2}" width="{a}" height="{b}" rx="{rx}" fill="#fff" stroke="#000" stroke-width="{sw}"{dash}/>'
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
               "推定対象: 年齢・性別・人種・州・慢性疾患が同じ人どうしでの、うつ病歴による予防医療行動の差（格差）。うつ病歴は診断歴（ADDEPEV3）で測る。"
               "矢印は docs/dag_model.txt から生成（年齢・性別・人種・州は1つにまとめて表示）</text>")
    for x, label in TIME_BANDS:
        out.append(f'<text x="{x}" y="{DY + 48}" font-family="{FONT}" font-size="13" fill="#555" text-anchor="middle">{label}</text>')
    out.append(f'<line x1="40" y1="{DY + 58}" x2="{W - 40}" y2="{DY + 58}" stroke="#bbb" stroke-width="1"/>')
    out.append(f'<text x="{W - 40}" y="{DY + 30}" font-family="{FONT}" font-size="12" fill="#555" text-anchor="end">時間の順序（おおよそ） →</text>')
    out.append(f'<g transform="translate(0,{DY})">')
    labels = []
    for a, b in edges:
        ctrl = CURVES.get((a, b), [])
        p0 = boundary(a, ctrl[0] if ctrl else LAYOUT[b][:2])
        p3 = boundary(b, ctrl[-1] if ctrl else LAYOUT[a][:2])
        d = f"M{p0[0]:.1f},{p0[1]:.1f} "
        d += {0: "L", 1: "Q", 2: "C"}[len(ctrl)] + " ".join(f"{cx},{cy}" for cx, cy in ctrl)
        d += f" {p3[0]:.1f},{p3[1]:.1f}"
        kind, lab, lxy, anchor = EMPHASIS.get((a, b), (None, None, None, None))
        style = EDGE_STYLE.get(kind, EDGE_STYLE["plain"]) + (' marker-end="url(#am)"' if kind == "main" else ' marker-end="url(#a)"')
        out.append(f'<path d="{d}" fill="none" {style}/>')
        if lab:
            labels += text(lxy[0], lxy[1], lab, 14, "400" if kind == "plain" else "700", anchor, halo=True)
    out += labels
    for nid, (x, y, shape, a, b, kind, lines) in LAYOUT.items():
        out.append(node_shape(x, y, shape, a, b, kind))
        for i, line in enumerate(lines):
            yy = y + (i - (len(lines) - 1) / 2) * 20 + 6
            out += text(x, round(yy, 1), line, 16 if i == 0 else 14, "700" if kind in ("main", "main_latent") and i == 0 else "400")
    out.append("</g>")
    ly = H - 72
    nodes_leg = [("rect", "main_latent", "曝露（真の状態、測定されていない）"), ("rect", "main", "曝露の測定値・アウトカム"),
                 ("rect", "adjusted", "主解析で揃える変数"), ("ell", "latent", "測定されていない変数"),
                 ("ell", "plain", "その他の変数（揃えない）")]
    for i, (shape, kind, label) in enumerate(nodes_leg):
        x0 = 40 + i * 415
        out.append(node_shape(x0 + 26, ly - 1, shape, 52 if shape == "rect" else 26, 30 if shape == "rect" else 15, kind))
        out.append(f'<text x="{x0 + 64}" y="{ly + 5}" font-family="{FONT}" font-size="15" fill="#000">{label}</text>')
    ly2 = H - 28
    edges_leg = [("main", "推定したい格差"), ("measure", "診断（真の状態 → 測定値）"),
                 ("detect", "検出（真の状態以外が測定値を動かす）"), ("plain", "その他の因果の仮定")]
    for i, (kind, label) in enumerate(edges_leg):
        x0 = 40 + i * 520
        out.append(f'<line x1="{x0}" y1="{ly2 - 5}" x2="{x0 + 52}" y2="{ly2 - 5}" {EDGE_STYLE[kind]}/>')
        out.append(f'<text x="{x0 + 64}" y="{ly2}" font-family="{FONT}" font-size="15" fill="#000">{label}</text>')
    out.append("</svg>")
    return "\n".join(out)


def main():
    edges = read_edges(MODEL)
    check(edges)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    svg_path = OUT_DIR / "dag.svg"
    svg_path.write_text(build_svg(edges), encoding="utf-8")
    print(f"出力: {svg_path}（矢印 {len(edges)} 本）")
    try:
        import cairosvg
        cairosvg.svg2png(url=str(svg_path), write_to=str(OUT_DIR / "dag.png"), scale=1.5)
        print(f"出力: {OUT_DIR / 'dag.png'}")
    except ImportError:
        print("cairosvg がないため PNG は出力しない（pip install cairosvg）")


if __name__ == "__main__":
    main()
