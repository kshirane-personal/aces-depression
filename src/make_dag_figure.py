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

W, H = 1720, 985
FONT = "Noto Sans CJK JP, Noto Sans CJK TC, sans-serif"

# 図でまとめるノード（モデル上の名前 → 図上の名前）
GROUP = {"Age": "Demog", "Sex": "Demog", "Race": "Demog", "State": "Demog"}

# 配置: 名前 → (x, y, 形, 幅or横半径, 高さor縦半径, 種類, 表示ラベル)
LAYOUT = {
    "Demog":            (130, 450, "rect", 190, 96, "adjusted", ["年齢・性別", "人種・州"]),
    "ChildSES":         (380, 210, "ell", 105, 36, "latent", ["子ども時代の", "家庭のSES"]),
    "ACE":              (380, 450, "ell", 98, 38, "plain", ["ACE", "（効果修飾因子）"]),
    "ChronicDisease":   (660, 120, "ell", 98, 28, "latent", ["実際の慢性疾患"]),
    "EarlySES":         (660, 320, "ell", 112, 38, "latent", ["うつ病より前の", "成人期SES"]),
    "PriorCareSeeking": (660, 650, "ell", 122, 38, "latent", ["過去からの", "受診習慣・健康意識"]),
    "Depression":       (930, 450, "rect", 184, 72, "main", ["うつ病の診断歴", "（曝露）"]),
    "SelfRatedHealth":  (1190, 250, "ell", 92, 28, "plain", ["主観的健康感"]),
    "HealthBehavior":   (1190, 590, "ell", 76, 28, "plain", ["健康行動"]),
    "CurrentSES":       (1190, 740, "ell", 112, 38, "plain", ["回答時点のSES", "（所得・保険など）"]),
    "PreventiveCare":   (1460, 450, "rect", 184, 72, "main", ["予防医療行動", "（アウトカム）"]),
    "ChronicDx":        (1460, 120, "rect", 170, 66, "adjusted", ["診断された", "慢性疾患"]),
}

# 曲線にする矢印の制御点（書いていない矢印は直線）
CURVES = {
    ("Demog", "ChronicDisease"): [(330, 40)],
    ("Demog", "Depression"): [(560, 565)],
    ("Demog", "CurrentSES"): [(650, 905)],
    ("Demog", "PreventiveCare"): [(400, 985), (1560, 985)],
    ("ACE", "HealthBehavior"): [(900, 705)],
    ("EarlySES", "CurrentSES"): [(960, 605)],
    ("PriorCareSeeking", "ChronicDx"): [(1500, 905), (1765, 500)],
}

# 強調する矢印: (種類, ラベル, ラベル位置)
EMPHASIS = {
    ("Depression", "PreventiveCare"): ("main", "推定する格差", (1195, 432)),
    ("PriorCareSeeking", "Depression"): ("bold", "検出", (808, 578)),
    ("PreventiveCare", "ChronicDx"): ("dashed", "健診で見つかる", (1446, 292)),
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
        sw = {"adjusted": 2.5, "main": 3.5}.get(kind, 1.5)
        return f'<rect x="{x - a / 2}" y="{y - b / 2}" width="{a}" height="{b}" rx="{rx}" fill="#fff" stroke="#000" stroke-width="{sw}"/>'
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
               "左から右へ時間の順序。矢印は docs/dag_model.txt から生成（年齢・性別・人種・州は1つにまとめて表示）</text>")
    labels = []
    for a, b in edges:
        ctrl = CURVES.get((a, b), [])
        p0 = boundary(a, ctrl[0] if ctrl else LAYOUT[b][:2])
        p3 = boundary(b, ctrl[-1] if ctrl else LAYOUT[a][:2])
        d = f"M{p0[0]:.1f},{p0[1]:.1f} "
        d += {0: "L", 1: "Q", 2: "C"}[len(ctrl)] + " ".join(f"{cx},{cy}" for cx, cy in ctrl)
        d += f" {p3[0]:.1f},{p3[1]:.1f}"
        kind, lab, lxy = EMPHASIS.get((a, b), (None, None, None))
        style = {
            "main": 'stroke="#000" stroke-width="4" marker-end="url(#am)"',
            "bold": 'stroke="#000" stroke-width="2" marker-end="url(#a)"',
            "dashed": 'stroke="#000" stroke-width="2" stroke-dasharray="7 5" marker-end="url(#a)"',
        }.get(kind, 'stroke="#6b6b6b" stroke-width="1.4" marker-end="url(#a)"')
        out.append(f'<path d="{d}" fill="none" {style}/>')
        if lab:
            anchor = {"main": "middle", "dashed": "end"}.get(kind, "start")
            labels += text(lxy[0], lxy[1], lab, 14, "700", anchor, halo=True)
    out += labels
    for nid, (x, y, shape, a, b, kind, lines) in LAYOUT.items():
        out.append(node_shape(x, y, shape, a, b, kind))
        for i, line in enumerate(lines):
            yy = y + (i - (len(lines) - 1) / 2) * 20 + 6
            out += text(x, round(yy, 1), line, 16 if i == 0 else 14, "700" if kind == "main" and i == 0 else "400")
    legend = [("rect", "main", "曝露・アウトカム"), ("rect", "adjusted", "主解析で揃える変数"),
              ("ell", "latent", "測定されていない変数"), ("ell", "plain", "その他の変数（揃えない）")]
    for i, (shape, kind, label) in enumerate(legend):
        x0, ly = 40 + i * 330, 945
        out.append(node_shape(x0 + 26, ly - 1, shape, 52 if shape == "rect" else 26, 30 if shape == "rect" else 15, kind))
        out.append(f'<text x="{x0 + 64}" y="{ly + 5}" font-family="{FONT}" font-size="15" fill="#000">{label}</text>')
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
