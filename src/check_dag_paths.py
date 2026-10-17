"""DAGの道を列挙し、揃え方ごとに開いている道を確認する。

docs/dag_model.txt（DAGitty形式）を読み、曝露とアウトカムをつなぐ道をすべて列挙し、3種類に分ける。
  - 影響の道: 曝露から矢印の向きどおりにアウトカムへ進む道（格差の一部。閉じると格差の一部が消える）
  - 裏口の道: 曝露に入ってくる矢印で始まる道（交絡）
  - その他の見かけの道: 曝露から出ていく矢印で始まるが、途中で向きが変わる道。合流点を揃えたときに開く
モデルで [adjusted] と書いた変数を揃えたとき、それぞれ何本が開いたまま残るかを表示する。
d分離の規則:
  - 合流点（→ X ←）でない変数を揃えると、その道は閉じる
  - 合流点は、それ自身もその子孫も揃えていなければ閉じている。どちらかを揃えると開く

使い方:
  python src/check_dag_paths.py                       # 曝露 = モデルの [exposure]、揃える = [adjusted]
  python src/check_dag_paths.py --drop ACE            # ACE を揃えなかった場合
  python src/check_dag_paths.py --exposure DepressionDx
"""
import argparse
import re
from pathlib import Path

MODEL = Path(__file__).resolve().parent.parent / "docs" / "dag_model.txt"


def read_model(path):
    txt = path.read_text(encoding="utf-8")
    edges = re.findall(r"^\s*(\w+)\s*->\s*(\w+)\s*$", txt, re.M)
    status = {n: s for n, s in re.findall(r"^\s*(\w+)\s*\[(\w+)\]\s*$", txt, re.M)}
    return edges, status


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exposure")
    ap.add_argument("--drop", nargs="*", default=[], help="揃える変数から外す")
    ap.add_argument("--add", nargs="*", default=[], help="揃える変数に加える")
    args = ap.parse_args()

    edges, status = read_model(MODEL)
    parents, children, nbrs = {}, {}, {}
    for a, b in edges:
        children.setdefault(a, set()).add(b)
        parents.setdefault(b, set()).add(a)
        nbrs.setdefault(a, set()).add(b)
        nbrs.setdefault(b, set()).add(a)

    def descendants(n):
        out, stack = set(), [n]
        while stack:
            for c in children.get(stack.pop(), ()):
                if c not in out:
                    out.add(c)
                    stack.append(c)
        return out

    x = args.exposure or next(n for n, s in status.items() if s == "exposure")
    y = next(n for n, s in status.items() if s == "outcome")
    z = ({n for n, s in status.items() if s == "adjusted"} - set(args.drop)) | set(args.add)

    def blocked_by(path):
        for i in range(1, len(path) - 1):
            a, m, b = path[i - 1:i + 2]
            if a in parents.get(m, ()) and b in parents.get(m, ()):
                if m not in z and not (descendants(m) & z):
                    return f"合流点 {m}（揃えていない）"
            elif m in z:
                return m
        return None

    def is_causal(p):
        return all(b in children.get(a, ()) for a, b in zip(p, p[1:]))

    def fmt(p):
        return p[0] + "".join((" -> " if b in children.get(a, ()) else " <- ") + b for a, b in zip(p, p[1:]))

    kinds = {"影響の道": [], "裏口の道": [], "その他の見かけの道": []}
    closed = {k: {} for k in kinds}
    stack = [[x, n] for n in nbrs.get(x, ())]
    while stack:
        path = stack.pop()
        if path[-1] != y:
            stack += [path + [n] for n in nbrs.get(path[-1], ()) if n not in path]
            continue
        if is_causal(path):
            kind = "影響の道"
        elif path[1] in parents.get(x, ()):
            kind = "裏口の道"
        else:
            kind = "その他の見かけの道"
        why = blocked_by(path)
        if why:
            closed[kind][why] = closed[kind].get(why, 0) + 1
        else:
            kinds[kind].append(path)

    print(f"曝露: {x} / アウトカム: {y}")
    print(f"揃える変数: {', '.join(sorted(z))}")
    for kind, paths in kinds.items():
        total = len(paths) + sum(closed[kind].values())
        print(f"\n■ {kind}: {total} 本（開いている {len(paths)} 本）")
        for p in sorted(paths, key=lambda p: (len(p), fmt(p))):
            print("  " + fmt(p))
        if closed[kind]:
            reasons = ", ".join(f"{w} {n}" for w, n in sorted(closed[kind].items(), key=lambda t: -t[1]))
            print(f"  閉じている理由（最初に見つかったもの）: {reasons}")


if __name__ == "__main__":
    main()
