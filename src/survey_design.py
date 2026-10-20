"""
サーベイデザインの準備（PSUが1つしかない層をまとめる）

分散の推定には、各層に2つ以上の一次抽出単位（PSU）が必要になる。PSUが1つしかない層は
その層のばらつきを推定できないため、同じ州の中で番号が隣の層とまとめる（設計シート9-4）。
BRFSS では回答者1人ずつが別々の PSU なので、結果は「回答者が1人の層」と同じになるが、
分散が計算できない理由に合わせて条件は「PSUの数が1」で判定する。

モデルの当てはめとは独立させてある。前処理（preprocess.py）で列を作って保存し、
信頼区間の計算（ステップ4b・5）からも同じ関数を呼べる。
"""
from dataclasses import dataclass, field

import pandas as pd

from src.config import STRATUM_COLLAPSED


@dataclass
class CollapseReport:
    """層をまとめた結果の記録"""
    n_strata_before: int
    n_single_psu_before: int
    n_singleton_before: int  # 参考: 回答者が1人の層（BRFSS では PSU が1つの層と一致するはず）
    n_strata_after: int
    # まとめた層: (州, まとめた層, まとめ先の層)
    merges: list[tuple[int, float, float]] = field(default_factory=list)

    @property
    def n_merged(self) -> int:
        return len(self.merges)


def collapse_singleton_strata(
    df: pd.DataFrame,
    stratum_col: str = "_STSTR",
    state_col: str = "_STATE",
    psu_col: str = "_PSU",
    out_col: str = STRATUM_COLLAPSED,
) -> tuple[pd.DataFrame, CollapseReport]:
    """PSUが1つしかない層を、同じ州で番号が隣の層とまとめた列を作る

    「隣の層」の決め方:
      同じ州の層を番号順に並べ、**1つ前（番号が1つ小さい側）の層**とまとめる。
      州の中で最も番号が小さい層だけは、前の層がないので**1つ後（大きい側）の層**とまとめる。
      「番号が1つ小さい」は番号の値ではなく、並べた順番での隣を指す（層番号は連番ではない）。

    数えるのは渡されたデータ全体（ACE実施州の全回答者71,968人。途中で終わった面接の
    回答者を含む）。ACEモジュールの回答者や解析対象に絞って数えると層の構造が崩れるため、
    絞る前に呼ぶこと（設計シート9-4）。
    元の層の列は残し、まとめた後の層を out_col に入れる。
    まとめた後にPSUが1つの層が残っていたら ValueError で止める。
    """
    if df[stratum_col].isna().any() or df[state_col].isna().any():
        raise ValueError(f"{stratum_col} または {state_col} に欠損があります。層をまとめられません。")

    sizes = df.groupby(stratum_col).size()
    n_psu = df.groupby(stratum_col)[psu_col].nunique()
    strata_state = df.groupby(stratum_col)[state_col].agg(["nunique", "first"])
    if (strata_state["nunique"] > 1).any():
        raise ValueError("複数の州にまたがる層があります。州の中で隣の層を決められません。")

    # まとめる組を union-find で管理する。PSUが1つの層が隣り合うと、まとめ先どうしが
    # 互いを指すことがある（例: 州で最初の層は後ろへ、その後ろの層は前へ）ため、
    # 「どこへ移すか」ではなく「どの層どうしを同じ組にするか」として扱う
    parent = {s: s for s in sizes.index}

    def find(s):
        while parent[s] != s:
            parent[s] = parent[parent[s]]
            s = parent[s]
        return s

    merges: list[tuple[int, float, float]] = []
    for state, strata in strata_state.groupby("first").groups.items():
        ordered = sorted(strata)
        for i, stratum in enumerate(ordered):
            if n_psu[stratum] != 1:
                continue
            if len(ordered) == 1:
                raise ValueError(f"州 {int(state)} には層が1つしかなく、まとめる先がありません。")
            target = ordered[i - 1] if i > 0 else ordered[i + 1]
            parent[find(stratum)] = find(target)
            merges.append((int(state), stratum, target))

    # まとめた後の層の番号は、組の中で最も小さい元の層番号にする
    groups: dict = {}
    for s in sizes.index:
        groups.setdefault(find(s), []).append(s)
    final = {s: min(members) for members in groups.values() for s in members}
    out = df.copy()
    out[out_col] = out[stratum_col].map(final)

    psu_after = out.groupby(out_col)[psu_col].nunique()
    remaining = psu_after[psu_after == 1]
    if len(remaining) > 0:
        raise ValueError(f"まとめた後もPSUが1つの層が残っています: {list(remaining.index)}")

    report = CollapseReport(
        n_strata_before=len(sizes),
        n_single_psu_before=int((n_psu == 1).sum()),
        n_singleton_before=int((sizes == 1).sum()),
        n_strata_after=len(psu_after),
        merges=merges,
    )
    return out, report


def format_report(report: CollapseReport) -> list[str]:
    """層をまとめた結果を Markdown の行として返す（sample_flow・EDA で使う）"""
    lines = [
        f"- まとめる前の層の数: {report.n_strata_before:,}",
        f"- PSUが1つの層: {report.n_single_psu_before}（参考: 回答者が1人の層 {report.n_singleton_before}）",
        f"- まとめた層の数: {report.n_merged}",
        f"- まとめた後の層の数: {report.n_strata_after:,}",
        "",
        "| 州（FIPS） | まとめた層 | まとめ先の層 |",
        "|---|---|---|",
    ]
    for state, src, dst in report.merges:
        lines.append(f"| {state} | {int(src)} | {int(dst)} |")
    return lines
