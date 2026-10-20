"""
EDA: 使う変数を1つずつ調べ、レポートを outputs/eda/eda_report.md に出力する（ステップ4a）

変数ごとに同じ型で出す:
  1. 生データのコードごとの件数と割合（重みなし。特殊コードと空欄を含む）
  2. リコード後の分布
  3. 欠損の件数と割合（州別・データの由来別）
  4. 質問の飛ばし方との整合性（該当する変数のみ）
  5. 生データと分析用データセットで、同じ人の値がリコードの規則で説明できるか

全体として出す: 解析対象のフロー、欠損した人と欠損していない人の比較、層の構成、重み。

**アウトカム（CHECKUP1・FLUSHOT7）は、1変数ずつの分布と欠損だけを見る。** 他の変数と
組み合わせた集計（クロス表・群別の割合・相関）は、主解析の実装まで行わない
（docs/analysis_workflow.md の進め方の原則3）。そのためこのモジュールには、
アウトカムを他の変数と組み合わせる関数を置かない。欠損の州別・由来別の集計は
「欠損かどうか」だけを数え、アウトカムの値は使わない。

実行: python -m src.eda
"""
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    ANALYSIS_DATA, PROJECT_ROOT, WEIGHT_FINAL, STRATUM_COLLAPSED,
    ACE_STATES_MAIN, ACE_STATES_V1, ACE_STATES_V2,
    EXPOSURE, EXPOSURE_SA4, EXPOSURE_SA4_COL, OUTCOMES,
    ACE_ALL_VARS, ACE_CATEGORIES, ACE_SCORE_GROUPS, ACE_SUBSCORES,
    CHRONIC_VARS, SES_VARS_SECONDARY, AGE_GROUP_COL, DIABETES_SA2_COL,
    MAIN_ANALYSIS_FLAG, ACE_RESPONDENT_FLAG,
)
from src.data_loader import load_research_subset
from src.preprocess import sample_flow_counts

EDA_DIR = PROJECT_ROOT / "outputs" / "eda"
EDA_REPORT = EDA_DIR / "eda_report.md"

KEYS = ["_SOURCE", "_STATE", "SEQNO"]
STATE_NAMES = {**ACE_STATES_MAIN, **ACE_STATES_V1, **ACE_STATES_V2}

# 値の範囲を持つ連続変数（コードごとの件数ではなく、範囲と特殊コードを出す）
CONTINUOUS_VARS = {"_AGE80", "DIABAGE4", WEIGHT_FINAL}


# ---------------------------------------------------------------------------
# 表の整形
# ---------------------------------------------------------------------------

def md_table(df: pd.DataFrame, index: bool = True) -> list[str]:
    """DataFrame を Markdown の表の行にする（tabulate に依存しない）"""
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in d.itertuples(index=False):
        lines.append("| " + " | ".join(fmt(v) for v in row) + " |")
    return lines


def fmt(v) -> str:
    if v is None or (not isinstance(v, str) and pd.isna(v)):
        return "空欄"
    if isinstance(v, (float, np.floating)):
        if pd.isna(v):
            return "空欄"
        if float(v).is_integer():
            return f"{int(v):,}"
        return f"{v:,.3f}"
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}"
    return str(v)


def value_counts_table(s: pd.Series) -> pd.DataFrame:
    """値ごとの件数と割合（空欄を含む、重みなし）"""
    vc = s.value_counts(dropna=False).sort_index(na_position="last")
    out = pd.DataFrame({"件数": vc, "割合": (vc / len(s)).map(lambda x: f"{x:.1%}")})
    out.index = [("空欄" if pd.isna(i) else i) for i in out.index]
    out.index.name = "値"
    return out


def state_label(fips) -> str:
    return f"{STATE_NAMES.get(int(fips), int(fips))}"


# ---------------------------------------------------------------------------
# 変数ごとの5項目
# ---------------------------------------------------------------------------

def missing_by_group(missing: pd.Series, df: pd.DataFrame) -> list[str]:
    """欠損の件数と割合を、全体・州別・由来別に出す（欠損かどうかだけを使う）"""
    lines = []
    for col, title in [("_STATE", "州別"), ("_SOURCE", "由来別")]:
        g = pd.DataFrame({"m": missing, "k": df[col]}).groupby("k")["m"]
        t = pd.DataFrame({"人数": g.size(), "欠損": g.sum().astype(int)})
        t["欠損の割合"] = (t["欠損"] / t["人数"]).map(lambda x: f"{x:.1%}")
        if col == "_STATE":
            t.index = [state_label(i) for i in t.index]
        t.index.name = col
        lines += [f"欠損（{title}）", ""] + md_table(t) + [""]
    return lines


def raw_vs_analysis(raw: pd.Series, ana: pd.Series, continuous: bool) -> list[str]:
    """生データとリコード後の値の対応。1つの生の値が複数の値に分かれていないかを確かめる"""
    pair = pd.DataFrame({"raw": raw.values, "ana": ana.astype("object").values})
    if continuous:
        both = pair.dropna()
        diff = both[both["raw"].astype(float) != both["ana"].astype(float)]
        to_nan = pair[pair["raw"].notna() & pair["ana"].isna()]["raw"].value_counts().sort_index()
        lines = [f"- 値が残った人で生データと値が違う件数: **{len(diff):,}**"]
        lines.append(
            "- 生データに値があり、分析用データセットで欠損になった値: "
            + (", ".join(f"{fmt(k)}（{v:,}件）" for k, v in to_nan.items()) or "なし")
        )
        return lines + [""]
    ct = (
        pair.assign(raw=labels(pair["raw"]), ana=labels(pair["ana"]))
        .groupby(["raw", "ana"]).size().rename("件数").reset_index()
    )
    ct.columns = ["生データの値", "分析用データセットの値", "件数"]
    split = ct.groupby("生データの値").size()
    split = split[split > 1]
    lines = md_table(ct, index=False) + [""]
    if len(split):
        lines.append(f"- **[要確認] 1つの生の値が複数の値に分かれている: {list(split.index)}**")
    else:
        lines.append("- 1つの生の値はすべて1つの値に対応している（リコードの規則で説明できる）")
    return lines + [""]


def variable_section(
    name: str, raw: pd.DataFrame, ana: pd.DataFrame,
    ana_col: str | None = None, note: str = "", skip_checks: list[str] | None = None,
) -> list[str]:
    """1変数の5項目。ana_col はリコード後の列名（既定は同じ名前）"""
    ana_col = ana_col or name
    continuous = name in CONTINUOUS_VARS
    lines = [f"### {name}", ""]
    if note:
        lines += [note, ""]

    lines += ["**1. 生データのコード（重みなし）**", ""]
    r = raw[name]
    if continuous:
        valid = r.dropna()
        lines.append(
            f"- 値がある人 {len(valid):,}、空欄 {r.isna().sum():,}。"
            f"最小 {fmt(valid.min())}、中央値 {fmt(valid.median())}、最大 {fmt(valid.max())}"
        )
        top = valid.value_counts().sort_index()
        special = top[top.index >= 97] if name == "DIABAGE4" else top[top.index >= 80] if name == "_AGE80" else top.iloc[0:0]
        if len(special):
            lines.append("- 上端の値: " + ", ".join(f"{fmt(k)}（{v:,}件）" for k, v in special.items()))
        lines.append("")
    else:
        lines += md_table(value_counts_table(r)) + [""]

    lines += [f"**2. リコード後の分布（`{ana_col}`）**", ""]
    a = ana[ana_col]
    if continuous:
        va = a.dropna()
        lines += [f"- 値がある人 {len(va):,}、欠損 {a.isna().sum():,}。最小 {fmt(va.min())}、最大 {fmt(va.max())}", ""]
    else:
        lines += md_table(value_counts_table(a)) + [""]

    lines += ["**3. 欠損**", ""]
    miss = a.isna()
    lines += [f"- 欠損 {miss.sum():,}人（{miss.mean():.1%}）", ""]
    lines += missing_by_group(miss, ana)

    if skip_checks:
        lines += ["**4. 質問の飛ばし方との整合性**", ""] + skip_checks + [""]

    lines += ["**5. 生データと分析用データセットの対応**", ""]
    lines += raw_vs_analysis(r, a, continuous)
    return lines


# ---------------------------------------------------------------------------
# 飛ばし方の整合性
# ---------------------------------------------------------------------------

def check_diabage(raw: pd.DataFrame) -> list[str]:
    has = raw["DIABAGE4"].notna()
    dia1 = raw["DIABETE4"] == 1
    lines = [
        f"- `DIABETE4` = 1 の人: {dia1.sum():,}。そのうち `DIABAGE4` に値がある人: {(dia1 & has).sum():,}、空欄: {(dia1 & ~has).sum():,}",
        f"- `DIABETE4` ≠ 1 なのに `DIABAGE4` に値がある人: **{(~dia1 & has).sum():,}**",
    ]
    age = raw["DIABAGE4"].where(raw["DIABAGE4"] <= 97)
    over = (age > raw["_AGE80"]) & (raw["_AGE80"] < 80)
    lines.append(f"- 診断年齢が現在の年齢（`_AGE80`、80歳未満）より大きい矛盾: **{over.sum():,}**")
    diff = (raw["_AGE80"] - age)[dia1 & age.notna()]
    lines.append(
        "- 現在の年齢 − 診断年齢（糖尿病の人）: "
        f"0: {(diff == 0).sum():,}、1: {(diff == 1).sum():,}、2以上: {(diff >= 2).sum():,}、"
        f"負: {(diff < 0).sum():,}（うち80歳以上 {((diff < 0) & (raw['_AGE80'] >= 80)).sum():,}）"
    )
    return lines


def check_ment14d(raw: pd.DataFrame) -> list[str]:
    m = raw["MENTHLTH"].replace({88.0: 0.0})
    expected = pd.Series(np.nan, index=raw.index)
    expected[m == 0] = 1
    expected[m.between(1, 13)] = 2
    expected[m.between(14, 30)] = 3
    expected[raw["MENTHLTH"].isin([77.0, 99.0]) | raw["MENTHLTH"].isna()] = 9
    mismatch = expected != raw["_MENT14D"]
    return [
        "- `MENTHLTH`（88=0日, 1-30=日数, 77/99/空欄=不明）から3区分を作り直して `_MENT14D` と比較",
        f"- 一致しない人: **{mismatch.sum():,}**",
    ]


def check_age(raw: pd.DataFrame) -> list[str]:
    edges = [18, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, np.inf]
    from_age80 = pd.cut(raw["_AGE80"], bins=edges, labels=range(1, 14), right=False).astype(float)
    g5 = raw["_AGEG5YR"]
    valid = g5.between(1, 13)
    return [
        f"- `_AGEG5YR` が 14（わからない/回答拒否）の人: {(g5 == 14).sum():,}。この人たちの `_AGE80` は CDC が補った値",
        f"- `_AGEG5YR` が有効な人で、`_AGE80` の5歳区分と一致しない人: **{(from_age80[valid] != g5[valid]).sum():,}**",
    ]


def check_race(raw: pd.DataFrame) -> list[str]:
    # _RACEGR3: 1=白人, 2=黒人, 3=その他, 4=多人種, 5=ヒスパニック, 9=不明
    # _IMPRACE: 1=白人, 2=黒人, 3=アジア系, 4=先住民, 5=ヒスパニック, 6=その他
    ct = pd.crosstab(raw["_RACEGR3"].fillna(-1), raw["_IMPRACE"].fillna(-1))
    ct.index = [("空欄" if i == -1 else int(i)) for i in ct.index]
    ct.columns = [("空欄" if i == -1 else f"_IMPRACE={int(i)}") for i in ct.columns]
    ct.index.name = "_RACEGR3"
    agree = (
        ((raw["_RACEGR3"] == 1) & (raw["_IMPRACE"] != 1))
        | ((raw["_RACEGR3"] == 2) & (raw["_IMPRACE"] != 2))
        | ((raw["_RACEGR3"] == 5) & (raw["_IMPRACE"] != 5))
    )
    return [
        "- `_RACEGR3` との対応（白人・黒人・ヒスパニックは同じ区分になるはず。"
        "`_RACEGR3`=9 の人は `_IMPRACE` で補われている）",
        "",
        *md_table(ct),
        "",
        f"- 白人・黒人・ヒスパニックで区分が食い違う人: **{agree.sum():,}**",
    ]


# ---------------------------------------------------------------------------
# ACE の派生（カテゴリ・スコア・群）
# ---------------------------------------------------------------------------

def ace_derived_section(ana: pd.DataFrame) -> list[str]:
    lines = ["### ACE 8カテゴリ・合計スコア・4群・下位スコア", ""]
    cats = list(ACE_CATEGORIES)
    t = pd.DataFrame({
        "該当(1)": [int((ana[c] == 1).sum()) for c in cats],
        "非該当(0)": [int((ana[c] == 0).sum()) for c in cats],
        "欠損": [int(ana[c].isna().sum()) for c in cats],
    }, index=cats)
    t.index.name = "カテゴリ"
    lines += ["**8カテゴリ**", ""] + md_table(t) + [""]

    lines += ["**合計スコア（`ace_score`）**", ""] + md_table(value_counts_table(ana["ace_score"])) + [""]
    lines += ["**4群（`ace_group`）**", ""] + md_table(value_counts_table(ana["ace_group"].astype("object"))) + [""]

    # 整合性: スコアはカテゴリの合計、群はスコアの区切り
    recomputed = ana[cats].sum(axis=1, min_count=len(cats))
    bad_score = ~((recomputed == ana["ace_score"]) | (recomputed.isna() & ana["ace_score"].isna()))
    lines.append(f"- スコアがカテゴリの合計と一致しない人: **{bad_score.sum():,}**")
    bad_group = 0
    for label, (lo, hi) in ACE_SCORE_GROUPS.items():
        in_range = ana["ace_score"].ge(lo) & (ana["ace_score"].le(hi) if hi is not None else True)
        bad_group += int((in_range & (ana["ace_group"].astype("object") != label)).sum())
    lines.append(f"- 群がスコアの区切りと一致しない人: **{bad_group:,}**")
    lines += [""]
    lines += missing_by_group(ana["ace_score"].isna(), ana)

    for name, sub_cats in ACE_SUBSCORES.items():
        lines += [f"**下位スコア `{name}_score` / `{name}_group`（{len(sub_cats)}カテゴリ）**", ""]
        lines += md_table(value_counts_table(ana[f"{name}_group"].astype("object"))) + [""]
        re = ana[sub_cats].sum(axis=1, min_count=len(sub_cats))
        bad = ~((re == ana[f"{name}_score"]) | (re.isna() & ana[f"{name}_score"].isna()))
        lines += [f"- スコアがカテゴリの合計と一致しない人: **{bad.sum():,}**", ""]
    return lines


# ---------------------------------------------------------------------------
# 全体
# ---------------------------------------------------------------------------

def flow_section(ana: pd.DataFrame) -> list[str]:
    rows = sample_flow_counts(ana)
    t = pd.DataFrame(rows, columns=["段階（累積）", "人数"])
    t["前の段階から減った人数"] = [0] + [rows[i - 1][1] - rows[i][1] for i in range(1, len(rows))]
    return ["## A. 解析対象のフロー", ""] + md_table(t, index=False) + [""]


def labels(s: pd.Series) -> pd.Series:
    """値を表示用の文字列にする（数値と「空欄」が混ざっても並べ替えられるように）"""
    return s.astype("object").map(fmt)


def weighted_share(s: pd.Series, w: pd.Series) -> pd.Series:
    return w.groupby(labels(s)).sum() / w.sum()


def comparison_groups(ana: pd.DataFrame) -> list[tuple[str, pd.Series]]:
    """欠損の比較に使う3群（ACE実施州の回答者全員を、重なりなく分ける）"""
    flag = ana[MAIN_ANALYSIS_FLAG]
    resp = ana[ACE_RESPONDENT_FLAG]
    return [
        ("主解析の対象", flag),
        ("ACEモジュールの回答者だが対象外", resp & ~flag),
        ("ACEモジュールに答えていない人", ~resp),
    ]


def missing_comparison_section(ana: pd.DataFrame) -> list[str]:
    """欠損した人と欠損していない人の比較（3群）。アウトカムは含めない"""
    groups = comparison_groups(ana)
    lines = [
        "## B. 欠損した人と欠損していない人の比較",
        "",
        "ACE実施州の回答者全員を3群に分けて比べる。アウトカムは含めない。",
        "割合は各群の人数に対するもの（列ごとに合計100%）。",
        "",
    ]
    lines += [f"- {label}: {int(m.sum()):,}人" for label, m in groups] + [""]
    w = ana[WEIGHT_FINAL]
    for col, title in [
        (AGE_GROUP_COL, "年齢区分"), ("_SEX", "性別（1=男性, 2=女性）"),
        ("_IMPRACE", "人種（_IMPRACE）"), ("_STATE", "州"),
        (EXPOSURE, "うつ病の診断歴（1=あり, 0=なし）"),
        ("DISPCODE", "面接の結果（1100=完了, 1200=部分完了）"),
    ]:
        rows = {}
        for label, m in groups:
            rows[f"{label}（重みなし）"] = labels(ana.loc[m, col]).value_counts(normalize=True)
            rows[f"{label}（重み付き）"] = weighted_share(ana.loc[m, col], w[m])
        t = pd.DataFrame(rows).fillna(0.0)
        if col == "_STATE":
            t.index = [state_label(float(i.replace(",", ""))) for i in t.index]
        t = t.map(lambda x: f"{x:.1%}")
        t.index.name = title
        lines += [f"**{title}**", ""] + md_table(t) + [""]
    return lines + [""]


def strata_section(ana: pd.DataFrame) -> list[str]:
    lines = ["## C. サーベイデザイン（層）", ""]
    resp = ana[ACE_RESPONDENT_FLAG]
    for title, sub in [
        ("ACE実施州の回答者全員（デザインを指定する集団）", ana),
        ("ACEモジュールの回答者に絞った場合（参考）", ana[resp]),
        ("主解析の対象に絞った場合（参考）", ana[ana[MAIN_ANALYSIS_FLAG]]),
    ]:
        sizes = sub.groupby("_STSTR").size()
        n_psu = sub.groupby("_STSTR")["_PSU"].nunique()
        q = sizes.quantile([0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0])
        lines += [
            f"**{title}**（{len(sub):,}人）",
            "",
            f"- 層の数: {len(sizes):,}。(層, PSU) の組の数: {sub.groupby(['_STSTR', '_PSU']).ngroups:,}",
            "- 層ごとの回答者数: " + "、".join(f"{int(k * 100)}%点 {int(v)}" for k, v in q.items()),
            f"- PSUが1つの層: **{int((n_psu == 1).sum())}**（参考: 回答者が1人の層 {int((sizes == 1).sum())}）",
        ]
        single = n_psu[n_psu == 1].index
        if len(single):
            st = sub[sub["_STSTR"].isin(single)].groupby("_STSTR")["_STATE"].first()
            lines.append("- PSUが1つの層の一覧: " + ", ".join(f"{int(s)}（{state_label(st[s])}）" for s in single))
        lines.append("")

    # ACEモジュールの回答者を1人も含まない層（部分集団の推定では、その層の寄与は0になる）
    g = ana.groupby("_STSTR")[ACE_RESPONDENT_FLAG].agg(["size", "sum"])
    empty = g[g["sum"] == 0]
    last = (ana["_STSTR"] % 10).astype(int)
    ct = pd.crosstab(last, ana[ACE_RESPONDENT_FLAG].map({True: "ACEモジュールの回答者", False: "答えていない人"}))
    ct.index.name = "層番号の末尾1桁"
    lines += [
        f"- ACEモジュールの回答者を1人も含まない層: {len(empty)}層（{int(empty['size'].sum()):,}人）",
        "",
        "層番号の末尾1桁ごとの人数:",
        "",
        *md_table(ct),
        "",
    ]
    psu_after = ana.groupby(STRATUM_COLLAPSED)["_PSU"].nunique()
    lines += [
        f"**まとめた後（`{STRATUM_COLLAPSED}`、全員）**: 層の数 {len(psu_after):,}、PSUが1つの層 {int((psu_after == 1).sum())}",
        "",
    ]
    return lines


def kish_deff(w: pd.Series) -> float:
    return len(w) * (w ** 2).sum() / w.sum() ** 2


def weight_section(ana: pd.DataFrame) -> list[str]:
    lines = ["## D. 重み（`_FINALWT`）", ""]

    def summarize(w: pd.Series) -> dict:
        return {
            "人数": len(w), "最小": w.min(), "最大": w.max(),
            "最大/最小": w.max() / w.min(), "変動係数": w.std() / w.mean(),
            "Kishのデザイン効果": kish_deff(w), "有効人数": len(w) / kish_deff(w),
        }

    w = ana[WEIGHT_FINAL]
    rows = {
        "ACE実施州の回答者全員": summarize(w),
        "ACEモジュールの回答者": summarize(w[ana[ACE_RESPONDENT_FLAG]]),
        "主解析の対象": summarize(w[ana[MAIN_ANALYSIS_FLAG]]),
    }
    for fips, g in ana.groupby("_STATE"):
        rows[state_label(fips)] = summarize(g[WEIGHT_FINAL])
    t = pd.DataFrame(rows).T
    t.index.name = "集団"
    lines += md_table(t) + [""]
    lines.append(f"- 0以下の重み: {int((w <= 0).sum())}人、欠損: {int(w.isna().sum())}人")
    return lines + [""]


def design_var_section(raw: pd.DataFrame, ana: pd.DataFrame) -> list[str]:
    lines = ["### サーベイデザイン変数", ""]
    for col in ["_STSTR", "_PSU", WEIGHT_FINAL]:
        miss = ana[col].isna().sum()
        same = (raw[col].astype(float) == ana[col].astype(float)).sum()
        lines.append(f"- `{col}`: 欠損 {miss:,}人。生データと値が一致する人 {same:,} / {len(ana):,}")
    lines.append("- 層・PSU・重みの分布は C・D 節")
    return lines + [""]


# ---------------------------------------------------------------------------
# 実行
# ---------------------------------------------------------------------------

def load_paired() -> tuple[pd.DataFrame, pd.DataFrame]:
    """生データと分析用データセットを、同じ人が同じ行に並ぶように揃えて返す"""
    raw = load_research_subset()
    ana = pd.read_parquet(ANALYSIS_DATA)
    for name, d in [("生データ", raw), ("分析用データセット", ana)]:
        if d.duplicated(KEYS).any():
            raise ValueError(f"{name}で {KEYS} が重複しています。突き合わせできません。")
    raw = raw.set_index(KEYS)
    ana = ana.set_index(KEYS)
    if len(raw) != len(ana) or not raw.index.sort_values().equals(ana.index.sort_values()):
        raise ValueError("生データと分析用データセットで回答者が一致しません。")
    raw = raw.loc[ana.index]
    return raw.reset_index(), ana.reset_index()


def build_report() -> list[str]:
    raw, ana = load_paired()
    lines = [
        "# EDA レポート（ステップ4a）",
        "",
        "`python -m src.eda` で生成。生データ（`load_research_subset()`）と分析用データセット"
        "（`data/processed/analysis_data.parquet`）を `_SOURCE`・`_STATE`・`SEQNO` で突き合わせた。"
        f"対象はACE実施州の回答者 {len(ana):,}人（途中で終わった面接を含む）。"
        f"うちACEモジュールの回答者は {int(ana[ACE_RESPONDENT_FLAG].sum()):,}人。"
        "E節の欠損には、ACEモジュールまで進まなかった人の欠損も含まれる。",
        "",
        "**アウトカム（CHECKUP1・FLUSHOT7）は1変数ずつの分布と欠損だけを示す。** 他の変数との組み合わせは集計していない。",
        "",
    ]
    lines += flow_section(ana) + missing_comparison_section(ana)
    lines += strata_section(ana) + weight_section(ana)

    lines += ["## E. 変数ごとの記録", "", "### 曝露", ""]
    lines += variable_section(EXPOSURE, raw, ana, note="曝露: うつ病（抑うつ性障害）の診断歴")
    lines += variable_section(
        EXPOSURE_SA4, raw, ana, note="感度分析4の曝露の元の変数（9 → 欠損）",
        skip_checks=check_ment14d(raw),
    )
    lines += ["**感度分析4の曝露（`exposure_sa4`）**", ""]
    lines += md_table(value_counts_table(ana[EXPOSURE_SA4_COL])) + [""]

    lines += ["### アウトカム（1変数ずつ。他の変数との組み合わせはしない）", ""]
    for var in OUTCOMES:
        lines += variable_section(var, raw, ana)

    lines += ["### ACE（13項目）", ""]
    for var in ACE_ALL_VARS:
        lines += variable_section(var, raw, ana)
    lines += ace_derived_section(ana)

    lines += ["### 調整変数", ""]
    lines += variable_section("_AGE80", raw, ana, skip_checks=check_age(raw))
    lines += [f"**年齢区分（`{AGE_GROUP_COL}`）**", ""] + md_table(value_counts_table(ana[AGE_GROUP_COL].astype("object"))) + [""]
    lines += variable_section("_SEX", raw, ana)
    lines += variable_section("_IMPRACE", raw, ana, skip_checks=check_race(raw))
    lines += variable_section("_STATE", raw, ana)
    for var in CHRONIC_VARS:
        lines += variable_section(var, raw, ana)

    lines += ["### 感度分析2", ""]
    lines += variable_section(
        "DIABAGE4", raw, ana, note="糖尿病と最初に言われた年齢（98/99 → 欠損）",
        skip_checks=check_diabage(raw),
    )
    lines += [f"**`{DIABETES_SA2_COL}`**", ""] + md_table(value_counts_table(ana[DIABETES_SA2_COL])) + [""]
    moved = ((ana["DIABETE4"] == 1) & (ana[DIABETES_SA2_COL] == 0)).sum()
    lines += [f"- 糖尿病ありから「なし」に変えた人: {moved:,}（糖尿病 {int((ana['DIABETE4'] == 1).sum()):,}人の {moved / (ana['DIABETE4'] == 1).sum():.1%}）", ""]

    lines += ["### 副次的な解析で加える変数", ""]
    for var in SES_VARS_SECONDARY:
        lines += variable_section(var, raw, ana)

    lines += design_var_section(raw, ana)
    return lines


def main() -> None:
    lines = build_report()
    EDA_DIR.mkdir(parents=True, exist_ok=True)
    EDA_REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"EDA レポート: {EDA_REPORT}")


if __name__ == "__main__":
    main()
