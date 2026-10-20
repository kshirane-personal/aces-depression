"""
データ前処理モジュール（フェーズ1）

リコーディング・ACEスコア算出・分析用データセットの出力を行う。
リコーディングルールは全て src/config.py から参照する。
"""
import warnings

import pandas as pd
import numpy as np

from src.config import (
    EXPOSURE, ADDEPEV3_RECODE, PHYSHLTH_RECODE,
    KEY_VARS_MISSING_CODES, OUTCOMES, OUTCOME_RECODES,
    ACE_HOUSEHOLD, ACE_ABUSE_FREQ, ACE_NEGLECT,
    ACE_HOUSEHOLD_RECODE, ACE_ABUSE_FREQ_RECODE, ACE_NEGLECT_RECODE,
    ACE_CATEGORIES, ACE_CATEGORIES_EXTENDED, ACE_SCORE_COLS_DIVRC8,
    ACEDIVRC_RECODE_DIVRC8, ACE_SCORE_GROUPS,
    COVARIATE_MISSING_CODES,
    AGE_GROUP_COL, AGE_GROUP_EDGES, AGE_GROUP_LABELS,
    AGE_GROUP3_COL, AGE_GROUP3_MAP, AGE_GROUP3_LABELS,
    CHRONIC_VARS, CHRONIC_RECODE, DIABETE4_RECODE,
    DIABETES_SA2_COL, SA2_RECENT_DX_YEARS,
    ACE_SUBSCORES, ACE_SUBSCORE_GROUPS,
    EXPOSURE_SA4, EXPOSURE_SA4_COL, EXPOSURE_SA4_RECODE,
    ADJUSTMENT_VARS, SES_VARS_SECONDARY,
    MAIN_ANALYSIS_FLAG, SECONDARY_ANALYSIS_FLAG, ACE_RESPONDENT_FLAG,
    SA4_ANALYSIS_FLAG, SA5_ANALYSIS_FLAG, SA6_ANALYSIS_FLAG,
    ANALYSIS_DATA, SAMPLE_FLOW,
)
from src.data_loader import load_research_subset, get_load_flow
from src.survey_design import collapse_singleton_strata, format_report


def recode_key_vars(df: pd.DataFrame) -> pd.DataFrame:
    """曝露・感度分析4の曝露・アウトカムのリコーディング

    MENTHLTH は EDA の整合性確認用に読み込むだけなので、ここでは触らない（生の値のまま）。
    """
    # ADDEPEV3（曝露）: 1→1(診断歴あり), 2→0(なし), 7/9→欠損
    if EXPOSURE in df.columns:
        df[EXPOSURE] = df[EXPOSURE].map(ADDEPEV3_RECODE)

    # アウトカム: 直近1年以内→1、それ以外→0、7/9→欠損
    for var, recode_map in OUTCOME_RECODES.items():
        if var in df.columns:
            df[var] = df[var].map(recode_map)

    # _MENT14D（感度分析4の曝露）: 9→欠損。値1-3はそのまま残す
    for var, codes in KEY_VARS_MISSING_CODES.items():
        if var in df.columns:
            df[var] = df[var].replace({c: np.nan for c in codes})

    return df


def recode_ace_variables(df: pd.DataFrame) -> pd.DataFrame:
    """ACE変数のリコーディング（二値化）

    感度分析用に ACEDIVRC=8（両親が未婚）を Not Exposed(0) とした版の
    親の離婚カテゴリも作る。ACEDIVRC が上書きされる前に算出する必要がある。
    """
    if "ACEDIVRC" in df.columns:
        df["ace_parental_separation_divrc8"] = df["ACEDIVRC"].map(
            ACEDIVRC_RECODE_DIVRC8
        )

    for var in ACE_HOUSEHOLD:
        if var in df.columns:
            df[var] = df[var].map(ACE_HOUSEHOLD_RECODE)

    for var in ACE_ABUSE_FREQ:
        if var in df.columns:
            df[var] = df[var].map(ACE_ABUSE_FREQ_RECODE)

    for var in ACE_NEGLECT:
        if var in df.columns:
            df[var] = df[var].map(ACE_NEGLECT_RECODE)

    return df


def compute_ace_categories(
    df: pd.DataFrame, categories: dict | None = None
) -> pd.DataFrame:
    """ACEカテゴリの二値指標を算出

    各カテゴリに複数変数がある場合（例: 性的虐待 = ACETOUCH or ACETTHEM or ACEHVSEX、
    家庭内の物質依存 = ACEDRINK or ACEDRUGS）、いずれか1つでも該当→1、
    全て非該当→0、非該当と欠損の混在→欠損とする。
    カテゴリと変数の対応は config の定義が唯一の情報源。
    既定は感度分析用の10カテゴリを算出し、主解析のスコアは
    そのうち8カテゴリだけを合計して作る（compute_ace_score 参照）。
    """
    categories = ACE_CATEGORIES_EXTENDED if categories is None else categories
    for cat_name, variables in categories.items():
        available = [v for v in variables if v in df.columns]
        if not available:
            # 全欠損の列を作るとACEスコアが全員欠損になり、エラーなく完走して
            # 「有効 0件」とだけ出力される。静かな失敗を防ぐため中断する
            raise ValueError(
                f"ACEカテゴリ '{cat_name}' の構成変数 {variables} が"
                f"データに1つも存在しません。ACEスコアが全欠損になるため中断します。"
            )
        if len(available) < len(variables):
            # BRFSSは州・年次によって設問構成が変わる（MMWR 2023でも
            # Arkansasが性的虐待3問を1問に統合、New Hampshireが2問省略と報告）
            lacking = [v for v in variables if v not in df.columns]
            warnings.warn(
                f"ACEカテゴリ '{cat_name}' の構成変数 {lacking} が欠けています。"
                f"残る {available} のみで算出するため、他州・他年次との比較時は注意してください。",
                stacklevel=2,
            )

        if len(available) == 1:
            df[cat_name] = df[available[0]]
        else:
            cols = df[available]
            has_positive = (cols == 1).any(axis=1)
            all_zero = (cols == 0).all(axis=1)
            df[cat_name] = np.where(
                has_positive, 1.0,
                np.where(all_zero, 0.0, np.nan),
            )

    return df


def compute_ace_score(
    df: pd.DataFrame,
    cat_cols: list[str] | None = None,
    score_col: str = "ace_score",
    group_col: str = "ace_group",
    score_groups: dict | None = None,
) -> pd.DataFrame:
    """ACEスコアと層別グループを算出

    cat_cols は合計対象のカテゴリ列名リスト（既定は主解析の8カテゴリ）。
    score_groups は群の定義（既定は合計スコアの4群 ACE_SCORE_GROUPS）。
    下位スコアでは ACE_SUBSCORE_GROUPS（3群）を渡す。
    全カテゴリのうち1つでも欠損があればスコアは欠損とする。
    これは CDC MMWR 2023 の完全ケース方式（"Participants with missing data for
    any type of ACE were excluded"）と同じ扱い。
    """
    cat_cols = list(ACE_CATEGORIES) if cat_cols is None else list(cat_cols)

    # min_count: 全カテゴリが有効でなければNaN
    df[score_col] = df[cat_cols].sum(axis=1, min_count=len(cat_cols))

    # 層別化（pd.cutで区間を定義）。上限Noneは無制限として扱うため、
    # カテゴリ数を増やしてもスコア上位がビンから外れてNaNになることはない
    groups = list((ACE_SCORE_GROUPS if score_groups is None else score_groups).items())
    bins = [groups[0][1][0] - 0.5]
    for _, (_, high) in groups:
        bins.append(np.inf if high is None else high + 0.5)
    labels = [label for label, _ in groups]

    df[group_col] = pd.cut(
        df[score_col], bins=bins, labels=labels, ordered=True,
    )

    return df


def clean_covariates(df: pd.DataFrame) -> pd.DataFrame:
    """共変量の欠損値コード処理

    PHYSHLTH は特殊値パターン（88→0日, 77/99→欠損）を持つ。
    その他の共変量は COVARIATE_MISSING_CODES に定義された値を NaN に置換する。
    """
    if "PHYSHLTH" in df.columns:
        df["PHYSHLTH"] = df["PHYSHLTH"].replace(PHYSHLTH_RECODE)
        mask = df["PHYSHLTH"].notna() & ~df["PHYSHLTH"].between(0, 30)
        df.loc[mask, "PHYSHLTH"] = np.nan

    for var, codes in COVARIATE_MISSING_CODES.items():
        if var in df.columns:
            df[var] = df[var].replace({c: np.nan for c in codes})

    return df


def recode_chronic(df: pd.DataFrame) -> pd.DataFrame:
    """慢性疾患8項目を二値化する（欠損値コードは clean_covariates で NaN 済み）

    糖尿病は 1=はい のみを 1 とし、妊娠中のみ・境界型は 0（設計シート3-2）。
    想定外の値は map で NaN になる（EDA の生データとの突き合わせで検出できる）。
    """
    for var in CHRONIC_VARS:
        if var in df.columns:
            recode_map = DIABETE4_RECODE if var == "DIABETE4" else CHRONIC_RECODE
            df[var] = df[var].map(recode_map)
    return df


def add_derived_vars(df: pd.DataFrame) -> pd.DataFrame:
    """解析用の派生変数を作る（年齢区分・年齢3区分、感度分析2・4の変数、下位スコア）

    リコード（recode_all の前半）の後に呼ぶこと。
    """
    # 年齢区分（13区分）。_AGE80 は CDC が欠損を補った値で、80歳以上は80にまとめられている
    df[AGE_GROUP_COL] = pd.cut(
        df["_AGE80"], bins=AGE_GROUP_EDGES, labels=AGE_GROUP_LABELS,
        right=False, ordered=True,
    )
    # 年齢3区分（感度分析8）: 13区分をまとめる
    df[AGE_GROUP3_COL] = pd.Categorical(
        df[AGE_GROUP_COL].astype("object").map(AGE_GROUP3_MAP),
        categories=AGE_GROUP3_LABELS, ordered=True,
    )

    # 感度分析2: DIABAGE4 >= _AGE80 - 1 の糖尿病を 0 にする。
    # DIABAGE4 が NaN（98/99、または糖尿病でない人）の行は比較が False になり、元の値のまま
    recent = (df["DIABETE4"] == 1) & (
        df["DIABAGE4"] >= df["_AGE80"] - SA2_RECENT_DX_YEARS
    )
    df[DIABETES_SA2_COL] = df["DIABETE4"].where(~recent, 0.0)

    # 感度分析4の曝露: _MENT14D = 3 → 1、1・2 → 0（9 は recode_key_vars で NaN 済み）
    df[EXPOSURE_SA4_COL] = df[EXPOSURE_SA4].map(EXPOSURE_SA4_RECODE)

    # 副解析の下位スコア（虐待・家庭の機能不全）と3群
    for name, cat_cols in ACE_SUBSCORES.items():
        df = compute_ace_score(
            df, cat_cols, f"{name}_score", f"{name}_group", ACE_SUBSCORE_GROUPS
        )
    return df


def add_analysis_flags(df: pd.DataFrame) -> pd.DataFrame:
    """解析対象の印を付ける（行は削除しない。設計シート9-1・9-4）

    主解析: 曝露・ACEスコア（8カテゴリ）・両アウトカム・調整変数がすべて有効。
    副次的な解析: 主解析の対象のうち、社会経済・医療アクセスの6変数もすべて有効。
    感度分析4・5・6: 主解析の定義のうち1つの条件だけを置き換える（曝露を exposure_sa4 に、
    ACEスコアを10カテゴリ版に、ACEDIVRC=8 を0扱いにした版に）。
    """
    main_cols = [EXPOSURE, "ace_score"] + list(OUTCOMES) + list(ADJUSTMENT_VARS)
    df[MAIN_ANALYSIS_FLAG] = df[main_cols].notna().all(axis=1)
    df[SECONDARY_ANALYSIS_FLAG] = (
        df[MAIN_ANALYSIS_FLAG] & df[list(SES_VARS_SECONDARY)].notna().all(axis=1)
    )
    for flag, old_col, new_col in [
        (SA4_ANALYSIS_FLAG, EXPOSURE, EXPOSURE_SA4_COL),
        (SA5_ANALYSIS_FLAG, "ace_score", "ace_score_ext"),
        (SA6_ANALYSIS_FLAG, "ace_score", "ace_score_divrc8"),
    ]:
        cols = [new_col if c == old_col else c for c in main_cols]
        df[flag] = df[cols].notna().all(axis=1)
    return df


def recode_all(df: pd.DataFrame) -> pd.DataFrame:
    """全リコーディングを適用し、ACEスコアを算出する

    ノートブックから呼び出す場合はこの関数を使う:
        from src.preprocess import recode_all
        df = recode_all(df)
    """
    df = df.copy()
    df = recode_key_vars(df)
    df = recode_ace_variables(df)
    df = compute_ace_categories(df, ACE_CATEGORIES_EXTENDED)
    # 主解析: 8カテゴリ（ace_score / ace_group）
    df = compute_ace_score(df, list(ACE_CATEGORIES), "ace_score", "ace_group")
    # 感度分析5: 10カテゴリ（ネグレクト2項目を追加）
    df = compute_ace_score(
        df, list(ACE_CATEGORIES_EXTENDED), "ace_score_ext", "ace_group_ext"
    )
    # 感度分析6: ACEDIVRC=8 を Not Exposed(0) として扱う（CDC 2021年手順書準拠）
    df = compute_ace_score(
        df, ACE_SCORE_COLS_DIVRC8, "ace_score_divrc8", "ace_group_divrc8"
    )
    df = clean_covariates(df)
    df = recode_chronic(df)
    df = add_derived_vars(df)
    df = add_analysis_flags(df)
    return df


def sample_flow_counts(df: pd.DataFrame) -> list[tuple[str, int]]:
    """解析対象のフロー（累積の条件ごとの件数）を返す。EDA からも使う"""
    steps = [
        ("ACE実施州の回答者（途中で終わった面接を含む）", pd.Series(True, index=df.index)),
        ("ACEモジュールの回答者", df[ACE_RESPONDENT_FLAG]),
        ("うつ病の診断歴（ADDEPEV3）が有効", df[EXPOSURE].notna()),
        ("ACEスコア（8カテゴリすべて）が有効", df["ace_score"].notna()),
        (
            f"両アウトカム（{' / '.join(OUTCOMES)}）が有効",
            df[list(OUTCOMES)].notna().all(axis=1),
        ),
        ("**調整変数がすべて有効（主解析の対象）**", df[list(ADJUSTMENT_VARS)].notna().all(axis=1)),
        (
            "社会経済・医療アクセスの6変数も有効（副次的な解析の対象）",
            df[list(SES_VARS_SECONDARY)].notna().all(axis=1),
        ),
    ]
    out = []
    cum = pd.Series(True, index=df.index)
    for label, mask in steps:
        cum = cum & mask
        out.append((label, int(cum.sum())))
    return out


def write_sample_flow(df: pd.DataFrame, strata_report=None) -> None:
    """各段階での件数を data/interim/sample_flow.md に書き出す

    学会発表でサンプルサイズを聞かれたときに即答できるようにするためと、
    件数が想定外に減っていないかを検出するための記録。
    """
    flow = get_load_flow()
    sources = ["MAIN", "V1", "V2"]
    stages = ["全レコード", "ACE実施州", "ACE回答者"]  # ACE回答者は読み込みでは絞らず、数えるだけ
    counts = {(s, st): n for s, st, n in flow}

    lines = [
        "# サンプルフロー",
        "",
        "`python -m src.preprocess` の実行時に自動生成。",
        "",
        "## 1. 読み込み（ソース別の絞り込み）",
        "",
        "V1 / V2 の回答者は MAIN にも**行として**含まれるため、3ファイルのレコード数を",
        "単純に合計すると二重計上になる。ただし ACE の回答値はバージョン専用ファイルに",
        "しか入っておらず（MAIN では V1/V2 実施州の ACE 回答率が 0.0%）、MAIN だけでは",
        "完結しない。本研究が各ファイルから抽出する州は互いに素なので、回答者に重複はない。",
        "",
        "ACE実施州の回答者は**全員読み込む**（途中で終わった面接の回答者を含む）。サーベイデザインは",
        "この全員で指定する（設計シート9-4）。ACEモジュールの回答者は数えるだけで、印の列",
        "（`ace_module_respondent`）で表す。",
        "",
        "| ソース | ファイルのレコード数 | ACE実施州（読み込む人数） | うちACEモジュールの回答者 |",
        "|---|---:|---:|---:|",
    ]
    totals = dict.fromkeys(stages, 0)
    for s in sources:
        vals = [counts.get((s, st), 0) for st in stages]
        for st, v in zip(stages, vals):
            totals[st] += v
        lines.append(f"| {s} | {vals[0]:,} | {vals[1]:,} | {vals[2]:,} |")
    t = [totals[st] for st in stages]
    lines.append(f"| **合計** | 重複のため計上せず | **{t[1]:,}** | **{t[2]:,}** |")

    universe = counts.get(("MAIN", "全レコード"), 0)
    if universe:
        lines += [
            "",
            f"BRFSS 2024 の総回答者 {universe:,}件 のうち、読み込むのは ACE実施州の "
            f"{t[1]:,}件（{t[1] / universe:.1%}）。そのうち ACEモジュールの回答者は {t[2]:,}件。",
        ]

    total = len(df)
    lines += [
        "",
        f"## 2. 解析対象（{total:,}件から）",
        "",
        "行は削除せず、解析対象かどうかを印の列（`in_main_analysis` / `in_secondary_analysis`）で",
        "表す。サーベイデザインは全員で指定し、解析対象は部分集団として推定するため（設計シート9-4）。",
        "各段階は前の段階の条件をすべて含む（累積）。",
        "",
        "| 段階 | 件数 | 全体に対する割合 | 前の段階から減った件数 |",
        "|---|---:|---:|---:|",
    ]
    prev = None
    for label, n in sample_flow_counts(df):
        pct = f"{n / total:.1%}" if total else "-"
        drop = "-" if prev is None else f"{prev - n:,}"
        lines.append(f"| {label} | {n:,} | {pct} | {drop} |")
        prev = n
    lines += [
        "",
        "調整変数は `config.ADJUSTMENT_VARS`（年齢区分・性別・人種・州・慢性疾患8項目）、",
        "副次的な解析で加える変数は `config.SES_VARS_SECONDARY`。",
        "詳細は `docs/implementation_notes.md` を参照。",
        "",
    ]
    if strata_report is not None:
        lines += [
            "## 3. サーベイデザインの層",
            "",
            "PSUが1つしかない層を、同じ州で番号が隣の層とまとめた（`src/survey_design.py`）。",
            "数えたのはACE実施州の回答者全員（途中で終わった面接を含む）で、解析対象に絞る前。",
            "",
        ] + format_report(strata_report) + [""]
    SAMPLE_FLOW.parent.mkdir(parents=True, exist_ok=True)
    SAMPLE_FLOW.write_text("\n".join(lines), encoding="utf-8")
    print(f"サンプルフロー: {SAMPLE_FLOW}")


def run_preprocessing() -> pd.DataFrame:
    """前処理パイプライン（データ読み込み→リコーディング→保存）"""
    print("データ読み込み中...")
    df = load_research_subset()

    print("リコーディング適用中...")
    df = recode_all(df)

    n = len(df)
    n_dep_valid = df["ADDEPEV3"].notna().sum()
    n_ace_valid = df["ace_score"].notna().sum()

    print(f"\n処理完了: {n:,}件")
    print(f"  ADDEPEV3 有効: {n_dep_valid:,} ({n_dep_valid / n:.1%})")
    if n_dep_valid > 0:
        dep_rate = df.loc[df["ADDEPEV3"].notna(), "ADDEPEV3"].mean()
        print(f"    診断歴あり: {(df['ADDEPEV3'] == 1).sum():,} ({dep_rate:.1%})")
    print(f"  ACEスコア 有効: {n_ace_valid:,} ({n_ace_valid / n:.1%})  ※主解析=8カテゴリ")
    if n_ace_valid > 0:
        print(f"    平均: {df['ace_score'].mean():.2f}, 中央値: {df['ace_score'].median():.0f}")
        for label in ACE_SCORE_GROUPS:
            count = (df["ace_group"] == label).sum()
            print(f"    {label}: {count:,} ({count / n_ace_valid:.1%})")

    for score_col, group_col, desc in [
        ("ace_score_ext", "ace_group_ext", "感度分析5: 10カテゴリ"),
        ("ace_score_divrc8", "ace_group_divrc8", "感度分析6: ACEDIVRC=8を0扱い"),
    ]:
        n_valid = df[score_col].notna().sum()
        print(f"  ACEスコア({desc}) 有効: {n_valid:,} ({n_valid / n:.1%})")
        if n_valid > 0:
            print(f"    平均: {df[score_col].mean():.2f}, 中央値: {df[score_col].median():.0f}")
            for label in ACE_SCORE_GROUPS:
                count = (df[group_col] == label).sum()
                print(f"    {label}: {count:,} ({count / n_valid:.1%})")

    df, strata_report = collapse_singleton_strata(df)
    print(
        f"\nサーベイデザイン: 層 {strata_report.n_strata_before} → {strata_report.n_strata_after}"
        f"（PSUが1つの層 {strata_report.n_single_psu_before} をまとめた）"
    )

    print("\n解析対象:")
    for label, count in sample_flow_counts(df):
        print(f"  {label.strip('*')}: {count:,}")

    df.to_parquet(ANALYSIS_DATA, index=False)
    print(f"\n保存先: {ANALYSIS_DATA}")
    write_sample_flow(df, strata_report)

    return df


if __name__ == "__main__":
    run_preprocessing()
