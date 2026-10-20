"""
BRFSS 2024データの読み込み・統合ユーティリティ

メインデータ（LLCP2024）とオプショナルモジュール版（V1, V2）を統合し、
ACEモジュール実施州の回答者の研究用データセットを構築する。
"""
import pandas as pd
from src.config import (
    MAIN_DATA, V1_DATA, V2_DATA,
    WEIGHT_MAIN, WEIGHT_V1, WEIGHT_V2, WEIGHT_FINAL,
    ACE_FILTER_VAR, ACE_RESPONDENT_FLAG, ALL_RESEARCH_VARS, DERIVED_VARS,
    ACE_STATES_MAIN, ACE_STATES_V1, ACE_STATES_V2,
)


# 読み込み各段階の件数。load_merged_research_data() の先頭でクリアされる
_LOAD_FLOW: list[tuple[str, str, int]] = []


def get_load_flow() -> list[tuple[str, str, int]]:
    """直近の読み込みで記録したサンプルフロー（ソース, 段階, 件数）を返す"""
    return list(_LOAD_FLOW)


def load_xpt(path: str | object, columns: list[str] | None = None) -> pd.DataFrame:
    """XPTファイルを読み込み、指定列のみ返す"""
    df = pd.read_sas(str(path), format="xport")
    if columns:
        available = [c for c in columns if c in df.columns]
        df = df[available]
    return df


def load_main_ace_subset() -> pd.DataFrame:
    """メインデータからACEモジュール実施州のレコードを抽出（全回答者）"""
    df = load_xpt(MAIN_DATA)
    _LOAD_FLOW.append(("MAIN", "全レコード", len(df)))

    ace_states = set(ACE_STATES_MAIN.keys())
    in_states = df["_STATE"].isin(ace_states)
    _LOAD_FLOW.append(("MAIN", "ACE実施州", int(in_states.sum())))

    # ACE実施州の回答者を全員残す（途中で終わった面接の回答者を含む。設計シート9-4）。
    # ACEモジュールの回答者かどうかは印の列で表す
    respondent = df[ACE_FILTER_VAR].notna()
    _LOAD_FLOW.append(("MAIN", "ACE回答者", int((in_states & respondent).sum())))
    df = df[in_states].copy()
    df[ACE_RESPONDENT_FLAG] = df[ACE_FILTER_VAR].notna()
    df["_SOURCE"] = "MAIN"
    df[WEIGHT_FINAL] = df[WEIGHT_MAIN]
    return df


def load_v1_ace_subset() -> pd.DataFrame:
    """V1データからACEモジュール実施州のレコードを抽出（全回答者）"""
    df = load_xpt(V1_DATA)
    _LOAD_FLOW.append(("V1", "全レコード", len(df)))

    ace_states = set(ACE_STATES_V1.keys())
    in_states = df["_STATE"].isin(ace_states)
    _LOAD_FLOW.append(("V1", "ACE実施州", int(in_states.sum())))

    # ACE実施州の回答者を全員残す（途中で終わった面接の回答者を含む。設計シート9-4）。
    # ACEモジュールの回答者かどうかは印の列で表す
    respondent = df[ACE_FILTER_VAR].notna()
    _LOAD_FLOW.append(("V1", "ACE回答者", int((in_states & respondent).sum())))
    df = df[in_states].copy()
    df[ACE_RESPONDENT_FLAG] = df[ACE_FILTER_VAR].notna()
    df["_SOURCE"] = "V1"
    df[WEIGHT_FINAL] = df[WEIGHT_V1]
    return df


def load_v2_ace_subset() -> pd.DataFrame:
    """V2データからACEモジュール実施州のレコードを抽出（全回答者）"""
    df = load_xpt(V2_DATA)
    _LOAD_FLOW.append(("V2", "全レコード", len(df)))

    ace_states = set(ACE_STATES_V2.keys())
    in_states = df["_STATE"].isin(ace_states)
    _LOAD_FLOW.append(("V2", "ACE実施州", int(in_states.sum())))

    # ACE実施州の回答者を全員残す（途中で終わった面接の回答者を含む。設計シート9-4）。
    # ACEモジュールの回答者かどうかは印の列で表す
    respondent = df[ACE_FILTER_VAR].notna()
    _LOAD_FLOW.append(("V2", "ACE回答者", int((in_states & respondent).sum())))
    df = df[in_states].copy()
    df[ACE_RESPONDENT_FLAG] = df[ACE_FILTER_VAR].notna()
    df["_SOURCE"] = "V2"
    df[WEIGHT_FINAL] = df[WEIGHT_V2]
    return df


def load_merged_research_data(columns: list[str] | None = None) -> pd.DataFrame:
    """
    メイン・V1・V2を統合した研究用データセットを構築

    各ソースからACEモジュール実施州の回答者を全員抽出し、共通の列で縦結合する。
    ACEモジュールの回答者かどうかは ACE_RESPONDENT_FLAG の列で表す。
    ウェイト変数は WEIGHT_FINAL（_FINALWT）に統一する。

    Parameters
    ----------
    columns : list[str] | None
        返す列を指定。Noneの場合はALL_RESEARCH_VARSを使用。

    Returns
    -------
    pd.DataFrame
        統合済みの研究用データセット
    """
    _LOAD_FLOW.clear()

    print("メインデータ読み込み中...", flush=True)
    df_main = load_main_ace_subset()
    print(f"  メイン: {len(df_main):,}件（{list(ACE_STATES_MAIN.values())}）")

    print("V1データ読み込み中...", flush=True)
    df_v1 = load_v1_ace_subset()
    print(f"  V1: {len(df_v1):,}件（{list(ACE_STATES_V1.values())}）")

    print("V2データ読み込み中...", flush=True)
    df_v2 = load_v2_ace_subset()
    print(f"  V2: {len(df_v2):,}件（{list(ACE_STATES_V2.values())}）")

    common_cols = sorted(
        set(df_main.columns) & set(df_v1.columns) & set(df_v2.columns)
    )
    extra_cols = list(DERIVED_VARS)
    use_cols = sorted(set(common_cols + extra_cols))

    df = pd.concat(
        [df_main[use_cols], df_v1[use_cols], df_v2[use_cols]],
        ignore_index=True,
    )
    print(f"統合完了: {len(df):,}件, {len(df.columns)}変数")

    if columns:
        available = [c for c in columns if c in df.columns]
        df = df[available]

    return df


def load_research_subset() -> pd.DataFrame:
    """研究関連変数のみに絞った軽量データセットを返す"""
    cols = list(set(ALL_RESEARCH_VARS + DERIVED_VARS))
    return load_merged_research_data(columns=cols)


if __name__ == "__main__":
    df = load_research_subset()
    print(f"\n最終データセット: {df.shape[0]:,}行 x {df.shape[1]}列")
    print(f"ソース別件数:\n{df['_SOURCE'].value_counts().to_string()}")
