"""
研究で使用する変数定義・リコーディングルール・定数の一元管理
"""
from pathlib import Path

import numpy as np

# === パス定義 ===
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
DATA_INTERIM = PROJECT_ROOT / "data" / "interim"
OUTPUTS_FIGURES = PROJECT_ROOT / "outputs" / "figures"
OUTPUTS_TABLES = PROJECT_ROOT / "outputs" / "tables"

# === データファイル ===
MAIN_DATA = DATA_RAW / "LLCP2024.XPT "  # 末尾スペースあり（CDC原本のまま）
V1_DATA = DATA_RAW / "LLCP24V1.XPT"
V2_DATA = DATA_RAW / "LLCP24V2.XPT"

# === 分析用データセット（前処理の出力） ===
ANALYSIS_DATA = DATA_PROCESSED / "analysis_data.parquet"

# サンプルフロー（各段階での件数の記録）。学会発表でのサンプルサイズ説明と、
# 件数が想定外に減っていないかの検出に使う
SAMPLE_FLOW = DATA_INTERIM / "sample_flow.md"

# === レコード識別子 ===
# 3ソースは縦結合するため結合キーとしては使わない。個票の一意識別・重複チェック用
MERGE_KEYS = ["SEQNO", "_STATE"]

# === ウェイト変数 ===
# ソース別ウェイト。生データではソースごとに名前が異なる
WEIGHT_MAIN = "_LLCPWT"
WEIGHT_V1 = "_LCPWTV1"
WEIGHT_V2 = "_LCPWTV2"
WEIGHT_TRUNCATED = "_LLCPWT2"

# 統合後に使うウェイト。data_loader がソース別ウェイトをこの名前に統一する。
# 分析では常にこれを使う（CLAUDE.md「統計解析上の必須ルール」）
WEIGHT_FINAL = "_FINALWT"

# === サーベイデザイン変数 ===
# 生データから読み込む変数。_LLCPWT はメインデータにしか存在しない
SURVEY_VARS_SOURCE = ["_STATE", "SEQNO", "_STSTR", "_PSU", "_LLCPWT", "_LLCPWT2"]

# ACEモジュールの回答者の印（ACE_FILTER_VAR が空でない人）。data_loader が作る。
# リコードで 7/9 が欠損になる前の生の値で判定するため、読み込みの時点で作る
ACE_RESPONDENT_FLAG = "ace_module_respondent"

# data_loader が統合時に作る派生変数
DERIVED_VARS = ["_SOURCE", WEIGHT_FINAL, ACE_RESPONDENT_FLAG]

# 統合後のデータセットに実在するサーベイデザイン変数。
# _LLCPWT は3ソースの共通列に無いため統合時に落ちる。ウェイトは WEIGHT_FINAL を使う
SURVEY_VARS = ["_STATE", "SEQNO", "_STSTR", "_PSU", "_LLCPWT2"] + DERIVED_VARS

# PSUが1つしかない層を、同じ州で番号が隣の層とまとめた後の層（src/survey_design.py で作る。
# 元の _STSTR は残す）。分散の推定ではこちらを層として使う（設計シート9-4）
STRATUM_COLLAPSED = "_STSTR_COLLAPSED"

# === ACEモジュール実施州（FIPSコード） ===
ACE_STATES_MAIN = {12: "FL", 13: "GA", 15: "HI", 32: "NV", 38: "ND", 51: "VA", 72: "PR", 78: "USVI"}
ACE_STATES_V1 = {19: "IA", 23: "ME", 39: "OH"}
ACE_STATES_V2 = {4: "AZ", 40: "OK"}

# === 曝露・アウトカム（研究設計: docs/study_design_sheet.md 項目3・5） ===
# 曝露: うつ病（抑うつ性障害）の診断歴。生涯の診断歴であり、現在のうつ状態ではない
EXPOSURE = "ADDEPEV3"

# 感度分析4の曝露: 過去30日のメンタル不良が14日以上か（MENTHLTH から CDC が算出した3区分。
# 1=0日, 2=1-13日, 3=14日以上, 9=欠損）。診断を経ない指標として検出バイアスを確かめる
EXPOSURE_SA4 = "_MENT14D"

# アウトカム: 定期健診とインフルエンザ予防接種。別々に解析し、合成しない
OUTCOMES = ["CHECKUP1", "FLUSHOT7"]

# ADDEPEV3のリコーディング: 1=はい → 1, 2=いいえ → 0, 7/9=欠損
ADDEPEV3_RECODE = {1.0: 1, 2.0: 0, 7.0: np.nan, 9.0: np.nan}

# PHYSHLTH の特殊値（88=0日, 77=わからない, 99=回答拒否）
PHYSHLTH_RECODE = {88.0: 0, 77.0: np.nan, 99.0: np.nan}

# 曝露・アウトカムの欠損値コードの登録。共変量と同じく登録漏れを validate_data で検出する
# KEY_VARS_RECODED: 個別のリコード表（ADDEPEV3_RECODE / OUTCOME_RECODES）で欠損を処理する変数
# KEY_VARS_MISSING_CODES: 欠損値コードを NaN にするだけの変数（値は preprocess で二値化する）
KEY_VARS_RECODED = [EXPOSURE] + OUTCOMES
KEY_VARS_MISSING_CODES = {
    EXPOSURE_SA4: [9.0],
}
KEY_VARS = KEY_VARS_RECODED + list(KEY_VARS_MISSING_CODES)

# 解析には使わず、EDA の確認のためだけに読み込む変数。リコードしない（生の値のまま残る）
# MENTHLTH: _MENT14D の元の変数（整合性の確認）
# DISPCODE: 面接の結果（1100=完了, 1200=部分完了）。ACEモジュールまで進まなかった人の記述
REFERENCE_VARS = ["MENTHLTH", "DISPCODE"]

# === ACEs変数（13項目。うち11項目をACEスコアの8カテゴリに集約する） ===
# 家庭内の機能不全（はい/いいえ形式: 1=はい, 2=いいえ）
ACE_HOUSEHOLD = {
    "ACEDEPRS": "家庭内の精神疾患（うつ病・精神疾患・自殺傾向のある同居人）",
    "ACEDRINK": "家庭内の飲酒問題（問題飲酒者・アルコール依存症の同居人）",
    "ACEDRUGS": "家庭内の薬物使用（違法薬物使用・処方薬乱用の同居人）",
    "ACEPRISN": "家庭内の収監歴（刑務所に服役した同居人）",
    "ACEDIVRC": "親の離婚・別居",
}

# 虐待・DV（頻度形式: 1=Never, 2=Once, 3=More than once）
ACE_ABUSE_FREQ = {
    "ACEPUNCH": "DV目撃（親や同居の大人同士が互いに暴力をふるった頻度）",
    "ACEHURT1": "身体的虐待（親や同居の大人に殴る・蹴る等で身体的に傷つけられた頻度）",
    "ACESWEAR": "精神的虐待（罵倒・侮辱を受けた頻度）",
    "ACETOUCH": "性的虐待（性的接触を受けた頻度）",
    "ACETTHEM": "性的虐待（性的接触を試みられた頻度）",
    "ACEHVSEX": "性的虐待（性行為を強制された頻度）",
}

# ネグレクト（頻度形式: 1=Never〜5=All of the time、逆転項目）
ACE_NEGLECT = {
    "ACEADSAF": "情緒的安全（安全・守られていると感じた頻度、1=全くない〜5=いつも）",
    "ACEADNED": "基本的ニーズ（基本的な必要を満たそうとしてくれた頻度、1=全くない〜5=いつも）",
}

ACE_ALL_VARS = list(ACE_HOUSEHOLD.keys()) + list(ACE_ABUSE_FREQ.keys()) + list(ACE_NEGLECT.keys())

# ACEモジュール回答者の判定に使う設問（モジュール13の冒頭の設問）。
# 定義順に依存しないよう明示する。「ACE項目のいずれかに回答」に広げても
# 拾えるのは+1件のみだったため、単一設問での判定を採用している。
# 読み込みでの絞り込みには使わない（ACE実施州の回答者は全員残す。設計シート9-4）。
# ACE_RESPONDENT_FLAG の判定にだけ使う
ACE_FILTER_VAR = "ACEDEPRS"

# ACEスコア算出のための二値化ルール
# 家庭内の機能不全: 1(はい)→1, 2(いいえ)→0, 8(両親が未婚/ACEDIVRC用)→欠損
#
# 値8（両親が未婚）の扱いはCDCの2文書で見解が分かれる:
#   - MMWR 2023;72(26)   : 欠損として扱う（"responses of 'Parents not married' or
#                          'Don't know' were coded as missing"）
#   - CDC 2021年手順書    : Not Exposed(0) として扱う
# 本研究は主解析をMMWR 2023に合わせて「欠損」とする（実データで790件, 1.3%）。
# CDC 2021手順書に沿った版は感度分析として別途算出する（ACEDIVRC_RECODE_DIVRC8）。
ACE_HOUSEHOLD_RECODE = {1.0: 1, 2.0: 0, 7.0: np.nan, 8.0: np.nan, 9.0: np.nan}

# 感度分析用: ACEDIVRC の値8を Not Exposed(0) として扱う（CDC 2021年手順書準拠）
ACEDIVRC_RECODE_DIVRC8 = {1.0: 1, 2.0: 0, 7.0: np.nan, 8.0: 0, 9.0: np.nan}

# 虐待（頻度）: 1(Never/なし)→0, 2(Once/1回)→1, 3(More than once/2回以上)→1
ACE_ABUSE_FREQ_RECODE = {1.0: 0, 2.0: 1, 3.0: 1, 7.0: np.nan, 9.0: np.nan}

# ネグレクト（逆転項目）: 1(Never)/2(A little)/3(Some)→1（ネグレクト）, 4(Most)/5(All)→0（保護あり）
ACE_NEGLECT_RECODE = {1.0: 1, 2.0: 1, 3.0: 1, 4.0: 0, 5.0: 0, 7.0: np.nan, 9.0: np.nan}

# ACEスコアに使用する8カテゴリ（11項目を8カテゴリに集約）※主解析の曝露定義
ACE_CATEGORIES = {
    "ace_emotional_abuse": ["ACESWEAR"],          # 精神的虐待
    "ace_physical_abuse": ["ACEHURT1"],  # 身体的虐待（子どもが直接受けた暴力）
    "ace_sexual_abuse": ["ACETOUCH", "ACETTHEM", "ACEHVSEX"],  # 性的虐待（3項目のいずれか）
    "ace_household_mental": ["ACEDEPRS"],          # 家庭内の精神疾患
    "ace_household_substance": ["ACEDRINK", "ACEDRUGS"],  # 家庭内の物質依存（いずれか）
    "ace_household_dv": ["ACEPUNCH"],              # DV目撃（親同士の暴力）
    "ace_parental_separation": ["ACEDIVRC"],       # 親の離婚・別居
    "ace_household_incarceration": ["ACEPRISN"],   # 家族の収監
}

# ネグレクト2カテゴリ（感度分析用。主解析の ACE_CATEGORIES には含めない）
# 5段階頻度の逆転項目であり、二値化の閾値が他項目より恣意的なため主解析から外している。
# 例: ACEADSAF を 1-3=ネグレクトとすると該当12.6%、1-2なら6.9%、1のみなら4.3%と3倍動く。
# 一方でα（内的整合性）は 0.742→0.770 と改善し、追加で失うのは518件のみ。
# 両定義を事前指定し、フェーズ6で「ACEスコア定義」の感度分析として比較する。
ACE_CATEGORIES_NEGLECT = {
    "ace_neglect_emotional": ["ACEADSAF"],   # 情緒的ネグレクト（安全・被保護感）
    "ace_neglect_physical": ["ACEADNED"],    # 身体的ネグレクト（基本的ニーズ）
}

# 感度分析用の10カテゴリ（8カテゴリ + ネグレクト2カテゴリ）
ACE_CATEGORIES_EXTENDED = {**ACE_CATEGORIES, **ACE_CATEGORIES_NEGLECT}

# 感度分析用: 親の離婚カテゴリのみ ACEDIVRC=8→0 版に差し替えた8カテゴリ
# （カテゴリ数は主解析と同じ8。ACEDIVRC=8 の790件を欠損にせず拾う）
ACE_SCORE_COLS_DIVRC8 = [
    c for c in ACE_CATEGORIES if c != "ace_parental_separation"
] + ["ace_parental_separation_divrc8"]

# === アウトカムのリコーディング（直近1年以内 → 1、それ以外 → 0） ===
# CHECKUP1: 1（1年以内）→1, 2/3/4（1年以上前）と 8（受けたことがない）→0, 7/9→欠損
# 他の予防医療変数（LASTDEN4・HIVTST7・がん検診系5変数）は使わないため読み込まない
# （理由は docs/research_plan.md 2.3）
OUTCOME_RECODES = {
    "CHECKUP1": {1.0: 1, 2.0: 0, 3.0: 0, 4.0: 0, 7.0: np.nan, 8.0: 0, 9.0: np.nan},
    "FLUSHOT7": {1.0: 1, 2.0: 0, 7.0: np.nan, 9.0: np.nan},
}

# === 人口統計・SES変数 ===
DEMOGRAPHIC_VARS = {
    "_AGE80": "年齢（18-80の連続値。80=80歳以上。CDCが欠損を補った値）",
    "_AGEG5YR": "年齢（5歳刻み14カテゴリ）。EDAで _AGE80 との整合確認に使う",
    "_AGE_G": "年齢（6カテゴリ）",
    "_SEX": "性別（1=男性, 2=女性）",
    "_IMPRACE": "人種/民族（6区分。CDCが欠損を補った値）",
    "_RACE": "人種/民族",
    "_RACEGR3": "人種/民族（5カテゴリ）。EDAで _IMPRACE との整合確認に使う",
    "MARITAL": "婚姻状況",
    "_EDUCAG": "教育水準（4カテゴリ）",
    "_INCOMG1": "世帯収入カテゴリ",
    "EMPLOY1": "雇用状態",
}

# === 医療アクセス変数 ===
HEALTH_ACCESS_VARS = {
    "_HLTHPL2": "健康保険加入（1=あり, 2=なし）",
    "MEDCOST1": "費用を理由に受診を控えた経験（過去12か月）",
    "PERSDOC3": "かかりつけ医の有無",
}

# === 健康行動・健康状態の共変量 ===
HEALTH_BEHAVIOR_VARS = {
    "_SMOKER3": "喫煙状況（4カテゴリ）",
    "_RFBING6": "過度飲酒（1=なし, 2=あり）",
    "_BMI5CAT": "BMIカテゴリ（4カテゴリ）",
    "_BMI5": "BMI（連続値×100）",
    "_TOTINDA": "運動習慣（1=あり, 2=なし）",
    "EXERANY2": "過去30日間の運動実施",
}

HEALTH_STATUS_VARS = {
    "GENHLTH": "主観的健康感（1=非常に良い〜5=悪い）",
    "PHYSHLTH": "過去30日間の身体的健康不良日数",
    "DIABETE4": "糖尿病の診断歴",
    "CVDINFR4": "心筋梗塞の診断歴",
    "CVDSTRK3": "脳卒中の診断歴",
    "CVDCRHD4": "狭心症または冠動脈疾患の診断歴",
    "CHCCOPD3": "COPD・肺気腫・慢性気管支炎の診断歴",
    "ASTHMA3": "喘息の診断歴",
    "CHCKDNY2": "腎臓病の診断歴",
    "CHCOCNC1": "悪性黒色腫またはその他のがんの診断歴",
    "DIABAGE4": "糖尿病と最初に言われた年齢（DIABETE4=1 の人のみ回答）",
    "_RFHLTH": "健康状態良好（1=良好, 2=不良）",
}

# SDOHモジュールの変数（LSATISFY・SDLONELY・SDHEMPLY）は使わないため読み込まない（設計シート9-1）

# === 全研究変数のリスト ===
ALL_RESEARCH_VARS = (
    KEY_VARS
    + REFERENCE_VARS
    + ACE_ALL_VARS
    + list(DEMOGRAPHIC_VARS.keys())
    + list(HEALTH_ACCESS_VARS.keys())
    + list(HEALTH_BEHAVIOR_VARS.keys())
    + list(HEALTH_STATUS_VARS.keys())
    + SURVEY_VARS_SOURCE
)

# === 共変量の定義 ===
# 読み込む共変量の母集合（欠損値コードの登録確認の対象）。
# 主解析で揃える変数は ADJUSTMENT_VARS、副次的な解析で加える変数は SES_VARS_SECONDARY
COVARIATE_VARS = (
    list(DEMOGRAPHIC_VARS.keys())
    + list(HEALTH_ACCESS_VARS.keys())
    + list(HEALTH_BEHAVIOR_VARS.keys())
    + list(HEALTH_STATUS_VARS.keys())
)

# 慢性疾患の診断歴8項目（主解析で揃える。設計シート3-2）
CHRONIC_VARS = [
    "DIABETE4", "CVDINFR4", "CVDCRHD4", "CVDSTRK3",
    "CHCCOPD3", "ASTHMA3", "CHCKDNY2", "CHCOCNC1",
]

# 感度分析3: 受診習慣に関係なく診断されやすい慢性疾患だけで揃える（設計シート3-4）
CHRONIC_VARS_SA3 = ["CVDINFR4", "CVDSTRK3", "ASTHMA3"]

# 年齢区分の列名（_AGE80 から preprocess で作る。設計シート9-4）
AGE_GROUP_COL = "age_group"

# 主解析で揃える変数（派生後の列名。設計シート3-2・9-4）
ADJUSTMENT_VARS = [AGE_GROUP_COL, "_SEX", "_IMPRACE", "_STATE"] + CHRONIC_VARS

# 曝露（うつ病歴）との交互作用を入れる調整変数（設計シート6-2・6-5・9-5。2026-10-20 追加）。
# 主解析・下位スコアの副解析・すべての感度分析のモデルに「うつ病歴 × 年齢区分」を入れる
EXPOSURE_BY_ADJUST = [AGE_GROUP_COL]

# 感度分析8: 「うつ病歴 × ACE群 × 年齢3区分」を加える（設計シート9-2）。年齢3区分は age_group から作る
AGE_GROUP3_COL = "age_group3"

# 副次的な解析で加える社会経済・医療アクセスの変数（設計シート9-2）
SES_VARS_SECONDARY = ["_INCOMG1", "_EDUCAG", "EMPLOY1", "_HLTHPL2", "PERSDOC3", "MEDCOST1"]

# 共変量の欠損値コード（リコーディング対象外変数の「わからない/回答拒否」）
COVARIATE_MISSING_CODES = {
    "_AGEG5YR": [14.0],   # 13=80歳以上が最高齢カテゴリ。14はわからない/回答拒否/欠損
    "_RACE": [9.0],
    "_RACEGR3": [9.0],
    "MARITAL": [9.0],
    "_EDUCAG": [9.0],
    "_INCOMG1": [9.0],
    "EMPLOY1": [9.0],
    "_HLTHPL2": [9.0],
    "MEDCOST1": [7.0, 9.0],
    "PERSDOC3": [7.0, 9.0],
    "_SMOKER3": [9.0],
    "_RFBING6": [9.0],
    "_TOTINDA": [9.0],
    "EXERANY2": [7.0, 9.0],
    "GENHLTH": [7.0, 9.0],
    "DIABETE4": [7.0, 9.0],
    "CVDINFR4": [7.0, 9.0],
    "CVDSTRK3": [7.0, 9.0],
    "CVDCRHD4": [7.0, 9.0],
    "CHCCOPD3": [7.0, 9.0],
    "ASTHMA3": [7.0, 9.0],
    "CHCKDNY2": [7.0, 9.0],
    "CHCOCNC1": [7.0, 9.0],
    # DIABAGE4 は 1-97 が年齢（97=97歳以上）で、98=わからない、99=回答拒否。
    # 全体の欠損コードの規則（7, 9, 77, 99）に当てはまらない（7・9 は年齢として有効）ため、
    # 変数ごとのコードとして登録する
    "DIABAGE4": [98.0, 99.0],
    "_RFHLTH": [9.0],
}

# 欠損値コードを持たない共変量（BLANK=NaNのみ）。登録漏れと区別するため明示する
# _AGE80・_IMPRACE は CDC が欠損を補った変数なので欠損値コードを持たない
COVARIATES_NO_MISSING_CODE = ["_SEX", "_AGE_G", "_BMI5CAT", "_BMI5", "_AGE80", "_IMPRACE"]

# 特殊値パターン（88=0日, 77/99=欠損）のため clean_covariates() で個別処理する共変量
COVARIATES_SPECIAL_HANDLING = ["PHYSHLTH"]

# 欠損の扱いは完全ケース（設計シート9-1）。欠損率の閾値で処理を決める規則は廃止した

# === ACEスコアの層別化 ===
# 層別化は CDC MMWR 2023;72(26) 準拠の4群（zero / one / two to three / four or more）。
# 「4以上」の上限は None = 無制限。8カテゴリ(0-8)でも10カテゴリ(0-10)でも同じ定義で層別できる
ACE_SCORE_GROUPS = {
    "0": (0, 0),
    "1": (1, 1),
    "2-3": (2, 3),
    "4以上": (4, None),
}

# === 派生変数（preprocess で作る。設計シート4-2・9-1・9-2・9-4） ===
# 年齢区分: _AGE80 を5歳刻みの13区分にする（左閉じ・右開き）。最後の区分は上限なし
AGE_GROUP_EDGES = [18, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, np.inf]
AGE_GROUP_LABELS = [
    "18-24", "25-29", "30-34", "35-39", "40-44", "45-49", "50-54",
    "55-59", "60-64", "65-69", "70-74", "75-79", "80以上",
]
# 年齢3区分（感度分析8）: 18-49 / 50-69 / 70以上。13区分の年齢区分をまとめる
AGE_GROUP3_MAP = {
    "18-24": "18-49", "25-29": "18-49", "30-34": "18-49", "35-39": "18-49",
    "40-44": "18-49", "45-49": "18-49",
    "50-54": "50-69", "55-59": "50-69", "60-64": "50-69", "65-69": "50-69",
    "70-74": "70以上", "75-79": "70以上", "80以上": "70以上",
}
AGE_GROUP3_LABELS = ["18-49", "50-69", "70以上"]

# 慢性疾患の二値化（欠損値コード 7/9 は clean_covariates で NaN にした後に適用する）
CHRONIC_RECODE = {1.0: 1, 2.0: 0}
# 糖尿病: 1=はい のみを該当とし、2=妊娠中のみ・3=いいえ・4=境界型 は「なし」（設計シート3-2）
DIABETE4_RECODE = {1.0: 1, 2.0: 0, 3.0: 0, 4.0: 0}

# 感度分析2: 過去1年以内に診断された可能性のある糖尿病を「なし」とする列。
# DIABAGE4 >= _AGE80 - SA2_RECENT_DX_YEARS の糖尿病を 0 にする。
# DIABAGE4 が不明（98/99）の人は「最近」と判断する根拠がないため 1 のまま（設計シート9-4）
DIABETES_SA2_COL = "DIABETE4_SA2"
SA2_RECENT_DX_YEARS = 1

# 副解析の下位スコア（設計シート4-2）。合計スコアと同じく、含まれるカテゴリが
# 1つでも欠損ならスコアも欠損。DV目撃は家庭の機能不全側に入れる（CDCの慣例）
ACE_SUBSCORES = {
    "ace_abuse": ["ace_emotional_abuse", "ace_physical_abuse", "ace_sexual_abuse"],
    "ace_household": [
        "ace_household_mental", "ace_household_substance", "ace_household_dv",
        "ace_household_incarceration", "ace_parental_separation",
    ],
}
# 下位スコアの3群。各「群 × うつ病診断歴」のセルが1,000件以上になる区切り（設計シート4-2）
ACE_SUBSCORE_GROUPS = {
    "0": (0, 0),
    "1": (1, 1),
    "2以上": (2, None),
}

# 感度分析4の曝露: _MENT14D = 3（14日以上）→ 1、1・2 → 0（9 は欠損コードとして NaN 済み）
EXPOSURE_SA4_COL = "exposure_sa4"
EXPOSURE_SA4_RECODE = {1.0: 0, 2.0: 0, 3.0: 1}

# 解析対象の印（行は削除せず、印の列で表す。設計シート9-1・9-4）
MAIN_ANALYSIS_FLAG = "in_main_analysis"
SECONDARY_ANALYSIS_FLAG = "in_secondary_analysis"
# 感度分析4・5・6の解析対象: 主解析の対象の定義のうち、1つの条件だけを置き換えた印
# （4: うつ病歴 → exposure_sa4、5: ace_score → ace_score_ext、6: ace_score → ace_score_divrc8）
SA4_ANALYSIS_FLAG = "in_sa4_analysis"
SA5_ANALYSIS_FLAG = "in_sa5_analysis"
SA6_ANALYSIS_FLAG = "in_sa6_analysis"

# 感度分析7: 重みをすべて1にした列（src/run_analysis.py が実行時に作る。データセットには保存しない）
WEIGHT_UNWEIGHTED_SA7 = "weight_unweighted_sa7"

# === 乱数シード ===
RANDOM_SEED = 42

# === 推定の診断（src/estimation.py の diagnose。設計シート9-5） ===
# 警告を出すだけで、推定の結果は変えない
DIAG_MAX_ABS_COEF = 10.0   # 係数の絶対値がこれを超えたら分離の兆候
DIAG_MAX_SE = 5.0          # 係数の標準誤差（サンドイッチ型の目安）がこれを超えたら分離の兆候
DIAG_MIN_CELL = 10         # 群・水準の人数（重みなし）がこれ未満なら警告

# === 追加解析（凍結後に計画。docs/addendum_plan_diagnosis.md） ===
# 主解析・判定は変えない。結果は探索的な所見として扱う（設計シート9-6 の D1、9-7）

# 追加解析1: うつ病の診断歴 × 現在の症状（過去30日のメンタル不良14日以上）の4群比較
# 解析対象: 主解析の対象のうち、exposure_sa4 も有効な人。src/diagnosis_layers.py が実行時に作り、
# データセットには保存しない（感度分析7の重みの列と同じ扱い）
LAYER_ANALYSIS_FLAG = "in_layer_analysis"
LAYER_SYMPTOM_COL = EXPOSURE_SA4_COL

# 追加解析2: 診断に関わる偏りの定量的バイアス分析（src/bias_analysis.py）
# Se: 生涯にうつ病にかかった人のうち、診断された割合。k: うつ病にかかった人の中で、
# 診断された人と診断されていない人の受診率の差（割合の差。0.10 = 10ポイント）
BIAS_SE_GRID = [round(0.50 + 0.05 * i, 2) for i in range(11)]          # 0.50, 0.55, …, 1.00
BIAS_K_GRID = [round(0.01 * i, 2) for i in range(31)]                  # 0, 1, …, 30ポイント
BIAS_SE_TABLE = [0.6, 0.7, 0.8, 0.9]                                   # 代表点の表（信頼区間つき）
BIAS_K_TABLE = [0.0, 0.05, 0.10, 0.15, 0.20]
BIAS_REFERENCE = (0.7, 0.10)        # 代表点（Se, k）: シナリオS2・S3の表とブートストラップの照合に使う。Se は文献の参照値（約0.5〜0.9）の中ほど
# シナリオS2・S3: ACE群 0 / 1 / 2-3 / 4以上 で Se・k を、ACE 0 から 4以上 へ直線的にずらす
BIAS_ACE_SHAPE = [0.0, 1 / 3, 2 / 3, 1.0]
BIAS_SE_ACE_SHIFTS = [-0.10, 0.10]  # S2: ACE 4以上 の Se を ACE 0 より 0.10 低く／高く
BIAS_K_ACE_SHIFTS = [-0.05, 0.05]   # S3: ACE 4以上 の k を ACE 0 より 5ポイント小さく／大きく

# 照合（線形化 と Rao-Wu ブートストラップ）の繰り返し回数
ADDENDUM_B_BOOT = 500
