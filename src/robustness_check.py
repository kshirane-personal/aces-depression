"""
モデルの形がずれた模擬データでの点検（ステップ5a、設計シート9-5）

ステップ4b（src/simulation_check.py）は、推定の手順が前提とする形（ロジスティックモデルで、
調整変数の効果が足し算で効く形）の模擬データで検証した。ここでは、手順が**前提としない形**の
ずれを1つずつ加えた模擬データで、今の手順（estimation.main_spec と同じモデル）の IC が
どれだけ外れるかを見る。推定のモデルは変えない。

  仕組みA: うつ病歴の効果が年齢で違う（うつ病歴 × 年齢区分）
  仕組みB: うつ病歴の効果が州で違う（うつ病歴 × 州）
  仕組みC: ACEによる修飾の大きさが年齢で違う（うつ病歴 × ACE群 × 年齢区分）

本当の値は、推定と別の計算経路で求める。estimation.standardize や Prepared.design を使わず、
元のデータの列から真のロジットを直接組み立て、部分集団の全員の ACE と うつ病歴を書き換えた
真の確率を重み付き平均する（設計シート6-2の式）。推定と同じ関数で答えを出すと、その関数の
誤りを見つけられないため。ずれのない場合に、この経路とステップ4bの経路が一致することも確かめる。

**本物のアウトカム（CHECKUP1・FLUSHOT7）は読み込まない**（simulation_check.load_without_outcomes）。

ステップ5a追加指示（2026-10-20）で、主解析のモデルに「うつ病歴 × 年齢区分」を加えた（設計シート9-5）。
新しいモデル（main_spec）と感度分析8のモデル（sa8_spec）で点検し、参考に元のモデルの点推定も出す。

あわせて、推定の診断（estimation.diagnose）が、わざと分離を起こしたデータで警告を出すことを確かめる。

実行: python -m src.robustness_check   結果: outputs/simulation/robustness_report.md
"""
import time
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import fsolve
from scipy.special import expit

from src.config import (
    AGE_GROUP_COL, CHRONIC_VARS, EXPOSURE, MAIN_ANALYSIS_FLAG, RANDOM_SEED, WEIGHT_FINAL,
)
from dataclasses import replace

from src.estimation import (
    EstimationWarning, main_spec, sa8_spec, prepare, estimate, estimate_prepared, standardize,
)
from src.simulation_check import (
    ADJ_AGE_STEP, ADJ_CHRONIC, ADJ_FEMALE, ADJ_RACE, ADJ_STATE_ALT, BETA_ACE, INT_SHAPE,
    OUT_DIR, SETTINGS, SIM_OUTCOME, Z, CI_LEVEL, Setting, calibrate, load_without_outcomes,
    simulate_y, _md,
)
from src.variance import make_design, linearization_se

N_REPS = 200
BIAS_RULE = 0.01            # 設計シート9-5: 平均のずれが1ポイント未満ならモデルを変えない
COVER_FLAG = 0.94           # これを下回る被覆率は目立つように書く

# ずれの大きさ（指示書の目安）
GAMMA_AGE = 0.5             # 仕組みA: うつ病歴の効果が 18-24歳と80歳以上で 0.5 違う（年齢区分に沿って直線的）
STATE_SD = 0.2              # 仕組みB: 州ごとの値は N(0, 0.2²) から1回だけ引く
C_FIXED_SETTING2 = -0.239   # 仕組みC・設定2: 年齢による修飾の項の大きさ（ステップ4b 設定1の交互作用の大きさ）


def age_multiplier(k: np.ndarray, n_age: int) -> np.ndarray:
    """仕組みC・設定1: 修飾の大きさに掛ける年齢の倍率。18-24歳で2、80歳以上で0（平均がおよそ1）"""
    return 2.0 * (1 - k / (n_age - 1))


def age_contrast(k: np.ndarray, n_age: int) -> np.ndarray:
    """仕組みC・設定2: 年齢による修飾の形。18-24歳で+1、80歳以上で−1（直線）"""
    return 1 - 2 * k / (n_age - 1)


# ---------------------------------------------------------------------------
# 本当の値の計算（推定と別の経路）
# ---------------------------------------------------------------------------

@dataclass
class TruthData:
    """部分集団の人の、真のロジットを組み立てる材料（元のデータの列から直接作る）"""
    index: pd.Index
    w: np.ndarray
    dep: np.ndarray       # 観測されたうつ病歴（0/1）
    ace: np.ndarray       # 観測された ACE 群の番号（0〜3）
    age: np.ndarray       # 年齢区分の番号（0〜12）
    state: np.ndarray     # 州の番号（データ全体の州を番号順に並べた位置）
    adj: np.ndarray       # 調整変数による部分（年齢・性別・人種・州・慢性疾患）
    n_age: int
    n_state: int
    ace_labels: list
    age_labels: list


def build_truth_data(df: pd.DataFrame) -> TruthData:
    sub = df[df[MAIN_ANALYSIS_FLAG].astype(bool)]
    age_labels = list(df[AGE_GROUP_COL].cat.categories)
    age = sub[AGE_GROUP_COL].cat.codes.to_numpy().astype(int)
    ace_labels = list(df["ace_group"].cat.categories)
    ace = sub["ace_group"].cat.codes.to_numpy().astype(int)
    states = sorted(df["_STATE"].dropna().unique())
    state = np.searchsorted(states, sub["_STATE"].to_numpy())
    # 州: 最初の州が0、その次から番号順に +0.1, −0.1, … （simulation_check と同じ値）
    state_eff = np.array([0.0] + [ADJ_STATE_ALT * (1 if (s - 1) % 2 == 0 else -1)
                                  for s in range(1, len(states))])
    race_eff = sub["_IMPRACE"].map({1.0: 0.0, **ADJ_RACE}).to_numpy()
    adj = (ADJ_AGE_STEP * age
           + ADJ_FEMALE * (sub["_SEX"].to_numpy() == 2)
           + race_eff
           + state_eff[state]
           + ADJ_CHRONIC * sub[CHRONIC_VARS].sum(axis=1).to_numpy())
    assert not np.isnan(adj).any()
    return TruthData(
        index=sub.index, w=sub[WEIGHT_FINAL].to_numpy(float),
        dep=sub[EXPOSURE].to_numpy(float), ace=ace, age=age, state=state, adj=adj,
        n_age=len(age_labels), n_state=len(states), ace_labels=ace_labels, age_labels=age_labels,
    )


@dataclass
class Scenario:
    setting: Setting
    mechanism: str              # "なし" / "A" / "B" / "C"
    state_dev: np.ndarray | None = None   # 仕組みB の州ごとの値

    @property
    def label(self) -> str:
        return f"{self.setting.name[:3]} × 仕組み{self.mechanism}"


def linpred(T: TruthData, sc: Scenario, params, dep, ace) -> np.ndarray:
    """真のロジット。dep・ace はスカラー（全員を書き換える）か配列（観測値）"""
    b0, bd, k_int = params
    dep = np.broadcast_to(np.asarray(dep, float), T.w.shape)
    ace = np.broadcast_to(np.asarray(ace, int), T.w.shape)
    shape = np.asarray(INT_SHAPE)[ace]
    modification = k_int * shape            # ACEによる修飾（うつ病歴の効果への上乗せ）
    dev = np.zeros_like(T.w)                # うつ病歴の効果へのずれ（ACE と関係しないもの）
    if sc.mechanism == "A":
        dev = GAMMA_AGE * T.age / (T.n_age - 1)
    elif sc.mechanism == "B":
        dev = sc.state_dev[T.state]
    elif sc.mechanism == "C":
        if sc.setting.target_ic is not None:
            modification = k_int * shape * age_multiplier(T.age, T.n_age)
        else:
            modification = C_FIXED_SETTING2 * shape * age_contrast(T.age, T.n_age)
    return b0 + bd * dep + np.asarray(BETA_ACE)[ace] + dep * (modification + dev) + T.adj


def true_values(T: TruthData, sc: Scenario, params, mask: np.ndarray | None = None) -> dict:
    """設計シート6-2の式: 部分集団（mask があればその中）の全員の ACE を a、うつ病歴を1/0に
    書き換えた真の確率の差を、重み付きで平均する"""
    m = np.ones_like(T.w, bool) if mask is None else mask
    w = T.w[m]
    delta, mean1, mean0 = {}, {}, {}
    for a, lv in enumerate(T.ace_labels):
        p1 = expit(linpred(T, sc, params, 1, a))[m]
        p0 = expit(linpred(T, sc, params, 0, a))[m]
        mean1[lv], mean0[lv] = w @ p1 / w.sum(), w @ p0 / w.sum()
        delta[lv] = mean1[lv] - mean0[lv]
    return {"delta": delta, "mean1": mean1, "mean0": mean0,
            "ic": delta[T.ace_labels[-1]] - delta[T.ace_labels[0]]}


def true_rate(T: TruthData, sc: Scenario, params) -> float:
    return float(T.w @ expit(linpred(T, sc, params, T.dep, T.ace)) / T.w.sum())


def calibrate_truth(T: TruthData, sc: Scenario) -> tuple:
    """全体の受診率・Δ(0)・（設定1なら）IC が目標になるよう、ずれの項を含めた真の確率で解く"""
    s = sc.setting
    free_k = s.target_ic is not None

    def unpack(v):
        return (v[0], v[1], v[2] if free_k else 0.0)

    def eqs(v):
        params = unpack(v)
        tv = true_values(T, sc, params)
        out = [true_rate(T, sc, params) - s.target_rate, tv["delta"][T.ace_labels[0]] - s.target_delta0]
        if free_k:
            out.append(tv["ic"] - s.target_ic)
        return out

    start = [np.log(s.target_rate / (1 - s.target_rate)), -0.2] + ([-0.3] if free_k else [])
    sol, info, ier, msg = fsolve(eqs, start, xtol=1e-12, full_output=True)
    if ier != 1 or max(abs(x) for x in eqs(sol)) > 1e-9:
        raise RuntimeError(f"{sc.label}: 係数を解けませんでした（{msg}）")
    return unpack(sol)


# ---------------------------------------------------------------------------
# 推定の診断の動作確認（タスク2）
# ---------------------------------------------------------------------------

def _estimate_capture(d: pd.DataFrame, spec):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", EstimationWarning)
        res = estimate(d, spec)
    return res, [str(c.message) for c in caught if issubclass(c.category, EstimationWarning)]


def check_diagnostics(df, spec, prep0, rng) -> list[str]:
    """通常の模擬データで警告が出ないこと、わざと分離させたデータで警告が出ることを確かめる"""
    beta = calibrate(prep0, SETTINGS[0])
    p_true = expit(prep0.design() @ beta)
    d = simulate_y(df, prep0, p_true, rng)
    dom = d[MAIN_ANALYSIS_FLAG].astype(bool)
    cases = [("通常の模擬アウトカム（設定1、ずれなし）", d)]

    d2 = d.copy()
    m2 = dom & (d2["_IMPRACE"] == 4)
    d2.loc[m2, SIM_OUTCOME] = 1.0
    cases.append((f"人種「先住民」（`_IMPRACE` = 4、{int(m2.sum())}人）の全員をアウトカム1", d2))

    d3 = d.copy()
    m3 = dom & (d3["ace_group"] == T_LAST_ACE) & (d3[EXPOSURE] == 1)
    d3.loc[m3, SIM_OUTCOME] = 1.0
    cases.append((f"ACE {T_LAST_ACE} × うつ病歴あり（{int(m3.sum())}人）の全員をアウトカム1", d3))

    lines = ["## 推定の診断の動作確認（タスク2）", "",
             "`estimation.estimate` が毎回計算する診断（収束・分離の兆候・各群の人数・調整変数の水準の人数）。"
             "模擬アウトカムだけで確かめ、本物のアウトカムでは実行していない。", ""]
    for name, dd in cases:
        res, msgs = _estimate_capture(dd, spec)
        lines += [f"### {name}", "", *res.diagnostics.report(),
                  f"- 出た警告（EstimationWarning）: {len(msgs)}件。IC の推定値 {res.ic:.5f}", ""]
    return lines


T_LAST_ACE = "4以上"


# ---------------------------------------------------------------------------
# 点検
# ---------------------------------------------------------------------------

def run() -> list[str]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_without_outcomes()
    spec = main_spec(SIM_OUTCOME)            # 新しいモデル（主解析。うつ病歴 × 年齢区分 を含む）
    spec_sa8 = sa8_spec(SIM_OUTCOME)         # 感度分析8
    spec_old = replace(spec, exposure_by=[])  # 参考: ステップ5aの元のモデル
    design = make_design(df)
    prep0 = prepare(df, spec)
    T = build_truth_data(df)
    assert T.index.equals(prep0.index)

    seeds = np.random.SeedSequence(RANDOM_SEED).spawn(8)
    state_dev = np.random.default_rng(RANDOM_SEED).normal(0.0, STATE_SD, T.n_state)
    states = sorted(df["_STATE"].dropna().unique())

    lines_head = [
        "# モデルの形がずれた模擬データでの点検（ステップ5a、追加指示で新しいモデルでやり直し）",
        "",
        "`python -m src.robustness_check` で生成。本物のアウトカムは読み込んでいない。",
        f"部分集団（`{MAIN_ANALYSIS_FLAG}`） {len(T.w):,}人、デザインは {len(df):,}人で指定。"
        f"各仕組みで模擬アウトカムを {N_REPS}回作り直し、新しいモデル（`main_spec`: うつ病歴 × ACE群 + "
        "うつ病歴 × 年齢区分 + 調整変数）と感度分析8のモデル（`sa8_spec`: さらに うつ病歴 × ACE群 × 年齢3区分）で推定。"
        "参考に元のモデル（ステップ5a）の点推定も出す。"
        f"信頼区間は線形化の {CI_LEVEL:.1%}（z = {Z:.4f}）。",
        "本当の値は推定と別の経路（元のデータの列から真のロジットを直接組み立てる）で計算した。",
        "",
    ]
    body = []

    # 2つの経路の照合（ずれなし）
    body += ["## 本当の値の2つの経路の照合（ずれなし）", "",
             "ステップ4bの経路（`simulation_check.calibrate` + `estimation.standardize`）と、"
             "この点検の経路（`calibrate_truth` + `true_values`）で、係数と本当の値を比べた。", "",
             "| 設定 | 係数の差の最大 | Δ(a)・IC の差の最大 | 本当の IC |", "|---|---|---|---|"]
    for s in SETTINGS:
        sc0 = Scenario(s, "なし")
        params = calibrate_truth(T, sc0)
        tv = true_values(T, sc0, params)
        beta4b = calibrate(prep0, s)
        names = prep0.column_names
        r4b = standardize(prep0, beta4b)
        k4b = beta4b[names.index(f"{EXPOSURE}:ace_group[{T_LAST_ACE}]")]
        coef_diff = max(abs(params[0] - beta4b[names.index("Intercept")]),
                        abs(params[1] - beta4b[names.index(EXPOSURE)]), abs(params[2] - k4b))
        val_diff = max([abs(tv["delta"][lv] - r4b.delta[lv]) for lv in T.ace_labels] + [abs(tv["ic"] - r4b.ic)])
        body.append(f"| {s.name} | {coef_diff:.1e} | {val_diff:.1e} | {tv['ic']:.5f} |")
    body.append("")

    scenarios = [Scenario(s, m, state_dev if m == "B" else None) for s in SETTINGS for m in ("A", "B", "C")]
    summary = []
    t_all = time.time()
    for i, sc in enumerate(scenarios):
        t0 = time.time()
        params = calibrate_truth(T, sc)
        tv = true_values(T, sc, params)
        rate = true_rate(T, sc, params)
        p_true = expit(linpred(T, sc, params, T.dep, T.ace))
        rng = np.random.default_rng(seeds[i])

        recs, diag_msgs = [], None
        for r in range(N_REPS):
            d_sim = simulate_y(df, prep0, p_true, rng)
            prep = prepare(d_sim, spec)
            est = estimate_prepared(prep)
            lin = linearization_se(d_sim, spec, design, prep)
            lin8 = linearization_se(d_sim, spec_sa8, design)
            ic_old = estimate_prepared(prepare(d_sim, spec_old)).ic
            if r == 0:
                _, diag_msgs = _estimate_capture(d_sim, spec)
            recs.append({"rep": r, "ic": est.ic, "se_lin": lin.se_ic,
                         **{f"delta_{lv}": est.delta[lv] for lv in est.levels},
                         **{f"se_lin_{lv}": lin.se_delta[lv] for lv in est.levels},
                         "ic_sa8": lin8.estimate_ic, "se_lin_sa8": lin8.se_ic, "ic_old": ic_old})
        reps = pd.DataFrame(recs)
        tag = f"{sc.setting.target_rate}_{sc.mechanism}"
        reps.to_csv(OUT_DIR / f"robustness_{tag}.csv", index=False)

        mean_ic, sd_ic = reps["ic"].mean(), reps["ic"].std(ddof=1)
        mcse = sd_ic / np.sqrt(N_REPS)
        bias = mean_ic - tv["ic"]
        cover = ((reps["ic"] - Z * reps["se_lin"] <= tv["ic"]) & (tv["ic"] <= reps["ic"] + Z * reps["se_lin"])).mean()
        cover_d = {lv: ((reps[f"delta_{lv}"] - Z * reps[f"se_lin_{lv}"] <= tv["delta"][lv])
                        & (tv["delta"][lv] <= reps[f"delta_{lv}"] + Z * reps[f"se_lin_{lv}"])).mean()
                   for lv in T.ace_labels}
        bias_d = {lv: reps[f"delta_{lv}"].mean() - tv["delta"][lv] for lv in T.ace_labels}
        bias8 = reps["ic_sa8"].mean() - tv["ic"]
        mcse8 = reps["ic_sa8"].std(ddof=1) / np.sqrt(N_REPS)
        cover8 = ((reps["ic_sa8"] - Z * reps["se_lin_sa8"] <= tv["ic"])
                  & (tv["ic"] <= reps["ic_sa8"] + Z * reps["se_lin_sa8"])).mean()
        bias_old = reps["ic_old"].mean() - tv["ic"]

        # ずれの項の値
        if sc.mechanism == "A":
            dev_desc = (f"うつ病歴 × {GAMMA_AGE} × (年齢区分の番号 / {T.n_age - 1})。"
                        f"うつ病歴の効果（ロジット）は 18-24歳で +0、80歳以上で +{GAMMA_AGE}")
        elif sc.mechanism == "B":
            dev_desc = ("うつ病歴 × 州ごとの値（N(0, 0.2²) からシード42で1回だけ引いた値）: "
                        + "、".join(f"{int(s)}: {v:+.3f}" for s, v in zip(states, state_dev))
                        + f"（平均 {state_dev.mean():+.3f}、標準偏差 {state_dev.std(ddof=1):.3f}）")
        elif sc.setting.target_ic is not None:
            dev_desc = ("ACEによる修飾 = k × 形[ACE] × 2(1 − 年齢区分の番号/12)。"
                        "修飾の大きさは 18-24歳で2倍、80歳以上で0。"
                        "うつ病歴 × ACE群 × 年齢区分 の項（モデルにない部分）は k × 形[ACE] × (1 − 2 × 番号/12)")
        else:
            dev_desc = (f"交互作用の主たる項は0。年齢による修飾の項 = {C_FIXED_SETTING2} × 形[ACE] × (1 − 2 × 番号/12)"
                        f"（18-24歳で {C_FIXED_SETTING2} × 形、80歳以上で {-C_FIXED_SETTING2:+} × 形）")
        flag_bias = abs(bias) >= BIAS_RULE
        flag_cover = cover < COVER_FLAG
        body += [
            f"## {sc.setting.name} × 仕組み{sc.mechanism}",
            "",
            f"- ずれの項: {dev_desc}。形[ACE] = {INT_SHAPE}",
            f"- 解き直した係数: 切片 {params[0]:.4f}、うつ病歴 {params[1]:.4f}、"
            f"交互作用の大きさ k（ACE 4以上の係数） {params[2]:.4f}",
            f"- 全体の受診率（真の確率）: {rate:.4f}",
            "",
            "| ACE群 | 本当の Δ(a) | 200回の平均 − 本当 | 被覆率 | 受診率(うつ病歴=1) | 受診率(うつ病歴=0) |",
            "|---|---|---|---|---|---|",
            *[f"| {lv} | {tv['delta'][lv]:.5f} | {bias_d[lv]:+.5f} | {cover_d[lv]:.1%} | "
              f"{tv['mean1'][lv]:.4f} | {tv['mean0'][lv]:.4f} |" for lv in T.ace_labels],
            "",
            f"- 本当の IC: **{tv['ic']:.5f}**。{N_REPS}回の平均 {mean_ic:.5f}（標準偏差 {sd_ic:.5f}）",
            f"- ずれ（平均 − 本当）: **{bias:+.5f}**、偶然のばらつき（標準偏差/√{N_REPS}）{mcse:.5f} → "
            + (f"**1ポイント以上**" if flag_bias else "1ポイント未満"),
            f"- 線形化の {CI_LEVEL:.1%} 信頼区間の被覆率（IC）: "
            + (f"**⚠ {cover:.1%}**" if flag_cover else f"{cover:.1%}")
            + f"（{int(round(cover * N_REPS))}/{N_REPS}回）。線形化の標準誤差の平均 {reps['se_lin'].mean():.5f}",
            f"- 感度分析8のモデル: 平均 {reps['ic_sa8'].mean():.5f}、ずれ **{bias8:+.5f}**（偶然のばらつき {mcse8:.5f}）、"
            f"被覆率 " + (f"**⚠ {cover8:.1%}**" if cover8 < COVER_FLAG else f"{cover8:.1%}")
            + f"、線形化の標準誤差の平均 {reps['se_lin_sa8'].mean():.5f}",
            f"- 参考: 元のモデル（うつ病歴 × 年齢区分 なし）のずれ {bias_old:+.5f}（点推定のみ）",
            f"- 推定の診断（新しいモデル、1回目の模擬アウトカム）: 警告 {len(diag_msgs)}件"
            + ("" if not diag_msgs else "（" + "／".join(diag_msgs) + "）"),
        ]
        if sc.mechanism == "C":
            share, ic_k = [], []
            rows = ["", "年齢区分ごとの本当の IC（その年齢区分の人だけを基準集団にして6-2の式で計算）:", "",
                    "| 年齢区分 | 重みの割合 | 本当の IC |", "|---|---|---|"]
            for k, lab in enumerate(T.age_labels):
                m = T.age == k
                v = true_values(T, sc, params, m)["ic"]
                share.append(T.w[m].sum() / T.w.sum())
                ic_k.append(v)
                rows.append(f"| {lab} | {share[-1]:.3f} | {v:.5f} |")
            avg = float(np.dot(share, ic_k))
            rows += ["", f"- 年齢区分ごとの IC の重み付き平均 {avg:.5f}、全体の本当の IC {tv['ic']:.5f}"
                         f"（差 {avg - tv['ic']:.1e}）。標準化した IC は年齢区分ごとの IC の、基準集団の年齢構成による平均",
                     f"- 18-24歳 {ic_k[0]:.5f}、80歳以上 {ic_k[-1]:.5f}"]
            body += rows
        body += [f"- 所要時間: {time.time() - t0:.0f}秒", ""]
        summary.append({"仕組み": sc.label, "本当のIC": tv["ic"], "ずれ": bias,
                        "偶然のばらつき": mcse, "被覆率": cover,
                        "1ポイント以上": "はい" if flag_bias else "いいえ",
                        "感度分析8のずれ": bias8, "感度分析8の被覆率": cover8, "元のモデルのずれ": bias_old})
        print(f"{sc.label}: ずれ {bias:+.5f}、被覆率 {cover:.1%}、感度分析8 {bias8:+.5f}・{cover8:.1%}、"
              f"元 {bias_old:+.5f}（{time.time() - t0:.0f}秒）")

    st = pd.DataFrame(summary)
    flagged = st[st["1ポイント以上"] == "はい"]["仕組み"].tolist()
    verdict = [
        "## 判断の規則に当てはめた結果（設計シート9-5、新しいモデル）",
        "",
        ("新しいモデルで平均のずれが1ポイント以上だった仕組み: **" + "、".join(flagged) + "**" if flagged
         else f"**新しいモデルでは、6通りすべてで平均のずれが1ポイント未満だった。**（最大 {st['ずれ'].abs().max():.5f}）"),
        "",
        "「ずれ」「被覆率」は新しいモデル（主解析）。感度分析8は報告のみ、元のモデルは参考（点推定のみ）。"
        "",
        *_md(st),
        "",
    ]
    low = st[st["被覆率"] < COVER_FLAG]["仕組み"].tolist()
    if low:
        verdict += [f"- **被覆率が {COVER_FLAG:.0%} を下回った仕組み: {'、'.join(low)}**", ""]
    body += check_diagnostics(df, spec, prep0, np.random.default_rng(seeds[-1]))
    body.append(f"6通りの点検の所要時間: {(time.time() - t_all) / 60:.1f}分")
    return lines_head + verdict + body


def main() -> None:
    lines = run()
    (OUT_DIR / "robustness_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"結果: {OUT_DIR / 'robustness_report.md'}")


if __name__ == "__main__":
    main()
