"""
追加解析の検証（本物のアウトカムを使う前。docs/addendum_plan_diagnosis.md 4節）

本物のデータの構造（調整変数・うつ病の診断歴・現在の症状・ACE群・重み・層・PSU）はそのまま使い、
アウトカムだけを模擬の値に置き換える。**本物のアウトカム（CHECKUP1・FLUSHOT7）は読み込まない**。

確かめること:
  1. 共通の部品（src/gformula.py）が、主解析の線形化（variance.linearization_se）と同じ標準誤差を出すか
  2. 追加解析1（src/diagnosis_layers.py）
     2a. 期待値のデータ（模擬アウトカムの代わりに真の確率を入れる）で、推定量が真の値と一致するか
     2b. 模擬アウトカムを200回作り直して、偏りと97.5%区間の被覆率
     2c. 1回の模擬データで、線形化と Rao-Wu ブートストラップ（B = 500）の標準誤差の比
  3. 追加解析2（src/bias_analysis.py）
     3a. 調整変数のない人工の集団で、補正の式が真の値を正確に取り戻すか（仕組みA・Bの両方）
     3b. 本物の調整変数を使った模擬の集団（期待値で作る）で、補正の近似の誤差
         （主解析の Δ(a) と、標準化した診断歴の割合 p̃(a) を使う近似による）

実行: python -m src.addendum_check   結果: outputs/simulation/addendum_check.md
"""
import time

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit
from scipy.stats import norm

from src.config import (
    PROJECT_ROOT, RANDOM_SEED, MAIN_ANALYSIS_FLAG, EXPOSURE, LAYER_ANALYSIS_FLAG, WEIGHT_FINAL,
)
from src.estimation import prepare, main_spec, fit_logistic_detail, fit_logistic
from src.gformula import mean_influence, design_se, standardized_means
from src.variance import make_design, linearization_se
from src.simulation_check import load_without_outcomes, SIM_OUTCOME, adjustment_beta, BETA_ACE
from src import diagnosis_layers as dl
from src import bias_analysis as ba

OUT_DIR = PROJECT_ROOT / "outputs" / "simulation"
N_REPS = 200
B_BOOT = 500
Z = float(norm.ppf(1 - 0.025 / 2))
TARGET_RATES = {"設定1（CHECKUP1 に似せる）": 0.84, "設定2（FLUSHOT7 に似せる）": 0.46}

# 追加解析1の真のモデルの係数（任意に決めた値。調整変数は simulation_check と同じ）
LAYER_TRUE = {
    "dx": 0.40, "sym": -0.30, "dx:sym": 0.10,
    "dx:ace": [-0.05, -0.10, -0.20], "sym:ace": [0.0, -0.10, -0.20], "dx:sym:ace": [0.0, 0.10, 0.10],
    "dx:age_step": 0.01, "sym:age_step": -0.01,
}
# 追加解析2の模擬の集団（任意に決めた値）
STATE_LOGIT = [-0.20, -0.30, -0.40, -0.60]   # うつ病の状態そのものによる差（ロジット、ACE 0 / 1 / 2-3 / 4以上）
SE_A = 0.80                                  # 仕組みA: 診断される割合
GAMMA_A = 0.60                               # 仕組みA: 診断による上乗せ（ロジット）
SE_B = (0.85, 0.55)                          # 仕組みB: 受診した人・しなかった人が診断される割合
PI_CAP = 0.97                                # 真の有病割合の上限（p̂/Se が1を超える人を抑える）
TOL_APPROX = 0.01                            # 近似の誤差の目安（1ポイント）


# ---------------------------------------------------------------------------
# 1. 共通の部品と主解析の線形化の一致
# ---------------------------------------------------------------------------

def simulate_main(df, design, rng):
    """主解析のモデルの形の模擬アウトカム（simulation_check の設定1の係数の形、交互作用は任意の値）"""
    spec = main_spec(SIM_OUTCOME)
    prep = prepare(df, spec)
    names = prep.column_names
    beta = np.zeros(len(names))
    for n, v in adjustment_beta(names).items():
        beta[names.index(n)] = v
    for j, lv in enumerate(prep.modifier_levels["ace_group"][1:], start=1):
        beta[names.index(f"ace_group[{lv}]")] = BETA_ACE[j]
        beta[names.index(f"{EXPOSURE}:ace_group[{lv}]")] = -0.1 * j
    beta[names.index(EXPOSURE)] = -0.2
    beta[0] = 1.2
    p = expit(prep.design() @ beta)
    y = np.zeros(len(df))
    y[df.index.get_indexer(prep.index)] = rng.random(len(p)) < p
    out = df.copy()
    out[SIM_OUTCOME] = y
    return out, spec


def check_gformula(df, design, rng) -> list[str]:
    dfs, spec = simulate_main(df, design, rng)
    lin = linearization_se(dfs, spec, design=design)
    prep = prepare(dfs, spec)
    X, y, w = prep.design(), prep.y, prep.w
    beta = fit_logistic(X, y, w)
    J = len(prep.modifier_levels["ace_group"])
    X_cf = {(e, j): prep.design(e, {"ace_group": j}) for j in range(J) for e in (1, 0)}
    means, z = mean_influence(X, y, w, beta, X_cf)
    Zd = np.column_stack([z[(1, j)] - z[(0, j)] for j in range(J)])
    Zd = np.column_stack([Zd, Zd[:, -1] - Zd[:, 0]])
    se = design_se(Zd, prep.index, design)
    ref = np.array(list(lin.se_delta.values()) + [lin.se_ic])
    est = np.array([means[(1, j)] - means[(0, j)] for j in range(J)])
    ref_est = np.array(list(lin.estimate_delta.values()))
    d_se, d_est = float(np.max(np.abs(se - ref))), float(np.max(np.abs(est - ref_est)))
    ok = d_se < 1e-10 and d_est < 1e-10
    return ["## 1. 共通の部品と主解析の線形化の一致", "",
            f"主解析のモデルの形の模擬アウトカムで、`gformula` の結果と `variance.linearization_se` を比べた。",
            f"- Δ(a) の差の最大: {d_est:.2e}、標準誤差（Δ(a) と IC）の差の最大: {d_se:.2e}",
            f"- 判定: {'一致（1e-10 未満）' if ok else '**一致しない**'}", ""], ok


# ---------------------------------------------------------------------------
# 2. 追加解析1
# ---------------------------------------------------------------------------

def layer_true_beta(lp, rate: float) -> np.ndarray:
    names = lp.column_names
    beta = np.zeros(len(names))
    for n, v in adjustment_beta(names).items():
        beta[names.index(n)] = v
    T = LAYER_TRUE
    beta[names.index(EXPOSURE)] = T["dx"]
    beta[names.index("exposure_sa4")] = T["sym"]
    beta[names.index(f"{EXPOSURE}:exposure_sa4")] = T["dx:sym"]
    lv = [str(x) for x in lp.ace_levels[1:]]
    for j, l in enumerate(lv):
        beta[names.index(f"ace_group[{l}]")] = BETA_ACE[j + 1]
        beta[names.index(f"{EXPOSURE}:ace_group[{l}]")] = T["dx:ace"][j]
        beta[names.index(f"exposure_sa4:ace_group[{l}]")] = T["sym:ace"][j]
        beta[names.index(f"{EXPOSURE}:exposure_sa4:ace_group[{l}]")] = T["dx:sym:ace"][j]
    dx_age = [n for n in names if n.startswith(f"{EXPOSURE}:age_group[")]
    sym_age = [n for n in names if n.startswith("exposure_sa4:age_group[")]
    for i, n in enumerate(dx_age, start=1):
        beta[names.index(n)] = T["dx:age_step"] * i
    for i, n in enumerate(sym_age, start=1):
        beta[names.index(n)] = T["sym:age_step"] * i
    X, w = lp.design(), lp.w

    def gap(b0):
        bb = beta.copy()
        bb[0] = b0
        return w @ expit(X @ bb) / w.sum() - rate

    beta[0] = brentq(gap, -10, 10)
    return beta


def check_layers(df, design, rng) -> tuple[list[str], bool]:
    lines = ["## 2. 追加解析1（診断歴 × 現在の症状）", "",
             f"真のモデルは推定のモデルと同じ形（係数 {LAYER_TRUE}、調整変数は `simulation_check` と同じ）。",
             f"切片は、全体の受診率が設定の値になるように決めた。模擬アウトカムは {N_REPS}回作り直した。", ""]
    ok_all = True
    dfs = df.copy()
    dfs[SIM_OUTCOME] = 0.0
    dl.add_layer_flag(dfs)
    lp = dl.prepare_layers(dfs, SIM_OUTCOME)
    X, w = lp.design(), lp.w
    keys = dl.mean_keys(lp)
    names, C = dl.estimand_matrix(lp)
    names = names + [(dl.SYMPOP[0], dl.ALL)]
    show = [n for n in names if n[0] in dl.PRIMARY + (dl.SYMPOP[0],)]
    for sname, rate in TARGET_RATES.items():
        beta_t = layer_true_beta(lp, rate)
        p_t = expit(X @ beta_t)
        truth = dl._point_only(lp, beta_t, w, C, keys)        # 真の係数での推定量（症状のある人の構成の比較を含む）
        # 2a. 期待値のデータ（y = 真の確率）
        b_exp = fit_logistic(X, p_t, w)
        d_exp = float(np.max(np.abs(dl._point_only(lp, b_exp, w, C, keys) - truth)))
        # 2b. 模擬アウトカムを作り直す
        t0 = time.time()
        est, cov = [], []
        for _ in range(N_REPS):
            y = (rng.random(len(p_t)) < p_t).astype(float)
            b = fit_logistic(X, y, w)
            _, e, Zi = dl._point_and_influence(lp, b, y)
            s = design_se(Zi, lp.index, design)
            est.append(e)
            cov.append(np.abs(e - truth) <= Z * s)
        est, cov = np.array(est), np.array(cov)
        secs = time.time() - t0
        # 2c. 1回の模擬データで線形化とブートストラップ
        y = (rng.random(len(p_t)) < p_t).astype(float)
        dfy = dfs.copy()
        dfy.loc[lp.index, SIM_OUTCOME] = y
        res = dl.estimate_layers(dfy, SIM_OUTCOME, design, B=B_BOOT, seed=RANDOM_SEED)
        ratio = (res.se_boot / res.se_lin)
        rows = []
        for n in show:
            i = names.index(n)
            cname = {**{c[0]: c[1] for c in dl.CONTRASTS}, dl.SYMPOP[0]: dl.SYMPOP[1]}[n[0]]
            rows.append({"推定量": f"{cname} / ACE {n[1]}",
                         "真の値": f"{100 * truth[i]:.2f}",
                         "平均の偏り": f"{100 * (est[:, i].mean() - truth[i]):+.3f}",
                         "推定値のSD": f"{100 * est[:, i].std(ddof=1):.3f}",
                         "被覆率": f"{100 * cov[:, i].mean():.1f}%",
                         "比（ブートストラップ/線形化）": f"{ratio[n]:.3f}"})
        tab = pd.DataFrame(rows)
        max_bias = float(np.max(np.abs(est.mean(axis=0) - truth)))
        mc = float(np.max(est.std(axis=0, ddof=1) / np.sqrt(N_REPS)))
        cov_min, cov_max = float(cov.mean(axis=0).min()), float(cov.mean(axis=0).max())
        r_min, r_max = float(ratio.min()), float(ratio.max())
        ok = (d_exp < 1e-6 and max_bias < max(0.005, 3 * mc) and 0.94 <= cov_min and cov_max <= 1.0
              and 0.9 <= r_min and r_max <= 1.1)
        ok_all &= ok
        lines += [f"### {sname}", "",
                  f"- 2a. 期待値のデータでの推定量と真の値の差の最大: {d_exp:.2e}",
                  f"- 2b. 全推定量（{len(names)}個）の平均の偏りの最大: {100 * max_bias:.3f}ポイント"
                  f"（モンテカルロ誤差の最大 {100 * mc:.3f}）、被覆率 {100 * cov_min:.1f}〜{100 * cov_max:.1f}%"
                  f"（{N_REPS}回、{secs:.0f}秒）",
                  f"- 2c. 標準誤差の比（ブートストラップ B = {B_BOOT} / 線形化）: {r_min:.3f}〜{r_max:.3f}",
                  f"- 推定の診断の警告: {len(res.diagnostics.warnings)}件",
                  f"- 判定: {'目安を満たす' if ok else '**目安を満たさない**'}", "",
                  "主に見る推定量:", ""] + _md(tab) + [""]
    lines += ["目安: 2a は 1e-6 未満、2b の偏りは 0.5ポイントかモンテカルロ誤差の3倍の大きいほうより小さく、"
              "被覆率は 94% 以上、2c の比は 0.9〜1.1。", ""]
    return lines, ok_all


# ---------------------------------------------------------------------------
# 3. 追加解析2
# ---------------------------------------------------------------------------

def check_formula_exact() -> tuple[list[str], bool]:
    """調整変数のない集団で、補正の式が真の値を正確に取り戻すか"""
    rows, ok = [], True
    # 仕組みA: 診断が受診を k だけ上乗せする（診断される人は受診と無関係に選ばれる）
    for r0, ru, k, pi, se in [(0.70, 0.60, 0.15, 0.20, 0.8), (0.46, 0.38, 0.10, 0.45, 0.7)]:
        rd = ru + k
        p = pi * se
        mu1, mu0 = rd, ((1 - pi) * r0 + pi * (1 - se) * ru) / (1 - p)
        c = ba.correct(mu1 - mu0, p, se, k)
        t_state, t_nodx = se * rd + (1 - se) * ru - r0, ru - r0
        err = max(abs(c["state"] - t_state), abs(c["nodx"] - t_nodx))
        ok &= err < 1e-12
        rows.append({"仕組み": "A（診断 → 受診）", "観測された差": f"{100 * (mu1 - mu0):+.2f}",
                     "真の状態の差": f"{100 * t_state:+.2f}", "補正（読み方1）": f"{100 * float(c['state']):+.2f}",
                     "上乗せなしの差": f"{100 * t_nodx:+.2f}", "補正（読み方2）": f"{100 * float(c['nodx']):+.2f}",
                     "誤差": f"{err:.1e}"})
    # 仕組みB: 受診する人ほど診断される
    for r0, q, se1, se0, pi in [(0.70, 0.60, 0.70, 0.35, 0.20), (0.46, 0.40, 0.9, 0.6, 0.45)]:
        se = q * se1 + (1 - q) * se0
        p = pi * se
        mu1 = q * se1 / se
        ru = q * (1 - se1) / (1 - se)
        k = mu1 - ru
        mu0 = ((1 - pi) * r0 + pi * (1 - se) * ru) / (1 - p)
        c = ba.correct(mu1 - mu0, p, se, k)
        t_state = q - r0
        err = abs(c["state"] - t_state)
        ok &= err < 1e-12
        rows.append({"仕組み": "B（受診 → 診断）", "観測された差": f"{100 * (mu1 - mu0):+.2f}",
                     "真の状態の差": f"{100 * t_state:+.2f}", "補正（読み方1）": f"{100 * float(c['state']):+.2f}",
                     "上乗せなしの差": "—", "補正（読み方2）": "—", "誤差": f"{err:.1e}"})
    lines = ["## 3a. 補正の式（調整変数のない集団）", "",
             "人工の集団の受診率と割合から観測される値を作り、補正の式で真の値を取り戻せるかを確かめた。", ""]
    lines += _md(pd.DataFrame(rows)) + ["", f"- 判定: {'一致（1e-12 未満）' if ok else '**一致しない**'}", ""]
    return lines, ok


def _expanded_population(df, prep, rate, mechanism):
    """本物の調整変数で、真の状態・診断・受診の期待値の集団を作る（1人を6行に分け、重みに確率を掛ける）

    返り値: 展開したデータ、真の値（ACE 群ごとの Δ_state・Δ_nodx）、群ごとの Se・k（標準化の世界での値）
    """
    t = "ace_group"
    J = len(prep.modifier_levels[t])
    codes, w = prep.modifier_codes[t], prep.w
    names = prep.column_names
    adj_names = names[len(names) - prep.adjust_matrix.shape[1]:]
    b_adj = np.zeros(len(adj_names))
    for n, v in adjustment_beta(adj_names).items():
        b_adj[adj_names.index(n)] = v
    lin_adj = prep.adjust_matrix @ b_adj
    # 本物の診断歴から、ACE 群と調整変数ごとの診断歴の割合 p̂ を作る（アウトカムではない）
    Xd = ba.dx_design(prep)
    bd = fit_logistic(Xd, prep.exposure, w)
    p_hat = {j: expit(ba.dx_design(prep, j) @ bd) for j in range(J)}
    p_obs = expit(Xd @ bd)

    def eta(c, b0):
        return b0 + lin_adj + np.asarray(BETA_ACE)[c]

    b0 = brentq(lambda b: w @ expit(eta(codes, b)) / w.sum() - rate, -10, 10)

    def parts(c, ph):
        """ACE の番号 c（配列）での、真の状態ごとの受診確率と診断の確率"""
        e = eta(c, b0)
        r0 = expit(e)
        q = expit(e + np.asarray(STATE_LOGIT)[c])
        if mechanism == "A":
            qd = expit(e + np.asarray(STATE_LOGIT)[c] + GAMMA_A)
            se = np.full(len(e), SE_A)
            y_d1, y_d0 = qd, q                       # 診断あり・なしのうつ病の人の受診確率
            q_all = se * qd + (1 - se) * q           # うつ病の人全体
        else:
            se = q * SE_B[0] + (1 - q) * SE_B[1]
            y_d1 = q * SE_B[0] / se
            y_d0 = q * (1 - SE_B[0]) / (1 - se)
            q_all = q
        pi = np.minimum(ph / se, PI_CAP)
        return r0, q, q_all, se, pi, y_d1, y_d0

    # 真の値（全員の ACE を a に書き換えて標準化）と、その世界での Se・k
    truth_state, truth_nodx, se_a, k_a = [], [], [], []
    W = w.sum()
    for j in range(J):
        c = np.full(len(w), j)
        r0, q, q_all, se, pi, y1, y0 = parts(c, p_hat[j])
        truth_state.append(w @ (q_all - r0) / W)
        truth_nodx.append(w @ (q - r0) / W)
        se_a.append((w * pi) @ se / (w * pi).sum())
        k_a.append((w * pi) @ (y1 - y0) / (w * pi).sum())
    # 観測される集団（本人の ACE のまま）
    r0, q, q_all, se, pi, y1, y0 = parts(codes, p_obs)
    base = prep.index
    blocks = []
    for d_star, d_obs, prob, ry in [(0, 0, 1 - pi, r0), (1, 0, pi * (1 - se), y0), (1, 1, pi * se, y1)]:
        for y in (1, 0):
            b = df.loc[base].copy()
            b[SIM_OUTCOME] = float(y)
            b[EXPOSURE] = float(d_obs)
            b[WEIGHT_FINAL] = w * prob * (ry if y == 1 else 1 - ry)
            blocks.append(b)
    ex = pd.concat(blocks, ignore_index=True)
    ex[MAIN_ANALYSIS_FLAG] = True
    return ex, np.array(truth_state), np.array(truth_nodx), np.array(se_a), np.array(k_a)


# 3b の設定: 仕組みA は診断による上乗せ（ロジット）、仕組みB は受診した人・しなかった人が診断される割合
APPROX_SCENARIOS = [("A", {"gamma": g}) for g in (0.3, 0.6, 1.0)] + \
                   [("B", {"se_b": sb}) for sb in ((0.75, 0.65), (0.80, 0.60), (0.85, 0.55))]


def check_approximation(df) -> tuple[list[str], bool]:
    global GAMMA_A, SE_B
    saved = (GAMMA_A, SE_B)
    try:
        return _check_approximation(df)
    finally:
        GAMMA_A, SE_B = saved


def _check_approximation(df) -> tuple[list[str], bool]:
    global GAMMA_A, SE_B
    dfs = df.copy()
    dfs[SIM_OUTCOME] = 0.0
    prep = prepare(dfs, main_spec(SIM_OUTCOME))
    levels = [str(l) for l in prep.modifier_levels["ace_group"]]
    lines = ["## 3b. 補正の近似の誤差（本物の調整変数を使った模擬の集団）", "",
             "主解析の対象の調整変数・ACE 群・重みを使い、真の状態（生涯のうつ病）・診断・受診の期待値の集団を作った"
             "（標本のばらつきはない）。真の有病割合は、本物の診断歴の割合（ACE 群と調整変数で変わる）を Se で割って作る"
             f"（上限 {PI_CAP}）。うつ病の状態そのものによる差（ロジット、ACE 0 / 1 / 2-3 / 4以上）: {STATE_LOGIT}。",
             f"- 仕組みA: うつ病の人の {SE_A:.0%} が受診と無関係に診断され、診断が受診をロジットで γ 上乗せする（Se は一定、k は層で変わる）",
             "- 仕組みB: うつ病の人のうち、受診した人としなかった人で診断される割合が違う（Se も k も層で変わる）",
             "観測される集団に主解析のモデルを当てはめ、Δ(a) と標準化した診断歴の割合 p̃(a) から補正した値を、真の値と比べた。"
             "補正に使う Se・k は、真の集団で ACE 群ごとに計算した値（正しい平均の仮定を与えたときの近似の誤差を見るため）。",
             "", f"当初の目安: 補正した Δ(a) と IC の誤差がすべて {100 * TOL_APPROX:.0f}ポイント未満。", ""]
    rows, errs_all = [], []
    for sname, rate in TARGET_RATES.items():
        for mech, par in APPROX_SCENARIOS:
            GAMMA_A = par.get("gamma", GAMMA_A)
            SE_B = par.get("se_b", SE_B)
            ex, t_state, t_nodx, se_a, k_a = _expanded_population(dfs, prep, rate, mech)
            inp = ba.estimate_inputs(ex, SIM_OUTCOME)
            c = ba.correct(inp.delta, inp.p, se_a, k_a)
            e = c["state"] - t_state
            e_ic = e[-1] - e[0]
            raw = inp.delta - t_state
            errs = list(e) + [e_ic]
            row = {"設定": sname[:3], "仕組み": mech,
                   "条件": f"γ = {par['gamma']}" if mech == "A" else f"診断される割合 {par['se_b'][0]:.2f} / {par['se_b'][1]:.2f}",
                   "Se（ACE 0 / 4以上）": f"{se_a[0]:.2f} / {se_a[-1]:.2f}",
                   "k（ACE 0 / 4以上）": f"{100 * k_a[0]:.1f} / {100 * k_a[-1]:.1f}",
                   "補正しないときの誤差（ACE 0 / 4以上 / IC）": f"{100 * raw[0]:+.1f} / {100 * raw[-1]:+.1f} / {100 * (raw[-1] - raw[0]):+.1f}",
                   "補正の誤差・読み方1（ACE 0 / 4以上 / IC）": f"{100 * e[0]:+.2f} / {100 * e[-1]:+.2f} / {100 * e_ic:+.2f}"}
            if mech == "A":
                e2 = c["nodx"] - t_nodx
                errs += list(e2) + [e2[-1] - e2[0]]
                row["補正の誤差・読み方2（同）"] = f"{100 * e2[0]:+.2f} / {100 * e2[-1]:+.2f} / {100 * (e2[-1] - e2[0]):+.2f}"
            else:
                row["補正の誤差・読み方2（同）"] = "—"
            errs_all += errs
            rows.append(row)
    errs_all = np.array(errs_all)
    ok = bool(np.max(np.abs(errs_all)) < TOL_APPROX)
    lines += _md(pd.DataFrame(rows)) + [
        "",
        f"- 誤差の範囲: {100 * errs_all.min():+.2f} 〜 {100 * errs_all.max():+.2f}ポイント。"
        f"正の誤差（補正した値が真の値より大きい）の割合: {np.mean(errs_all > 0):.0%}",
        f"- 判定（当初の目安）: {'満たす' if ok else '**満たさない**'}",
        "",
    ]
    return lines, ok


# ---------------------------------------------------------------------------

def _md(t: pd.DataFrame) -> list[str]:
    cols = list(t.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in t.itertuples(index=False):
        out.append("| " + " | ".join(str(v) for v in row) + " |")
    return out


def run() -> bool:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    df = load_without_outcomes()
    design = make_design(df)
    rng = np.random.default_rng(RANDOM_SEED)
    lines = ["# 追加解析の検証（本物のアウトカムを使う前）", "",
             "`python -m src.addendum_check` で生成。本物のアウトカムは読み込んでいない。計画は `docs/addendum_plan_diagnosis.md`。", ""]
    results = []
    for f in (lambda: check_gformula(df, design, rng), lambda: check_layers(df, design, rng),
              check_formula_exact, lambda: check_approximation(df)):
        ls, ok = f()
        lines += ls
        results.append(ok)
        print(ls[0], "→", "OK" if ok else "目安を満たさない", flush=True)
    lines += [f"所要時間: {time.time() - t0:.0f}秒", ""]
    (OUT_DIR / "addendum_check.md").write_text("\n".join(lines))
    print(f"→ {OUT_DIR / 'addendum_check.md'}")
    return all(results)


if __name__ == "__main__":
    run()
