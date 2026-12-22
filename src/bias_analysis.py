"""
追加解析2: 診断に関わる偏りの定量的バイアス分析（docs/addendum_plan_diagnosis.md 3節）

主解析の Δ(a) は「診断歴」で比べた差である。これを「生涯にうつ病にかかったかどうか（真の状態）」で
比べた差に置き換えたらどうなるかを、測れない量を仮定として明示し、その値を動かして示す。

仮定（モデル）
- 真の状態 D*: 生涯にうつ病（抑うつ性障害）にかかったことがあるか。測っていない
- 診断歴 D（ADDEPEV3）。偽陽性はないとする（D = 1 なら D* = 1。特異度 1）
- Se: D* = 1 の人のうち診断された割合（感度）
- k: D* = 1 の人の中で、診断された人と診断されていない人の受診率の差（割合の差）。
  A（診断 → 受診）・B（受診 → 診断）・C（受診習慣 → 両方）のどれから来る差も含む
- Se と k は、調整変数の層によらず一定（シナリオS1では ACE 群にもよらない）

導き方（ACE 群 a ごと。添字 a は省く）
  診断歴ありの受診率 μ1 は「診断されたうつ病の人」の受診率。診断歴なしの受診率 μ0 は、
  うつ病でない人（受診率 r0）と、診断されていないうつ病の人（受診率 μ1 − k）の混合。
  診断歴ありの割合を p とすると、真の有病割合は π = p / Se、診断歴なしの人に紛れ込んだ
  未診断のうつ病の人の割合は u = (π − p)/(1 − p)。
  g = 1/(1 − u) = Se(1 − p)/(Se − p) と置くと、
    真の状態で比べた差   Δ_state = g Δ − k (g − Se)      （読み方1: k が主に B・C から来る場合）
    診断の上乗せを除いた差 Δ_nodx  = g (Δ − k)            （読み方2: k が主に A から来る場合）
  ここで Δ = μ1 − μ0（観測された差）。Δ_nodx = Δ_state − Se k。Se ≤ p では π > 1 となり成り立たない。

主解析への当てはめ
  Δ には主解析の標準化した Δ(a) を、p には「診断歴の割合」を主解析と同じ方法で標準化した p̃(a)
  （診断歴 ~ ACE 4群 + 主解析の調整変数 のロジスティック回帰で、全員の ACE を a に書き換えた予測値の
  重み付き平均）を使う。p が調整変数の層によって違うことは無視する近似で、近似の大きさは
  src/addendum_check.py の模擬の集団で確かめる。

不確かさ
  Δ(a) と p̃(a) の推定誤差を線形化（デルタ法）で伝える。Se と k は固定した値として扱う
  （区間は「その仮定のもとでの」標本誤差だけを表す）。
    ∂Δ_state/∂Δ = ∂Δ_nodx/∂Δ = g、 ∂Δ_state/∂p = ∂Δ_nodx/∂p = (Δ − k) g'(p)、
    g'(p) = Se(1 − Se)/(Se − p)²
  なので、2つの読み方の標準誤差は同じになる。
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import expit

from src.config import (
    RANDOM_SEED, BIAS_SE_GRID, BIAS_K_GRID, BIAS_SE_TABLE, BIAS_K_TABLE, BIAS_REFERENCE,
    BIAS_ACE_SHAPE, BIAS_SE_ACE_SHIFTS, BIAS_K_ACE_SHIFTS,
)
from src.estimation import Prepared, prepare, main_spec, fit_logistic_detail, fit_logistic
from src.gformula import mean_influence, standardized_means, design_se
from src.variance import SurveyDesign, rao_wu_factors


# ---------------------------------------------------------------------------
# 補正の式
# ---------------------------------------------------------------------------

def g_factor(p, se):
    """1/(1 − u) = Se(1 − p)/(Se − p)。Se ≤ p（真の有病割合が1を超える）なら NaN"""
    p, se = np.asarray(p, float), np.asarray(se, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        g = se * (1 - p) / (se - p)
    return np.where(se > p, g, np.nan)


def g_prime(p, se):
    p, se = np.asarray(p, float), np.asarray(se, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        gp = se * (1 - se) / (se - p) ** 2
    return np.where(se > p, gp, np.nan)


def correct(delta, p, se, k) -> dict:
    """観測された Δ と診断歴の割合 p から、仮定（Se, k）のもとでの2つの読み方の差を求める（配列で可）"""
    delta, p, se, k = (np.asarray(x, float) for x in (delta, p, se, k))
    g = g_factor(p, se)
    return {
        "state": g * delta - k * (g - se),
        "nodx": g * (delta - k),
        "g": g,
        "u": 1 - 1 / g,
        "pi": p / se,
    }


def tipping_k(delta, p, se) -> dict:
    """差が0になる k: 読み方1は gΔ/(g − Se)（Se = 1 では k によらず Δ のまま）、読み方2は Δ"""
    delta, p, se = (np.asarray(x, float) for x in (delta, p, se))
    g = g_factor(p, se)
    with np.errstate(divide="ignore", invalid="ignore"):
        k_state = np.where(g - se > 1e-12, g * delta / (g - se), np.nan)
    return {"state": k_state, "nodx": delta.copy()}


# ---------------------------------------------------------------------------
# 主解析の Δ(a) と、標準化した診断歴の割合 p̃(a)
# ---------------------------------------------------------------------------

def dx_design(prep: Prepared, ace=None) -> np.ndarray:
    """診断歴のモデルの計画行列: 切片 + ACE 群のダミー + 主解析の調整変数（ace を指定すれば全員を書き換え）"""
    t = prep.spec.target
    codes = prep.modifier_codes[t] if ace is None else np.full(len(prep.y), int(ace))
    k = len(prep.modifier_levels[t])
    A = np.column_stack([(codes == j).astype(float) for j in range(1, k)])
    return np.hstack([np.ones((len(prep.y), 1)), A, prep.adjust_matrix])


@dataclass
class BiasInputs:
    outcome: str
    levels: list
    delta: np.ndarray        # 主解析の Δ(a)（ACE 群の順）
    p: np.ndarray            # 標準化した診断歴の割合 p̃(a)
    p_crude: np.ndarray      # 参考: ACE 群ごとの重み付きの診断歴の割合（標準化しない）
    z_delta: np.ndarray      # 人ごとの寄与（部分集団の人 × ACE 群）
    z_p: np.ndarray
    index: pd.Index
    n: int
    dx_converged: bool
    main_converged: bool
    infeasible: dict         # {Se: [ACE 群ごとの、本人の予測した診断歴の割合 p̂_i(a) ≥ Se の人の重み付きの割合]}


def _main_pieces(prep: Prepared):
    """Δ(a)・p̃(a) の計算に使う書き換えた計画行列（主解析のモデル・診断歴のモデル）"""
    t = prep.spec.target
    J = len(prep.modifier_levels[t])
    X_cf = {(e, j): prep.design(e, {t: j}) for j in range(J) for e in (1, 0)}
    Xd_cf = {j: dx_design(prep, j) for j in range(J)}
    return J, X_cf, Xd_cf


def estimate_inputs(df: pd.DataFrame, outcome: str) -> BiasInputs:
    prep = prepare(df, main_spec(outcome))
    X, y, w = prep.design(), prep.y, prep.w
    J, X_cf, Xd_cf = _main_pieces(prep)
    fit = fit_logistic_detail(X, y, w)
    means, z = mean_influence(X, y, w, fit.beta, X_cf)
    delta = np.array([means[(1, j)] - means[(0, j)] for j in range(J)])
    z_delta = np.column_stack([z[(1, j)] - z[(0, j)] for j in range(J)])
    Xd, yd = dx_design(prep), prep.exposure
    fit_d = fit_logistic_detail(Xd, yd, w)
    pm, zp = mean_influence(Xd, yd, w, fit_d.beta, Xd_cf)
    t = prep.spec.target
    codes = prep.modifier_codes[t]
    p_crude = np.array([np.average(yd[codes == j], weights=w[codes == j]) for j in range(J)])
    # 層ごとに見ると仮定が成り立たない（Se ≤ p̂_i、真の有病割合が1を超える）人の割合。
    # 補正は ACE 群ごとの p̃ で行うので計算は進むが、その Se の仮定は一部の層で矛盾していることを示す
    p_ind = {j: expit(Xd_cf[j] @ fit_d.beta) for j in range(J)}
    infeasible = {float(se): [float(w @ (p_ind[j] >= se) / w.sum()) for j in range(J)] for se in BIAS_SE_GRID}
    return BiasInputs(
        outcome=outcome, levels=[str(l) for l in prep.modifier_levels[t]], delta=delta,
        p=np.array([pm[j] for j in range(J)]), p_crude=p_crude,
        z_delta=z_delta, z_p=np.column_stack([zp[j] for j in range(J)]),
        index=prep.index, n=int((w > 0).sum()),
        dx_converged=fit_d.converged, main_converged=fit.converged, infeasible=infeasible,
    )


# ---------------------------------------------------------------------------
# 補正した値と標準誤差
# ---------------------------------------------------------------------------

def corrected_with_se(inp: BiasInputs, se_vec, k_vec, design: SurveyDesign) -> dict:
    """ACE 群ごとの Se・k（長さ = 群の数）で補正した Δ(a) と IC、その線形化の標準誤差"""
    se_vec = np.broadcast_to(np.asarray(se_vec, float), inp.delta.shape)
    k_vec = np.broadcast_to(np.asarray(k_vec, float), inp.delta.shape)
    c = correct(inp.delta, inp.p, se_vec, k_vec)
    feasible = bool(np.all(se_vec > inp.p))
    out = {"se_vec": se_vec.tolist(), "k_vec": k_vec.tolist(), "feasible": feasible,
           "state": c["state"], "nodx": c["nodx"], "u": c["u"], "pi": c["pi"],
           "ic_state": c["state"][-1] - c["state"][0], "ic_nodx": c["nodx"][-1] - c["nodx"][0]}
    if feasible:
        g, gp = c["g"], g_prime(inp.p, se_vec)
        Z = inp.z_delta * g + inp.z_p * ((inp.delta - k_vec) * gp)
        Z = np.column_stack([Z, Z[:, -1] - Z[:, 0]])
        s = design_se(Z, inp.index, design)
        out["se"] = s[:-1]          # 2つの読み方で同じ
        out["se_ic"] = float(s[-1])
    else:
        out["se"] = np.full(len(inp.delta), np.nan)
        out["se_ic"] = np.nan
    return out


def scenario_vectors(n_groups: int, se: float, k: float, d_se: float = 0.0, d_k: float = 0.0):
    """ACE 0 から 4以上 へ、Se を d_se、k を d_k だけ直線的にずらした群ごとの値"""
    shape = np.asarray(BIAS_ACE_SHAPE, float)
    if len(shape) != n_groups:
        raise ValueError("BIAS_ACE_SHAPE の長さが ACE 群の数と合いません")
    return se + d_se * shape, k + d_k * shape


def run_grid(inp: BiasInputs, design: SurveyDesign) -> pd.DataFrame:
    """シナリオS1（全群共通）・S2（Se が ACE 群でずれる）・S3（k がずれる）の格子"""
    J = len(inp.levels)
    specs = [("S1", se, k, 0.0, 0.0) for se in BIAS_SE_GRID for k in BIAS_K_GRID]
    specs += [("S2", se, k, d, 0.0) for d in BIAS_SE_ACE_SHIFTS for se in BIAS_SE_TABLE for k in BIAS_K_GRID]
    specs += [("S3", se, k, 0.0, d) for d in BIAS_K_ACE_SHIFTS for se in BIAS_SE_TABLE for k in BIAS_K_GRID]
    rows = []
    for name, se, k, d_se, d_k in specs:
        sv, kv = scenario_vectors(J, se, k, d_se, d_k)
        if (kv < -1e-12).any():      # S3 で k が負になる点は除く（診断された人のほうが受診が少ない、を想定しない）
            continue
        r = corrected_with_se(inp, sv, kv, design)
        row = {"outcome": inp.outcome, "scenario": name, "Se": se, "k": k, "d_Se": d_se, "d_k": d_k,
               "feasible": r["feasible"], "ic_state": r["ic_state"], "ic_nodx": r["ic_nodx"], "se_ic": r["se_ic"]}
        for j, lv in enumerate(inp.levels):
            row[f"state[{lv}]"] = r["state"][j]
            row[f"nodx[{lv}]"] = r["nodx"][j]
            row[f"se[{lv}]"] = r["se"][j]
            row[f"pi[{lv}]"] = r["pi"][j]
            row[f"u[{lv}]"] = r["u"][j]
        rows.append(row)
    return pd.DataFrame(rows)


def tipping_table(inp: BiasInputs) -> pd.DataFrame:
    """シナリオS1で、各 Se のもとで差が0になる k（ACE 群ごと）"""
    rows = []
    for se in BIAS_SE_GRID:
        t = tipping_k(inp.delta, inp.p, se)
        for j, lv in enumerate(inp.levels):
            rows.append({"outcome": inp.outcome, "Se": se, "ACE": lv, "feasible": bool(se > inp.p[j]),
                         "k_state": float(t["state"][j]), "k_nodx": float(t["nodx"][j])})
    return pd.DataFrame(rows)


def bootstrap_reference(df: pd.DataFrame, outcome: str, design: SurveyDesign,
                        B: int, seed: int = RANDOM_SEED) -> dict:
    """代表点（BIAS_REFERENCE、シナリオS1）での補正した Δ(a)・IC の Rao-Wu ブートストラップの標準誤差

    繰り返しのたびに、主解析のモデルと診断歴のモデルを置き換えた重みで当てはめ直す。
    """
    se_ref, k_ref = BIAS_REFERENCE
    prep = prepare(df, main_spec(outcome))
    X, y, w = prep.design(), prep.y, prep.w
    J, X_cf, Xd_cf = _main_pieces(prep)
    Xd, yd = dx_design(prep), prep.exposure
    beta = fit_logistic(X, y, w)
    beta_d = fit_logistic(Xd, yd, w)
    pos = design.index.get_indexer(prep.index)
    rng = np.random.default_rng(seed)
    reps, n_fail = [], 0
    for _ in range(B):
        wb = w * rao_wu_factors(design, rng)[pos]
        try:
            bb = fit_logistic(X, y, wb, start=beta)
            bd = fit_logistic(Xd, yd, wb, start=beta_d)
        except (RuntimeError, np.linalg.LinAlgError):   # 失敗した繰り返しは数えて除く
            n_fail += 1
            continue
        m = standardized_means(X_cf, bb, wb)
        pm = standardized_means(Xd_cf, bd, wb)
        delta = np.array([m[(1, j)] - m[(0, j)] for j in range(J)])
        p = np.array([pm[j] for j in range(J)])
        st = correct(delta, p, se_ref, k_ref)["state"]
        reps.append(np.append(st, st[-1] - st[0]))
    reps = np.array(reps)
    s = reps.std(axis=0, ddof=1)
    return {"Se": se_ref, "k": k_ref, "se_boot": s[:-1].tolist(), "se_boot_ic": float(s[-1]),
            "n_fail": n_fail, "n_nan": int(np.isnan(reps).any(axis=1).sum())}


def table_points() -> list[tuple]:
    """代表点の表に載せる（Se, k）の組（シナリオS1）"""
    return [(se, k) for se in BIAS_SE_TABLE for k in BIAS_K_TABLE]
