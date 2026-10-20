"""
信頼区間の計算（ステップ4b）。Δ(a) と IC の標準誤差を、サーベイデザインを考慮して求める

主解析では方法B（線形化）を使い、方法A と R の survey（方法C）は照合に使う（設計シート9-4、2026-10-20 決定）。

2つの方法を実装している。どちらも **部分集団の外の人もデザインに残す**（部分集団推定）。
データは ACE実施州の全回答者を渡し、層とPSUの数は全員で数える（設計シート9-4）。

方法A: Rao-Wu の再スケーリング・ブートストラップ（rao_wu_bootstrap）
  各層 h で PSU が n_h 個あるとき、n_h − 1 個を重複を許して選び、選ばれた回数 m_hi を使って
  重みを w_i × n_h/(n_h − 1) × m_hi に置き換える。置き換えた重みで、モデルの当てはめから
  IC の計算までをすべてやり直す。B 個の推定値の標準偏差を標準誤差とする。
  部分集団の印は人ごとに固定。選び直しで部分集団の（重みが正の）人数が変わるのは正しい挙動

方法B: 線形化（デルタ法。linearization_se）
  推定値を、ロジスティック回帰の推定方程式と標準化の式を合わせた形で、一人ひとりの寄与
  （影響関数）z_i に分ける。部分集団の外の人の寄与は0。PSU ごとに合計し、層の中での
  ばらつきから分散を求める: Σ_h n_h/(n_h − 1) Σ_i (z_hi − z̄_h)²

層は STRATUM_COLLAPSED（PSUが1つの層をまとめた後）、PSU は元の層 `_STSTR` と `_PSU` の
組で識別する。PSU番号は元の層ごとに振り直されているため、まとめた層の中では `_PSU` だけでは
別のPSUが同じ番号になりうる。
"""
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from src.config import RANDOM_SEED, STRATUM_COLLAPSED
from src.estimation import ModelSpec, Prepared, prepare, estimate_prepared, fit_logistic


# ---------------------------------------------------------------------------
# サーベイデザイン
# ---------------------------------------------------------------------------

@dataclass
class SurveyDesign:
    """全回答者についての層とPSUの番号（0から振り直したもの）"""
    stratum: np.ndarray       # 人ごとの層の番号
    psu: np.ndarray           # 人ごとのPSUの番号（全体で一意）
    psu_stratum: np.ndarray   # PSUごとの層の番号
    n_h: np.ndarray           # 層ごとのPSUの数
    index: pd.Index           # 元のデータの行

    @property
    def n_psu(self) -> int:
        return len(self.psu_stratum)


def make_design(df: pd.DataFrame, stratum_col: str = STRATUM_COLLAPSED,
                orig_stratum_col: str = "_STSTR", psu_col: str = "_PSU") -> SurveyDesign:
    """全回答者のデータから層とPSUの番号を作る。PSUが1つの層があればエラー"""
    strata = pd.factorize(df[stratum_col])[0]
    psu_key = pd.MultiIndex.from_arrays([df[stratum_col], df[orig_stratum_col], df[psu_col]])
    psu = pd.factorize(psu_key)[0]
    psu_stratum = np.zeros(psu.max() + 1, dtype=int)
    psu_stratum[psu] = strata
    n_h = np.bincount(psu_stratum)
    if (n_h < 2).any():
        raise ValueError(f"PSUが1つの層が {int((n_h < 2).sum())} 層あります。層をまとめてから渡してください。")
    return SurveyDesign(stratum=strata, psu=psu, psu_stratum=psu_stratum, n_h=n_h, index=df.index)


def _design_variance(z_full: np.ndarray, design: SurveyDesign) -> np.ndarray:
    """人ごとの寄与 z（列ごとに推定量）から、層別のPSU間のばらつきで分散を求める

    z_full: (人数, 推定量の数)。部分集団の外の人は0
    """
    z_full = np.atleast_2d(z_full.T).T
    k = z_full.shape[1]
    psu_tot = np.zeros((design.n_psu, k))
    np.add.at(psu_tot, design.psu, z_full)
    st_tot = np.zeros((len(design.n_h), k))
    np.add.at(st_tot, design.psu_stratum, psu_tot)
    st_mean = st_tot / design.n_h[:, None]
    dev = psu_tot - st_mean[design.psu_stratum]
    factor = (design.n_h / (design.n_h - 1))[design.psu_stratum]
    return (factor[:, None] * dev ** 2).sum(axis=0)


# ---------------------------------------------------------------------------
# 方法B: 線形化
# ---------------------------------------------------------------------------

@dataclass
class VarianceResult:
    method: str
    levels: list
    se_delta: dict
    se_ic: float
    estimate_delta: dict
    estimate_ic: float
    replicates: pd.DataFrame | None = None   # 方法A: B 行 × (Δ(a)…, IC)


def linearization_se(df: pd.DataFrame, spec: ModelSpec,
                     design: SurveyDesign | None = None,
                     prep: Prepared | None = None) -> VarianceResult:
    """線形化（デルタ法）による Δ(a) と IC の標準誤差

    影響関数の導き方:
      β̂ は推定方程式 Σ_{i∈D} U_i(β) = Σ w_i x_i (y_i − p_i) = 0 の解。
        β̂ − β ≈ H⁻¹ Σ U_i、H = Σ w_i p_i(1 − p_i) x_i x_iᵀ
      Δ̂(a) は Σ_{i∈D} w_i (d_ia(β̂) − Δ(a)) = 0 の解。d_ia = p̂_i(1, a) − p̂_i(0, a)
        Δ̂(a) − Δ(a) ≈ (1/W) [Σ w_i (d_ia − Δ(a)) + G_aᵀ H⁻¹ Σ U_i]
        G_a = Σ_{i∈D} w_i [p_i1a(1 − p_i1a) x_i1a − p_i0a(1 − p_i0a) x_i0a]、W = Σ_{i∈D} w_i
      よって人 i の寄与は z_i(a) = [w_i (d_ia − Δ(a)) + G_aᵀ H⁻¹ U_i] / W（D の外は0）
      IC の寄与は z_i(最上位) − z_i(基準)
    """
    design = make_design(df) if design is None else design
    prep = prepare(df, spec) if prep is None else prep
    X, y, w = prep.design(), prep.y, prep.w
    res = estimate_prepared(prep)
    beta = res.beta
    p = expit(X @ beta)
    W = w.sum()
    H = (X * (w * p * (1 - p))[:, None]).T @ X
    U = X * (w * (y - p))[:, None]
    HinvU = np.linalg.solve(H, U.T).T          # (D の人数, 係数の数)

    t = spec.target
    z_cols = []
    for j, lv in enumerate(res.levels):
        X1 = prep.design(1, {t: j})
        X0 = prep.design(0, {t: j})
        p1, p0 = expit(X1 @ beta), expit(X0 @ beta)
        d = p1 - p0
        G = X1.T @ (w * p1 * (1 - p1)) - X0.T @ (w * p0 * (1 - p0))
        z_cols.append((w * (d - res.delta[lv]) + HinvU @ G) / W)
    Z = np.column_stack(z_cols)
    Z = np.column_stack([Z, Z[:, -1] - Z[:, 0]])     # 最後の列が IC

    pos = design.index.get_indexer(prep.index)
    z_full = np.zeros((len(design.index), Z.shape[1]))
    z_full[pos] = Z
    var = _design_variance(z_full, design)
    se = np.sqrt(var)
    return VarianceResult(
        method="線形化",
        levels=res.levels,
        se_delta=dict(zip(res.levels, se[:-1])),
        se_ic=float(se[-1]),
        estimate_delta=res.delta,
        estimate_ic=res.ic,
    )


# ---------------------------------------------------------------------------
# 方法A: Rao-Wu の再スケーリング・ブートストラップ
# ---------------------------------------------------------------------------

def rao_wu_factors(design: SurveyDesign, rng: np.random.Generator) -> np.ndarray:
    """1回分の Rao-Wu の重みの倍率（人ごと）: n_h/(n_h − 1) × m_hi

    各層で n_h − 1 個の PSU を重複を許して選び、PSU i が選ばれた回数を m_hi とする。
    """
    n_draw = design.n_h - 1
    offsets = np.concatenate([[0], np.cumsum(design.n_h)[:-1]])
    # PSU の番号は層の順に並んでいるとは限らないので、層ごとの PSU の一覧を作って引く
    order = np.argsort(design.psu_stratum, kind="stable")
    draw_stratum = np.repeat(np.arange(len(design.n_h)), n_draw)
    picks = offsets[draw_stratum] + (rng.random(len(draw_stratum)) * design.n_h[draw_stratum]).astype(int)
    m = np.bincount(order[picks], minlength=design.n_psu)
    psu_factor = m * (design.n_h / n_draw)[design.psu_stratum]
    return psu_factor[design.psu]


def rao_wu_bootstrap(df: pd.DataFrame, spec: ModelSpec, B: int = 500,
                     seed: int = RANDOM_SEED, design: SurveyDesign | None = None,
                     prep: Prepared | None = None) -> VarianceResult:
    """Rao-Wu の再スケーリング・ブートストラップによる Δ(a) と IC の標準誤差

    繰り返しのたびに、置き換えた重みでモデルの当てはめから IC までをやり直す。
    標準誤差は B 個の推定値の標準偏差（自由度 B − 1）。
    """
    design = make_design(df) if design is None else design
    prep = prepare(df, spec) if prep is None else prep
    full = estimate_prepared(prep)
    pos = design.index.get_indexer(prep.index)
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(B):
        f = rao_wu_factors(design, rng)
        r = estimate_prepared(prep, prep.w * f[pos], start=full.beta)
        rows.append([r.delta[lv] for lv in full.levels] + [r.ic])
    reps = pd.DataFrame(rows, columns=[f"Δ({lv})" for lv in full.levels] + ["IC"])
    se = reps.std(ddof=1).to_numpy()
    return VarianceResult(
        method="Rao-Wu ブートストラップ",
        levels=full.levels,
        se_delta=dict(zip(full.levels, se[:-1])),
        se_ic=float(se[-1]),
        estimate_delta=full.delta,
        estimate_ic=full.ic,
        replicates=reps,
    )


# ---------------------------------------------------------------------------
# 方法C（照合用）: R の survey パッケージ
# ---------------------------------------------------------------------------

R_SCRIPT = Path(__file__).resolve().parent / "survey_check.R"


def r_survey_se(df: pd.DataFrame, spec: ModelSpec, workdir: Path,
                design: SurveyDesign | None = None) -> VarianceResult:
    """R の survey パッケージ（svyglm + svypredmeans + svycontrast）で標準誤差を求める

    主解析の形（修飾因子1つ、調整変数は年齢区分・性別・人種・州・慢性疾患8項目、
    曝露との交互作用は年齢区分だけ、またはなし）専用。
    照合のためだけに使う。Rscript と R の survey・arrow パッケージが必要。
    """
    if spec.exposure_by not in ([], ["age_group"]) or spec.modifier_by or len(spec.modifiers) != 1:
        raise ValueError("r_survey_se は主解析の形のモデルだけに使えます")
    design = make_design(df) if design is None else design
    t = spec.target
    levels = list(df[t].cat.categories) if isinstance(df[t].dtype, pd.CategoricalDtype) else sorted(df[t].dropna().unique())
    out = pd.DataFrame({
        "sim_y": df[spec.outcome].fillna(0).astype(float),
        "dep": df[spec.exposure].fillna(0).astype(int),
        "ace": pd.Categorical(df[t], categories=levels).codes.clip(min=0),
        "dom": df[spec.domain].astype(int),
        "w": df[spec.weight].astype(float),
        "stratum": design.stratum,
        "psu": design.psu,
    })
    for col, name in [("age_group", "age_group"), ("_SEX", "sex"), ("_IMPRACE", "race"), ("_STATE", "state")]:
        out[name] = pd.factorize(df[col])[0]
    for col in spec.adjust:
        if col not in spec.categorical:
            out[col] = df[col].fillna(0).astype(float)
    workdir.mkdir(parents=True, exist_ok=True)
    inp, res_csv = workdir / "r_input.parquet", workdir / "r_output.csv"
    out.to_parquet(inp, index=False)
    dep_age = "1" if spec.exposure_by else "0"
    subprocess.run(["Rscript", str(R_SCRIPT), str(inp), str(res_csv), dep_age], check=True,
                   capture_output=True, text=True)
    r = pd.read_csv(res_csv).set_index("name")
    key = {lv: f"delta_{'4plus' if lv == '4以上' else lv}" for lv in levels}
    return VarianceResult(
        method="R survey",
        levels=levels,
        se_delta={lv: float(r.loc[key[lv], "se"]) for lv in levels},
        se_ic=float(r.loc["IC", "se"]),
        estimate_delta={lv: float(r.loc[key[lv], "estimate"]) for lv in levels},
        estimate_ic=float(r.loc["IC", "estimate"]),
    )
