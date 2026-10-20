"""
推定の手順（ステップ4b で実装し、ステップ5でそのまま使う）

設計シート6-2の手順を実装する。

1. 部分集団（主解析の対象など）の中で、重み付きのロジスティック回帰を当てはめる:
     アウトカム ~ 曝露 × 修飾因子の群 + 調整変数
2. 修飾因子の群 a ごとに、部分集団 D の全員の修飾因子を a に、曝露を1と0に書き換えた
   予測値の差を、D の全員で重み付き平均する（標準化）:
     Δ(a) = Σ_{i∈D} w_i [p̂_i(曝露=1, 修飾=a) − p̂_i(曝露=0, 修飾=a)] / Σ_{i∈D} w_i
3. IC = Δ(最上位の群) − Δ(基準の群)
4. 補助: 群ごとのリスク比とその比、交互作用項のオッズ比の比、「実際の格差」
   （群 a の人だけで、修飾因子は書き換えずに曝露だけを書き換えて平均したもの）

守ること:
- データは ACE実施州の全回答者を渡し、部分集団は印の列（例: in_main_analysis）で指定する。
  先に行を絞らない（信頼区間の計算でデザインを全員で指定するため。設計シート9-4）
- 重みは抽出ウェイトとして扱う。点推定は重み付きの擬似最尤推定で、度数の重みとしての
  標準誤差は使わない（標準誤差は src/variance.py で求める）
- 列名はすべて引数で受け取る。下位スコアの副解析（修飾因子を2つ同時に入れる）や感度分析
  （調整変数・曝露の列を変える）にも同じ関数を使う

ロジスティック回帰は、ブートストラップで何百回も当てはめ直すため、numpy の
ニュートン法（IRLS）で実装している（statsmodels の GLM と同じ点推定になることを
src/simulation_check.py で確かめる）。
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.special import expit


# ---------------------------------------------------------------------------
# モデルの指定
# ---------------------------------------------------------------------------

@dataclass
class ModelSpec:
    """推定に使う列名の組

    modifiers: 曝露との交互作用を入れる修飾因子の群の列（主解析は1つ、下位スコアの副解析は2つ）
    target: Δ(a) と IC を求める修飾因子（modifiers のどれか）。ほかの修飾因子は観測値のまま
    adjust: 調整変数。categorical に含まれる列はダミー変数（最初の水準を基準）、それ以外は数値として入れる
    """
    outcome: str
    exposure: str
    modifiers: list[str]
    adjust: list[str]
    categorical: list[str]
    domain: str
    weight: str
    target: str | None = None

    def __post_init__(self):
        if self.target is None:
            self.target = self.modifiers[0]
        if self.target not in self.modifiers:
            raise ValueError(f"target {self.target} が modifiers に含まれていません")


@dataclass
class Prepared:
    """部分集団の人だけを取り出した、当てはめ・標準化用の配列

    行は部分集団 D の人だけ。D の外の人は推定値に寄与しないので、ここには入れない。
    信頼区間の計算でデザインに残す必要がある D の外の人は、src/variance.py が元のデータから扱う。
    """
    spec: ModelSpec
    index: pd.Index                  # 元のデータでの行（D の人）
    y: np.ndarray
    w: np.ndarray
    exposure: np.ndarray             # 0/1
    modifier_codes: dict             # 修飾因子ごとの水準の番号（0 が基準）
    modifier_levels: dict            # 修飾因子ごとの水準のラベル
    adjust_matrix: np.ndarray        # 調整変数の部分の計画行列
    column_names: list[str] = field(default_factory=list)
    _cache: dict = field(default_factory=dict, repr=False)

    def design(self, exposure=None, modifier_values: dict | None = None) -> np.ndarray:
        """計画行列を作る。exposure や修飾因子の水準を書き換えた反実仮想の行列も作れる

        exposure: None なら観測値、0 か 1 なら全員をその値に書き換える
        modifier_values: {修飾因子の列名: 水準の番号}。指定した修飾因子だけ全員を書き換える
        行列は人と列が固定なので、一度作ったものを使い回す（ブートストラップで重みだけを変えるため）
        """
        key = (exposure, tuple(sorted((modifier_values or {}).items())))
        if key not in self._cache:
            self._cache[key] = self._build(exposure, modifier_values)
        return self._cache[key]

    def _build(self, exposure, modifier_values) -> np.ndarray:
        n = len(self.y)
        e = self.exposure if exposure is None else np.full(n, float(exposure))
        parts = [np.ones((n, 1)), e[:, None]]
        dummies = {}
        for m in self.spec.modifiers:
            codes = self.modifier_codes[m]
            if modifier_values and m in modifier_values:
                codes = np.full(n, modifier_values[m])
            k = len(self.modifier_levels[m])
            d = np.zeros((n, k - 1))
            for j in range(1, k):
                d[:, j - 1] = codes == j
            dummies[m] = d
            parts.append(d)
        for m in self.spec.modifiers:
            parts.append(dummies[m] * e[:, None])
        parts.append(self.adjust_matrix)
        return np.hstack(parts)


def _levels(s: pd.Series) -> list:
    if isinstance(s.dtype, pd.CategoricalDtype):
        return list(s.cat.categories)
    return sorted(s.dropna().unique())


def prepare(df: pd.DataFrame, spec: ModelSpec) -> Prepared:
    """部分集団の人を取り出し、計画行列の材料を作る

    ダミー変数の水準は、部分集団ではなくデータ全体の水準から決める
    （ブートストラップで水準が抜けても列がずれないように）。
    部分集団の人に、使う列の欠損があればエラーにする（印の定義と食い違うため）。
    """
    dom = df[spec.domain].astype(bool).to_numpy()
    used = [spec.outcome, spec.exposure, spec.weight] + spec.modifiers + spec.adjust
    sub = df.loc[dom, used]
    if sub.isna().any().any():
        bad = sub.columns[sub.isna().any()].tolist()
        raise ValueError(f"部分集団 {spec.domain} の中で欠損がある列: {bad}")

    modifier_codes, modifier_levels = {}, {}
    for m in spec.modifiers:
        levels = _levels(df[m])
        modifier_levels[m] = levels
        modifier_codes[m] = pd.Categorical(sub[m], categories=levels).codes.astype(int)

    blocks, names = [], []
    for col in spec.adjust:
        if col in spec.categorical:
            levels = _levels(df[col])
            codes = pd.Categorical(sub[col], categories=levels).codes
            for j, lv in enumerate(levels[1:], start=1):
                blocks.append((codes == j).astype(float))
                names.append(f"{col}[{lv}]")
        else:
            blocks.append(sub[col].astype(float).to_numpy())
            names.append(col)
    adjust_matrix = np.column_stack(blocks) if blocks else np.zeros((len(sub), 0))

    col_names = ["Intercept", spec.exposure]
    for m in spec.modifiers:
        col_names += [f"{m}[{lv}]" for lv in modifier_levels[m][1:]]
    for m in spec.modifiers:
        col_names += [f"{spec.exposure}:{m}[{lv}]" for lv in modifier_levels[m][1:]]
    col_names += names

    y = sub[spec.outcome].astype(float).to_numpy()
    if not np.isin(y, [0.0, 1.0]).all():
        raise ValueError(f"アウトカム {spec.outcome} に 0/1 以外の値があります")
    return Prepared(
        spec=spec,
        index=sub.index,
        y=y,
        w=sub[spec.weight].astype(float).to_numpy(),
        exposure=sub[spec.exposure].astype(float).to_numpy(),
        modifier_codes=modifier_codes,
        modifier_levels=modifier_levels,
        adjust_matrix=adjust_matrix,
        column_names=col_names,
    )


# ---------------------------------------------------------------------------
# 当てはめと標準化
# ---------------------------------------------------------------------------

def fit_logistic(X: np.ndarray, y: np.ndarray, w: np.ndarray,
                 tol: float = 1e-10, max_iter: int = 50,
                 start: np.ndarray | None = None) -> np.ndarray:
    """重み付きロジスティック回帰（ニュートン法）。重みが0の行は寄与しない

    start: 初期値（ブートストラップでは元の推定値から始めて反復を減らす。収束先は変わらない）
    """
    beta = np.zeros(X.shape[1]) if start is None else start.copy()
    for _ in range(max_iter):
        p = expit(X @ beta)
        grad = X.T @ (w * (y - p))
        H = (X * (w * p * (1 - p))[:, None]).T @ X
        step = np.linalg.solve(H, grad)
        beta += step
        if np.max(np.abs(step)) < tol:
            return beta
    raise RuntimeError("ロジスティック回帰が収束しませんでした")


@dataclass
class EstimationResult:
    levels: list                 # 修飾因子（target）の水準
    delta: dict                  # Δ(a)（標準化）
    ic: float                    # Δ(最上位) − Δ(基準)
    mean1: dict                  # 標準化した予測受診率（曝露=1）
    mean0: dict                  # 同（曝露=0）
    risk_ratio: dict             # mean1 / mean0
    rr_ratio: float              # RR(最上位) / RR(基準)
    or_ratio: float              # 交互作用項のオッズ比の比 exp(β_曝露×最上位)
    actual_delta: dict           # 「実際の格差」（群 a の人だけ、修飾因子は書き換えない）
    n_domain: int
    beta: np.ndarray
    column_names: list

    def summary(self) -> pd.DataFrame:
        return pd.DataFrame({
            "Δ(標準化)": self.delta, "受診率(曝露=1)": self.mean1, "受診率(曝露=0)": self.mean0,
            "リスク比": self.risk_ratio, "実際の格差": self.actual_delta,
        })


def standardize(prep: Prepared, beta: np.ndarray, w: np.ndarray | None = None) -> EstimationResult:
    """設計シート6-2の式で Δ(a)・IC と補助の指標を求める"""
    w = prep.w if w is None else w
    W = w.sum()
    t = prep.spec.target
    levels = prep.modifier_levels[t]
    mean1, mean0, delta = {}, {}, {}
    for j, lv in enumerate(levels):
        p1 = expit(prep.design(1, {t: j}) @ beta)
        p0 = expit(prep.design(0, {t: j}) @ beta)
        mean1[lv] = float(w @ p1 / W)
        mean0[lv] = float(w @ p0 / W)
        delta[lv] = mean1[lv] - mean0[lv]

    # 実際の格差: 群 a の人だけで、修飾因子は観測値のまま曝露だけを書き換える
    p1_obs = expit(prep.design(1) @ beta)
    p0_obs = expit(prep.design(0) @ beta)
    actual = {}
    for j, lv in enumerate(levels):
        m = prep.modifier_codes[t] == j
        actual[lv] = float(w[m] @ (p1_obs[m] - p0_obs[m]) / w[m].sum()) if w[m].sum() > 0 else np.nan

    top, ref = levels[-1], levels[0]
    rr = {lv: mean1[lv] / mean0[lv] for lv in levels}
    int_col = prep.column_names.index(f"{prep.spec.exposure}:{t}[{top}]")
    return EstimationResult(
        levels=levels, delta=delta, ic=delta[top] - delta[ref],
        mean1=mean1, mean0=mean0, risk_ratio=rr, rr_ratio=rr[top] / rr[ref],
        or_ratio=float(np.exp(beta[int_col])), actual_delta=actual,
        n_domain=int((w > 0).sum()), beta=beta, column_names=prep.column_names,
    )


def estimate(df: pd.DataFrame, spec: ModelSpec) -> EstimationResult:
    """データ（全回答者）と列名の組から、Δ(a)・IC と補助の指標を求める"""
    prep = prepare(df, spec)
    beta = fit_logistic(prep.design(), prep.y, prep.w)
    return standardize(prep, beta)


def estimate_prepared(prep: Prepared, w: np.ndarray | None = None,
                      start: np.ndarray | None = None) -> EstimationResult:
    """準備済みの配列で推定する。w を渡すと重みを置き換える（ブートストラップ用）"""
    w = prep.w if w is None else w
    beta = fit_logistic(prep.design(), prep.y, w, start=start)
    return standardize(prep, beta, w)


def main_spec(outcome: str) -> ModelSpec:
    """主解析の列名の組（設計シート6-2）。outcome はステップ5でアウトカムの列名を渡す"""
    from src.config import (
        EXPOSURE, ADJUSTMENT_VARS, AGE_GROUP_COL, MAIN_ANALYSIS_FLAG, WEIGHT_FINAL,
    )
    return ModelSpec(
        outcome=outcome,
        exposure=EXPOSURE,
        modifiers=["ace_group"],
        adjust=list(ADJUSTMENT_VARS),
        categorical=[AGE_GROUP_COL, "_SEX", "_IMPRACE", "_STATE"],
        domain=MAIN_ANALYSIS_FLAG,
        weight=WEIGHT_FINAL,
    )
