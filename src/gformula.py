"""
標準化（g-formula）の予測値の平均と、その線形化の標準誤差（追加解析の共通の部品）

src/variance.py の linearization_se と同じ導き方を、「書き換えた計画行列」の任意の組に
一般化したもの。主解析のコード（estimation.py・variance.py）は変えずに、追加解析
（docs/addendum_plan_diagnosis.md）から使う。

導き方（linearization_se の docstring と同じ）:
  β̂ は Σ_{i∈D} U_i(β) = Σ w_i x_i (y_i − p_i) = 0 の解。β̂ − β ≈ H⁻¹ Σ U_i、
  H = Σ w_i p_i(1 − p_i) x_i x_iᵀ。
  書き換えた計画行列 X^(k) での予測値の重み付き平均 μ_k = Σ w_i p_i^(k) / W について、
  人 i の寄与は z_ik = [w_i (p_i^(k) − μ_k) + G_kᵀ H⁻¹ U_i] / W、
  G_k = Σ_{i∈D} w_i p_i^(k)(1 − p_i^(k)) x_i^(k)。
  推定量が μ の線形結合 c'μ なら寄与は Z c。非線形の関数ならデルタ法で係数を掛けて足す。

部分集団 D の外の人の寄与は0とし、PSU ごとに合計して層の中のばらつきから分散を求める
（variance._design_variance をそのまま使う）。
"""
import numpy as np
from scipy.special import expit

from src.variance import SurveyDesign, _design_variance


def standardized_means(X_cf: dict, beta: np.ndarray, w: np.ndarray) -> dict:
    """書き換えた計画行列ごとの予測値の重み付き平均（w は平均をとるときの重み）"""
    W = w.sum()
    return {key: float(w @ expit(X @ beta) / W) for key, X in X_cf.items()}


def mean_influence(X: np.ndarray, y: np.ndarray, w: np.ndarray, beta: np.ndarray,
                   X_cf: dict, avg_w: np.ndarray | None = None) -> tuple[dict, dict]:
    """平均 μ_k と、人ごとの寄与 z_k（部分集団の人の行の配列）を返す

    X・y・w: 当てはめに使った計画行列・アウトカム・重み（部分集団の人だけ）
    X_cf: {名前: 書き換えた計画行列}（行は X と同じ人）
    avg_w: 平均をとるときの重み（省略すれば w）。部分集団の一部の人の構成に揃えて平均するとき
      （例: 症状のある人だけ）に、w にその印を掛けたものを渡す。当てはめは w のまま
    """
    v = w if avg_w is None else avg_w
    p = expit(X @ beta)
    V = v.sum()
    H = (X * (w * p * (1 - p))[:, None]).T @ X
    U = X * (w * (y - p))[:, None]
    HinvU = np.linalg.solve(H, U.T).T
    means, z = {}, {}
    for key, Xk in X_cf.items():
        pk = expit(Xk @ beta)
        mu = float(v @ pk / V)
        G = Xk.T @ (v * pk * (1 - pk))
        means[key] = mu
        z[key] = (v * (pk - mu) + HinvU @ G) / V
    return means, z


def design_se(z: np.ndarray, index, design: SurveyDesign) -> np.ndarray:
    """人ごとの寄与（部分集団の人の行 × 推定量）から、サーベイデザインに沿った標準誤差を求める

    index: 部分集団の人の、元のデータでの行（Prepared.index）
    """
    pos = design.index.get_indexer(index)
    if (pos < 0).any():
        raise ValueError("部分集団の人がデザインのデータに見つかりません")
    Z = np.asarray(z, dtype=float)
    Z = Z[:, None] if Z.ndim == 1 else Z
    full = np.zeros((len(design.index), Z.shape[1]))
    full[pos] = Z
    return np.sqrt(_design_variance(full, design))
