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
5. 推定の診断（ステップ5a、設計シート9-5）: 収束・分離の兆候・各群の人数・調整変数の水準の
   人数を確かめ、警告の条件に当たれば警告を出す。estimate() が毎回計算して結果に付ける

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
import warnings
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
    exposure_by: 曝露との交互作用を入れる調整変数（adjust の中のカテゴリ変数）。
      主解析は年齢区分（「うつ病歴 × 年齢区分」。設計シート6-2・9-5）
    modifier_by: 修飾因子 × 曝露 との交互作用（3次の項）を入れるカテゴリ変数（感度分析8の年齢3区分）。
      「修飾因子 × この変数」と「曝露 × 修飾因子 × この変数」の項を入れる。この変数の主効果と
      「曝露 × この変数」は入れない（adjust・exposure_by の変数に入れ子になっている前提。年齢3区分は
      年齢区分をまとめたもの）
    """
    outcome: str
    exposure: str
    modifiers: list[str]
    adjust: list[str]
    categorical: list[str]
    domain: str
    weight: str
    target: str | None = None
    exposure_by: list[str] = field(default_factory=list)
    modifier_by: list[str] = field(default_factory=list)

    def __post_init__(self):
        if self.target is None:
            self.target = self.modifiers[0]
        if self.target not in self.modifiers:
            raise ValueError(f"target {self.target} が modifiers に含まれていません")
        bad = [c for c in self.exposure_by if c not in self.adjust or c not in self.categorical]
        if bad:
            raise ValueError(f"exposure_by は adjust の中のカテゴリ変数にしてください: {bad}")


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
    exposure_by_matrix: np.ndarray   # 曝露と掛ける調整変数のダミー（exposure_by。曝露を掛ける前）
    modifier_by_dummies: dict        # modifier_by の変数ごとのダミー（修飾因子・曝露を掛ける前）
    interaction_codes: dict = field(default_factory=dict)   # exposure_by・modifier_by の変数の (番号, 水準)。診断用
    column_names: list[str] = field(default_factory=list)
    adjust_counts: pd.DataFrame | None = None   # 調整変数の各水準の人数（重みなし。診断用）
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
        # 曝露 × 調整変数（年齢区分）。曝露を書き換えるとこの項も変わる。本人の年齢区分は書き換えない
        parts.append(self.exposure_by_matrix * e[:, None])
        # 修飾因子 × modifier_by と 曝露 × 修飾因子 × modifier_by（感度分析8）
        for m in self.spec.modifiers:
            for b in self.spec.modifier_by:
                inter = _row_products(dummies[m], self.modifier_by_dummies[b])
                parts.append(inter)
                parts.append(inter * e[:, None])
        parts.append(self.adjust_matrix)
        return np.hstack(parts)


def _row_products(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """2つのダミー行列の列のすべての組の積（a の列ごとに b の列を並べる）"""
    return (a[:, :, None] * b[:, None, :]).reshape(len(a), -1)


def _dummies(df: pd.DataFrame, sub: pd.DataFrame, col: str) -> tuple[np.ndarray, list]:
    """データ全体の水準で、部分集団の人のダミー（最初の水準を基準）と水準のラベルを作る"""
    levels = _levels(df[col])
    codes = pd.Categorical(sub[col], categories=levels).codes
    mat = np.column_stack([(codes == j).astype(float) for j in range(1, len(levels))])
    return mat, levels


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
    used = list(dict.fromkeys([spec.outcome, spec.exposure, spec.weight] + spec.modifiers
                              + spec.adjust + spec.modifier_by))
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

    eb_blocks, eb_names = [], []
    for col in spec.exposure_by:
        mat, levels = _dummies(df, sub, col)
        eb_blocks.append(mat)
        eb_names += [f"{spec.exposure}:{col}[{lv}]" for lv in levels[1:]]
    exposure_by_matrix = np.hstack(eb_blocks) if eb_blocks else np.zeros((len(sub), 0))

    modifier_by_dummies, mb_levels = {}, {}
    for b in spec.modifier_by:
        modifier_by_dummies[b], mb_levels[b] = _dummies(df, sub, b)

    col_names = ["Intercept", spec.exposure]
    for m in spec.modifiers:
        col_names += [f"{m}[{lv}]" for lv in modifier_levels[m][1:]]
    for m in spec.modifiers:
        col_names += [f"{spec.exposure}:{m}[{lv}]" for lv in modifier_levels[m][1:]]
    col_names += eb_names
    for m in spec.modifiers:
        for b in spec.modifier_by:
            pairs = [f"{m}[{lm}]:{b}[{lb}]" for lm in modifier_levels[m][1:] for lb in mb_levels[b][1:]]
            col_names += pairs
            col_names += [f"{spec.exposure}:{x}" for x in pairs]
    col_names += names

    adjust_counts = pd.DataFrame(
        [(col, lv, int(n)) for col in spec.adjust
         for lv, n in sub[col].value_counts().sort_index().items()],
        columns=["変数", "水準", "人数"])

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
        exposure_by_matrix=exposure_by_matrix,
        modifier_by_dummies=modifier_by_dummies,
        interaction_codes={c: (pd.Categorical(sub[c], categories=_levels(df[c])).codes.astype(int), _levels(df[c]))
                           for c in spec.exposure_by + spec.modifier_by},
        column_names=col_names,
        adjust_counts=adjust_counts,
    )


# ---------------------------------------------------------------------------
# 当てはめと標準化
# ---------------------------------------------------------------------------

@dataclass
class FitResult:
    beta: np.ndarray
    n_iter: int
    converged: bool


def fit_logistic_detail(X: np.ndarray, y: np.ndarray, w: np.ndarray,
                        tol: float = 1e-10, max_iter: int = 50,
                        start: np.ndarray | None = None) -> FitResult:
    """重み付きロジスティック回帰（ニュートン法）。重みが0の行は寄与しない

    収束しなくても例外にせず、最後の β と「収束しなかった」ことを返す（診断用）。
    分離が起きると係数が発散して予測値が0か1に張り付き、ヘッセ行列が特異になることがある。
    その場合も「収束しなかった」として、その時点の β を返す。
    start: 初期値（ブートストラップでは元の推定値から始めて反復を減らす。収束先は変わらない）
    """
    beta = np.zeros(X.shape[1]) if start is None else start.copy()
    for it in range(1, max_iter + 1):
        p = expit(X @ beta)
        grad = X.T @ (w * (y - p))
        H = (X * (w * p * (1 - p))[:, None]).T @ X
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            return FitResult(beta, it, False)
        beta += step
        if np.max(np.abs(step)) < tol:
            return FitResult(beta, it, True)
    return FitResult(beta, max_iter, False)


def fit_logistic(X: np.ndarray, y: np.ndarray, w: np.ndarray,
                 tol: float = 1e-10, max_iter: int = 50,
                 start: np.ndarray | None = None) -> np.ndarray:
    """fit_logistic_detail と同じ。収束しなければ例外にする（ブートストラップ・線形化用）"""
    fit = fit_logistic_detail(X, y, w, tol, max_iter, start)
    if not fit.converged:
        raise RuntimeError("ロジスティック回帰が収束しませんでした")
    return fit.beta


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
    diagnostics: "Diagnostics | None" = None   # estimate() のときだけ付く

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


def estimate(df: pd.DataFrame, spec: ModelSpec, outcome_counts: bool = True) -> EstimationResult:
    """データ（全回答者）と列名の組から、Δ(a)・IC と補助の指標を求める

    推定の診断（diagnose）を計算して結果に付け、警告の条件に当たれば EstimationWarning を出す。
    診断は結果を変えない。収束しなかったときも例外にせず、警告を出して最後の値で結果を返す
    （使う側が診断を読んで判断する）。
    outcome_counts: 診断に「群 × 曝露ごとのアウトカム別の人数」を含めるか
    """
    prep = prepare(df, spec)
    fit = fit_logistic_detail(prep.design(), prep.y, prep.w)
    res = standardize(prep, fit.beta)
    res.diagnostics = diagnose(prep, fit, outcome_counts=outcome_counts)
    for msg in res.diagnostics.warnings:
        warnings.warn(msg, EstimationWarning, stacklevel=2)
    return res


def estimate_prepared(prep: Prepared, w: np.ndarray | None = None,
                      start: np.ndarray | None = None) -> EstimationResult:
    """準備済みの配列で推定する。w を渡すと重みを置き換える（ブートストラップ用）"""
    w = prep.w if w is None else w
    beta = fit_logistic(prep.design(), prep.y, w, start=start)
    return standardize(prep, beta, w)


# ---------------------------------------------------------------------------
# 推定の診断（設計シート9-5: 本番の推定で毎回確かめて報告する）
# ---------------------------------------------------------------------------

class EstimationWarning(UserWarning):
    """推定の診断で警告の条件に当たったとき"""


@dataclass
class Diagnostics:
    converged: bool
    n_iter: int
    max_abs_coef: float
    max_abs_coef_name: str
    max_se: float
    max_se_name: str
    cell_counts: pd.DataFrame       # モデルに項がある群 × 曝露ごとの人数（とアウトカム別の人数）
    adjust_counts: pd.DataFrame     # 調整変数の各水準の人数
    warnings: list[str]

    def report(self) -> list[str]:
        """Markdown の行"""
        lines = [
            f"- 収束: {'した' if self.converged else '**しなかった**'}（繰り返し {self.n_iter}回）",
            f"- 係数の絶対値の最大: {self.max_abs_coef:.3f}（{self.max_abs_coef_name}）",
            f"- 標準誤差（サンドイッチ型の目安）の最大: {self.max_se:.3f}（{self.max_se_name}）",
            f"- 調整変数の水準の人数の最小: {self.adjust_counts['人数'].min():,}"
            f"（{self.adjust_counts.loc[self.adjust_counts['人数'].idxmin(), '変数']} = "
            f"{self.adjust_counts.loc[self.adjust_counts['人数'].idxmin(), '水準']}）",
            "- 群 × 曝露ごとの人数（修飾因子、曝露と掛ける調整変数など、モデルに項がある組み合わせ）:",
            "",
            "| " + " | ".join(self.cell_counts.columns) + " |",
            "|" + "---|" * len(self.cell_counts.columns),
        ]
        for row in self.cell_counts.itertuples(index=False):
            lines.append("| " + " | ".join(str(v) for v in row) + " |")
        lines.append("")
        if self.warnings:
            lines += ["- **警告:**"] + [f"  - {m}" for m in self.warnings]
        else:
            lines.append("- 警告: なし")
        return lines


def _sandwich_se(prep: Prepared, beta: np.ndarray) -> np.ndarray:
    """係数の標準誤差の目安（重み付きのサンドイッチ型。サーベイデザインは考慮しない）

    分離の兆候を見るためだけに使い、信頼区間には使わない（信頼区間は src/variance.py）。
    ヘッセ行列が特異なら全て inf を返す。
    """
    X = prep.design()
    p = expit(X @ beta)
    H = (X * (prep.w * p * (1 - p))[:, None]).T @ X
    U = X * (prep.w * (prep.y - p))[:, None]
    try:
        Hinv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return np.full(len(beta), np.inf)
    V = Hinv @ (U.T @ U) @ Hinv
    with np.errstate(invalid="ignore"):
        se = np.sqrt(np.diag(V))
    return np.where(np.isfinite(se), se, np.inf)


def diagnose(prep: Prepared, fit: FitResult, outcome_counts: bool = True) -> Diagnostics:
    """収束・分離の兆候・各群の人数・調整変数の水準の人数を確かめる（結果は変えない）

    outcome_counts=True のときは、群 × 曝露ごとにアウトカムが1の人・0の人の人数も数える。
    本物のアウトカムで実行すると、アウトカムと修飾因子・曝露を組み合わせた集計になる点に注意。
    """
    from src.config import DIAG_MAX_ABS_COEF, DIAG_MAX_SE, DIAG_MIN_CELL

    names = prep.column_names
    beta = fit.beta
    i_coef = int(np.argmax(np.abs(beta)))
    se = _sandwich_se(prep, beta)
    i_se = int(np.argmax(se))
    se_name = names[i_se] if np.isfinite(se).any() else "全係数（ヘッセ行列が特異で計算できない）"
    msgs = []
    if not fit.converged:
        msgs.append(f"ロジスティック回帰が収束しませんでした（繰り返し {fit.n_iter}回）")
    if abs(beta[i_coef]) > DIAG_MAX_ABS_COEF:
        msgs.append(f"係数の絶対値が {DIAG_MAX_ABS_COEF:g} を超えています: "
                    f"{names[i_coef]} = {beta[i_coef]:.2f}（分離の兆候）")
    if se[i_se] > DIAG_MAX_SE:
        msgs.append(f"標準誤差が {DIAG_MAX_SE:g} を超えています: "
                    f"{se_name} = {se[i_se]:.2f}（分離の兆候）")

    # 人数を数える組み合わせ: 修飾因子 × 曝露、曝露と掛ける調整変数 × 曝露（年齢区分）、
    # 修飾因子 × modifier_by × 曝露（感度分析8）。どれもモデルに項がある組み合わせ
    groups = []
    for m in prep.spec.modifiers:
        for j, lv in enumerate(prep.modifier_levels[m]):
            groups.append((m, str(lv), prep.modifier_codes[m] == j))
    for c in prep.spec.exposure_by:
        codes, levels = prep.interaction_codes[c]
        for j, lv in enumerate(levels):
            groups.append((c, str(lv), codes == j))
    for m in prep.spec.modifiers:
        for b in prep.spec.modifier_by:
            codes, levels = prep.interaction_codes[b]
            for j, lm in enumerate(prep.modifier_levels[m]):
                for k, lb in enumerate(levels):
                    groups.append((f"{m} × {b}", f"{lm} × {lb}", (prep.modifier_codes[m] == j) & (codes == k)))
    rows = []
    e = prep.exposure
    for name, lv, g in groups:
        for x in (0, 1):
            mask = g & (e == x)
            row = {"区分": name, "群": lv, "曝露": x, "人数": int(mask.sum())}
            if outcome_counts:
                row["アウトカム1"] = int((prep.y[mask] == 1).sum())
                row["アウトカム0"] = int((prep.y[mask] == 0).sum())
            rows.append(row)
    cells = pd.DataFrame(rows)
    count_cols = ["人数"] + (["アウトカム1", "アウトカム0"] if outcome_counts else [])
    for row in cells.itertuples(index=False):
        for c in count_cols:
            n = getattr(row, c)
            if n < DIAG_MIN_CELL:
                msgs.append(f"{row.区分} = {row.群}、曝露 = {row.曝露} の{c}の人数が "
                            f"{n}人（{DIAG_MIN_CELL}人未満）")

    adj = prep.adjust_counts
    for row in adj[adj["人数"] < DIAG_MIN_CELL].itertuples(index=False):
        msgs.append(f"調整変数 {row.変数} = {row.水準} の人数が {row.人数}人（{DIAG_MIN_CELL}人未満）")

    return Diagnostics(
        converged=fit.converged, n_iter=fit.n_iter,
        max_abs_coef=float(abs(beta[i_coef])), max_abs_coef_name=names[i_coef],
        max_se=float(se[i_se]), max_se_name=se_name,
        cell_counts=cells, adjust_counts=adj, warnings=msgs,
    )


def main_spec(outcome: str) -> ModelSpec:
    """主解析の列名の組（設計シート6-2）。outcome はステップ5でアウトカムの列名を渡す

    受診 ~ うつ病歴 × ACE 4群 + うつ病歴 × 年齢区分 + 年齢 + 性別 + 人種 + 州 + 慢性疾患8項目
    （「うつ病歴 × 年齢区分」は 2026-10-20 に追加。設計シート9-5）
    """
    from src.config import (
        EXPOSURE, ADJUSTMENT_VARS, AGE_GROUP_COL, MAIN_ANALYSIS_FLAG, WEIGHT_FINAL,
        EXPOSURE_BY_ADJUST,
    )
    return ModelSpec(
        outcome=outcome,
        exposure=EXPOSURE,
        modifiers=["ace_group"],
        adjust=list(ADJUSTMENT_VARS),
        categorical=[AGE_GROUP_COL, "_SEX", "_IMPRACE", "_STATE"],
        domain=MAIN_ANALYSIS_FLAG,
        weight=WEIGHT_FINAL,
        exposure_by=list(EXPOSURE_BY_ADJUST),
    )


def subscore_spec(outcome: str, target: str) -> ModelSpec:
    """下位スコアの副解析の列名の組（設計シート6-5）

    受診 ~ うつ病歴 × 虐待3群 + うつ病歴 × 機能不全3群 + うつ病歴 × 年齢区分 + 調整変数
    target: IC を求める下位スコア（"ace_abuse_group" か "ace_household_group"）。もう一方は観測値のまま
    """
    from dataclasses import replace
    from src.config import ACE_SUBSCORES
    modifiers = [f"{k}_group" for k in ACE_SUBSCORES]   # ace_abuse_group・ace_household_group
    return replace(main_spec(outcome), modifiers=modifiers, target=target)


def sa8_spec(outcome: str) -> ModelSpec:
    """感度分析8の列名の組（設計シート9-2）: 主解析に「うつ病歴 × ACE群 × 年齢3区分」を加える

    3次の項に合わせて「ACE群 × 年齢3区分」も入れる。年齢3区分の主効果と「うつ病歴 × 年齢3区分」は、
    年齢区分（13区分）の主効果と「うつ病歴 × 年齢区分」に含まれるので入れない
    """
    from dataclasses import replace
    from src.config import AGE_GROUP3_COL
    return replace(main_spec(outcome), modifier_by=[AGE_GROUP3_COL])
