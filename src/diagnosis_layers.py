"""
追加解析1: うつ病の診断歴 × 現在の症状 の4群比較（docs/addendum_plan_diagnosis.md 2節）

主解析の Δ（診断歴の有無による受診率の差）には、うつ病の状態そのものによる差と、
「診断と受診を結ぶ道」（A: 診断 → 受診、B: 受診 → 診断、C: 受診習慣 → 両方）が混ざる。
現在の症状（過去30日のメンタル不良14日以上）を一緒に入れて、

- 診断の層（症状あり）: 全員を「症状あり」に揃えたときの、診断歴あり − なし
- 症状の層（診断なし）: 全員を「診断なし」に揃えたときの、症状あり − なし

を、主解析と同じ標準化（g-formula）で求める（調整変数の構成は解析対象全体に揃える）。
A・B・C のどれによる差かは分けられない。症状の層は「診断を受けていない」ことで人を選んでいる
（診断を受けていないことは症状と受診習慣の両方の結果）ので、状態そのものの差とは読まない。

追加解析2の k の目安には、診断の層（症状あり）を「症状のある人の構成」に揃えて平均したもの
（diag_sym1_sympop）を使う。k は「うつ病にかかった人の中での」差なので、構成をそれに近づけるため。

モデル（サーベイウェイト付きのロジスティック回帰）:
  受診 ~ 診断歴 × 症状 × ACE 4群 + 診断歴 × 年齢区分 + 症状 × 年齢区分
         + 年齢区分 + 性別 + 人種 + 州 + 慢性疾患8項目
- 「診断歴 × 症状 × ACE 4群」は4群 × ACE 4群の16の組を自由に表す（層の大きさが ACE 群で違ってよい）
- 「診断歴 × 年齢区分」は主解析の規則（設計シート6-2・9-5）。「症状 × 年齢区分」は感度分析4と同じ扱い

標準化: 解析対象 D' の全員の診断歴 d・症状 s・ACE 群 a を書き換えた予測受診率の重み付き平均
  μ(d, s, a) = Σ_{i∈D'} w_i p̂_i(診断歴=d, 症状=s, ACE=a) / Σ_{i∈D'} w_i
  「全体」は ACE 群を書き換えず観測値のまま（D' の実際の ACE の構成）で平均する。
  調整変数は本人の値のまま。主解析と同じく、ACE 群ごとの値は D' 全体の構成に揃える。

守ること（主解析と同じ）:
- データは ACE実施州の全回答者を渡し、解析対象は印の列（in_layer_analysis）で部分集団として扱う
- 重みは抽出ウェイト。標準誤差は線形化（gformula.py）で、デザインは全回答者で指定する
"""
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from src.config import (
    MAIN_ANALYSIS_FLAG, LAYER_ANALYSIS_FLAG, LAYER_SYMPTOM_COL, RANDOM_SEED,
    DIAG_MAX_ABS_COEF, DIAG_MAX_SE, DIAG_MIN_CELL,
)
from src.estimation import (
    Diagnostics, FitResult, Prepared, prepare, main_spec, fit_logistic_detail, fit_logistic,
    _sandwich_se,
)
from src.gformula import mean_influence, standardized_means, design_se
from src.variance import SurveyDesign, rao_wu_factors

ALL = "全体"
GROUPS = {
    (0, 0): "診断なし・症状なし",
    (0, 1): "診断なし・症状あり",
    (1, 0): "診断あり・症状なし",
    (1, 1): "診断あり・症状あり",
}
# (キー, 名前, 比べる群, 基準の群)。最初の2つが主に見る比較（計画書2-5）
CONTRASTS = [
    ("diag_sym1", "診断の層（症状あり）", (1, 1), (0, 1)),
    ("sym_diag0", "症状の層（診断なし）", (0, 1), (0, 0)),
    ("diag_sym0", "診断の層（症状なし）", (1, 0), (0, 0)),
    ("sym_diag1", "症状の層（診断あり）", (1, 1), (1, 0)),
]
PRIMARY = ("diag_sym1", "sym_diag0")
# 追加解析2の k の目安: 診断の層（症状あり）を、症状のある人の構成に揃えて平均したもの（全体のみ）
SYMPOP = ("diag_sym1_sympop", "診断の層（症状あり、症状のある人の構成）")


def add_layer_flag(df: pd.DataFrame) -> pd.DataFrame:
    """追加解析1の解析対象の印を作る: 主解析の対象のうち、現在の症状も有効な人（行は削らない）"""
    df[LAYER_ANALYSIS_FLAG] = df[MAIN_ANALYSIS_FLAG].astype(bool) & df[LAYER_SYMPTOM_COL].notna()
    return df


# ---------------------------------------------------------------------------
# モデルの指定と計画行列
# ---------------------------------------------------------------------------

def layer_base_spec(outcome: str):
    """主解析と同じ列名の組で、解析対象だけを追加解析1の印にしたもの（調整変数・年齢との交互作用は同じ）"""
    return replace(main_spec(outcome), domain=LAYER_ANALYSIS_FLAG)


@dataclass
class LayerPrepared:
    """追加解析1の当てはめ・標準化用の配列。主解析の部品（estimation.prepare）の上に症状の列を足す"""
    base: Prepared
    sym: np.ndarray
    column_names: list
    _cache: dict = field(default_factory=dict, repr=False)

    @property
    def y(self):
        return self.base.y

    @property
    def w(self):
        return self.base.w

    @property
    def index(self):
        return self.base.index

    @property
    def dx(self):
        return self.base.exposure

    @property
    def ace_codes(self):
        return self.base.modifier_codes[self.base.spec.target]

    @property
    def ace_levels(self):
        return self.base.modifier_levels[self.base.spec.target]

    def design(self, dx=None, sym=None, ace=None) -> np.ndarray:
        """計画行列。dx・sym は 0/1 で全員を書き換え、ace は水準の番号で全員を書き換える（None は観測値）"""
        key = (dx, sym, ace)
        if key not in self._cache:
            self._cache[key] = self._build(dx, sym, ace)
        return self._cache[key]

    def _build(self, dx, sym, ace) -> np.ndarray:
        b = self.base
        n = len(b.y)
        d = b.exposure if dx is None else np.full(n, float(dx))
        s = self.sym if sym is None else np.full(n, float(sym))
        codes = self.ace_codes if ace is None else np.full(n, int(ace))
        k = len(self.ace_levels)
        A = np.column_stack([(codes == j).astype(float) for j in range(1, k)])
        ds = d * s
        age = b.exposure_by_matrix          # 年齢区分のダミー（診断歴・症状を掛ける前）
        parts = [np.ones((n, 1)), d[:, None], s[:, None], ds[:, None],
                 A, A * d[:, None], A * s[:, None], A * ds[:, None],
                 age * d[:, None], age * s[:, None], b.adjust_matrix]
        return np.hstack(parts)


def prepare_layers(df: pd.DataFrame, outcome: str) -> LayerPrepared:
    if LAYER_ANALYSIS_FLAG not in df.columns:
        raise ValueError(f"{LAYER_ANALYSIS_FLAG} の列がありません。add_layer_flag(df) を先に呼んでください")
    base = prepare(df, layer_base_spec(outcome))
    sym = df.loc[base.index, LAYER_SYMPTOM_COL]
    if sym.isna().any() or not sym.isin([0, 1]).all():
        raise ValueError(f"解析対象の中で {LAYER_SYMPTOM_COL} に欠損か 0/1 以外の値があります")
    spec = base.spec
    dx, s, t = spec.exposure, LAYER_SYMPTOM_COL, spec.target
    lv = [str(x) for x in base.modifier_levels[t][1:]]
    by = spec.exposure_by[0]
    age_names = [n.split(":", 1)[1] for n in base.column_names if n.startswith(f"{dx}:{by}[")]
    adj_names = base.column_names[len(base.column_names) - base.adjust_matrix.shape[1]:]
    names = (["Intercept", dx, s, f"{dx}:{s}"]
             + [f"{t}[{x}]" for x in lv] + [f"{dx}:{t}[{x}]" for x in lv]
             + [f"{s}:{t}[{x}]" for x in lv] + [f"{dx}:{s}:{t}[{x}]" for x in lv]
             + [f"{dx}:{a}" for a in age_names] + [f"{s}:{a}" for a in age_names] + adj_names)
    lp = LayerPrepared(base=base, sym=sym.astype(float).to_numpy(), column_names=names)
    if lp.design().shape[1] != len(names):
        raise RuntimeError("計画行列の列数と列名の数が合いません")
    return lp


# ---------------------------------------------------------------------------
# 推定量の定義（標準化した平均の線形結合）
# ---------------------------------------------------------------------------

def mean_keys(lp: LayerPrepared) -> list:
    """標準化した平均の名前: (診断歴, 症状, ACE)。ACE は ALL（観測値のまま）か水準の番号"""
    aces = [ALL] + list(range(len(lp.ace_levels)))
    return [(d, s, a) for a in aces for (d, s) in GROUPS]


def counterfactual_designs(lp: LayerPrepared) -> dict:
    return {(d, s, a): lp.design(d, s, None if a == ALL else a) for (d, s, a) in mean_keys(lp)}


def estimand_matrix(lp: LayerPrepared) -> tuple[list, np.ndarray]:
    """推定量の名前と、平均（mean_keys の順）に掛ける係数の行列

    名前: ("rate", 群, ACE)・(比較のキー, ACE)・(比較のキー, "IC")。
    ACE は "全体" か水準のラベル。IC は ACE 4以上 − ACE 0。
    """
    keys = mean_keys(lp)
    pos = {k: i for i, k in enumerate(keys)}
    levels = lp.ace_levels
    aces = [(ALL, ALL)] + [(j, str(lv)) for j, lv in enumerate(levels)]
    names, rows = [], []

    def vec(pairs):
        v = np.zeros(len(keys))
        for k, c in pairs:
            v[pos[k]] += c
        return v

    for a, label in aces:
        for g, gname in GROUPS.items():
            names.append(("rate", gname, label))
            rows.append(vec([((*g, a), 1.0)]))
    for ckey, _, g1, g0 in CONTRASTS:
        for a, label in aces:
            names.append((ckey, label))
            rows.append(vec([((*g1, a), 1.0), ((*g0, a), -1.0)]))
        top, ref = len(levels) - 1, 0
        names.append((ckey, "IC"))
        rows.append(vec([((*g1, top), 1.0), ((*g0, top), -1.0), ((*g1, ref), -1.0), ((*g0, ref), 1.0)]))
    return names, np.vstack(rows)


@dataclass
class LayerResult:
    outcome: str
    n: int
    levels: list
    estimates: pd.Series            # 推定量の名前（タプル）→ 値
    se_lin: pd.Series
    se_boot: pd.Series | None
    beta: np.ndarray
    column_names: list
    diagnostics: Diagnostics
    n_boot_fail: int = 0            # 当てはめに失敗したブートストラップの繰り返しの数

    def contrast_table(self, z: float, keys=None) -> pd.DataFrame:
        """比較ごと × ACE（全体・各群・IC）の表（ポイント、97.5%区間）"""
        keys = keys or [c[0] for c in CONTRASTS]
        rows = []
        for ckey, cname, _, _ in CONTRASTS:
            if ckey not in keys:
                continue
            for a in [ALL] + [str(lv) for lv in self.levels] + ["IC"]:
                est, se = self.estimates[(ckey, a)], self.se_lin[(ckey, a)]
                row = {"比較": cname, "ACE": a, "推定値": 100 * est,
                       "下限": 100 * (est - z * se), "上限": 100 * (est + z * se), "標準誤差": 100 * se}
                if self.se_boot is not None:
                    row["比（ブートストラップ/線形化）"] = self.se_boot[(ckey, a)] / se
                rows.append(row)
        return pd.DataFrame(rows)


def _sympop_designs(lp: LayerPrepared) -> dict:
    """症状のある人の構成で平均する比較の計画行列（ACE は観測値のまま）"""
    return {(1, 1): lp.design(1, 1, None), (0, 1): lp.design(0, 1, None)}


def _point_and_influence(lp: LayerPrepared, beta: np.ndarray, y: np.ndarray | None = None):
    """全推定量の値と、人ごとの寄与（部分集団の人 × 推定量）。y を渡せばそのアウトカムで寄与を計算する（検証用）"""
    X, w = lp.design(), lp.w
    y = lp.y if y is None else y
    keys = mean_keys(lp)
    names, C = estimand_matrix(lp)
    means, z = mean_influence(X, y, w, beta, counterfactual_designs(lp))
    est = C @ np.array([means[k] for k in keys])
    Z = np.column_stack([z[k] for k in keys]) @ C.T
    ms, zs = mean_influence(X, y, w, beta, _sympop_designs(lp), avg_w=w * lp.sym)
    names = names + [(SYMPOP[0], ALL)]
    est = np.append(est, ms[(1, 1)] - ms[(0, 1)])
    Z = np.column_stack([Z, zs[(1, 1)] - zs[(0, 1)]])
    return names, est, Z


def _point_only(lp: LayerPrepared, beta: np.ndarray, w: np.ndarray, C: np.ndarray, keys: list) -> np.ndarray:
    """ブートストラップ用: 重み w での全推定量の値（寄与は計算しない）"""
    m = standardized_means(counterfactual_designs(lp), beta, w)
    ms = standardized_means(_sympop_designs(lp), beta, w * lp.sym)
    return np.append(C @ np.array([m[k] for k in keys]), ms[(1, 1)] - ms[(0, 1)])


def estimate_layers(df: pd.DataFrame, outcome: str, design: SurveyDesign,
                    B: int = 0, seed: int = RANDOM_SEED,
                    outcome_counts: bool = True) -> LayerResult:
    """追加解析1の推定。線形化の標準誤差を必ず求め、B > 0 なら Rao-Wu ブートストラップでも求める

    ブートストラップの繰り返しのどれかで当てはめが失敗しても、点推定と線形化の結果は失わない
    （失敗した繰り返しは数えて除き、n_boot_fail に記録する）。
    """
    lp = prepare_layers(df, outcome)
    X, y, w = lp.design(), lp.y, lp.w
    fit = fit_logistic_detail(X, y, w)
    names, est, Z = _point_and_influence(lp, fit.beta)
    se = design_se(Z, lp.index, design)
    idx = pd.Index(names, tupleize_cols=False)
    se_boot, n_fail = None, 0
    if B > 0:
        se_boot, n_fail = bootstrap_layers(lp, fit.beta, design, B, seed)
        se_boot = pd.Series(se_boot, index=idx)
    return LayerResult(
        outcome=outcome, n=int((w > 0).sum()), levels=[str(l) for l in lp.ace_levels],
        estimates=pd.Series(est, index=idx), se_lin=pd.Series(se, index=idx), se_boot=se_boot,
        beta=fit.beta, column_names=lp.column_names,
        diagnostics=diagnose_layers(lp, fit, outcome_counts=outcome_counts), n_boot_fail=n_fail,
    )


def bootstrap_layers(lp: LayerPrepared, beta: np.ndarray, design: SurveyDesign,
                     B: int, seed: int = RANDOM_SEED) -> tuple[np.ndarray, int]:
    """Rao-Wu ブートストラップの標準誤差（全推定量）と、失敗した繰り返しの数"""
    X, y, w = lp.design(), lp.y, lp.w
    keys = mean_keys(lp)
    _, C = estimand_matrix(lp)
    pos = design.index.get_indexer(lp.index)
    rng = np.random.default_rng(seed)
    reps, n_fail = [], 0
    for _ in range(B):
        wb = w * rao_wu_factors(design, rng)[pos]
        try:
            bb = fit_logistic(X, y, wb, start=beta)
        except (RuntimeError, np.linalg.LinAlgError):
            n_fail += 1
            continue
        reps.append(_point_only(lp, bb, wb, C, keys))
    reps = np.array(reps)
    se = reps.std(axis=0, ddof=1) if len(reps) > 1 else np.full(C.shape[0] + 1, np.nan)
    return se, n_fail


# ---------------------------------------------------------------------------
# 推定の診断（主解析の diagnose と同じ基準。設計シート9-5）
# ---------------------------------------------------------------------------

def diagnose_layers(lp: LayerPrepared, fit: FitResult, outcome_counts: bool = True) -> Diagnostics:
    """収束・分離の兆候・モデルに項がある組み合わせごとの人数を確かめる（結果は変えない）

    組み合わせ: 診断歴 × 症状 × ACE 群（16）、年齢区分 × 診断歴、年齢区分 × 症状
    """
    names, beta = lp.column_names, fit.beta
    i_coef = int(np.argmax(np.abs(beta)))
    se = _sandwich_se(lp, beta)
    i_se = int(np.argmax(se))
    se_name = names[i_se] if np.isfinite(se).any() else "全係数（ヘッセ行列が特異で計算できない）"
    msgs = []
    if not fit.converged:
        msgs.append(f"ロジスティック回帰が収束しませんでした（繰り返し {fit.n_iter}回）")
    if abs(beta[i_coef]) > DIAG_MAX_ABS_COEF:
        msgs.append(f"係数の絶対値が {DIAG_MAX_ABS_COEF:g} を超えています: {names[i_coef]} = {beta[i_coef]:.2f}")
    if se[i_se] > DIAG_MAX_SE:
        msgs.append(f"標準誤差が {DIAG_MAX_SE:g} を超えています: {se_name} = {se[i_se]:.2f}")

    groups = []
    for j, lv in enumerate(lp.ace_levels):
        for (d, s), gname in GROUPS.items():
            groups.append(("診断歴 × 症状 × ACE群", f"{gname} × ACE {lv}",
                           (lp.dx == d) & (lp.sym == s) & (lp.ace_codes == j)))
    codes, levels = lp.base.interaction_codes[lp.base.spec.exposure_by[0]]
    for j, lv in enumerate(levels):
        for x in (0, 1):
            groups.append(("年齢区分 × 診断歴", f"{lv} × 診断歴{x}", (codes == j) & (lp.dx == x)))
            groups.append(("年齢区分 × 症状", f"{lv} × 症状{x}", (codes == j) & (lp.sym == x)))
    rows = []
    for kind, label, mask in groups:
        row = {"区分": kind, "群": label, "人数": int(mask.sum())}
        if outcome_counts:
            row["アウトカム1"] = int((lp.y[mask] == 1).sum())
            row["アウトカム0"] = int((lp.y[mask] == 0).sum())
        rows.append(row)
    cells = pd.DataFrame(rows)
    for c in ["人数"] + (["アウトカム1", "アウトカム0"] if outcome_counts else []):
        for r in cells[cells[c] < DIAG_MIN_CELL].itertuples(index=False):
            msgs.append(f"{r.区分} = {r.群} の{c}の人数が {getattr(r, c)}人（{DIAG_MIN_CELL}人未満）")
    adj = lp.base.adjust_counts
    for r in adj[adj["人数"] < DIAG_MIN_CELL].itertuples(index=False):
        msgs.append(f"調整変数 {r.変数} = {r.水準} の人数が {r.人数}人（{DIAG_MIN_CELL}人未満）")
    return Diagnostics(
        converged=fit.converged, n_iter=fit.n_iter,
        max_abs_coef=float(abs(beta[i_coef])), max_abs_coef_name=names[i_coef],
        max_se=float(se[i_se]), max_se_name=se_name,
        cell_counts=cells, adjust_counts=adj, warnings=msgs,
    )
