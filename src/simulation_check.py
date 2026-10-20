"""
模擬データでの検証（ステップ4b）: 推定の手順と信頼区間の求め方を、答えがわかっているデータで確かめる

本物のデータの構造（調整変数・うつ病歴・ACE群・重み・層・PSU）はそのまま使い、
アウトカムだけを既知の係数のロジスティックモデルから作った模擬アウトカムに置き換える。
**本物のアウトカム（CHECKUP1・FLUSHOT7）は読み込まない**（分析用データセットを読むときに
列そのものを落とす）。

確かめること:
  1. 推定値が本当の答えを取り戻すか（模擬アウトカムを200回作り直す）
  2. 部分集団推定と、先に絞った場合の点推定が一致するか
  3. 方法B（線形化）の97.5%信頼区間の被覆率（1と同じ200回）
  4. 方法A（Rao-Wu、B = 500）・方法B・方法C（R survey）の標準誤差が揃うか
  5. 方法Aを「先に絞ってから選び直す」やり方で計算したときの標準誤差の違い（説明用。
     ステップ4bで実施し、ステップ5a追加指示では省いた。RUN_CHECK5 で切り替える）
  6. 方法A（B = 500）の計算時間
  7. 参考: 元のモデル・新しいモデル（主解析）・感度分析8 のモデルの線形化の標準誤差（1と同じ200回）

ステップ5a追加指示（2026-10-20）で、主解析のモデルに「うつ病歴 × 年齢区分」を加えた
（設計シート9-5）。main_spec はこの新しいモデル。模擬アウトカムを作る真のモデルは
ステップ4bと同じ（うつ病歴 × 年齢区分 の係数は0）で、前提と同じ形のまま。

実行: python -m src.simulation_check   結果: outputs/simulation/
"""
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.optimize import fsolve
from scipy.special import expit
from scipy.stats import norm

from src.config import (
    ANALYSIS_DATA, OUTCOMES, PROJECT_ROOT, RANDOM_SEED, STRATUM_COLLAPSED,
    MAIN_ANALYSIS_FLAG,
)
from dataclasses import replace

from src.estimation import main_spec, sa8_spec, prepare, estimate, estimate_prepared, standardize
from src.survey_design import collapse_singleton_strata
from src.variance import make_design, linearization_se, rao_wu_bootstrap, r_survey_se

OUT_DIR = PROJECT_ROOT / "outputs" / "simulation"
SIM_OUTCOME = "sim_y"
N_REPS = 200          # 確かめること1・3
N_SE_REPS = 1         # 確かめること4（ステップ4bは5回。追加指示で1回に）
RUN_CHECK5 = False    # 確かめること5（ステップ4bの結果は docs/implementation_notes.md に記録）
B_BOOT = 500
CI_LEVEL = 0.975      # Bonferroni 補正した信頼区間（設計シート7-1）
Z = norm.ppf(1 - (1 - CI_LEVEL) / 2)


# ---------------------------------------------------------------------------
# データ（本物のアウトカムを落として読む）
# ---------------------------------------------------------------------------

def load_without_outcomes() -> pd.DataFrame:
    cols = [c for c in pq.read_schema(ANALYSIS_DATA).names if c not in OUTCOMES]
    df = pd.read_parquet(ANALYSIS_DATA, columns=cols)
    assert not set(OUTCOMES) & set(df.columns)
    df[SIM_OUTCOME] = 0.0   # 部分集団の外の人の値は使われない（印で除かれる）
    return df


# ---------------------------------------------------------------------------
# 模擬アウトカムの係数
# ---------------------------------------------------------------------------

# 調整変数の係数（両設定で共通。値は任意に決めたもの）
ADJ_AGE_STEP = 0.08          # 年齢区分が1つ上がるごと
ADJ_FEMALE = 0.3
ADJ_RACE = {2.0: 0.1, 3.0: -0.1, 4.0: -0.2, 5.0: -0.1, 6.0: 0.0}
ADJ_STATE_ALT = 0.1          # 州は番号順に +0.1, −0.1 を交互に
ADJ_CHRONIC = 0.3            # 慢性疾患1つあたり
BETA_ACE = [0.0, -0.1, -0.2, -0.4]   # ACE 0 / 1 / 2-3 / 4以上 の主効果
INT_SHAPE = [0.0, 0.25, 0.5, 1.0]    # 設定1の交互作用の形（4以上の係数 k に掛ける）


@dataclass
class Setting:
    name: str
    target_rate: float
    target_delta0: float
    target_ic: float | None      # None なら交互作用を0にする


SETTINGS = [
    Setting("設定1（CHECKUP1 に似せる）", 0.84, -0.03, -0.05),
    Setting("設定2（FLUSHOT7 に似せる）", 0.46, -0.03, None),
]


def adjustment_beta(names: list[str]) -> dict:
    beta = {}
    state_cols = [n for n in names if n.startswith("_STATE[")]
    for n in names:
        if n.startswith("age_group["):
            beta[n] = ADJ_AGE_STEP * (names.index(n) - names.index(next(x for x in names if x.startswith("age_group["))) + 1)
        elif n.startswith("_SEX["):
            beta[n] = ADJ_FEMALE
        elif n.startswith("_IMPRACE["):
            beta[n] = ADJ_RACE[float(n[len("_IMPRACE["):-1])]
        elif n.startswith("_STATE["):
            beta[n] = ADJ_STATE_ALT * (1 if state_cols.index(n) % 2 == 0 else -1)
        elif n in ("DIABETE4", "CVDINFR4", "CVDCRHD4", "CVDSTRK3",
                   "CHCCOPD3", "ASTHMA3", "CHCKDNY2", "CHCOCNC1"):
            beta[n] = ADJ_CHRONIC
    return beta


def build_beta(prep, b0: float, b_dep: float, k_int: float) -> np.ndarray:
    names = prep.column_names
    beta = np.zeros(len(names))
    beta[names.index("Intercept")] = b0
    beta[names.index(prep.spec.exposure)] = b_dep
    levels = prep.modifier_levels[prep.spec.target]
    for j, lv in enumerate(levels[1:], start=1):
        beta[names.index(f"{prep.spec.target}[{lv}]")] = BETA_ACE[j]
        beta[names.index(f"{prep.spec.exposure}:{prep.spec.target}[{lv}]")] = k_int * INT_SHAPE[j]
    for n, v in adjustment_beta(names).items():
        beta[names.index(n)] = v
    return beta


def calibrate(prep, s: Setting) -> np.ndarray:
    """全体の受診率・Δ(0)・IC が目標になるよう β0・β_dep・交互作用の大きさを解く（真の確率で）"""
    X = prep.design()

    def eqs(v):
        b0, bd, k = v if s.target_ic is not None else (*v, 0.0)
        beta = build_beta(prep, b0, bd, k)
        rate = prep.w @ expit(X @ beta) / prep.w.sum()
        r = standardize(prep, beta)
        out = [rate - s.target_rate, r.delta[r.levels[0]] - s.target_delta0]
        if s.target_ic is not None:
            out.append(r.ic - s.target_ic)
        return out

    start = [np.log(s.target_rate / (1 - s.target_rate)), -0.2] + ([-0.3] if s.target_ic is not None else [])
    sol = fsolve(eqs, start, xtol=1e-12)
    b0, bd, k = sol if s.target_ic is not None else (*sol, 0.0)
    return build_beta(prep, b0, bd, k)


# ---------------------------------------------------------------------------
# 検証
# ---------------------------------------------------------------------------

def simulate_y(df, prep, p_true, rng) -> pd.DataFrame:
    out = df.copy()
    y = np.zeros(len(df))
    pos = df.index.get_indexer(prep.index)
    y[pos] = rng.random(len(p_true)) < p_true
    out[SIM_OUTCOME] = y.astype(float)
    return out


def run() -> list[str]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_without_outcomes()
    spec = main_spec(SIM_OUTCOME)
    # 確かめること7で比べるモデル（新しいモデル = 主解析）
    models = {"元のモデル": replace(spec, exposure_by=[]), "新しいモデル": spec,
              "感度分析8": sa8_spec(SIM_OUTCOME)}
    design = make_design(df)
    prep0 = prepare(df, spec)
    rng = np.random.default_rng(RANDOM_SEED)
    lines = [
        "# 模擬データでの検証（ステップ4b、ステップ5a追加指示で新しいモデルでやり直し）",
        "",
        "`python -m src.simulation_check` で生成。本物のアウトカムは読み込んでいない。",
        f"推定のモデル（主解析）: うつ病歴 × ACE群 + うつ病歴 × 年齢区分 + 調整変数（係数 {len(prep0.column_names)}個）。"
        "模擬アウトカムの真のモデルはステップ4bと同じ（うつ病歴 × 年齢区分 の係数は0）。",
        f"データ: ACE実施州の回答者 {len(df):,}人、部分集団（`{MAIN_ANALYSIS_FLAG}`） {len(prep0.y):,}人。"
        f"層 {len(design.n_h)}（`{STRATUM_COLLAPSED}`）、PSU {design.n_psu:,}。",
        f"信頼区間は {CI_LEVEL:.1%}（z = {Z:.4f}）。",
        "",
        "## 調整変数の係数（両設定で共通、任意に決めた値）",
        "",
        f"- 年齢区分: 1区分上がるごとに +{ADJ_AGE_STEP}（18-24 が基準）",
        f"- 女性: +{ADJ_FEMALE}。人種（白人が基準）: {ADJ_RACE}",
        f"- 州: 番号順に ±{ADJ_STATE_ALT} を交互に（最初の州が基準）",
        f"- 慢性疾患8項目: それぞれ +{ADJ_CHRONIC}",
        f"- ACE の主効果（0 / 1 / 2-3 / 4以上）: {BETA_ACE}",
        "",
    ]
    summary_rows = []
    for s in SETTINGS:
        beta = calibrate(prep0, s)
        names = prep0.column_names
        p_true = expit(prep0.design() @ beta)
        truth = standardize(prep0, beta)
        rate = prep0.w @ p_true / prep0.w.sum()
        coef = {n: round(float(beta[names.index(n)]), 4) for n in names
                if n == "Intercept" or (n.startswith("ADDEPEV3") and ":age_group" not in n)}
        lines += [
            f"## {s.name}",
            "",
            f"- 係数（切片・うつ病歴・交互作用。うつ病歴 × 年齢区分 はすべて0）: {coef}",
            f"- 全体の受診率（真の確率の重み付き平均、部分集団）: {rate:.4f}",
            "- 本当の値（既知の係数と真の確率から、設計シート6-2の式で計算）:",
            "",
            "| ACE群 | Δ(a) | 受診率(うつ病歴=1) | 受診率(うつ病歴=0) |",
            "|---|---|---|---|",
        ]
        for lv in truth.levels:
            lines.append(f"| {lv} | {truth.delta[lv]:.5f} | {truth.mean1[lv]:.4f} | {truth.mean0[lv]:.4f} |")
        lines += ["", f"- 本当の IC: **{truth.ic:.5f}**", ""]

        # 確かめること1・3
        t0 = time.time()
        recs = []
        for r in range(N_REPS):
            d_sim = simulate_y(df, prep0, p_true, rng)
            prep = prepare(d_sim, spec)
            est = estimate_prepared(prep)
            lin = linearization_se(d_sim, spec, design, prep)
            other = {}
            for mname, mspec in models.items():
                if mname == "新しいモデル":
                    continue
                lin_m = linearization_se(d_sim, mspec, design)
                other[f"ic_{mname}"] = lin_m.estimate_ic
                other[f"se_lin_{mname}"] = lin_m.se_ic
            recs.append({"rep": r, "ic": est.ic, "se_lin": lin.se_ic,
                         **{f"delta_{lv}": est.delta[lv] for lv in est.levels},
                         **{f"se_lin_{lv}": lin.se_delta[lv] for lv in est.levels}, **other})
        reps = pd.DataFrame(recs)
        reps.to_csv(OUT_DIR / f"check1_{s.target_rate}.csv", index=False)
        mean_ic, sd_ic = reps["ic"].mean(), reps["ic"].std(ddof=1)
        mcse = sd_ic / np.sqrt(N_REPS)
        bias = mean_ic - truth.ic
        cover = ((reps["ic"] - Z * reps["se_lin"] <= truth.ic) & (truth.ic <= reps["ic"] + Z * reps["se_lin"])).mean()
        cover_d = {lv: ((reps[f"delta_{lv}"] - Z * reps[f"se_lin_{lv}"] <= truth.delta[lv])
                        & (truth.delta[lv] <= reps[f"delta_{lv}"] + Z * reps[f"se_lin_{lv}"])).mean()
                   for lv in truth.levels}
        lines += [
            f"### 確かめること1: 推定値が本当の答えを取り戻すか（{N_REPS}回、各回 {len(prep0.y):,}人）",
            "",
            f"- IC の推定値: 平均 {mean_ic:.5f}、標準偏差 {sd_ic:.5f}",
            f"- 平均 − 本当の IC = {bias:.5f}。合格の目安 3 × 標準偏差/√{N_REPS} = {3 * mcse:.5f} → "
            f"**{'合格' if abs(bias) <= 3 * mcse else '不合格'}**",
            "- Δ(a) の平均 − 本当の値: " + "、".join(
                f"{lv}: {reps[f'delta_{lv}'].mean() - truth.delta[lv]:+.5f}" for lv in truth.levels),
            "",
            f"### 確かめること3: 方法B（線形化）の {CI_LEVEL:.1%} 信頼区間の被覆率（同じ{N_REPS}回）",
            "",
            f"- IC: **{cover:.1%}**（{int(round(cover * N_REPS))}/{N_REPS}回）。目安 94%以上 → "
            f"**{'合格' if cover >= 0.94 else '不合格'}**",
            "- Δ(a): " + "、".join(f"{lv}: {v:.1%}" for lv, v in cover_d.items()),
            f"- 線形化の標準誤差の平均 {reps['se_lin'].mean():.5f}（200回の推定値の標準偏差 {sd_ic:.5f} との比 "
            f"{reps['se_lin'].mean() / sd_ic:.3f}）",
            "- 注: アウトカムだけを作り直す検証で、調査のくじの引き直しは再現しない。線形化の標準誤差は"
            "標本抽出のばらつきも含むため、被覆率は名目値より高めに出ることがある",
            f"- 所要時間: {time.time() - t0:.0f}秒（3つのモデルの線形化を含む）",
            "",
            f"### 確かめること7（参考）: 3つのモデルの線形化の標準誤差（同じ{N_REPS}回）",
            "",
            "| モデル | 係数の数 | IC の標準誤差の平均 | 新しいモデルとの比 | IC の平均 − 本当の IC | 200回の標準偏差 |",
            "|---|---|---|---|---|---|",
        ]
        se_new = reps["se_lin"].mean()
        for mname, mspec in models.items():
            col_se = "se_lin" if mname == "新しいモデル" else f"se_lin_{mname}"
            col_ic = "ic" if mname == "新しいモデル" else f"ic_{mname}"
            n_coef = len(prepare(df, mspec).column_names)
            lines.append(f"| {mname} | {n_coef} | {reps[col_se].mean():.5f} | {reps[col_se].mean() / se_new:.3f} | "
                         f"{reps[col_ic].mean() - truth.ic:+.5f} | {reps[col_ic].std(ddof=1):.5f} |")
        lines.append("")
        summary_extra = {f"SE比 {m}/新": reps[f"se_lin_{m}"].mean() / se_new for m in models if m != "新しいモデル"}

        # 確かめること2
        d_sim = simulate_y(df, prep0, p_true, rng)
        full = estimate(d_sim, spec)
        pre = estimate(d_sim[d_sim[MAIN_ANALYSIS_FLAG]].copy(), spec)
        diffs = [abs(full.delta[lv] - pre.delta[lv]) for lv in full.levels] + [abs(full.ic - pre.ic)]
        lines += [
            "### 確かめること2: 部分集団推定と、先に絞った場合の点推定",
            "",
            f"- Δ(a)・IC の差の最大値: {max(diffs):.2e} → **{'合格（10桁一致）' if max(diffs) < 1e-10 else '不合格'}**",
            "",
        ]

        # 確かめること4・5・6
        rows = []
        boot_time = None
        for r in range(N_SE_REPS):
            d_sim = simulate_y(df, prep0, p_true, rng)
            prep = prepare(d_sim, spec)
            lin = linearization_se(d_sim, spec, design, prep)
            t1 = time.time()
            boot = rao_wu_bootstrap(d_sim, spec, B=B_BOOT, seed=RANDOM_SEED, design=design, prep=prep)
            boot_time = time.time() - t1 if boot_time is None else boot_time
            try:
                rs = r_survey_se(d_sim, spec, OUT_DIR / "r_tmp", design)
                se_r = rs.se_ic
                est_r_diff = abs(rs.estimate_ic - lin.estimate_ic)
            except Exception as e:   # R が使えない場合
                se_r, est_r_diff = np.nan, np.nan
                print(f"R survey を実行できませんでした: {e}")
            row = {"rep": r, "se_A": boot.se_ic, "se_B": lin.se_ic, "se_C": se_r,
                   "A/B": boot.se_ic / lin.se_ic, "C/B": se_r / lin.se_ic, "C点推定の差": est_r_diff}
            for lv in lin.levels:
                row[f"A/B Δ({lv})"] = boot.se_delta[lv] / lin.se_delta[lv]
            rows.append(row)
            if r == 0 and RUN_CHECK5:
                # 確かめること5: 先に絞ってから選び直す（説明用）
                sub = d_sim[d_sim[MAIN_ANALYSIS_FLAG]].copy()
                n_psu_sub = sub.groupby(STRATUM_COLLAPSED)["_PSU"].nunique()
                n_single = int((n_psu_sub == 1).sum())
                sub2, rep2 = collapse_singleton_strata(sub, stratum_col=STRATUM_COLLAPSED, out_col="_STSTR_SUB")
                design_sub = make_design(sub2, stratum_col="_STSTR_SUB")
                boot_sub = rao_wu_bootstrap(sub2, spec, B=B_BOOT, seed=RANDOM_SEED, design=design_sub)
                check5 = (n_single, rep2.n_merged, len(design_sub.n_h), boot_sub.se_ic, boot.se_ic, lin.se_ic)
        se_tab = pd.DataFrame(rows)
        se_tab.to_csv(OUT_DIR / f"check4_{s.target_rate}.csv", index=False)
        lines += [
            f"### 確かめること4: 方法A（B = {B_BOOT}）・B・C の IC の標準誤差（模擬アウトカム {N_SE_REPS}回）",
            "",
            *_md(se_tab[["rep", "se_A", "se_B", "se_C", "A/B", "C/B", "C点推定の差"]]),
            "",
            f"- A/B の範囲 {se_tab['A/B'].min():.3f}〜{se_tab['A/B'].max():.3f}、"
            f"C/B の範囲 {se_tab['C/B'].min():.4f}〜{se_tab['C/B'].max():.4f}（目安 0.9〜1.1）→ "
            f"**{'合格' if se_tab[['A/B', 'C/B']].stack().between(0.9, 1.1).all() else '要確認'}**",
            "- Δ(a) の A/B: " + "、".join(
                f"{c[5:]} {se_tab[c].min():.3f}〜{se_tab[c].max():.3f}" for c in se_tab.columns if c.startswith("A/B Δ")),
            "",
        ]
        if RUN_CHECK5:
            lines += [
                "### 確かめること5: 方法Aを「先に絞ってから選び直す」やり方で計算した場合（説明用、1回目の模擬アウトカム）",
                "",
                f"- 部分集団だけに絞ると、`{STRATUM_COLLAPSED}` のうち PSU が1つになる層が {check5[0]} 層できる。"
                f"扱い: 同じ規則（`collapse_singleton_strata`、同じ州で番号が隣の層とまとめる）で部分集団の中だけで"
                f"もう一度まとめた（{check5[1]} 層をまとめ、層の数 {check5[2]}）",
                f"- IC の標準誤差: 先に絞る {check5[3]:.5f}、正しいやり方（部分集団推定）{check5[4]:.5f}、"
                f"線形化 {check5[5]:.5f}。比（先に絞る / 正しいやり方）= {check5[3] / check5[4]:.3f}",
                "",
            ]
        lines += [
            f"### 確かめること6: 計算時間",
            "",
            f"- 方法A（B = {B_BOOT}）の1回分: {boot_time:.1f}秒（{len(prep0.y):,}人、係数 {len(prep0.column_names)}個）",
            "",
        ]
        summary_rows.append({"設定": s.name, "本当のIC": truth.ic, "偏り": bias, "目安": 3 * mcse,
                             "被覆率": cover, "A/B最小": se_tab["A/B"].min(), "A/B最大": se_tab["A/B"].max(),
                             "C/B最小": se_tab["C/B"].min(), "C/B最大": se_tab["C/B"].max(), **summary_extra})
    lines += ["## まとめ", "", *_md(pd.DataFrame(summary_rows)), ""]
    return lines


def _md(t: pd.DataFrame) -> list[str]:
    def f(v):
        if isinstance(v, float):
            return f"{v:.5f}" if abs(v) < 10 else f"{v:.1f}"
        return str(v)
    out = ["| " + " | ".join(map(str, t.columns)) + " |", "|" + "---|" * len(t.columns)]
    for row in t.itertuples(index=False):
        out.append("| " + " | ".join(f(v) for v in row) + " |")
    return out


def main() -> None:
    t = time.time()
    lines = run()
    lines.append(f"総所要時間: {(time.time() - t) / 60:.1f}分")
    (OUT_DIR / "simulation_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"結果: {OUT_DIR / 'simulation_report.md'}")


if __name__ == "__main__":
    main()
