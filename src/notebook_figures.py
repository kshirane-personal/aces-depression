"""解析ノートブック（notebooks/ace_depression_analysis.ipynb・notebooks/study_guide.ipynb）の図と表を作る関数。

ここでは推定をしない（独立の再計算 `independent_ic` を除く）。数字は次の2つから読む。
- outputs/results/results.json: src/run_analysis.py の出力（ステップ5b、実行コミットを記録）
- outputs/simulation/*.csv: src/simulation_check.py・src/robustness_check.py の出力
記述統計（対象者の流れ、背景、粗い受診率）だけは分析用データセットから計算する。

図の決まり（ドキュメント作成の規則）: 白黒のみ、塗りつぶしを使わない、強調は太さと配置だけ。
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import ANALYSIS_DATA, PROJECT_ROOT

RESULTS_JSON = PROJECT_ROOT / "outputs" / "results" / "results.json"
SIM_DIR = PROJECT_ROOT / "outputs" / "simulation"
Z = 2.241402727604947          # 97.5% 信頼区間（設計シート7-1）
SESOI = 5.0                     # 意味のある最小のIC（ポイント、設計シート7-3）
ACE_LEVELS = ["0", "1", "2-3", "4以上"]
OUTCOMES = {"CHECKUP1": "定期健診（CHECKUP1）", "FLUSHOT7": "インフルエンザ予防接種（FLUSHOT7）"}

# 表C・図の行の名前（results.json の key に対応）
ANALYSIS_LABELS = {
    "main": "主解析",
    "secondary": "副次的な解析（社会経済で調整）",
    "secondary_compare": "副次的な解析の比較用（主解析のモデル）",
    "sa1": "感度分析1 慢性疾患で揃えない",
    "sa2": "感度分析2 最近の糖尿病を「なし」",
    "sa3": "感度分析3 心筋梗塞・脳卒中・喘息だけ",
    "sa4": "感度分析4 曝露 = メンタル不良14日以上",
    "sa5": "感度分析5 ACE 10カテゴリ版",
    "sa6": "感度分析6 両親が未婚を0",
    "sa7": "感度分析7 重みなし",
    "sa8": "感度分析8 うつ病歴×ACE×年齢3区分",
}

# 模擬データの本当の IC（推定とは別の経路で計算した値。outputs/simulation/*_report.md より）
SIM_TRUE_IC = {"0.84": -0.05000, "0.46": 0.00134}
ROBUSTNESS_TRUE_IC = {("0.84", "A"): -0.05000, ("0.84", "B"): -0.05000, ("0.84", "C"): -0.05000,
                      ("0.46", "A"): 0.00409, ("0.46", "B"): 0.00151, ("0.46", "C"): 0.00113}
SETTING_NAMES = {"0.84": "設定1（CHECKUP1 に似せる）", "0.46": "設定2（FLUSHOT7 に似せる）"}
MECHANISM_NAMES = {"A": "A: うつ病歴の効果が年齢で違う", "B": "B: うつ病歴の効果が州で違う",
                   "C": "C: ACEによる修飾が年齢で違う"}


# ---------------------------------------------------------------------------
# 体裁
# ---------------------------------------------------------------------------

def setup_style() -> None:
    """白黒・日本語の図の設定。Mac（ヒラギノ）でも Linux（Noto）でも動くよう候補を並べる"""
    from matplotlib import font_manager
    installed = {f.name for f in font_manager.fontManager.ttflist}
    candidates = ["Noto Sans CJK JP", "Hiragino Sans", "Hiragino Kaku Gothic ProN", "IPAexGothic"]
    families = [f for f in candidates if f in installed] + ["sans-serif"]
    plt.rcParams.update({
        "font.family": families,
        "font.size": 9.5,
        "axes.edgecolor": "black", "axes.labelcolor": "black", "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": "black", "ytick.color": "black",
        "lines.color": "black", "text.color": "black",
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "figure.dpi": 110, "axes.unicode_minus": False, "legend.frameon": False,
    })


def pp(x: float, digits: int = 2) -> str:
    """割合（0〜1）をパーセントポイントの文字列に"""
    return f"{x * 100:.{digits}f}"


def ci_str(est: float, se: float) -> str:
    return f"{est * 100:.2f}（{(est - Z * se) * 100:.2f} 〜 {(est + Z * se) * 100:.2f}）"


# ---------------------------------------------------------------------------
# 読み込み
# ---------------------------------------------------------------------------

def load_results() -> tuple[dict, list[dict]]:
    d = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    return d["meta"], d["results"]


def get(results: list[dict], outcome: str, key: str) -> dict:
    for r in results:
        if r["outcome"] == outcome and r["key"] == key:
            return r
    raise KeyError((outcome, key))


def load_analysis_data() -> pd.DataFrame:
    return pd.read_parquet(ANALYSIS_DATA)


# ---------------------------------------------------------------------------
# 対象者の流れ
# ---------------------------------------------------------------------------

def sample_flow(df: pd.DataFrame) -> pd.DataFrame:
    """設計シート項目2の表を、データから数え直す"""
    steps = []
    m = pd.Series(True, index=df.index)
    steps.append(("ACE実施13州・地域の回答者（途中で終わった面接を含む）", m.sum()))
    m = m & df["ace_module_respondent"]
    steps.append(("ACEモジュールの回答者", m.sum()))
    m = m & df["ADDEPEV3"].notna()
    steps.append(("うつ病の診断歴が有効", m.sum()))
    m = m & df["ace_score"].notna()
    steps.append(("ACEスコア（8カテゴリすべて）が有効", m.sum()))
    m = m & df["CHECKUP1"].notna() & df["FLUSHOT7"].notna()
    steps.append(("両アウトカムが有効", m.sum()))
    steps.append(("調整変数もすべて有効 = 主解析の対象", df["in_main_analysis"].sum()))
    steps.append(("社会経済の6変数も有効 = 副次的な解析の対象", df["in_secondary_analysis"].sum()))
    t = pd.DataFrame(steps, columns=["条件", "人数"])
    t["前の段階から外れた人数"] = (-t["人数"].diff()).fillna(0).astype(int)
    return t


def fig_flow(flow: pd.DataFrame):
    """対象者の流れ図（白い箱と矢印のみ）"""
    n = len(flow)
    fig, ax = plt.subplots(figsize=(7.2, 0.78 * n + 0.3))
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.6, n - 0.4)
    ax.axis("off")
    box = dict(boxstyle="square,pad=0.45", facecolor="white", edgecolor="black", linewidth=0.8)
    for i, (label, cnt, out) in enumerate(flow[["条件", "人数", "前の段階から外れた人数"]].itertuples(index=False)):
        y = n - 1 - i
        weight = "bold" if "主解析の対象" in label else "normal"
        ax.text(3.6, y, f"{label}\n{cnt:,}人", ha="center", va="center", bbox=box, fontsize=9, fontweight=weight)
        if i > 0:
            ax.annotate("", xy=(3.6, y + 0.33), xytext=(3.6, y + 0.67),
                        arrowprops=dict(arrowstyle="->", color="black", lw=0.8))
            ax.text(6.4, y + 0.5, f"外れた人 {out:,}人", ha="left", va="center", fontsize=8.5)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 記述統計
# ---------------------------------------------------------------------------

def _wmean(x: pd.Series, w: pd.Series) -> float:
    ok = x.notna()
    return float(np.average(x[ok], weights=w[ok]))


def crude_rates(D: pd.DataFrame) -> pd.DataFrame:
    """ACE群 × うつ病歴ごとの重み付きの受診率（調整なし）と人数"""
    rows = []
    for a in ACE_LEVELS:
        for dep in (1, 0):
            g = D[(D["ace_group"] == a) & (D["ADDEPEV3"] == dep)]
            rows.append({"ACE群": a, "うつ病歴": "あり" if dep else "なし", "人数": len(g),
                         **{o: _wmean(g[o], g["_FINALWT"]) for o in OUTCOMES}})
    return pd.DataFrame(rows)


def crude_table(cr: pd.DataFrame) -> pd.DataFrame:
    """調整前の受診率の表。見出しは2段で、上の段がアウトカム、下の段がうつ病の診断歴"""
    t = cr.pivot(index="ACE群", columns="うつ病歴", values=list(OUTCOMES)).reindex(ACE_LEVELS)
    out = pd.DataFrame(index=ACE_LEVELS)
    for o, name in OUTCOMES.items():
        out[(f"{name}の受診率（%）", "うつ病歴あり")] = (t[(o, "あり")] * 100).round(2)
        out[(f"{name}の受診率（%）", "うつ病歴なし")] = (t[(o, "なし")] * 100).round(2)
        out[(f"{name}の受診率（%）", "差（あり − なし）")] = ((t[(o, "あり")] - t[(o, "なし")]) * 100).round(2)
    n = cr.pivot(index="ACE群", columns="うつ病歴", values="人数").reindex(ACE_LEVELS)
    out[("人数（重みなし）", "うつ病歴あり")] = n["あり"]
    out[("人数（重みなし）", "うつ病歴なし")] = n["なし"]
    out.columns = pd.MultiIndex.from_tuples(out.columns)
    out.index.name = "ACE群"
    return out


def fig_crude(cr: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    x = np.arange(len(ACE_LEVELS))
    for ax, (o, name) in zip(axes, OUTCOMES.items()):
        for dep, style in (("あり", dict(ls="-", marker="o", mfc="black")),
                           ("なし", dict(ls="--", marker="o", mfc="white"))):
            y = cr[cr["うつ病歴"] == dep].set_index("ACE群").reindex(ACE_LEVELS)[o] * 100
            ax.plot(x, y, color="black", lw=1, ms=5, label=f"うつ病の診断歴{dep}", **style)
        ax.set_xticks(x, ACE_LEVELS)
        ax.set_xlabel("ACEの数（群）")
        ax.set_ylabel("受診率（%、重み付き・調整なし）")
        ax.set_title(name, fontsize=9.5)
    axes[0].legend(loc="lower left")
    fig.tight_layout()
    return fig


def table1(D: pd.DataFrame) -> pd.DataFrame:
    """背景の要約（重み付きの割合、%）。ACE 4群 × うつ病歴の8列"""
    w = D["_FINALWT"]
    rows = {
        "65歳以上": D["_AGE80"] >= 65,
        "女性": D["_SEX"] == 2,
        "白人（非ヒスパニック）": D["_IMPRACE"] == 1,
        "黒人（非ヒスパニック）": D["_IMPRACE"] == 2,
        "アジア系（非ヒスパニック）": D["_IMPRACE"] == 3,
        "ヒスパニック": D["_IMPRACE"] == 5,
        "慢性疾患8項目のいずれかあり": D[["DIABETE4", "CVDINFR4", "CVDCRHD4", "CVDSTRK3", "CHCCOPD3",
                                         "ASTHMA3", "CHCKDNY2", "CHCOCNC1"]].sum(axis=1) > 0,
        "世帯所得 5万ドル未満（欠損を除く）": (D["_INCOMG1"] <= 4).where(D["_INCOMG1"].notna()),
        "世帯所得が欠損": D["_INCOMG1"].isna(),
        "大卒": (D["_EDUCAG"] == 4).where(D["_EDUCAG"].notna()),
        "医療保険なし（欠損を除く）": (D["_HLTHPL2"] == 2).where(D["_HLTHPL2"].notna()),
        "費用のため受診を断念（欠損を除く）": (D["MEDCOST1"] == 1).where(D["MEDCOST1"].notna()),
        "メンタル不良14日以上（欠損を除く）": D["exposure_sa4"],
    }
    cols = {}
    for a in ACE_LEVELS:
        for dep in (0, 1):
            m = (D["ace_group"] == a) & (D["ADDEPEV3"] == dep)
            name = f"ACE {a} / うつ病歴{'あり' if dep else 'なし'}"
            col = {k: f"{_wmean(v[m].astype(float), w[m]) * 100:.1f}" for k, v in rows.items()}
            col["人数（重みなし）"] = f"{int(m.sum()):,}"
            cols[name] = col
    return pd.DataFrame(cols)


# ---------------------------------------------------------------------------
# 結果の表と図
# ---------------------------------------------------------------------------

def table_a(r: dict) -> pd.DataFrame:
    rows = []
    for lv in r["levels"]:
        rows.append({"ACE群": lv,
                     "うつ病歴ありの標準化受診率": pp(r["mean1"][lv]),
                     "なしの標準化受診率": pp(r["mean0"][lv]),
                     "Δ(a)（97.5%信頼区間）": ci_str(r["delta"][lv], r["se_lin_delta"][lv]),
                     "実際の格差（補助）": pp(r["actual"][lv]),
                     "リスク比（補助）": f"{r['rr'][lv]:.3f}"})
    return pd.DataFrame(rows).set_index("ACE群")


def ic_summary(results: list[dict]) -> pd.DataFrame:
    rows = []
    for o in OUTCOMES:
        r = get(results, o, "main")
        rows.append({"アウトカム": o, "IC（97.5%信頼区間）": ci_str(r["ic"], r["se_lin_ic"]),
                     "標準誤差 線形化": f"{r['se_lin_ic'] * 100:.2f}",
                     "ブートストラップ": f"{r['se_boot_ic'] * 100:.2f}",
                     "R survey": f"{r['se_r_ic'] * 100:.2f}",
                     "リスク比の比": f"{r['rr_ratio']:.3f}", "オッズ比の比": f"{r['or_ratio']:.3f}"})
    return pd.DataFrame(rows).set_index("アウトカム")


def judge(ic: float, se: float) -> tuple[str, str]:
    """設計シート7-1の判定と7-3の記述（src/run_analysis.py と同じ規則を、ここでも書き下す）"""
    lo, hi = (ic - Z * se) * 100, (ic + Z * se) * 100
    v = ic * 100
    j = "主仮説を支持する" if hi < 0 else ("仮説と逆向き" if lo > 0 else "十分な証拠は得られなかった")
    if hi < 0:
        d = "意味のある大きさの修飾を示唆する" if v <= -SESOI else "修飾はあるが、意味のある大きさに届かない可能性"
    elif lo <= 0 <= hi and lo < -SESOI:
        d = "結論を保留する"
    elif lo > -SESOI and hi < SESOI:
        d = "意味のある大きさの修飾は否定的"
    else:
        d = "（表のどの行にも当たらない）"
    return j, d


def table_c(results: list[dict], outcome: str) -> pd.DataFrame:
    main = get(results, outcome, "main")
    rows = []
    for key, label in ANALYSIS_LABELS.items():
        r = get(results, outcome, key)
        rows.append({"解析": label, "人数": f"{r['n']:,}",
                     "Δ(0)": pp(r["delta"]["0"]), "Δ(4以上)": pp(r["delta"]["4以上"]),
                     "IC（97.5%信頼区間）": ci_str(r["ic"], r["se_lin_ic"]),
                     "主解析とのICの差": "—" if key == "main" else f"{(r['ic'] - main['ic']) * 100:+.2f}"})
    return pd.DataFrame(rows).set_index("解析")


def fig_delta(results: list[dict]):
    """主解析の Δ(a) と97.5%信頼区間"""
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True)
    x = np.arange(len(ACE_LEVELS))
    for ax, (o, name) in zip(axes, OUTCOMES.items()):
        r = get(results, o, "main")
        d = np.array([r["delta"][lv] for lv in ACE_LEVELS]) * 100
        e = np.array([r["se_lin_delta"][lv] for lv in ACE_LEVELS]) * 100 * Z
        ax.axhline(0, color="black", lw=0.6)
        ax.errorbar(x, d, yerr=e, fmt="o", color="black", mfc="black", ms=5, capsize=3, lw=1)
        for xi, di in zip(x, d):
            ax.text(xi + 0.12, di, f"{di:.2f}", va="center", fontsize=8.5)
        ax.set_xticks(x, ACE_LEVELS)
        ax.set_xlabel("ACEの数（群）")
        ax.set_title(name, fontsize=9.5)
    axes[0].set_ylabel("Δ(a) = あり − なし（ポイント）\n標準化、97.5%信頼区間")
    fig.tight_layout()
    return fig


def fig_forest(results: list[dict]):
    """主解析・副次的な解析・感度分析の IC（97.5%信頼区間）"""
    keys = list(ANALYSIS_LABELS)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.6), sharey=True)
    y = np.arange(len(keys))[::-1]
    for ax, (o, name) in zip(axes, OUTCOMES.items()):
        for yi, k in zip(y, keys):
            r = get(results, o, k)
            v, h = r["ic"] * 100, r["se_lin_ic"] * 100 * Z
            ax.plot([v - h, v + h], [yi, yi], color="black", lw=1.6 if k == "main" else 0.9)
            ax.plot(v, yi, "s" if k == "main" else "o", color="black",
                    mfc="black" if k == "main" else "white", ms=6 if k == "main" else 4.5)
        ax.axvline(0, color="black", lw=0.7)
        for s in (-SESOI, SESOI):
            ax.axvline(s, color="black", lw=0.7, ls=":")
        ax.set_xlim(-11, 11)
        ax.set_xlabel("IC = Δ(4以上) − Δ(0)（ポイント）")
        ax.set_title(name, fontsize=9.5)
    axes[0].set_yticks(y, [ANALYSIS_LABELS[k] for k in keys])
    axes[0].get_yticklabels()[0].set_fontweight("bold")
    fig.text(0.99, 0.01, "点線: 意味のある最小のIC（±5ポイント）", ha="right", fontsize=8)
    fig.tight_layout()
    return fig


def fig_sa4(results: list[dict]):
    """曝露の測り方による Δ(a) の違い: 診断歴（主解析）と、メンタル不良14日以上（感度分析4）"""
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.3), sharey=True)
    x = np.arange(len(ACE_LEVELS))
    spec = [("main", "うつ病の診断歴（主解析）", -0.12, dict(fmt="o", mfc="black")),
            ("sa4", "メンタル不良14日以上（感度分析4）", 0.12, dict(fmt="s", mfc="white"))]
    for ax, (o, name) in zip(axes, OUTCOMES.items()):
        ax.axhline(0, color="black", lw=0.6)
        for key, label, off, st in spec:
            r = get(results, o, key)
            d = np.array([r["delta"][lv] for lv in ACE_LEVELS]) * 100
            e = np.array([r["se_lin_delta"][lv] for lv in ACE_LEVELS]) * 100 * Z
            ax.errorbar(x + off, d, yerr=e, color="black", ms=5, capsize=3, lw=1, label=label, **st)
        ax.set_xticks(x, ACE_LEVELS)
        ax.set_xlabel("ACEの数（群）")
        ax.set_title(name, fontsize=9.5)
    axes[0].set_ylabel("Δ(a)（ポイント）\n標準化、97.5%信頼区間")
    axes[0].legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    return fig


def table_b(results: list[dict]) -> pd.DataFrame:
    rows = []
    for o in OUTCOMES:
        for key, name in (("subscore_ace_abuse_group", "虐待"), ("subscore_ace_household_group", "家庭の機能不全")):
            r = get(results, o, key)
            rows.append({"アウトカム": o, "下位スコア": name,
                         "Δ(0)": pp(r["delta"]["0"]), "Δ(1)": pp(r["delta"]["1"]),
                         "Δ(2以上)": pp(r["delta"]["2以上"]),
                         "IC 2以上 vs 0（97.5%信頼区間）": ci_str(r["ic"], r["se_lin_ic"])})
    return pd.DataFrame(rows).set_index(["アウトカム", "下位スコア"])


# ---------------------------------------------------------------------------
# 推定手順の検証（模擬データ）
# ---------------------------------------------------------------------------

def fig_sim_recovery():
    """ステップ4b: 答えの分かっている模擬データで200回推定した IC の分布"""
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.0))
    for ax, s in zip(axes, ("0.84", "0.46")):
        ic = pd.read_csv(SIM_DIR / f"check1_{s}.csv")["ic"] * 100
        ax.hist(ic, bins=20, histtype="step", color="black", lw=1)
        ax.axvline(SIM_TRUE_IC[s] * 100, color="black", lw=1.6, label="本当のIC")
        ax.axvline(ic.mean(), color="black", lw=1, ls="--", label="200回の平均")
        ax.set_title(SETTING_NAMES[s], fontsize=9.5)
        ax.set_xlabel("推定した IC（ポイント）")
        ax.set_ylabel("回数")
    axes[0].legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    return fig


def robustness_table() -> pd.DataFrame:
    """ステップ5a: 模擬データの仕組みをモデルの形からずらしたときの、IC の平均のずれ（ポイント）"""
    rows = []
    for s in ("0.84", "0.46"):
        for m in ("A", "B", "C"):
            t = pd.read_csv(SIM_DIR / f"robustness_{s}_{m}.csv")
            true = ROBUSTNESS_TRUE_IC[(s, m)]
            rows.append({"設定": SETTING_NAMES[s], "仕組み": MECHANISM_NAMES[m],
                         "本当のIC": round(true * 100, 2),
                         "元のモデルのずれ": round((t["ic_old"].mean() - true) * 100, 2),
                         "主解析のモデルのずれ": round((t["ic"].mean() - true) * 100, 2),
                         "感度分析8のモデルのずれ": round((t["ic_sa8"].mean() - true) * 100, 2)})
    return pd.DataFrame(rows).set_index(["設定", "仕組み"])


def fig_robustness(rt: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    labels = [f"{s.split('（')[0]} × {m.split(':')[0]}" for s, m in rt.index]
    y = np.arange(len(rt))[::-1]
    for col, mk, mfc, off in (("元のモデルのずれ", "x", "black", 0.18),
                              ("主解析のモデルのずれ", "o", "black", 0.0),
                              ("感度分析8のモデルのずれ", "o", "white", -0.18)):
        ax.plot(rt[col], y + off, mk, color="black", mfc=mfc, ms=5, ls="none",
                label=col.replace("のずれ", ""))
    ax.axvline(0, color="black", lw=0.7)
    for s in (-1, 1):
        ax.axvline(s, color="black", lw=0.7, ls=":")
    ax.set_yticks(y, labels)
    ax.set_xlabel("200回の平均 − 本当の IC（ポイント）。点線: 判断の規則（±1ポイント）")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 独立の再計算（src/estimation.py を使わない）
# ---------------------------------------------------------------------------

def independent_ic(df: pd.DataFrame, outcome: str) -> dict:
    """主解析の Δ(a) と IC を、src/estimation.py と別に書いたコードで計算し直す（点推定のみ）。

    設計シート6-2のモデルを、計画行列を手で組み立てて重み付きの IRLS で当てはめ、
    主解析の対象の全員の ACE を a に、うつ病歴を1・0に書き換えた予測値の差を重み付きで平均する。
    """
    D = df[df["in_main_analysis"]].reset_index(drop=True)
    n, w = len(D), D["_FINALWT"].to_numpy()
    ages = list(D["age_group"].cat.categories)
    age = D["age_group"].map({c: i for i, c in enumerate(ages)}).to_numpy()
    acej = D["ace_group"].map({a: j for j, a in enumerate(ACE_LEVELS)}).to_numpy()
    dep, y = D["ADDEPEV3"].to_numpy(), D[outcome].to_numpy()
    states = sorted(D["_STATE"].unique())
    chronic = ["DIABETE4", "CVDINFR4", "CVDCRHD4", "CVDSTRK3", "CHCCOPD3", "ASTHMA3", "CHCKDNY2", "CHCOCNC1"]
    cov = np.column_stack([age == k for k in range(1, len(ages))] + [D["_SEX"] == 2]
                          + [D["_IMPRACE"] == r for r in (2, 3, 4, 5, 6)]
                          + [D["_STATE"] == s for s in states[1:]] + [D[c] for c in chronic]).astype(float)

    def X(dp, aj):
        return np.column_stack([np.ones(n), dp] + [(aj == j) * 1.0 for j in (1, 2, 3)]
                               + [dp * (aj == j) for j in (1, 2, 3)]
                               + [dp * (age == k) for k in range(1, len(ages))] + [cov])

    expit = lambda z: 1 / (1 + np.exp(-z))
    Xm, b = X(dep, acej), np.zeros(X(dep, acej).shape[1])
    for _ in range(50):
        mu = expit(Xm @ b)
        step = np.linalg.solve(Xm.T @ (Xm * (w * mu * (1 - mu))[:, None]), Xm.T @ (w * (y - mu)))
        b += step
        if np.abs(step).max() < 1e-10:
            break
    delta = {}
    for j, a in enumerate(ACE_LEVELS):
        p1 = expit(X(np.ones(n), np.full(n, j)) @ b)
        p0 = expit(X(np.zeros(n), np.full(n, j)) @ b)
        delta[a] = float(w @ (p1 - p0) / w.sum())
    return {"delta": delta, "ic": delta["4以上"] - delta["0"], "n_coef": Xm.shape[1]}
