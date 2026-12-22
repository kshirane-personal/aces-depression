"""追加解析（docs/addendum_plan_diagnosis.md）の図と表。推定はしない

数字は src/run_addendum.py の出力（outputs/results/addendum/）か、ノートブックでその場で
推定し直した同じ形の辞書から読む。図の決まりは src/notebook_figures.py と同じ
（白黒のみ、塗りつぶしを使わない、強調は太さと配置だけ）。
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT, BIAS_SE_TABLE, BIAS_K_TABLE, BIAS_REFERENCE
from src.notebook_figures import Z, SESOI, ACE_LEVELS, OUTCOMES, RESULTS_JSON

ADDENDUM_DIR = PROJECT_ROOT / "outputs" / "results" / "addendum"
GROUP_NAMES = ["診断なし・症状なし", "診断なし・症状あり", "診断あり・症状なし", "診断あり・症状あり"]
CONTRAST_NAMES = {
    "diag_sym1": "診断の層（症状あり）",
    "sym_diag0": "症状の層（診断なし）",
    "diag_sym0": "診断の層（症状なし）",
    "sym_diag1": "症状の層（診断あり）",
}
PRIMARY = ("diag_sym1", "sym_diag0")
SYMPOP = ("diag_sym1_sympop", "診断の層（症状あり、症状のある人の構成）")   # 追加解析2の k の目安
ALL = "全体"
SE_STYLES = {0.6: "-", 0.7: "--", 0.8: "-.", 0.9: ":"}


def load(directory=ADDENDUM_DIR) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """results.json・bias_grid.csv・bias_tipping.csv を読む"""
    payload = json.loads((directory / "results.json").read_text())
    grid = pd.read_csv(directory / "bias_grid.csv")
    tip = pd.read_csv(directory / "bias_tipping.csv")
    return payload, grid, tip


def ci_str(est: float, se: float) -> str:
    return f"{100 * est:+.2f}（{100 * (est - Z * se):+.2f} 〜 {100 * (est + Z * se):+.2f}）"


def _layer(payload: dict, outcome: str) -> dict:
    return payload["layers"][outcome]


# ---------------------------------------------------------------------------
# 追加解析1
# ---------------------------------------------------------------------------

def rate_table(payload: dict) -> pd.DataFrame:
    """4群の標準化受診率（全体 = ACE は観測値のまま）"""
    rows = []
    for o in OUTCOMES:
        L = _layer(payload, o)
        row = {"アウトカム": o}
        for g in GROUP_NAMES:
            k = f"rate|{g}|{ALL}"
            row[g] = f"{100 * L['estimates'][k]:.1f}（{100 * (L['estimates'][k] - Z * L['se_lin'][k]):.1f} 〜 " \
                     f"{100 * (L['estimates'][k] + Z * L['se_lin'][k]):.1f}）"
        rows.append(row)
    return pd.DataFrame(rows).set_index("アウトカム")


def contrast_table(payload: dict, outcome: str, keys=tuple(CONTRAST_NAMES)) -> pd.DataFrame:
    """比較 × ACE（全体・各群・IC）の推定値と97.5%信頼区間（ポイント）"""
    L = _layer(payload, outcome)
    cols = [ALL] + ACE_LEVELS + ["IC"]
    rows = []
    for c in keys:
        row = {"比較": CONTRAST_NAMES[c]}
        for a in cols:
            k = f"{c}|{a}"
            row["IC（4以上 − 0）" if a == "IC" else a] = ci_str(L["estimates"][k], L["se_lin"][k])
        rows.append(row)
    k = f"{SYMPOP[0]}|{ALL}"
    row = {"比較": SYMPOP[1] + " ※k の目安"}
    for a in cols:
        row["IC（4以上 − 0）" if a == "IC" else a] = ci_str(L["estimates"][k], L["se_lin"][k]) if a == ALL else "—"
    rows.append(row)
    return pd.DataFrame(rows).set_index("比較")


def fig_layers(payload: dict, main_results: list[dict] | None = None):
    """上段: 4群の標準化受診率（全体）。下段: 主に見る2つの比較を ACE 群ごとに（主解析の Δ を参考に重ねる）"""
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.6), gridspec_kw={"height_ratios": [1, 1.15]})
    for col, (o, oname) in enumerate(OUTCOMES.items()):
        L = _layer(payload, o)
        ax = axes[0, col]
        x = np.arange(4)
        est = np.array([L["estimates"][f"rate|{g}|{ALL}"] for g in GROUP_NAMES]) * 100
        err = np.array([L["se_lin"][f"rate|{g}|{ALL}"] for g in GROUP_NAMES]) * 100 * Z
        ax.errorbar(x, est, yerr=err, fmt="o", color="black", mfc="black", ms=5, capsize=3, lw=1)
        for xi, v in zip(x, est):
            ax.annotate(f"{v:.1f}", (xi, v), xytext=(7, -3), textcoords="offset points", fontsize=8)
        ax.set_xticks(x, ["診断なし\n症状なし", "診断なし\n症状あり", "診断あり\n症状なし", "診断あり\n症状あり"], fontsize=8.5)
        ax.set_xlim(-0.5, 3.6)
        ax.set_title(oname, fontsize=9.5)
        if col == 0:
            ax.set_ylabel("標準化した受診率（%）\n97.5%信頼区間")

        ax = axes[1, col]
        cols = [ALL] + ACE_LEVELS
        x = np.arange(len(cols))
        ax.axhline(0, color="black", lw=0.6)
        for v in (-SESOI, SESOI):
            ax.axhline(v, color="black", lw=0.5, ls=":")
        styles = {"diag_sym1": (-0.14, dict(fmt="o", mfc="black")),
                  "sym_diag0": (0.14, dict(fmt="s", mfc="white"))}
        for c in PRIMARY:
            off, st = styles[c]
            e = np.array([L["estimates"][f"{c}|{a}"] for a in cols]) * 100
            s = np.array([L["se_lin"][f"{c}|{a}"] for a in cols]) * 100 * Z
            ax.errorbar(x + off, e, yerr=s, color="black", ms=5, capsize=3, lw=1, label=CONTRAST_NAMES[c], **st)
        if main_results is not None:
            r = next(r for r in main_results if r["outcome"] == o and r["key"] == "main")
            ax.plot(x[1:], [100 * r["delta"][a] for a in ACE_LEVELS], "x", color="black", ms=6,
                    label="参考: 主解析の Δ（診断歴だけで比較）")
        ax.set_xticks(x, ["全体"] + [f"ACE {a}" for a in ACE_LEVELS], fontsize=8.5)
        ax.axvline(0.5, color="black", lw=0.4)
        if col == 0:
            ax.set_ylabel("受診率の差（ポイント）\n97.5%信頼区間")
    handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=8, bbox_to_anchor=(0.5, 0.025))
    fig.text(0.5, 0.005, "点線は ±5ポイント（意味のある最小の大きさ）。全体は ACE を観測値のまま、ACE 群ごとの値は全員の ACE を書き換えて標準化した値",
             ha="center", fontsize=7.5)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return fig


# ---------------------------------------------------------------------------
# 追加解析2
# ---------------------------------------------------------------------------

def prevalence_table(payload: dict) -> pd.DataFrame:
    """診断歴の割合（標準化・粗い値）と、Se ごとの真の有病割合 π = p̃/Se

    括弧内は、本人の予測した診断歴の割合が Se 以上の人の重み付きの割合（その層では仮定が矛盾し、
    真の有病割合が1を超える）。補正は ACE 群ごとの p̃ で行うので計算は進むが、その Se の仮定の妥当性を読む材料にする。
    """
    b = payload["bias"][next(iter(OUTCOMES))]
    inf = {float(k): v for k, v in b["infeasible"].items()}
    rows = []
    for j, a in enumerate(b["levels"]):
        row = {"ACE": a, "診断歴の割合 p̃（標準化）": f"{100 * b['p'][j]:.1f}%",
               "参考: 粗い割合": f"{100 * b['p_crude'][j]:.1f}%"}
        for se in [0.5] + list(BIAS_SE_TABLE):
            share = next(v for k, v in inf.items() if np.isclose(k, se))[j]
            row[f"π（Se = {se}）"] = f"{100 * b['p'][j] / se:.1f}%（{100 * share:.1f}%）"
        rows.append(row)
    return pd.DataFrame(rows).set_index("ACE")


def tipping_summary(tip: pd.DataFrame, payload: dict) -> pd.DataFrame:
    """差が0になる k（ポイント）。読み方1は Se ごと、読み方2は k = Δ（Se によらない）"""
    rows = []
    for o in OUTCOMES:
        b = payload["bias"][o]
        for j, a in enumerate(b["levels"]):
            row = {"アウトカム": o, "ACE": a, "観測された Δ": f"{100 * b['delta'][j]:+.2f}"}
            for se in BIAS_SE_TABLE:
                t = tip[(tip.outcome == o) & (np.isclose(tip.Se, se)) & (tip.ACE.astype(str) == a)].iloc[0]
                if not t.feasible:
                    row[f"読み方1（Se = {se}）"] = "—"
                else:
                    row[f"読み方1（Se = {se}）"] = "0で既に負" if t.k_state < 0 else f"{100 * t.k_state:.1f}"
            d = b["delta"][j]
            row["読み方2（Se によらない）"] = "0で既に負" if d < 0 else f"{100 * d:.1f}"
            rows.append(row)
    return pd.DataFrame(rows).set_index(["アウトカム", "ACE"])


def point_table(grid: pd.DataFrame, outcome: str) -> pd.DataFrame:
    """シナリオS1の代表点: 補正した Δ(0)・Δ(4以上)・IC（読み方1）と、読み方2の Δ。97.5%信頼区間つき"""
    g = grid[(grid.outcome == outcome) & (grid.scenario == "S1")]
    rows = []
    for se in BIAS_SE_TABLE:
        for k in BIAS_K_TABLE:
            r = g[np.isclose(g.Se, se) & np.isclose(g.k, k)].iloc[0]
            rows.append({"Se": se, "k": f"{100 * k:.0f}",
                         "Δ(0) 読み方1": ci_str(r["state[0]"], r["se[0]"]),
                         "Δ(4以上) 読み方1": ci_str(r["state[4以上]"], r["se[4以上]"]),
                         "IC 読み方1": ci_str(r.ic_state, r.se_ic),
                         "Δ(0) 読み方2": f"{100 * r['nodx[0]']:+.2f}",
                         "Δ(4以上) 読み方2": f"{100 * r['nodx[4以上]']:+.2f}"})
    return pd.DataFrame(rows).set_index(["Se", "k"])


def scenario_table(grid: pd.DataFrame) -> pd.DataFrame:
    """代表点（BIAS_REFERENCE）での、シナリオS1・S2・S3の補正した IC（2つの読み方）"""
    se_ref, k_ref = BIAS_REFERENCE
    rows = []
    for o in OUTCOMES:
        g = grid[(grid.outcome == o) & np.isclose(grid.Se, se_ref) & np.isclose(grid.k, k_ref)]
        for r in g.itertuples(index=False):
            if r.scenario == "S1":
                name = "S1: Se・k は全群で共通"
            elif r.scenario == "S2":
                name = f"S2: ACE 4以上の Se が {r.d_Se:+.2f}"
            else:
                name = f"S3: ACE 4以上の k が {100 * r.d_k:+.0f}ポイント"
            rows.append({"アウトカム": o, "シナリオ": name,
                         "IC 読み方1": ci_str(r.ic_state, r.se_ic), "IC 読み方2": ci_str(r.ic_nodx, r.se_ic)})
    return pd.DataFrame(rows).set_index(["アウトカム", "シナリオ"])


def fig_bias(grid: pd.DataFrame, payload: dict):
    """シナリオS1: k を動かしたときの補正した Δ(0)・Δ(4以上)・IC（読み方1）。線の種類が Se

    縦の点線は追加解析1の「診断の層（症状あり）」の全体の推定値（k の目安。同じものではない）。
    """
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.4), sharex=True)
    for row, (o, oname) in enumerate(OUTCOMES.items()):
        g = grid[(grid.outcome == o) & (grid.scenario == "S1")]
        anchor = payload["layers"][o]["estimates"][f"{SYMPOP[0]}|{ALL}"] * 100
        b = payload["bias"][o]
        panels = [("state[0]", "Δ(ACE 0)", b["delta"][0]), ("state[4以上]", "Δ(ACE 4以上)", b["delta"][-1]),
                  ("ic_state", "IC = Δ(4以上) − Δ(0)", b["delta"][-1] - b["delta"][0])]
        for col, (colname, title, observed) in enumerate(panels):
            ax = axes[row, col]
            ax.axhline(0, color="black", lw=0.6)
            if colname == "ic_state":
                ax.axhline(-SESOI, color="black", lw=0.5, ls=":")
            for se, ls in SE_STYLES.items():
                s = g[np.isclose(g.Se, se)].sort_values("k")
                ax.plot(100 * s.k, 100 * s[colname], color="black", lw=1.1, ls=ls)
                ax.annotate(f"Se {se}", (100 * s.k.iloc[-1], 100 * s[colname].iloc[-1]),
                            xytext=(3, 0), textcoords="offset points", fontsize=7, va="center")
            ax.plot([0], [100 * observed], "o", color="black", mfc="white", ms=5)
            if 0 <= anchor <= 30:
                ax.axvline(anchor, color="black", lw=0.6, ls=":")
            elif col == 0:
                ax.text(0.98, 0.98, f"k の目安 = {anchor:.1f}（図の範囲外）", transform=ax.transAxes,
                        ha="right", va="top", fontsize=7)
            ax.set_xlim(0, 34)
            ax.set_title(f"{oname}\n{title}" if col == 0 else title, fontsize=9)
            if row == 1:
                ax.set_xlabel("k: うつ病にかかった人の中での、\n診断された人とされていない人の受診率の差（ポイント）", fontsize=8)
        axes[row, 0].set_ylabel("補正した値（ポイント）")
    fig.text(0.5, 0.005, "○ は主解析の観測値。線は、生涯にうつ病にかかったかどうかで比べた差（読み方1。IC は読み方2も同じ）。IC の図の横の点線は −5ポイント\n"
             "縦の点線は追加解析1の「診断の層（症状あり、症状のある人の構成）」（k の目安）",
             ha="center", fontsize=7.5)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return fig


def load_main_results() -> list[dict]:
    """凍結時の主解析の結果（参考として図に重ねる）"""
    return json.loads(RESULTS_JSON.read_text())["results"]
