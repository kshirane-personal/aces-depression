"""
本物のアウトカムで、事前に決めた解析をすべて一度に実行する（ステップ5b）

設計シート9-2 の解析（主解析・下位スコアの副解析・副次的な解析とその比較用・感度分析1〜8）を、
両アウトカム（CHECKUP1・FLUSHOT7）について1回の実行で行い、決めた表（A〜H）に数字を埋める。

守ること:
- 推定のモデル・標準化の式・信頼区間の求め方は src/estimation.py・src/variance.py のまま使う
  （このファイルは列名の組を作って呼び出すだけ）
- データは ACE実施州の全回答者71,968人を渡し、解析対象は印の列で部分集団として扱う
- 結果を見て解析を変えない。エラー・推定の診断の警告・照合の比の逸脱（0.9〜1.1 の外）は
  記録してレポートの冒頭に示す（止まる条件。直して流し直さない）。1つの解析で起きても、
  残りの事前に決めた解析は流す

実行:
  python -m src.run_analysis               本番。推定して outputs/results/ に結果と表を出す
  python -m src.run_analysis --dry-run     試運転。本物のアウトカムを読まず、固定の確率で引いた
                                           模擬の値に置き換える（B も小さくする）。outputs/results/dry_run/
  python -m src.run_analysis --report-only 保存した results.json から表だけを作り直す（推定はしない）
"""
import argparse
import json
import subprocess
import time
import traceback
import warnings
from dataclasses import replace
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.config import (
    ANALYSIS_DATA, PROJECT_ROOT, RANDOM_SEED, OUTCOMES, EXPOSURE, WEIGHT_FINAL,
    ADJUSTMENT_VARS, CHRONIC_VARS, CHRONIC_VARS_SA3, DIABETES_SA2_COL, AGE_GROUP_COL,
    SES_VARS_SECONDARY, EXPOSURE_SA4_COL, MAIN_ANALYSIS_FLAG, SECONDARY_ANALYSIS_FLAG,
    SA4_ANALYSIS_FLAG, SA5_ANALYSIS_FLAG, SA6_ANALYSIS_FLAG, WEIGHT_UNWEIGHTED_SA7,
)
from src.estimation import EstimationWarning, main_spec, subscore_spec, sa8_spec, estimate
from src.variance import make_design, linearization_se, rao_wu_bootstrap, r_survey_se

OUT_DIR = PROJECT_ROOT / "outputs" / "results"
B_BOOT = 500
B_BOOT_DRY = 20
CI_LEVEL = 0.975                      # Bonferroni 補正した信頼区間（設計シート7-1）
Z = float(norm.ppf(1 - (1 - CI_LEVEL) / 2))
MIN_IC = 0.05                         # 意味のある最小のIC（設計シート7-3）
RATIO_RANGE = (0.9, 1.1)              # 照合の標準誤差の比の目安（止まる条件）
DRY_RUN_RATES = {"CHECKUP1": 0.84, "FLUSHOT7": 0.46}   # 試運転の模擬アウトカムの確率（関連なし）

MODIFIER = "ace_group"
SUBSCORE_TARGETS = {"ace_abuse_group": "虐待", "ace_household_group": "家庭の機能不全"}


# ---------------------------------------------------------------------------
# 解析の一覧（指示書タスク1の表。番号は表の順）
# ---------------------------------------------------------------------------

def _replace_adjust(spec, old: list[str], new: list[str]):
    """調整変数の old を new に置き換える（数値の列なのでカテゴリの指定は変えない）"""
    adjust = [c for c in spec.adjust if c not in old]
    pos = min(spec.adjust.index(c) for c in old) if old else len(adjust)
    return replace(spec, adjust=adjust[:pos] + new + adjust[pos:])


def analyses(outcome: str) -> list[dict]:
    """解析ごとの列名の組と照合の方法。key は結果の保存とレポートで使う名前"""
    main = main_spec(outcome)
    return [
        dict(key="main", label="主解析", spec=main, boot=True, r=True),
        *[dict(key=f"subscore_{t}", label=f"下位スコアの副解析（{name}）",
               spec=subscore_spec(outcome, t), boot=True, r=False)
          for t, name in SUBSCORE_TARGETS.items()],
        dict(key="secondary", label="副次的な解析",
             spec=replace(main, adjust=main.adjust + list(SES_VARS_SECONDARY),
                          categorical=main.categorical + list(SES_VARS_SECONDARY),
                          domain=SECONDARY_ANALYSIS_FLAG), boot=False, r=False),
        dict(key="secondary_compare", label="副次的な解析の比較用",
             spec=replace(main, domain=SECONDARY_ANALYSIS_FLAG), boot=False, r=False),
        dict(key="sa1", label="感度分析1（慢性疾患で揃えない）",
             spec=_replace_adjust(main, list(CHRONIC_VARS), []), boot=False, r=False),
        dict(key="sa2", label="感度分析2（最近の糖尿病を「なし」）",
             spec=_replace_adjust(main, ["DIABETE4"], [DIABETES_SA2_COL]), boot=False, r=False),
        dict(key="sa3", label="感度分析3（心筋梗塞・脳卒中・喘息だけ）",
             spec=_replace_adjust(main, list(CHRONIC_VARS), list(CHRONIC_VARS_SA3)), boot=False, r=False),
        dict(key="sa4", label="感度分析4（曝露 = メンタル不良14日以上）",
             spec=replace(main, exposure=EXPOSURE_SA4_COL, domain=SA4_ANALYSIS_FLAG), boot=False, r=False),
        dict(key="sa5", label="感度分析5（ACE 10カテゴリ版）",
             spec=replace(main, modifiers=["ace_group_ext"], target="ace_group_ext",
                          domain=SA5_ANALYSIS_FLAG), boot=False, r=False),
        dict(key="sa6", label="感度分析6（両親が未婚を0）",
             spec=replace(main, modifiers=["ace_group_divrc8"], target="ace_group_divrc8",
                          domain=SA6_ANALYSIS_FLAG), boot=False, r=False),
        dict(key="sa7", label="感度分析7（重みなし）",
             spec=replace(main, weight=WEIGHT_UNWEIGHTED_SA7), boot=False, r=False),
        dict(key="sa8", label="感度分析8（うつ病歴 × ACE群 × 年齢3区分）",
             spec=sa8_spec(outcome), boot=True, r=False),
    ]


# ---------------------------------------------------------------------------
# データ
# ---------------------------------------------------------------------------

def load_data(dry_run: bool) -> pd.DataFrame:
    """分析用データセット（71,968人）。試運転では本物のアウトカムの列を読まずに模擬の値を入れる"""
    if dry_run:
        from src.simulation_check import load_without_outcomes
        df = load_without_outcomes()
        rng = np.random.default_rng(RANDOM_SEED)
        for col in OUTCOMES:
            df[col] = (rng.random(len(df)) < DRY_RUN_RATES[col]).astype(float)
    else:
        df = pd.read_parquet(ANALYSIS_DATA)
    df[WEIGHT_UNWEIGHTED_SA7] = 1.0
    return df


def git_state() -> dict:
    def run(*args):
        return subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True).stdout.strip()
    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain", "--", "src"))}


# ---------------------------------------------------------------------------
# 推定
# ---------------------------------------------------------------------------

def _f(d: dict) -> dict:
    return {str(k): float(v) for k, v in d.items()}


def run_one(df, a: dict, design, B: int, workdir) -> dict:
    spec = a["spec"]
    rec = {"key": a["key"], "label": a["label"], "outcome": spec.outcome,
           "domain": spec.domain, "error": None, "warnings": [], "diag_report": []}
    t0 = time.time()
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", EstimationWarning)
            res = estimate(df, spec)
        rec["warnings"] = [str(w.message) for w in caught if issubclass(w.category, EstimationWarning)]
        d = res.diagnostics
        rec.update(converged=d.converged, n_iter=d.n_iter, diag_report=d.report(),
                   n=res.n_domain, levels=[str(l) for l in res.levels],
                   delta=_f(res.delta), mean1=_f(res.mean1), mean0=_f(res.mean0),
                   actual=_f(res.actual_delta), rr=_f(res.risk_ratio),
                   rr_ratio=res.rr_ratio, or_ratio=res.or_ratio, ic=res.ic)
        lin = linearization_se(df, spec, design=design)
        rec.update(se_lin_delta=_f(lin.se_delta), se_lin_ic=lin.se_ic)
        if a["boot"]:
            bt = rao_wu_bootstrap(df, spec, B=B, seed=RANDOM_SEED, design=design)
            rec.update(se_boot_delta=_f(bt.se_delta), se_boot_ic=bt.se_ic)
        if a["r"]:
            r = r_survey_se(df, spec, workdir / spec.outcome, design=design)
            rec.update(se_r_ic=r.se_ic, r_ic=r.estimate_ic)
    except Exception as e:   # 止まる条件: 記録して次の解析へ（直して流し直さない）
        rec["error"] = f"{type(e).__name__}: {e}"
        rec["traceback"] = traceback.format_exc()
    rec["seconds"] = time.time() - t0
    return rec


def run(dry_run: bool) -> dict:
    out = OUT_DIR / "dry_run" if dry_run else OUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    df = load_data(dry_run)
    design = make_design(df)
    B = B_BOOT_DRY if dry_run else B_BOOT
    meta = {**git_state(), "started": datetime.now().isoformat(timespec="seconds"),
            "seed": RANDOM_SEED, "B": B, "dry_run": dry_run, "z": Z, "n_all": len(df)}
    results = []
    for outcome in OUTCOMES:
        for a in analyses(outcome):
            rec = run_one(df, a, design, B, out / "r_check")
            status = "エラー" if rec["error"] else (f"警告 {len(rec['warnings'])}件" if rec["warnings"] else "OK")
            print(f"  {outcome} {a['label']}: {status}（{rec['seconds']:.1f}秒）", flush=True)
            results.append(rec)
    meta["finished"] = datetime.now().isoformat(timespec="seconds")
    payload = {"meta": meta, "results": results}
    (out / "results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1))
    return payload


# ---------------------------------------------------------------------------
# 表（指示書タスク2）
# ---------------------------------------------------------------------------

def pp(x) -> str:
    return "—" if x is None or not np.isfinite(x) else f"{100 * x:.2f}"


def ci(est, se) -> str:
    return f"{pp(est)}（{pp(est - Z * se)} 〜 {pp(est + Z * se)}）"


def md(t: pd.DataFrame) -> list[str]:
    lines = ["| " + " | ".join([t.index.name or ""] + [str(c) for c in t.columns]) + " |",
             "|" + "---|" * (len(t.columns) + 1)]
    for i, row in t.iterrows():
        lines.append("| " + " | ".join([str(i)] + [str(v) for v in row]) + " |")
    return lines + [""]


def judge_7_1(ic, se) -> str:
    lo, hi = ic - Z * se, ic + Z * se
    if hi < 0:
        return "主仮説を支持する"
    if lo > 0:
        return "仮説と逆向き"
    return "十分な証拠は得られなかった"


ROWS_7_3 = [
    ("上限が0未満、かつ推定値が −5 以下", lambda ic, lo, hi: hi < 0 and ic <= -MIN_IC,
     "意味のある大きさの修飾を示唆する"),
    ("上限が0未満だが、推定値が −5 より0に近い", lambda ic, lo, hi: hi < 0 and ic > -MIN_IC,
     "修飾はあるが、意味のある大きさに届かない可能性がある"),
    ("区間が0を含み、下限が −5 より小さい", lambda ic, lo, hi: lo <= 0 <= hi and lo < -MIN_IC,
     "結論を保留する。意味のある修飾も、修飾がないことも否定できない"),
    ("区間全体が −5 〜 +5 の内側", lambda ic, lo, hi: lo > -MIN_IC and hi < MIN_IC,
     "意味のある大きさの修飾は否定的"),
]


def describe_7_3(ic, se) -> list[str]:
    """設計シート7-3の表で当てはまる行をすべて返す（重なる・どれにも当たらない場合もそのまま示す）"""
    lo, hi = ic - Z * se, ic + Z * se
    return [f"{cond} → {text}" for cond, f, text in ROWS_7_3 if f(ic, lo, hi)]


def _by(results, outcome, key):
    for r in results:
        if r["outcome"] == outcome and r["key"] == key:
            return r
    return None


def stop_conditions(results) -> list[str]:
    lines = []
    for r in results:
        name = f"{r['outcome']} {r['label']}"
        if r["error"]:
            lines.append(f"- **エラー**: {name}: {r['error']}")
        for m in r["warnings"]:
            lines.append(f"- **診断の警告**: {name}: {m}")
        if r["error"]:
            continue
        for k, label in [("se_boot_ic", "ブートストラップ/線形化"), ("se_r_ic", "R/線形化")]:
            if k in r:
                ratio = r[k] / r["se_lin_ic"]
                if not RATIO_RANGE[0] <= ratio <= RATIO_RANGE[1]:
                    lines.append(f"- **照合の比が範囲外**: {name}: {label} = {ratio:.3f}")
    return lines


def table_a(r) -> list[str]:
    t = pd.DataFrame(
        [[pp(r["mean1"][lv]), pp(r["mean0"][lv]), ci(r["delta"][lv], r["se_lin_delta"][lv]),
          pp(r["actual"][lv]), f"{r['rr'][lv]:.3f}"] for lv in r["levels"]],
        index=pd.Index(r["levels"], name="ACE群"),
        columns=["うつ病歴ありの標準化受診率", "なしの標準化受診率", "Δ(a)（97.5%信頼区間）",
                 "実際の格差（補助）", "リスク比（補助）"])
    se_b = r.get("se_boot_ic", np.nan)
    se_r = r.get("se_r_ic", np.nan)
    rows = [
        ("**IC = Δ(4以上) − Δ(0)**（97.5%信頼区間）", ci(r["ic"], r["se_lin_ic"])),
        ("IC の標準誤差（線形化 / ブートストラップ / R）", f"{pp(r['se_lin_ic'])} / {pp(se_b)} / {pp(se_r)}"),
        ("リスク比の比（4以上 vs 0）（補助）", f"{r['rr_ratio']:.3f}"),
        ("交互作用項のオッズ比の比（4以上 vs 0）（補助）", f"{r['or_ratio']:.3f}"),
        ("**判定の区分（設計シート7-1）**", judge_7_1(r["ic"], r["se_lin_ic"])),
        ("**記述の区分（設計シート7-3の表）**", "<br>".join(describe_7_3(r["ic"], r["se_lin_ic"])) or "該当なし"),
    ]
    t2 = pd.DataFrame([v for _, v in rows], index=pd.Index([k for k, _ in rows], name="項目"), columns=["値"])
    return [f"解析対象 {r['n']:,}人（重みなし）。単位はパーセントポイント（リスク比を除く）。", ""] + md(t) + md(t2)


def table_b(results, outcome) -> list[str]:
    rs = {t: _by(results, outcome, f"subscore_{t}") for t in SUBSCORE_TARGETS}
    if any(r is None or r["error"] for r in rs.values()):
        return ["（エラーのため表を作れない。表G参照）", ""]
    rows = {}
    for t, name in SUBSCORE_TARGETS.items():
        r = rs[t]
        row = {f"Δ({lv})": ci(r["delta"][lv], r["se_lin_delta"][lv]) for lv in r["levels"]}
        row[f"IC（{r['levels'][-1]} vs {r['levels'][0]}）"] = ci(r["ic"], r["se_lin_ic"])
        rows[name] = row
    t = pd.DataFrame(rows).T
    t.index.name = "下位スコア"
    a, h = (rs[t]["ic"] for t in SUBSCORE_TARGETS)
    verdict = "整合する" if a < h else "整合しない"
    n = next(iter(rs.values()))["n"]
    return ([f"解析対象 {n:,}人（重みなし）。2つの下位スコアを1つのモデルに同時に入れ、もう一方は観測値のまま。", ""]
            + md(t) + [f"- 設計シート7-2（虐待の IC が機能不全の IC より負に大きければ「整合する」）: **{verdict}**", ""])


TABLE_C_KEYS = ["main", "secondary", "secondary_compare"] + [f"sa{i}" for i in range(1, 9)]


def table_c(results, outcome) -> list[str]:
    main = _by(results, outcome, "main")
    rows = {}
    for k in TABLE_C_KEYS:
        r = _by(results, outcome, k)
        if r is None or r["error"]:
            rows[r["label"] if r else k] = ["エラー"] + ["—"] * 5
            continue
        top, ref = r["levels"][-1], r["levels"][0]
        if k == "main":
            same, diff = "—", "—"
        elif main and not main["error"]:
            same = "同じ" if np.sign(r["ic"]) == np.sign(main["ic"]) else "逆"
            diff = pp(r["ic"] - main["ic"])
        else:
            same, diff = "—", "—"
        rows[r["label"]] = [f"{r['n']:,}", pp(r["delta"][ref]), pp(r["delta"][top]),
                            ci(r["ic"], r["se_lin_ic"]), same, diff]
    t = pd.DataFrame(rows, index=["解析対象の人数", "Δ(0)", "Δ(4以上)", "IC（97.5%信頼区間）",
                                  "主解析と同じ向きか", "主解析の IC との差"]).T
    t.index.name = "解析"
    return md(t)


def _value_label(v) -> str:
    if pd.isna(v):
        return "欠損"
    if isinstance(v, (float, np.floating)) and float(v).is_integer():
        return str(int(v))
    return str(v)


def _groups(dom: pd.DataFrame, exposure: str = EXPOSURE) -> list[tuple[str, pd.Series]]:
    levels = list(dom[MODIFIER].cat.categories)
    return [(f"ACE {a}・うつ病歴{'あり' if e else 'なし'}", (dom[MODIFIER] == a) & (dom[exposure] == e))
            for a in levels for e in (1, 0)]


def table_d(df: pd.DataFrame) -> list[str]:
    from src.eda import state_label
    dom = df[df[MAIN_ANALYSIS_FLAG]]
    groups = _groups(dom)
    w = dom[WEIGHT_FINAL]
    lines = [f"主解析の対象 {len(dom):,}人。重み付きの割合（%、列ごとに合計100）。", ""]
    lines += md(pd.DataFrame({g: [f"{int(m.sum()):,}"] for g, m in groups},
                             index=pd.Index(["人数（重みなし）"], name="")))
    variables = [(AGE_GROUP_COL, "年齢区分"), ("_SEX", "性別（1=男性, 2=女性）"),
                 ("_IMPRACE", "人種（1=白人, 2=黒人, 3=アジア系, 4=先住民, 5=ヒスパニック, 6=その他）"),
                 ("_STATE", "州")]
    variables += [(c, f"{c}（1=あり, 0=なし）") for c in CHRONIC_VARS]
    variables += [(c, c) for c in SES_VARS_SECONDARY]
    for col, title in variables:
        cols = {}
        for g, m in groups:
            lab = dom.loc[m, col].map(_value_label)
            share = w[m].groupby(lab).sum() / w[m].sum()
            cols[g] = share
        t = pd.DataFrame(cols).fillna(0.0)
        order = [i for i in t.index if i != "欠損"] + (["欠損"] if "欠損" in t.index else [])
        if col == AGE_GROUP_COL:
            order = [str(c) for c in dom[col].cat.categories if str(c) in t.index]
        else:
            order = sorted([i for i in order if i != "欠損"], key=lambda s: float(s)) + \
                    (["欠損"] if "欠損" in t.index else [])
        t = t.loc[order].map(lambda x: f"{100 * x:.1f}")
        if col == "_STATE":
            t.index = [state_label(float(i)) for i in t.index]
        t.index.name = title
        lines += [f"**{title}**", ""] + md(t)
    return lines


def table_e(df: pd.DataFrame) -> list[str]:
    dom = df[df[MAIN_ANALYSIS_FLAG]]
    w = dom[WEIGHT_FINAL]
    rows = {}
    for g, m in _groups(dom):
        row = {"人数（重みなし）": f"{int(m.sum()):,}"}
        for o in OUTCOMES:
            row[f"{o} の受診率（%）"] = f"{100 * (w[m] * dom.loc[m, o]).sum() / w[m].sum():.2f}"
        rows[g] = row
    t = pd.DataFrame(rows).T
    t.index.name = "群"
    return [f"主解析の対象 {len(dom):,}人。重み付き、調整なし。", ""] + md(t)


def table_f(df: pd.DataFrame) -> list[str]:
    from src.eda import missing_comparison_section
    lines = missing_comparison_section(df)
    return lines[1:]   # 見出し（## B.）を除く


def table_g(results) -> list[str]:
    rows = {}
    for r in results:
        if r["error"]:
            rows[f"{r['outcome']} {r['label']}"] = ["—", "—", f"エラー: {r['error']}"]
        else:
            rows[f"{r['outcome']} {r['label']}"] = [
                "した" if r["converged"] else "**しなかった**", len(r["warnings"]),
                "<br>".join(r["warnings"]) or "なし"]
    t = pd.DataFrame(rows, index=["収束", "警告の件数", "警告の内容"]).T
    t.index.name = "解析"
    return md(t) + ["各解析の診断の全文（係数の最大、群 × 曝露ごとの人数など）は `diagnostics.md`。", ""]


def table_h(results) -> list[str]:
    def ratio(a, b):
        if a is None or b is None:
            return "—"
        x = a / b
        s = f"{x:.3f}"
        return s if RATIO_RANGE[0] <= x <= RATIO_RANGE[1] else f"**{s}（範囲外）**"
    rows = {}
    for o in OUTCOMES:
        for k in ["main"] + [f"subscore_{t}" for t in SUBSCORE_TARGETS] + ["sa8"]:
            r = _by(results, o, k)
            if r is None or r["error"]:
                continue
            lin, bt, rr = r["se_lin_ic"], r.get("se_boot_ic"), r.get("se_r_ic")
            rows[f"{o} {r['label']}"] = [pp(lin), pp(bt) if bt else "—", pp(rr) if rr else "—",
                                         ratio(bt, lin), ratio(rr, lin)]
    t = pd.DataFrame(rows, index=["線形化", "ブートストラップ", "R", "ブートストラップ/線形化", "R/線形化"]).T
    t.index.name = "IC の標準誤差（ポイント）"
    lines = md(t)
    for o in OUTCOMES:
        r = _by(results, o, "main")
        if r and not r["error"] and "r_ic" in r:
            lines.append(f"- {o} 主解析の IC の点推定の差（R − Python）: {r['r_ic'] - r['ic']:.2e}")
    return lines + [""]


def build_report(payload: dict, df: pd.DataFrame) -> list[str]:
    meta, results = payload["meta"], payload["results"]
    stops = stop_conditions(results)
    lines = [
        "# 結果の表（ステップ5b）" + ("　**試運転（模擬アウトカム）**" if meta["dry_run"] else ""),
        "",
        f"- 実行したコミット: `{meta['commit']}`" + ("（src/ に未コミットの変更あり）" if meta["dirty"] else ""),
        f"- 実行日時: {meta['started']} 〜 {meta['finished']}",
        f"- 乱数シード: {meta['seed']}（ブートストラップ B = {meta['B']}）",
        f"- 信頼区間: 97.5%（z = {meta['z']:.4f}）、線形化による。割合・差はパーセントポイント（小数第2位）",
        f"- データ: ACE実施州の回答者 {meta['n_all']:,}人でデザインを指定し、解析対象は部分集団として推定",
        "",
        "## 止まる条件に当たったか",
        "",
    ]
    lines += (stops if stops else ["- 当たらなかった（エラー・診断の警告・照合の比の逸脱はいずれもなし）"]) + [""]
    for o in OUTCOMES:
        r = _by(results, o, "main")
        lines += [f"## 表A: 主解析（{o}）", ""]
        lines += table_a(r) if r and not r["error"] else ["（エラーのため表を作れない。表G参照）", ""]
    for o in OUTCOMES:
        lines += [f"## 表B: 下位スコアの副解析（{o}）", ""] + table_b(results, o)
    for o in OUTCOMES:
        lines += [f"## 表C: 副次的な解析と感度分析の一覧（{o}）", ""] + table_c(results, o)
    lines += ["## 表D: 背景（Table 1）", ""] + table_d(df)
    lines += ["## 表E: 粗い受診率", ""] + table_e(df)
    lines += ["## 表F: 欠損した人の比較（EDA と同じ内容）", ""] + table_f(df)
    lines += ["## 表G: 推定の診断の一覧", ""] + table_g(results)
    lines += ["## 表H: 照合（IC の標準誤差）", ""] + table_h(results)
    return lines


def write_outputs(payload: dict, df: pd.DataFrame) -> None:
    out = OUT_DIR / "dry_run" if payload["meta"]["dry_run"] else OUT_DIR
    (out / "results_report.md").write_text("\n".join(build_report(payload, df)) + "\n")
    diag = ["# 推定の診断（ステップ5b）", ""]
    for r in payload["results"]:
        diag += [f"## {r['outcome']} {r['label']}", "", f"- 解析対象の印: `{r['domain']}`"]
        diag += ([f"- エラー: {r['error']}", "", "```", r.get("traceback", ""), "```"] if r["error"]
                 else r["diag_report"]) + [""]
    (out / "diagnostics.md").write_text("\n".join(diag) + "\n")
    print(f"出力: {out / 'results_report.md'}、{out / 'diagnostics.md'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--dry-run", action="store_true", help="本物のアウトカムを読まず模擬の値で試す")
    ap.add_argument("--report-only", action="store_true", help="保存した results.json から表だけを作る")
    args = ap.parse_args()
    if args.report_only:
        out = OUT_DIR / "dry_run" if args.dry_run else OUT_DIR
        payload = json.loads((out / "results.json").read_text())
        df = load_data(args.dry_run)
    else:
        payload = run(args.dry_run)
        df = load_data(args.dry_run)
    write_outputs(payload, df)


if __name__ == "__main__":
    main()
