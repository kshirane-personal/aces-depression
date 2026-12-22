"""
追加解析（凍結後に計画。docs/addendum_plan_diagnosis.md）を本物のアウトカムで一度に実行する

- 追加解析1: うつ病の診断歴 × 現在の症状 の4群比較（src/diagnosis_layers.py）
- 追加解析2: 診断に関わる偏りの定量的バイアス分析（src/bias_analysis.py）

守ること（主解析の src/run_analysis.py と同じ）:
- 推定・標準化・信頼区間は各モジュールのまま使う（このファイルは呼び出して記録するだけ）
- データは ACE実施州の全回答者71,968人を渡し、解析対象は印の列で部分集団として扱う
- 結果を見て解析を変えない。エラー・推定の診断の警告・照合の比の逸脱（0.9〜1.1 の外）は
  記録してレポートの冒頭に示す（止まる条件。直して流し直さない）

実行:
  python -m src.run_addendum               本番。outputs/results/addendum/ に結果・表・図を出す
  python -m src.run_addendum --dry-run     試運転。本物のアウトカムを読まず、模擬の値に置き換える（B も小さくする）
  python -m src.run_addendum --report-only 保存した結果から表と図だけを作り直す（推定はしない）
"""
import argparse
import json
import time
import traceback
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

from src.config import OUTCOMES, RANDOM_SEED, ADDENDUM_B_BOOT, BIAS_REFERENCE, PROJECT_ROOT
from src.run_analysis import load_data, git_state, Z, RATIO_RANGE, B_BOOT_DRY
from src.variance import make_design
from src import diagnosis_layers as dl
from src import bias_analysis as ba
from src import addendum_figures as af
from src.notebook_figures import setup_style, RESULTS_JSON

OUT_DIR = PROJECT_ROOT / "outputs" / "results" / "addendum"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"


def _key(name) -> str:
    return "|".join(str(x) for x in name)


def run_layers(df, outcome, design, B) -> dict:
    """追加解析1。点推定・線形化を先に保存し、ブートストラップは別に行う（失敗しても前者を失わない）"""
    rec = {"outcome": outcome, "error": None, "boot_error": None, "warnings": [], "se_boot": None}
    t0 = time.time()
    try:
        res = dl.estimate_layers(df, outcome, design, B=0)
        idx = list(res.estimates.index)
        rec.update(n=res.n, levels=res.levels, converged=res.diagnostics.converged,
                   estimates={_key(k): float(v) for k, v in res.estimates.items()},
                   se_lin={_key(k): float(v) for k, v in res.se_lin.items()},
                   diag_report=res.diagnostics.report(), warnings=res.diagnostics.warnings,
                   beta=dict(zip(res.column_names, map(float, res.beta))))
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"
        rec["traceback"] = traceback.format_exc()
        rec["seconds"] = time.time() - t0
        return rec
    try:
        lp = dl.prepare_layers(df, outcome)
        se_boot, n_fail = dl.bootstrap_layers(lp, res.beta, design, B, RANDOM_SEED)
        rec["se_boot"] = {_key(k): float(v) for k, v in zip(idx, se_boot)}
        rec["n_boot_fail"] = n_fail
    except Exception as e:
        rec["boot_error"] = f"{type(e).__name__}: {e}"
        rec["boot_traceback"] = traceback.format_exc()
    rec["seconds"] = time.time() - t0
    return rec


def run_bias(df, outcome, design, B) -> tuple[dict, pd.DataFrame | None, pd.DataFrame | None]:
    """追加解析2。格子と転換点を先に保存し、代表点のブートストラップは別に行う"""
    rec = {"outcome": outcome, "error": None, "boot_error": None, "warnings": [], "boot_reference": None}
    t0 = time.time()
    grid = tip = None
    try:
        inp = ba.estimate_inputs(df, outcome)
        if not (inp.main_converged and inp.dx_converged):
            rec["warnings"].append("主解析のモデルか診断歴のモデルが収束しませんでした")
        grid = ba.run_grid(inp, design)
        tip = ba.tipping_table(inp)
        rec.update(n=inp.n, levels=inp.levels, delta=inp.delta.tolist(), p=inp.p.tolist(),
                   p_crude=inp.p_crude.tolist(), infeasible={str(k): v for k, v in inp.infeasible.items()})
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"
        rec["traceback"] = traceback.format_exc()
        rec["seconds"] = time.time() - t0
        return rec, grid, tip
    try:
        ref = grid[(grid.scenario == "S1") & np.isclose(grid.Se, BIAS_REFERENCE[0])
                   & np.isclose(grid.k, BIAS_REFERENCE[1])].iloc[0]
        boot = ba.bootstrap_reference(df, outcome, design, B=B, seed=RANDOM_SEED)
        boot["se_lin"] = [float(ref[f"se[{a}]"]) for a in inp.levels]
        boot["se_lin_ic"] = float(ref.se_ic)
        rec["boot_reference"] = boot
    except Exception as e:
        rec["boot_error"] = f"{type(e).__name__}: {e}"
        rec["boot_traceback"] = traceback.format_exc()
    rec["seconds"] = time.time() - t0
    return rec, grid, tip


def run(dry_run: bool) -> dict:
    out = OUT_DIR / "dry_run" if dry_run else OUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    df = load_data(dry_run)
    dl.add_layer_flag(df)
    design = make_design(df)
    B = B_BOOT_DRY if dry_run else ADDENDUM_B_BOOT
    meta = {**git_state(), "started": datetime.now().isoformat(timespec="seconds"), "seed": RANDOM_SEED,
            "B": B, "dry_run": dry_run, "z": Z, "n_all": len(df)}
    layers, bias, grids, tips = {}, {}, [], []
    for o in OUTCOMES:
        layers[o] = run_layers(df, o, design, B)
        print(f"  {o} 追加解析1: {'エラー' if layers[o]['error'] else 'OK'}（{layers[o]['seconds']:.0f}秒）", flush=True)
        bias[o], g, t = run_bias(df, o, design, B)
        print(f"  {o} 追加解析2: {'エラー' if bias[o]['error'] else 'OK'}（{bias[o]['seconds']:.0f}秒）", flush=True)
        if g is not None:
            grids.append(g)
            tips.append(t)
    meta["finished"] = datetime.now().isoformat(timespec="seconds")
    payload = {"meta": meta, "layers": layers, "bias": bias}
    (out / "results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1))
    if grids:
        pd.concat(grids).to_csv(out / "bias_grid.csv", index=False)
        pd.concat(tips).to_csv(out / "bias_tipping.csv", index=False)
    return payload


# ---------------------------------------------------------------------------
# 止まる条件とレポート
# ---------------------------------------------------------------------------

def stop_conditions(payload) -> list[str]:
    """エラー・推定の診断の警告・照合の比の逸脱（主に見る推定量と代表点）・失敗したブートストラップの繰り返し"""
    lines = []
    for part, name in (("layers", "追加解析1"), ("bias", "追加解析2")):
        for o, r in payload[part].items():
            if r["error"]:
                lines.append(f"- **エラー**: {o} {name}: {r['error']}")
            if r.get("boot_error"):
                lines.append(f"- **エラー（ブートストラップ）**: {o} {name}: {r['boot_error']}")
            for m in r.get("warnings", []):
                lines.append(f"- **診断の警告**: {o} {name}: {m}")
    for o, r in payload["layers"].items():
        if r["error"] or not r.get("se_boot"):
            continue
        if r.get("n_boot_fail"):
            lines.append(f"- **ブートストラップの失敗**: {o} 追加解析1: {r['n_boot_fail']}回（除いて計算）")
        for k, v in r["se_lin"].items():
            if k.split("|")[0] not in dl.PRIMARY:     # 照合の比は主に見る2つの比較で判定する（計画書2-6）
                continue
            ratio = r["se_boot"][k] / v
            if not RATIO_RANGE[0] <= ratio <= RATIO_RANGE[1]:
                lines.append(f"- **照合の比が範囲外**: {o} 追加解析1 {k}: ブートストラップ/線形化 = {ratio:.3f}")
    for o, r in payload["bias"].items():
        if r["error"] or not r.get("boot_reference"):
            continue
        b = r["boot_reference"]
        if b.get("n_fail"):
            lines.append(f"- **ブートストラップの失敗**: {o} 追加解析2: {b['n_fail']}回（除いて計算）")
        for a, sb, sl in zip(r["levels"] + ["IC"], b["se_boot"] + [b["se_boot_ic"]], b["se_lin"] + [b["se_lin_ic"]]):
            if not RATIO_RANGE[0] <= sb / sl <= RATIO_RANGE[1]:
                lines.append(f"- **照合の比が範囲外**: {o} 追加解析2（代表点）{a}: ブートストラップ/線形化 = {sb / sl:.3f}")
    return lines


def _md(t: pd.DataFrame) -> list[str]:
    t = t.reset_index()
    out = ["| " + " | ".join(str(c) for c in t.columns) + " |", "|" + "---|" * len(t.columns)]
    for row in t.itertuples(index=False):
        out.append("| " + " | ".join(str(v) for v in row) + " |")
    return out + [""]


def main_delta_check(payload) -> list[str]:
    """追加解析2で計算し直した主解析の Δ(a) が、凍結時の結果（outputs/results/results.json）と一致するか"""
    if payload["meta"]["dry_run"] or not RESULTS_JSON.exists():
        return ["- 試運転のため確認しない", ""]
    frozen = json.loads(RESULTS_JSON.read_text())["results"]
    lines = []
    for o, r in payload["bias"].items():
        if r["error"]:
            continue
        f = next(x for x in frozen if x["outcome"] == o and x["key"] == "main")
        d = max(abs(r["delta"][j] - f["delta"][a]) for j, a in enumerate(r["levels"]))
        lines.append(f"- {o}: 差の最大 {d:.1e}")
    return lines + [""]


def report(payload, grid, tip, out) -> None:
    m = payload["meta"]
    L = ["# 追加解析の結果（凍結後に計画。`docs/addendum_plan_diagnosis.md`）", "",
         f"- 実行: {m['started']} 〜 {m['finished']}、コミット `{m['commit'][:7]}`"
         f"{'（src に未コミットの変更あり）' if m['dirty'] else ''}",
         f"- {'**試運転（模擬アウトカム）**' if m['dry_run'] else '本物のアウトカム'}、ブートストラップ B = {m['B']}（シード {m['seed']}）、"
         f"97.5%信頼区間（z = {m['z']:.4f}）",
         "- 探索的な解析。主解析の判定は変えない（設計シート9-6・9-7）", ""]
    if m["dry_run"]:
        L += [f"- 試運転では B = {m['B']} と小さいため、照合の比は偶然で範囲外になりやすい（止まる条件の判定は本番で行う）", ""]
    L += [
         "## 止まる条件に当たったか", ""]
    sc = stop_conditions(payload)
    L += (sc or ["- 当たらなかった"]) + [""]

    L += ["## 追加解析1: 診断歴 × 現在の症状", ""]
    ok_layers = all(not r["error"] for r in payload["layers"].values())
    if ok_layers:
        L += ["### 4群の標準化受診率（%、全体）", ""] + _md(af.rate_table(payload))
        for o in OUTCOMES:
            r = payload["layers"][o]
            L += [f"### {o}（解析対象 {r['n']:,}人）", "", "受診率の差（ポイント、97.5%信頼区間）", ""]
            L += _md(af.contrast_table(payload, o))
            if r["se_boot"]:
                prim = [r["se_boot"][k] / v for k, v in r["se_lin"].items() if k.split("|")[0] in dl.PRIMARY]
                allr = [r["se_boot"][k] / v for k, v in r["se_lin"].items()]
                L += [f"標準誤差の比（ブートストラップ/線形化）: 主に見る2つの比較 {min(prim):.3f}〜{max(prim):.3f}"
                      f"（止まる条件の判定に使う）、全推定量 {min(allr):.3f}〜{max(allr):.3f}（参考）", ""]
            sk = f"{dl.SYMPOP[0]}|{dl.ALL}"
            L += [f"k の目安（{dl.SYMPOP[1]}、全体）: {af.ci_str(r['estimates'][sk], r['se_lin'][sk])}", ""]
            L += ["推定の診断:", ""] + r["diag_report"] + [""]
    L += ["## 追加解析2: 定量的バイアス分析", ""]
    ok_bias = all(not r["error"] for r in payload["bias"].values())
    if ok_bias and grid is not None:
        L += ["### 主解析の Δ(a) との一致（計算し直した値と凍結時の結果）", ""] + main_delta_check(payload)
        L += ["### 診断歴の割合と、仮定した Se での真の有病割合", "",
              "π = p̃ / Se。括弧内は、本人の予測した診断歴の割合が Se 以上の人の重み付きの割合"
              "（全員の ACE をその群に書き換えたとき。その層では Se が一定という仮定が矛盾する）。", ""]
        L += _md(af.prevalence_table(payload))
        L += ["### 差が0になる k（ポイント、シナリオS1）", "",
              "読み方1: 生涯にうつ病にかかったかどうかで比べた差が0になる k。読み方2: 診断の上乗せを除いた差が0になる k（= Δ）。"
              "「0で既に負」は、観測された Δ が負で、k = 0 でも補正した差が負であること。"
              "近似の誤差（計画書4節の3b）のため、本当に必要な k はこれより小さい可能性がある。", ""]
        L += _md(af.tipping_summary(tip, payload))
        for o in OUTCOMES:
            L += [f"### 代表点の補正した値（{o}、シナリオS1、ポイント）", ""] + _md(af.point_table(grid, o))
        L += ["シナリオS1では、IC の2つの読み方は一致する（2つの差は全群で Se × k ずつ違い、差の差では消えるため）。"
              "k を大きくすると IC は機械的に負の側へ動く（ACE 4以上のほうが診断歴の割合 p̃ が大きく、補正の倍率 g が大きいため）。"
              "これは仮定から生じる動きであり、データが修飾を示すことを意味しない。", ""]
        L += [f"### シナリオS2・S3（代表点 Se = {BIAS_REFERENCE[0]}、k = {100 * BIAS_REFERENCE[1]:.0f}）", ""]
        L += _md(af.scenario_table(grid))
        L += ["### ブートストラップとの照合（代表点、シナリオS1）", ""]
        for o in OUTCOMES:
            b = payload["bias"][o]["boot_reference"]
            if not b:
                L.append(f"- {o}: ブートストラップはエラーで計算できなかった")
                continue
            ratios = [sb / sl for sb, sl in zip(b["se_boot"] + [b["se_boot_ic"]], b["se_lin"] + [b["se_lin_ic"]])]
            L.append(f"- {o}: 比（ブートストラップ/線形化）{min(ratios):.3f}〜{max(ratios):.3f}"
                     f"（失敗した繰り返し {b.get('n_fail', 0)}回）")
        L.append("")
    L += ["## 図", "", "- `outputs/figures/addendum_layers.png`", "- `outputs/figures/addendum_bias.png`", ""]
    (out / "report.md").write_text("\n".join(L))


def figures(payload, grid, dry_run) -> None:
    setup_style()
    suffix = "_dry_run" if dry_run else ""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    main = None if dry_run else af.load_main_results()
    if all(not r["error"] for r in payload["layers"].values()):
        af.fig_layers(payload, main).savefig(FIG_DIR / f"addendum_layers{suffix}.png", dpi=200)
    if grid is not None and all(not r["error"] for r in payload["bias"].values()) \
            and all(not r["error"] for r in payload["layers"].values()):
        af.fig_bias(grid, payload).savefig(FIG_DIR / f"addendum_bias{suffix}.png", dpi=200)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    out = OUT_DIR / "dry_run" if args.dry_run else OUT_DIR
    if not args.report_only:
        run(args.dry_run)
    payload, grid, tip = af.load(out)
    report(payload, grid, tip, out)
    figures(payload, grid, args.dry_run)
    print(f"→ {out / 'report.md'}")


if __name__ == "__main__":
    main()
