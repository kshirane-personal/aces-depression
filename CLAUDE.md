# ACEs・うつ病歴と予防医療行動の格差研究（BRFSS 2024）

うつ病の診断歴がある人は予防医療行動（定期健診、インフルエンザ予防接種）を受けた割合が低いか、そしてその差は逆境的小児期体験（ACEs）が多い層ほど大きいかを、CDC BRFSS 2024データ（ACEモジュール実施の13州・地域）で検討する研究プロジェクト。

- 主仮説: ACEが多い層ほど、うつ病の診断歴による予防医療行動の差が大きい（IC = Δ(ACE 4以上) − Δ(ACE 0) が負）
- 推定するのは介入効果ではなく「格差」。設計の判断と根拠は `docs/study_design_sheet.md`（以下「設計シート」）、計画の本文は `docs/research_plan.md`
- XGBoost・SHAPによる探索的解析は本研究の範囲外（今後の課題）

## リファレンス

@docs/data_dictionary.md
@docs/analysis_workflow.md

- `docs/research_plan.md` — 研究計画書（背景・仮説・手法・意義・Limitation）
- `docs/implementation_notes.md` — `src/` のコードが何をしているかの自然言語版
- `docs/handoff/status.md` — 研究の現在地と次の作業（claude.ai のセッションとの引き継ぎ用。進め方は `docs/handoff/README.md`）

## 環境セットアップ

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

生データ（XPTファイル）は CDC からダウンロードし `data/raw/` に手動配置する（Git管理外）。

## データパイプライン


| モジュール                  | 役割                             | 実行方法                          |
| ---------------------- | ------------------------------ | ----------------------------- |
| `src/config.py`        | 変数定義・リコーディングルール・定数の**唯一の情報源**  | import して使用                   |
| `src/data_loader.py`   | BRFSS 3ソース（MAIN/V1/V2）の読み込みと統合 | `python -m src.data_loader`   |
| `src/validate_data.py` | 統合データの整合性チェック                  | `python -m src.validate_data` |
| `src/preprocess.py`    | リコーディング・ACEスコア算出・派生変数・解析対象の印・分析用データセット出力     | `python -m src.preprocess`    |
| — | 上記の副産物として `data/interim/sample_flow.md`（各段階のサンプル件数）を生成 | — |
| `src/survey_design.py` | PSUが1つしかない層をまとめる（前処理から呼ぶ。信頼区間の計算からも使う） | import して使用 |
| `src/eda.py`           | 使う変数を1つずつ記録する EDA（`outputs/eda/eda_report.md`） | `python -m src.eda` |
| `src/run_analysis.py`  | 事前に決めた解析（主解析・副解析・副次的な解析・感度分析1〜8）を本物のアウトカムで一度に実行し、表を `outputs/results/` に出す（`--dry-run` は模擬アウトカムで試す） | `python -m src.run_analysis` |
| `src/run_addendum.py`  | 凍結後に計画した追加解析（診断歴 × 現在の症状の4群比較、診断に関わる偏りの定量的バイアス分析）を一度に実行し、`outputs/results/addendum/` に出す。部品は `src/gformula.py`・`src/diagnosis_layers.py`・`src/bias_analysis.py`、検証は `src/addendum_check.py`。計画は `docs/addendum_plan_diagnosis.md`（`--dry-run` あり） | `python -m src.run_addendum` |
| `src/run_all.py`       | 全パイプラインのマスタースクリプト              | `python -m src.run_all`       |


新しい分析モジュールは `src/` に配置し、`run_all.py` のステップとして組み込む。

## 言語ルール

- コメント・docstring・print出力・ドキュメント: **日本語**
- 変数名・関数名: **英語**（Pythonの慣例に従う）
- 論文化の段階で英語に変換する。それまでは日本語優先



## コーディング規約

- 変数定義の追加・変更は必ず `src/config.py` に集約する。分析コードにマジックナンバーや変数名のハードコーディングをしない
- 乱数シード: `config.RANDOM_SEED`（42）を一貫して使用
- 図表の出力先: `outputs/figures/`、`outputs/tables/`
- データの中間出力: `data/interim/`、分析用データセット: `data/processed/`



## 統計解析上の必須ルール

- 曝露は `ADDEPEV3`（うつ病の診断歴）、アウトカムは `CHECKUP1`・`FLUSHOT7`（**別々に解析し、合成しない**）、効果修飾因子はACE合計スコアの4群（0 / 1 / 2-3 / 4以上）。虐待／家庭の機能不全の下位スコアは事前に決めた副解析で、有意性を主張しない
- 主解析の調整変数は**年齢・性別・人種・州・慢性疾患8項目**（`DIABETE4`・`CVDINFR4`・`CVDCRHD4`・`CVDSTRK3`・`CHCCOPD3`・`ASTHMA3`・`CHCKDNY2`・`CHCOCNC1`）。**社会経済的変数（所得・教育・雇用・保険・かかりつけ医・費用による受診断念）は主解析に入れない**。それらで揃えたモデルは事前に決めた副次的な解析。根拠は設計シート3-1〜3-3
- 主解析のモデルは **受診 ~ うつ病歴 × ACE 4群 + うつ病歴 × 年齢区分 + 調整変数**（`estimation.main_spec`）。「うつ病歴 × 年齢区分」は下位スコアの副解析・すべての感度分析にも入れる（設計シート6-2・9-5）。信頼区間は線形化（デルタ法）が主で、ブートストラップと R survey は照合用（設計シート9-4）
- 主な推定量は **IC = Δ(ACE 4以上) − Δ(ACE 0)**（Δ(a) はACE群 a でのうつ病歴あり・なしの受診率の差）。ロジスティック回帰の予測値から標準化で求める。**標準化の基準集団は解析対象全体**（重み付き）。オッズ比は補助的に併記するだけで、主たる結論は加法尺度に従う
- サーベイウェイト `_FINALWT` を**常に**適用し、**サーベイの抽出ウェイトとして指定する（度数の重み、例: statsmodels の `freq_weights` にしない）**。重みなし分析は感度分析7としてのみ実施
- 標準誤差の推定にはサーベイデザイン変数を使う。**`_PSU` は層 `_STSTR` の中の入れ子**として指定する（PSU番号は層ごとに振り直されている）
- 多重比較: アウトカム2つでBonferroni補正（有意水準0.025）。IC には **97.5%信頼区間**を示す。2つのアウトカムは別々に判定する
- 欠損は**完全ケース**（設計シート9-1）。主解析の対象は、曝露・ACE 8カテゴリ・両アウトカム・調整変数がすべて有効な人。多重補完は行わない
- 副次的な解析と感度分析の一覧は設計シート9-2（副次的な解析1つ＋感度分析8つ）。有意かどうかではなく、主解析と同じ向き・同程度の大きさかで判断する。**結果を見た後で主解析を入れ替えない**
- 欠損値コード 7, 9, 77, 99 は「わからない/回答拒否」であり、分析上は欠損（NaN）として扱う
- ACEスコアの算出は CDC MMWR 2023;72(26) に準拠する（8カテゴリ、完全ケース、層別は 0 / 1 / 2-3 / 4以上 の4群）。定義の根拠と出典は `docs/data_dictionary.md` の「ACEスコアの算出方法」に記載
- 主解析は必ず8カテゴリ版（`ace_score` / `ace_group`）を使う。`ace_score_ext`（10カテゴリ）と `ace_score_divrc8`（ACEDIVRC=8を0扱い）は感度分析5・6専用で、主解析に使わない
- 確認的解析は全サンプルに対する推定であり、**交差検証は行わない**
- 予防医療行動の複合指標は作らない（相関0.16〜0.21で単一次元性が支持されないため）
- DAGの定義は `docs/dag_model.txt` だけを正とする。図（`outputs/figures/dag.png`）は人が読むためのもので、調整変数の判断には使わない。DAGを変えたら `src/check_dag_paths.py` で道の開閉を確かめる



## ゴッチャ・注意点

- `LLCP2024.XPT` のファイル名にCDC原本由来の**末尾スペース**がある。`config.MAIN_DATA` で対応済みなので、パスは必ず config 経由で参照する
- BRFSSは複合サンプリングデザインを採用している。`df.mean()` 等の単純な集計は母集団を代表しない。必ずサーベイウェイトを適用する
- ACEモジュールは13州・地域でのみ実施されており、全米代表のデータではない
- `ADDEPEV3` は生涯の診断歴（「医師に抑うつ性障害と言われたことがあるか」）であり、現在のうつ状態でも、うつ病そのものでもない。**「うつ病の診断歴」と書き、「うつ病」「有病率」とは書かない**。現在の症状を指すときは `_MENT14D` を使う（感度分析4の曝露）
- PHQ-8 は BRFSS 2024 に収録されていない。現在の症状を捉える指標は `MENTHLTH` と `_MENT14D`（9が欠損コードなので要処理）
- **変数を追加したら必ず欠損値コードの登録も行う。** config の分類（欠損コードあり / なし / 個別処理）に入れれば `validate_data.py` が登録漏れを検出する。`DIABAGE4` の欠損コードは 98・99（7・9 は年齢として有効）なので、全体の規則に当てはめない
- 本研究は横断データに基づくため、因果関係は主張できない。推定するのは「格差」であり、「効果」とは書かない
- 性別限定変数を含むがん検診系5変数（`HADMAM`, `CRVCLPAP`, `CRVCLHPV`, `STOOLDN2`, `PSATEST1`）は構造的欠損のため**解析から除外**する（読み込みからも外している）
- ACE変数の `ACEPUNCH` は「親や同居の大人**同士**が互いに暴力をふるった頻度」であり、DV目撃カテゴリにのみ使用する。子ども自身が受けた暴力（身体的虐待）は `ACEHURT1`。両者を混同しない（`config.ACE_CATEGORIES` 参照）
- `DIABAGE4`（糖尿病と言われた年齢）は **98 が「わからない」**、99 が「回答拒否」。全体の欠損コードの規則（7, 9, 77, 99）に当てはまらないので、個別に処理する
- 変数の役割は `config.py` の定数名で表す（`EXPOSURE`=`ADDEPEV3`、`EXPOSURE_SA4`=`_MENT14D`、`OUTCOMES`、`CHRONIC_VARS`、`ADJUSTMENT_VARS`、`SES_VARS_SECONDARY` など。一覧は `docs/data_dictionary.md` 9節）。分析コードには変数名を直接書かず、これらを参照する
- 分析用データセットはACE実施州の回答者71,968人全員を残している（途中で終わった面接の回答者を含む。ACEモジュールの回答者 60,491人は `ace_module_respondent` の印で表す）。**解析対象は `in_main_analysis` / `in_secondary_analysis` の印で選ぶ。行を削ってからサーベイデザインを指定しない**（部分集団として推定する。設計シート9-4）。分散の推定の層は `_STSTR_COLLAPSED` を使う



## ドキュメントの棲み分けと更新ルール

半年後に再開しても現在地と判断理由を追えることを目的とする。同じ内容を2箇所に書かない。

| 文書 | 役割 | 更新するタイミング |
|---|---|---|
| `docs/research_plan.md` | 研究の**変わらない骨格**（背景・仮説・意義・Limitation） | 仮説や研究デザインそのものが変わったとき。頻繁には変わらない |
| `docs/study_design_sheet.md` | **設計の判断とその根拠の記録**。計画書の「なぜそう決めたか」はここを参照させる | 凍結後は書き換えず、変更は感度分析として追加し `analysis_workflow.md` の更新履歴に残す |
| `docs/analysis_workflow.md` | フェーズの地図と**現在地**。方針レベルの判断の正 | 下記「必ずセットで更新するもの」を参照 |
| `docs/data_dictionary.md` | 変数の定義・コーディング・二値化ルール | 同上 |
| `docs/implementation_notes.md` | `src/` が何をどの順でやっているか、埋め込まれた判断 | 同上 |
| CLAUDE.md | 運用ルールとゴッチャ | ルールやハマりどころが増えたとき |
| git コミットメッセージ | **個別の変更をなぜ行ったか**（詳細はここ） | 毎回。理由を本文に書く |
| GitHub Issues | **未決の判断**と具体的なネクストアクション | 判断が必要になったとき作成、決まったら閉じる |
| `docs/input_roadmap.md` | **一時資料**。研究内容・方法論のインプット手順と調査プロンプト | インプット完了後に削除してよい |

独立した意思決定ログは作らない。「なぜ」はコミットメッセージに書き、
`analysis_workflow.md` の更新履歴を索引として使う。

### 必ずセットで更新するもの

| 変更したもの | 一緒に更新する文書 |
|---|---|
| `config.py` の変数定義・リコーディングルール・閾値 | `docs/data_dictionary.md` |
| `src/` の処理の流れ、埋め込まれた判断 | `docs/implementation_notes.md` |
| フェーズの進捗、「仮説ベース」項目の確定、更新トリガーの発火 | `docs/analysis_workflow.md` の該当箇所 **＋ 更新履歴に1行** |
| 研究デザイン・仮説・解析手法の方針 | `docs/research_plan.md` |

`analysis_workflow.md` の更新履歴は「日付・決めたこと・根拠（コミットハッシュまたはIssue番号）」
の3点を1行で書く。理由の本文はコミットメッセージ側にあるので繰り返さない。

### Issue の書き方

背景の説明は `docs/analysis_workflow.md` へのリンク（例: `フェーズ1-3参照`）で済ませ、
Issue 側に方針の文言をコピペしない。Issue に書くのは「決めること」と「判断材料」。



## Git管理のルール

- `data/raw/` のXPTファイルはGit管理外（`.gitignore` 済み）
- `data/processed/`、`outputs/` の中身もGit管理外（コードから再生成可能）
- `_confidential`、`_internal` サフィックスのファイルは絶対にコミットしない

