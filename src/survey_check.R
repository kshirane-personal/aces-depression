# 方法C: R の survey パッケージによる Δ(a) と IC の標準誤差（ステップ4b の照合用）
#
# src/simulation_check.py から呼ぶ。本物のアウトカムは使わない（模擬アウトカム sim_y だけ）。
#
# 使い方: Rscript src/survey_check.R <入力 parquet> <出力 csv>
#   入力: ACE実施州の全回答者（部分集団の外の人も含む）。列:
#     sim_y, dep, ace（水準 0/1/2-3/4以上 を 0-3 の番号で）, dom（0/1）, w, stratum, psu,
#     age_group, sex, race, state（いずれも番号）, 慢性疾患8項目
#
# 手順（設計シート6-2・9-4）:
#   1. svydesign を全回答者で作る（PSU は層の中の入れ子、重みは抽出ウェイト）
#   2. subset() で部分集団にする（先に行を絞らない）
#   3. svyglm(quasibinomial) で 受診 ~ 調整変数 を当てはめ、svypredmeans が cell を加える。
#      cell は うつ病歴 × ACE群 の8水準の因子で、うつ病歴 × ACE群 の交互作用モデルと同じ
#   4. svypredmeans で、部分集団の全員の cell を書き換えた予測受診率の平均（予測マージン）を
#      求め、その差として Δ(a) と IC を svycontrast で求める。svypredmeans の分散は
#      「予測値の平均のばらつき」と「モデルの係数の不確かさ」の和で、両者の共分散は含まない
#      （Korn & Graubard の近似）。方法B（共分散を含む線形化）とは厳密には同じ式ではない

suppressPackageStartupMessages({
  library(survey)
  library(arrow)
})

args <- commandArgs(trailingOnly = TRUE)
d <- as.data.frame(read_parquet(args[1]))

lv_ace <- c("0", "1", "2-3", "4plus")
d$cell <- factor(paste0("d", d$dep, "_a", d$ace),
                 levels = as.vector(outer(c("d0", "d1"), 0:3, paste, sep = "_a")))
for (v in c("age_group", "sex", "race", "state")) d[[v]] <- factor(d[[v]])

des <- svydesign(ids = ~psu, strata = ~stratum, weights = ~w, nest = TRUE, data = d)
sub <- subset(des, dom == 1)

chronic <- c("DIABETE4", "CVDINFR4", "CVDCRHD4", "CVDSTRK3",
             "CHCCOPD3", "ASTHMA3", "CHCKDNY2", "CHCOCNC1")
# svypredmeans は groupfactor（cell）をモデルに自分で加えるので、ここでは調整変数だけを入れる
f <- as.formula(paste("sim_y ~ age_group + sex + race + state +",
                      paste(chronic, collapse = " + ")))
fit <- svyglm(f, design = sub, family = quasibinomial())
pm <- svypredmeans(fit, ~cell)

# Δ(a) = マージン(d1_a) − マージン(d0_a)、IC = Δ(4以上) − Δ(0)
nm <- names(coef(pm))
contr <- list()
for (a in 0:3) {
  v <- setNames(rep(0, length(nm)), nm)
  v[paste0("d1_a", a)] <- 1
  v[paste0("d0_a", a)] <- -1
  contr[[paste0("delta_", lv_ace[a + 1])]] <- v
}
contr[["IC"]] <- contr[["delta_4plus"]] - contr[["delta_0"]]
res <- svycontrast(pm, contr)

out <- data.frame(name = names(contr), estimate = as.numeric(coef(res)),
                  se = as.numeric(SE(res)))
write.csv(out, args[2], row.names = FALSE)
