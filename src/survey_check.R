# 方法C: R の survey パッケージによる Δ(a) と IC の標準誤差（照合用）
#
# src/simulation_check.py から呼ぶ。本物のアウトカムは使わない（模擬アウトカム sim_y だけ）。
#
# 使い方: Rscript src/survey_check.R <入力 parquet> <出力 csv> [dep_age]
#   dep_age = 1 なら「うつ病歴 × 年齢区分」をモデルに入れる（主解析。2026-10-20 追加、設計シート9-5）
#   入力: ACE実施州の全回答者（部分集団の外の人も含む）。列:
#     sim_y, dep, ace（水準 0/1/2-3/4以上 を 0-3 の番号で）, dom（0/1）, w, stratum, psu,
#     age_group, sex, race, state（いずれも番号）, 慢性疾患8項目
#
# 手順（設計シート6-2・9-4）:
#   1. svydesign を全回答者で作る（PSU は層の中の入れ子、重みは抽出ウェイト）
#   2. subset() で部分集団にする（先に行を絞らない）
#   3. svyglm(quasibinomial) で 受診 ~ うつ病歴 × ACE群 (+ うつ病歴 × 年齢区分) + 調整変数 を当てはめる
#   4. 部分集団の全員のうつ病歴と ACE群を書き換えた予測受診率の平均（予測マージン）を8通り求め、
#      その差として Δ(a) と IC を svycontrast で求める。予測マージンの計算は survey の
#      svypredmeans と同じ式を、うつ病歴と ACE群の両方を書き換える形にしたもの（predmeans_cf）。
#      svypredmeans は群の因子をモデルに足し算でしか入れられず、「うつ病歴 × 年齢区分」のように
#      うつ病歴が別の項にも入るモデルでは使えないため。分散は「予測値の平均のばらつき」と
#      「モデルの係数の不確かさ」の和で、両者の共分散は含まない（svypredmeans と同じ近似）。
#      方法B（共分散を含む線形化）とは厳密には同じ式ではない

suppressPackageStartupMessages({
  library(survey)
  library(arrow)
})

args <- commandArgs(trailingOnly = TRUE)
dep_age <- length(args) >= 3 && args[3] == "1"
d <- as.data.frame(read_parquet(args[1]))

lv_ace <- c("0", "1", "2-3", "4plus")
d$ace <- factor(d$ace, levels = 0:3)
for (v in c("age_group", "sex", "race", "state")) d[[v]] <- factor(d[[v]])

des <- svydesign(ids = ~psu, strata = ~stratum, weights = ~w, nest = TRUE, data = d)
sub <- subset(des, dom == 1)

chronic <- c("DIABETE4", "CVDINFR4", "CVDCRHD4", "CVDSTRK3",
             "CHCCOPD3", "ASTHMA3", "CHCKDNY2", "CHCOCNC1")
f <- as.formula(paste("sim_y ~ dep * ace +", if (dep_age) "dep:age_group +" else "",
                      "age_group + sex + race + state +", paste(chronic, collapse = " + ")))
fit <- svyglm(f, design = sub, family = quasibinomial())
if (any(is.na(coef(fit)))) stop("係数に NA があります（列が重複しています）")

# svypredmeans と同じ計算で、うつ病歴と ACE群を両方書き換える
predmeans_cf <- function(model, cells) {
  design <- model$survey.design
  w <- weights(design, "sampling")
  fits <- matrix(nrow = NROW(design), ncol = nrow(cells))
  dg_deta <- matrix(nrow = length(coef(model)), ncol = nrow(cells))
  for (i in seq_len(nrow(cells))) {
    mf <- model.frame(design)
    mf$dep <- cells$dep[i]
    mf$ace <- factor(cells$ace[i], levels = levels(d$ace))
    eta <- predict(model, newdata = mf, type = "link", se.fit = FALSE)
    fits[, i] <- model$family$linkinv(eta)
    mm <- model.matrix(terms(model), mf)
    dg_deta[, i] <- colSums(w * model$family$mu.eta(eta) * mm) / sum(w)
  }
  colnames(fits) <- cells$name
  cond <- svymean(fits, design)
  vv <- t(dg_deta) %*% vcov(model) %*% dg_deta + attr(cond, "var")
  attr(cond, "var") <- vv
  cond
}

cells <- expand.grid(dep = 0:1, ace = 0:3)
cells$name <- paste0("d", cells$dep, "_a", cells$ace)
pm <- predmeans_cf(fit, cells)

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
