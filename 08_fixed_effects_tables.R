# =============================================================================
# "Under the Weather?" - fixed-effect estimate tables as plain Word files
# Reads the results CSVs written by 01_primary_valence_models.py, 02R and 03R. Writes one .docx
# per table to BASE/tables/.
#   Table A  Primary model of momentary valence (Model 1, centered, statsmodels)
#   Table B  Transdiagnostic SSD: gamma GLMM and log(SSD + 1) sensitivity
#   Table C  Diagnostic-group models: valence, SSD gamma, log(SSD + 1)
#   Table S1 Group SSD gamma GLMM: fixed-effect estimates across optimizers (allFit)
# Columns: B, SE, 95% CI, test statistic, p (uncorrected).
# 95% CI: t-based with Satterthwaite df when the file has a df column (lmerTest),
#         otherwise Wald z (glmer, statsmodels).
# Gamma models: estimates on the log scale (exp(B) = ratio of expected SSD).
# Table captions are short placeholders: change the numbers and wording to match
# the manuscript.
# =============================================================================
library(dplyr)
library(flextable)
library(officer)

BASE <- "./work_weather/"
OUT  <- paste0(BASE, "tables/")
dir.create(OUT, showWarnings = FALSE)

# -- Helpers -----------------------------------------------------------------
fmt_num <- function(x, d = 3) {
  out <- formatC(round(x, d), format = "f", digits = d)
  sub("^-", "\u2212", out)                         # typographic minus
}
fmt_p <- function(p) {
  sapply(p, function(v) {
    if (is.na(v))  return("")
    if (v < .001)  return("< .001")
    if (v > .999)  return("> .999")
    paste0(".", substring(formatC(v, format = "f", digits = 3), 3))
  })
}

# Read an R or Python coefficient CSV and compute the 95% CI
read_fe <- function(file) {
  d <- read.csv(paste0(BASE, file), check.names = FALSE, stringsAsFactors = FALSE)
  stat_col <- grep("value$", names(d), value = TRUE)[1]   # "t value" or "z value"
  p_col    <- grep("^Pr\\(", names(d), value = TRUE)[1]   # "Pr(>|t|)" or "Pr(>|z|)"
  crit <- if ("df" %in% names(d)) qt(0.975, d$df) else qnorm(0.975)
  data.frame(
    Parameter = d$Parameter,
    B         = d$Estimate,
    SE        = d[["Std. Error"]],
    lo        = d$Estimate - crit * d[["Std. Error"]],
    hi        = d$Estimate + crit * d[["Std. Error"]],
    stat      = d[[stat_col]],
    p         = d[[p_col]],
    stat_name = ifelse(grepl("^t", stat_col), "t", "z"),
    check.names = FALSE
  )
}

# One model -> display rows
fe_rows <- function(fe) {
  data.frame(
    Parameter = fe$Parameter,
    B         = fmt_num(fe$B),
    SE        = fmt_num(fe$SE),
    `95% CI`  = paste0("[", fmt_num(fe$lo), ", ", fmt_num(fe$hi), "]"),
    Statistic = paste0(fe$stat_name, " = ", fmt_num(fe$stat, 2)),
    p         = fmt_p(fe$p),
    check.names = FALSE
  )
}

# Several models -> one table with a model header row above each block
stack_models <- function(models) {
  bind_rows(lapply(names(models), function(m) {
    bind_rows(data.frame(Parameter = m, B = "", SE = "", `95% CI` = "",
                         Statistic = "", p = "", check.names = FALSE),
              fe_rows(models[[m]]))
  }))
}

plain_table <- function(df, caption, note, header_rows = integer(0)) {
  ft <- flextable(df) %>%
    set_caption(caption = caption) %>%
    font(fontname = "Times New Roman", part = "all") %>%
    fontsize(size = 10, part = "all") %>%
    bold(part = "header") %>%
    border_remove() %>%
    hline_top(border = fp_border(width = 1), part = "header") %>%
    hline_bottom(border = fp_border(width = 1), part = "header") %>%
    hline_bottom(border = fp_border(width = 1), part = "body") %>%
    align(j = 2:ncol(df), align = "right", part = "all") %>%
    add_footer_lines(values = note) %>%
    fontsize(size = 9, part = "footer") %>%
    autofit()
  if (length(header_rows)) ft <- ft %>% bold(i = header_rows, part = "body") %>% italic(i = header_rows, part = "body")
  ft
}

save_table <- function(ft, filename, landscape = FALSE) {
  doc <- read_docx() %>% body_add_flextable(ft)
  if (landscape) doc <- body_end_section_landscape(doc)   # content above becomes landscape
  print(doc, target = paste0(OUT, filename))
  cat("Saved:", paste0(OUT, filename), "\n")
}


# -- Table A: primary model of momentary valence (centered) ------------------
fe_A <- read_fe("results_model1_primary.csv")
tab_A <- fe_rows(fe_A)
print(tab_A)
save_table(
  plain_table(tab_A,
    caption = "Table X. Fixed effects of the mixed-effects model of momentary affect (valence).",
    note = paste("Note. Linear mixed model (REML) with a random intercept per participant; 3,801 observations",
                 "from 49 participants. All time-varying predictors person-mean centered (_cw).",
                 "95% CI = Wald confidence interval. p values uncorrected.")),
  "Table_fixed_effects_Model1_valence.docx")


# -- Table B: transdiagnostic affective instability (SSD) --------------------
models_B <- list(
  "Gamma GLMM (log link), SSD > 0"         = read_fe("results_ssd_trans_gamma.csv"),
  "Sensitivity: log(SSD + 1), LMM (REML)"  = read_fe("results_ssd_trans_log.csv")
)
tab_B <- stack_models(models_B)
hdr_B <- which(tab_B$Parameter %in% names(models_B))
print(tab_B)
save_table(
  plain_table(tab_B,
    caption = "Table X. Fixed effects of the models of affective instability (squared successive differences, SSD).",
    note = paste("Note. Random intercept per participant. Gamma model: 3,555 observations with SSD > 0;",
                 "log(SSD + 1) model: 3,801 observations; 49 participants. Weather predictors person-mean centered (_cw).",
                 "Gamma estimates are on the log scale (exp(B) = ratio of expected SSD), with Wald 95% CI;",
                 "log(SSD + 1) model: t-based 95% CI with Satterthwaite df. p values uncorrected."),
    header_rows = hdr_B),
  "Table_fixed_effects_SSD_transdiagnostic.docx")


# -- Table C: exploratory diagnostic-group models ----------------------------
models_C <- list(
  "Valence, LMM (REML)"                    = read_fe("results_model1.csv"),
  "SSD, gamma GLMM (log link), SSD > 0"    = read_fe("results_model2.csv"),
  "Sensitivity: log(SSD + 1), LMM (REML)"  = read_fe("results_model2_log.csv")
)
tab_C <- stack_models(models_C)
hdr_C <- which(tab_C$Parameter %in% names(models_C))
print(tab_C)
save_table(
  plain_table(tab_C,
    caption = "Table X. Fixed effects of the exploratory diagnostic-group models.",
    note = paste("Note. Random intercept per participant; HC = reference group. Valence and log(SSD + 1) models:",
                 "3,801 observations; gamma model: 3,555 observations with SSD > 0; 49 participants.",
                 "Weather predictors person-mean centered (_cw). Gamma estimates on the log scale with Wald 95% CI",
                 "(Nelder-Mead solution, see Table S1); LMMs: t-based 95% CI with Satterthwaite df.",
                 "p values uncorrected (exploratory)."),
    header_rows = hdr_C),
  "Table_fixed_effects_group_models.docx", landscape = TRUE)


# -- Table S1: group SSD gamma GLMM across optimizers (allFit) ---------------
af <- read.csv(paste0(BASE, "results_model2_allfit.csv"), check.names = FALSE, stringsAsFactors = FALSE)
est_cols <- setdiff(names(af), c("logLik", "Optimizer"))
est <- t(as.matrix(af[, est_cols]))              # rows = parameters, columns = optimizers
colnames(est) <- af$Optimizer

opt_label <- function(x) {
  x <- sub("^nloptwrap\\.NLOPT_LN_NELDERMEAD$", "nloptwrap (Nelder\u2013Mead)", x)
  sub("^nloptwrap\\.NLOPT_LN_BOBYQA$",          "nloptwrap (BOBYQA)", x)
}

tab_S1 <- data.frame(Parameter = rownames(est), check.names = FALSE)
for (o in colnames(est)) tab_S1[[opt_label(o)]] <- fmt_num(est[, o], 4)
tab_S1[["Max. difference"]] <- formatC(apply(est, 1, function(v) max(v) - min(v)), format = "f", digits = 4)
tab_S1 <- rbind(tab_S1,
                c("Log-likelihood", formatC(af$logLik, format = "f", digits = 2), ""))
print(tab_S1)
cat("Largest difference across optimizers:", max(apply(est, 1, function(v) max(v) - min(v))), "\n")

save_table(
  plain_table(tab_S1,
    caption = paste("Table S1. Fixed-effect estimates of the diagnostic-group gamma GLMM for affective",
                    "instability (SSD) across optimizers (allFit, lme4)"),
    note = paste("Note. Estimates are on the log scale. Max. difference = largest minus smallest estimate across",
                 "optimizers. Optimizers that failed are not shown. Weather predictors are person-mean centered (_cw);",
                 "HC is the reference group.")),
  "Table_S1_allFit_optimizers.docx", landscape = TRUE)
