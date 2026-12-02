# =============================================================================
# "Under the Weather?" - exploratory diagnostic-group models (complete R script)
# Run in RStudio AFTER 03_diagnostic_group_models.py, which writes
# tmp_valence.csv and tmp_ssd.csv.
#   Model 1: valence ~ group + centered weather + group x weather, lmer (REML)
#   Model 2: SSD     ~ same, Gamma GLMM (log link), SSD > 0, allFit check
#   Sensitivity: log(SSD + 1) group model; variance components
# Expected: valence 3,801 obs | SSD 3,555 obs | 49 participants
# =============================================================================
library(lme4)
library(lmerTest)

BASE <- "./work_weather"
df_valence <- read.csv(paste0(BASE, "/tmp_valence.csv"), stringsAsFactors=FALSE)
df_ssd     <- read.csv(paste0(BASE, "/tmp_ssd.csv"),     stringsAsFactors=FALSE)
df_valence$DiagnosticGroup <- factor(df_valence$DiagnosticGroup, levels=c("HC","ADHD","BPD","Bipolar"))
df_ssd$DiagnosticGroup     <- factor(df_ssd$DiagnosticGroup,     levels=c("HC","ADHD","BPD","Bipolar"))

cat("N valence:", nrow(df_valence), " | N SSD:", nrow(df_ssd), "\n")

# === MODEL 1: Raw valence ===
model1 <- lmer(
    ValenceMoment ~ DiagnosticGroup + Temperature_lag1_cw + SunshineDuration_cw + Rain_lag1_cw
        + DiagnosticGroup:Temperature_lag1_cw
        + DiagnosticGroup:SunshineDuration_cw
        + DiagnosticGroup:Rain_lag1_cw
        + (1|Participant),
    data = df_valence, REML = TRUE
)
print(summary(model1))
coef1 <- as.data.frame(coef(summary(model1))); coef1$Parameter <- rownames(coef1)
write.csv(coef1, paste0(BASE, "/results_model1.csv"), row.names=FALSE)

# === MODEL 2: SSD instability (Gamma GLMM) ===
model2 <- glmer(
    SSD ~ DiagnosticGroup + Temperature_lag1_cw + SunshineDuration_cw + Rain_lag1_cw
        + DiagnosticGroup:Temperature_lag1_cw
        + DiagnosticGroup:SunshineDuration_cw
        + DiagnosticGroup:Rain_lag1_cw
        + (1|Participant),
    data    = df_ssd,
    family  = Gamma(link="log"),
    control = glmerControl(optimizer="bobyqa", optCtrl=list(maxfun=2e5))
)

# Convergence check: refit with all optimizers (allFit), keep the solution with the highest log-likelihood
af2 <- allFit(model2)
ok2 <- af2[!sapply(af2, inherits, "error")]
ll2 <- sapply(ok2, logLik)
cat("\nFixed effects per optimizer:\n")
print(round(t(sapply(ok2, fixef)), 4))
cat("\nLog-likelihood per optimizer:\n")
print(ll2, digits = 10)
best <- names(which.max(ll2))
cat("\nReported solution (highest log-likelihood):", best, "\n")
model2 <- ok2[[best]]

cmp <- as.data.frame(t(sapply(ok2, fixef)))
cmp$logLik    <- ll2
cmp$Optimizer <- rownames(cmp)
write.csv(cmp, paste0(BASE, "/results_model2_allfit.csv"), row.names=FALSE)

print(summary(model2))
coef2 <- as.data.frame(coef(summary(model2))); coef2$Parameter <- rownames(coef2)
write.csv(coef2, paste0(BASE, "/results_model2.csv"), row.names=FALSE)

cat("\nResults saved to results_model1.csv, results_model2.csv and results_model2_allfit.csv\n")


# -- How many SSD = 0 per group? ---------------------------------------------
print(table(df_valence$DiagnosticGroup, df_valence$SSD == 0))

# -- Sensitivity: log(SSD + 1), LMM (REML), keeps SSD = 0 (3,801 obs) --------
model2_log <- lmer(
    log1p(SSD) ~ DiagnosticGroup + Temperature_lag1_cw + SunshineDuration_cw + Rain_lag1_cw
        + DiagnosticGroup:Temperature_lag1_cw
        + DiagnosticGroup:SunshineDuration_cw
        + DiagnosticGroup:Rain_lag1_cw
        + (1|Participant),
    data = df_valence, REML = TRUE
)
print(summary(model2_log))

coef2_log <- as.data.frame(coef(summary(model2_log))); coef2_log$Parameter <- rownames(coef2_log)
write.csv(coef2_log, paste0(BASE, "/results_model2_log.csv"), row.names = FALSE)

# -- Variance components (group models) --------------------------------------
vg1 <- as.data.frame(VarCorr(model1));      vg1$Model <- "Group model: valence"
vg2 <- as.data.frame(VarCorr(af2[[best]])); vg2$Model <- "Group model: SSD (gamma)"
vg3 <- as.data.frame(VarCorr(model2_log));  vg3$Model <- "Group model: SSD (log SSD + 1)"
vg <- rbind(vg1, vg2, vg3)
vg <- vg[, c("Model", "grp", "vcov", "sdcor")]
names(vg) <- c("Model", "Component", "Variance", "SD")
print(vg)
write.csv(vg, paste0(BASE, "/results_variance_components_group.csv"), row.names = FALSE)
print(paste("ICC group valence:", round(vg1$vcov[vg1$grp == "Participant"] / sum(vg1$vcov), 3)))
print(paste("ICC group log SSD:", round(vg3$vcov[vg3$grp == "Participant"] / sum(vg3$vcov), 3)))
print(paste("Gamma dispersion (group SSD):", round(sigma(af2[[best]])^2, 3)))
print(paste("Observations valence:", nobs(model1), "| gamma:", nobs(af2[[best]]), "| log:", nobs(model2_log)))
# For the gamma model the "Residual" row printed by R is sqrt(dispersion),
# not a residual variance: report participant variance (log scale) + dispersion, no ICC.

