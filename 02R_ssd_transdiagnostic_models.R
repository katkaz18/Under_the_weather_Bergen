# =============================================================================
# "Under the Weather?" - transdiagnostic affective instability models (complete R script)
# Run in RStudio AFTER sections 1-3 of 02_SSD_transdiagnostic.py, which write
# tmp_ssd_trans_pos.csv and tmp_ssd_trans_all.csv.
#   Main:        SSD ~ centered weather + (1|Participant), Gamma GLMM (log link), SSD > 0
#   Sensitivity: log(SSD + 1), LMM (REML), keeps SSD = 0
# Then: variance components, allFit check, DHARMa / Q-Q diagnostics.
# Install once if needed: install.packages(c("lme4", "lmerTest", "DHARMa"))
# Expected: 3,555 obs (SSD > 0) | 3,801 obs (all SSD) | 49 participants
# =============================================================================
library(lme4)
library(lmerTest)

BASE <- "./work_weather"
d_pos <- read.csv(paste0(BASE, "/tmp_ssd_trans_pos.csv"))
d_all <- read.csv(paste0(BASE, "/tmp_ssd_trans_all.csv"))
cat("N (SSD > 0):", nrow(d_pos), " | N (all SSD):", nrow(d_all), "\n")

# === MAIN: SSD, Gamma GLMM (log link) ===
cat("\n=== MAIN: SSD instability (Gamma GLMM) ===\n")
m_gamma <- glmer(
    SSD ~ Temperature_lag1_cw + SunshineDuration_cw + Rain_lag1_cw + (1|Participant),
    data    = d_pos,
    family  = Gamma(link = "log"),
    control = glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))
)
print(summary(m_gamma))
print(VarCorr(m_gamma))
c1 <- as.data.frame(coef(summary(m_gamma))); c1$Parameter <- rownames(c1)
write.csv(c1, paste0(BASE, "/results_ssd_trans_gamma.csv"), row.names = FALSE)

# === SENSITIVITY: log(SSD + 1), LMM (REML), keeps SSD = 0 ===
cat("\n=== SENSITIVITY: log(SSD + 1) ===\n")
m_log <- lmer(
    log1p(SSD) ~ Temperature_lag1_cw + SunshineDuration_cw + Rain_lag1_cw + (1|Participant),
    data = d_all, REML = TRUE
)
print(summary(m_log))
print(VarCorr(m_log))
c2 <- as.data.frame(coef(summary(m_log))); c2$Parameter <- rownames(c2)
write.csv(c2, paste0(BASE, "/results_ssd_trans_log.csv"), row.names = FALSE)

cat("\nDone. Results saved to results_ssd_trans_gamma.csv and results_ssd_trans_log.csv\n")


library(DHARMa)

# -- Variance components -----------------------------------------------------
vt1 <- as.data.frame(VarCorr(m_gamma)); vt1$Model <- "SSD transdiagnostic (gamma)"
vt2 <- as.data.frame(VarCorr(m_log));   vt2$Model <- "SSD transdiagnostic (log SSD + 1)"
vt <- rbind(vt1, vt2)
vt <- vt[, c("Model", "grp", "vcov", "sdcor")]
names(vt) <- c("Model", "Component", "Variance", "SD")
print(vt)
write.csv(vt, paste0(BASE, "/results_variance_components_trans.csv"), row.names = FALSE)
print(paste("Gamma dispersion:", round(sigma(m_gamma)^2, 3)))
print(paste("ICC log SSD:", round(vt2$vcov[vt2$grp == "Participant"] / sum(vt2$vcov), 3)))
print(paste("Observations gamma:", nobs(m_gamma), "| log:", nobs(m_log)))
# For the gamma model, report participant variance (log scale) + dispersion, no ICC.

# -- Convergence check for the gamma model (allFit) --------------------------
# In your run all optimizers gave identical estimates and logLik (-21800.3256),
# so the bobyqa warning (max|grad| = 0.0074) was a false positive.
af_t <- allFit(m_gamma)
ok_t <- af_t[!sapply(af_t, inherits, "error")]
print(round(t(sapply(ok_t, fixef)), 4))
print(sapply(ok_t, logLik), digits = 10)

# -- Diagnostics: gamma model (simulation-based residuals, DHARMa) -----------
sim <- simulateResiduals(fittedModel = m_gamma)
png(paste0(BASE, "/diagnostics_ssd_gamma.png"), width = 2000, height = 1000, res = 200)
plot(sim)
dev.off()
print(testDispersion(sim, plot = FALSE))

# -- Diagnostics: log(SSD + 1) model -----------------------------------------
png(paste0(BASE, "/diagnostics_ssd_log.png"), width = 2000, height = 1000, res = 200)
par(mfrow = c(1, 2))
qqnorm(resid(m_log), main = "Q-Q plot of residuals"); qqline(resid(m_log))
plot(fitted(m_log), resid(m_log), xlab = "Fitted values", ylab = "Residuals",
     main = "Residuals vs fitted"); abline(h = 0)
dev.off()

# -- Software versions for the Methods ---------------------------------------
R.version.string
packageVersion("lme4")
packageVersion("lmerTest")
