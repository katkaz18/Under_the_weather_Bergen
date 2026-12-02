# =============================================================================
# "Under the Weather?" - Table 1 (49 analysed participants), Table A.X
# (44 excluded), and included (49) vs excluded (44) comparison (reviewer AC1/E2)
#
# Run your earlier Steps 1-3 first (age calculation from REDCap birthdates +
# EMA summaries), so that age_data contains: Participant, Group,
# gender_recoded, age, mean_valence, missing_pct, n_days.
# Needs tmp_valence.csv (written by 03_diagnostic_group_models.py, 3,801 rows).
# =============================================================================
library(dplyr)
library(FSA)
library(flextable)
library(officer)

BASE <- "./work_weather/"

# -- Analysis sample (49 participants) ---------------------
df_valence <- read.csv(paste0(BASE, "tmp_valence.csv"), stringsAsFactors = FALSE)

obs_per_pid <- df_valence %>%
  mutate(pid = tolower(trimws(Participant))) %>%
  count(pid, name = "n_obs")

age_49 <- age_data %>%
  mutate(pid = tolower(trimws(Participant))) %>%
  filter(pid %in% obs_per_pid$pid) %>%
  left_join(obs_per_pid, by = "pid") %>%
  mutate(Group = factor(as.character(Group)))

cat("Participants in analysis sample:", nrow(age_49), "(should be 49)\n")
cat("Observations:", sum(age_49$n_obs), "(should be 3801)\n")
print(table(age_49$Group))

# -- Kruskal-Wallis tests ----------------------------------
kw_valence <- kruskal.test(mean_valence ~ Group, data = age_49)
kw_age     <- kruskal.test(age          ~ Group, data = age_49)
kw_days    <- kruskal.test(n_days       ~ Group, data = age_49)
kw_missing <- kruskal.test(missing_pct  ~ Group, data = age_49)
print(kw_valence); print(kw_age); print(kw_days); print(kw_missing)

fmt_p <- function(p) {
  if (is.na(p))  return("")
  if (p < .001)  return("< .001")
  if (p > .999)  return("> .999")
  paste0(".", substring(formatC(p, format = "f", digits = 3), 3))
}

# -- Post-hoc Dunn tests (uncorrected) ---------------------
dunn_valence <- dunnTest(mean_valence ~ Group, data = age_49, method = "none")
dunn_age     <- dunnTest(age          ~ Group, data = age_49, method = "none")
dunn_days    <- dunnTest(n_days       ~ Group, data = age_49, method = "none")
dunn_missing <- dunnTest(missing_pct  ~ Group, data = age_49, method = "none")
print(dunn_valence$res); print(dunn_age$res); print(dunn_days$res); print(dunn_missing$res)

sig_text <- function(dt, label) {
  r <- dt$res[dt$res$P.unadj < .05, ]
  if (nrow(r) == 0) return(paste0(label, ": no significant pairwise differences."))
  paste0(label, ": ", paste0(r$Comparison, " p = ", sapply(r$P.unadj, fmt_p), collapse = "; "), ".")
}

# -- Descriptive table -------------------------------------
summ <- function(d) {
  d %>% summarise(
    N                   = n(),
    Observations        = sum(n_obs, na.rm = TRUE),
    `Female n (%)`      = paste0(sum(gender_recoded == "Female", na.rm = TRUE), " (",
                                 round(mean(gender_recoded == "Female", na.rm = TRUE) * 100, 1), "%)"),
    `Age mean (SD)`     = paste0(round(mean(age, na.rm = TRUE), 2), " (",
                                 round(sd(age, na.rm = TRUE), 2), ")"),
    `Age range`         = paste0(round(min(age, na.rm = TRUE), 2), "-",
                                 round(max(age, na.rm = TRUE), 2)),
    `Valence mean (SD)` = paste0(round(mean(mean_valence, na.rm = TRUE), 2), " (",
                                 round(sd(mean_valence, na.rm = TRUE), 2), ")"),
    `Valence min`       = round(min(mean_valence, na.rm = TRUE), 2),
    `Valence max`       = round(max(mean_valence, na.rm = TRUE), 2),
    `Days mean (SD)`    = paste0(round(mean(n_days, na.rm = TRUE), 1), " (",
                                 round(sd(n_days, na.rm = TRUE), 1), ")"),
    `Missing (%)`       = paste0(round(mean(missing_pct, na.rm = TRUE), 1), "%"),
    .groups = "drop"
  )
}

desc_stats <- age_49 %>% group_by(Group) %>% summ() %>% mutate(Group = as.character(Group))
total_row  <- age_49 %>% summ() %>% mutate(Group = "Total")

kw_row <- data.frame(
  Group               = "Kruskal-Wallis p",
  N                   = NA,
  Observations        = NA,
  `Female n (%)`      = "",
  `Age mean (SD)`     = fmt_p(kw_age$p.value),
  `Age range`         = "",
  `Valence mean (SD)` = fmt_p(kw_valence$p.value),
  `Valence min`       = NA,
  `Valence max`       = NA,
  `Days mean (SD)`    = fmt_p(kw_days$p.value),
  `Missing (%)`       = fmt_p(kw_missing$p.value),
  check.names         = FALSE
)

final_table <- bind_rows(desc_stats, total_row, kw_row) %>%
  mutate(across(c(N, Observations, `Valence min`, `Valence max`),
                ~ ifelse(is.na(.), "", as.character(.))))

print(as.data.frame(final_table))

ft <- flextable(final_table) %>%
  set_caption(caption = "Table 1. Descriptive statistics of the analysis sample by diagnostic group.") %>%
  theme_booktabs() %>%
  bold(i = nrow(final_table) - 1) %>%
  italic(i = nrow(final_table)) %>%
  color(i = nrow(final_table), color = "gray40") %>%
  bg(i = seq(2, nrow(final_table) - 2, 2), bg = "#F5F5F5") %>%
  hline(i = nrow(final_table) - 1, border = fp_border(color = "black", width = 1)) %>%
  hline(i = nrow(final_table),     border = fp_border(color = "black", width = 0.5)) %>%
  fontsize(size = 10, part = "all") %>%
  bold(part = "header") %>%
  autofit() %>%
  add_footer_lines(values = paste(
    "Note. SD = standard deviation. Kruskal-Wallis tests used for continuous variables.",
    "Post-hoc Dunn tests (exploratory, uncorrected):",
    sig_text(dunn_age, "Age"),
    sig_text(dunn_valence, "Valence"),
    sig_text(dunn_days, "Days"),
    sig_text(dunn_missing, "Missing (%)")
  )) %>%
  italic(part = "footer")

doc <- read_docx() %>%
  body_add_par("", style = "Normal") %>%
  body_add_flextable(ft) %>%
  body_add_par("", style = "Normal")

print(doc, target = paste0(BASE, "descriptives_table_analysis_sample.docx"))
cat("Word table saved to descriptives_table_analysis_sample.docx\n")


# =============================================================================
# Included (49) vs excluded (44)
# Fisher's exact test (group, gender); Mann-Whitney for continuous variables
# =============================================================================
ema93  <- read.csv(paste0(BASE, "data/ema_analysis_ready.csv"), stringsAsFactors = FALSE)
ids_93 <- unique(tolower(trimws(ema93$Participant)))

age_93 <- age_data %>%
  mutate(pid = tolower(trimws(Participant)),
         Group = as.character(Group)) %>%
  filter(pid %in% ids_93) %>%
  mutate(Sample = factor(ifelse(pid %in% obs_per_pid$pid, "Included", "Excluded"),
                         levels = c("Included", "Excluded")))

print(table(age_93$Sample))   # should be 49 / 44

inc <- age_93 %>% filter(Sample == "Included")
exc <- age_93 %>% filter(Sample == "Excluded")

m_sd  <- function(x, d = 2) paste0(round(mean(x, na.rm = TRUE), d), " (", round(sd(x, na.rm = TRUE), d), ")")
n_pct <- function(cond) paste0(sum(cond, na.rm = TRUE), " (", round(mean(cond, na.rm = TRUE) * 100, 1), "%)")
rng   <- function(x) paste0(round(min(x, na.rm = TRUE), 2), "-", round(max(x, na.rm = TRUE), 2))

p_group   <- fisher.test(table(age_93$Group, age_93$Sample))$p.value
p_gender  <- fisher.test(table(age_93$gender_recoded, age_93$Sample))$p.value
p_age     <- wilcox.test(age          ~ Sample, data = age_93)$p.value
p_valence <- wilcox.test(mean_valence ~ Sample, data = age_93)$p.value
p_days    <- wilcox.test(n_days       ~ Sample, data = age_93)$p.value
p_missing <- wilcox.test(missing_pct  ~ Sample, data = age_93)$p.value

groups <- sort(unique(age_93$Group))

comp <- bind_rows(
  data.frame(Characteristic = "N", Included = as.character(nrow(inc)),
             Excluded = as.character(nrow(exc)), p = ""),
  data.frame(Characteristic = "Diagnostic group, n (%)", Included = "", Excluded = "",
             p = fmt_p(p_group)),
  bind_rows(lapply(groups, function(g)
    data.frame(Characteristic = paste0("   ", g),
               Included = n_pct(inc$Group == g),
               Excluded = n_pct(exc$Group == g), p = ""))),
  data.frame(Characteristic = "Female, n (%)",
             Included = n_pct(inc$gender_recoded == "Female"),
             Excluded = n_pct(exc$gender_recoded == "Female"), p = fmt_p(p_gender)),
  data.frame(Characteristic = "Age, mean (SD)", Included = m_sd(inc$age),
             Excluded = m_sd(exc$age), p = fmt_p(p_age)),
  data.frame(Characteristic = "Age range", Included = rng(inc$age),
             Excluded = rng(exc$age), p = ""),
  data.frame(Characteristic = "Valence, mean (SD)", Included = m_sd(inc$mean_valence),
             Excluded = m_sd(exc$mean_valence), p = fmt_p(p_valence)),
  data.frame(Characteristic = "Days, mean (SD)", Included = m_sd(inc$n_days, 1),
             Excluded = m_sd(exc$n_days, 1), p = fmt_p(p_days)),
  data.frame(Characteristic = "Missing (%), mean (SD)", Included = m_sd(inc$missing_pct, 1),
             Excluded = m_sd(exc$missing_pct, 1), p = fmt_p(p_missing))
)
names(comp) <- c("Characteristic",
                 paste0("Included (n = ", nrow(inc), ")"),
                 paste0("Excluded (n = ", nrow(exc), ")"),
                 "p")
print(comp)

ft_comp <- flextable(comp) %>%
  set_caption(caption = "Table A.X. Comparison of participants included in and excluded from the analysis sample.") %>%
  theme_booktabs() %>%
  fontsize(size = 10, part = "all") %>%
  bold(part = "header") %>%
  autofit() %>%
  add_footer_lines(values = paste(
    "Note. SD = standard deviation. Fisher's exact test for diagnostic group and gender;",
    "Mann-Whitney U test for continuous variables.")) %>%
  italic(part = "footer")

doc2 <- read_docx() %>%
  body_add_par("", style = "Normal") %>%
  body_add_flextable(ft_comp) %>%
  body_add_par("", style = "Normal")

print(doc2, target = paste0(BASE, "included_vs_excluded_table.docx"))
cat("Word table saved to included_vs_excluded_table.docx\n")


# =============================================================================
# Table 1 layout for the 44 excluded participants (appendix)
# (no Observations column: excluded participants have no analysed observations;
#  BD and BPD have only ~6 people each, so do not interpret these p-values)
# =============================================================================
age_44 <- age_93 %>%
  filter(Sample == "Excluded") %>%
  mutate(Group = factor(Group), n_obs = NA)

cat("Excluded participants:", nrow(age_44), "(should be 44)\n")
print(table(age_44$Group))

kw_valence44 <- kruskal.test(mean_valence ~ Group, data = age_44)
kw_age44     <- kruskal.test(age          ~ Group, data = age_44)
kw_days44    <- kruskal.test(n_days       ~ Group, data = age_44)
kw_missing44 <- kruskal.test(missing_pct  ~ Group, data = age_44)

dunn_valence44 <- dunnTest(mean_valence ~ Group, data = age_44, method = "none")
dunn_age44     <- dunnTest(age          ~ Group, data = age_44, method = "none")
dunn_days44    <- dunnTest(n_days       ~ Group, data = age_44, method = "none")
dunn_missing44 <- dunnTest(missing_pct  ~ Group, data = age_44, method = "none")

desc44  <- age_44 %>% group_by(Group) %>% summ() %>% mutate(Group = as.character(Group))
total44 <- age_44 %>% summ() %>% mutate(Group = "Total")

kw_row44 <- data.frame(
  Group               = "Kruskal-Wallis p",
  N                   = NA,
  `Female n (%)`      = "",
  `Age mean (SD)`     = fmt_p(kw_age44$p.value),
  `Age range`         = "",
  `Valence mean (SD)` = fmt_p(kw_valence44$p.value),
  `Valence min`       = NA,
  `Valence max`       = NA,
  `Days mean (SD)`    = fmt_p(kw_days44$p.value),
  `Missing (%)`       = fmt_p(kw_missing44$p.value),
  check.names         = FALSE
)

table44 <- bind_rows(desc44, total44) %>%
  select(-Observations) %>%
  bind_rows(kw_row44) %>%
  mutate(across(c(N, `Valence min`, `Valence max`),
                ~ ifelse(is.na(.), "", as.character(.))))

print(as.data.frame(table44))

ft44 <- flextable(table44) %>%
  set_caption(caption = "Table A.X. Descriptive statistics of participants excluded from the analysis sample by diagnostic group.") %>%
  theme_booktabs() %>%
  bold(i = nrow(table44) - 1) %>%
  italic(i = nrow(table44)) %>%
  color(i = nrow(table44), color = "gray40") %>%
  bg(i = seq(2, nrow(table44) - 2, 2), bg = "#F5F5F5") %>%
  hline(i = nrow(table44) - 1, border = fp_border(color = "black", width = 1)) %>%
  hline(i = nrow(table44),     border = fp_border(color = "black", width = 0.5)) %>%
  fontsize(size = 10, part = "all") %>%
  bold(part = "header") %>%
  autofit() %>%
  add_footer_lines(values = paste(
    "Note. SD = standard deviation. Kruskal-Wallis tests used for continuous variables.",
    "Post-hoc Dunn tests (exploratory, uncorrected):",
    sig_text(dunn_age44, "Age"),
    sig_text(dunn_valence44, "Valence"),
    sig_text(dunn_days44, "Days"),
    sig_text(dunn_missing44, "Missing (%)")
  )) %>%
  italic(part = "footer")

doc44 <- read_docx() %>%
  body_add_par("", style = "Normal") %>%
  body_add_flextable(ft44) %>%
  body_add_par("", style = "Normal")

print(doc44, target = paste0(BASE, "descriptives_table_excluded_44.docx"))
cat("Word table saved to descriptives_table_excluded_44.docx\n")
