# =============================================================================
# "Under the Weather?" —  forest plots of the diagnostic-group models, coefficients with 95% CI 
#   Model 1: beta (valence points), t-based CI with Satterthwaite df (lmerTest)
#   Model 2: exp(beta) on log axis (ratio of expected SSD), Wald CI
# =============================================================================
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from scipy import stats

# ── Shared settings ───────────────────────────────────────
VAR_COLORS = {
    "sunshine":    "#BA7517",
    "temperature": "#185FA5",
    "rain":        "#0F6E56",
    "group":       "#534AB7",
}
GROUP_HATCH = {None:"", "Bipolar":"///", "ADHD":"...", "BPD":"xxx"}

section_starts       = [0, 3, 6, 9, 12]
section_ends         = [3, 6, 9, 12, 15]
section_labels       = ["Weather main effects",
                         "Group main effects",
                         "Temperature × Group",
                         "Sunshine × Group",
                         "Rain × Group"]
section_colors       = ["#FFFBF0","#F5F3FF","#EFF6FF","#FFFBF0","#F0FDF8"]
section_label_colors = ["#8A5A0A","#3A2E8A","#0E3D6E","#8A5A0A","#0A4A38"]

BASE = "./work_weather/figs/"
import os
os.makedirs(BASE, exist_ok=True)

# ── Data: read from all_results ─────────────────
# (label, parameter name in R output, variable type, group)
TERMS = [
    # Weather main effects
    ("SunshineDuration",      "SunshineDuration_cw",                         "sunshine",    None),
    ("Temperature_lag1",      "Temperature_lag1_cw",                         "temperature", None),
    ("Rain_lag1",             "Rain_lag1_cw",                                "rain",        None),
    # Group main effects
    ("Bipolar vs HC",         "DiagnosticGroupBipolar",                      "group",       "Bipolar"),
    ("BPD vs HC",             "DiagnosticGroupBPD",                          "group",       "BPD"),
    ("ADHD vs HC",            "DiagnosticGroupADHD",                         "group",       "ADHD"),
    # Temperature interactions
    ("Bipolar × Temperature", "DiagnosticGroupBipolar:Temperature_lag1_cw",  "temperature", "Bipolar"),
    ("BPD × Temperature",     "DiagnosticGroupBPD:Temperature_lag1_cw",      "temperature", "BPD"),
    ("ADHD × Temperature",    "DiagnosticGroupADHD:Temperature_lag1_cw",     "temperature", "ADHD"),
    # Sunshine interactions
    ("Bipolar × Sunshine",    "DiagnosticGroupBipolar:SunshineDuration_cw",  "sunshine",    "Bipolar"),
    ("BPD × Sunshine",        "DiagnosticGroupBPD:SunshineDuration_cw",      "sunshine",    "BPD"),
    ("ADHD × Sunshine",       "DiagnosticGroupADHD:SunshineDuration_cw",     "sunshine",    "ADHD"),
    # Rain interactions
    ("Bipolar × Rain",        "DiagnosticGroupBipolar:Rain_lag1_cw",         "rain",        "Bipolar"),
    ("BPD × Rain",            "DiagnosticGroupBPD:Rain_lag1_cw",             "rain",        "BPD"),
    ("ADHD × Rain",           "DiagnosticGroupADHD:Rain_lag1_cw",            "rain",        "ADHD"),
]

def build_data(model_label, ratio=False):
    """Coefficient and 95% CI per term.
    CI: t-based with Satterthwaite df (lmerTest, 'df' column present), otherwise Wald z (glmer).
    ratio=True: exp(β) and exp(CI) (gamma model, log link)."""
    res = all_results[all_results["Model"] == model_label].dropna(axis=1, how="all").set_index("Parameter")
    missing = [param for _, param, _, _ in TERMS if param not in res.index]
    if missing:
        raise KeyError(f"{model_label}: parameters not found in results: {missing}")
    out = []
    for label, param, vtype, grp in TERMS:
        r = res.loc[param]
        crit = stats.t.ppf(0.975, r["df"]) if "df" in res.columns else stats.norm.ppf(0.975)
        est, lo, hi = r["B"], r["B"] - crit * r["SE"], r["B"] + crit * r["SE"]
        if ratio:
            est, lo, hi = np.exp(est), np.exp(lo), np.exp(hi)
        out.append((label, est, lo, hi, r["p"], vtype, grp))
    return out

model1_data = build_data("Model 1")
model2_data = build_data("Model 2", ratio=True)

# ── Plot function ─────────────────────────────────────────
def make_forest_plot(data, title, filename, xlabel, ratio=False):

    n     = len(data)
    y_pos = list(range(n))[::-1]
    ref   = 1.0 if ratio else 0.0

    fig, ax = plt.subplots(figsize=(13, 10))
    if ratio:
        ax.set_xscale("log")

    # x-limits from the CIs (room for the * marker); computed on the log scale for ratios
    tf  = np.log10 if ratio else (lambda v: v)
    itf = (lambda v: 10 ** v) if ratio else (lambda v: v)
    lo_all = min(tf(d[2]) for d in data); hi_all = max(tf(d[3]) for d in data)
    pad  = 0.08 * (hi_all - lo_all)
    xmin = itf(min(lo_all, tf(ref)) - pad)
    xmax = itf(max(hi_all, tf(ref)) + pad + 0.30 * (hi_all - lo_all))   # extra room for the legend
    label_x = itf(tf(xmin) - 0.23 * (tf(xmax) - tf(xmin)))

    # Section backgrounds and vertical labels
    for start, end, label, bg, lc in zip(
            section_starts, section_ends,
            section_labels, section_colors, section_label_colors):

        y_bottom = n - end - 0.5
        y_top    = n - start - 0.5
        mid_y    = (y_bottom + y_top) / 2

        ax.axhspan(y_bottom, y_top, color=bg, zorder=0)

        ax.text(label_x, mid_y, label,
                fontsize=10, fontweight="bold", color=lc,
                va="center", ha="center", rotation=90,
                bbox=dict(boxstyle="round,pad=0.4",
                          facecolor=bg, edgecolor=lc,
                          linewidth=1.2, alpha=0.95))

    # Bars (coefficient) + error bars (95% CI)
    for y, (label, est, lo, hi, p, vtype, grp) in zip(y_pos, data):

        color = VAR_COLORS[vtype]
        hatch = GROUP_HATCH[grp]
        sig   = p < 0.05
        alpha = 0.88 if sig else 0.40

        # Bar from the reference value (0, or 1 for ratios) to the estimate
        ax.barh(y, est - ref, left=ref, color=color, hatch=hatch, alpha=alpha,
                edgecolor=color, linewidth=0.8, height=0.60,
                zorder=2)

        # Error bar — 95% CI
        ax.errorbar(est, y, xerr=[[est - lo], [hi - est]],
                    fmt="none", color="black",
                    linewidth=1.1, capsize=4, capthick=1.1,
                    zorder=3)

        # Significance marker — just beyond the CI end
        if sig:
            if est >= ref:
                xm = itf(tf(hi) + 0.015 * (tf(xmax) - tf(xmin)))
            else:
                xm = itf(tf(lo) - 0.035 * (tf(xmax) - tf(xmin)))
            ax.annotate("*", (xm, y),
                        fontsize=14, color="black",
                        va="center", fontweight="bold")

    # Reference line
    ax.axvline(ref, color="black", linewidth=1.0, zorder=4)

    # Section dividers
    for cut in [2.5, 5.5, 8.5, 11.5]:
        ax.axhline(n - 1 - cut, color="gray",
                   linewidth=0.8, linestyle="-", alpha=0.4, zorder=2)

    # Axes
    ax.set_yticks(y_pos)
    ax.set_yticklabels([d[0] for d in data], fontsize=12)
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(-0.5, n - 0.5)
    ax.grid(axis="x", alpha=0.15, zorder=0)
    if ratio:
        from matplotlib.ticker import NullLocator
        ticks = [t for t in [0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4] if xmin <= t <= xmax]
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t:g}" for t in ticks])

    # Legend
    color_patches = [
        mpatches.Patch(color=VAR_COLORS["sunshine"],    label="Sunshine duration"),
        mpatches.Patch(color=VAR_COLORS["temperature"], label="Temperature"),
        mpatches.Patch(color=VAR_COLORS["rain"],        label="Rain"),
        mpatches.Patch(color=VAR_COLORS["group"],       label="Diagnostic group"),
    ]
    hatch_patches = [
        mpatches.Patch(facecolor="gray", hatch="",    label="Main effect"),
        mpatches.Patch(facecolor="gray", hatch="///", label="Bipolar disorder"),
        mpatches.Patch(facecolor="gray", hatch="...", label="ADHD"),
        mpatches.Patch(facecolor="gray", hatch="xxx", label="BPD"),
    ]
    other = [
        plt.Line2D([0],[0], color="black", lw=1.1, label="95% CI"),
        mpatches.Patch(facecolor="white", edgecolor="white",
                       label="* = p < .05 uncorrected"),
    ]

    leg1 = ax.legend(handles=color_patches,
                     title="Variable", title_fontsize=9,
                     loc="lower right", bbox_to_anchor=(1.0, 0.17),
                     fontsize=9, framealpha=0.95)
    leg2 = ax.legend(handles=hatch_patches + other,
                     title="Group / significance", title_fontsize=9,
                     loc="lower right", bbox_to_anchor=(1.0, 0.0),
                     fontsize=9, framealpha=0.95)
    ax.add_artist(leg1)

    plt.tight_layout()
    plt.savefig(filename, dpi=200, bbox_inches="tight")
    plt.show()
    print(f"Saved: {filename}")

# ── Generate both figures ─────────────────────────────────
make_forest_plot(
    model1_data,
    "Model 1: Momentary valence",
    BASE + "fig_model1_valence.png",
    xlabel="β (difference in valence, 0–100) with 95% CI"
)

make_forest_plot(
    model2_data,
    "Model 2: Affective instability (SSD)",
    BASE + "fig_model2_instability.png",
    xlabel="exp(β) (ratio of expected SSD) with 95% CI",
    ratio=True
)
