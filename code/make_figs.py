"""Figures for the Paper 2 preprint from bench/run/paper_tables.json. Writes figs/fig1..3 as PNG (300 dpi) and SVG."""
import json
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
T = json.load(open("results/paper_tables.json", encoding="utf-8"))
M, OUT = T["models"], Path(__file__).resolve().parent / "figs"
NAME = {"google-nmt": "Google Translate (NMT)", "gpt6.1-terra-medium": "GPT-6.1 Terra", "index-9b": "Index-Translate 9B", "hy-mt2-7b": "Hy-MT2 7B", "opus-5.5-medium": "Claude Opus 5.5",
        "gpt6-luna-max": "GPT-6 Luna", "plamo-8b": "PLaMo 3 Translate 8B", "hy-mt3-7b": "Hy-MT3 7B", "translategemma-12b": "TranslateGemma 12B",
        "plamo-2b": "PLaMo 3 Translate 2B", "hy-mt2": "Hy-MT2 1.8B (Q8)", "hy-mt3-1.8b": "Hy-MT3 1.8B", "hy-mt2-q4": "Hy-MT2 1.8B (Q4)",
        "index-2b-q4": "Index-Translate 2B", "plamo-0.8b": "PLaMo 3 Translate 0.8B", "haiku-5.5-xhigh": "Claude Haiku 5.5",
        "translategemma-4b": "TranslateGemma 4B", "qwen4-strata-4k": "Qwen4 35B-A3B"}
CLOUD = {"google-nmt", "gpt6.1-terra-medium", "opus-5.5-medium", "gpt6-luna-max", "haiku-5.5-xhigh"}
C = {"open": "#2a78b5", "cloud": "#d95f02", "general": "#8a8f1e"}
grp = lambda m: "cloud" if m in CLOUD else "general" if m.startswith("qwen") else "open"
LAB = {"open": "Open translator (local)", "cloud": "Cloud model", "general": "General model (local)"}
INK, MUTE = "#222222", "#6b6b6b"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#999999", "xtick.color": MUTE, "ytick.color": INK, "axes.labelcolor": INK})
top = [m for m in T["order"] if m in NAME]
def legend(ax, groups, **kw):
    h = [plt.Line2D([], [], marker="o", ls="", color=C[g], ms=6, label=LAB[g]) for g in groups]
    ax.legend(handles=h, frameon=False, fontsize=8, **kw)
def save(fig, name):
    for ext in ("png", "svg"): fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

# Fig 1: difference from PLaMo 2B with 95% interval
fig, ax = plt.subplots(figsize=(6.6, 5.3))
for i, m in enumerate(top):
    y = len(top) - 1 - i; v = M[m]["vs_plamo2b"] or [0, 0, 0]
    ax.plot([v[1], v[2]], [y, y], color=C[grp(m)], lw=2, solid_capstyle="round")
    ax.plot(v[0], y, "o", color=C[grp(m)], ms=6, mec="white", mew=1)
    ax.text(0.0185, y, f"{M[m]['comet']:.3f}", va="center", ha="right", fontsize=8, color=MUTE)
ax.axvline(0, color="#999999", lw=1, ls=(0, (4, 3)), zorder=0)
ax.set_yticks(range(len(top))); ax.set_yticklabels([NAME[m] for m in reversed(top)])
ax.set_xlim(-0.021, 0.0185); ax.set_ylim(-0.7, len(top) - 0.3)
ax.set_xlabel("COMET difference from PLaMo 3 Translate 2B (95% interval)")
ax.text(0.0185, len(top) - 0.35, "mean COMET", ha="right", va="bottom", fontsize=8, color=MUTE)
ax.grid(axis="x", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True); ax.tick_params(length=0)
legend(ax, ["cloud", "open", "general"], loc="upper left")
save(fig, "fig1_comet_vs_plamo2b")

# Fig 2: quality against variety errors
fig, ax = plt.subplots(figsize=(6.6, 4.2))
OFF = {"index-2b-q4": (6, -3, "left"), "index-9b": (-6, 4, "right"), "qwen4-strata-4k": (6, 3, "left"), "haiku-5.5-xhigh": (0, 7, "center"),
       "google-nmt": (6, -22, "right"), "plamo-2b": (4, -13, "right")}
for m in top:
    ax.plot(M[m]["comet"], M[m]["zh_simplified"], "o", color=C[grp(m)], ms=7, mec="white", mew=1.2, zorder=3)
    if m in OFF:
        dx, dy, ha = OFF[m]
        ax.annotate("Google Translate,\nGPT-6.1 Terra" if m == "google-nmt" else NAME[m], (M[m]["comet"], M[m]["zh_simplified"]), xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=8, color=INK)
ax.set_xlabel("Mean COMET, all five directions"); ax.set_ylabel("Taiwan Mandarin outputs with\nSimplified characters (of 200)")
ax.set_ylim(-11, 70); ax.set_yticks(range(0, 71, 10)); ax.set_xlim(0.846, 0.877); ax.grid(color="#e6e6e6", lw=0.6); ax.set_axisbelow(True); ax.tick_params(length=0)
legend(ax, ["cloud", "open", "general"], loc="upper right")
save(fig, "fig2_quality_vs_variety")

# Fig 3: size against quality, by family
FAM = {"PLaMo 3 Translate": [("plamo-0.8b", 0.8), ("plamo-2b", 2), ("plamo-8b", 8)], "Hy-MT2": [("hy-mt2", 1.8), ("hy-mt2-7b", 7)],
       "Hy-MT3": [("hy-mt3-1.8b", 1.8), ("hy-mt3-7b", 7)], "Index-Translate": [("index-2b-q4", 2), ("index-9b", 9)],
       "TranslateGemma": [("translategemma-4b", 4), ("translategemma-12b", 12)]}
FOFF = {"PLaMo 3 Translate": (7, -1, "left"), "Hy-MT2": (-7, 4, "right"), "Hy-MT3": (0, -14, "center"), "Index-Translate": (7, 2, "left"), "TranslateGemma": (7, -3, "left")}
fig, ax = plt.subplots(figsize=(6.6, 4.2))
for f, pts in FAM.items():
    xs = [p for _, p in pts]; ys = [M[m]["comet"] for m, _ in pts]
    ax.plot(xs, ys, "-", color=C["open"], lw=2, alpha=0.55); ax.plot(xs, ys, "o", color=C["open"], ms=7, mec="white", mew=1.2, zorder=3)
    ax.annotate(f, (xs[-1], ys[-1]), xytext=FOFF[f][:2], ha=FOFF[f][2], textcoords="offset points", fontsize=8, color=INK)
ax.plot(35, M["qwen4-strata-4k"]["comet"], "o", color=C["general"], ms=7, mec="white", mew=1.2, zorder=3)
ax.annotate("Qwen4 35B-A3B", (35, M["qwen4-strata-4k"]["comet"]), xytext=(-6, 6), textcoords="offset points", ha="right", fontsize=8, color=INK)
for m, dy in [("gpt6.1-terra-medium", 3), ("opus-5.5-medium", -10), ("haiku-5.5-xhigh", 3)]:
    ax.axhline(M[m]["comet"], color=C["cloud"], lw=1.2, ls=(0, (4, 3)), zorder=1)
    ax.annotate(("Google Translate (NMT) and GPT-6.1 Terra" if m.startswith("gpt6.1") else NAME[m] + (" and GPT-6 Luna" if m.startswith("opus") else "")), (0.62, M[m]["comet"]), xytext=(0, dy), textcoords="offset points", fontsize=8, color=INK)
ax.set_xscale("log"); ax.set_xticks([1, 2, 4, 8, 16, 32]); ax.set_xticklabels(["1", "2", "4", "8", "16", "32"]); ax.minorticks_off()
ax.set_xlim(0.6, 60); ax.set_ylim(0.846, 0.877)
ax.set_xlabel("Parameters (billions, log scale)"); ax.set_ylabel("Mean COMET, all five directions")
ax.grid(color="#e6e6e6", lw=0.6); ax.set_axisbelow(True); ax.tick_params(length=0)
h = [plt.Line2D([], [], marker="o", color=C["open"], ms=6, lw=2, label="Open translator family"), plt.Line2D([], [], marker="o", ls="", color=C["general"], ms=6, label=LAB["general"]),
     plt.Line2D([], [], color=C["cloud"], lw=1.2, ls=(0, (4, 3)), label="Cloud model (size not disclosed)")]
ax.legend(handles=h, frameon=False, fontsize=8, loc="lower left")
save(fig, "fig3_size_vs_quality")
print("ok")
