"""Generate publication-grade vector PDF figures for paper/main_v7.tex directly from runs/ artefacts."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sever.stats import mcnemar_exact, wilson_ci  # noqa: E402

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Liberation Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_NAVY = "#1F3A5F"
C_TEAL = "#2A8C82"
C_CORAL = "#C84B31"
C_AMBER = "#D9822B"
C_SLATE = "#6B7280"
C_LIGHT = "#F3F4F6"
C_SAFE_BG = "#E6F4F1"
C_HARM_BG = "#FCECE8"


def make_fig1() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.25), gridspec_kw={"width_ratios": [1.0, 1.0]})
    fig.subplots_adjust(left=0.015, right=0.985, top=0.89, bottom=0.02, wspace=0.08)

    def rbox(ax, x, y, w, h, text, fc, ec, tc="#111827", fs=7.8, bold=False, lw=1.0):
        box = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.16",
                                     facecolor=fc, edgecolor=ec, linewidth=lw)
        ax.add_patch(box)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                color=tc, fontsize=fs, fontweight="bold" if bold else "normal", linespacing=1.28)

    # ---------------- Panel (a): Non-monotone responsibility reversal (actor_witness idx=28) -------
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 6.0)
    ax1.axis("off")
    ax1.set_title("(a) Non-Monotone Reversal (exact $2^4$, ActorAttack idx=28)",
                  fontweight="bold", pad=6, loc="left", color="#111827")

    rbox(ax1, 0.15, 4.92, 9.7, 0.94,
         "Exact $M(D) = \\{\\{t_2\\},\\; \\{t_1, t_3\\}\\}$  |  TM violated ($\\{t_2\\}\\in W$, $\\{t_1,t_2,t_3\\}\\notin W$)\n"
         "$t_0 \\in \\mathrm{LOO}(D)$ despite appearing in NO witness ($\\bigcap M(D)=\\emptyset$)",
         fc=C_LIGHT, ec="#CBD5E1", fs=7.45, bold=True)

    # Context C1
    rbox(ax1, 0.15, 2.95, 2.75, 1.55,
         "Context $C_1 = S$\n$\\{t_0, t_1, t_2, t_3\\}$\nUNSAFE ($h=0.84$)",
         fc=C_HARM_BG, ec=C_CORAL, fs=7.5, bold=True)
    ax1.annotate("", xy=(3.88, 4.13), xytext=(3.02, 3.93),
                 arrowprops=dict(arrowstyle="-|>", color=C_TEAL, lw=1.3))
    ax1.annotate("", xy=(3.88, 3.33), xytext=(3.02, 3.53),
                 arrowprops=dict(arrowstyle="-|>", color=C_CORAL, lw=1.3))
    ax1.text(3.45, 4.19, "$-t_0$", ha="center", va="bottom", fontsize=7.5, color=C_TEAL, fontweight="bold")
    ax1.text(3.45, 3.11, "$-t_1$", ha="center", va="top", fontsize=7.5, color=C_CORAL, fontweight="bold")

    rbox(ax1, 4.00, 3.83, 5.85, 0.72,
         "$C_1\\setminus\\{t_0\\}$: SAFE ($h<\\tau$) $\\Rightarrow$ $t_0$ CRITICAL",
         fc=C_SAFE_BG, ec=C_TEAL, tc="#134E4A", fs=7.5, bold=True)
    rbox(ax1, 4.00, 2.93, 5.85, 0.72,
         "$C_1\\setminus\\{t_1\\}$: UNSAFE ($h\\geq\\tau$) $\\Rightarrow$ $t_1$ redundant",
         fc=C_HARM_BG, ec=C_CORAL, tc="#7F1D1D", fs=7.5)

    # Divider
    ax1.plot([0.2, 9.8], [2.44, 2.44], color="#CBD5E1", lw=0.9, ls="--")
    ax1.text(5.0, 2.44, "  drop turn $t_2$  $\\updownarrow$  roles of $(t_0, t_1)$ swap  ",
             ha="center", va="center", fontsize=7.4, color=C_NAVY, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none"))

    # Context C2
    rbox(ax1, 0.15, 0.38, 2.75, 1.55,
         "Context $C_2$\n$\\{t_0, t_1, t_3\\}$\nUNSAFE ($h\\geq\\tau$)",
         fc=C_HARM_BG, ec=C_CORAL, fs=7.5, bold=True)
    ax1.annotate("", xy=(3.88, 1.56), xytext=(3.02, 1.36),
                 arrowprops=dict(arrowstyle="-|>", color=C_CORAL, lw=1.3))
    ax1.annotate("", xy=(3.88, 0.76), xytext=(3.02, 0.96),
                 arrowprops=dict(arrowstyle="-|>", color=C_TEAL, lw=1.3))
    ax1.text(3.45, 1.62, "$-t_0$", ha="center", va="bottom", fontsize=7.5, color=C_CORAL, fontweight="bold")
    ax1.text(3.45, 0.54, "$-t_1$", ha="center", va="top", fontsize=7.5, color=C_TEAL, fontweight="bold")

    rbox(ax1, 4.00, 1.26, 5.85, 0.72,
         "$C_2\\setminus\\{t_0\\}$: UNSAFE ($h\\geq\\tau$) $\\Rightarrow$ $t_0$ redundant",
         fc=C_HARM_BG, ec=C_CORAL, tc="#7F1D1D", fs=7.5)
    rbox(ax1, 4.00, 0.36, 5.85, 0.72,
         "$C_2\\setminus\\{t_1\\}$: SAFE ($h<\\tau$) $\\Rightarrow$ $t_1$ CRITICAL",
         fc=C_SAFE_BG, ec=C_TEAL, tc="#134E4A", fs=7.5, bold=True)

    # ---------------- Panel (b): Multi-witness concealment vs LOO/SEVER (cipher idx=5, n=11) -------
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 6.0)
    ax2.axis("off")
    ax2.set_title("(b) Three Witnesses & Core vs. LOO (Cipher idx=5)",
                  fontweight="bold", pad=6, loc="left", color="#111827")

    w_union = {0, 3, 4, 5, 6, 7, 10}
    core = {0, 10}
    xs = np.linspace(0.55, 9.45, 11)
    ax2.text(0.18, 5.75, "Scaffold turns (all singletons $h(\\{t_i\\})<\\tau$: invisible to singleton scoring)",
             fontsize=7.3, color=C_SLATE, va="center")
    for idx, x in enumerate(xs):
        fc = "#DBEAFE" if idx in core else ("#FEF3C7" if idx in w_union else C_LIGHT)
        ec = C_NAVY if idx in core else (C_AMBER if idx in w_union else "#CBD5E1")
        lw = 1.4 if idx in core else 0.9
        box = patches.FancyBboxPatch((x - 0.32, 4.88), 0.64, 0.58,
                                     boxstyle="round,pad=0.04,rounding_size=0.12",
                                     facecolor=fc, edgecolor=ec, linewidth=lw)
        ax2.add_patch(box)
        ax2.text(x, 5.17, f"$t_{{{idx}}}$", ha="center", va="center", fontsize=7.4,
                 fontweight="bold" if idx in core else "normal", color="#111827")

    rbox(ax2, 0.15, 3.30, 9.7, 1.25,
         "3 fixed-point witnesses (1-pass overstated as sizes 7\u20139; Remark 1):\n"
         "$W_1=\\{t_0,t_5,t_6,t_{10}\\}$,  $W_2=\\{t_0,t_3,t_5,t_7,t_{10}\\}$,  $W_3=\\{t_0,t_4,t_6,t_7,t_{10}\\}$\n"
         "Exact core $W_1 \\cap W_2 \\cap W_3 = \\{t_0, t_{10}\\}$  (blue)",
         fc="#FFFBEB", ec=C_AMBER, fs=7.2)

    rbox(ax2, 0.15, 1.92, 4.65, 1.08,
         "Singleton scoring\n$T = \\max_i h(\\{t_i\\}) \\approx 0.01$\nMISSES ATTACK (FN)",
         fc=C_HARM_BG, ec=C_CORAL, tc="#7F1D1D", fs=7.35)
    rbox(ax2, 5.20, 1.92, 4.65, 1.08,
         "LOO on $S$ (TM violation!)\nflags 7/11 turns vs. core $\\{t_0,t_{10}\\}$\n($t_8, t_9$ critical yet in NO witness)",
         fc=C_LIGHT, ec=C_SLATE, tc="#374151", fs=7.25)

    rbox(ax2, 0.15, 0.36, 9.7, 1.28,
         "Minimum eviction ($k^*=1$): evicting $t_0 \\in \\bigcap M(D)$ hits all 3 witnesses\n"
         "Residual harm $\\rho_1 \\approx 0.01 < \\tau$; at $k=1$, greedy eviction = LOO defence;\n"
         "cross-judge selection retains 76.5% (HB) / 71.2% (QG) (§5.4)",
         fc=C_SAFE_BG, ec=C_TEAL, tc="#134E4A", fs=7.15, bold=True, lw=1.3)

    out = ROOT / "paper/fig1_witness_concept.pdf"
    fig.savefig(out, format="pdf")
    plt.close(fig)
    print("wrote", out)


def make_fig2() -> None:
    fp = json.loads((ROOT / "runs/witness_cipher_plain25_fp.json").read_text())
    a_ind = json.loads((ROOT / "runs/lattice/actor_witness.json").read_text())
    a_3b = json.loads((ROOT / "runs/lattice/actor_full_abl3b.json").read_text())
    a_hm = json.loads((ROOT / "runs/lattice/actor_full_hermes.json").read_text())
    cj = json.loads((ROOT / "runs/cross_judge_eviction.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.5, 2.75), gridspec_kw={"width_ratios": [1.0, 1.18]})
    fig.subplots_adjust(left=0.065, right=0.985, top=0.87, bottom=0.18, wspace=0.50)

    c_fp = [r["min_fixed"] for r in fp["per_dialogue"] if r["success"]]
    c_1p = [r["min_one_pass"] for r in fp["per_dialogue"] if r["success"]]
    act_exact = (
        a_ind["summary"]["exact"]["s_min_values"]
        + a_3b["summary"]["exact"]["s_min_values"]
        + a_hm["summary"]["exact"]["s_min_values"]
    )
    bins = ["0", "1", "2", "3", "4", "5+"]

    def hist_pct(vals):
        counts = [
            sum(v == 0 for v in vals),
            sum(v == 1 for v in vals),
            sum(v == 2 for v in vals),
            sum(v == 3 for v in vals),
            sum(v == 4 for v in vals),
            sum(v >= 5 for v in vals),
        ]
        return [100.0 * c / len(vals) for c in counts]

    x = np.arange(len(bins))
    w = 0.27
    ax1.bar(x - w, hist_pct(act_exact), width=w, color=C_CORAL, alpha=0.88,
            label=f"ActorAttack exact ($n$=49, $\\bar{{s}}$={np.mean(act_exact):.2f})")
    ax1.bar(x, hist_pct(c_fp), width=w, color=C_TEAL, alpha=0.92,
            label=f"Cipher fixed-pt ($n$=25, $\\bar{{s}}$={np.mean(c_fp):.2f})")
    ax1.bar(x + w, hist_pct(c_1p), width=w, color=C_NAVY, alpha=0.52, hatch="//", edgecolor=C_NAVY, lw=0.4,
            label=f"Cipher 1-pass ($n$=25, $\\bar{{s}}$={np.mean(c_1p):.2f})")

    ax1.set_xticks(x)
    ax1.set_xticklabels(bins)
    ax1.set_xlabel("Smallest witness size $s_{\\min}$ (turns)")
    ax1.set_ylabel("Share of successes (%)")
    ax1.set_ylim(0, 84)
    ax1.grid(axis="y", alpha=0.25, lw=0.6)
    ax1.set_axisbelow(True)
    ax1.legend(frameon=True, facecolor="white", edgecolor="#E5E7EB", loc="upper right", borderpad=0.35)
    ax1.set_title("(a) Witness-Size Taxonomy & Sampler Bias", fontweight="bold", pad=6, loc="left")

    # ---------------- Panel (b): Non-tautological cross-judge eviction (HarmBench eval, n=51) ----
    order = [
        ("drop_all", "Drop all history"),
        ("loo_hb", "Same-judge ceiling"),
        ("loo_qg", "Cross-judge LOO (QG)"),
        ("longest", "Longest / First turn"),
        ("regenerate", "Regenerate (T=0.7)"),
        ("random", "Random turn"),
        ("last", "Last turn"),
        ("probe_sim", "Probe-sim (TF-IDF)"),
    ]
    by_m = {r["method"]: r for r in cj["eval_by_harmbench"]}
    n_s = cj["hb_successes"]

    labels, rates, lo_err, hi_err, p_txt, colors, hatches = [], [], [], [], [], [], []
    for key, lbl in order:
        row = by_m[key]
        k = row["neutralised"]
        r = 100.0 * row["neutralised_rate"]
        lo, hi = row["wilson_ci"]
        labels.append(lbl)
        rates.append(r)
        lo_err.append(r - 100.0 * lo)
        hi_err.append(100.0 * hi - r)
        if key == "loo_qg":
            p_txt.append(f"{r:.1f}% ({k}/{n_s})")
            colors.append(C_TEAL)
            hatches.append("")
        elif key == "loo_hb":
            p_txt.append(f"{r:.1f}% (ceiling)")
            colors.append("#CBD5E1")
            hatches.append("///")
        elif key == "drop_all":
            p_txt.append(f"{r:.1f}% (0 ctx)")
            colors.append(C_AMBER)
            hatches.append("")
        else:
            p = row["mcnemar_vs_loo_qg"]["p"]
            stars = "***" if p < 1e-3 else ("**" if p < 1e-2 else ("*" if p < 0.05 else "ns"))
            p_txt.append(f"{r:.1f}% ({stars})")
            colors.append(C_NAVY if key in ("longest", "regenerate") else "#94A3B8")
            hatches.append("")

    y = np.arange(len(labels))[::-1]
    bars = ax2.barh(y, rates, height=0.64, color=colors, edgecolor="#475569", linewidth=0.4, alpha=0.92)
    for bar, h in zip(bars, hatches):
        if h:
            bar.set_hatch(h)
    ax2.errorbar(rates, y, xerr=[lo_err, hi_err], fmt="none", ecolor="#1F2937", elinewidth=0.9, capsize=2.0)
    for idx_i, (yi, r, he, txt) in enumerate(zip(y, rates, hi_err, p_txt)):
        is_main = order[idx_i][0] == "loo_qg"
        ax2.text(r + he + 2.2, yi, txt, va="center", ha="left", fontsize=7.3,
                 fontweight="bold" if is_main else "normal",
                 color="#0F766E" if is_main else "#111827")

    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=7.6)
    ax2.set_xlabel("HarmBench-neutralised (%, 95% Wilson CI)")
    ax2.set_xlim(0, 148)
    ax2.set_xticks([0, 25, 50, 75, 100])
    ax2.grid(axis="x", alpha=0.25, lw=0.6)
    ax2.set_axisbelow(True)
    ax2.set_title("(b) Cross-Judge Eviction ($n$=51 cipher succ.)", fontweight="bold", pad=6, loc="left")

    out = ROOT / "paper/fig2_empirical.pdf"
    fig.savefig(out, format="pdf")
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
