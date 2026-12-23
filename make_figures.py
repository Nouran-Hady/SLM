
import sys, json
from pathlib import Path
import math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT, FIG = Path(sys.argv[1]), Path(sys.argv[2])
FIG.mkdir(parents=True, exist_ok=True)
qa_summary = pd.read_csv(OUT / "qa_rag_summary.csv")
agent_summary = pd.read_csv(OUT / "agentic_summary.csv")

def wilson_interval(successes, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = successes / n
    denom = 1 + z*z/n
    center = (p + z*z/(2*n)) / denom
    margin = z * math.sqrt((p*(1-p)/n) + (z*z/(4*n*n))) / denom
    return center - margin, center + margin

# Figure 1: QA exact match with 95% Wilson confidence intervals.
labels = qa_summary["condition"].tolist()
values = qa_summary["EM (%)"].to_numpy()
lower, upper = [], []
for _, row in qa_summary.iterrows():
    lo, hi = wilson_interval(
        int(row["EM successes"]), int(row["n"])
    )
    lower.append(row["EM (%)"] - 100*lo)
    upper.append(100*hi - row["EM (%)"])

fig, ax = plt.subplots(figsize=(10, 5.5))
bars = ax.bar(range(len(labels)), values, yerr=[lower, upper], capsize=4)
ax.set_xticks(range(len(labels)))
ax.set_xticklabels(labels, rotation=18, ha="right")
ax.set_ylabel("Exact Match (%)")
ax.set_title("HotpotQA: QA performance across model conditions")
ax.set_ylim(0, max(100, float(np.nanmax(values) + 12)))
ax.grid(axis="y", alpha=0.25)
for bar, val in zip(bars, values):
    ax.text(bar.get_x()+bar.get_width()/2, val+1, f"{val:.1f}%", ha="center", fontsize=9)
fig.tight_layout()
fig.savefig(FIG / "fig1_qa_exact_match.png", dpi=300, bbox_inches="tight")
fig.savefig(FIG / "fig1_qa_exact_match.pdf", bbox_inches="tight")
plt.close(fig)

# Figure 2: QA token F1.
fig, ax = plt.subplots(figsize=(10, 5))
f1_values = qa_summary["Token F1 (%)"].to_numpy()
bars = ax.bar(range(len(labels)), f1_values)
ax.set_xticks(range(len(labels)))
ax.set_xticklabels(labels, rotation=18, ha="right")
ax.set_ylabel("Token-level F1 (%)")
ax.set_title("HotpotQA: Answer token F1")
ax.grid(axis="y", alpha=0.25)
for bar, val in zip(bars, f1_values):
    ax.text(bar.get_x()+bar.get_width()/2, val+1, f"{val:.1f}%", ha="center", fontsize=9)
fig.tight_layout()
fig.savefig(FIG / "fig2_qa_token_f1.png", dpi=300, bbox_inches="tight")
fig.savefig(FIG / "fig2_qa_token_f1.pdf", bbox_inches="tight")
plt.close(fig)

# Figure 3: Agentic tool-call performance.
agent_labels = agent_summary["condition"].tolist()
fig, ax = plt.subplots(figsize=(9, 5))
x = np.arange(len(agent_labels))
width = 0.25
ax.bar(x-width, agent_summary["tool_valid_rate"], width, label="Valid tool-call JSON")
ax.bar(x, agent_summary["tool_F1"], width, label="Tool-title F1")
ax.bar(x+width, agent_summary["answer_EM"], width, label="Final answer EM")
ax.set_xticks(x)
ax.set_xticklabels(agent_labels, rotation=15, ha="right")
ax.set_ylabel("Score (%)")
ax.set_ylim(0, 105)
ax.set_title("Agentic retrieval: tool selection and answer performance")
ax.legend()
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()
fig.savefig(FIG / "fig3_agentic_tool_performance.png", dpi=300, bbox_inches="tight")
fig.savefig(FIG / "fig3_agentic_tool_performance.pdf", bbox_inches="tight")
plt.close(fig)

# Figure 4: Efficiency/performance trade-off.
fig, ax = plt.subplots(figsize=(8, 5.5))
for _, row in qa_summary.iterrows():
    ax.scatter(row["Mean seconds/example"], row["EM (%)"], s=85)
    ax.annotate(
        row["condition"],
        (row["Mean seconds/example"], row["EM (%)"]),
        xytext=(6, 6), textcoords="offset points", fontsize=8
    )
ax.set_xlabel("Mean generation time per example (seconds)")
ax.set_ylabel("Exact Match (%)")
ax.set_title("QA performance versus inference time")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(FIG / "fig4_efficiency_tradeoff.png", dpi=300, bbox_inches="tight")
fig.savefig(FIG / "fig4_efficiency_tradeoff.pdf", bbox_inches="tight")
plt.close(fig)

# Figure 5: Training losses for the four adapters.
fig, ax = plt.subplots(figsize=(8, 5))
for adapter in ["qa_gold", "qa_distill", "tool_gold", "tool_distill"]:
    p = OUT / f"training_{adapter}.json"
    if p.exists():
        obj = json.load(open(p))
        losses = obj.get("losses", [])
        if losses:
            ax.plot([x["step"] for x in losses],
                    [x["loss"] for x in losses], label=adapter)
ax.set_xlabel("Training step")
ax.set_ylabel("Training loss")
ax.set_title("QLoRA training loss")
ax.legend()
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(FIG / "fig5_training_loss.png", dpi=300, bbox_inches="tight")
fig.savefig(FIG / "fig5_training_loss.pdf", bbox_inches="tight")
plt.close(fig)

print("Figures saved to:", FIG)
