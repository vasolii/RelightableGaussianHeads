"""Plots the loss curve of the color initialization experiment (Fig. 6.8, right).

Reads the losses.json saved by color_init_experiment.py (with and without color init)
and saves loss_curve_<key>.pdf/.png next to it.

Usage:
    python figures/plot_losses.py path/to/<subject>/losses.json [key] [smoothing]
        key:       rgb (default) or total
        smoothing: EMA factor, default 0.98 (for the plot only, raw values stay in losses.json)
"""

import json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

path = sys.argv[1]                      # .../color_init_figures/104/losses.json
key = sys.argv[2] if len(sys.argv) > 2 else "rgb"
a = float(sys.argv[3]) if len(sys.argv) > 3 else 0.98
d = json.load(open(path))

def ema(x):
    out, m = [], None
    for v in x:
        m = v if m is None else a * m + (1 - a) * v
        out.append(m)
    return out

fig, ax = plt.subplots(figsize=(4.0, 3.0))
for name, label, col in (("with_init", "w/ color init.", "tab:blue"),
                         ("without_init", "w/o color init.", "tab:orange")):
    y = d[name][key]
    ax.plot(range(len(y)), ema(y), color=col, label=label, linewidth=1.5)
ax.set_xlabel("Training iteration"); ax.set_ylabel("Loss")
ax.grid(alpha=0.3); ax.legend(); fig.tight_layout()
out = path.replace("losses.json", f"loss_curve_{key}.pdf")
fig.savefig(out); fig.savefig(out.replace(".pdf", ".png"), dpi=200)
print("saved", out)