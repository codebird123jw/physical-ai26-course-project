"""Usage: plot_loss.py TRAIN_LOG OUT_PNG OUT_CSV [TITLE]
Reads the 'step:... loss:...' lines that lerobot-train prints every 200 steps and plots the loss."""
import re, sys, csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

log, png, out_csv = sys.argv[1:4]
title = sys.argv[4] if len(sys.argv) > 4 else "Training loss"
text = open(log, encoding="utf-8", errors="replace").read().replace("\r", "\n")
losses = [float(m.group(1)) for m in re.finditer(r"ot_train\.py:\d+ step:\S+ .*? loss:([0-9.]+)", text)]
steps = [200 * (i + 1) for i in range(len(losses))]  # the log rounds step numbers; lines come every 200 steps
with open(out_csv, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["step", "loss"]); w.writerows(zip(steps, losses))

INK, MUTED, BLUE = "#191919", "#666666", "#257de0"
fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
ax.plot(steps, losses, color=BLUE, linewidth=2)
ax.set_yscale("log")
ax.set_xlabel("Training step", color=MUTED)
ax.set_ylabel("Loss (log scale)", color=MUTED)
ax.set_title(title, color=INK, loc="left", fontsize=12)
ax.grid(True, which="major", color="#e6e6e6", linewidth=0.8)
ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
for s in ("left", "bottom"): ax.spines[s].set_color("#cccccc")
ax.tick_params(colors=MUTED)
ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{int(v/1000)}k" if v else "0"))
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
ax.annotate(f"{losses[0]:.2f} at step {steps[0]}", (steps[0], losses[0]), xytext=(10, 0),
            textcoords="offset points", color=INK, va="center", fontsize=9)
ax.annotate(f"{losses[-1]:.3f}", (steps[-1], losses[-1]), xytext=(0, 10),
            textcoords="offset points", color=INK, ha="right", fontsize=9)
ax.set_xlim(0, steps[-1] * 1.02)
fig.tight_layout()
fig.savefig(png)
print(len(losses), "points; first", losses[0], "last", losses[-1], "min", min(losses))
