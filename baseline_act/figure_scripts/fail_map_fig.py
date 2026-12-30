"""Success of each policy by the 2 cm cell the green bridge starts in (public evaluation, seeds 42 and 7).
Usage: python fail_map_fig.py OUT_PNG"""
import json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

R = "D:/pai/round2/outputs/rollout/"
runs = {"Round 2 policy (146 episodes)": ["20261228-073937.jsonl", "20261228-150819.jsonl"],
        "Round 3 policy (227 episodes)": ["20261228-134815.jsonl", "20261228-142102.jsonl"]}
X0, Y0 = 3.42, 0.79
cmap = LinearSegmentedColormap.from_list("blue_seq", ["#eaf2fc", "#257de0"])
fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.9), dpi=170)
for ax, (title, files) in zip(axes, runs.items()):
    ok = [[0] * 3 for _ in range(3)]; n = [[0] * 3 for _ in range(3)]
    for f in files:
        for line in open(R + f, encoding="utf-8"):
            r = json.loads(line)
            if r.get("type") != "episode": continue
            x, y = r["factors"]["object_position"]["green_block"][:2]
            i = min(max(int((x - X0) / 0.02), 0), 2); j = min(max(int((y - Y0) / 0.02), 0), 2)
            n[j][i] += 1; ok[j][i] += r["status"] == "succeeded"
    rate = [[ok[j][i] / n[j][i] for i in range(3)] for j in range(3)]
    ax.imshow(rate, origin="lower", cmap=cmap, vmin=0.3, vmax=1.0, extent=(X0, X0 + 0.06, Y0, Y0 + 0.06))
    for j in range(3):
        for i in range(3):
            ax.text(X0 + 0.01 + 0.02 * i, Y0 + 0.01 + 0.02 * j, f"{ok[j][i]}/{n[j][i]}\n{100 * rate[j][i]:.0f}%",
                    ha="center", va="center", fontsize=9.5, color="#ffffff" if rate[j][i] > 0.72 else "#191919")
    for v in (0.02, 0.04):
        ax.axvline(X0 + v, color="white", lw=2); ax.axhline(Y0 + v, color="white", lw=2)
    ax.set_xticks([X0 + 0.02 * k for k in range(4)]); ax.set_yticks([Y0 + 0.02 * k for k in range(4)])
    ax.tick_params(labelsize=8, colors="#666666", length=2)
    ax.set_xlabel("bridge start x (m)", fontsize=8.5, color="#666666")
    ax.set_title(title, fontsize=10, color="#191919", loc="left", pad=6)
    for s in ax.spines.values(): s.set_visible(False)
    rows = [(sum(ok[j]), sum(n[j])) for j in range(3)]
    print(title, "rows low->high y:", rows, "total", sum(a for a, _ in rows), sum(b for _, b in rows))
axes[0].set_ylabel("bridge start y (m)", fontsize=8.5, color="#666666")
fig.tight_layout()
fig.savefig(sys.argv[1], facecolor="white")
