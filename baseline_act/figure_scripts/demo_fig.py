"""Figure of one recorded demonstration: both cameras at six times, plus joint state and action curves.
Usage: python demo_fig.py DATASET_ROOT REPO_ID EPISODE OUT_PNG"""
import glob, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lerobot.datasets.lerobot_dataset import LeRobotDataset

root, repo, ep, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
INK, MUTED, BLUE = "#191919", "#666666", "#257de0"

df = pd.concat(pd.read_parquet(f, columns=["episode_index", "frame_index", "index", "observation.state", "action"])
               for f in sorted(glob.glob(root + "/data/*/*.parquet")))
e = df[df["episode_index"] == ep].sort_values("frame_index")
n = len(e); fps = 60
state = np.stack(e["observation.state"].to_numpy()); action = np.stack(e["action"].to_numpy())
print("episode", ep, "frames", n, "state", state.shape, "action", action.shape)

ds = LeRobotDataset(repo, root=root, episodes=[ep], video_backend="pyav")
print("dataset items for this episode:", len(ds))
picks = [0, n // 5, 2 * n // 5, 3 * n // 5, 4 * n // 5, n - 1]

fig = plt.figure(figsize=(12, 7.2), dpi=170)
outer = fig.add_gridspec(2, 1, height_ratios=[0.83, 1.02], hspace=0.22)
top = outer[0].subgridspec(2, 6, hspace=0.04, wspace=0.05)
bot = outer[1].subgridspec(2, 4, hspace=0.5, wspace=0.28)
for j, fi in enumerate(picks):
    item = ds[fi]
    for r, cam in enumerate(("front", "wrist")):
        ax = fig.add_subplot(top[r, j])
        img = item[f"observation.images.{cam}"].permute(1, 2, 0).numpy()
        ax.imshow(np.clip(img, 0, 1), aspect="auto"); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_color("#cccccc")
        if r == 0: ax.set_title(f"{fi / fps:.1f} s", fontsize=9, color=INK, pad=3)
        if j == 0: ax.set_ylabel(f"{cam} camera", fontsize=9, color=INK)
t = np.arange(n) / fps
names = [f"joint {i + 1} (rad)" for i in range(7)] + ["finger opening (mm)"]
for k in range(8):
    ax = fig.add_subplot(bot[k // 4, k % 4])
    if k < 7:
        ax.plot(t, action[:, k], color=MUTED, lw=1.0, ls=(0, (3, 2)), label="action (target)")
        ax.plot(t, state[:, k], color=BLUE, lw=1.6, label="state (measured)")
    else:
        closing = action[:, 7] < 0
        edges = np.flatnonzero(np.diff(np.concatenate([[0], closing.astype(int), [0]])))
        for a0, a1 in zip(edges[::2], edges[1::2]):
            ax.axvspan(t[a0], t[min(a1, n - 1)], color="#e6e6e6", lw=0, label="close command" if a0 == edges[0] else None)
        ax.plot(t, state[:, 7] * 1000, color=BLUE, lw=1.6, label="one finger (measured)")
        ax.legend(fontsize=6.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.36), ncol=2, handlelength=1.4, columnspacing=1.0)
    ax.set_title(names[k], fontsize=8.5, color=INK, loc="left", pad=3)
    ax.tick_params(labelsize=7, colors=MUTED, length=2)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): ax.spines[sp].set_color("#cccccc")
    ax.grid(axis="y", color="#eeeeee", lw=0.6)
    if k >= 4: ax.set_xlabel("time (s)", fontsize=7.5, color=MUTED)
    if k == 1: ax.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.36), ncol=2)
fig.savefig(out, bbox_inches="tight", facecolor="white")
print("saved", out, "finger range mm", state[:, 7].min() * 1000, state[:, 7].max() * 1000, "action7 unique", np.unique(action[:, 7])[:5])
