"""Rebuild the report figures from a completed run (no GPU required)."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

out = Path("results")
report = json.loads((out/"metrics.json").read_text(encoding="utf-8"))
models = report["models"]
w = models["weighted"]
fonts = {f.name for f in font_manager.fontManager.ttflist}
font = next((f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei") if f in fonts), None)
if font:
    plt.rcParams["font.family"] = font


def label(cn, en):
    return cn if font else en


teal, blue, ink, orange = "#008477", "#285396", "#17324B", "#BD542B"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#BACBD6", "xtick.color": ink, "ytick.color": ink,
                     "text.color": ink, "axes.labelcolor": ink, "legend.frameon": False})
fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), layout="constrained")
for ax in axes:
    ax.grid(axis="y", color="#DFE7EB")
    ax.set_axisbelow(True)
    ax.set_xlabel(label("训练轮次", "Epoch"))
    ax.set_xticks([1, 3, 6, 9, 12, 15, 18])
    ax.set_xlim(.7, 18.3)
for key, name, color in [("loss", label("训练", "Train"), teal),
                         ("val_loss", label("验证", "Validation"), orange)]:
    axes[0].plot([r["epoch"] for r in w["history"]], [r[key] for r in w["history"]],
                 "o-", color=color, markersize=3, label=name)
axes[0].set_title(label("加权二元交叉熵", "Weighted BCE"), loc="left")
axes[0].legend(loc="upper right")
for key, name, color in [("cnn", label("普通", "Plain"), blue),
                         ("weighted", label("加权", "Weighted"), teal)]:
    m = models[key]
    f = [r["val_f1"]*100 for r in m["history"]]
    axes[1].plot(range(1, len(f)+1), f, "o-", markersize=3, color=color, label=name)
    axes[1].scatter(m["epoch"], f[m["epoch"]-1], s=66, edgecolors=color,
                    facecolors="white", linewidths=2, zorder=5)
axes[1].set_ylim(74, 97)
axes[1].set_title(label("验证集 F1（%，阈值 0.50）", "Validation F1 (%, threshold 0.50)"), loc="left")
axes[1].legend(loc="lower right")
fig.savefig(out/"training.png", dpi=300)
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(8, 2.95), layout="constrained")
for ax, key, t in zip(axes, ["test_default", "test"], [0.5, w["threshold"]]):
    cm = np.array(w[key]["matrix"])
    ax.imshow(cm / cm.sum(axis=1, keepdims=True), cmap="BuGn", vmin=0, vmax=1)
    for (i, j), count in np.ndenumerate(cm):
        pct = count/cm[i].sum()*100
        c = "white" if pct > 50 else orange
        ax.text(j, i-.09, str(count), ha="center", va="center", fontsize=16, color=c)
        ax.text(j, i+.17, f"{pct:.2f}%", ha="center", va="center", fontsize=10, color=c)
    names = [label("正常", "Ham"), label("垃圾", "Spam")]
    ax.set_xticks([0, 1], names)
    ax.set_yticks([0, 1], names)
    ax.set_xlabel(label("预测类别", "Prediction"))
    ax.set_ylabel(label("真实类别", "Truth"))
    ax.set_title(label("判定阈值 ", "Threshold ") + f"{t:.2f}")
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
fig.savefig(out/"confusion.png", dpi=300)
