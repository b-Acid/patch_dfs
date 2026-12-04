"""Which patches each method selects at k = 10, and whether the choice depends on the image.

    python3 scripts/figures/fig_qualitative.py

Writes two figures (CPU only, reads saved selections and the exported test images):
  results/report_fig13_serial_selections.png   the sequential methods (section 3)
  results/report_fig15_onepass_selections.png  the one-pass methods (section 4)

Rows: the original image and one row per method. Columns: four test images, then the marginal
selection frequency of every grid cell over the whole test set (results/selection_stats.json).
A position prior shows up as a few hot cells; a content-dependent selector spreads over the grid.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.family"] = ["Noto Sans CJK JP", "DejaVu Sans"]
RED, EDGE = "#D62728", "#FFFFFF"
GREY = "#555555"
RES = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "results")

ROWS = [  # test index, class name, exported image
    (803, "收音机", "img_803_n02979186.png"),
    (1900, "教堂", "img_1900_n03028079.png"),
    (2600, "卡车", "img_2600_n03417042.png"),
    (3300, "高尔夫球", "img_3300_n03445777.png"),
]


def masks(rel, key):
    a = np.load(os.path.join(RES, rel))[key]
    if key.startswith("kept"):
        return np.stack([np.bincount(v, minlength=196) for v in a])
    return a


with open(os.path.join(RES, "selection_stats.json")) as f:
    STATS = json.load(f)
M10 = {
    "zeroed": masks("dime/imagenette/seed0/test_masks.npz", "mask_budget10"),
    "tokdrop": masks("dime/imagenette_token/seed0/test_masks.npz", "mask_budget10"),
    "onepass_g2": masks("sparse/imagenette_onepass_g2/seed0/test_kept.npz", "kept_10"),
    "onepass_g4": masks("sparse/imagenette_onepass_g4/seed0/test_kept.npz", "kept_10"),
}


def draw(ax, mask196):
    for p in np.flatnonzero(mask196):
        r, c = divmod(int(p), 14)
        ax.add_patch(plt.Rectangle((c * 16 - 0.5, r * 16 - 0.5), 16, 16, fc=RED, alpha=0.55, ec=EDGE, lw=0.9))


def render(cols, out):
    n_r, n_c = 1 + len(cols), len(ROWS) + 1
    fig = plt.figure(figsize=(11.0, 1.62 * n_r + 0.75))
    gs = fig.add_gridspec(n_r, n_c, left=0.075, right=0.995, top=0.90, bottom=0.04,
                          wspace=0.04, hspace=0.10)
    axes = np.empty((n_r, n_c), dtype=object)
    for i in range(n_r):
        for j in range(n_c):
            axes[i, j] = fig.add_subplot(gs[i, j])

    for j, (_, zh, _) in enumerate(ROWS):
        axes[0, j].set_title(zh, fontsize=10, pad=6)
    axes[0, -1].set_title("k=10 位置边际", fontsize=10, pad=6)

    # row 0: original images
    for j, (_, _, asset) in enumerate(ROWS):
        ax = axes[0, j]
        ax.imshow(plt.imread(os.path.join(RES, "report_assets", asset)), extent=(0, 224, 224, 0))
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    axes[0, 0].set_ylabel("原图", fontsize=10, labelpad=6)
    axes[0, -1].axis("off")

    # one row per method
    for i, (key, title, _) in enumerate(cols, start=1):
        for j, (idx, _, asset) in enumerate(ROWS):
            ax = axes[i, j]
            ax.imshow(plt.imread(os.path.join(RES, "report_assets", asset)), extent=(0, 224, 224, 0))
            draw(ax, M10[key][idx])
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
        axes[i, 0].set_ylabel(title, fontsize=9.5, labelpad=6)
        ax = axes[i, -1]
        marg = np.array(STATS["methods"][key]["marginal"]).reshape(14, 14)
        ax.imshow(marg, cmap="Reds", vmin=0, vmax=marg.max(), extent=(0, 224, 224, 0))
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color("#999999"); sp.set_linewidth(0.6)
        d = STATS["methods"][key]
        ax.set_title(f"最深格 {marg.max():.0%} · 有效位置 {d['neff_positions']:.0f} · 距离 {d['spread']:.1f}",
                     fontsize=7.2, color=GREY, pad=4)

    plt.savefig(os.path.join(RES, out), dpi=200)
    plt.close(fig)


def main():
    render(
        [("zeroed", "串行置零", 0), ("tokdrop", "串行丢 token", 0)],
        "report_fig13_serial_selections.png",
    )
    render(
        [("onepass_g2", "单趟，看 2 层", 0), ("onepass_g4", "单趟，看 4 层", 0)],
        "report_fig15_onepass_selections.png",
    )
    print("ok")


if __name__ == "__main__":
    main()