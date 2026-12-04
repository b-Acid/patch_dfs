"""LLM 单趟瘦身的概念示意图（中文标注，纯示意，CPU 可跑，不读任何数据文件）。

    python3 scripts/figures/fig_llm_truncate.py

输出 results/report_fig16_llm_truncate.png。把第 6 节单趟选块的范式迁移到 LLM：
(a) 输入 = 问题 query token（橙）+ 证据候选 token（蓝）；(b) 前 N 层浅层算全部 token；
(c) 在第 N 层按与 query 的相关性取 top-k 证据 token（红），其余截断（灰）；
(d) 后 L−N 层只算 query + 选中证据 token；(e) 输出答案。下方左侧列已有研究依据，
右侧用"长行 → 短行"展示 token 数收缩。Canvas / 调色板与 fig_tokdrop_flow.py 相同。
"""
import os
from itertools import pairwise

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.ft2font import FT2Font
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

plt.rcParams.update({
    "font.family": ["Noto Sans CJK JP", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})

BLUE, GREEN, ORANGE, RED = "#4C72B0", "#2CA02C", "#FF7F0E", "#D62728"
PURPLE, GREY, DARK = "#9467BD", "#7F7F7F", "#333333"
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "results", "report_fig16_llm_truncate.png")


class Canvas:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.fig = plt.figure(figsize=(w, h))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, 100)
        self.ax.set_ylim(0, 100)
        self.ax.axis("off")

    def text(self, x, y, s, fs=9, color="black", ha="center", va="center",
             bold=False, zorder=12, ls=1.4, **kw):
        self.ax.text(x, y, s, fontsize=fs, color=color, ha=ha, va=va,
                     fontweight="bold" if bold else "normal", zorder=zorder,
                     linespacing=ls, **kw)

    def box(self, x, y, w, h, s="", color=GREY, fs=9, fill=0.12, lw=1.5,
            bold=False, tc="black", r=0.8, zorder=4, ls="-", **kw):
        self.ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
            fc=color, ec="none", alpha=fill, zorder=zorder))
        self.ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
            fc="none", ec=color, lw=lw, ls=ls, zorder=zorder + 0.1))
        if s:
            self.ax.text(x + w / 2, y + h / 2, s, fontsize=fs, color=tc,
                         ha="center", va="center", zorder=zorder + 0.2,
                         fontweight="bold" if bold else "normal", linespacing=1.45)

    def arrow(self, x1, y1, x2, y2, color=DARK, lw=1.6, ls="-", ms=13,
              style="-|>", zorder=6, rad=0.0):
        self.ax.add_patch(FancyArrowPatch(
            (x1, y1), (x2, y2), arrowstyle=style, mutation_scale=ms, color=color,
            lw=lw, linestyle=ls, shrinkA=0, shrinkB=0, zorder=zorder,
            connectionstyle=f"arc3,rad={rad}"))

    def poly(self, pts, color=DARK, lw=1.8, ls="-", zorder=6):
        for a, b in pairwise(pts[:-1]):
            self.ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, ls=ls,
                         solid_capstyle="round", zorder=zorder)
        self.arrow(pts[-2][0], pts[-2][1], pts[-1][0], pts[-1][1], color=color,
                   lw=lw, ls=ls, zorder=zorder)

    def diamond(self, cx, cy, w, h, s, fs=9, color=ORANGE, fill=0.12):
        pts = [(cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2), (cx - w / 2, cy)]
        self.ax.add_patch(Polygon(pts, closed=True, fc=color, ec="none",
                                  alpha=fill, zorder=4))
        self.ax.add_patch(Polygon(pts, closed=True, fc="none", ec=color,
                                  lw=1.5, zorder=4.1))
        self.text(cx, cy, s, fs=fs, zorder=12)

    # ---- 自查：文字不出界、文字两两不重叠、所有字符在字体里都有字形 ----
    def check(self):
        self.fig.canvas.draw()
        rend = self.fig.canvas.get_renderer()
        W, H = self.fig.bbox.width, self.fig.bbox.height
        fonts = [FT2Font(findfont(FontProperties(family=f)))
                 for f in ("Noto Sans CJK JP", "DejaVu Sans")]
        items, problems, missing = [], [], set()
        for t in self.ax.texts:
            s = t.get_text()
            if not s.strip():
                continue
            for ch in s:
                if ch.strip() and not any(f.get_char_index(ord(ch)) for f in fonts):
                    missing.add(ch)
            items.append((s.replace("\n", "/"), t.get_window_extent(renderer=rend)))
        for s, bb in items:
            if bb.x0 < 0 or bb.y0 < 0 or bb.x1 > W or bb.y1 > H:
                problems.append(f"文字出界: {s[:24]!r} bbox=({bb.x0:.0f},{bb.y0:.0f})-({bb.x1:.0f},{bb.y1:.0f})")
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                a, b = items[i][1], items[j][1]
                if a.x0 < b.x1 - 1 and b.x0 < a.x1 - 1 and a.y0 < b.y1 - 1 and b.y0 < a.y1 - 1:
                    problems.append(f"文字重叠: {items[i][0][:18]!r} <-> {items[j][0][:18]!r}")
        if missing:
            problems.append("缺字形: " + " ".join(f"U+{ord(ch):04X}" for ch in sorted(missing)))
        return problems


# token 小方块的样式：颜色、透明度、是否虚线框
KIND = {
    "query": (ORANGE, 0.88, False),   # 问题 query token
    "evid": (BLUE, 0.55, False),      # 证据候选 token
    "keep": (RED, 0.90, False),       # top-k 选中证据
    "trunc": (GREY, 0.16, True),      # 被截断（淡化 + 虚线框）
    "ghost": (None, 0.0, True),       # 已截断、不再出现的占位
}


def token_row(c, x0, y, kinds, pitch, w, zorder=3):
    """从 (x0, y) 起向右画一行视觉上为正方形的 token；高度按画布长宽比换算。"""
    h = w * c.w / c.h
    for i, kind in enumerate(kinds):
        col, alpha, dashed = KIND[kind]
        x = x0 + i * pitch
        c.ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0,rounding_size=0.14",
            fc=col if col else "none", ec="none" if col else GREY,
            alpha=alpha if col else 0.6, lw=0.7, zorder=zorder,
            ls=(0, (2, 1.4)) if dashed else "-"))


def main():
    c = Canvas(11.0, 7.0)
    PITCH, TW = 1.15, 0.90                 # 流水线里 token 的间距与宽度（x 单位）
    NQ, K = 2, 4                           # query token 数、top-k
    SCORES = [0.35, 0.92, 0.20, 0.55, 0.15, 0.88, 0.30, 0.12, 0.45, 0.96, 0.25, 0.80]
    thr = sorted(SCORES, reverse=True)[K - 1]
    full = ["query"] * NQ + ["evid"] * len(SCORES)
    scored = ["query"] * NQ + ["keep" if s >= thr else "trunc" for s in SCORES]
    kept = ["query"] * NQ + ["keep"] * K
    ROW_W = (len(full) - 1) * PITCH + TW   # 一整行的宽度

    # ---------------------------------------------------------------- 标题
    c.text(1.2, 96.5, "LLM 单趟瘦身：前 N 层算明相关性，只深算最相关的证据 token",
           fs=13.4, bold=True, ha="left")
    c.text(1.2, 92.3, "与本文单趟选块 ViT 同一范式：浅层交互给分数，深算只保留选中者。",
           fs=8.8, color=GREY, ha="left")

    # 列标题
    for x, s in [(1.2, "(a) 输入：全部 token"), (20.5, "(b) 前 N 层（浅层）：全部浅算"),
                 (42.1, "(c) 第 N 层：按相关性取 top-k"), (64.7, "(d) 后 L−N 层：只深算选中者"),
                 (88.1, "(e) 输出")]:
        c.text(x, 88.3, s, fs=9.2, bold=True, ha="left")

    # ---------------------------------------------------------------- (a) 输入
    xa = 1.2 + (17.3 - ROW_W) / 2
    Y_ROW = 70.5
    token_row(c, xa, Y_ROW, full, PITCH, TW)
    h_tok = TW * c.w / c.h
    # 两个分组的括线与标注
    for i0, i1, lab in [(0, NQ - 1, "问题"), (NQ, len(full) - 1, "证据候选（M 段，全部输入）")]:
        xl, xr = xa + i0 * PITCH, xa + i1 * PITCH + TW
        yb = Y_ROW + h_tok + 0.9
        c.ax.plot([xl, xl, xr, xr], [yb - 0.5, yb, yb, yb - 0.5], color=GREY, lw=0.9, zorder=5)
        c.text((xl + xr) / 2, yb + 1.6, lab, fs=7.2, color=DARK)
    c.text(9.85, 65.0, "橙 = 问题 query token\n蓝 = 证据候选 token（全部进入前 N 层）",
           fs=7.2, color=DARK, ls=1.5)

    c.arrow(xa + ROW_W + 0.3, 72.0, 20.3, 72.0, color=DARK, lw=1.7)

    # ---------------------------------------------------------------- (b) 浅层
    c.box(20.5, 61.0, 19.6, 24.0, color=BLUE, fill=0.10, lw=1.6)
    c.text(30.3, 77.6, "前 N 层（浅层）\n自注意力 + MLP\n算全部 token", fs=8.6, color=DARK)
    token_row(c, 20.5 + (19.6 - ROW_W) / 2, 64.5, full, PITCH, TW)
    c.text(30.3, 62.4, "全部 q + M 个 token 都算", fs=6.8, color=GREY)

    c.arrow(40.3, 72.0, 42.9, 72.0, color=DARK, lw=1.7)

    # ---------------------------------------------------------------- (c) 选 top-k
    xc = 42.1 + (20.6 - ROW_W) / 2
    Y_BAR, BAR_H = 75.4, 5.8
    for i, s in enumerate(SCORES):
        bx = xc + (NQ + i) * PITCH + (PITCH - 0.65) / 2
        col = RED if s >= thr else BLUE
        c.ax.add_patch(Rectangle((bx, Y_BAR), 0.65, s * BAR_H, fc=col, ec="none",
                                 alpha=0.85 if s >= thr else 0.40, zorder=3))
    yt = Y_BAR + thr * BAR_H
    c.ax.plot([xc + NQ * PITCH - 0.2, xc + ROW_W + 0.3], [yt, yt], color=GREY,
              lw=0.9, ls=(0, (3, 2)), zorder=4)
    c.text(xc + ROW_W + 0.6, yt, "top-k", fs=6.6, color=GREY, ha="left")
    c.text(42.1, 84.3, "柱 = 第 N 层每个证据 token 对 query 的相关性分数（注意力）",
           fs=6.6, color=GREY, ha="left")
    token_row(c, xc, Y_ROW, scored, PITCH, TW)
    c.box(42.1, 61.0, 20.6, 8.0, color=ORANGE, fill=0.08, lw=1.2, ls="--")
    c.text(52.4, 65.0, "红 = top-k 证据 token（保留，进深层）\n灰 = 其余证据，截断不再计算",
           fs=7.4, color=DARK)

    c.arrow(xc + ROW_W + 0.4, 72.0, 64.5, 72.0, color=DARK, lw=1.7)

    # ---------------------------------------------------------------- (d) 深层
    c.box(64.7, 61.0, 21.4, 24.0, color=PURPLE, fill=0.08, lw=1.6)
    c.text(76.0, 78.4, "后 L−N 层（深层）\n只算 query + 选中证据 token", fs=8.6, color=DARK)
    token_row(c, 66.4, 64.5, kept + ["ghost"] * (len(full) - len(kept)), PITCH, TW)
    c.text(66.4, 62.4, "虚线框 = 已截断的 token，不进入深层", fs=6.8, color=GREY, ha="left")

    c.arrow(86.3, 72.0, 87.9, 72.0, color=DARK, lw=1.7)

    # ---------------------------------------------------------------- (e) 输出
    c.box(88.1, 61.0, 10.0, 24.0, "答案 /\n决策", RED, fs=10.0, fill=0.14, lw=1.8, bold=True)

    # ---------------------------------------------------------------- 左下：已有研究
    c.ax.add_patch(FancyBboxPatch(
        (1.2, 20.0), 48.3, 30.0, boxstyle="round,pad=0,rounding_size=1.0",
        fc="#FFF6EC", ec=ORANGE, lw=1.1, ls="--", zorder=1))
    c.text(2.7, 46.2, "依据：已有研究表明浅层注意力已把证据与问题的相关性算明",
           fs=8.6, bold=True, color="#A94400", ha="left")
    notes = [
        "• FastV（Chen et al., ECCV 2024）：第 2 层后即可按注意力\n   剪掉大部分视觉 token；",
        "• PyramidDrop（Xing et al., CVPR 2025）：逐层丢弃冗余 token；",
        "• Gromov et al.（NeurIPS 2024）：发现深层对问答冗余、可剪。",
    ]
    for y, s in zip([39.0, 31.5, 25.5], notes):
        c.text(2.7, y, s, fs=7.4, color=DARK, ha="left", ls=1.55)

    # ---------------------------------------------------------------- 右下：token 数收缩
    c.ax.add_patch(FancyBboxPatch(
        (51.5, 20.0), 47.3, 30.0, boxstyle="round,pad=0,rounding_size=1.0",
        fc="#F7F7F7", ec="#C8C8C8", lw=1.0, zorder=1))
    c.text(53.0, 46.2, "token 数收缩（长行 → 短行）：全部输入 → 仅 top-k",
           fs=8.6, bold=True, ha="left")
    P2, W2 = 1.25, 0.98
    rows = [(38.8, "全部输入", full, "q + M 个"),
            (33.0, "前 N 层（浅算）", full, "q + M 个（全部）"),
            (27.2, "后 L−N 层（深算）", kept + ["ghost"] * (len(full) - len(kept)), "q + k 个（k ≪ M）")]
    for y, lab, kinds, cnt in rows:
        c.text(62.5, y + 0.77, lab, fs=7.4, ha="right", color=DARK)
        token_row(c, 63.5, y, kinds, P2, W2)
        c.text(63.5 + (len(full) - 1) * P2 + W2 + 1.2, y + 0.77, cnt, fs=7.2, ha="left", color=GREY)
    c.text(53.0, 21.8, "算量 ≈ N/L + (1 − N/L) · (q + k)/(q + M) 倍完整前向（按 token 数线性估计，示意）",
           fs=7.2, color=BLUE, ha="left")

    # ---------------------------------------------------------------- 底部注记条
    c.ax.add_patch(FancyBboxPatch(
        (1.2, 4.6), 97.6, 11.6, boxstyle="round,pad=0,rounding_size=0.6",
        fc=BLUE, ec="none", alpha=0.08, zorder=1))
    c.text(2.7, 12.2, "计算量正比于保留 token 数；前 N 层浅读 ≈ 整图的 N/L，深算只算选中 token。",
           fs=8.8, color=DARK, ha="left")
    c.text(2.7, 7.6, "token 数：全部输入 → 仅 top-k（示意，非实测）。", fs=7.4, color=GREY, ha="left")

    problems = c.check()
    for p in problems:
        print("LAYOUT-WARN", p)
    print(f"layout check: {len(problems)} problem(s)")

    c.fig.savefig(OUT, dpi=200)
    plt.close(c.fig)
    img = plt.imread(OUT)
    print(f"wrote {OUT}  {img.shape[1]}x{img.shape[0]} px")


if __name__ == "__main__":
    main()
