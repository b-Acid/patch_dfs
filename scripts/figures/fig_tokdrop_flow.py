"""丢 token ViT 的完整串行流程示意图（中文，CPU 可跑）。

    python3 scripts/figures/fig_tokdrop_flow.py

输出 results/report_fig04_tokdrop_flow.png。图中是一条多轮循环，不是单次前向：
(a) 第 t 轮读入图像网格与已读集合 S_t；(b) 只把 CLS 与已读 token 拼成序列，位置编码按原图
位置取；(c) 12 层 ViT 只算这些 token；(d) 两个输出：CLS 经分类头给当前预测，196 个位置查询
经交叉注意力与小 MLP 给候选分数；(e) 屏蔽已读位置后取 argmax，加入 S_{t+1}，从头重新前向；
|S_t| = k 时停止，本轮前向的预测就是输出。下方注记第一块的固定盲选，以及序列长度随轮次增长。
"""
import os
from itertools import pairwise

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
OUT = os.path.join(ROOT, "results", "report_fig04_tokdrop_flow.png")

# 示例已读集合（10 块，位于图像中部），只用于画网格，不依赖任何数据文件
KEPT = {(5, 3), (6, 3), (7, 3), (6, 4), (7, 4), (8, 4), (6, 5), (7, 5), (8, 5), (7, 6)}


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

    def token_grid(self, x, y, w, h, kept=(), n=14, base=GREY, keep=RED,
                   base_alpha=0.20, keep_alpha=0.92):
        cw, ch = w / n, h / n
        for r in range(n):
            for cc in range(n):
                on = (r, cc) in kept
                self.ax.add_patch(Rectangle(
                    (x + cc * cw, y + h - (r + 1) * ch), cw * 0.94, ch * 0.94,
                    fc=keep if on else base, ec="none",
                    alpha=keep_alpha if on else base_alpha, zorder=2))
        self.ax.add_patch(Rectangle((x, y), w, h, fill=False, ec="#666666",
                                    lw=0.9, zorder=3))


def main():
    c = Canvas(11.0, 7.6)

    # ---------------------------------------------------------------- 标题
    c.text(1.4, 97.0, "丢 token ViT 的完整串行流程：每轮只算已读块，选一块后从头重新前向",
           fs=14.2, bold=True, ha="left")
    c.text(1.4, 93.0,
           "第 t 轮输入图像为 14×14 块网格；预算 k 块 = 循环 k 轮，k = 10 时共 11 次前向"
           "（含起手空集那次）。",
           fs=8.8, color=GREY, ha="left")

    # ---------------------------------------------------------------- (a) 输入
    c.text(1.6, 88.6, "(a) 第 t 轮输入：图像 + $S_t$", fs=9.8, bold=True, ha="left")
    c.ax.add_patch(Rectangle((1.8, 85.2), 0.85, 0.85, fc=RED, ec="none",
                             alpha=0.9, zorder=6))
    c.text(2.9, 85.62, "已读集合 $S_t$", fs=7.7, ha="left", color=DARK)
    c.ax.add_patch(Rectangle((9.9, 85.2), 0.85, 0.85, fc=GREY, ec="none",
                             alpha=0.2, zorder=6))
    c.ax.add_patch(Rectangle((9.9, 85.2), 0.85, 0.85, fc="none", ec=GREY,
                             lw=0.6, alpha=0.6, zorder=6.1))
    c.text(11.0, 85.62, "未读块", fs=7.7, ha="left", color=DARK)
    c.token_grid(2.0, 71.0, 13.0, 13.0, kept=KEPT)

    c.arrow(15.2, 82.3, 17.4, 82.3, color=DARK, lw=1.7)

    # ---------------------------------------------------------------- (b) 序列
    c.text(17.6, 88.6, "(b) 构造 token 序列", fs=9.8, bold=True, ha="left")

    c.box(17.6, 80.3, 3.8, 3.8, "[CLS]", ORANGE, fs=7.6, fill=0.20)
    c.text(19.5, 78.5, "$p_0$", fs=7.3, color=GREY)
    for x0, lab, plab in [(22.2, "$t_{i_1}$", "$p_{i_1}$"),
                          (26.2, "$t_{i_2}$", "$p_{i_2}$"),
                          (30.9, "$t_{i_k}$", "$p_{i_k}$")]:
        c.box(x0, 80.3, 3.2, 3.8, lab, BLUE, fs=7.6, fill=0.16)
        c.text(x0 + 1.6, 78.5, plab, fs=7.3, color=GREY)
    c.text(30.05, 82.2, "⋯", fs=10, color=GREY)

    c.text(17.6, 75.2, "位置编码按原图位置取，", fs=7.9, ha="left", color=DARK)
    c.text(17.6, 72.8, "不重新编号", fs=7.9, ha="left", color=DARK)
    c.text(17.6, 70.2, "长度 $1+|S_t|$；未读块不进序列", fs=7.8, ha="left",
           color=BLUE, bold=True)

    c.arrow(34.5, 82.2, 37.2, 82.2, color=DARK, lw=1.7)

    # ---------------------------------------------------------------- (c) 前向
    c.text(37.4, 88.6, "(c) 一次前向", fs=9.8, bold=True, ha="left")
    c.box(37.4, 70.6, 10.8, 15.4, color=BLUE, fill=0.10)
    c.text(42.8, 78.4,
           "12 层 ViT\n自注意力 + MLP\n\n只算\n$1+|S_t|$ 个\ntoken",
           fs=8.4, color=DARK)

    # ---------------------------------------------------------------- (d) 输出
    c.text(52.0, 89.2, "(d) 前向的两个输出", fs=9.8, bold=True, ha="left")
    c.arrow(48.4, 84.9, 51.8, 84.9, color=DARK, lw=1.7)
    c.arrow(48.4, 73.8, 51.8, 73.8, color=DARK, lw=1.7)

    c.box(52.0, 82.2, 32.0, 5.4,
          "① CLS → 线性分类头 → 当前预测 $\\hat{y}_t$", BLUE, fs=9.0, fill=0.16)
    c.box(52.0, 67.6, 36.0, 12.4,
          "② 196 个可学习位置查询\n对 CLS + 已读 token 做交叉注意力\n小 MLP → 每个候选位置的分数 $s_j$",
          ORANGE, fs=8.3, fill=0.11)

    # ---------------------------------------------------------------- 停止判断
    c.arrow(70.0, 67.5, 70.0, 65.1, color=DARK, lw=1.7)
    c.diamond(70.0, 62.0, 19.0, 6.0, "$|S_t| = k$ ?", fs=9.2)
    c.text(59.7, 62.0, "k = 预算块数", fs=7.3, color=GREY, ha="right")

    # 是：停止
    c.poly([(79.5, 62.0), (90.0, 62.0), (90.0, 55.5)], color=RED, lw=1.7)
    c.text(84.0, 63.4, "是", fs=8.4, color=RED, bold=True)
    c.box(81.0, 46.5, 18.0, 8.8,
          "读满 k 块，停止\n输出本轮前向的\n预测 $\\hat{y}_t$", RED, fs=8.4, fill=0.13)

    # 否：选块
    c.arrow(70.0, 58.9, 70.0, 55.5, color=BLUE, lw=1.7)
    c.text(71.2, 57.2, "否（未读满）", fs=7.8, color=BLUE, ha="left")
    c.box(52.0, 46.5, 25.5, 8.8,
          "(e) 屏蔽已读位置，取最高分\n$j^{*}=\\mathrm{argmax}_{j}\\,s_j$\n$S_{t+1}=S_t\\cup\\{j^{*}\\}$",
          ORANGE, fs=8.5, fill=0.14, lw=1.7)

    # ---------------------------------------------------------------- 回环
    c.poly([(51.8, 50.9), (8.5, 50.9), (8.5, 70.7)], color=BLUE, lw=1.9)
    c.text(30.0, 52.9, "从头重新前向", fs=10.4, color=BLUE, bold=True)
    c.text(30.0, 48.3, "回到 (a)：$S_{t+1}$ 多一块，下一轮的序列长 1",
           fs=8.2, color=BLUE)

    # ---------------------------------------------------------------- 盲选注记
    c.ax.add_patch(FancyBboxPatch(
        (1.5, 14.0), 47.5, 22.0, boxstyle="round,pad=0,rounding_size=1.0",
        fc="#FFF1E2", ec=ORANGE, lw=1.2, ls="--", zorder=1))
    c.text(3.0, 33.0, "关键：起手时第一块是固定盲选", fs=10.2, bold=True,
           color="#A94400", ha="left")
    c.text(3.0, 29.2,
           "起手时 $S=\\emptyset$，序列里只有 CLS，位置查询唯一能注意的键就是 CLS；\n"
           "而此刻 CLS 的输出与图像内容无关，分数只是位置的函数；\n"
           "所以第一块不由图像决定，总是同一个固定位置。",
           fs=8.5, color=DARK, ha="left", va="top", ls=1.6)
    c.text(3.0, 18.6, "实测 3925 张图：第一块 100% 落在左上角 (0,0)。",
           fs=8.2, color=RED, bold=True, ha="left")

    # ---------------------------------------------------------------- 长度增长
    c.ax.add_patch(FancyBboxPatch(
        (52.0, 14.0), 47.0, 22.0, boxstyle="round,pad=0,rounding_size=1.0",
        fc="#F7F7F7", ec="#C8C8C8", lw=1.0, zorder=1))
    c.text(53.4, 33.0, "序列长度 1 → 2 → … → k+1（橙 CLS，蓝 已读 token）",
           fs=9.2, bold=True, ha="left")

    def length_row(y, n, label, count):
        c.text(61.6, y + 0.72, label, fs=7.8, ha="right", color=DARK)
        for i in range(n):
            col = ORANGE if i == 0 else BLUE
            alpha = 0.88 if i == 0 else 0.55
            c.ax.add_patch(FancyBboxPatch(
                (63.0 + i * 1.8, y), 1.45, 1.45,
                boxstyle="round,pad=0,rounding_size=0.16",
                fc=col, ec="none", alpha=alpha, zorder=3))
        c.text(84.0, y + 0.72, count, fs=7.5, ha="left", color=GREY)

    length_row(29.4, 1, "t = 1", "1 个")
    length_row(26.6, 2, "t = 2", "2 个")
    length_row(23.8, 3, "t = 3", "3 个")
    c.text(61.6, 21.2, "⋮", fs=9, color=GREY)
    length_row(18.4, 11, "t = k+1", "k+1 个")
    c.text(63.0, 15.9, "第 t 轮：$|S_t| = t-1$，长度 $=t$；每加一块，下一轮多 1 个 token",
           fs=7.7, color=DARK, ha="left")

    # ---------------------------------------------------------------- 算力注记
    c.ax.add_patch(FancyBboxPatch(
        (1.5, 7.6), 97.5, 5.0, boxstyle="round,pad=0,rounding_size=0.6",
        fc=BLUE, ec="none", alpha=0.08, zorder=1))
    c.text(3.0, 10.1,
           "算力正比于已读块数：每轮只算 $1+|S_t|$ 个 token，未读块不进入任何一层。",
           fs=8.9, color=DARK, ha="left")
    c.text(58.0, 10.1, "对照：置零版每轮仍算全部 197 个 token。",
           fs=8.2, color=GREY, ha="left")

    c.fig.savefig(OUT, dpi=200)
    plt.close(c.fig)
    img = plt.imread(OUT)
    print(f"wrote {OUT}  {img.shape[1]}x{img.shape[0]} px")


if __name__ == "__main__":
    main()
