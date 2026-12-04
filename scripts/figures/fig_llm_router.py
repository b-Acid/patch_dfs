"""LLM + 小路由器的概念示意图（中文标注，纯示意，CPU 可跑，不读任何数据文件）。

    python3 scripts/figures/fig_llm_router.py

输出 results/report_fig17_llm_router.png。图 B：腰斩 LLM 取中层隐向量，
小路由器结合未点开素材的离线嵌入裁决"追加哪一段 / 停止"，KV cache 让多轮
追加的总算量等效一次输入全部内容。Canvas / 调色板与 fig_llm_truncate.py 相同。
"""
import os
from itertools import pairwise

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.ft2font import FT2Font
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon

plt.rcParams.update({
    "font.family": ["Noto Sans CJK JP", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})

BLUE, GREEN, ORANGE, RED = "#4C72B0", "#2CA02C", "#FF7F0E", "#D62728"
PURPLE, GREY, DARK = "#9467BD", "#7F7F7F", "#333333"
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "results", "report_fig17_llm_router.png")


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


def embed_row(c, x0, y, alphas, pitch, w, color=PURPLE, zorder=5):
    """从 (x0, y) 起向右画一行"嵌入向量"小格子（视觉正方形；透明度不同表示向量各维）。"""
    h = w * c.w / c.h
    for i, a in enumerate(alphas):
        c.ax.add_patch(FancyBboxPatch(
            (x0 + i * pitch, y), w, h, boxstyle="round,pad=0,rounding_size=0.12",
            fc=color, ec="none", alpha=a, zorder=zorder))


def main():
    c = Canvas(11.0, 7.0)
    XC_LLM = 14.2                                   # LLM 框中心 x
    XC_RT = 50.0                                    # 路由器 / 菱形中心 x
    Y_IN = 77.0                                     # 两路输入进入路由器的高度

    # ---------------------------------------------------------------- 标题
    c.text(1.2, 96.5, "LLM + 小路由器：粗读未点开素材的嵌入，决定追加哪一段或停止",
           fs=13.4, bold=True, ha="left")
    c.text(1.2, 92.3, "腰斩 LLM 提供中层隐向量，小路由器据此裁决下一段读入；KV cache 使多轮追加不增加额外算力。",
           fs=8.8, color=GREY, ha="left")

    # ---------------------------------------------------------------- 左：LLM 大框
    c.box(1.2, 44.0, 26.0, 42.0, color=BLUE, fill=0.10, lw=2.2)
    c.text(XC_LLM, 81.6, "LLM（可腰斩，取中层隐向量）", fs=10.0, bold=True)
    c.text(XC_LLM, 75.6, "输入：当前上下文\n= 问题 query + 已点开素材[已读段]", fs=7.4, ls=1.5)
    c.text(XC_LLM, 69.2, "→ 输出中层隐向量（每个 token 一个）", fs=6.8, color=GREY)
    # 层堆叠：下 3 层照常算（实心），上 3 层腰斩省去（虚线空框），中间红虚线为腰斩位置
    LX, LW, PITCH, LH, LY0 = 4.5, 9.0, 3.0, 1.9, 48.0
    for i in range(6):
        y = LY0 + PITCH * i
        if i < 3:
            c.ax.add_patch(FancyBboxPatch((LX, y), LW, LH, boxstyle="round,pad=0,rounding_size=0.3",
                                          fc=BLUE, ec="none", alpha=0.55, zorder=3))
        else:
            c.ax.add_patch(FancyBboxPatch((LX, y), LW, LH, boxstyle="round,pad=0,rounding_size=0.3",
                                          fc="none", ec=GREY, lw=0.8, ls=(0, (2, 1.4)), zorder=3))
    y_cut = LY0 + 3 * PITCH - (PITCH - LH) / 2
    c.ax.plot([3.6, 14.0], [y_cut, y_cut], color=RED, lw=1.2, ls=(0, (3, 2)), zorder=5)
    c.text(14.8, y_cut, "腰斩 → 取中层隐向量", fs=6.8, color=RED, bold=True, ha="left")
    c.text(14.8, LY0 + (3 * PITCH - (PITCH - LH)) / 2, "浅层：照常算", fs=6.8, color=DARK, ha="left")
    c.text(14.8, LY0 + 3 * PITCH + (3 * PITCH - (PITCH - LH)) / 2, "深层：省去不算",
           fs=6.8, color=GREY, ha="left")

    # ① LLM → 路由器
    c.arrow(27.2, Y_IN, 42.5, Y_IN, color=DARK, lw=1.7)
    c.text(34.85, 80.4, "① 上下文隐向量\n（来自 LLM 中层）", fs=7.0, ls=1.4)

    # ---------------------------------------------------------------- 右上：未点开素材池
    c.ax.add_patch(FancyBboxPatch(
        (72.0, 63.5), 26.8, 22.5, boxstyle="round,pad=0,rounding_size=1.0",
        fc=PURPLE, ec=GREY, lw=1.3, ls=(0, (4, 2.5)), alpha=0.07, zorder=1))
    c.ax.add_patch(FancyBboxPatch(
        (72.0, 63.5), 26.8, 22.5, boxstyle="round,pad=0,rounding_size=1.0",
        fc="none", ec=GREY, lw=1.3, ls=(0, (4, 2.5)), zorder=1.1))
    c.text(85.4, 83.0, "未点开素材的离线嵌入（粗读）", fs=8.4, bold=True)
    c.text(85.4, 79.6, "每段素材一个离线算好的嵌入向量（粗信息）", fs=6.6, color=GREY)
    vecs = [(0.85, 0.40, 0.65, 0.30), (0.35, 0.80, 0.50, 0.70), (0.60, 0.30, 0.85, 0.45),
            (0.45, 0.65, 0.35, 0.80), (0.75, 0.50, 0.40, 0.60)]
    for i, alphas in enumerate(vecs):
        bx = 73.3 + 4.84 * i
        c.box(bx, 65.3, 4.3, 10.0, color=PURPLE, fill=0.10, lw=1.0, r=0.5)
        c.text(bx + 2.15, 72.9, f"素材{'①②③④⑤'[i]}", fs=6.6)
        embed_row(c, bx + 0.67, 67.6, alphas, 0.78, 0.62)

    # ② 素材池 → 路由器
    c.arrow(72.0, Y_IN, 57.5, Y_IN, color=DARK, lw=1.7)
    c.text(64.75, 80.4, "② 未点开素材的\n嵌入向量（粗读）", fs=7.0, ls=1.4)

    # ---------------------------------------------------------------- 中：小路由器（明显小于 LLM）
    c.box(42.5, 72.5, 15.0, 9.0, color=ORANGE, fill=0.20, lw=2.4)
    c.text(XC_RT, 78.9, "路由器（远小于 LLM）", fs=8.6, bold=True)
    c.text(XC_RT, 75.2, "判定每段是否有利于当前问题", fs=6.6)
    c.arrow(XC_RT, 72.5, XC_RT, 60.0, color=ORANGE, lw=1.7)
    c.text(51.0, 66.5, "裁决", fs=6.8, color="#A94400", ha="left")

    # ---------------------------------------------------------------- 菱形：决策
    Y_DM = 54.5                                   # 菱形中心 y
    c.diamond(XC_RT, Y_DM, 23.0, 11.0, "还有利于问题的\n未读素材？", fs=8.6, color=DARK, fill=0.08)

    # 是：选一段追加 → 回环到 LLM 上下文
    c.arrow(XC_RT, Y_DM - 5.5, XC_RT, 43.0, color=BLUE, lw=1.9)
    c.text(51.0, 46.0, "是", fs=8.0, bold=True, color=BLUE, ha="left")
    c.box(40.0, 35.0, 20.0, 8.0, "选最有利的一段\n追加进上下文", BLUE, fs=8.4, fill=0.14, lw=1.8, bold=True)
    c.poly([(40.0, 39.0), (XC_LLM, 39.0), (XC_LLM, 44.0)], color=BLUE, lw=1.9)
    c.text(15.6, 41.6, "KV cache：已读前缀复用，每轮只算新增 token", fs=6.8, color=BLUE, ha="left")

    # 否 / 已读明白：停止
    c.arrow(61.5, Y_DM, 72.0, Y_DM, color=RED, lw=1.9)
    c.text(66.75, Y_DM + 2.8, "否 / 已读明白", fs=7.4, bold=True, color=RED)
    c.ax.add_patch(FancyBboxPatch(
        (72.0, 48.0), 26.8, 13.0, boxstyle="round,pad=0,rounding_size=0.8",
        fc=RED, ec="none", alpha=0.14, zorder=4))
    c.ax.add_patch(FancyBboxPatch(
        (72.0, 48.0), 26.8, 13.0, boxstyle="round,pad=0,rounding_size=0.8",
        fc="none", ec=RED, lw=1.8, zorder=4.1))
    c.text(85.4, 56.0, "停止，输出答案 / 决策", fs=10.0, bold=True, zorder=12.2)
    c.text(85.4, 51.3, "不再读入新素材", fs=6.8, color=GREY)

    # ---------------------------------------------------------------- 底部注记
    c.ax.add_patch(FancyBboxPatch(
        (1.2, 17.0), 97.6, 13.5, boxstyle="round,pad=0,rounding_size=1.0",
        fc="#FFF6EC", ec=ORANGE, lw=1.1, ls=(0, (4, 2.5)), zorder=1))
    c.text(2.7, 26.2, "① KV cache 逐段追加的总算量等效一次输入全部内容 → 多轮裁决不增加额外算量（对照视觉串行每轮从头重算）。",
           fs=7.8, color=DARK, ha="left")
    c.text(2.7, 21.0, "② 路由器必须看到素材粗信息（嵌入），否则退化为位置先验——本文第 4 节视觉选择的教训。",
           fs=7.8, color=DARK, ha="left")

    # ---------------------------------------------------------------- 合力注记条
    c.ax.add_patch(FancyBboxPatch(
        (1.2, 3.0), 97.6, 11.5, boxstyle="round,pad=0,rounding_size=0.6",
        fc=BLUE, ec="none", alpha=0.08, zorder=1))
    c.text(2.7, 10.8, "腰斩 LLM + 小路由器 → 省大量 token，性能不变（设计思路，实验待补）。",
           fs=9.4, bold=True, ha="left")
    c.text(2.7, 6.4, "框体大小仅示意两者相对体量；路由器只读中层隐向量与素材嵌入做裁决，不生成 token。",
           fs=7.2, color=GREY, ha="left")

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
