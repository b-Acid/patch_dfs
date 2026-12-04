# PatchDFS

复现 GDFS（ICML 2023）与 DIME（ICLR 2024）的**图像分类按需取样**，并回答一个后续问题：把“少读 patch”真正变成“少算 FLOPs、少等延迟”，需要改什么？

课程报告：[docs/report.pdf](docs/report.pdf)（源文件 [docs/report.tex](docs/report.tex)）。全部数字的权威来源：[docs/RESULTS.md](docs/RESULTS.md)；完整复现步骤：[docs/REPRODUCE.md](docs/REPRODUCE.md)。

## 核心思路

1. **少读能保精度，但不等于少算。** 两篇原作每读一块就把网络完整前向一次，未读块置零却照算：预算 10 块时算力反而是整图一次前向的 12–23 倍。
2. **丢 token 让少读等于少算，但单图延迟不降。** 未读块不进 token 序列后，FLOPs 降到整图的 0.72 倍；可单图推理的算术时间本就远小于 kernel 发射等固定开销，11 轮串行把固定开销累积 11 遍，延迟仍是整图一次的 7.3 倍。
3. **单趟选块同时解决两件事。** 前 L 层看全图，用一层 CLS 注意力一次裁决 top-k，其余层只算选中块与一个汇总 token：前向次数恒为 1，k=10 时 FLOPs 0.24 倍、单图延迟 0.87 ms（首次低于整图一次的 1.18 ms），准确率还更高。
4. **串行路由器学到的几乎是位置先验。** 整个测试集（3925 张）上，置零版的选择基本是一张固定掩码，丢 token 版是“固定起手 + 信息区域邻域”；打分时看不到未读内容，是串行结构的固有限制。单趟的选择则随图变化、覆盖全部 196 格。

机制本身不新（EViT、DynamicViT、A-ViT 做过单趟 token 选择）；本仓库的价值是**同一模型、同一数据、同一张卡上的分解测量**：把前向次数、每次前向的固定成本、选择的位置分布分开量化。

## 主要结果

Imagenette，ViT-S/16，预算 k=10；延迟在空闲 RTX 5060 上测，compiled 指 torch.compile reduce-overhead。

| 方法 | 前向次数 | FLOPs | batch 1 | batch 256 | 准确率 |
| --- | --- | --- | --- | --- | --- |
| 作者代码（eager） | 23 | 23× | 129.3 ms | 2757 ms | — |
| 头融合（eager） | 12 | 12× | 67.4 ms | 1438 ms | 0.892 |
| 丢 token（compiled） | 11 | 0.72× | 8.62 ms | 103.7 ms | 0.852 |
| 单趟 L=2（compiled） | 1 | 0.24× | 0.87 ms | 29.6 ms | 0.915 |
| 单趟 L=4（compiled） | 1 | 0.39× | 1.01 ms | 43.0 ms | 0.949 |
| 整图一次（compiled，参照） | 1 | 1× | 1.18 ms | 100.6 ms | 0.994 |

复现精度（单种子）：GDFS MNIST 10/20/50 像素 0.876/0.943/0.973；GDFS CIFAR-10 10/20/30 块 0.785/0.846/0.862；DIME Imagenette 10/15/30 块 0.892/0.926/0.961，惩罚式平均 13.8 块 0.975。单趟准确率为三种子均值。

## 仓库结构

```
src/patchdfs/       模型、数据、训练、评测、算力账本（gdfs / dime / sparse / bench / models）
configs/            六份实验配置（GDFS×2、DIME×2、丢 token、单趟）
scripts/            环境、数据、训练启动脚本；figures/ 为报告图与延迟测量脚本
tests/              27 个单元测试，CPU 可跑
docs/               报告（tex/pdf）、数字权威 RESULTS.md、复现指南 REPRODUCE.md
results/            汇总 JSON、报告图、延迟主表；原始 checkpoint 不提交
third_party/        作者代码只读副本，仅作对照，不被 import
```

## 快速开始

需要 CUDA GPU 与 Python 3.12（报告训练用 RTX PRO 5000，延迟用 RTX 5060）。

```bash
git clone git@github.com:b-Acid/patch_dfs.git
cd patch_dfs
bash scripts/setup_env.sh                 # conda 环境 + pip install -e ".[dev]"
bash scripts/prepare_data.sh              # MNIST / CIFAR-10 / Imagenette2-320 / ViT 权重
PYTHONPATH=src python -m pytest -q        # 27 passed
```

复现实验（启动脚本读 `PATCHDFS_DATA` / `PATCHDFS_ARTIFACTS` / `PATCHDFS_GPU`）：

```bash
bash scripts/run_gdfs.sh mnist 0 && bash scripts/run_gdfs.sh cifar10 0
bash scripts/run_dime.sh mnist 0 && bash scripts/run_dime.sh imagenette 0
CONFIG=configs/sparse/imagenette_token.yaml RUN_NAME=imagenette_token bash scripts/run_dime.sh imagenette 0
bash scripts/run_onepass.sh 0             # 单趟，默认以 artifacts/dime/imagenette/seed0/final.pt 为蒸馏教师
bash scripts/run_baselines.sh center      # 静态基线：center / random / cae
bash scripts/smoke_test.sh                # 不下载完整数据的前向/反向冒烟
```

生成报告图与报告（图脚本只读 results/ 下的 JSON，CPU 即可）：

```bash
python scripts/figures/selection_stats.py && python scripts/figures/report_figs_data.py
python scripts/figures/report_figs_concept.py && python scripts/figures/fig_qualitative.py
python scripts/figures/fig_tokdrop_flow.py && python scripts/figures/fig_llm_truncate.py && python scripts/figures/fig_llm_router.py
cd docs && xelatex report.tex && xelatex report.tex
```

报告字体自动选择：Windows 用宋体/黑体/微软雅黑，其他平台用 Noto CJK（Linux 装 `fonts-noto-cjk`）；必须 XeLaTeX。延迟脚本（`scripts/figures/lat_*.py`）必须在空闲 GPU 上跑，否则数字不可比。

## 测量口径与边界

- 两张卡不同：**绝对毫秒不跨卡比较**，只比同卡相对倍数；FLOPs 与硬件无关。延迟主表为 `results/latency_logs/master_5060.json`（同一会话、三次取中位数）。
- 复现主结果是单种子；单趟给三种子（差异 0.5 个点以内）。论文对照数字为图读数（±0.02）或 Table 3 精确值。
- 丢 token 版比置零版低 2–4 个点；稀疏卷积只算上界、不实现核；“浅层分数足以一次定位”与“两条先验即串行路由器全部”两个对照未跑，结论按间接证据限定。
- 适用域：输入完整可得时单趟占优；获取本身有成本（剂量、采样、带宽）时串行按需取样仍是正确形式。

## 作者代码

`third_party/dynamic-selection`（GDFS）与 `third_party/DIME` 为作者仓库只读副本，用于核对实验设定；各自许可证见目录内 `LICENSE`，上游 commit 见 `UPSTREAM_COMMIT.txt`。
