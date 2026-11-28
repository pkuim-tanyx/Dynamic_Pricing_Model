# MNL 数值实验 · d=2

实验依据根目录的 [`requirement.md`](../../requirement.md)、[`AGENTS.md`](../../AGENTS.md) 和 [`main_v2.5.tex`](../../main_v2.5.tex) 中的 Algorithm 1。输入为 [`data_synthesis`](../../data_synthesis) 中归一化后的正态、指数和均匀特征。三组使用同一组真实参数 $(\theta^*,\beta^*)=((-1.649421725004112,-0.18796003164315178),1.452463147771448)$。

## 实验设计

- 每步从 $N=10$ 个商品中均匀无放回地抽取 $K=5$ 个商品。特征固定为原始数组中该步、该商品的取值。仓库未指定实验的单位成本，取 $c_{t,i}=0$，从而论文中的收入和利润一致。
- 运行步数为 $T_j=10000+49500j$，$j=0,\ldots,20$。每个 $T_j$ 独立初始化并运行 20 次，共 1,260 条轨迹、636,300,000 个定价步。每条轨迹从特征数组的第一个时间步开始。三组之间按 $(T_j,\text{重复编号})$ 配对随机种子，比较时复用抽样商品编号、扰动符号及用于抽样购买结果的均匀数。不同 $(T_j,\text{重复编号})$ 的种子互异。
- 参数域为 $\|\theta\|_2\le 5$、$1\le\beta\le2$，并使用 $\theta_1=(0,0)$、$\beta_1=1$、$H_0=I_3$ 及指定的 $\mu=0.1$。遗憾以相同商品组合上的真实参数最优期望利润减去实际报价的期望利润逐步求和。每个点取 20 次累计遗憾的均值，同时记录样本标准差和标准误。

## Algorithm 1 的 MNL 实现

对给定参数与商品组合，令 $S=\sum_i\exp(x_i^\top\theta)$，$w=W_0(S/e)$，其中 $W_0$ 为 Lambert W 主支。式 (12) 的最优加价为 $1/(\beta\widehat q_0)$，结合 MNL 归一化得共同最优报价 $(1+w)/\beta$，外部选项份额为 $1/(1+w)$，最优利润为 $w/\beta$。代码用标量 Halley 迭代解 $w\exp(w)=S/e$。

以 $B=5(1+10^{-7})$ 上界 $|x_i^\top\theta|$，其中余量覆盖存储为 `float32` 时的归一化误差。令 $w_{\max}=W_0(5e^{B-1})$。每个最优商品份额均至少为 $\exp(-B-1-w_{\max})/(1+w_{\max})$，外部选项份额也大于这个下界。取该下界为 $\varepsilon_g=\varepsilon=7.326847212274599\times10^{-6}$。因此 MNL 闭式解同时是 Algorithm 1 截断单纯形上的解。由于 $V''(q)=1/q$，有 $m_{2,g}=1/(1-\varepsilon_g)$，式 (13) 给出 $\alpha_g=7.326900895357999\times10^{-6}$。报价独立加上随机正负扰动，幅度为 $\alpha_g\min\{1,(3/t)^{1/4}\}$。

每步按真实 MNL 概率抽样购买结果，用当前估计参数及实际报价计算 Fenchel–Young 梯度和 Hessian。Hessian 为含外部选项的增广特征的概率协方差。代码将 Hessian 累加到 $H_t$，解 Newton 线性系统，再在 $H_t$ 度量下投影到参数域。投影先对 $\beta$ 解析消元，再根据活跃约束求解二维椭圆度量的圆盘投影。

## 实验结果

表中为 20 次累计遗憾的均值 ± 标准误。全部 21 个步数设定见 [`summary.csv`](results/summary.csv)。

| 步数 $T$ | 正态特征 | 指数特征 | 均匀特征 |
| ---: | ---: | ---: | ---: |
| 10,000 | 25.51 ± 0.78 | 29.72 ± 1.11 | 24.13 ± 0.72 |
| 505,000 | 43.01 ± 1.28 | 217.54 ± 7.69 | 43.02 ± 1.24 |
| 1,000,000 | 47.93 ± 1.24 | 264.22 ± 10.29 | 47.79 ± 1.63 |

在给定特征数组和真实参数下，百万步的指数组平均累计遗憾约为正态组的 5.51 倍，正态组和均匀组的均值相近。每个步数独立重复实验，均值曲线的局部波动包含抽样误差。参考线的 $C=0.047931066723127906$，图例保留两位小数。

## 复现和输出

从仓库根目录运行。使用 Python 3.12.14、NumPy 2.3.5、Matplotlib 3.10.8 和 GCC 14.2，`run.py` 会将 C++17 计算核心编译到临时目录。`--output-dir` 指向一个新的目录。

```sh
git lfs pull
set -o pipefail
python -B experiments/mnl_d2/run.py --output-dir /tmp/mnl-d2-results --workers 2 2>&1 | tee /tmp/mnl-d2-run.log
cp /tmp/mnl-d2-run.log /tmp/mnl-d2-results/run.log
MPLCONFIGDIR=/tmp/mnl-d2-mpl python -B experiments/mnl_d2/report.py /tmp/mnl-d2-results
```

本次运行从 Git LFS 指针逐一校验了三个复现数组的 SHA-256，并用 `--data-dir /tmp/mnl-d2-input --output-dir experiments/mnl_d2/results --workers 2` 运行。若本地只有 LFS 指针，可以按以下命令准备相同输入。复现脚本也会生成其他维度和对抗特征，本实验仅加载指定的三份数组。

```sh
python -B data_synthesis/generate_data.py --seed 20261126 --output-dir /tmp/mnl-d2-input
python -B data_synthesis/generate_non_gaussian_d2_data.py --output-dir /tmp/mnl-d2-input/non_gaussian_d2
```

- [`config.json`](results/config.json) 保存根种子、参数、输入 SHA-256、环境和编译选项。
- [`runs.csv`](results/runs.csv) 保存每次重复的种子、累计遗憾、执行最后一步更新后的参数和单步遗憾最小值。[`summary.csv`](results/summary.csv) 保存各组统计量。[`run.log`](results/run.log) 保存实际运行进度和用时。
- [总图 PNG](results/combined.png) · [总图 EPS](results/combined.eps) · [面板 1 PNG](results/panel1.png) · [面板 1 EPS](results/panel1.eps) · [面板 2 PNG](results/panel2.png) · [面板 2 EPS](results/panel2.eps)。两个面板均使用对数横轴，面板 2 使用对数纵轴。$C\sqrt{T}$ 参考线锚定于正态组在 $T=10^6$ 的均值，系数记于 [`reference.json`](results/reference.json)。

## 数值校验

- 在 144 次直接按价格优化的数值检验中，MNL 标量解与 BFGS 的最优期望利润最大绝对差为 $1.33\times10^{-15}$。600 个随机正定度量下，参数投影与 SciPy 数值解经 KKT 校正后的最大坐标差为 $3.55\times10^{-15}$。
- 独立用 SciPy 和 NumPy 复算了 36 条短轨迹，累计遗憾及末步参数最大绝对差为 $1.61\times10^{-12}$。另按原始结果的种子复算了三组各自第一条 10,000 步轨迹，最大绝对差为 $6.11\times10^{-13}$。
- 检查了全部 1,260 条记录的终点参数、分组数和种子配对。全实验最小单步遗憾为 $-2.22\times10^{-16}$，为浮点舍入量级，原始值保留在记录中。
