# MNL 数值实验 · d=2

实验按 [`requirement.md`](../../requirement.md) 和 [`main_v2.5.tex`](../../main_v2.5.tex) 的 Algorithm 1 运行正态、指数、均匀和对抗特征，分别绘制正态、指数与均匀或对抗特征的对比图。数据来自 [`data_synthesis`](../../data_synthesis)，各组共用同一组真实参数 $(\theta^*,\beta^*)=((-1.649421725004112,-0.18796003164315178),1.452463147771448)$。对抗组在第 $k$ 个时期（$2^{k-1}\le t<2^k$）内，所有商品共用一个特征向量，奇数时期用 $(1,0)$，偶数时期用 $(0,1)$。

## 实验设计

- 每步从 10 个商品中均匀无放回抽取 5 个。单位成本取 0，初始化为 $\theta_1=(0,0)$、$\beta_1=1$、$H_0=I_3$，步长参数为 $\mu=0.1$。估计参数在 $\|\theta\|_2\le5$、$1\le\beta\le2$ 的约束内更新。
- 沿用 `codex/mnl-numerical-experiment` 的根种子 `20261127`、NumPy PCG64、派生键 `(2, 重复编号, 随机流编号)` 和抽样实现。随机流 0、1、2 分别用于商品集合、扰动符号和顾客选择。三组在同一重复编号下使用相同随机流。
- 每组运行 20 条 1,000,000 步轨迹，在 $T_j=10000+49500j$、$j=0,\dots,20$ 时记录累计遗憾。共运行 60 条轨迹、60,000,000 个定价步，得到 1,260 条记录。不同步数复用同一轨迹的前缀，与旧分支的设计一致。

## Algorithm 1 的 MNL 实现

令 $S=\sum_i\exp(x_i^\top\theta)$，$w=W_0(S/e)$，其中 $W_0$ 为 Lambert W 主支。式 (12) 的最优加价为 $1/(\beta\widehat q_0)$，结合 MNL 归一化得共同最优报价 $(1+w)/\beta$、外部选项份额 $1/(1+w)$ 和最优期望利润 $w/\beta$。C++ 计算核心用 Halley 迭代解 $w\exp(w)=S/e$。

沿用旧分支按单位范数和 $\|\theta\|_2\le5$ 计算的截断值 $\varepsilon=\varepsilon_g=7.32685440255835\times10^{-6}$。由 $V''(q)=1/q$ 和式 (13)，得到 $\alpha_g=7.326908085747116\times10^{-6}$，报价逐商品独立加上正负扰动，幅度为 $\alpha_g\min\{1,(3/t)^{1/4}\}$。输入文件按 SHA-256 校验，存储范数的校验容差为 $10^{-7}$。

每步按真实 MNL 概率抽样购买结果，并用估计参数与实际报价计算 Fenchel–Young 梯度和 Hessian。更新在累积 Hessian 度量下投影到参数域。遗憾为真实参数下的最优期望利润减去实际报价的期望利润，再按步累加。

## 原始指数与随机符号指数特征

用[随机符号指数特征](../../data_synthesis/non_gaussian_d2/x_exponential_d2_signed.npz)和原始指数特征分别运行 Algorithm 1。两组使用相同的真实参数、初始值、定价算法和实验种子 `20261127`。每个重复编号上的商品集合、价格扰动符号及顾客选择用的均匀随机数在两组之间配对。各组运行 20 条百万步轨迹，在 21 个指定步数记录累计遗憾，共有 840 条检查点记录。

| 步数 $T$ | 原始指数特征 | 随机符号指数特征 |
| ---: | ---: | ---: |
| 10,000 | 29.23 ± 1.17 | 25.39 ± 0.71 |
| 505,000 | 209.93 ± 9.54 | 44.11 ± 0.98 |
| 1,000,000 | 263.42 ± 13.74 | 48.48 ± 1.08 |

表中为均值 ± 标准误，标准误反映固定特征数组下的重复抽样波动。百万步时，随机符号组的平均累计遗憾低 81.59%。双对数面板将 $C\sqrt{T}$ 锚定在 $T=10{,}000$ 时两组均值的算术平均，$C=0.27313937158388074$，图例显示 0.27。

原始指数的 420 条记录与同种子的历史运行逐字段一致。用 SciPy 独立复算了随机符号组第一次重复的前 10,000 步累计遗憾，绝对差为 $3.84\times10^{-13}$。由逐次记录复算并核对了全部 42 组统计量，三份 PNG 和三份 EPS 都通过格式校验。

[逐次记录](results_signed_seed_20261127/runs.csv) · [汇总统计](results_signed_seed_20261127/summary.csv) · [实验配置](results_signed_seed_20261127/config.json) · [运行日志](results_signed_seed_20261127/run.log) · [参考线配置](results_signed_seed_20261127/reference.json)

[总图 PNG](results_signed_seed_20261127/combined.png) · [总图 EPS](results_signed_seed_20261127/combined.eps) · [面板 1 PNG](results_signed_seed_20261127/panel1.png) · [面板 1 EPS](results_signed_seed_20261127/panel1.eps) · [面板 2 PNG](results_signed_seed_20261127/panel2.png) · [面板 2 EPS](results_signed_seed_20261127/panel2.eps)

运行使用 Python 3.12.14、NumPy 2.3.5、Matplotlib 3.10.8 和 GCC 14.2。归档运行用 `--data-dir` 指向两份输入的临时目录，输入 SHA-256 见实验配置。从仓库根目录运行以下命令可用检出的同一份输入复现结果。

```sh
git lfs pull --include='data_synthesis/non_gaussian_d2/x_exponential_d2.npy,data_synthesis/non_gaussian_d2/x_exponential_d2_signed.npz' --exclude=''
set -o pipefail
work_dir=$(mktemp -d /tmp/mnl-d2-signed.XXXXXX)
OPENBLAS_NUM_THREADS=1 python -B experiments/mnl_d2/run.py --features exponential_signed exponential --output-dir "$work_dir/results" --workers 2 2>&1 | tee "$work_dir/run.log"
cp "$work_dir/run.log" "$work_dir/results/run.log"
MPLCONFIGDIR="$work_dir/mpl" python -B experiments/mnl_d2/report.py "$work_dir/results" --style historical
```

## 正态、随机符号指数与均匀特征

从[正态](results_seed_20261127/runs.csv)、[随机符号指数](results_signed_seed_20261127/runs.csv)和[均匀](results_uniform_seed_20261127/runs.csv)的归档各取 420 条记录。三组实验配置和逐次记录使用同一根种子 `20261127`。生成指数特征符号用的种子为 `20261203`。

沿用[原三组对比图](results_uniform_seed_20261127/combined.png)的双面板样式，随机符号指数使用原指数曲线的橙色虚线与空心方块。双对数面板仍以 $T=10{,}000$ 时三组均值的算术平均标定参考线，$C=0.2627943278737119$，图例显示 0.26。

[总图 PNG](results_signed_uniform_seed_20261127/combined.png) · [总图 EPS](results_signed_uniform_seed_20261127/combined.eps) · [汇总统计](results_signed_uniform_seed_20261127/summary.csv) · [逐次记录](results_signed_uniform_seed_20261127/runs.csv) · [配置及记录来源](results_signed_uniform_seed_20261127/config.json)

从仓库根目录执行以下命令，在临时目录复现总图和两个分图的 PNG 与 EPS 文件。

```sh
work_dir=$(mktemp -d /tmp/mnl-d2-signed-uniform.XXXXXX)
cp experiments/mnl_d2/results_signed_uniform_seed_20261127/runs.csv "$work_dir/runs.csv"
MPLCONFIGDIR="$work_dir/mpl" python -B experiments/mnl_d2/report.py "$work_dir" --style historical
```

### 价格敏感度和报价误差轨迹

使用种子 `20261127` 重放正态、随机符号指数和均匀特征各 20 条百万步轨迹。左图显示每轮实际用于报价的更新前估计 $\beta_t$ 在重复之间的均值，灰色参考线对应 $\beta^*=1.452463147771448$。右图沿用[旧图](results_uniform_seed_20261127/beta_price_trajectories.png)的统计口径，对实际报价（含探索扰动）与同一商品集合的真实参数最优报价之差计算 RMSE。两个面板使用对数时间轴，左图使用对数纵轴，右图使用从 0 开始的线性纵轴。

重放的 1,260 条检查点记录与三组对比实验的记录逐字节一致。正态和均匀两组的 377 个绘图点与旧图逐项一致。[PNG](results_signed_uniform_seed_20261127/beta_price_trajectories.png) · [EPS](results_signed_uniform_seed_20261127/beta_price_trajectories.eps) · [绘图点 CSV](results_signed_uniform_seed_20261127/beta_price_trajectories.csv)

```sh
git lfs pull --include='data_synthesis/x_d2.npy,data_synthesis/non_gaussian_d2/x_exponential_d2_signed.npz,data_synthesis/non_gaussian_d2/x_uniform_d2.npy' --exclude=''
work_dir=$(mktemp -d /tmp/mnl-d2-signed-trajectory.XXXXXX)
OPENBLAS_NUM_THREADS=1 python -B experiments/mnl_d2/run.py --features gaussian exponential_signed uniform --record-trajectories --output-dir "$work_dir/replay" --workers 2
MPLCONFIGDIR="$work_dir/mpl" python -B experiments/mnl_d2/plot_trajectories.py "$work_dir/replay" --signed-exponential
```

## 正态、指数与均匀特征

均匀组使用 `x_uniform_d2.npy` 和种子 `20261127` 独立重跑了 20 条百万步轨迹。正态和指数的 840 条记录直接沿用同一随机流配置下的既有运行，逐行核验一致。对均匀组第一条轨迹的前 10,000 步用 SciPy 独立复算，累计遗憾的绝对差为 $2.97\times10^{-12}$。[正态和指数的原始记录](results_seed_20261127/runs.csv)

| 步数 $T$ | 正态特征 | 指数特征 | 均匀特征 |
| ---: | ---: | ---: | ---: |
| 10,000 | 25.83 ± 1.03 | 29.23 ± 1.17 | 27.62 ± 1.26 |
| 505,000 | 43.79 ± 1.35 | 209.93 ± 9.54 | 46.39 ± 1.35 |
| 1,000,000 | 47.57 ± 1.45 | 263.42 ± 13.74 | 50.36 ± 1.50 |

表中为均值 ± 标准误。双面板的基本样式沿用 `codex/mnl-numerical-experiment`。双对数面板的 $C\sqrt{T}$ 参考线以 $T=10{,}000$ 时三组均值的算术平均为锚点，$C\approx0.27560077$，图例显示 0.28。[完整统计表](results_uniform_seed_20261127/summary.csv) · [三组原始记录](results_uniform_seed_20261127/runs.csv) · [均匀组配置](results_uniform_seed_20261127/config.json) · [均匀组运行日志](results_uniform_seed_20261127/run.log)

[总图 PNG](results_uniform_seed_20261127/combined.png) · [总图 EPS](results_uniform_seed_20261127/combined.eps) · [面板 1 PNG](results_uniform_seed_20261127/panel1.png) · [面板 1 EPS](results_uniform_seed_20261127/panel1.eps) · [面板 2 PNG](results_uniform_seed_20261127/panel2.png) · [面板 2 EPS](results_uniform_seed_20261127/panel2.eps)

以下命令重新生成三组记录和图件。仅重跑均匀组时，将 `--features gaussian exponential uniform` 改为 `--features uniform`，并将该组记录与已有的正态、指数记录合并后绘图。

```sh
python -B experiments/mnl_d2/run.py --features gaussian exponential uniform --output-dir /tmp/mnl-d2-uniform-comparison --workers 2
MPLCONFIGDIR=/tmp/mnl-d2-mpl python -B experiments/mnl_d2/report.py /tmp/mnl-d2-uniform-comparison --style historical
```

### 百万步的价格敏感度和报价误差

沿用正态、指数、均匀三组各 20 条百万步轨迹与原随机流。左图在 $1\le t\le 10^6$ 展示每轮实际用于报价的更新前估计 $\beta_t$ 的重复均值。灰色参考线为 $\beta^*=1.452463147771448$。右图覆盖 $10^4\le t\le 10^6$，先按每轮和每次重复计算五件商品实际报价（含探索扰动）相对于同一商品集合的真实参数最优价格的平方误差，再汇总成 RMSE。

两个面板的横轴为对数时间。左图的纵轴为对数坐标，曲线从逐轮均值中按对数时间取样。右图的纵轴为从 0 开始的线性坐标，刻度以普通小数显示。中间点按对数时间分箱，每轮均计入对应箱的 RMSE，首末点直接用该轮的 RMSE。[总图 PNG](results_uniform_seed_20261127/beta_price_trajectories.png) · [总图 EPS](results_uniform_seed_20261127/beta_price_trajectories.eps) · [绘图点 CSV](results_uniform_seed_20261127/beta_price_trajectories.csv)

```sh
python -B experiments/mnl_d2/run.py --features gaussian exponential uniform --record-trajectories --output-dir /tmp/mnl-d2-trajectory-replay --workers 2
MPLCONFIGDIR=/tmp/mnl-d2-mpl python -B experiments/mnl_d2/plot_trajectories.py /tmp/mnl-d2-trajectory-replay
```

重放产生的 1,260 条检查点记录与既有比较实验的 `runs.csv` 逐字节一致。[原始检查点记录](results_uniform_seed_20261127/runs.csv)

## 正态、指数与对抗特征

表中为累计遗憾的均值 ± 标准误。全部 21 个步数的统计量见 [`summary.csv`](results_seed_20261127/summary.csv)。

| 步数 $T$ | 正态特征 | 指数特征 | 对抗特征 |
| ---: | ---: | ---: | ---: |
| 10,000 | 25.83 ± 1.03 | 29.23 ± 1.17 | 86.61 ± 1.28 |
| 505,000 | 43.79 ± 1.35 | 209.93 ± 9.54 | 3,897.79 ± 36.59 |
| 1,000,000 | 47.57 ± 1.45 | 263.42 ± 13.74 | 9,414.77 ± 95.90 |

沿用旧双面板图的配色、线型、空心点型和坐标样式。面板 1 使用对数横轴和从零起的线性纵轴，面板 2 使用双对数坐标。参考线 $C\sqrt{T}$ 的标定规则也沿用旧图，在 $T=10{,}000$ 处经过三组均值的算术平均，本图 $C\approx0.47225424$，图例显示 0.47。

[总图 PNG](results_seed_20261127/combined.png) · [总图 EPS](results_seed_20261127/combined.eps) · [面板 1 PNG](results_seed_20261127/panel1.png) · [面板 1 EPS](results_seed_20261127/panel1.eps) · [面板 2 PNG](results_seed_20261127/panel2.png) · [面板 2 EPS](results_seed_20261127/panel2.eps)

## 复现和核验

从仓库根目录执行。运行使用 Python 3.12.14、NumPy 2.3.5、Matplotlib 3.10.8 和 GCC 14.2，`run.py` 会将 C++17 计算核心编译到临时目录。将 `--output-dir` 指向尚未创建的目录。

```sh
git lfs pull
set -o pipefail
python -B experiments/mnl_d2/run.py --output-dir /tmp/mnl-d2-results-20261127 --workers 2 2>&1 | tee /tmp/mnl-d2-seed-20261127.log
cp /tmp/mnl-d2-seed-20261127.log /tmp/mnl-d2-results-20261127/run.log
MPLCONFIGDIR=/tmp/mnl-d2-mpl python -B experiments/mnl_d2/report.py /tmp/mnl-d2-results-20261127
```

本次运行从 Git LFS 指针逐一校验了三个复现数组的 SHA-256，使用 `--data-dir /tmp/mnl-d2-input --output-dir experiments/mnl_d2/results_seed_20261127 --workers 2` 运行。若本地只有 LFS 指针，按以下命令准备相同输入。

```sh
python -B data_synthesis/generate_data.py --seed 20261126 --output-dir /tmp/mnl-d2-input
python -B data_synthesis/generate_non_gaussian_d2_data.py --output-dir /tmp/mnl-d2-input/non_gaussian_d2
```

- [`config.json`](results_seed_20261127/config.json) 保存根种子、随机流、参数、输入 SHA-256、环境和编译选项。[`runs.csv`](results_seed_20261127/runs.csv) 保存逐次累计遗憾、参数和最小单步遗憾。[`run.log`](results_seed_20261127/run.log) 保存完整运行进度。[`reference.json`](results_seed_20261127/reference.json) 保存绘图的参考线系数。
- 正态组的 420 条记录按重复编号和步数与旧分支逐一对齐，累计遗憾的最大绝对差为 $3.47\times10^{-11}$。[旧分支逐次记录](https://github.com/pkuim-tanyx/Dynamic_Pricing_Model/blob/c8bb30d780dcb24af91fdd844b383c64eec55e3b/mnl_experiment/results/regret_runs.csv)
- 用 SciPy 独立复算了对抗组第一条轨迹的前 10,000 步，累计遗憾的绝对差为 $8.53\times10^{-13}$。63 组汇总统计均由原始记录复算校验，三份 EPS 均通过 Ghostscript 解析。
- 之前使用种子 `20261128` 的正态、指数和均匀组结果保存在 [`results/`](results/)，对应复现代码见[提交 `d2e706c`](https://github.com/pkuim-tanyx/Dynamic_Pricing_Model/tree/d2e706c097dcb2bfcc4a9623ad37b4073ec199c2/experiments/mnl_d2)。
