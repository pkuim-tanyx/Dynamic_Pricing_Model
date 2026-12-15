# UCI Car Evaluation 动态定价实验

使用 1,728 个车型和由评级标签校准的 `θ*`。每期独立、均匀、无放回地抽取 100 个车型，车型的 22 维特征跨期固定。评级数据没有成交和价格记录，消费者选择由各模型在实际张贴价下模拟生成。五种模型分别是 MNL、标准 Logistic MDM、标准 Gumbel MDM、标准 Gaussian MDM 和 `σⱼ = 1` 的 MMM，外部选项使用与商品相同的扰动函数。每次运行的环境、学习器和最优定价基准使用同一种模型。 [UCI 数据包](../../data_synthesis/uci_car_evaluation/README.md) · [main 的实验要求](https://github.com/pkuim-tanyx/Dynamic_Pricing_Model/blob/72a476ad8111d46157e82a60d9517bc61ddfca04/requirement_UCI.md) · [论文](../../main_v2.5.tex)

## 参数和计算

- 将独热特征除以 `√7`，将校准参数 `θ*` 乘以 `√7`，使特征满足论文的单位二范数条件并保持效用内积。归一化后的 `‖θ*‖₂ ≈ 48.39`，实验设 `‖θ‖₂ ≤ 50`、`β ∈ [1, 10]`。沿用数据包的 `β* = 5`，单位成本设为零。
- 按 Algorithm 1 初始化 `θ₁ = 1₂₂`、`β₁ = 2`、`H₀ = I₂₃`。式 (17) 的 `μ₁₇ = (v_min / v_max)² / (2(K+1))`，因此 `μ = max(μ₁₇, 0.1) = 0.1`。先解严格凹的收益问题，再恢复贪婪价格。用一致有效的份额下界 `ε = ε_g`，在所求内点最优解满足该下界时可直接解 KKT 方程。每个商品的价格叠加独立的 Rademacher 扰动，幅度为 `α_g min(1, (23/t)^(1/4))`。`α_g` 由式 (13) 计算。[份额下界、探索幅度与步长](CONSTANTS.md)
- 用张贴价计算 Fenchel–Young 梯度及 Hessian。代码将由 7 个非零特征构成的设计行用于稀疏累加，计算 `Q_t = X̃_tᵀ[diag(v) − vvᵀ/sum(v)]X̃_t`，其中 `v_j = 1/Vⱼ″(q_j)`，外部选项计入分母。累加 `H_t = H_{t−1} + Q_t`，通过 Cholesky 分解求 Newton 方向，再在 `H_t` 度量下投影到参数空间。[轨迹和投影](engine.cpp) · [定价和选择求解器](pum.hpp)
- 每步将真参数最优价和张贴价的期望收益之差计入累计遗憾。每种模型从初始参数运行 20 条各 1,000,000 期的独立轨迹。每条轨迹在 `T = 10,000 + 49,500j`、`j = 0, …, 20` 记录一次。同一重复的 21 个截点共享轨迹前缀，算法及随机流都与终止期数无关。五种模型的同一重复使用配对的商品、扰动符号及选择均匀数随机流。

## 复现

在仓库根目录运行。使用 Python 3.12、支持 C++17 的 `g++`，以及 [Python 依赖](requirements.txt)。

```bash
python -m pip install -r experiments/uci/requirements.txt
result_dir=$(mktemp -d /tmp/uci-car-results.XXXXXX)
OPENBLAS_NUM_THREADS=1 python -B -m experiments.uci.run \
  --output-dir "$result_dir" --workers 2
python -B -m experiments.uci.plot_results "$result_dir/regret_summary.csv"
OPENBLAS_NUM_THREADS=1 python -B -m experiments.uci.verify \
  --cxxflags='-O3 -march=native -std=c++17 -fno-math-errno' \
  --results "$result_dir"
```

运行程序保存输入校验和、模型常数、求解器构建信息、种子、运行日志、逐重复结果和汇总。相同配置下可以续跑已完成的重复。汇总以 20 个独立重复的算术平均为中心，同时保存样本标准差和标准误。面板 1 为对数横轴、线性纵轴，面板 2 为双对数坐标。合图的 `C√T` 参考线在首个截点经过五条曲线的算术平均，分模型图的参考线经过该模型的首个截点。

## 结果

完整实验运行了 100 条百万期轨迹。下表为 20 次独立重复的平均累计遗憾和终点标准误。合图的参考线系数为 `C = 1.53`。

| 模型 | `T = 10,000` 平均累计遗憾 | `T = 1,000,000` 平均累计遗憾 | 终点标准误 |
| --- | ---: | ---: | ---: |
| MNL | 132.5257 | 219.5217 | 7.2933 |
| MDM + Logistic | 177.4970 | 306.2403 | 9.5342 |
| MDM + Gumbel | 160.0403 | 268.4224 | 8.9889 |
| MDM + Gaussian | 165.1845 | 227.6657 | 8.4376 |
| MMM | 128.9350 | 291.6974 | 7.4586 |

按式 (13) 得到的扰动幅度在 MNL 和三种 MDM 的双精度价格上均未产生可表示的变化。MMM 的全部价格扰动均可表示。运行结果记录了逐次变化次数，配置保留 Gaussian 理论幅度的对数。[浮点精度说明](CONSTANTS.md#浮点精度)

独立验算覆盖最优定价、选择概率、Fenchel–Young 导数、参数投影和五种模型的短轨迹，并重算全部 105 条汇总。短轨迹累计遗憾最大绝对差为 `5.68e−13`。单独跑到 `T = 59,500` 与百万期轨迹的前两个截点逐项相同。

[实验配置](results/config.json) · [逐重复结果](results/regret_runs.csv) · [汇总统计](results/regret_summary.csv) · [运行日志](results/run.log) · [独立验算](results/verify.log)

- 双面板 [PNG](results/uci_regret_two_panel.png) · [EPS](results/uci_regret_two_panel.eps)
- 面板 1 [PNG](results/uci_regret_panel1.png) · [EPS](results/uci_regret_panel1.eps)
- 面板 2 [PNG](results/uci_regret_panel2.png) · [EPS](results/uci_regret_panel2.eps)
- [分模型图](results/figures) · [参考线系数](results/plot_config.json)

## MNL、MDM + Gaussian 与 MMM 补充对比

- 遗憾图沿用原图的坐标、颜色、线型和标记，复用原实验 21 个截点的均值。参考线按图中三条曲线在首个截点的算术平均确定，`C = 1.42`。[PNG](results/uci_regret_mnl_gaussian_mmm_two_panel.png) · [EPS](results/uci_regret_mnl_gaussian_mmm_two_panel.eps)
- 诊断图的左面板画出 $t=1,\ldots,10^6$ 用于当轮定价的 $\beta_t$，参考线为 $\beta^*=5$。右面板画出 $t=10^4,\ldots,10^6$ 的逐轮价格误差。两个面板均使用双对数坐标。[PNG](results/uci_beta_price_mnl_gaussian_mmm_two_panel.png) · [EPS](results/uci_beta_price_mnl_gaussian_mmm_two_panel.eps)

价格误差为当轮同一车型集合 $S_t$ 上的 $\|p_t-p_t^*\|_2/\sqrt{|S_t|}$。$p_t$ 是含扰动的实际张贴价，$p_t^*$ 是用真参数求出的最优价。每条曲线先对原来的 20 次重复逐轮取算术平均。为了控制图件体积，绘图时在对数时间轴的每个区间保留实际数值的首点、尾点及极值，覆盖指定的首末两轮。[绘图点](results/diagnostics/plot_points.csv) · [诊断配置与日志](results/diagnostics)

本次从已保存的原始配置和种子重放 60 条百万期轨迹。全部 1,260 个截点与原记录逐项一致。每个中间截点的更新后估计值也与下一轮的定价参数相同。逐轮二进制记录和完整均值保存在本地 `.runtime` 缓存，分支中保存可直接读出的绘图点。[验算日志](results/diagnostics/verify.log)

```bash
followup_dir=$(mktemp -d /tmp/uci-followup.XXXXXX)
cp experiments/uci/results/regret_summary.csv "$followup_dir/"
OPENBLAS_NUM_THREADS=1 python -B -m experiments.uci.run_diagnostics \
  --output-dir "$followup_dir/diagnostics" --workers 2
python -B -m experiments.uci.plot_followup regret --results-dir "$followup_dir"
python -B -m experiments.uci.plot_followup diagnostics --results-dir "$followup_dir"
```
