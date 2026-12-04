# MDM 数值实验

分别对标准 Logistic、最大值型标准 Gumbel、标准 Gaussian 运行 Algorithm 1。每次实验对 10 个商品和外部选项使用同一种边际 CDF。三个实验使用相同的合成特征与真参数，以及相互独立的抽样、价格扰动和顾客选择随机流。[实验要求](../../requirement.md) · [论文](../../main_v2.5.tex)

每一步从全部 252 个五商品子集中均匀抽取一个。对每种分布及每个维度 `d = 2, 10, 50`，从初值独立运行 20 条一百万步轨迹。在 `T = 10,000 + 49,500j`、`j = 0, …, 20` 处记录累计遗憾。更新和扰动幅度只依赖已运行步数，用相同种子单独运行到任一指定 `T` 会得到相同结果。同一重复在不同 `T` 的观测值共享轨迹前缀。

## 定价、选择与参数更新

合成数据和参数空间沿用已有实验。设单位成本为零、`‖θ‖₂ ≤ 5`、`1 ≤ β ≤ 2`。初始化 `θ₁ = 0`、`β₁ = 1`、`H₀ = λ₀I`、`λ₀ = 1`。学习率参数取 `μ = 0.1`。在每步的贪婪价格上叠加独立的 Rademacher 扰动，幅度为 `α_g min(1, ((d+1)/t)^(1/4))`。用实际张贴价下的 MDM 选择概率计算 Fenchel–Young 梯度和 Hessian，累加 Hessian 后求解 Newton 方向并在累积 Hessian 的度量下投影。[轨迹实现](kernel.py)

令 `S = 1 − F`，`f = F′`。MDM 选择由 `qᵢ = S(λ − uᵢ)` 给出，`λ` 通过 `∑ᵢqᵢ = 1` 求解，且 `1/V″(qᵢ) = f(λ − uᵢ)`。因此选择 Jacobian 为 `diag(v) − vvᵀ/∑ᵢvᵢ`，其中 `vᵢ = f(λ − uᵢ)` 包含外部选项。令 `Aᵢ(q) = V′(q) + qV″(q)`，`A₀(q) = V′(q) − (1−q)V″(q)`。最优定价的 KKT 方程为 `Aᵢ(qᵢ) = xᵢᵀθ − τ`、`A₀(q₀) = −τ` 和 `∑ᵢqᵢ = 1`。由最优份额恢复贪婪价格。累计遗憾为每步同一商品集上真参数的最优期望收益减去张贴价的期望收益之和。[MDM 求解器](model.py)

## 截断阈值和探索幅度

`ε_g` 是论文给出的统一下界。为选取其数值，使用 `bᵢ = xᵢᵀθ ∈ [−B, B]`，`B = 5.000001`，其中余量覆盖合成特征存为 `float32` 的舍入误差。由 KKT 方程隐式求导，`∂τ/∂bⱼ = (1/Aⱼ′)/∑ᵢ(1/Aᵢ′)` 严格介于 0 和 1。因而每个商品份额随本商品系数增大而增大，随其他商品系数增大而减小。外部选项的份额随所有商品系数增大而减小。增加商品使单纯形方程中的 `τ` 增大，原有份额减小。因此在最多五个商品时，外部选项最小份额出现在 `bᵢ = B` 的角点，某商品最小份额出现在该商品取 `−B`、其余取 `B` 的角点。对两类角点独立求根验证下表中的截断值保留原问题的最优解。[验算脚本](verify.py)

| 分布 | 角点最小份额 | `ε = ε_g` | `m₂,g` | 式 (13) 的 `α_g` |
| --- | ---: | ---: | ---: | ---: |
| Logistic | `1.33498e−5` | `1e−5` | `4` | `4e−5` |
| Gumbel | `1.10633e−5` | `1e−5` | `e` | `2.71828e−5` |
| Gaussian | `1.71704e−24` | `1e−24` | `√(2π)` | `2.50663e−24` |

`m₂,g` 是 `V″(q)` 在 `[ε_g, 1−ε_g]` 上的最小值。三个分布的密度众数所对应的份额均落在该区间，所以 `m₂,g = 1/max f`。Gaussian 的 `α_g` 低于实验价格在 `float64` 中的舍入间隔，张贴价格上的扰动因此在数值上舍入为零。这一点影响跨分布比较时对探索效果的解释。

## 复现

使用仓库中的原始生成器与种子 `20261126`。运行程序逐个校验三个特征数组和元数据的 SHA-256。实验种子为 `20261127`，PCG64 的子流按分布、维度、重复编号及随机流类型派生。每个实验目录保留运行配置、日志、逐次累计遗憾、均值、样本标准差和标准误。[合成数据提交](https://github.com/pkuim-tanyx/Dynamic_Pricing_Model/tree/6f60fe47f75dd5e9dbb88979fd4887fcbcaffafa/data_synthesis)

在仓库根目录用 Python 3.12 运行以下命令。

```bash
python -m pip install -r experiments/mdm/requirements.txt
git fetch origin codex/data-synthesis-seed-20261126
git show 6f60fe47f75dd5e9dbb88979fd4887fcbcaffafa:data_synthesis/generate_data.py \
  > /tmp/mdm-generate-data.py
python /tmp/mdm-generate-data.py --seed 20261126 --output-dir /tmp/mdm-data-20261126
OPENBLAS_NUM_THREADS=1 python -m experiments.mdm.verify
for distribution in logistic gumbel gaussian; do
  output="/tmp/mdm-results/$distribution"
  OPENBLAS_NUM_THREADS=1 python -m experiments.mdm.run "$distribution" \
    --data-dir /tmp/mdm-data-20261126 --output-dir "$output" --workers 2
  python -m experiments.mdm.plot_results "$distribution" "$output/regret_summary.csv"
done
```

总图中，面板 1 使用对数横轴和线性纵轴，面板 2 使用双对数坐标。两个面板使用相同的 21 个观测点，各维度的颜色、线型和点型沿用 MNL 与 MMM 实验。每种分布的参考线 `C√T` 在 `T = 10,000` 处经过三个维度累计遗憾均值的算术平均，图例将 `C` 保留两位小数。[绘图脚本](plot_results.py) · [MMM 实验](https://github.com/pkuim-tanyx/Dynamic_Pricing_Model/tree/c60f3028dad83a766bfd3742a0412f87d73d0cca/experiments/mmm)

## 结果

| 分布 | 维度 | `T = 10,000` 平均累计遗憾 | `T = 1,000,000` 平均累计遗憾 | 终点标准误 |
| --- | ---: | ---: | ---: | ---: |
| Logistic | 2 | 26.1985 | 51.8310 | 1.6773 |
| Logistic | 10 | 36.4191 | 70.4086 | 2.0157 |
| Logistic | 50 | 34.6026 | 72.3320 | 1.8800 |
| Gumbel | 2 | 25.2801 | 46.4290 | 1.2948 |
| Gumbel | 10 | 37.9578 | 70.3829 | 1.9516 |
| Gumbel | 50 | 34.2924 | 76.0856 | 1.8353 |
| Gaussian | 2 | 22.1289 | 39.3545 | 0.8635 |
| Gaussian | 10 | 37.9647 | 67.5689 | 1.5166 |
| Gaussian | 50 | 36.0559 | 77.3859 | 1.3168 |

完整实验共运行 180 条轨迹，记录 3,780 条逐次累计遗憾。两线程用时分别为 Logistic 295.6 秒、Gumbel 289.2 秒、Gaussian 306.6 秒。
独立 SciPy 验算覆盖三种分布的最优价格、选择概率、Fenchel–Young 导数、参数投影和各维度的短轨迹。短轨迹累计遗憾最大绝对差为 `2.73e−13`。全部汇总统计均由逐次记录独立重算并校对。[验算日志](results/verify.log)

- **Logistic**（`C = 0.32`）。总图 [PNG](results/logistic/mdm_logistic_regret_two_panel.png) · [EPS](results/logistic/mdm_logistic_regret_two_panel.eps) ｜ 面板 1 [PNG](results/logistic/mdm_logistic_regret_panel1.png) · [EPS](results/logistic/mdm_logistic_regret_panel1.eps) ｜ 面板 2 [PNG](results/logistic/mdm_logistic_regret_panel2.png) · [EPS](results/logistic/mdm_logistic_regret_panel2.eps) ｜ [逐次遗憾](results/logistic/regret_runs.csv) · [汇总统计](results/logistic/regret_summary.csv) · [运行配置](results/logistic/config.json) · [运行日志](results/logistic/run.log)
- **Gumbel**（`C = 0.33`）。总图 [PNG](results/gumbel/mdm_gumbel_regret_two_panel.png) · [EPS](results/gumbel/mdm_gumbel_regret_two_panel.eps) ｜ 面板 1 [PNG](results/gumbel/mdm_gumbel_regret_panel1.png) · [EPS](results/gumbel/mdm_gumbel_regret_panel1.eps) ｜ 面板 2 [PNG](results/gumbel/mdm_gumbel_regret_panel2.png) · [EPS](results/gumbel/mdm_gumbel_regret_panel2.eps) ｜ [逐次遗憾](results/gumbel/regret_runs.csv) · [汇总统计](results/gumbel/regret_summary.csv) · [运行配置](results/gumbel/config.json) · [运行日志](results/gumbel/run.log)
- **Gaussian**（`C = 0.32`）。总图 [PNG](results/gaussian/mdm_gaussian_regret_two_panel.png) · [EPS](results/gaussian/mdm_gaussian_regret_two_panel.eps) ｜ 面板 1 [PNG](results/gaussian/mdm_gaussian_regret_panel1.png) · [EPS](results/gaussian/mdm_gaussian_regret_panel1.eps) ｜ 面板 2 [PNG](results/gaussian/mdm_gaussian_regret_panel2.png) · [EPS](results/gaussian/mdm_gaussian_regret_panel2.eps) ｜ [逐次遗憾](results/gaussian/regret_runs.csv) · [汇总统计](results/gaussian/regret_summary.csv) · [运行配置](results/gaussian/config.json) · [运行日志](results/gaussian/run.log)
