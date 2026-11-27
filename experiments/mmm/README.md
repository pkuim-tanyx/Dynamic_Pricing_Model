# MMM 数值实验

对商品和外部选项统一取 `σ = 1`，在 `d = 2, 10, 50` 下各运行 20 条一百万步的轨迹。每步从 10 个商品的 252 个五商品子集中均匀抽取一个。对每条轨迹，在第 `10,000 + 49,500j` 步记录累计遗憾，`j = 0, …, 20`。Algorithm 1 的更新与探索日程只依赖当前步数，因此每个检查点的轨迹前缀与用同一随机流单独运行至该步完全一致。同一维度内的不同重复使用独立的抽样、价格扰动和顾客选择随机流。[实验需求](../../requirement.md)

## 定价和更新

使用固定的合成特征和真参数，参数空间为 `‖θ‖₂ ≤ 5`、`1 ≤ β ≤ 2`。合成数据未指定单位成本，沿用 MNL 实验的零成本设定。令 `bᵢ = xᵢᵀθ`、`s = ∑ᵢ qᵢ = 1 − q₀`，并令 `A(z) = V′(z) + zV″(z)`。MMM 的对称性将贪婪定价问题的最优性条件化为 `A(qᵢ) = bᵢ − A(s)`。以 `A(s)` 为标量求根，恢复每个商品的最优价格。以真参数在同一商品集上求价格基准，并累加真参数下最优期望收益与实际张贴价期望收益之差。[论文](../../main_v2.5.tex)

取 `ε = ε_g = 0.0005`。因为 `A` 递增且至少一个商品有 `qᵢ ≥ s/5`，在 `|bᵢ| ≤ 5` 下有 `A(s/5) + A(s) ≤ 5`。由 `A(0.17) + A(0.85) > 5.57` 可得 `s < 0.85`，从而 `q₀ > 0.15`，且 `A(qᵢ) ≥ −5 − A(s) > A(0.0005)`。因此截断保留原问题的最优解。这些严格不等式也容纳了特征以 float32 保存产生的舍入误差。区间 `[ε_g, 1 − ε_g]` 内的最小曲率在 `q = 1/2` 处取得，`m₂,g = 2`，代入式 (13) 得 `α_g = 0.001`。

从 `θ₁ = 0`、`β₁ = 1`、`H₀ = I` 出发，按每个商品独立的 Rademacher 扰动张贴价格。用实际张贴价计算 Fenchel–Young 梯度和 Hessian，累加 Hessian 后按 `μ = 0.1` 更新，再在累积 Hessian 度量下投影。[实验实现](kernel.py)

## 复现与验算

数据种子为 `20261126`。实验种子为 `20261127`，PCG64 的子流以维度、重复编号和随机流类型索引。运行脚本校验三份特征数组以及 `metadata.json` 的 SHA-256。相同的合成数据和测量设置用于此前的 MNL 实验。[合成数据提交](https://github.com/pkuim-tanyx/Dynamic_Pricing_Model/tree/6f60fe47f75dd5e9dbb88979fd4887fcbcaffafa/data_synthesis) · [MNL 实验提交](https://github.com/pkuim-tanyx/Dynamic_Pricing_Model/tree/c8bb30d780dcb24af91fdd844b383c64eec55e3b/mnl_experiment)

在仓库根目录使用 Python 3.12。生成器及实验命令均要求对应的输出目录尚不存在。

```bash
python -m pip install -r experiments/mmm/requirements.txt
git fetch origin codex/data-synthesis-seed-20261126
git show 6f60fe47f75dd5e9dbb88979fd4887fcbcaffafa:data_synthesis/generate_data.py \
  > /tmp/mmm-generate-data.py
python /tmp/mmm-generate-data.py --seed 20261126 --output-dir /tmp/mmm-data-20261126
OPENBLAS_NUM_THREADS=1 python -m experiments.mmm.verify
OPENBLAS_NUM_THREADS=1 python -m experiments.mmm.run \
  --data-dir /tmp/mmm-data-20261126 --output-dir /tmp/mmm-results --workers 2
python -m experiments.mmm.plot_results /tmp/mmm-results/regret_summary.csv
```

可用 `--smoke` 在每个维度运行两条 512 步的测试轨迹。独立 SciPy 验算覆盖选择份额、截断单纯形定价、Fenchel–Young 梯度与 Hessian、Hessian 度量投影，以及各维度 64 步轨迹的累计遗憾与参数估计。[验算脚本](verify.py)

## 结果

| 维度 `d` | `T = 10,000` 平均累计遗憾 | `T = 1,000,000` 平均累计遗憾 | 终点标准误 |
| ---: | ---: | ---: | ---: |
| 2 | 25.9681 | 53.4625 | 1.1963 |
| 10 | 47.7203 | 93.3953 | 1.1475 |
| 50 | 57.0587 | 136.7509 | 0.9069 |

完整实验用时 434.3 秒，共完成 60 条轨迹和 1,260 条检查点记录。用逐次记录重算了全部 63 条均值、样本标准差和标准误。独立的 64 步验算中，各维度在检查点的累计遗憾最大绝对差为 `4.17e−14`，参数估计最大分量绝对差为 `3.95e−14`。[运行日志](results/run.log) · [验算日志](results/verify.log)

两个面板使用相同的观测点。面板 1 采用对数横轴和线性纵轴，面板 2 采用双对数坐标。沿用 MNL 实验的参考线标定方式，令 `C√T` 在 `T = 10,000` 处经过三个维度累计遗憾均值的算术平均，得到 `C = 0.435823396493`，图例显示 `C = 0.44`。

- 双面板总图 [PNG](results/mmm_regret_two_panel.png) · [EPS](results/mmm_regret_two_panel.eps)
- 面板 1 [PNG](results/mmm_regret_panel1.png) · [EPS](results/mmm_regret_panel1.eps)
- 面板 2 [PNG](results/mmm_regret_panel2.png) · [EPS](results/mmm_regret_panel2.eps)
- [逐次遗憾](results/regret_runs.csv) · [汇总统计](results/regret_summary.csv) · [运行配置](results/config.json)
