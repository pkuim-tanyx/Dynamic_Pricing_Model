# MNL 数值实验

按实验需求，在每个维度 $d\in\{2,10,50\}$ 上运行 20 条各含 1,000,000 步的轨迹。在第 $10{,}000+49{,}500j$ 步记录累计遗憾，$j=0,\ldots,20$。Algorithm 1 的更新和探索日程只依赖当前步数，因此各观测点共用这 20 条轨迹的前缀，等价于用同一随机流在各观测点终止运行。各维度的特征和真参数来自固定的合成数据。每次重复在每步从 10 个商品的 252 个五商品子集中均匀抽取一个，并用独立随机流生成探索符号和顾客选择。数据种子为 `20261126`，实验种子为 `20261127`。[实验需求](../requirement.md)

## 算法和评价

合成数据未提供单位成本，实验取成本为零，并使用论文收益定义。令 $A=\sum_{i\in S_t}\exp(x_{t,i}^\top\theta)$，MNL 下最优价格是各商品共有的 $p=(1+W_0(A/e))/\beta$。其最优期望收益是 $W_0(A/e)/\beta$。用该公式求 Algorithm 1 的贪婪价格及同一商品集上的真实参数最优价格。实际张贴价使用逐商品独立 Rademacher 扰动，记每步遗憾为真实参数下最优期望收益减实际张贴价的期望收益。[论文](../main_v2.5.tex)

令 $z_{\max}=1+W_0(5e^4)$。最优外部选项的份额至少为 $1/z_{\max}$，每个商品的份额至少为 $\exp(-5-z_{\max})/z_{\max}$，所以可取 $\varepsilon=\varepsilon_g=7.32685440255835\times10^{-6}$。这一截断保留了 MNL 的精确最优价格。把 $m_{2,g}=1/(1-\varepsilon_g)$ 和 $\overline\beta=2$ 代入式 (13)，得到 $\alpha_g=7.326908085747116\times10^{-6}$。从 $\theta_1=0,\ \beta_1=1,\ H_0=I$ 出发，按实际张贴价累计 Fenchel–Young 损失的 Hessian，取 $\mu=0.1$ 作在线 Newton 更新，并在该 Hessian 度量下投影到 $\|\theta\|_2\le5,\ 1\le\beta\le2$。[论文](../main_v2.5.tex)

按更新后的第六条，面板 1 使用对数横轴和线性纵轴，面板 2 使用双对数坐标。两个面板使用相同的遗憾数据和维度样式。面板 2 的参考线 $C\sqrt T$ 在 $T=10{,}000$ 处经过三个维度的累计遗憾均值的算术平均，得到 $C\approx 0.360815$，图例显示为 $C=0.36$。[实验需求](../requirement.md)

## 复现

在仓库根目录使用 Python 3.12。原始数组留在合成数据分支，其生成脚本能按原种子重建同一份数据。[合成数据提交](https://github.com/pkuim-tanyx/Dynamic_Pricing_Model/tree/6f60fe47f75dd5e9dbb88979fd4887fcbcaffafa/data_synthesis)

```bash
set -o pipefail
python -m pip install -r mnl_experiment/requirements.txt
git fetch origin codex/data-synthesis-seed-20261126
git show 6f60fe47f75dd5e9dbb88979fd4887fcbcaffafa:data_synthesis/generate_data.py > /tmp/mnl-generate-data.py
OPENBLAS_NUM_THREADS=1 python /tmp/mnl-generate-data.py \
  --seed 20261126 --output-dir /tmp/mnl-seed-data-20261126
OPENBLAS_NUM_THREADS=1 python -m mnl_experiment.verify
OPENBLAS_NUM_THREADS=1 python -m mnl_experiment.run \
  --data-dir /tmp/mnl-seed-data-20261126 --output-dir /tmp/mnl-results \
  --workers 2 2>&1 | tee /tmp/mnl-run.log
cp /tmp/mnl-run.log /tmp/mnl-results/run.log
```

运行前确认输出目录尚不存在。可追加 `--smoke`，每个维度运行 2 条 512 步的轨迹。正式运行使用的特征文件与数据提交中的 Git LFS 指针逐一核对了 SHA-256，`metadata.json` 与数据提交逐字节一致。

使用已保存的汇总数据导出双面板总图和两张分图，每幅图均保存为 PNG 和矢量 EPS。

```bash
python -m mnl_experiment.plot_combined mnl_experiment/results/regret_summary.csv
```

| 文件 | SHA-256 |
| --- | --- |
| `x_d2.npy` | `13aedf02d218341000876fba66db1607b65c31505402127fad7041028e10d61d` |
| `x_d10.npy` | `99969a39fc990efc118f240133da01ec44e9e57552e5ad8f45526fba48796df6` |
| `x_d50.npy` | `171f01c6dc45a3c41f44bb381c4ed4dcced861370db9a04535980c345a424f15` |

## 结果

| 维度 $d$ | $T=10{,}000$ 平均累计遗憾 | $T=1{,}000{,}000$ 平均累计遗憾 | 终点标准误 |
| ---: | ---: | ---: | ---: |
| 2 | 25.8288 | 47.5727 | 1.4455 |
| 10 | 41.8390 | 76.9518 | 1.0870 |
| 50 | 40.5768 | 89.5600 | 1.1990 |

验算将定价与截断单纯形数值优化对照，并用有限差分检查梯度和 Hessian。对每个维度取一条 64 步的测试轨迹，与独立的 SciPy 求解逐步对照，累计遗憾最大绝对差为 $1.0\times10^{-7}$，参数估计最大绝对差为 $6.6\times10^{-7}$。[验算脚本](verify.py)

- 双面板总图 [PNG](results/mnl_regret_two_panel.png) · [EPS](results/mnl_regret_two_panel.eps)
- 面板 1 [PNG](results/mnl_regret_panel1.png) · [EPS](results/mnl_regret_panel1.eps)
- 面板 2 [PNG](results/mnl_regret_panel2.png) · [EPS](results/mnl_regret_panel2.eps)
- 此前交付的三面板图 [PNG](results/mnl_regret.png) · [PDF](results/mnl_regret.pdf)，单面板图 [PNG](results/mnl_regret_combined.png) · [EPS](results/mnl_regret_combined.eps)
- [`regret_runs.csv`](results/regret_runs.csv) 保存 1,260 条逐次累计遗憾记录。
- [`regret_summary.csv`](results/regret_summary.csv) 保存 63 条汇总记录，包括均值、样本标准差、标准误和参考曲线值。
- [`config.json`](results/config.json) 和 [`run.log`](results/run.log) 保存完整运行配置和日志。
