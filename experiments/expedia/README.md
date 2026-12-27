# Expedia 站点 5 单晚动态定价实验

实验以分支 `codex/expedia-cleaned-train-test-v2` 的提交 `596e351f8ee72836b8e34fccd9ae15a16c76d1bb` 为输入，按用户提供的《Expedia 站点 5 单晚住宿的多商品动态定价半合成实验方案》校准需求模型并模拟在线定价。[源数据与论文](https://github.com/pkuim-tanyx/Dynamic_Pricing_Model/tree/596e351f8ee72836b8e34fccd9ae15a16c76d1bb)

正式结果覆盖 20 条各 100,000 期的独立轨迹。[实验报告](results/README.md) · [遗憾汇总](results/regret_summary.csv) · [两幅遗憾图及完整归档](results)

## 运行

在包含该版本 CSV 的仓库根目录执行以下命令。`RESULTS` 可指向仓库外的目录。正式运行逐轨迹保存状态，可在相同源码和依赖环境中用同一命令续跑。更改源码、依赖、源数据或预处理设定时使用新的结果目录。

```bash
python -m venv .venv-expedia
.venv-expedia/bin/python -m pip install -r experiments/expedia/requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
RESULTS=/path/to/expedia-pricing-results
.venv-expedia/bin/python -m experiments.expedia.calibrate --source expedia-personalized-sort/chronological --output "$RESULTS" --jobs 2
.venv-expedia/bin/python -m experiments.expedia.verify --output "$RESULTS" --market-dir "$RESULTS"
.venv-expedia/bin/python -m experiments.expedia.simulate --results-dir "$RESULTS" --stage pilot --workers 2
.venv-expedia/bin/python -m experiments.expedia.simulate --results-dir "$RESULTS" --stage formal --workers 2
.venv-expedia/bin/python -m experiments.expedia.summarize --results-dir "$RESULTS"
```

## 实施口径

- `data.py` 以完整搜索为单位筛选数据并记录来源、时间覆盖、价格分布、缺失率、去重和重复统计。`train.csv` 提供预订标签。`test.csv` 用于覆盖审计和冻结模型的无标签预测诊断。两份文件的搜索键互斥，时间范围重叠。
- `calibrate.py` 在固定的五折完整搜索划分上比较四个离线正则强度。每次拟合由三个规定初值出发，在收敛解中选取最低 Brier 分数。内层优化正则 Fenchel–Young 损失，外层用隐式梯度优化单纯形上的基函数权重。正则选定后在全部合格训练搜索上重估。在找不到旧样条系数时，`demand.py` 用给定种子和节点重建基函数并核验每个区间的曲率。拟合与在线仿真都使用该同一组基函数。
- `simulate.py` 保留论文 Algorithm 1 的 Fenchel–Young 梯度与 Hessian、累积 Hessian 度量投影、以及对各商品独立抽取对称价格扰动。价格区间、探索幅度日程和试跑选步长采用附件第 4–5 节。每期在 `[δ, 1−δ]` 内联合求探索中心，先知在 `[0,1]` 内联合求价。概率空间一阶条件化为标量方程。`demand.py` 记录全局求解成立的充分条件及数值残差。
- 每期从训练样本的消费者特征联合分布抽取一次，并独立、等概率、无放回抽取酒店。在线估计器每期更新只获得一次模拟选择。先知计分使用同一市场中的真实概率。正式轨迹的随机种子与短试跑互斥，四个随机流及 Hessian 状态保存在各轨迹记录中。
- `summarize.py` 由同一批正式轨迹的时间前缀计算累计遗憾、逐点 95% Monte Carlo 区间、归一化比值和分段双对数斜率。理论稿定理 4.1 的尺度是 `sqrt((d+1)T) log(1+T)`。本实验固定 `d`，以 `sqrt(T) log(1+T)` 作有限期趋势对照。定理的算法条件与附件指定的价格盒和经验步长存在差异。

## 结果文件

- `data_audit.json`、`fold_assignments.csv`、`fold_*/`、`cross_validation.json` 提供数据审计、分折、收敛和验证预测。
- `calibration.json`、`bases.npy`、`basis_verification.json`、`market.npz`、`hotel_catalog.csv`、`consumer_types.csv` 提供最终模型和冻结市场。
- `unlabeled_test_predictions.csv` 提供无标签测试搜索的模拟预订概率。
- `verification.json` 和 `calibration_derivative_check.json` 记录独立求解器、有限差分、抽样和续跑核验。
- `pilot/selection.json`、`online_config.json`、`formal/runs.csv`、`formal/*.json` 提供试跑、参数、独立轨迹和断点状态。
- `regret_summary.csv`、`growth_slopes.json`、`cumulative_regret.{png,eps}`、`scaled_regret.{png,eps}` 提供汇总和两幅图。
