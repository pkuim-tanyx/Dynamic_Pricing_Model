# 合成实验数据

每组数据包含 1,000,000 步，每步 10 个商品。三个 `float32` 数组的轴依次为时间步、商品和特征维度。每个特征向量由独立的标准正态向量除以其二范数得到。各组的 θ⋆ 在半径为 5 的欧氏球内按体积均匀采样，β⋆ 从 [1, 2] 均匀采样。

`metadata.json` 保存实际采样的参数、实验配置、根种子 `20261126` 和各随机流的派生键。原始数据用 NumPy 2.3.5 生成。使用相同版本，从仓库根目录运行以下命令，在独立目录中复现数据。

```sh
python data_synthesis/generate_data.py --seed 20261126 --output-dir /tmp/dynamic-pricing-data-20261126
```

## d=2 非正态特征

`non_gaussian_d2/` 包含指数、对抗和均匀三个特征数组。它们共用正态组 `groups["2"]` 的真实参数。该目录下的 `metadata.json` 记录各组文件名、生成规则、随机流和共同配置。使用 NumPy 2.3.5，从仓库根目录运行下列命令可在新目录中复现三组数据及合并的元数据。

```sh
python -B data_synthesis/generate_non_gaussian_d2_data.py --output-dir /tmp/dynamic-pricing-non-gaussian-d2
```

所有特征数组均通过 Git LFS 保存。如果检出后只有 LFS 指针，在仓库根目录运行 `git lfs pull`。可用 `numpy.load(path, mmap_mode="r")` 分批读取数组。
