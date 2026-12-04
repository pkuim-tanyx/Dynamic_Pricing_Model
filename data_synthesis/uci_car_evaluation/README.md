# UCI Car Evaluation 定价实验数据

`x_d22.npz` 保存按 UCI 原始行序排列的 1,728 种车辆配置。静态目录在全部 1,000,000 期中共用，每期最多展示 100 个商品。可以直接按商品索引从目录取当期特征。

| NPZ 键 | 内容 |
| --- | --- |
| `x` | `uint8` 矩阵，形状为 `(1728, 22)`。首列为截距，其余列为六项属性的完整独热编码，保留原始 0/1 值 |
| `theta_star` | 22 维 `float64` 模拟偏好参数 |
| `beta_star` | 标量 `5.0`，仿真中预设的价格敏感度 |
| `T`、`K` | 整数标量，分别为实验期数 `1000000` 与展示上限 `100` |
| `feature_names` | 与矩阵列顺序一致的 22 个 Unicode 字符串 |
| `source_csv` | 以 `uint8` 数组保存的 UCI 官方 CSV 原始字节 |

从仓库根目录运行以下 Python 代码即可加载。

```python
import numpy as np

with np.load("data_synthesis/uci_car_evaluation/x_d22.npz", allow_pickle=False) as data:
    x = data["x"]
    theta_star = data["theta_star"]
    beta_star = data["beta_star"].item()
    T, K = data["T"].item(), data["K"].item()
```

偏好校准参考 Agrawal 等人第 7.3 节。`acc`、`good`、`vgood` 为正类，`unacc` 为负类。这里对两类使用完整 Bernoulli 负对数似然之和，并加上未平方的二范数惩罚 `||theta||₂`。22 维由 21 个类别指示列与一个截距列构成，截距也纳入惩罚。 [Agrawal 等人，Operations Research](https://doi.org/10.1287/opre.2018.1832)

原始特征每行的二范数为 `√7`，`||theta_star||₂` 约为 18.29。接入定价实验时，应按此数据的尺度设定特征和参数约束。若需单位范数特征，可将特征除以 `√7` 并将偏好参数乘以 `√7`，保持系统效用中的内积一致。

## 复现

使用 NumPy 和 SciPy，从仓库根目录提取 CSV 并在独立目录重建数据。[metadata.json](metadata.json) 记录 `T`、`N`、`d`、`K`、来源、CSV 校验和及拟合配置。

```sh
repro_dir=$(mktemp -d /tmp/uci-car-repro.XXXXXX)
python - "$repro_dir/data.csv" <<'PY'
from pathlib import Path
import sys

import numpy as np

with np.load("data_synthesis/uci_car_evaluation/x_d22.npz", allow_pickle=False) as data:
    Path(sys.argv[1]).write_bytes(data["source_csv"].tobytes())
PY
python -B data_synthesis/generate_uci_car_evaluation.py \
    --input "$repro_dir/data.csv" --output-dir "$repro_dir/rebuilt"
```

原始数据由 Marko Bohanec 提供，经 UCI Machine Learning Repository 发布，许可为 CC BY 4.0。派生矩阵对类别属性作独热编码并增加了截距。 [Car Evaluation 数据集](https://doi.org/10.24432/C5JP48) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
