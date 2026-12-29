# CIFAR Optimizer Lab

在相同的 CIFAR ResNet 上比较手写 SGD、AdamW 与 Muon-AdamW 的准确率、训练吞吐和峰值显存。模型和自动微分使用 PyTorch，三种优化器的状态和更新公式都在 [cifar_muon_compare.py](cifar_muon_compare.py) 中实现。

[评估协议](#评估协议) · [服务器训练](#服务器训练) · [结果文件](#结果文件) · [离线回归测试](test_cifar_muon_compare.py)

## V100 三种子实测

每组实验训练 12 轮，固定批大小为 256，使用 32 通道起始宽度、每阶段一个残差块的模型。以下是 seed 42、43、44 的测试准确率均值和样本标准差，吞吐为各次训练吞吐的算术平均值。

| 数据集 | 优化器 | 测试准确率（%） | 训练吞吐（张/秒） |
| --- | --- | ---: | ---: |
| CIFAR-10 | SGD | 82.75 ± 0.36 | 13,328 |
| CIFAR-10 | AdamW | 83.99 ± 0.35 | 12,907 |
| CIFAR-10 | Muon-AdamW | **87.64 ± 0.26** | 10,214 |
| CIFAR-100 | SGD | 47.27 ± 0.10 | 11,917 |
| CIFAR-100 | AdamW | 50.14 ± 1.30 | 11,916 |
| CIFAR-100 | Muon-AdamW | **61.57 ± 0.56** | 9,776 |

在这组固定预算下，Muon-AdamW 在两个数据集的每个 seed 上都取得了最高测试准确率。相较 AdamW，它在 CIFAR-10 和 CIFAR-100 上分别高 **3.65** 和 **11.43** 个百分点，训练吞吐分别低约 **20.9%** 和 **18.0%**。这比较的是相同训练轮数下的效果，按相同训练时间比较可能得到不同结果。

18 组实验共 216 轮，均未跳过批次。每组都按验证集选出一个模型，再评估 10,000 张官方测试图像。服务器已验证全部 36 份最佳和末轮权重可加载并执行前向推理。仓库仅收录配置、图表和数值记录。

![两种数据集的逐轮验证准确率和各 seed 测试分数](benchmarks/v100/comparison.png)

[逐轮数据](benchmarks/v100/metrics.csv) · [各次实验结果](benchmarks/v100/summary.csv) · [均值与标准差](benchmarks/v100/summary_mean_std.csv) · [运行配置](benchmarks/v100/configs) · [绘图脚本](benchmarks/plot.py)

**解读限制**　实验固定优化器运行顺序，且只预热完整训练批次。首轮尾批和验证推理可能触发 cuDNN 算法选择，使每个进程中最先运行的 SGD 显存峰值偏高。例如 CIFAR-10 的 SGD 在两个独立进程的首组实验中均达到 1,534 MiB，同进程后续 seed 为 460 MiB。本次数据不支持对显存优势下结论。训练吞吐也受同机负载影响。

### 复现实测配置

服务器使用 Tesla V100-PCIE-32GB、Python 3.10.16、PyTorch 2.6.0+cu124、torchvision 0.21.0+cu124。全部使用 FP32，开启 cuDNN 自动调优。下列命令合并了分批运行的 18 组配置。原始进程划分保存在运行配置目录中，重新运行可能出现数值和耗时差异。

```bash
python -u cifar_muon_compare.py --device cuda --datasets cifar10 cifar100 \
  --optimizers sgd adamw muon_adamw --seeds 42 43 44 --epochs 12 \
  --batch-size 256 --width 32 --blocks 1 1 1 1 --num-workers 4 \
  --aug basic --cosine-lr --grad-clip 1 --fail-on-nan \
  --data-dir ./data --output-dir runs/v100 --no-plot
python benchmarks/plot.py runs/v100/metrics.csv --output runs/v100/comparison.png
```

## 评估协议

- 默认将 CIFAR-10 或 CIFAR-100 的 50,000 张官方训练图像随机划为 45,000 张训练图像和 5,000 张验证图像。用 `--val-fraction` 调整比例。验证和测试只做张量转换和归一化。
- 同一 seed 的优化器使用相同的模型初始化、划分和批次顺序。独立的随机数生成器控制数据划分与采样。CUDA 预热在模型副本上使用合成输入，预热结束后重设随机种子。
- 每轮记录验证准确率，选择最高分对应的权重，并列时取最早一轮。每个 seed、数据集、优化器的组合只在选定模型上评估一次官方测试集，默认覆盖全部 10,000 张图像。
- 损失按样本数加权，尾批与其他批次使用相同的样本权重。标签平滑只用于训练。启用余弦调度时，最后一个训练轮次仍然有正学习率，避免单轮实验不更新权重。
- 不同 seed 同时改变初始化、数据划分和数据顺序。多 seed 汇总使用样本标准差。单 seed 的标准差字段填 0，不反映模型的稳定性。

| 优化器 | 默认初始学习率 | 参数更新 |
| --- | ---: | --- |
| SGD | 0.05 | 动量 0.9，权重衰减加入梯度 |
| AdamW | 0.001 | 一阶与二阶动量偏差修正，解耦权重衰减 |
| Muon-AdamW | 0.01 / 0.001 | 卷积核展平后与线性权重采用 Muon，偏置和 BatchNorm 参数采用 AdamW |

Muon 对动量矩阵做 5 次 Newton–Schulz 迭代，按输入维度的平方根缩放更新。默认学习率沿用该项目的设置。结果反映这一组超参数下的表现，不能推出各优化器充分调参后的排名。

## 安装与检查

在服务器已有的 CUDA 环境中使用相匹配的 PyTorch 和 torchvision。新环境可用下列命令安装依赖。无绘图需求时可省略 matplotlib 并传入 `--no-plot`。

```bash
python -m pip install torch torchvision numpy matplotlib
python -m unittest -v
```

单元测试无需联网，覆盖更新公式、余弦调度、数据划分、样本加权和模型选择。若要验证 CUDA 训练、检查点及 CSV 写入流程，可用下列小规模命令。假数据准确率不具有实验意义。

```bash
python -u cifar_muon_compare.py --device cuda --fake-data \
  --datasets cifar10 cifar100 --optimizers sgd adamw muon_adamw \
  --epochs 1 --batch-size 8 --width 16 --blocks 1 1 1 1 \
  --num-workers 0 --limit-train-batches 2 --limit-val-batches 1 \
  --limit-test-batches 1 --cosine-lr --fail-on-nan --output-dir runs/smoke
```

## 服务器训练

下列配置对每个数据集、每个优化器训练 5 轮。模型在 CIFAR-10 和 CIFAR-100 上分别有 1,228,970 和 1,252,100 个可训练参数。每轮 176 个训练批次，合计 5,280 次更新。首次运行时 torchvision 会将缺少的数据集下载至 `./data`。已有数据可通过 `--data-dir` 指向包含 `cifar-10-batches-py` 或 `cifar-100-python` 的目录。

```bash
python -u cifar_muon_compare.py --device cuda \
  --datasets cifar10 cifar100 --optimizers sgd adamw muon_adamw \
  --seed 42 --epochs 5 --batch-size 256 --width 32 --blocks 1 1 1 1 \
  --num-workers 4 --aug basic --amp --channels-last --cosine-lr \
  --grad-clip 1 --fail-on-nan --data-dir ./data --output-dir runs/server
```

需要复核跨 seed 的差异时，按计算预算扩大训练规模。以下配置每组约 1,750 万参数，增加显存占用和训练时间。

```bash
python -u cifar_muon_compare.py --device cuda \
  --datasets cifar10 cifar100 --optimizers sgd adamw muon_adamw \
  --seeds 42 123 2026 --epochs 20 --batch-size 64 --width 64 --blocks 3 3 3 3 \
  --num-workers 4 --aug strong --amp --channels-last --cosine-lr \
  --warmup-epochs 2 --grad-clip 1 --fail-on-nan --output-dir runs/three_seeds
```

- `--aug basic` 启用带填充的随机裁剪和水平翻转。`strong` 再增加 AutoAugment 和随机擦除。`simple` 只做预处理，`auto` 在真实数据上使用强增强。
- `--amp` 启用 CUDA bfloat16 自动混合精度，设备不支持时移除此参数。`--channels-last` 为卷积使用 channels-last 内存布局。实际吞吐请比较同硬件、同批大小下的记录。
- `--deterministic` 要求 PyTorch 使用确定性算法，并关闭 cuDNN 自动调优。缺少确定性实现时会报错。跨设备和库版本仍可能出现数值差异。
- 显存不足时先减小批大小，并对所有优化器保持一致。数据加载进程数受 CPU 和共享内存限制，可以降至 0。使用 `--limit-*-batches` 进行短跑时务必注明评估样本数。

### 预热训练和验证的不同批次大小

另用 CIFAR-10、seed 42 做了 [单轮检查](benchmarks/warmup/summary.csv)，开启下述预热后，首个优化器 SGD 的峰值为 456.54 MiB，AdamW 为 460.23 MiB，Muon-AdamW 为 455.43 MiB。首个优化器未再出现约 1,534 MiB 的峰值。此检查仅用于验证预热流程，[运行配置](benchmarks/warmup/config.json) 单独保存，不计入上方 12 轮实验的平均值。

要减少首次遇到新批次大小时的 cuDNN 调优开销，可在 CUDA 命令中追加 `--warmup-all-shapes`。上面的 V100 实测沿用默认设置，只预热一个完整训练批次。该选项默认关闭，便于复现实测协议。

以批大小 256、45,000 张训练图像和 5,000 张验证图像为例，开启后会在模型副本上预热训练批次 256 和 200，再用推理模式预热验证批次 256 和 136。每次都生成独立的合成输入和标签，整个过程不迭代任何数据加载器。预热结束后重置随机种子和显存峰值，再开始计时。

- `--cuda-warmup-batches N` 控制每种批次大小的预热次数，默认为 1，设为 0 可关闭所有预热。
- 分割样本数能被批大小整除时只预热完整批次。样本数小于一个完整批次时只预热实际大小。训练和验证分别遵循各自的限批参数，不预热被跳过的尾批。
- 最终测试不计入每轮耗时或峰值显存，因此不预热测试批次。对比实验应统一预热设置，并记录 GPU 负载和执行顺序。

## 结果文件

默认目录为 `runs/compare`。每完成一组实验即重写该次运行的累计 CSV。独立命令请用不同的 `--output-dir`，避免覆盖结果。

| 文件 | 用途 |
| --- | --- |
| `config.json` | 参数、设备、运行环境版本和模型参数量 |
| `metrics.csv` | 每轮训练及验证指标、样本数、学习率和耗时。仅被选中的轮次填写测试指标 |
| `summary.csv` | 每组的选中轮次、验证和测试准确率、测试样本数、训练吞吐、峰值显存和跳过的批次数 |
| `summary_mean_std.csv` | 各数据集与优化器的跨 seed 均值和标准差 |
| `*_optimizer_comparison_detailed.png` | 训练与验证曲线、耗时、显存及所选模型的测试准确率 |
| `*_best.pt`、`*_last.pt` | 验证最佳权重及末轮权重。仅保存模型及元信息，不含优化器状态。传入 `--no-save-model` 时只在内存中保留最佳权重 |

训练吞吐为有效训练样本总数除以训练阶段耗时，含数据加载。每轮耗时包含训练和验证。总耗时统计到最后一次验证结束，包含之前的最佳权重保存时间，不含 CUDA 预热与最终测试。峰值显存使用 PyTorch 的 CUDA 已分配内存峰值，以 MiB 计。正式对比时应先核对 `skipped_batches` 是否为 0。

旧版 [outputs](outputs) 保存的是早期流程的样例，未使用本版验证集选模协议。新版的 `test_acc` 表示按验证准确率选择的模型在测试集上的结果，不能直接等同于旧版遍历多轮得到的最高测试准确率。
