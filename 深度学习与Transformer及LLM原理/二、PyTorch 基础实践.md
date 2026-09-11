# 二、PyTorch 基础实践

[返回学习列表](学习列表.md#learning-list-pytorch-basics)

目标：仅使用 PyTorch 基础接口，独立完成以下链路。

```text
Tensor -> Dataset/DataLoader -> nn.Module -> forward
       -> loss -> backward -> optimizer.step
       -> validation -> save/load -> inference
```

统一形状记号：

```text
B: batch size       D: 输入特征维度
H: 隐藏层维度       C: 类别数

x:      [B, D]
logits: [B, C]
target: [B]
```

## 知识点导航

- [1. 张量操作与设备迁移](#pt-1-tensor-ops-device)
- [2. nn.Module、Dataset 和 DataLoader](#pt-2-module-dataset-dataloader)
- [3. 训练循环、验证循环和指标统计](#pt-3-training-validation-metrics)
- [4. train、eval 与梯度开关](#pt-4-train-eval-no-grad)
- [5. 保存、加载与推理](#pt-5-save-load-inference)
- [6. Hook、激活值与梯度](#pt-6-hooks-activations-gradients)
- [7. 随机种子与可复现性](#pt-7-reproducibility)
- [8. 完整实践任务](#pt-8-practice)

---

<a id="pt-1-tensor-ops-device"></a>

## 1. 张量创建、索引、广播、矩阵乘法和设备迁移

### 1.1 创建张量

```python
import torch

a = torch.tensor([[1, 2], [3, 4]], dtype=torch.float32)
zeros = torch.zeros(2, 3)
ones = torch.ones(2, 3)
uniform = torch.rand(2, 3)       # U[0, 1)
normal = torch.randn(2, 3)       # N(0, 1)
integers = torch.randint(0, 10, (2, 3))
sequence = torch.arange(0, 10, 2)
points = torch.linspace(0, 1, 5)
same_shape = torch.zeros_like(normal)

print(a.shape)          # torch.Size([2, 2])
print(a.dtype)          # torch.float32
print(a.device)         # cpu 或 cuda:0
print(a.requires_grad)
```

类型转换和复制：

```python
x = torch.tensor([1, 2, 3]).float()
x = x.to(dtype=torch.float64)

y = x.clone()           # 复制数据，保留计算图关系
z = x.detach().clone()  # 复制数据，并与原计算图断开
```

不要用 `torch.tensor(x)` 复制已有张量。

### 1.2 索引与切片

```python
x = torch.arange(12).reshape(3, 4)
# tensor([[ 0,  1,  2,  3],
#         [ 4,  5,  6,  7],
#         [ 8,  9, 10, 11]])

x[1, 2]          # 标量 tensor(6)
x[0]             # 第 0 行，shape [4]
x[:, 1]          # 第 1 列，shape [3]
x[:2, 1:3]       # shape [2, 2]
x[-1]            # 最后一行

mask = x > 5
selected = x[mask]       # 布尔索引，结果通常被展平

indices = torch.tensor([2, 0])
rows = x[indices]        # shape [2, 4]
```

切片通常与原张量共享存储；需要独立副本时调用 `clone()`：

```python
view = x[:, :2]
copy = x[:, :2].clone()
```

### 1.3 广播

从最后一维向前比较，每对维度必须相等，或其中一个为 `1`，或其中一个维度不存在。

```python
x = torch.randn(32, 128)   # [B, D]
b = torch.randn(128)       # [D]
y = x + b                  # [32, 128]
```

```text
x: [32, 128]
b: [    128]
结果: [32, 128]

[B, T, D] + [D] -> [B, T, D]
[32, 128] + [32] -> 不能广播
```

需要保留被归约的维度时使用 `keepdim=True`：

```python
x = torch.randn(4, 8)
row_mean = x.mean(dim=1, keepdim=True)  # [4, 1]
centered = x - row_mean                 # [4, 8]
```

### 1.4 矩阵乘法

```text
A: [m, k]
B: [k, n]
A @ B: [m, n]
```

```python
A = torch.randn(4, 8)
B = torch.randn(8, 16)
C = A @ B                    # [4, 16]
C2 = torch.matmul(A, B)      # 与上面相同
```

`nn.Linear` 的参数存储形状与手写公式：

```text
x: [B, Din]
W: [Dout, Din]    # nn.Linear.weight
b: [Dout]
y = x @ W.T + b   # [B, Dout]
```

```python
A * A     # 逐元素乘法
A @ B     # 矩阵乘法

A3 = torch.randn(32, 10, 8)
B3 = torch.randn(32, 8, 16)
C3 = torch.bmm(A3, B3)       # [32, 10, 16]
```

### 1.5 CPU 与 GPU 迁移

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = model.to(device)
x = x.to(device)
target = target.to(device)
```

模型参数、输入和标签必须位于算子要求的同一设备。`to()` 通常不是原地操作，必须接住返回值：

```python
x.to(device)       # 错误：返回值被丢弃
x = x.to(device)   # 正确
```

交给 NumPy 或绘图库前：

```python
array = tensor.detach().cpu().numpy()
```

---

<a id="pt-2-module-dataset-dataloader"></a>

## 2. `nn.Module`、`Dataset` 和 `DataLoader`

```text
nn.Module:  定义可训练模型及前向计算
Dataset:    定义“数据集中第 i 个样本是什么”
DataLoader: 负责分批、打乱、并行读取和组装 batch
```

### 2.1 `nn.Module`

“两层 MLP”指两个带参数的 `Linear` 层：

```python
from torch import nn

class TwoLayerMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.activation = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)          # [B, D] -> [B, H]
        x = self.activation(x)   # [B, H]
        return self.fc2(x)       # [B, H] -> [B, C]
```

调用模型时写 `model(x)`，不要直接写 `model.forward(x)`；前者会执行 PyTorch 注册的 Hook 和模块调用逻辑。

```python
model = TwoLayerMLP(input_dim=20, hidden_dim=64, num_classes=3)
x = torch.randn(8, 20)
target = torch.randint(0, 3, (8,))
logits = model(x)
loss = nn.CrossEntropyLoss()(logits, target)
```

`CrossEntropyLoss` 已包含 `LogSoftmax + NLLLoss`，训练前不要手动对 logits 做 Softmax。

```python
for name, parameter in model.named_parameters():
    print(name, tuple(parameter.shape), parameter.requires_grad)
```

只有赋值给 `self.xxx` 的子模块或 `nn.Parameter` 才会自动注册。层列表应使用 `nn.ModuleList` 或 `nn.Sequential`，而不是普通 Python list。

### 2.2 `Dataset`

```python
from torch.utils.data import Dataset

class ClassificationDataset(Dataset):
    def __init__(self, features: torch.Tensor, labels: torch.Tensor):
        if len(features) != len(labels):
            raise ValueError("features 和 labels 的样本数必须一致")
        self.features = features.float()
        self.labels = labels.long()

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        return self.features[index], self.labels[index]
```

若数据本来就是张量，可直接使用：

```python
from torch.utils.data import TensorDataset
dataset = TensorDataset(features.float(), labels.long())
```

```text
Dataset 单个样本: x [D], y []
DataLoader batch:  x [B, D], y [B]
```

### 2.3 `DataLoader`

```python
from torch.utils.data import DataLoader

train_loader = DataLoader(
    dataset,
    batch_size=64,
    shuffle=True,
    num_workers=0,
)
```

```text
batch_size:  每个 batch 的样本数
shuffle:     训练集通常 True，验证集通常 False
num_workers: 先用 0 调试，再按性能调整
drop_last:   是否丢弃最后一个不足 batch_size 的 batch
pin_memory:  CUDA 时可配合 non_blocking=True 加速主机到设备拷贝
```

---

<a id="pt-3-training-validation-metrics"></a>

## 3. 训练循环、验证循环和指标统计

单步训练的固定顺序：

```python
optimizer.zero_grad(set_to_none=True)
logits = model(batch_x)
loss = criterion(logits, batch_y)
loss.backward()
optimizer.step()
```

参数更新：

```text
theta_(t+1) = theta_t - learning_rate * grad(loss)
```

`zero_grad()` 必须存在，因为 PyTorch 默认把新梯度累加到已有的 `parameter.grad`。

### 3.1 训练循环

```python
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    loss_sum = 0.0
    correct = 0
    sample_count = 0

    for batch_x, batch_y in loader:
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(batch_x)
        loss = criterion(logits, batch_y)
        loss.backward()
        optimizer.step()

        batch_size = batch_y.size(0)
        loss_sum += loss.item() * batch_size
        correct += (logits.argmax(dim=1) == batch_y).sum().item()
        sample_count += batch_size

    return {
        "loss": loss_sum / sample_count,
        "accuracy": correct / sample_count,
    }
```

`CrossEntropyLoss` 默认返回 batch 平均损失。最后一个 batch 可能更小，因此要先乘 batch 大小再累计：

```text
epoch_loss = sum(batch_mean_loss * batch_size) / total_sample_count
```

这个写法适用于当前“一条样本一个标签、无类别权重、无忽略标签”的分类示例。若每条样本包含不同数量的 Token，或使用 `ignore_index`、类别权重，则应累计未归约 Loss 的分子，并除以损失函数实际采用的有效元素数或权重分母，不能固定按 batch size 加权。

### 3.2 验证循环

```python
@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    loss_sum = 0.0
    correct = 0
    sample_count = 0

    for batch_x, batch_y in loader:
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)

        logits = model(batch_x)
        loss = criterion(logits, batch_y)

        batch_size = batch_y.size(0)
        loss_sum += loss.item() * batch_size
        correct += (logits.argmax(dim=1) == batch_y).sum().item()
        sample_count += batch_size

    return {
        "loss": loss_sum / sample_count,
        "accuracy": correct / sample_count,
    }
```

指标原则：先累计分子和样本数，最后只除一次；不使用测试集选 epoch、调超参数或做 Early Stopping。

---

<a id="pt-4-train-eval-no-grad"></a>

## 4. `model.train()`、`model.eval()` 和 `torch.no_grad()`

| 接口 | 改变模块模式 | 记录计算图 | 典型用途 |
|---|---:|---:|---|
| `model.train()` | 是，`training=True` | 不决定 | 训练 |
| `model.eval()` | 是，`training=False` | 不决定 | 验证、推理 |
| `torch.no_grad()` | 否 | 否 | 验证、推理 |
| `torch.inference_mode()` | 否 | 否，限制更强 | 纯推理 |

```text
model.eval()  !=  torch.no_grad()
模块行为开关 !=  autograd 开关
```

`train/eval` 主要改变：

```text
Dropout
  train: 随机丢弃并缩放激活值
  eval:  不丢弃

BatchNorm
  train: 使用当前 batch 统计量并更新 running mean/variance
  eval:  使用已保存的 running mean/variance
```

`model.eval()` 不冻结参数，也不关闭梯度。`no_grad()` 不会自动切换 Dropout 和 BatchNorm：

```python
# 标准训练
model.train()
logits = model(x)
loss = criterion(logits, y)
loss.backward()

# 标准验证
model.eval()
with torch.no_grad():
    logits = model(x)

# 纯推理
model.eval()
with torch.inference_mode():
    logits = model(x)
```

训练中临时验证后，下一轮训练要再次调用 `model.train()`。

---

<a id="pt-5-save-load-inference"></a>

## 5. 保存、加载模型参数并完成推理

### 5.1 保存和加载 `state_dict`

```python
checkpoint_path = "two_layer_mlp.pt"
torch.save(model.state_dict(), checkpoint_path)

loaded_model = TwoLayerMLP(20, 64, 3)
state_dict = torch.load(
    checkpoint_path,
    map_location=device,
    weights_only=True,
)
loaded_model.load_state_dict(state_dict)
loaded_model.to(device)
loaded_model.eval()
```

旧版 PyTorch 若不支持 `weights_only`，可以去掉该参数，但不要加载来源不可信的 pickle 文件。

继续训练所需的 checkpoint：

```python
torch.save(
    {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "history": history,
        "config": {"input_dim": 20, "hidden_dim": 64, "num_classes": 3},
    },
    "training_checkpoint.pt",
)
```

精确续训还应保存学习率调度器、AMP GradScaler、各随机数生成器状态，以及 DataLoader sampler/generator 的状态。若从 epoch 中途恢复，还需保存已完成的 batch/采样位置；否则只能从 epoch 边界近似续训。

### 5.2 推理与一致性检查

```python
loaded_model.eval()
with torch.inference_mode():
    new_x = torch.randn(5, 20, device=device)
    logits = loaded_model(new_x)
    probabilities = logits.softmax(dim=1)
    predictions = logits.argmax(dim=1)
```

训练时将原始 logits 交给 `CrossEntropyLoss`；展示概率时才做 Softmax。

```python
model.eval()
loaded_model.eval()
with torch.inference_mode():
    expected = model(new_x)
    actual = loaded_model(new_x)
torch.testing.assert_close(actual, expected)
```

---

<a id="pt-6-hooks-activations-gradients"></a>

## 6. 使用 Hook 或中间输出观察激活值和梯度

能修改模型代码时，显式返回中间输出最清楚：

```python
class InspectableMLP(TwoLayerMLP):
    def forward(self, x, return_hidden=False):
        hidden_pre = self.fc1(x)
        hidden = self.activation(hidden_pre)
        logits = self.fc2(hidden)
        if return_hidden:
            return logits, {"hidden_pre": hidden_pre, "hidden": hidden}
        return logits
```

Forward Hook：

```python
activations = {}

def save_activation(name):
    def hook(module, inputs, output):
        activations[name] = output.detach().cpu()
    return hook

handle = model.fc1.register_forward_hook(save_activation("fc1"))
try:
    logits = model(x)
    print(activations["fc1"].shape)
    print(activations["fc1"].mean().item())
finally:
    handle.remove()
```

使用 `detach()` 避免长期持有计算图；Hook 用完调用 `remove()`。

参数梯度要在 `backward()` 之后、`zero_grad()` 之前查看：

```python
loss.backward()
for name, parameter in model.named_parameters():
    if parameter.grad is not None:
        grad = parameter.grad.detach()
        print(
            name,
            "norm=", grad.norm().item(),
            "finite=", torch.isfinite(grad).all().item(),
        )
```

非叶子张量的 `.grad` 默认不保留，可使用 Tensor Hook 或 `retain_grad()`：

```python
hidden = model.activation(model.fc1(x))
gradient_log = {}

def save_gradient(grad):
    gradient_log["hidden"] = grad.detach().cpu()
    # 不返回张量；返回张量会被 PyTorch 当作替换后的梯度。

hidden.register_hook(save_gradient)
logits = model.fc2(hidden)
criterion(logits, y).backward()
print(gradient_log["hidden"].norm())
```

正式训练通常只记录形状、均值、标准差、最大绝对值、范数和 `isfinite`，不要保存每一步的完整激活与梯度。

---

<a id="pt-7-reproducibility"></a>

## 7. 固定随机种子与实验可复现性

`CUBLAS_WORKSPACE_CONFIG` 应在首次初始化 CUDA 前设置：

```python
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import random
import numpy as np
import torch

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
```

固定 DataLoader 随机性：

```python
def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)

generator = torch.Generator().manual_seed(42)
train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True,
    num_workers=2,
    worker_init_fn=seed_worker,
    generator=generator,
)
```

固定种子仍可能不完全确定：

- 某些 GPU 算法使用并行原子操作，执行顺序可能变化。
- 浮点加法不满足结合律，并行归约顺序不同会产生舍入差异。
- GPU、PyTorch、CUDA、cuDNN、驱动或编译器版本不同。
- 多进程读取、数据增强或第三方库有独立随机状态。
- 某些算子没有确定性实现。
- 微小数值差异会在长时间训练后逐渐放大。

`torch.use_deterministic_algorithms(True)` 会让没有确定性实现的算子报错，便于定位。实验至少记录代码和数据版本、随机种子、超参数、软件版本、GPU 型号及确定性开关。

```text
同环境逐位复现：相同软硬件和确定性算法下输出完全一致。
统计意义复现：多次运行的均值、方差和结论保持一致。
```

---

<a id="pt-8-practice"></a>

## 8. 实践任务

以下任务复用前文的 `TwoLayerMLP`、`train_one_epoch` 和 `evaluate`。

<a id="pt-practice-1-two-layer-mlp"></a>

### 实践 1：两层 MLP 分类器

生成一个无需下载的三分类数据集：

```python
from torch.utils.data import TensorDataset, random_split

def make_dataset(sample_count=3000, input_dim=20, seed=42):
    generator = torch.Generator().manual_seed(seed)
    features = torch.randn(sample_count, input_dim, generator=generator)
    scores = torch.stack(
        [
            features[:, 0] + 0.5 * features[:, 1],
            features[:, 2] * features[:, 3],
            -features[:, 0] + 0.25 * features[:, 4].square(),
        ],
        dim=1,
    )
    labels = scores.argmax(dim=1)
    return TensorDataset(features.float(), labels.long())

full_dataset = make_dataset()
train_dataset, val_dataset = random_split(
    full_dataset,
    [2400, 600],
    generator=torch.Generator().manual_seed(42),
)
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False)
```

```text
[B, 20] -> Linear(20, 64) -> ReLU -> Linear(64, 3) -> [B, 3]
```

参数量：

```text
(20 * 64 + 64) + (64 * 3 + 3) = 1539
```

```python
model = TwoLayerMLP(20, 64, 3)
assert sum(p.numel() for p in model.parameters()) == 1539
```

<a id="pt-practice-2-full-workflow"></a>

### 实践 2：训练、验证、保存和加载

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = TwoLayerMLP(20, 64, 3).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
history = {"train_loss": [], "val_loss": []}
best_val_loss = float("inf")

for epoch in range(1, 31):
    train_metrics = train_one_epoch(
        model, train_loader, criterion, optimizer, device
    )
    val_metrics = evaluate(model, val_loader, criterion, device)
    history["train_loss"].append(train_metrics["loss"])
    history["val_loss"].append(val_metrics["loss"])

    if val_metrics["loss"] < best_val_loss:
        best_val_loss = val_metrics["loss"]
        torch.save(model.state_dict(), "two_layer_mlp.pt")

best_model = TwoLayerMLP(20, 64, 3).to(device)
best_state = torch.load(
    "two_layer_mlp.pt", map_location=device, weights_only=True
)
best_model.load_state_dict(best_state)
print(evaluate(best_model, val_loader, criterion, device))
```

保存验证损失最低的模型，而不是默认保存最后一轮模型。加载后验证指标应与保存时一致。

<a id="pt-practice-3-learning-curves"></a>

### 实践 3：损失曲线与过拟合

```python
import matplotlib.pyplot as plt

epochs = range(1, len(history["train_loss"]) + 1)
plt.plot(epochs, history["train_loss"], label="train loss")
plt.plot(epochs, history["val_loss"], label="validation loss")
plt.xlabel("epoch")
plt.ylabel("cross-entropy loss")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("loss_curve.png", dpi=160)
plt.show()
```

| 训练曲线 | 验证曲线 | 更可能的问题 |
|---|---|---|
| 都高且下降慢 | 都高且下降慢 | 欠拟合或优化不足 |
| 持续下降 | 先下降后持续上升 | 过拟合 |
| 震荡或发散 | 同样不稳定 | 学习率、梯度或数据异常 |
| 很低 | 异常地同样很低 | 先排查数据泄漏 |

不要凭一两个 epoch 的波动断言过拟合；要观察持续趋势，并检查准确率、数据划分和多个随机种子。

<a id="pt-practice-4-optimizer-comparison"></a>

### 实践 4：比较 SGD、Adam 和 AdamW

公平比较需要固定数据划分、模型初始参数、batch 顺序、epoch 数和指标实现。不同优化器的合适学习率通常不同，因此应区分“同学习率对比”和“分别调优后的对比”。

```python
seed_everything(42)
base_model = TwoLayerMLP(20, 64, 3)
initial_state = {
    name: value.detach().clone()
    for name, value in base_model.state_dict().items()
}

optimizer_builders = {
    "SGD": lambda params: torch.optim.SGD(params, lr=1e-2, momentum=0.9),
    "Adam": lambda params: torch.optim.Adam(params, lr=1e-3),
    "AdamW": lambda params: torch.optim.AdamW(
        params, lr=1e-3, weight_decay=1e-2
    ),
}

comparison = {}
for name, build_optimizer in optimizer_builders.items():
    model = TwoLayerMLP(20, 64, 3).to(device)
    model.load_state_dict(initial_state)
    optimizer = build_optimizer(model.parameters())

    generator = torch.Generator().manual_seed(123)
    experiment_loader = DataLoader(
        train_dataset, batch_size=64, shuffle=True, generator=generator
    )

    losses = []
    for epoch in range(30):
        result = train_one_epoch(
            model, experiment_loader, criterion, optimizer, device
        )
        losses.append(result["loss"])

    comparison[name] = {
        "train_loss": losses,
        "val": evaluate(model, val_loader, criterion, device),
    }
```

至少记录收敛速度、最终训练/验证损失、验证准确率、震荡情况和全部优化器参数；最终结论报告至少 3 个随机种子的均值与标准差。

<a id="pt-practice-5-numerical-debugging"></a>

### 实践 5：制造梯度爆炸或数值异常并定位

制造梯度爆炸：

```python
model = TwoLayerMLP(20, 64, 3).to(device)
optimizer = torch.optim.SGD(model.parameters(), lr=10.0)
x = torch.randn(64, 20, device=device) * 100.0
y = torch.randint(0, 3, (64,), device=device)

for step in range(20):
    optimizer.zero_grad(set_to_none=True)
    loss = criterion(model(x), y) * 1000.0
    if not torch.isfinite(loss):
        print("non-finite loss", step, loss.item())
        break

    loss.backward()
    gradients = [
        p.grad.detach() for p in model.parameters() if p.grad is not None
    ]
    grad_norm = torch.linalg.vector_norm(
        torch.stack([grad.norm(2) for grad in gradients]), ord=2
    )
    gradients_are_finite = all(
        torch.isfinite(grad).all().item() for grad in gradients
    )
    print(step, loss.item(), grad_norm.item(), gradients_are_finite)
    if not gradients_are_finite:
        break
    optimizer.step()
```

修复时一次只改一个条件：恢复输入/损失尺度、降低学习率，或在 `backward()` 后、`step()` 前裁剪：

```python
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

制造不稳定损失：

```python
logits = torch.tensor([[1000.0, -1000.0]], requires_grad=True)
target = torch.tensor([1])

probabilities = logits.softmax(dim=1)
bad_loss = -torch.log(probabilities[0, target[0]])  # inf
stable_loss = torch.nn.functional.cross_entropy(logits, target)
```

定位反向传播中第一个异常算子：

```python
with torch.autograd.detect_anomaly():
    bad_loss.backward()
```

定位顺序：

```text
1. 检查输入和标签的 shape、dtype、范围、isfinite。
2. 用 Forward Hook 检查每层激活的均值、标准差和最大绝对值。
3. 检查 loss 是否 finite，确认损失函数输入约定。
4. 用 detect_anomaly 定位第一个异常 backward 算子。
5. 检查参数梯度是否 finite，并记录全局梯度范数。
6. optimizer.step 后检查参数是否 finite。
7. 单变量尝试稳定损失、降低学习率、归一化输入或梯度裁剪。
```

记录：复现命令、随机种子、首次异常 step/层、loss、梯度范数、输入范围、根因、单变量修复及修复后的验证结果。

---

## 9. 本章验收

- [ ] 能不查模板写出 `zero_grad -> forward -> loss -> backward -> step`。
- [ ] 能写出按样本数加权的训练和验证指标统计。
- [ ] 能解释 `train/eval` 与 `no_grad/inference_mode` 的两个独立维度。
- [ ] 能通过 `state_dict` 保存、加载并验证输出一致。
- [ ] 能用 Hook 或中间输出定位异常激活和梯度。
- [ ] 能固定主要随机源，并说明确定性的边界。
- [ ] 能公平比较 SGD、Adam、AdamW。
- [ ] 能制造、定位并修复一次梯度爆炸或 NaN/Inf。

[返回学习列表](学习列表.md#learning-list-pytorch-basics)
