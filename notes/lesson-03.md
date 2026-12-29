# 03 · 用 PyTorch 做逻辑回归

[课程目录](../README.md) · [本课实验](../notebooks/lesson-03.ipynb)

**模型**：x1 = 好词次数，x2 = 坏词次数。

1. score = w1·x1 + w2·x2 + b
2. p = sigmoid(score)，即好评概率

**sigmoid**：σ(z) = 1 / (1 + e\^(−z))

- 把任意数压到 0 到 1，分数越大越接近 1。
- σ(0) = 0.5，表示拿不准；通常以 0.5 为分界。
- 不能只用 e\^(−z)：z 为负时会大于 1，而且方向反了。

**交叉熵损失**：loss = −log(模型给正确答案的概率)

- 好评（y = 1）：−log(p)；差评（y = 0）：−log(1 − p)
- 合并：loss = −\[ y·log(p) + (1 − y)·log(1 − p) \]，y 只能是 0 或 1，相当于 if/else，写成一个式子方便整批计算。
- 分类不用平方误差的原因：平方误差最多为 1，错得再自信也罚不重；和 sigmoid 搭配时梯度会很小。

| 给正确答案的概率 | 平方误差 | 交叉熵 |
| --- | --- | --- |
| 0.5 | 0.25 | 0.69 |
| 0.01 | 0.98 | 4.6 |
| 0.001 | 0.998 | 6.9 |

**训练完的权重**：w1 为正（好词推向好评），w2 为负（坏词推向差评）。

**一次训练迭代的四步**

1. 前向：算出 loss
2. **反向传播**：`loss.backward()`，算出每个参数的梯度存进 `.grad`，不改参数
3. **梯度下降**：`w -= lr * w.grad`，真正更新参数
4. 梯度清零：`w.grad.zero_()`

## 代码

```python
import torch

X = torch.tensor([[3,0],[2,1],[4,0],[0,3],[1,2],[0,4]], dtype=torch.float32)
y = torch.tensor([1,1,1,0,0,0], dtype=torch.float32)

w = torch.zeros(2, requires_grad=True)
b = torch.zeros(1, requires_grad=True)
lr = 0.1

for epoch in range(200):
    score = X @ w + b
    p = torch.sigmoid(score)
    loss = -(y*torch.log(p) + (1-y)*torch.log(1-p)).mean()
    loss.backward()
    with torch.no_grad():
        w -= lr * w.grad
        b -= lr * b.grad
        w.grad.zero_()
        b.grad.zero_()
    if epoch % 50 == 0:
        print(epoch, round(loss.item(), 4))

print("w =", w.data, "b =", b.data)
```

## PyTorch 语法速查

- `torch.tensor([...])`：张量，PyTorch 的数组，能放 GPU、能自动求导。
- `dtype=torch.float32`：32 位浮点。训练不需要 BigDecimal 那样精确，速度更重要，大模型甚至用 16 位。
- `torch.zeros(2)`：长度 2、全 0 的数组。
- `requires_grad=True`：要调的参数，PyTorch 会记录它参与的运算（“记账”），好让 backward 算梯度。
- `X @ w`：矩阵乘法，一次给每一行算出 w1·x1 + w2·x2。
- `with torch.no_grad():`：这一段不需要梯度，暂停记账。像 Excel 的”只粘贴数值”，新 w 不带历史。
- `.grad.zero_()`：backward 往 `.grad` 上累加，所以每轮清零；末尾 `_` 表示原地修改。
- `if epoch % 50 == 0`：只是每 50 轮打印一次。
- 实际项目常用 `BCEWithLogitsLoss`，避免 log(0) 变成无穷大。
