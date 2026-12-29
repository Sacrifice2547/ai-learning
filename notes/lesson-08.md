# 08 · 全连接层、SGD 和 Adam

[课程目录](../README.md) · [本课实验](../notebooks/lesson-08.ipynb)

**目标**：用 PyTorch 自带的工具，几行写出第七课的网络，并把训练循环改成标准写法。

**先算形状**（泰坦尼克号：7 个特征 → 16 ReLU → 16 ReLU → 1 输出）

- 每层一个 W、一个 b，W 的形状是"上一层几个 × 这一层几个"
- W：7×16、16×16、16×1；b：16、16、1，共 6 个参数张量，含 417 个可学习的标量
- N（一次喂几条数据）只出现在 X 和输出里，从不出现在 W、b 的形状里

**nn.Linear(输入数, 输出数)**

- 一个全连接层，自动建好 weight 和 bias，并随机初始化（避开全 0 的对称问题）
- 算的是 `X @ weight.T + bias`：PyTorch 把 weight 存成"输出数 × 输入数"，比如 `nn.Linear(7, 16)` 的 weight 是 \[16, 7\]，用时先转置
- Linear 就是"线性"：一个输入时是 y = wx + b，一条直线
- 别名：全连接层（fully connected）、Keras 里叫 Dense

**nn.Sequential**

- PyTorch 自带的类，把几层按顺序串起来；`model(X)` 就会依次跑完每一层
- 两个 Sequential 是两个独立对象，各有各的参数（适合做基线 vs 新模型的对比）
- 层不是一条直线往下走时，要继承 nn.Module 自己写（以后学）

```python
model = nn.Sequential(
    nn.Linear(2, 8),
    nn.ReLU(),
    nn.Linear(8, 1),
)
```

**几个层的概念**

- 全连接层：看"怎么连"，每个输入连到每个输出；每个 nn.Linear 都是一个
- 隐藏层：看"在哪"，夹在输入和输出中间，它的值数据里没有，靠训练学出来
- 数法：Linear 有几个就是几个全连接层；减 1 就是隐藏层个数
- 例：2→8→1 是 2 个全连接层、1 个隐藏层；7→16→16→1 是 3 个全连接层、2 个隐藏层

**优化器（optimizer）**

```python
loss_fn = nn.BCEWithLogitsLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

for epoch in range(2000):
    score = model(X)
    loss = loss_fn(score, y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

- `loss.backward()`：算梯度，写进每个参数的 .grad（一直是它算，优化器不算梯度）
- `optimizer.step()`：读 .grad 改参数，等于以前手写的 `p -= lr * p.grad`，内部已经包了 no_grad
- `optimizer.zero_grad()`：清空梯度。backward 是往 .grad 上累加，不是覆盖；放在 backward 前面是惯例，更保险
- optimizer 和 loss 不直接打交道：它们共用同一批参数对象（建 optimizer 时传的是引用），backward 写 .grad，step 读 .grad
- 参数的 requires_grad 不用自己开：nn.Linear 建的是 nn.Parameter，默认就是 True

**张量和参数**

- 张量（tensor）就是多维数组：0 维标量、1 维向量、2 维矩阵、更多维统称张量
- 参数是一种角色：要学、要被 optimizer 改的张量；`nn.Parameter` 继承自 Tensor
- 叶子张量：直接建出来的张量（W、b、X、y）；score、loss 是算出来的中间结果
- backward 会算出 score 的梯度（链式法则必经的一步），但只给 requires_grad 的叶子张量保留 .grad

**实验：异或（2 → 8 ReLU → 1）**

- SGD，lr 0.1，2000 轮：0.993 / 0.994 / 0.005 / 0.006，和第七课手写版一样
- 换成 Adam，lr 0.01，2000 轮：0.9995 / 0.9995 / 0.0005 / 0.0005，更接近答案
- Adam 只跑 200 轮：0.92 / 0.92 / 0.08 / 0.09，已经全部分对；第七课 SGD 跑 500 轮才 0.84 / 0.92 / 0.22 / 0.09
- Adam 快：每个参数各自调步子，还参考前几步的方向；学习率还只有 SGD 的十分之一
- 换优化器只改一行，训练循环不用动

**Adam 怎么更新一个参数**（每个参数存两个滚动平均，都放在 optimizer 里，不进计算图）

- m = 0.9 × m + 0.1 × 这轮梯度：梯度的**指数移动平均**（动量），越旧的梯度占比越小（0.1、0.09、0.081……）
- v = 0.999 × v + 0.001 × 这轮梯度²：梯度一般有多大
- 修正 m、v 从 0 起步偏小的问题，然后 w = w − 学习率 × m / √v
- 方向稳定时 m/√v ≈ ±1，每步约走一个学习率；梯度忽正忽负时 m 被抵消，步子很小
- 例：前 9 轮梯度 1.0、第 10 轮 0.8、学习率 0.01：w 从 0.465 变成约 0.455
- 每轮用的都是上一轮改完的 w，不是最初的 w

**下一步**：Kaggle 泰坦尼克号入门赛
