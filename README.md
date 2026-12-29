# AI 学习笔记 · 从手写梯度到随机森林

我从 Java 开发转向机器学习时，最先想弄清楚的是一个很具体的问题：调用 `loss.backward()` 以后，权重到底变了没有？前八课从手写更新公式开始，逐步换成 PyTorch。后三课用同一份 Titanic 数据，比较特征、模型和验证方法。

**先看一个实验**　[随机森林的五折对照](notebooks/lesson-11.ipynb) · [在 Colab 运行](https://colab.research.google.com/github/Sacrifice2547/ai-learning/blob/main/notebooks/lesson-11.ipynb) · [概念速查与易错点](notes/review.md)

## Titanic 实验记录

### 多加 7 个特征，为什么分数没变？

我从姓名中提取称谓，合并少见类别，再加入家庭人数和独行标记。特征数从 13 增至 20，神经网络在五折中的平均最低验证损失从 **0.438 降至 0.410**。两次提交记录的公开分数却都是 **0.76555**。

这两个指标回答的问题不同。假如一位没有生还的乘客，预测生还概率从 0.40 降到 0.15，交叉熵会下降，但用 0.5 做阈值，两次预测的类别相同。另一个限制是每折都取了损失最低的轮次，这个数会偏乐观。[查看特征实验](notes/lesson-10.md)

### 同样的五折，单棵树和随机森林差多少？

固定 20 个特征和同一组划分。每折只在训练部分计算年龄、票价中位数。下表是本地复跑的验证准确率。

| 模型 | 第 1 折 | 第 2 折 | 第 3 折 | 第 4 折 | 第 5 折 | 平均 |
|---|---:|---:|---:|---:|---:|---:|
| 决策树，最大深度 3 | 79.33% | 80.34% | 82.58% | 83.15% | 83.15% | 81.71% |
| 随机森林，300 棵，最大深度 5 | 82.68% | 82.58% | 82.58% | 84.27% | 83.71% | **83.17%** |

森林在四折上更好，一折持平。不限深度时，森林训练准确率达到 98.93%，验证准确率却降至 81.14%。在这次比较中，限制深度比单纯增加树的数量更有用。下一步会换一组划分，检查这个排序是否稳定。

用全部 891 行重新训练深度 5 的森林，第三次 Kaggle 公开分数为 **0.78468**。公开分数来自比赛记录，五折结果只用了带标签的训练数据，两者分开报告。

<details>
<summary>复现范围与历史文件差异</summary>

- 第 11 课生成的 418 条预测与第三次保存的提交逐行一致。第 10 课的预测也与第二份文件一致。
- 现存第一份与第二份文件内容相同。第 9 课复跑的预测与第一份文件相差 26 行，和性别基线相差 32 行，后者与当时的笔记一致。无法单凭现存文件确认第一次提交的完整内容。
- 本次只在本地复跑，没有向 Kaggle 重新提交。不同软件版本和随机数实现可能影响结果。

</details>

## 课程目录

| 课 | 学习笔记 | 实验 |
|---:|---|---|
| 01 | [什么是机器学习](notes/lesson-01.md) | [代码提交与缺陷标签](notebooks/lesson-01.ipynb) |
| 02 | [损失与梯度下降](notes/lesson-02.md) | [改变学习率，观察发散](notebooks/lesson-02.ipynb) |
| 03 | [逻辑回归与交叉熵](notes/lesson-03.md) | [用词频判断好评](notebooks/lesson-03.ipynb) |
| 04 | [线性模型的局限与隐藏层](notes/lesson-04.md) | [否定词为什么会丢失](notebooks/lesson-04.ipynb) |
| 05 | [链式法则与反向传播](notes/lesson-05.md) | [手算、自动求导和有限差分](notebooks/lesson-05.ipynb) |
| 06 | [ReLU 与梯度消失](notes/lesson-06.md) | [对比三种激活函数](notebooks/lesson-06.ipynb) |
| 07 | [手写多层感知机](notes/lesson-07.md) | [有无隐藏层的 XOR 对照](notebooks/lesson-07.ipynb) |
| 08 | [全连接层与优化器](notes/lesson-08.md) | [用 SGD 和 Adam 训练](notebooks/lesson-08.ipynb) |
| 09 | [Titanic 数据预处理](notes/lesson-09.md) | [13 个特征与第一次提交](notebooks/lesson-09.ipynb) |
| 10 | [称谓、家庭与交叉验证](notes/lesson-10.md) | [13 列与 20 列的比较](notebooks/lesson-10.ipynb) |
| 11 | [决策树与随机森林](notes/lesson-11.md) | [五折比较与最终预测](notebooks/lesson-11.ipynb) |

笔记整理自我的 Notion 学习记录。第 2、3、7–11 课的实验从 `ai-learning.ipynb` 拆分并整理，去掉了对个人云盘和先前运行状态的依赖。第 1、4、5、6 课根据笔记补充了小实验。第 11 课新增逐折对照。每份 Notebook 都可以从头独立运行。

## 运行方式

**Colab**　[直接打开第 7 课](https://colab.research.google.com/github/Sacrifice2547/ai-learning/blob/main/notebooks/lesson-07.ipynb)，无需数据文件。第 9–11 课需先从 [Kaggle Titanic](https://www.kaggle.com/competitions/titanic/data) 获取 `train.csv` 和 `test.csv`，上传到 Colab 当前会话的 `/content/` 目录，再按顺序运行。

**本地**　复跑环境使用 Python 3.12 和 CPU。在已激活的虚拟环境中执行以下命令。

```bash
git clone https://github.com/Sacrifice2547/ai-learning.git
cd ai-learning
python -m pip install -r requirements.txt
python -m jupyter lab
```

在仓库根目录创建 `data/`，把两个 CSV 放进去。打开 `notebooks/` 中的任一实验，重启内核后运行全部单元。第 9–11 课分别在当前工作目录生成 `submission1.csv`、`submission2.csv`、`submission3.csv`，不会自动提交到 Kaggle。

仓库不包含比赛数据、预测文件或账号凭据。提交新实验前请清空 Notebook 输出，并检查暂存文件。
