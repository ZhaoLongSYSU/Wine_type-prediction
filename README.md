<h1 align="center">红白葡萄酒分类</h1>

<p align="center">
  <strong>保留多少个主成分，才能分清红葡萄酒和白葡萄酒？</strong><br>
  <em>4 种分类器 · 4 组特征处理方案 · scikit-learn</em>
</p>

<p align="center">
  <a href="./四种模型对葡萄酒类型进行预测.ipynb">基准实验</a> &nbsp;·&nbsp;
  <a href="./wine_data%20analysis.ipynb">数据探索</a> &nbsp;·&nbsp;
  <a href="https://archive.ics.uci.edu/dataset/186/wine+quality">UCI 数据集</a>
</p>

这组实验以 `type` 为分类目标，用同一组模型比较原始特征、标准化特征和两种 PCA 降维方案。输入包含 11 项理化指标和质量评分 `quality`。

## 分类实验

每份笔记都比较**逻辑回归、线性 SVM、5 近邻和随机森林**。建议先固定一个分类器，横向对比四份笔记的混淆矩阵和 ROC 曲线。

| 打开笔记 | 输入维度 | 对照问题 |
| :--- | ---: | :--- |
| [原始特征](./四种模型%2B数据不处理对葡萄酒类型进行预测.ipynb) | 12 | 特征的量纲差异对近邻分类有什么影响？ |
| [标准化](./四种模型对葡萄酒类型进行预测.ipynb) | 12 | 统一尺度后，哪类酒的误判减少了？ |
| [PCA · 2 维](./四种模型%2BPCA2对葡萄酒类型进行预测.ipynb) | 2 | 只保留两个主成分时，哪些样本更难区分？ |
| [PCA · 8 维](./四种模型%2BPCA8对葡萄酒类型进行预测.ipynb) | 8 | 增加主成分后，分类表现是否接近原始维度？ |

## 准备数据

仓库未附 `wine.csv`。可以用 [UCI Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality) 的红、白葡萄酒数据构建同列结构的 CSV。下载并解压数据后，将以下代码与两个源文件放在同一目录运行。

```python
import pandas as pd

frames = []
for kind in ("red", "white"):
    df = pd.read_csv(f"winequality-{kind}.csv", sep=";")
    df.insert(0, "type", kind)
    frames.append(df)

pd.concat(frames, ignore_index=True).to_csv("wine.csv", index=False)
```

把笔记中 `pd.read_csv` 的本地路径改为实际文件位置。四份对比笔记未使用 `GridSearchCV`，可以删去旧版 `sklearn.grid_search` 的导入语句。

> **评估提示**　部分笔记在划分数据前做了标准化或 PCA。重新比较模型时，先划分训练集和测试集，再用 `Pipeline` 只在训练集上拟合预处理步骤，避免测试集信息泄漏。

数据参考 · Cortez 等（2009），[Wine Quality](https://doi.org/10.24432/C56S3T)，UCI Machine Learning Repository。
