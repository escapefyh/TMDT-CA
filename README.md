# TMDT-CA

本文稿的核心算法代码从按 RNA 类型对齐的多模态特征出发。三类 RNA 分别建模。输入保持自然训练类别比例，0 表示未标注关联。

## 安装与运行

使用 Python 3.12。

```sh
python -m pip install -r requirements.txt
python run.py local_features.npz local_scores.npz --kind circ
```

输入 NPZ 包含二维训练矩阵 `x_train`、二元标签 `y_train` 及同列顺序的待评分矩阵 `x_test`。若同时提供独立验证矩阵 `x_validation` 与标签 `y_validation`，还会输出温度校准概率和均衡阈值分类。NPZ 的 `score` 按输入测试矩阵的行顺序保存每条 RNA 的评分 S。

## 特征接口

`features.build_features` 接收已按同一 RNA 行序对齐的特征、注释，以及外层训练、验证和测试行索引。词表、标准化、降维与特征筛选只使用外层训练行拟合。调用方负责提供实体互斥的划分和预提取的原始特征视图。

- circRNA 的数值视图包括 `X_k34`、`X_genomic`、`X_gtex`、`X_rbp_st`、`X_rbp_hs`、`X_rbp_ex`、`X_enc_mir`、`X_go_stats`。注释提供 `locs`、`go_docs`、`mir_host_docs` 和 `pw_docs`。
- miRNA 和 lncRNA 提供 `seq`（序列理化、二级结构和基序特征）、RNA-FM 的 `mean_emb`、`max_emb`、`std_emb` 及 `locs` 注释。miRNA 另提供 `seed`。lncRNA 的 `ce` 必须为当前外层划分专门构建，供体仅来自该划分的训练 miRNA。
- 本项目的入口从上述特征视图或已组装的矩阵开始。序列嵌入提取、公共注释下载与实体匹配由调用方完成。

## 评分算法

训练集内采用分层 7∶1 划分，按平均精确率选择 CatBoost 与 XGBoost 各自的提升轮数。每个家族以五个种子在完整训练集重训，对预测概率取均值后转为 logit。两家族的 logit 按 0.5 和 0.5 融合。减去训练集正例比例的 logit 后，经 Sigmoid 得到评分 S。

## 与历史实现的对应

circRNA 的 Top-140 筛选按当前稿件采用随机森林。稿件未列出筛选器的树数，本实现采用 150 棵树。历史正式实验入口使用 LightGBM 特征重要性筛选，本文稿实现的基准成绩须重新计算。
