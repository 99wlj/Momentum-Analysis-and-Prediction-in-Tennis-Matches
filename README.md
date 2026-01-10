# Momentum-Analysis-and-Prediction-in-Tennis-Matches
——大数据期末作业
根据您提供的项目文件目录结构，我为您草拟了一份标准的 `README.md` 文档。该文档结合了您之前的研究报告内容与当前的代码结构，旨在清晰地展示项目的功能、运行方式及技术细节。

---

# README.md

## 1. 项目简介 (Project Overview)

本项目旨在量化网球比赛中的“动量”（Momentum）现象 。通过利用 2024 年温布尔登网球公开赛的逐球统计数据，我们开发并对比了包括 RNN、LSTM、GRU+Attention 以及 Transformer 在内的多种深度学习架构，以实时捕捉并预测选手的竞技状态转换 。

## 2. 目录结构 (Directory Structure)

```text
├── data/               # 存放原始温网逐分数据集 (CSV)
├── pictures/           # 存放生成的动量曲线、相空间图及特征重要性等图表
├── results/            # 存放模型训练结果、预测得分及评估指标
├── lstm.py             # 专门用于 LSTM 模型的定义与训练脚本
├── main.py             # 项目主程序，负责全流程调度与多模型并行预测
├── models.py           # 定义 Transformer, GRU+Attention 等多种深度学习架构
[cite_start]├── preproc.py          # 数据预处理脚本，包含缺失值处理与 16 维特征工程 [cite: 82, 91]
[cite_start]├── visualization.py    # 可视化工具，用于生成动量轨迹与相空间分析图 [cite: 104, 108]
├── report.pdf          # 项目研究报告 
└── README.md           # 项目说明文档

```


## 3. 核心功能 (Core Features)

* 
**多维度特征工程**：从原始数据中提取比分差、滑动窗口胜率、跑动距离及球速等 16 维时序特征 。


* 
**深度时序建模**：支持四种主流深度学习架构的并行对比实验 。


* 
**RNN/LSTM**：捕捉选手心理稳定性的平滑波动 。


* 
**Transformer**：利用自注意力机制识别长程竞技状态转换与瞬时转折点 。



* 
**动力学量化分析**：通过动量相空间图（Phase Portrait）量化势头演变速率  。


* 
**可解释性分析**：利用排列重要性（Permutation Importance）识别影响动量的关键驱动因素 。



## 4. 运行环境与安装 (Installation)

本项目基于 Python 开发，建议使用以下依赖库：

* `torch` (用于深度学习模型构建)
* `pandas` & `numpy` (用于数据处理与特征计算)
* `matplotlib` & `seaborn` (用于数据可视化)
* `scikit-learn` (用于特征缩放与重要性评估)

## 5. 使用说明 (Usage)

1. **数据准备**：将温网逐球统计数据放入 `data/` 文件夹。
2. 
**数据预处理**：运行 `preproc.py` 进行数据清洗及特征提取 。


3. 
**模型训练与评估**：运行 `main.py` 开始多模型训练。模型将通过二元交叉熵损失函数进行优化，并将输出映射为 [0, 1] 的动量得分 。


4. 
**结果可视化**：运行 `visualization.py` 查看生成的动量轨迹图及转折点识别结果 。



## 6. 研究局限与改进 (Limitations & Future Work)

* 
**当前瓶颈**：准确率受限于网球运动的随机性及非言语（心理）维度的量化缺失 。


* 
**改进方向**：计划引入多模态感知（如视频/音频特征）以及开发自适应序列窗口模型以提升预测灵敏度 。



---

