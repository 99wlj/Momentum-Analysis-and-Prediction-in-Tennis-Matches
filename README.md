# Momentum-Analysis-and-Prediction-in-Tennis-Matches
——大数据期末作业

---

# README.md

## 1. 项目简介 (Project Overview)

本项目旨在量化网球比赛中的“动量”（Momentum）现象 。通过利用 2024 年温布尔登网球公开赛的逐球统计数据，我们开发并对比了包括 RNN、LSTM、GRU+Attention 以及 Transformer 在内的多种深度学习架构，以实时捕捉并预测选手的竞技状态转换 。

## 2. 目录结构 (Directory Structure)

```text
├── data/               # 原始温网逐分数据集
├── pictures/           # 动量曲线、相空间图等可视化图表
├── results/            # 模型训练结果、预测得分及评估指标
├── src/                # 核心源代码文件夹
│   ├── lstm.py         # LSTM 模型定义与特定训练逻辑
│   ├── main.py         # 项目主程序，负责全流程调度
│   ├── models.py       # 多模型架构实现（Transformer, GRU, RNN等）
│   ├── preproc.py      # 数据清洗与 16 维特征工程
│   ├── test.py         # 模型单元测试脚本
│   └── visualization.py # 动量轨迹与特征贡献度可视化
├── report.pdf           # 项目报告
└── README.md           # 项目说明文档
```

### 项目网站：https://tennis-momentum-tb2ksj0.gamma.site/
### github仓库链接：https://github.com/99wlj/Momentum-Analysis-and-Prediction-in-Tennis-Matches.git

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

