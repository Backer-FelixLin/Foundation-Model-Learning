# Phase 0 课程资料

本页汇总 PyTorch 与深度学习基础阶段用于讲解、实验和验收的资料，并标注它们与 Unit 1–9 的对应关系。[Phase 0 完成报告](Phase_0_Completion_Report.md) · [SWeU 各阶段学习资料清单](<../../SWeU 各阶段学习资料清单.md>)

## 教材

**《动手学深度学习》（Dive into Deep Learning）**，作者为 Aston Zhang、Zachary C. Lipton、Mu Li（李沐）和 Alexander J. Smola。下表沿用中文第二版的章节编号，代码示例对应 PyTorch 实现。[教材官网](https://zh.d2l.ai/)

| 本地单元 | 对应主题 | 教材章节 |
| --- | --- | --- |
| Unit 1 | 张量与数据操作 | [2.1 数据操作](https://zh.d2l.ai/chapter_preliminaries/ndarray.html) |
| Unit 3 | 缺失值、类别变量和张量转换 | [2.2 数据预处理](https://zh.d2l.ai/chapter_preliminaries/pandas.html) |
| Unit 4 | 向量、矩阵和张量运算 | [2.3 线性代数](https://zh.d2l.ai/chapter_preliminaries/linear-algebra.html) |
| Unit 5 | 计算图与自动微分 | [2.5 自动微分](https://zh.d2l.ai/chapter_preliminaries/autograd.html) |
| Unit 6 | 线性回归、均方损失和训练循环 | [3.1 线性回归](https://zh.d2l.ai/chapter_linear-networks/linear-regression.html) · [3.2 从零实现](https://zh.d2l.ai/chapter_linear-networks/linear-regression-scratch.html) · [3.3 简洁实现](https://zh.d2l.ai/chapter_linear-networks/linear-regression-concise.html) |
| Unit 7 | Softmax 回归、交叉熵与图像分类 | [3.4 Softmax 回归](https://zh.d2l.ai/chapter_linear-networks/softmax-regression.html) · [3.5 图像分类数据集](https://zh.d2l.ai/chapter_linear-networks/image-classification-dataset.html) · [3.6 从零实现](https://zh.d2l.ai/chapter_linear-networks/softmax-regression-scratch.html) · [3.7 简洁实现](https://zh.d2l.ai/chapter_linear-networks/softmax-regression-concise.html) |
| Unit 7 | 多层感知机与反向传播 | [4.1 多层感知机](https://zh.d2l.ai/chapter_multilayer-perceptrons/mlp.html) · [4.2 从零实现](https://zh.d2l.ai/chapter_multilayer-perceptrons/mlp-scratch.html) · [4.3 简洁实现](https://zh.d2l.ai/chapter_multilayer-perceptrons/mlp-concise.html) · [4.7 前向传播、反向传播和计算图](https://zh.d2l.ai/chapter_multilayer-perceptrons/backprop.html) |
| Unit 7 | 模型选择、正则化、初始化和分布偏移 | [4.4 模型选择、欠拟合和过拟合](https://zh.d2l.ai/chapter_multilayer-perceptrons/underfit-overfit.html) · [4.5 权重衰减](https://zh.d2l.ai/chapter_multilayer-perceptrons/weight-decay.html) · [4.6 丢弃法](https://zh.d2l.ai/chapter_multilayer-perceptrons/dropout.html) · [4.8 数值稳定性和模型初始化](https://zh.d2l.ai/chapter_multilayer-perceptrons/numerical-stability-and-init.html) · [4.9 环境和分布偏移](https://zh.d2l.ai/chapter_multilayer-perceptrons/environment.html) |
| Unit 8 | 张量与模型参数的保存和加载 | [5.5 读写文件](https://zh.d2l.ai/chapter_deep-learning-computation/read-write.html) |

## PyTorch 官方教程与文档

**Learn the Basics** 是 PyTorch 的入门教程系列，署名作者为 Suraj Subramanian、Seth Juarez、Cassie Breviu、Dmitry Soshnikov 和 Ari Bornstein。[教程目录](https://docs.pytorch.org/tutorials/beginner/basics/intro.html)

| 本地单元 | 对应主题 | 教程 |
| --- | --- | --- |
| Unit 1 | 张量创建、形状、数据类型与设备 | [Tensors](https://docs.pytorch.org/tutorials/beginner/basics/tensorqs_tutorial.html) |
| Unit 2 | 数据集、批量加载与变换 | [Datasets & DataLoaders](https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html) · [Transforms](https://docs.pytorch.org/tutorials/beginner/basics/transforms_tutorial.html) |
| Unit 5 | `torch.autograd`、梯度和计算图 | [Automatic Differentiation with `torch.autograd`](https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html) |
| Unit 6–7 | 训练循环、损失反传和优化器 | [Optimizing Model Parameters](https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html) |
| Unit 7 | 用 `nn.Module` 搭建分类网络 | [Build the Neural Network](https://docs.pytorch.org/tutorials/beginner/basics/buildmodel_tutorial.html) |
| Unit 8 | 保存、加载与推理 | [Save and Load the Model](https://docs.pytorch.org/tutorials/beginner/basics/saveloadrun_tutorial.html) |
| Unit 9 | 独立实现后的流程复盘 | [Quickstart](https://docs.pytorch.org/tutorials/beginner/basics/quickstart_tutorial.html) |

| 资料 | 发布方 | 笔记中的用途 | 链接 |
| --- | --- | --- | --- |
| `torch` API Reference（2.14） | PyTorch | Unit 1 查阅张量创建和运算接口 | [官方 API 文档](https://docs.pytorch.org/docs/2.14/torch.html) |
| Training with PyTorch | PyTorch | Unit 2 对照使用 `train=False` 构造 `validation_set` 的教程示例。该参数选取 Fashion-MNIST 官方测试集 | [官方教程与视频](https://docs.pytorch.org/tutorials/beginner/introyt/trainingyt.html) |
| `torchvision.datasets.FashionMNIST` | TorchVision | Unit 2、7–9 加载官方训练集和测试集 | [官方 API 文档](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.FashionMNIST.html) |

## 课程视频

**《动手学深度学习 v2》** 由李沐主讲，在哔哩哔哩账号「跟李沐学AI」发布。下表沿用原视频的讲次与分集编号。[课程主页与课件](https://courses.d2l.ai/zh-v2/)

| 本地单元 | 讲次 | 原视频与分集 |
| --- | --- | --- |
| Unit 1、3 | 04 数据操作 + 数据预处理 | [P1 数据操作](https://www.bilibili.com/video/BV1CV411Y7i4/?p=1) · [P2 数据操作实现](https://www.bilibili.com/video/BV1CV411Y7i4/?p=2) · [P3 数据预处理实现](https://www.bilibili.com/video/BV1CV411Y7i4/?p=3) |
| Unit 4 | 05 线性代数 | [P1 线性代数](https://www.bilibili.com/video/BV1eK4y1U7Qy/?p=1) · [P2 线性代数实现](https://www.bilibili.com/video/BV1eK4y1U7Qy/?p=2) |
| Unit 4 | 06 矩阵计算 | [P1 矩阵计算](https://www.bilibili.com/video/BV1eZ4y1w7PY/?p=1) |
| Unit 5 | 07 自动求导 | [P1 自动求导](https://www.bilibili.com/video/BV1KA411N7Px/?p=1) · [P2 自动求导实现](https://www.bilibili.com/video/BV1KA411N7Px/?p=2) |
| Unit 6 | 08 线性回归 + 基础优化算法 | [P1 线性回归](https://www.bilibili.com/video/BV1PX4y1g7KC/?p=1) · [P2 基础优化算法](https://www.bilibili.com/video/BV1PX4y1g7KC/?p=2) · [P3 从零实现](https://www.bilibili.com/video/BV1PX4y1g7KC/?p=3) · [P4 简洁实现](https://www.bilibili.com/video/BV1PX4y1g7KC/?p=4) |
| Unit 7 | 09 Softmax 回归 + 损失函数 + 图片分类数据集 | [P1 Softmax 回归](https://www.bilibili.com/video/BV1K64y1Q7wu/?p=1) · [P2 损失函数](https://www.bilibili.com/video/BV1K64y1Q7wu/?p=2) · [P3 图片分类数据集](https://www.bilibili.com/video/BV1K64y1Q7wu/?p=3) · [P4 从零实现](https://www.bilibili.com/video/BV1K64y1Q7wu/?p=4) · [P5 简洁实现](https://www.bilibili.com/video/BV1K64y1Q7wu/?p=5) |
| Unit 7 | 10 多层感知机 + 代码实现 | [P1 感知机](https://www.bilibili.com/video/BV1hh411U7gn/?p=1) · [P2 多层感知机](https://www.bilibili.com/video/BV1hh411U7gn/?p=2) · [P3 代码实现](https://www.bilibili.com/video/BV1hh411U7gn/?p=3) |
| Unit 8 | 16 PyTorch 神经网络基础（保存与加载的辅助参考） | [P4 读写文件](https://www.bilibili.com/video/BV1AK4y1P7vs/?p=4) |

## 数据集与补充参考

| 资料 | 作者或发布方 | 笔记中的用途 | 链接 |
| --- | --- | --- | --- |
| Fashion-MNIST（2017） | Han Xiao、Kashif Rasul、Roland Vollgraf（Zalando Research） | Unit 2、7–9 的服饰图像分类数据。官方提供 60,000 张训练图片和 10,000 张测试图片。项目从官方训练集划出 10,000 张作验证 | [原始仓库](https://github.com/zalandoresearch/fashion-mnist) · [数据集论文](https://arxiv.org/abs/1708.07747) |
| `house_tiny.csv` | Unit 3 Notebook 根据 D2L 2.2 生成 | 演示表格缺失值、类别编码和张量转换 | [本地示例数据](notes/Unit3_Data_Preprocessing/data/house_tiny.csv) |
| Machine Learning Crash Course · Fairness: Evaluating for bias | Google for Developers | Unit 7 按子组评估模型表现的参考 | [官方课程页面](https://developers.google.com/machine-learning/crash-course/fairness/evaluating-for-bias) |
| Open Images V7 | Google Research 的 Open Images 团队 | Unit 7 模型选择笔记中用于说明大型图像数据集规模的例子 | [官方项目页面](https://storage.googleapis.com/openimages/web/index.html) |

---

# Phase 0 Course Resources

This page lists the resources used for instruction, experiments, and assessment in the PyTorch and deep learning fundamentals phase and maps them to Units 1–9. [Phase 0 Completion Report](Phase_0_Completion_Report.md) · [SWeU Learning Resources by Phase](<../../SWeU 各阶段学习资料清单.md>)

## Textbook

**Dive into Deep Learning** was written by Aston Zhang, Zachary C. Lipton, Mu Li, and Alexander J. Smola. The table follows the section numbering of the Chinese second edition and refers to the PyTorch implementations of the code examples. [Textbook website](https://zh.d2l.ai/)

| Unit | Topic | Textbook sections |
| --- | --- | --- |
| Unit 1 | Tensors and data manipulation | [2.1 Data Manipulation](https://zh.d2l.ai/chapter_preliminaries/ndarray.html) |
| Unit 3 | Missing values, categorical variables, and conversion to tensors | [2.2 Data Preprocessing](https://zh.d2l.ai/chapter_preliminaries/pandas.html) |
| Unit 4 | Vectors, matrices, and tensor operations | [2.3 Linear Algebra](https://zh.d2l.ai/chapter_preliminaries/linear-algebra.html) |
| Unit 5 | Computational graphs and automatic differentiation | [2.5 Automatic Differentiation](https://zh.d2l.ai/chapter_preliminaries/autograd.html) |
| Unit 6 | Linear regression, mean squared error, and the training loop | [3.1 Linear Regression](https://zh.d2l.ai/chapter_linear-networks/linear-regression.html) · [3.2 Implementation from Scratch](https://zh.d2l.ai/chapter_linear-networks/linear-regression-scratch.html) · [3.3 Concise Implementation](https://zh.d2l.ai/chapter_linear-networks/linear-regression-concise.html) |
| Unit 7 | Softmax regression, cross-entropy, and image classification | [3.4 Softmax Regression](https://zh.d2l.ai/chapter_linear-networks/softmax-regression.html) · [3.5 Image Classification Dataset](https://zh.d2l.ai/chapter_linear-networks/image-classification-dataset.html) · [3.6 Implementation from Scratch](https://zh.d2l.ai/chapter_linear-networks/softmax-regression-scratch.html) · [3.7 Concise Implementation](https://zh.d2l.ai/chapter_linear-networks/softmax-regression-concise.html) |
| Unit 7 | Multilayer perceptrons and backpropagation | [4.1 Multilayer Perceptrons](https://zh.d2l.ai/chapter_multilayer-perceptrons/mlp.html) · [4.2 Implementation from Scratch](https://zh.d2l.ai/chapter_multilayer-perceptrons/mlp-scratch.html) · [4.3 Concise Implementation](https://zh.d2l.ai/chapter_multilayer-perceptrons/mlp-concise.html) · [4.7 Forward Propagation, Backward Propagation, and Computational Graphs](https://zh.d2l.ai/chapter_multilayer-perceptrons/backprop.html) |
| Unit 7 | Model selection, regularization, initialization, and distribution shift | [4.4 Model Selection, Underfitting, and Overfitting](https://zh.d2l.ai/chapter_multilayer-perceptrons/underfit-overfit.html) · [4.5 Weight Decay](https://zh.d2l.ai/chapter_multilayer-perceptrons/weight-decay.html) · [4.6 Dropout](https://zh.d2l.ai/chapter_multilayer-perceptrons/dropout.html) · [4.8 Numerical Stability and Model Initialization](https://zh.d2l.ai/chapter_multilayer-perceptrons/numerical-stability-and-init.html) · [4.9 Environment and Distribution Shift](https://zh.d2l.ai/chapter_multilayer-perceptrons/environment.html) |
| Unit 8 | Saving and loading tensors and model parameters | [5.5 Reading and Writing Files](https://zh.d2l.ai/chapter_deep-learning-computation/read-write.html) |

## Official PyTorch Tutorials and Documentation

**Learn the Basics** is PyTorch's introductory tutorial series. Its credited authors are Suraj Subramanian, Seth Juarez, Cassie Breviu, Dmitry Soshnikov, and Ari Bornstein. [Tutorial index](https://docs.pytorch.org/tutorials/beginner/basics/intro.html)

| Unit | Topic | Tutorials |
| --- | --- | --- |
| Unit 1 | Tensor creation, shapes, data types, and devices | [Tensors](https://docs.pytorch.org/tutorials/beginner/basics/tensorqs_tutorial.html) |
| Unit 2 | Datasets, batch loading, and transforms | [Datasets & DataLoaders](https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html) · [Transforms](https://docs.pytorch.org/tutorials/beginner/basics/transforms_tutorial.html) |
| Unit 5 | `torch.autograd`, gradients, and computational graphs | [Automatic Differentiation with `torch.autograd`](https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html) |
| Units 6–7 | Training loops, backpropagation from the loss, and optimizers | [Optimizing Model Parameters](https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html) |
| Unit 7 | Building a classification network with `nn.Module` | [Build the Neural Network](https://docs.pytorch.org/tutorials/beginner/basics/buildmodel_tutorial.html) |
| Unit 8 | Saving, loading, and inference | [Save and Load the Model](https://docs.pytorch.org/tutorials/beginner/basics/saveloadrun_tutorial.html) |
| Unit 9 | Reviewing the workflow after implementing it independently | [Quickstart](https://docs.pytorch.org/tutorials/beginner/basics/quickstart_tutorial.html) |

| Resource | Publisher | Use in the notes | Link |
| --- | --- | --- | --- |
| `torch` API Reference (2.14) | PyTorch | Reference for tensor creation and operations in Unit 1 | [Official API documentation](https://docs.pytorch.org/docs/2.14/torch.html) |
| Training with PyTorch | PyTorch | Unit 2 refers to the example that uses `train=False` to create `validation_set`. This argument selects the official Fashion-MNIST test set | [Official tutorial and video](https://docs.pytorch.org/tutorials/beginner/introyt/trainingyt.html) |
| `torchvision.datasets.FashionMNIST` | TorchVision | Units 2 and 7–9 use this API to load the official training and test sets | [Official API documentation](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.FashionMNIST.html) |

## Course Videos

Mu Li teaches **Dive into Deep Learning v2** and publishes it on his Bilibili channel, 跟李沐学AI. The table follows the lecture and part numbers of the original videos. [Course website and slides](https://courses.d2l.ai/zh-v2/)

| Unit | Lecture | Original video parts |
| --- | --- | --- |
| Units 1 and 3 | 04 Data Manipulation + Data Preprocessing | [P1 Data Manipulation](https://www.bilibili.com/video/BV1CV411Y7i4/?p=1) · [P2 Implementing Data Manipulation](https://www.bilibili.com/video/BV1CV411Y7i4/?p=2) · [P3 Implementing Data Preprocessing](https://www.bilibili.com/video/BV1CV411Y7i4/?p=3) |
| Unit 4 | 05 Linear Algebra | [P1 Linear Algebra](https://www.bilibili.com/video/BV1eK4y1U7Qy/?p=1) · [P2 Implementing Linear Algebra](https://www.bilibili.com/video/BV1eK4y1U7Qy/?p=2) |
| Unit 4 | 06 Matrix Calculus | [P1 Matrix Calculus](https://www.bilibili.com/video/BV1eZ4y1w7PY/?p=1) |
| Unit 5 | 07 Automatic Differentiation | [P1 Automatic Differentiation](https://www.bilibili.com/video/BV1KA411N7Px/?p=1) · [P2 Implementing Automatic Differentiation](https://www.bilibili.com/video/BV1KA411N7Px/?p=2) |
| Unit 6 | 08 Linear Regression + Basic Optimization Algorithms | [P1 Linear Regression](https://www.bilibili.com/video/BV1PX4y1g7KC/?p=1) · [P2 Basic Optimization Algorithms](https://www.bilibili.com/video/BV1PX4y1g7KC/?p=2) · [P3 Implementation from Scratch](https://www.bilibili.com/video/BV1PX4y1g7KC/?p=3) · [P4 Concise Implementation](https://www.bilibili.com/video/BV1PX4y1g7KC/?p=4) |
| Unit 7 | 09 Softmax Regression + Loss Functions + Image Classification Dataset | [P1 Softmax Regression](https://www.bilibili.com/video/BV1K64y1Q7wu/?p=1) · [P2 Loss Functions](https://www.bilibili.com/video/BV1K64y1Q7wu/?p=2) · [P3 Image Classification Dataset](https://www.bilibili.com/video/BV1K64y1Q7wu/?p=3) · [P4 Implementation from Scratch](https://www.bilibili.com/video/BV1K64y1Q7wu/?p=4) · [P5 Concise Implementation](https://www.bilibili.com/video/BV1K64y1Q7wu/?p=5) |
| Unit 7 | 10 Multilayer Perceptrons + Code Implementation | [P1 Perceptrons](https://www.bilibili.com/video/BV1hh411U7gn/?p=1) · [P2 Multilayer Perceptrons](https://www.bilibili.com/video/BV1hh411U7gn/?p=2) · [P3 Code Implementation](https://www.bilibili.com/video/BV1hh411U7gn/?p=3) |
| Unit 8 | 16 PyTorch Neural Network Basics (supplementary reference for saving and loading) | [P4 Reading and Writing Files](https://www.bilibili.com/video/BV1AK4y1P7vs/?p=4) |

## Datasets and Supplementary References

| Resource | Author or publisher | Use in the notes | Link |
| --- | --- | --- | --- |
| Fashion-MNIST (2017) | Han Xiao, Kashif Rasul, and Roland Vollgraf (Zalando Research) | Units 2 and 7–9 use this dataset for clothing image classification. The dataset provides 60,000 official training images and 10,000 official test images. The project sets aside 10,000 images from the official training set for validation | [Original repository](https://github.com/zalandoresearch/fashion-mnist) · [Dataset paper](https://arxiv.org/abs/1708.07747) |
| `house_tiny.csv` | Generated in the Unit 3 notebook based on D2L Section 2.2 | Demonstrates handling missing values in tabular data, encoding categorical variables, and converting to tensors | [Local example data](notes/Unit3_Data_Preprocessing/data/house_tiny.csv) |
| Machine Learning Crash Course · Fairness: Evaluating for bias | Google for Developers | Reference for evaluating model performance by subgroup in Unit 7 | [Official course page](https://developers.google.com/machine-learning/crash-course/fairness/evaluating-for-bias) |
| Open Images V7 | Google Research's Open Images team | An example in the Unit 7 model selection notes that illustrates the scale of large image datasets | [Official project page](https://storage.googleapis.com/openimages/web/index.html) |
