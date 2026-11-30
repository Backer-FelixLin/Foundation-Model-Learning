# SWeU Phase 0 完成报告

**核查日期** 2026-11-28  
**阶段** Phase 0 · PyTorch 与深度学习基础，与 The Stars 共用

**Phase 0 已完成，正式验收通过。** 2026-11-28，TheStars 本地 Codex 对话「整理Phase 0学习资料」确认 Unit 9 的三个验收小步均已通过。SWeU 按计划承接这次共享验收。标准训练与验证循环、Fashion-MNIST MLP、学习曲线、最终测试、模型恢复与推理均有产物支持。**Phase 1 · Automatic Differentiation 尚未启动。**

核查范围为 SWeU 的计划书、资料清单及 `Path/01_pytorch_basics/` 内的 20 个 Notebook、6 个 Python 脚本、数据、图片、模型权重和保存输出。另查阅了 The Stars 共享计划、产物索引、实验记录模板和 TheStars 本地 Codex 的 Unit 9 验收对话。本文的单元格编号从 1 起算，包含 Markdown 单元格。证据路径相对于本报告所在的项目根目录。验收对话的定位信息见第 7 节。[SWeU 计划书](<SWeU 基础模型研究学习计划书 v1.1fixed.md>) · [各阶段学习资料清单](<SWeU 各阶段学习资料清单.md>) · [The Stars 共享计划](../TheStars/Path/00_notes/phase_0_plan.md)

## 1. Phase 0 实际学习内容

| 单元 | 笔记、代码与输出所覆盖的知识点 |
| --- | --- |
| Unit 1 张量 | 从列表、NumPy、已有张量、常量、区间和不同随机分布创建张量。检查 `shape`、`dtype`、`device`，用随机种子控制抽样。索引、切片、原地赋值、`reshape`、转置、`permute`、`squeeze`、`unsqueeze`、`cat` 与 `stack`。逐元素运算、广播、`where`、`exp/log/sqrt`、维度聚合与 `keepdim`、极值与索引、`matmul/mm/bmm`、批量仿射计算 `X @ W + b`。初步接触 Sigmoid、Softmax、CPU/CUDA 设备选择、评估和保存。 |
| Unit 2 数据集与加载器 | 样本、特征、标签和批次。内置 Fashion-MNIST、索引取样本及图像可视化、自定义 Dataset 的 `__init__`、`__len__`、`__getitem__`，CSV 标签和图像读取，输入与标签变换。DataLoader 的迭代、拼批后的 `[B,1,28,28]` 和 `[B]`、shuffle、尾批、`drop_last`，官方训练集与测试集。用 `Compose`、`ToImage`、`ToDtype(..., scale=True)` 将灰度图转为浮点张量。 |
| Unit 3 数据预处理 | 用 pandas 读 CSV，以 `iloc` 拆分输入和目标。认识缺失值删除与填补，实际对数值列做均值填补，对分类列用 `get_dummies(dummy_na=True)` 给缺失状态单独编码，再转 NumPy 和 Tensor。 |
| Unit 4 最小数学补充 | 标量、向量、矩阵、张量及轴的含义。逐元素乘法、点积与矩阵乘法及其形状推导，L1/L2 向量范数。导数、偏导数、梯度方向、复合函数与链式法则。 |
| Unit 5 PyTorch Autograd | `requires_grad`、动态计算图、`grad_fn`、叶子与非叶子、`.grad` 和 `retain_grad()`。反向传播后中间量的释放、`retain_graph`、重新前向、梯度累积与清零。非标量输出的 sum、mean、上游权重及向量–雅可比乘积。`detach()`、`no_grad()`、条件与循环的实际执行路径。`autograd.grad(create_graph=True)`、二阶导数、正弦导数绘图。含 logits 的二元交叉熵示例串起参数、损失和梯度。 |
| Unit 6 线性回归与训练循环 | 回归、权重偏置、多特征仿射模型、残差、MSE 与半平方损失，高斯噪声与最大似然。学习率、梯度下降、小批量 SGD、step/epoch、解析解与迭代优化、向量化。用已知参数合成数据，用形状断言阻止 `[B,1]` 和 `[B]` 静默广播。手写参数与 SGD，再用 `TensorDataset`、`DataLoader`、`nn.Linear`、`nn.MSELoss` 和优化器实现，固定初始值和数据顺序比较学习率。 |
| Unit 7 分类基础 | 类别索引与 one-hot、logits、类别轴、argmax、Softmax、交叉熵、信息量与熵、负对数似然。手推平均交叉熵对 logits 的梯度，核对 `(softmax − one_hot)/B`，用大 logits 检查数值稳定性。Fashion-MNIST 张量展平，训练、验证、测试划分，样本加权的损失与准确率。手写线性分类器及 `Flatten + Linear` 框架版。 |
| Unit 7 多层感知机 | 感知机、线性可分性与 XOR。隐藏层、宽度、深度、参数量、非线性，ReLU/Sigmoid/Tanh 及局部导数。两层 MLP 的前向和链式法则，手推小例子的反向结果，用 PyTorch 核对中间梯度。手写张量版与 `nn.Module` 版，`forward`、层注册、参数访问、设备一致性，权重转置和单批前向、梯度、更新对照。 |
| Unit 7 模型选择与项目收尾 | i.i.d.、训练误差与泛化误差、验证选择、K 折、模型复杂度、多项式欠拟合/过拟合、数据量。L2 惩罚和 SGD 权重衰减、偏置参数组、评估损失口径、高斯先验解释。手写与框架 Dropout、掩码、缩放、训练/评估行为和不确定性概念。梯度消失与爆炸、连乘、激活饱和、对称性破除、默认/Xavier/Kaiming 初始化、fan-in/fan-out、方差与平均平方。协变量/标签/概念偏移、重要性加权、域分类器、混淆矩阵估计类别比例及假设。批量与在线学习、探索和利用、老虎机/控制/强化学习入门，群体表现、误报漏报代价、反馈循环、责任与透明度。实践包括单变量 Dropout 对照、预定选择规则、最终测试与错分分析。 |
| Unit 8 保存、加载与推理 | 模型结构、权重、配置和日志的用途，`state_dict` 的命名、形状及浅拷贝，`detach().cpu().clone()` 保存快照。参数字典、带配置的 checkpoint 与整个模型对象的保存方式。CPU 映射、`weights_only=True`、按同结构严格加载、切换评估模式、关闭梯度、固定输入和 logits 容差。单样本增添 batch 轴、与训练预处理一致、Softmax 和类别映射。 |
| Unit 9 最终验收 | 复用既定数据划分，取互斥的训练/验证子集，创建未训练模型。独立编写单轮训练与评估函数，逐批更新并按全部样本聚合指标，核对更新次数和权重变化。综合问答复核了尾批形状、交叉熵归约、梯度与更新、评估模式、样本加权、验证选择与独立测试、模型恢复与单样本预测。 |

本地内容与资料清单中的 D2L 2.1、2.3、2.5、第 3 章和第 4 章对得上，另有 D2L 2.2 数据预处理，并有与 PyTorch Learn the Basics、D2L 5.5 相应的练习。李沐 08、09、10 所列主题有笔记和实验对应。Unit 9 的作答、订正和复核可在 TheStars 的验收对话中定位。整阶段的逐讲授课范围仍以本地笔记和产物可见的内容为据。具体来源见第 7 节。[各阶段学习资料清单](<SWeU 各阶段学习资料清单.md>)

## 2. 计划书验收标准核对

| 条款 | 核查结果 | 依据 |
| --- | --- | --- |
| SWeU §1、§2 · 交付标准 PyTorch 训练与验证循环 | 产物符合 | Unit 7 完成全量训练与验证。Unit 9 第 6 格定义并使用自己的 `gate_train_one_epoch` 和 `gate_evaluate`，复用的是模型和数据划分，两个核心函数都有完整实现。 |
| SWeU §1、§2 · 完成 MLP 分类并保留训练/验证曲线 | 产物符合 | Unit 7 有手写张量版与框架版 MLP，另有固定设置的 A/B 对照。第 23 格留存两组逐轮指标，第 26 格为四张训练/验证曲线，第 33 格是选择 A 后的官方测试结果。 |
| SWeU §1、§2 · 不看教程写出并解释 `zero_grad → forward → loss → backward → step` | 通过共享验收 | TheStars 对话记录了凭记忆完成、暂不翻阅旧代码的要求，以及学习者提交的核心函数和对五步流程的解释。原验收复核后判定通过。Unit 9 第 6 格是独立实现，第 8 格记录 3 轮、24 次更新和非零权重变化。 |
| The Stars 共享计划 · Tensor、Autograd、手写回归、MLP、保存加载与推理 | 五项实践均有产物 | Unit 1–8 可定位对应练习。Unit 8 后半部分的加载路径可单独使用，第 47–65 格留存严格加载、固定输入对比和单样本预测。 |
| The Stars 共享计划 · 解释训练、验证、测试与推理的区别 | 综合理解检查通过 | 学习者说明了反向传播和参数更新的分工、正常验证的评估模式和梯度设置、测试集应独立于调参，以及单样本的类别轴和类别映射。平均交叉熵的形状经追问答对，原验收随后确认综合理解通过。 |
| The Stars 共享计划 · 至少一份简短实验记录 | 已有成稿，环境字段可追溯 | Unit 7 项目收尾第 38 格（整理日期 2026-11-26）含问题、假设、设置、过程、结果、错分分析和下一步。正文软件版本仍有占位符，第 39 格分别打印 Python 3.12.3、PyTorch 2.14.0+cpu 和 torchvision 0.29.0+cpu。版本输出可引用，训练运行的独立环境快照未随日志保存。 |
| SWeU §12 · 实验记录与数据治理 | 主要字段可核对，记录尚有缺项 | 已记录 CPU/float32、数据划分、种子、参数量、训练轮数与步数、曲线和失败个例。未见 CPU 型号、实测训练耗时、数据来源与许可的专门记录、跨集合按内容去重报告。划分索引不重叠的断言验证了索引互斥。 |

表中 Unit 7 的单元格编号指项目收尾 Notebook。闭卷要求、学习者的书面解释和验收结论见 TheStars 本地 Codex 对话「整理Phase 0学习资料」2026-11-28 的记录，三步复核摘要见第 5 节。[分类与 MLP 项目收尾 Notebook](<Path/01_pytorch_basics/Unit7_Classification_Fundamentals&MLP_Project/4_分类与MLP项目收尾.ipynb>) · [SWeU 计划书 §1、§2、§12](<SWeU 基础模型研究学习计划书 v1.1fixed.md>) · [共享计划的最终验收](../TheStars/Path/00_notes/phase_0_plan.md#剩余步骤-4最终验收) · [共享实验记录模板](../TheStars/Path/reports/research_notebook_template.md)

## 3. 核心实验代码正确性与完整性

20 个 Notebook 通过格式校验，229 个非空代码单元格与 6 个脚本通过 Python 语法编译检查。29 张内嵌 PNG 和 2 张独立 PNG 通过完整性检查，并核对了 A/B 曲线与错分图内容。当前审查用的 Python 环境导入 PyTorch 时遇到 `c10.dll` 初始化错误。训练代码依据源码与保存输出审查，现有权重另用 NumPy 做只读前向核验。

| 代码 | 核查结论 |
| --- | --- |
| Unit 5 Autograd | 标量、向量、保留非叶子梯度、梯度累积、二阶导数和 `detach/no_grad` 的写法与对应题意一致。主笔记第二次不保留图的 `backward()` 是专门展示错误的片段。两个 `autograd_demo` Notebook 保留代码与部分书面回答，当前副本没有保存执行输出，正弦图及 `Autograd_Lab` 的输出另有留档。 |
| Unit 6 手写与框架回归 | 标签统一为 `[B,1]`，单批先取平均半平方损失，手写 SGD 在 `no_grad()` 中更新和清零，更新时无需再除批大小。框架版用 `MSELoss()/2`，与手写损失口径一致。学习率对照每组均重建模型与优化器，复制同一初值并重置独立的打乱生成器。 |
| Unit 7 分类与 MLP | 前向返回原始 logits，平均交叉熵接收整数标签，Softmax 用于解释预测。手写与框架权重按 `nn.Linear` 的布局转置；保存输出核对了同批前向、梯度及一步更新。A/B 训练切到 `train()`，训练与验证指标都在 `eval()` 和 `no_grad()` 下统计。未加类别权重的平均交叉熵乘本批样本数后累加，准确率累计命中数。单批探针保存了参数训练后变化、评估前后不变的结果。 |
| Unit 7 模型选择 | A/B 共享拆分、初值、批序、SGD 参数与预算。选定模型的代码直接引用 A，与这次保存结果和预定的第 10 轮规则一致。代码未实现根据任意新结果自动选择 A/B，改变设置重跑后需要重新根据验证指标判断。正式测试代码只评估已选模型。 |
| Unit 8、9 的 `module_A.py` | 两份脚本字节一致。导入时定义模型和函数，读取数据和训练由显式调用触发。结构、初始化、数据加载、训练循环及指标与 A 组一致。模块用 `__file__` 定位同项目的 Unit 2 数据。评估函数的约定为非空加载器和未加权的 batch mean 交叉熵，现有运行满足条件。 |
| Unit 8 模型保存与恢复 | 保存独立 CPU 参数副本、结构配置、预处理、类别顺序、训练摘要和参考张量。加载检查结构并启用 `strict=True`。后半段从磁盘加载可独立于训练单元运行，执行编号重置与新会话步骤一致。该权重支持恢复推理，文件没有保存优化器状态、训练随机状态或完整曲线。 |
| Unit 9 最终验收 | 训练每批执行五步并统计更新数。1,000 个训练样本分成 8 批，尾批 104 个。250 个验证样本为 128 + 122，代码将每批平均损失按样本数还原后汇总。评估没有参数更新步骤。三轮的预期更新数为 24，与第 8 格实际日志相符。 |

以下是影响复现或理解的具体问题。

- Unit 7 项目收尾的数据路径、Unit 8 的模块与 checkpoint 路径、Unit 9 的模块路径，指向 `I:\TheOhioStateUniversity\TheStars\01_pytorch_basics\`。当前机器对应文件可读。SWeU 与该路径下的项目收尾、保存/加载、最终验收 Notebook、两份模块、A 组权重及四份原始 IDX 的 SHA-256 一致。迁移到仅有 SWeU 的目录时，这些绝对路径会失效。Unit 7 早期 demo 的相对路径另依赖从 Unit 7 目录运行。
- Unit 1 张量 Notebook 第 51、54 格留下未定义 `model` 的 `NameError`。Unit 2 的 `DataLoader.ipynb` 第 11 格将 `Dataset` 当作加载器传入 `batch_size`，其余片段也依赖前置变量和导入。Unit 6 主笔记第 73 格使用了示意变量 `targets`。这些讲解片段不能直接按「全部运行」作为验收入口，对应实作见 Unit 2 的 PyTorch 数据 Notebook、Unit 6 的独立 demo 和 Unit 8。
- Unit 6 手写笔记用 `torch.randperm`，demo 用未显式设种子的 `random.shuffle`，两者的回归日志和拟合参数略有出入。独立的学习率对照使用显式种子 123，能把打乱顺序固定在该对照内部。
- Unit 7 模型选择第 76 格的文字将真实 B 被预测为 B 写成了 20%。同格计数表和矩阵均为 80%，随后的求解使用了正确的 0.8。
- `CodeCellGetter.py` 是提取代码格的辅助脚本，目标 Notebook 已存在时会退出。激活曲线辅助脚本使用 Windows Arial 字体路径，图像结果已保存。Unit 2 的 `lab_dataset_and_data_loader.py` 是文字式练习记录。空的 `test.ipynb` 无运行证据。

## 4. 已掌握与尚未确认的能力

### 已有实践证据的能力

- 操作张量形状、索引、广播、批量矩阵乘法与设备属性，能组织图像小批次，检查图片、标签和模型输出的形状及类型。
- 处理小型表格的缺失值和分类特征。简单导数与梯度累积有练习代码和书面解释，正弦导数图、叶子参数梯度和 MLP 单批更新有保存输出，展示了对 PyTorch 梯度流及参数更新的应用。
- 实现手写线性回归与 SGD，使用框架训练线性分类和多层感知机。能比较手写与框架前向，在相同输入上核对梯度与一步更新，并用带尾批的加载器统计全体样本指标。
- 在给定数据和模型准备代码后，凭记忆独立编写训练与验证的核心函数。Unit 9 验收中能解释每批清梯度、前向得 logits、计算损失、反向传播和参数更新的关系，以及评估模式与梯度记录各自的作用。
- 区分数据划分的实际用途。固定初值、批序和训练预算做学习率、Dropout 对照，按约定的验证指标选模型，用保留的测试集评估，能记录错分并说明单次实验结论的范围。
- 保存参数与推理所需元数据，按相同结构恢复，在固定样本上检查完整 logits，并对单张图片输出类别和 Softmax 概率。

### 尚未确认的能力

- 将 Dataset、自定义预处理和设备管理迁移到新的文件数据或 GPU 环境。现存正式训练在 CPU 上，真实文件自定义 Dataset 主要保留了定义示例。
- 独立执行 K 折、真实分布偏移适配、多种子统计或完整类别级错误分析。这些概念已有笔记或小例子，本次 A/B 记录仅覆盖单一拆分和一套随机设置。
- 优化器状态恢复并连续续训。Unit 8 的实践覆盖模型恢复与推理。
- 编写独立的自动微分引擎及对其实现做数值梯度检验。Unit 5 与 Unit 7 已有使用 PyTorch Autograd 的练习及小例子的反向推导，这是 Phase 1 的已有基础。

## 5. 已有实验、模型与训练结果

### 张量、数据与自动微分

- Tensor 笔记保存了重塑、归约、条件选择和矩阵乘法的输出。Fashion-MNIST 加载练习保存 `[64,1,28,28]` 图片和 `[64]` 标签的批次及可视化。两套原始 IDX 的文件头与长度吻合，官方训练 60,000 条、测试 10,000 条，图为 28×28，标签覆盖 0–9，四个 gzip 解压结果与本地原始文件一致。
- 表格练习的房间数缺失值以均值 3 填补，`Alley_Pave`、`Alley_nan` 编码后得到 `[4,3]` 输入和 `[4]` 目标，记录为 float64。
- Autograd 有 201 个点的 `sin(x)` 与导数图，以及二元交叉熵示例的 `w.grad`、`b.grad` 输出。标量、向量、累积、加权、切断路径、二阶导数的代码与题解也有保留。共享计划记载 2026-10-18 当时的 Autograd 教学验收通过，本地可直接查看的运行输出见 `Autograd_Lab.ipynb` 和正弦图。 [Autograd 实验](<Path/01_pytorch_basics/Unit5_Autograd/Autograd_Lab.ipynb>) · [正弦导数图](<Path/01_pytorch_basics/Unit5_Autograd/sin_autograd_derivative.png>) · [共享计划](../TheStars/Path/00_notes/phase_0_plan.md)

### 线性回归与学习率对照

使用 1,000 条双特征合成数据，真实 `w=[2.0,-3.4]`、`b=4.2`，高斯噪声标准差 0.01。batch 128、8 批/轮、30 轮。手写版 `lr=0.03` 的 demo 半平方损失从第 1 轮 9.960233 到第 30 轮 0.000066，拟合 `w≈[1.9965,-3.3969]`、`b≈4.1968`。主笔记手写版分别得到 `[1.9966,-3.3968]`、4.1967，显示的最终损失同为 0.000066。框架版最终损失为 `6.61074446e-5`，用同一预测比较两种损失实现的断言通过。逐元素 Python 循环与向量相加结果一致，单次 CPU 计时约 0.1146 秒与 `8.16e-5` 秒。[线性回归 Notebook](<Path/01_pytorch_basics/Unit6_Linear_Regression_and_the_Training_Loop/线性回归与训练循环.ipynb>) · [独立回归 demo](<Path/01_pytorch_basics/Unit6_Linear_Regression_and_the_Training_Loop/LinearRegressionNTrainingLoop_demo1.ipynb>)

| SGD 学习率 | 共同初始损失 | 30 轮后平均半平方损失 |
| ---: | ---: | ---: |
| 0.003 | 15.87874031 | 3.99188280 |
| 0.03 | 15.87874031 | 0.00006623 |
| 0.3 | 15.87874031 | 0.00004992 |

### 分类、MLP 与模型选择的小实验

| 实验 | 留存结果 |
| --- | --- |
| Softmax/交叉熵与尾批 | Softmax 与 one-hot 的解析梯度核对一致，大 logits 示例的交叉熵为 1000.0。5 个样本按 4+1 拼批时，样本加权平均 CE 为 1.039545，准确率 60%，与一次计算一致。 |
| 手写与框架线性分类 | `784→10`，7,850 个参数。训练 10 轮，两版保存的末轮训练 CE 0.4315、准确率 85.3%，验证 CE 0.4587、准确率 84.4%。保留数据形状、训练曲线与预测/错分图。 |
| 手写与框架 MLP | `784→256→10`、ReLU、203,530 个参数。手写单批更新使损失从 2.302316 降至 2.290995，另外的同批对照通过前向、梯度和一步更新断言。末轮手写版训练 CE/准确率约 0.339020/87.758%，验证 0.369737/86.59%。框架版为 0.337401/87.758% 与 0.367922/86.64%。 |
| L2 与权重衰减 | 小型线性模型中，显式 L2 与 SGD `weight_decay` 的权重、偏置在一步后吻合，权重约 `[0.9800,-1.9267]`，偏置约 0.5167。 |
| 手写 Dropout | 端点、形状和梯度断言有保存输出。`p=0.25` 对固定值 6 的 100,000 个位置抽样，实际丢弃率约 24.893%，输出均值约 6.00856。手写与框架版在 eval 模式的同权重 MLP 输出差为 0。 |
| 梯度尺度与初始化 | 有标量连乘、Sigmoid 导数图、随机矩阵连乘及八层 ReLU 初始化对比。小/大正态、Xavier、Kaiming 对应的输入梯度均方约为 `5.88e-21`、`5.88e11`、`2.09e-3`、0.535。 |
| 标签偏移加权 | 代码例的估计目标类别比例为 `[0.3,0.7]`，类别权重为 `[0.6,1.4]`。同一批 logits 普通平均 CE 1.126928，加权后为 1.526928，并观察到相应的梯度倍数。 |

主要数值见 [分类 demo](<Path/01_pytorch_basics/Unit7_Classification_Fundamentals&MLP_Project/Classification_demo.ipynb>)、[MLP demo](<Path/01_pytorch_basics/Unit7_Classification_Fundamentals&MLP_Project/MLP_demo.ipynb>) 和 [模型选择 Notebook](<Path/01_pytorch_basics/Unit7_Classification_Fundamentals&MLP_Project/3_模型选择.ipynb>)。demo 与相应讲解 Notebook 重复出示的输出属于同一证据。

### Fashion-MNIST 项目 A/B 与最终测试

正式对照使用 `Flatten → Linear(784,256) → ReLU → Dropout(p) → Linear(256,10)`，共 203,530 个参数。官方训练集按 50,000/10,000 划分，官方测试集 10,000 条。CPU/float32，ToTensor，batch 128，SGD `lr=0.1`、无 momentum/weight decay。划分、初始化种子为 42，加载器种子为 123，每组训练前设随机种子 2026。每组从相同初始参数出发，10 轮各 3,910 步。变因是 A 组 `p=0`、B 组 `p=0.2`。

| 轮次 | A 训练 CE | A 训练准确率 | A 验证 CE | A 验证准确率 | B 训练 CE | B 训练准确率 | B 验证 CE | B 验证准确率 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.5728 | 80.26% | 0.5848 | 79.99% | 0.5758 | 80.28% | 0.5874 | 79.91% |
| 2 | 0.4851 | 82.76% | 0.4995 | 82.25% | 0.4825 | 82.83% | 0.4960 | 82.18% |
| 3 | 0.4457 | 84.20% | 0.4678 | 83.24% | 0.4405 | 84.38% | 0.4615 | 83.44% |
| 4 | 0.4031 | 86.01% | 0.4225 | 85.29% | 0.4023 | 85.99% | 0.4210 | 85.17% |
| 5 | 0.4136 | 85.14% | 0.4306 | 84.68% | 0.4031 | 85.60% | 0.4195 | 84.95% |
| 6 | 0.3868 | 86.19% | 0.4077 | 85.12% | 0.3789 | 86.50% | 0.3987 | 85.42% |
| 7 | 0.3593 | 87.17% | 0.3823 | 86.35% | 0.3544 | 87.44% | 0.3755 | 86.37% |
| 8 | 0.3578 | 87.18% | 0.3803 | 86.61% | 0.3522 | 87.26% | 0.3739 | 86.59% |
| 9 | 0.3543 | 87.31% | 0.3884 | 86.06% | 0.3439 | 87.60% | 0.3754 | 86.27% |
| 10 | 0.3374 | 87.76% | 0.3679 | 86.64% | 0.3416 | 87.51% | 0.3718 | 86.28% |

第 10 轮 A 的验证准确率高 0.36 个百分点，验证 CE 也更低，按预定规则选 A。第 10 轮 A 的验证 CE 精确到 6 位为 **0.367922**。选定模型在官方测试集上的 CE 为 **0.393803**，准确率 **85.88%（8,588/10,000）**。B 的官方测试没有记录。本次单种子对照支持在此设置及预算下选择 A。首个验证批次的 6 个错分例中包括 Shirt → Coat、T-shirt/top → Shirt、Dress → Bag。图像外观解释是待验证的假设。[项目收尾 Notebook 第 23–38 格](<Path/01_pytorch_basics/Unit7_Classification_Fundamentals&MLP_Project/4_分类与MLP项目收尾.ipynb>)

### 模型权重与恢复推理

- 本项目留存一份模型权重文件，共 843,437 字节。它保存了 Unit 8 同配置重新训练的 A 组第 10 轮权重。保存的验证 CE 为 `0.367921855711937`、准确率为 86.64%，与 Unit 7 对应验证记录一致。上文测试成绩来自 Unit 7 当时选定的模型。[fashion_mnist_mlp_A.pth](<Path/01_pytorch_basics/Unit8_Saving_Loading_&_Inference/artifacts/fashion_mnist_mlp_A.pth>)
- checkpoint 含 `fc1.weight (256,784)`、`fc1.bias (256,)`、`fc2.weight (10,256)`、`fc2.bias (10,)` 四个 float32 张量、预处理与类别顺序、模型配置、训练摘要、8 张参考图片/标签/logits。SHA-256 为 `f813962514bc0f51394ef1a87c9aa44d1e4af582ea5b80448f7b34d8fd05e4e4`。
- Unit 8 历史输出显示严格加载的键全部匹配，8 张参考图片恢复前后 logits 最大绝对差为 0。本次审查从本地文件只读解析 CPU 张量，按两层线性变换与 ReLU 用 NumPy 前向，最大绝对差约 `5.07e-7`，满足 `rtol=1e-5, atol=1e-6`。第 1 张参考图片的预测为 Coat、Softmax 概率 63.35%，真实标签为 Shirt，两次记录一致。[保存、加载与推理 Notebook](<Path/01_pytorch_basics/Unit8_Saving_Loading_&_Inference/模型保存, 加载与推理.ipynb>)

### Unit 9 最终验收运行

CPU 小样本运行使用原划分的 1,000 条训练样本和 250 条验证样本，batch 128，SGD `lr=0.1`，新建 A 组初始模型。下列数值来自保存输出。[最终验收 Notebook 第 4、6、8 格](<Path/01_pytorch_basics/Unit9_Final_Evaluation/最终验收.ipynb>)

| 时点 | 本轮参数更新数 | 验证 CE | 验证准确率 |
| --- | ---: | ---: | ---: |
| 训练前 | 0 | 2.301569 | 9.60% |
| 第 1 轮 | 8 | 2.2439 | 30.40% |
| 第 2 轮 | 8 | 2.1149 | 30.80% |
| 第 3 轮 | 8 | 1.8879 | 45.60% |

累计更新 24 次。第一层权重相对初值的最大绝对变化为 `1.40248407e-02`。此表记录验收小样本运行，全量任务成绩见上面的 A/B 实验。

### Unit 9 验收对话与结项

TheStars 本地 Codex 对话「整理Phase 0学习资料」于 2026-11-28 确认三步均通过。

1. **独立编写训练与验证代码。** 原验收提供数据、模型的准备代码和运行框架，要求学习者凭记忆完成两项核心函数，并解释训练的五步及验证为何保持参数固定。学习者提交实现和解释。首次审阅发现路径片段漏写反斜杠，`sys.path.insert(0, str)` 把 `str` 类型本身放进了搜索路径。两处准备代码修正后，原验收核对了执行编号为 1、2、3 的新会话运行结果，累计更新 24 次。核心函数通过审阅。
2. **综合理解检查。** 学习者先回答张量形状、梯度更新、评估模式、按样本汇总指标、验证/测试划分和恢复推理六类问题。复核中正确给出两批合计准确率 70%、独立测试的使用边界、类别轴 `dim=1` 与类别表。最后确认 batch 为 1 时 `reduction="none"` 返回 `(1,)` 并保留样本轴，`reduction="mean"` 返回标量 `()`。
3. **核对已有产物与实验记录。** 原验收复核了 Tensor、数据加载、Autograd、线性回归、Fashion-MNIST MLP 及其实验报告、保存加载和推理、Unit 9 的运行结果，随后确认 Phase 0 正式完成。两项目的 Unit 9 Notebook 文件内容一致。[SWeU 最终验收 Notebook](<Path/01_pytorch_basics/Unit9_Final_Evaluation/最终验收.ipynb>) · [The Stars 最终验收 Notebook](<../TheStars/01_pytorch_basics/Unit9_Final_Evaluation/最终验收.ipynb>)

## 6. SWeU 当前学习进度与教学交接

| 阶段 | 当前记录 |
| --- | --- |
| Phase 0 学习进度 | **已完成。** Unit 1–9 的笔记和实践产物有据。 |
| Phase 0 产物验收 | 标准训练/验证循环、MLP 分类、学习曲线、最终测试、保存/恢复推理、Unit 9 运行与简短实验报告有据。 |
| Phase 0 最终验收 | **已于 2026-11-28 正式通过。** SWeU 承接 TheStars 对话中的共享验收。独立实现与解释、综合理解检查、产物与实验报告复核均通过。 |
| Phase 1 · Automatic Differentiation | 下一阶段，当前**未启动**。计划的产物是手写微型自动微分引擎及用它训练小 MLP，验收证据是数值梯度检验和一层线性层加激活函数的手推反向传播。 |

本报告是 2026-11-28 的 SWeU 进度快照。The Stars 配套计划的进度表截至 2026-10-18，仍把若干 Unit 6–9 产物列为待完成。当前结项状态以 2026-11-28 的共享验收对话和对应 Notebook 为据。后续教学从已有的链式法则、梯度累积、PyTorch Autograd 和 MLP 反向示例承接 Phase 1，在学习者明确启动后按 SWeU 原计划开展。[SWeU 计划书](<SWeU 基础模型研究学习计划书 v1.1fixed.md>) · [The Stars 共享计划](../TheStars/Path/00_notes/phase_0_plan.md)

## 7. 文件与证据索引

- **依据** [SWeU 基础模型研究学习计划书 v1.1fixed](<SWeU 基础模型研究学习计划书 v1.1fixed.md>) · [SWeU 各阶段学习资料清单](<SWeU 各阶段学习资料清单.md>) · [The Stars Phase 0 计划](../TheStars/Path/00_notes/phase_0_plan.md) · [The Stars 产物索引](../TheStars/Path/01_pytorch_basics/README.md) · [共享实验记录模板](../TheStars/Path/reports/research_notebook_template.md)
- **Unit 9 验收对话** 本地 Codex 项目 TheStars 的「整理Phase 0学习资料」，2026-11-28 的最终验收题目、提交、问答复核和结项。对话 ID 为 `01a0a88f-d0e1-7193-8c1a-944a5cae59b9`。
- **Unit 1** [PyTorch_张量.ipynb](<Path/01_pytorch_basics/Unit1_Tensors/PyTorch_张量.ipynb>) · [lab_tensor.py](Path/01_pytorch_basics/Unit1_Tensors/lab_tensor.py)
- **Unit 2** [PyTorch_数据集与数据加载器.ipynb](<Path/01_pytorch_basics/Unit2_Datasets_and_DataLoaders/PyTorch_数据集与数据加载器.ipynb>) · [DataLoader.ipynb](Path/01_pytorch_basics/Unit2_Datasets_and_DataLoaders/DataLoader.ipynb) · [lab_dataset_and_data_loader.py](Path/01_pytorch_basics/Unit2_Datasets_and_DataLoaders/lab_dataset_and_data_loader.py) · [Fashion-MNIST 原始数据](Path/01_pytorch_basics/Unit2_Datasets_and_DataLoaders/data/FashionMNIST/raw/)
- **Unit 3** [D2L_2_2_数据预处理.ipynb](<Path/01_pytorch_basics/Unit3_Data_Preprocessing/D2L_2_2_数据预处理.ipynb>) · [house_tiny.csv](Path/01_pytorch_basics/Unit3_Data_Preprocessing/data/house_tiny.csv)
- **Unit 4** [线性代数与微积分的最小补充.ipynb](<Path/01_pytorch_basics/Unit4_Linear_Algebra/线性代数与微积分的最小补充.ipynb>)
- **Unit 5** [自动微分.ipynb](<Path/01_pytorch_basics/Unit5_Autograd/自动微分.ipynb>) · [autograd_demo.ipynb](Path/01_pytorch_basics/Unit5_Autograd/autograd_demo.ipynb) · [autograd_demo2.ipynb](Path/01_pytorch_basics/Unit5_Autograd/autograd_demo2.ipynb) · [Autograd_Lab.ipynb](Path/01_pytorch_basics/Unit5_Autograd/Autograd_Lab.ipynb) · [sin_autograd_derivative.png](Path/01_pytorch_basics/Unit5_Autograd/sin_autograd_derivative.png)
- **Unit 6** [线性回归与训练循环.ipynb](<Path/01_pytorch_basics/Unit6_Linear_Regression_and_the_Training_Loop/线性回归与训练循环.ipynb>) · [LinearRegressionNTrainingLoop_demo1.ipynb](Path/01_pytorch_basics/Unit6_Linear_Regression_and_the_Training_Loop/LinearRegressionNTrainingLoop_demo1.ipynb)
- **Unit 7** [1_分类基础.ipynb](<Path/01_pytorch_basics/Unit7_Classification_Fundamentals&MLP_Project/1_分类基础.ipynb>) · [2_多层感知机.ipynb](<Path/01_pytorch_basics/Unit7_Classification_Fundamentals&MLP_Project/2_多层感知机.ipynb>) · [3_模型选择.ipynb](<Path/01_pytorch_basics/Unit7_Classification_Fundamentals&MLP_Project/3_模型选择.ipynb>) · [4_分类与MLP项目收尾.ipynb](<Path/01_pytorch_basics/Unit7_Classification_Fundamentals&MLP_Project/4_分类与MLP项目收尾.ipynb>) · [Classification_demo.ipynb](<Path/01_pytorch_basics/Unit7_Classification_Fundamentals&MLP_Project/Classification_demo.ipynb>) · [MLP_demo.ipynb](<Path/01_pytorch_basics/Unit7_Classification_Fundamentals&MLP_Project/MLP_demo.ipynb>) · [activation-curves.py](<Path/01_pytorch_basics/Unit7_Classification_Fundamentals&MLP_Project/activation-curves.py>) · [activation-curves.png](<Path/01_pytorch_basics/Unit7_Classification_Fundamentals&MLP_Project/activation-curves.png>)
- **Unit 8** [模型保存, 加载与推理.ipynb](<Path/01_pytorch_basics/Unit8_Saving_Loading_&_Inference/模型保存, 加载与推理.ipynb>) · [Unit 8 module_A.py](<Path/01_pytorch_basics/Unit8_Saving_Loading_&_Inference/module_A.py>) · [fashion_mnist_mlp_A.pth](<Path/01_pytorch_basics/Unit8_Saving_Loading_&_Inference/artifacts/fashion_mnist_mlp_A.pth>)
- **Unit 9** [最终验收.ipynb](<Path/01_pytorch_basics/Unit9_Final_Evaluation/最终验收.ipynb>) · [Unit 9 module_A.py](Path/01_pytorch_basics/Unit9_Final_Evaluation/module_A.py)
- **辅助文件** [CodeCellGetter.py](Path/01_pytorch_basics/CodeCellGetter.py) · [test.ipynb](Path/01_pytorch_basics/test.ipynb)
