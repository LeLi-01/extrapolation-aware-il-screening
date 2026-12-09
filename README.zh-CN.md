# Extrapolation-aware machine-learning screening of ionic liquids

面向硫醇前置脱除场景，构建基于 H<sub>2</sub>S–IL 数据的机器学习预测、外推可靠性评估与候选离子液体虚拟筛选流程。本文档为 Chemical Engineering Science 论文 *"Extrapolation-aware machine-learning screening of ionic liquids for thiol pre-removal in biological desulfurization"*（返修中）对应的可复现科研代码说明。

[English](README.md) · [引用](#引用) · [许可](#许可)

## 1、项目背景

针对能源气体中硫醇对生物脱硫过程造成的硫颗粒表面疏水化、设备堵塞等问题，本项目提出“离子液体前置吸收 + 数据驱动筛选”的技术路线，用于辅助筛选潜在硫醇吸收剂。

已有研究在 4 种 [C₄mim]-based 离子液体中对 CH<sub>3</sub>SH 与 H<sub>2</sub>S 的溶解行为进行了直接实验比较，结果显示 CH<sub>3</sub>SH 在这些体系中的溶解度均高于 H<sub>2</sub>S。基于这些有限但直接的跨溶质证据，并考虑到硫醇–离子液体实验数据仍较为缺乏，本项目采用数据更丰富的 H<sub>2</sub>S–IL 体系作为初步代理系统，构建机器学习模型并开展候选离子液体筛选。

> **说明。** 模型预测的是 **H₂S 溶解度**（摩尔分数），仅作为筛选硫醇前置吸收离子液体的*代理*指标，不直接预测硫醇溶解度或硫醇/H₂S 选择性。

项目进一步关注一个核心问题：基于已知离子液体训练得到的模型，能否可靠地泛化到训练集中未出现的新型离子液体体系。因此，在常规随机划分之外，引入 LOIO-CV 对模型的外推能力和适用边界进行更严格评估。

## 2、核心亮点

- 清洗并构建包含 26 种离子液体、1,280 条 H<sub>2</sub>S 溶解度数据的数据集，覆盖阴/阳离子结构、温度、压力及溶解度等信息。
- 基于 RDKit 将阴、阳离子 SMILES 转化为分子描述符，并与温度(T)、压力(P)共同构建机器学习输入特征。
- 对比 Random Split 与 LOIO-CV，发现四类模型在未见 IL 场景下均出现不同程度的性能下降，说明常规随机划分可能高估模型的外推性能。
- 构建 Leave-One-Ionic-Liquid-Out Cross-Validation（LOIO-CV）验证策略，以整种离子液体为单位留出测试，评估模型对未见 IL 的泛化能力。
- 四模型集成：XGBoost、随机森林、SVR、GPR 同时预测，输出四模型均值、标准差与极差。
- 可靠性分级：按化学空间覆盖（Tier）、多模型一致性（Range）与 LOIO-CV 历史表现对候选离子液体进行分级推荐。
- 构建面向候选 IL 的可靠性约束虚拟筛选流程，综合化学空间覆盖、LOIO-CV 历史表现与多模型预测一致性，对候选离子液体进行排序与分级推荐。

## 3、方法流程

```
Raw experimental data
→ Data cleaning
→ SMILES mapping
→ RDKit molecular descriptors
→ Feature filtering
→ Random Split / LOIO-CV evaluation
→ Final model training
→ Model persistence
→ Virtual screening
→ Reliability assessment
```

## 4、验证策略

**随机划分**

在常规随机划分中，同一种离子液体在不同温度、压力条件下的多个数据点可能同时出现在训练集和测试集中。此时，模型在测试阶段已经接触过该离子液体对应的结构信息，因此获得的高精度更多反映的是对已知化合物在新工况下的内插（Interpolation）能力，而不能充分代表其对结构未见候选离子液体的外推（Extrapolation）能力。

换言之，随机划分可能使模型部分依赖“已见化合物”的结构模式完成预测，从而对真实的新型 IL 筛选场景产生偏乐观的性能估计。

**LOIO-CV**

为更严格评估模型对未知离子液体的泛化能力，本项目采用 Leave-One-Ionic-Liquid-Out Cross-Validation（LOIO-CV）。按照离子液体种类进行分组，在每一折中将某一种 IL 的全部数据点作为测试集，其余 \(k-1\) 种 IL 的数据作为训练集，并循环完成 \(k\) 次验证。

该策略保证测试 IL 在当前训练折中完全未出现，因此更接近实际虚拟筛选中预测全新候选离子液体的应用场景。

以 XGBoost 为例，其 \(R^2\) 从随机划分下的 0.979 降至 LOIO-CV 下的 0.722，说明常规随机划分会明显高估模型对未见 IL 的外推性能。

## 5、关键结果

| 模型    | 随机划分 \(R^2\) | LOIO-CV \(R^2\) | \(R^2\) 落差 | 随机划分 RMSE | LOIO-CV RMSE |
| ------- | --------------- | --------------- | ------------ | ------------- | ------------ |
| XGBoost | 0.9790 ± 0.0057 | 0.7224          | 0.2566       | 0.0242        | 0.0896       |
| RF      | 0.9657 ± 0.0078 | 0.6720          | 0.2937       | 0.0309        | 0.0974       |
| SVR     | 0.8845 ± 0.0338 | 0.7292          | 0.1553       | 0.0564        | 0.0885       |
| GPR     | 0.8821 ± 0.0248 | 0.7267          | 0.1554       | 0.0573        | 0.0889       |

![XGBoost 模型真实值-预测值对比图](parity_plot_XGBoost.png)

## 6、项目结构

```text
project/
├── README.md / README.zh-CN.md     # 本文件 / 英文版
├── CITATION.cff                    # 引用元数据
├── requirements.txt                # 固定版本依赖清单
├── data/
│   ├── zhao_data.csv               # 清洗后数据集（1,280 条，26 种 IL，已跟踪）
│   └── Hydrogen sulfide ... .xlsx  # 原始汇总数据集（见数据来源）
├── models/                         # 本地生成资产（*.pkl / *.npy，不提交）
│   ├── vs_models.pkl
│   ├── scaler.pkl
│   ├── nan_cols_mask.npy
│   ├── var_mask.npy
│   └── descriptor_names.npy
├── outputs/                        # 实验结果（已跟踪）
│   ├── loio_cv_model_comparison.csv
│   ├── loio_cv_*_per_il.csv
│   ├── random_split_model_comparison.csv
│   └── virtual_screening_full_{303,313}K.csv
├── src/
│   ├── preprocess.py               # 数据清洗、SMILES 映射、RDKit 描述符与特征矩阵
│   ├── evaluate.py                 # Random Split 与 LOIO-CV 评估
│   ├── train.py                    # 四模型训练与模型资产持久化
│   ├── predict.py                  # 72 种候选 IL 虚拟筛选（Tier–Range–LOIO）
│   └── inference.py                # 统一推理接口
└── tests/
    ├── test_inference.py
    └── test_predict.py
```

## 7、数据来源

- **`data/zhao_data.csv`** — 清洗后建模数据集（1,280 行，26 种 IL）。列：`No, ID, CID, Cation, AID, Anion, T(K), P(bar), Solubility, Method, Reference, IL_ID`。由已发表的 H<sub>2</sub>S–IL 溶解度实验数据汇总得到，`Reference` 列索引论文参考文献表（13 个不同来源）。
- **`data/Hydrogen sulfide solubility in ionic liquids (ILs).xlsx`** — 原始汇总电子表格（sheet `Database`），`zhao_data.csv` 由其清洗得到，聚合了第三方已发表的实验溶解度数据。

**数据使用与再分发说明。** 底层 H<sub>2</sub>S–IL 溶解度测量为第三方已发表的实验数据，通过 `Reference` 列引用（索引论文参考文献表）。本仓库的 MIT License **仅适用于自主开发的源代码**；第三方数据为复现目的在此再分发，并遵循其原有授权条件。

## 8、安装

要求 Python 3.10 及以上（开发环境为 Python 3.13）。

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

注：模型资产（`models/*.pkl`、`models/*.npy`）未纳入 Git，需按下文流程在本地生成。RDKit 描述符对版本敏感，**必须固定为 2025.3.6** 才能复现完全一致的特征顺序（每种离子 217 个描述符）。

## 9、复现实验流程

所有脚本均在项目根目录执行，各阶段依次消费上一阶段产物。

```bash
python src/preprocess.py   # 清洗数据、构建特征矩阵（需 data/ 下原始 Excel）
python src/evaluate.py     # Random Split 与 LOIO-CV 评估
python src/train.py        # 训练四模型并保存 vs_models.pkl
python src/predict.py      # 72 种候选 IL 虚拟筛选（Tier–Range–LOIO）
```

## 10、测试

在项目根目录执行：

```bash
python -m pytest -q
```

注：直接运行 `pytest -q` 可能因 `src` 导入路径问题失败，推荐使用 `python -m pytest -q`。

## 11、引用

请使用 `CITATION.cff` 引用本工作。期刊 DOI 将在录用后补充。

## 12、许可

源代码以 MIT License 授权（见 `LICENSE`）。`data/` 中的第三方数据为复现目的而再分发，遵循其原有授权条件。

## 13、可复现性说明

规范的 `src/` 流程自包含且路径稳健（所有路径由 `__file__` 派生）。正式发布前需确认以下事项：

- **原始数据。** `data/Hydrogen sulfide solubility in ionic liquids (ILs).xlsx` 聚合了第三方已发表实验数据，为复现目的在此再分发，并通过 `Reference` 列标注来源；MIT License 仅覆盖源代码、不覆盖第三方数据。
- **模型资产。** `*.pkl`、`*.npy` 已加入 `.gitignore`；全新克隆需执行步骤 1–3 重新生成。已在无任何预置资产的干净环境端到端验证。
- **发布范围外组件。** Streamlit Web 界面、COSMO-RS 吸收–再生工艺模块，以及论文配图生成脚本（SHAP 瀑布图、散点对比图、雷达图、描述符分布、超参数敏感性）另行开发与版本管理，**不纳入**本次可复现发布。

## 14、局限性

- 当前训练数据仅覆盖 26 种离子液体，数据集中大多为 [C₄mim] 类，模型推广至铵类及其他阳离子骨架可靠性仍受训练化学空间覆盖范围限制。

- H<sub>2</sub>S–IL 数据被用于硫醇吸收剂的初步代理筛选，该代理关系已有有限实验与 COSMO-RS 计算证据支持，但尚不能视为对所有离子液体体系普遍成立。

- 虚拟筛选结果用于候选优先级排序，而非证明候选 IL 在真实体系中的最终性能，仍需进一步实验验证。
