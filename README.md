# 共享单车需求回归：BDT vs MLP 期末项目

> **课程**：Introduction to Data Analysis and Machine Learning with Python（Final Exam, May 2026）
> **题目**：在同一份真实共享单车小时级租赁数据上，公平比较两种回归器——基于直方图的梯度提升决策树（HistGradientBoostingRegressor，BDT）与多层感知机（MLPRegressor）——并回答“哪一个更好、为什么，以及在什么条件下更好”。
> **最终答卷**：[`docs/FinalExam_Report.pdf`](docs/FinalExam_Report.pdf)（9 页：正文 6 页 + 附录 3 页，全英文）
> **学习资料**：[`docs/机器学习与数据分析_课程学习笔记.md`](docs/机器学习与数据分析_课程学习笔记.md)

---

## 1. 项目概述

本项目不是“把两个模型各跑一遍、报一个分数”，而是完成了一条完整的、可复现的数据分析闭环：

1. **数据审计与探索性分析（EDA）**：检查缺失、重复、取值范围、日历逻辑与分布形态；
2. **暴露数据质量问题**：通过基线模型的“预测值–真实值”诊断图，发现目标列 `cnt` 存在系统性的 **×8 污染**；
3. **可验证的清洗**：不靠拍脑袋删除“大值”，而是利用“能被 8 整除 + 预测比值异常 + 数量级合理”三条证据，识别出 94 个明显污染 + 41 个隐藏污染 + 2 个重复副本，共 137 行（0.79%）；
4. **清洗后的公平比较**：在时间顺序切分（前 80% 训练、后 20% 测试）上，调参、匹配训练耗时、在同一测试期上比较 BDT 与 MLP；
5. **交付**：生成出版级图表与英文 PDF 答卷（正文 6 页 + 代码附录 3 页），并保留全部中间产物。

### 核心结论速览

| 模型（清洗后最终版） | 训练耗时 (s) | 训练 MSE | 测试 MSE | 测试 RMSE | 训练 R² | 测试 R² |
|---|---:|---:|---:|---:|---:|---:|
| **BDT**（HistGradientBoosting） | 7.413 | 1,167.83 | **5,920.15** | **76.94** | 0.9583 | **0.8778** |
| **MLP**（96, 64 隐层） | 7.901 | **805.41** | 6,938.71 | 83.30 | **0.9712** | 0.8568 |

- 在留出的未来测试期上，**BDT 胜出**：测试 MSE 比 MLP 低约 **14.7%**，测试 R² 高 0.021，且泛化差距（测试 MSE − 训练 MSE）更小（4,752 vs 6,133）。
- MLP 在训练段拟合得更低（训练 MSE 805 vs 1,168），说明它**过拟合更强**；BDT 对未见时间段的泛化更稳。
- 整个结论成立的前提是**先修数据**：原始数据上两模型的测试 MSE 高达 76,940 / 79,327，几乎没有可比性——误差被 135 行 ×8 污染主导。

---

## 2. 目录结构

```text
交换课程项目/
├── README.md                         # 本文档：项目详情与复现说明
├── requirements.txt                  # 固定版本的依赖清单
├── .gitignore                        # 忽略 .venv、__pycache__ 等
├── .venv/                            # Python 3.11 虚拟环境（见第 3 节）
│
├── data/
│   ├── raw/
│   │   └── FinalProject_data.csv     # 原始数据（17,379 × 13），只读，不改动
│   └── processed/
│       ├── clean_data.csv            # 清洗后建模数据（17,242 行）
│       ├── removed_rows.csv          # 被移除的 135 个污染行的原始索引
│       └── row_calendar.csv          # 按行序重建的日历（_day_id, _date）
│
├── src/                              # 主流水线（数字前缀 = 执行顺序）
│   ├── project_paths.py              # 统一路径常量（全部相对 __file__ 解析）
│   ├── 01_data_audit_eda.py          # 数据审计 + 全特征分布图
│   ├── 02_baseline_diagnosis.py      # 日历/重复/目标列污染模式诊断
│   ├── 03_baseline_models.py         # 原始数据上的 BDT/MLP 基线
│   ├── 04_outlier_detection.py       # ×8 污染检测器（输出 removed_rows.csv）
│   ├── 05_hyperparameter_tuning.py   # 清洗数据 + 验证切分上调参
│   ├── 06_time_matching.py           # 让 BDT/MLP 的全量训练耗时对齐
│   ├── 07_final_evaluation.py        # 最终训练与未来测试期评估
│   ├── 08_make_figures.py            # 生成 v3 报告用 5 张图
│   └── 09_build_report.py            # 生成最终英文 PDF 答卷
│
├── results/
│   ├── figures/                      # 报告用最终图表（5 张 PNG，300 dpi）
│   │   ├── fig1_overview.png
│   │   ├── fig2_rhythms.png
│   │   ├── fig3_anomaly.png
│   │   ├── fig4_final_scatter.png
│   │   ├── fig5_errors.png
│   │   └── exploratory/              # 早期探索图（fig01–fig12，仅作过程留档）
│   └── metrics/                      # 所有可定量复核的产物（JSON / NPZ）
│       ├── eda_report.json
│       ├── diagnostics.json
│       ├── baseline_results.json
│       ├── detector_results.json
│       ├── tuning_results.json
│       ├── final_results.json
│       ├── baseline_preds.npz
│       └── final_preds.npz
│
├── docs/
│   ├── FinalExam_Report.pdf          # 最终交付答卷（英文，9 页含附录）
│   ├── 机器学习与数据分析_课程学习笔记.md      # 配套课程学习笔记（中文）
│   ├── assignment/                            # 题目与 starter
│   │   ├── DataAnalysis_FinalProject.pdf
│   │   └── FinalProjectStarter.ipynb
│   └── archive/                               # 历史版本答卷（不用于提交）
│       ├── FinalProject_Report_v1.pdf
│       └── FinalProject_Report_v2.pdf
│
├── course_materials/                 # 课程资料（清理了解压垃圾与嵌套目录）
│   ├── L8_JupyterNotebooks/          # 自编码器、PyTorch 入门、MNIST AE 等
│   ├── L9_JupyterNotebooks/          # CNN、强化学习（Q-learning / DQN）
│   ├── OfficeHour/                   # week9-ta-session.html
│   └── extras/                       # L9_AE_loss_curve.png / L9_AE_quiz_solution.ipynb
│
└── archive/                          # 旧版探索脚本与旧指标（不参与流水线）
    ├── legacy_scripts/               # 04_outlier_analysis.py 等 5 个 v1/v2 脚本
    └── legacy_results/
        └── outlier_analysis.json
```

> 说明：`src/` 中的脚本通过 `project_paths.py` 定位所有输入输出，**不依赖当前工作目录**，整个文件夹可以整体拷贝到任意路径后直接运行。

---

## 3. 环境搭建

### 3.1 本机已搭建好的环境

- 位置：项目根目录下的 `.venv/`
- 解释器：`F:\Python311\python.exe`（Python **3.11.2**）
- 创建方式：`F:\Python311\python.exe -m venv --system-site-packages .venv`

> 为什么带 `--system-site-packages`：本机执行 `pip install` 时访问包索引超时，而 `F:\Python311` 中已经装有项目所需的全部版本。虚拟环境通过 `sys.path` 继承这些已安装包，仍然是独立的 `.venv` 解释器与 `pyvenv.cfg`；在可联网的新机器上，建议按 3.2 的方式做完全隔离安装。

已核对的版本（与 `requirements.txt` 一致）：

| 包 | 版本 | 用途 |
|---|---|---|
| numpy | 2.4.6 | 数值计算、数组与 NPZ 读写 |
| pandas | 3.0.3 | 数据读取、清洗与分组统计 |
| scipy | 1.17.1 | 统计与数值工具 |
| scikit-learn | 1.9.1 | HistGradientBoosting、MLP、预处理、指标 |
| matplotlib | 3.11.1 | 图表绘制（Times New Roman、冷色系） |
| pillow | 13.0.0 | 报告排版时读取图片尺寸 |
| reportlab | 5.1.3 | 生成 PDF（三线表、页脚仅页码） |
| pymupdf | 1.28.2 | PDF 渲染预览与版式检查（辅助） |

### 3.2 在另一台机器上重建（可联网时）

```powershell
cd <项目目录>
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3.3 使用当前虚拟环境

```powershell
cd C:\Users\DELL\Desktop\交换课程项目
$py = ".\.venv\Scripts\python.exe"
& $py -c "import pandas, sklearn, matplotlib, reportlab; print('env OK')"
```

> 注意：这台机器的默认 `python` 是另一个不带 pandas 的环境，运行脚本时请始终使用 `.\.venv\Scripts\python.exe`。

---

## 4. 数据说明

### 4.1 原始数据

`data/raw/FinalProject_data.csv`，17,379 行 × 13 列，**无缺失值**：

- 8 个类别/离散特征：`season`、`yr`、`mnth`、`hr`、`holiday`、`weekday`、`workingday`、`weathersit`
- 4 个归一化连续特征：`temp`、`atemp`、`hum`、`windspeed`
- 1 个回归目标：`cnt`（小时租赁量）

数据覆盖约两年（按行序重建为 2011-01-01 至 2012-12-30，共 730 天）。题目说明中提到的 `id` / `date` 列在文件中并不存在，因此未使用。

### 4.2 审计发现（见 `results/metrics/eda_report.json`、`diagnostics.json`）

| 检查项 | 结果 |
|---|---|
| 形状 / 缺失 | 17,379 × 13，0 缺失 |
| 完全重复行 | 2 组（索引 8126、13727 是第二次出现的副本） |
| `cnt` 范围 | 1–6,712；中位数 144，均值 202.7 |
| `cnt > 977` 的行 | 94 行（全部或绝大多数能被 8 整除，且除以 8 后落在合理区间） |
| 行序中的小时跳变 | 75 处（原始数据自带的小时缺口） |
| 其他 | `workingday` 与周末/节假日规则一致；`hum = 0` 22 行；`atemp–temp` 近似线性（斜率 0.881，截距 0.038，残差标准差 0.027） |

**关键发现：目标列存在 ×8 污染。** 基线 BDT（只用 `cnt ≤ 977` 的“干净主体”训练）的预测值 `pred` 与真实值画散点时，高计数区出现一条沿 `y = x/8` 的轨迹——真实值被放大了 8 倍。这是数据录入/合并层面的系统性错误，而不是“真实的极端高峰”。

### 4.3 清洗规则与结果（见 `src/04_outlier_detection.py`、`results/metrics/detector_results.json`）

1. **明显污染**：`cnt > 977` 的 94 行直接标记（主体分布的上界约为 977）。
2. **隐藏污染**：对 `cnt ≤ 977` 但基线预测偏高的行，同时要求：
   - `cnt ≥ 120`（排除低计数区“除以小预测值”造成的比值假阳性）；
   - `cnt / pred > 3.5`；
   - `cnt % 8 == 0`（×8 的算术指纹）；
   - `cnt / 8` 落在合理的小时需求区间。
   在“高计数 + 高比值”的 43 行候选区中，**41 行能被 8 整除（95.35%）**，而全量 `cnt ≥ 120` 中该比例仅 13.05%——统计学上高度支持它们就是被 ×8 后的低计数行。剩下 2 行不能被 8 整除，是真实的高需求小时（`cnt = 597`、`598`），予以保留。
3. **重复行**：2 行完全重复的第二次出现（`keep="first"`）。

合计移除 **135 个污染行 + 2 个重复副本 = 137 行**（占 0.79%），清洗后 **17,242 行**。

> 为什么这比“按 IQR / 3σ 删异常值”更合理：这里的异常来自已知的机制（×8），且“能被 8 整除”提供了独立于模型的第二证据；直接删“大值”会误删真实的高需求小时（例如 597、598 这两个行）。清洗的标准是**错误机制**，不是数值大小。

### 4.4 训练/测试切分

- 按原始行序（时间顺序）切分：`shuffle=False`，前 80% 训练、后 20% 测试，避免未来信息泄漏；
- 基线（原始数据）：训练 13,903 / 测试 3,476；
- 最终（清洗后）：训练 13,793 / 测试 3,449；
- 特征处理：4 个连续变量 `StandardScaler`，8 个类别变量 `OneHotEncoder(handle_unknown="ignore")`，共 **61 维**；所有变换只在训练集上拟合。测试期可能出现训练期未见的类别组合（`handle_unknown="ignore"` 会把它们编码为零向量），这是时间外推难度的一部分来源。

---

## 5. 方法流程与脚本职责

```text
FinalProject_data.csv
        │
        ├─► 01_data_audit_eda.py ──► eda_report.json + exploratory/fig01–04
        ├─► 02_baseline_diagnosis.py ──► diagnostics.json + row_calendar.csv
        ├─► 03_baseline_models.py ──► baseline_results.json, baseline_preds.npz, exploratory/fig05–06
        ├─► 04_outlier_detection.py ──► removed_rows.csv, detector_results.json, exploratory/fig08
        │
        ▼  (raw + removed_rows.csv)
   05_hyperparameter_tuning.py ──► clean_data.csv, tuning_results.json
        │
        ▼  (clean_data.csv + tuning_results.json)
   06_time_matching.py ──► 更新 tuning_results.json（匹配后的 BDT 配置与耗时）
        │
        ▼
   07_final_evaluation.py ──► final_results.json, final_preds.npz, exploratory/fig09–10
        │
        ├─► 08_make_figures.py（读取 raw/clean/removed/detector/final）──► results/figures/fig1–5
        └─► 09_build_report.py（读取 metrics + figures）──► docs/FinalExam_Report.pdf
```

| 步骤 | 脚本 | 读入 | 产出 | 说明 |
|---|---|---|---|---|
| 1 | `01_data_audit_eda.py` | raw CSV | `eda_report.json`、`exploratory/fig01–04` | 形状、缺失、重复、范围合法性、描述统计、全部特征分布/时间序列/散点/箱线图 |
| 2 | `02_baseline_diagnosis.py` | raw CSV | `diagnostics.json`、`row_calendar.csv` | 量化 `cnt>977` 的 ×8 模式、重复行、日历重建、`atemp–temp` 关系 |
| 3 | `03_baseline_models.py` | raw CSV | `baseline_results.json`、`baseline_preds.npz`、`exploratory/fig05–06` | 复现 starter 的 BDT/MLP 基线，画预测–真实图与比值谱，暴露 `y=x/8` 轨迹 |
| 4 | `04_outlier_detection.py` | raw CSV | `removed_rows.csv`、`detector_results.json`、`exploratory/fig08` | 用“干净主体”训练的 BDT 做稳健预测，按 4.3 的规则检测出 41 个隐藏污染行 |
| 5 | `05_hyperparameter_tuning.py` | raw CSV + `removed_rows.csv` | `clean_data.csv`、`tuning_results.json` | 去掉 137 行；在训练段内部再切 12.5% 作时间顺序验证集；网格搜索 BDT 与若干 MLP 候选 |
| 6 | `06_time_matching.py` | `clean_data.csv`、`tuning_results.json` | 更新 `tuning_results.json` | 选一个验证误差接近最优且更快的 MLP：`(96, 64)`、`alpha=0.001`、`lr=0.003`、`batch=256`；再调节 BDT 的 `max_iter=3264` 使两者全量训练时间接近 |
| 7 | `07_final_evaluation.py` | `clean_data.csv`、`tuning_results.json` | `final_results.json`、`final_preds.npz`、`exploratory/fig09–10` | 在完整训练段拟合最终模型，在 3,449 行未来测试期上评估 MSE/RMSE/R² 与耗时 |
| 8 | `08_make_figures.py` | raw、clean、removed、metrics | `results/figures/fig1–5` | 报告用 v3 图：Times New Roman、冷色系、图例在坐标轴外、面板标题用陈述式结论 |
| 9 | `09_build_report.py` | metrics + figures | `docs/FinalExam_Report.pdf` | 9 页英文 PDF：正文 6 页（摘要开头、三线表、纯黑文字加粗强调、页脚仅居中页码）+ 附录 3 页（复现环境、关键代码） |

**各步骤设计理由（简述）**

- **基线先于调参**：先用 starter 超参数把模型跑通，再通过残差/散点图找数据问题；否则调参只是在拟合噪声。
- **时间顺序验证**：第 5 步的验证集取训练段最后 12.5%（不随机打乱），模拟“用过去预测未来”，与最终测试协议一致。
- **训练耗时对齐**：BDT 默认比 MLP 快得多。为了让“哪个模型更好”不被“谁训练更久”混淆，第 6 步把 BDT 的 `max_iter` 调到与 MLP 全量训练时间相差约 6% 以内，再进入最终比较。
- **验证集不是最终裁判**：验证切分（第 5 步）上 MLP 的 val MSE 为 3,539，低于 BDT 的 5,750；但在真正的未来测试期（第 7 步）BDT 反超。这说明单看验证集可能被“同年内的局部模式”误导，题目要求的留出未来期评估更能检验外推能力。

---

## 6. 关键结果与解读

### 6.1 原始数据基线（`baseline_results.json`）

| 模型 | 训练耗时 (s) | 训练 MSE | 测试 MSE |
|---|---:|---:|---:|
| BDT（lr=0.02, depth=4, 100 iter） | 0.416 | 42,625.00 | 76,940.49 |
| MLP（(8, 8), 20 epochs） | 0.427 | 45,606.40 | 79,327.49 |

两个模型在原始数据上都“解释不了”测试集，误差几乎完全由少数被 ×8 放大的行贡献；预测–真实散点（图 3a）和比值谱（`eda` 阶段的 `fig06_ratio_spectrum.png`）暴露出 `y = x/8` 的平行轨迹。**这一步的结论是：先修数据，再谈模型。**

### 6.2 清洗后的最终结果（`final_results.json`）

| 指标 | BDT | MLP |
|---|---:|---:|
| 超参数 | lr=0.01072, depth=6, min_samples_leaf=20, l2=1.0, max_iter=3264 | hidden=(96, 64), alpha=0.001, lr_init=0.003, batch=256, early_stopping=True (n_iter_=120) |
| 训练耗时 (s) | 7.413 | 7.901 |
| 训练 MSE | 1,167.83 | **805.41** |
| 测试 MSE | **5,920.15** | 6,938.71 |
| 测试 RMSE | **76.94** | 83.30 |
| 训练 R² | 0.9583 | **0.9712** |
| 测试 R² | **0.8778** | 0.8568 |
| 泛化差距（测试 MSE − 训练 MSE） | **4,752.32** | 6,133.30 |

**如何读这张表：**

1. **未来测试期表现：BDT 更优。** 测试 MSE 低 1,018.56（约 14.7%），测试 R² 0.8778 vs 0.8568；两模型都解释了未来期 85% 以上的方差。
2. **训练期拟合：MLP 更“贴”。** 训练 MSE 805 vs 1,168，R² 0.971 vs 0.958。但它的训练误差低、测试误差反而高，泛化差距比 BDT 大 1,381（约 29%），说明 MLP 在记忆训练样本的细节（尤其在 61 维 one-hot + 连续特征的空间里），过拟合更强。
3. **误差形态（图 5）**：MLP 的测试残差存在系统性正向偏差（均值 +39.5），BDT 更接近无偏（均值 −25.0）；两者残差标准差接近（约 73）。也就是说 MLP 的额外误差主要来自“整体高估 + 拟合过度”。
4. **公平性**：两模型训练耗时仅相差约 6%（7.41 s vs 7.90 s），因此 BDT 的优势不能归因于训练更久。
5. **稳健性**：结论依赖时间切分而非随机切分；随机切分会把同一时段的相邻小时分到两边，产生乐观偏差。本项目的测试期是真正的“未来一年”。

---

## 7. 最终图表与答卷规范

最终答卷 `docs/FinalExam_Report.pdf` 共 9 页（正文 6 页 + 附录 3 页），全英文，排版约束如下（由 `08_make_figures.py` 与 `09_build_report.py` 固化）：

- **字体**：Times New Roman（正文字体 `times.ttf`，粗体 `timesbd.ttf`，斜体 `timesi.ttf`，粗斜体 `timesbi.ttf`）；正文纯黑，不使用灰色文字，重点靠**加粗**；
- **表格**：三线表（仅顶线、表头下细线、底线）；
- **图**：冷色系（蓝 `#0072B2`、天蓝 `#56B4E9`、青绿 `#009E73`、紫 `#6A3D9A`、藏青 `#1B3A5C`），图例放在坐标轴外，避免遮挡数据；300 dpi；
- **标题与摘要**：论文题目和每张图的标题都是“陈述结论”的句子（例如 *“All twelve predictors are well-behaved; only the target has a detached extreme tail.”*）；正文以一段简短 Abstract 开头；
- **页脚**：只有居中页码，没有页眉页脚文字；
- **每张图后有简短图注**，说明该图如何佐证对应观点；
- **附录（第 7–9 页）**：Appendix A 复现环境（软件版本表 Table A1 与 PowerShell 运行命令 Listing A1）；Appendix B 关键代码（Listing B1 时间切分与仅训练集预处理、B2 ×8 污染检测器、B3 清洗/最终模型配置/评估循环）。代码用纯黑 Courier New 等宽字体，浅冷色底、藏青左边框；正文与标题仍为 Times New Roman。

| 图 | 文件 | 证明的观点 |
|---|---|---|
| 图 1 | `fig1_overview.png` | 12 个特征分布正常，只有目标 `cnt` 有脱离主体的极端尾 |
| 图 2 | `fig2_rhythms.png` | 需求由工作日程组织：工作日 8 h 与 17–18 h 双峰，非工作日中午单峰 |
| 图 3 | `fig3_anomaly.png` | 三个独立视角共同识别 ×8 污染，并证明移除 137 行的合理性 |
| 图 4 | `fig4_final_scatter.png` | 清洗后两模型都贴近恒等线，污染轨迹消失；MLP 在高值区有偏差 |
| 图 5 | `fig5_errors.png` | MLP 多出的测试误差来自正偏差和更大的泛化差距 |

---

## 8. 复现步骤

在项目根目录依次运行（建议按编号顺序）；所有输出路径由 `src/project_paths.py` 自动定位并创建。

```powershell
cd C:\Users\DELL\Desktop\交换课程项目
$py = ".\.venv\Scripts\python.exe"

& $py src\01_data_audit_eda.py
& $py src\02_baseline_diagnosis.py
& $py src\03_baseline_models.py
& $py src\04_outlier_detection.py
& $py src\05_hyperparameter_tuning.py   # 调参，主要耗时步骤
& $py src\06_time_matching.py           # 训练耗时匹配，主要耗时步骤
& $py src\07_final_evaluation.py
& $py src\08_make_figures.py            # 生成报告用图
& $py src\09_build_report.py            # 生成 docs/FinalExam_Report.pdf
```

**说明与注意**

- `01`–`04` 只依赖原始 CSV；`05` 依赖 `04` 产出的 `data/processed/removed_rows.csv`；`06` 依赖 `05` 的 `clean_data.csv` 与 `tuning_results.json`；`07` 依赖 `06` 更新后的 `tuning_results.json`；`08`、`09` 依赖前面全部指标文件。
- 训练耗时（`fit_time_s` / `train_time_s`）是机器负载相关的墙钟时间，重跑后会略有浮动；MSE、R²、数据行数等确定性结果由 `random_state=42` 固定。
- `08_make_figures.py` 需要系统字体 Times New Roman；`09_build_report.py` 直接读取 `C:\Windows\Fonts\times*.ttf`。在非 Windows 系统上运行时，请把 `09_build_report.py` 中的 `FD` 改为对应字体目录。
- 为了排版安全，`08` 只写 5 张报告用 PNG 到 `results/figures/`；早期探索脚本（`01`/`03`/`04`/`07`）的小图写到 `results/figures/exploratory/`，不进入最终 PDF。
- `archive/legacy_scripts/` 中的 5 个 v1/v2 脚本保留仅作历史参考，其中的路径未迁移，**不参与**当前流水线，请勿直接运行。

---

## 9. 验收与清理记录

本轮工程化整理做了以下变更：

1. **目录重整**：新建 `data/`、`src/`、`results/`、`docs/`、`course_materials/`、`archive/` 六块；原始 CSV、题目、starter、最终 PDF、L8/L9/OfficeHour 资料均保留（只移动位置，不改内容）。
2. **清理冗余**：
   - 删除解压产生的 `__MACOSX/` 与 `.ipynb_checkpoints/` 目录；
   - 删除旧版预览图目录（`preview_v2`、`preview_v3`、`preview_v3b`、`preview_v3c`）与旧版 `figures_v2/`、`figures_v3/fig3_preview.jpg`；
   - 两份重复的题面 PDF 保留带 “May 2026” 标注的一份，移除另一份副本；
   - 旧版脚本与旧指标移入 `archive/` 而非删除，便于追溯。
3. **脚本规范化**：9 个主流程脚本按 `01`–`09` 语义重命名（如 `04b_detector.py` → `04_outlier_detection.py`、`10_polished_figures_v3.py` → `08_make_figures.py`、`11_report_v3.py` → `09_build_report.py`）；新增 `src/project_paths.py`，全部改为相对路径，代码中不再出现 `C:\Users\...` 硬编码（仅报告脚本读取系统字体目录除外）。
4. **环境**：创建 `.venv`（Python 3.11.2），写 `requirements.txt` 锁定版本；已在 `.venv` 下实跑 `01_data_audit_eda.py`、`02_baseline_diagnosis.py`、`08_make_figures.py`、`09_build_report.py` 并重新生成最终 PDF，全部脚本通过语法编译与路径静态检查。
5. **文档**：新增本 README 与 `docs/机器学习与数据分析_课程学习笔记.md`。

---

## 10. 归档与版本

- `docs/archive/FinalProject_Report_v1.pdf`：初版报告（结构完整但图表/排版较早期）；
- `docs/archive/FinalProject_Report_v2.pdf`：第二版（改进图表与结构）；
- `docs/FinalExam_Report.pdf`：**v3，最终提交版**（Times New Roman、纯黑加粗、三线表、冷色系图、图例外置、陈述式标题、摘要开头、页脚仅页码；共 9 页，含 Appendix A 复现环境与 Appendix B 关键代码）；
- 注：历史归档版本（v1/v2）以及课程原始资料（数据 `FinalProject_data.csv`、题面 `DataAnalysis_FinalProject.pdf`、starter `FinalProjectStarter.ipynb`）保留原文件名；本次改名只针对最终交付答卷及其引用。
- `archive/legacy_scripts/`：`04_outlier_analysis.py`（早期离群分析，结论未采用）、`06b_extra_figs.py`、`07_report.py`、`08_polished_figures.py`、`09_report_v2.py`；
- `archive/legacy_results/outlier_analysis.json`：早期离群分析指标。

---

## 11. 致谢与数据来源

- 数据：课程提供的共享单车小时级租赁数据（`FinalProject_data.csv`，17,379 行）；
- 课程：Introduction to Data Analysis and Machine Learning with Python，Final Exam（May 2026）；
- 工具：Python 3.11、NumPy、pandas、SciPy、scikit-learn、Matplotlib、ReportLab、PyMuPDF。