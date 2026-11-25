# 从 BEVFusion 跟踪结果预测车辆轨迹

本模块复用固定的预训练 BEVFusion 检测结果及五路雷达观测，实现车辆 CV / CTRV 基线、GRU 残差预测器、因果跟踪历史导出和 3 秒轨迹预测评估。新增训练仅针对 GRU，BEVFusion 始终使用官方预训练权重。

GRU 已完成官方 train 内的场景划分、真实历史样本构建、训练和完整 val 对照。实现与复现见 [GRU.md](GRU.md)，实际结果见 [GRU 实验报告](GRU_RESULTS.md)。

服务器：`user@YOUR_SERVER`；项目根目录：`/path/to/workspace/BEVFusion`。

## 复现

在服务器项目根目录运行。输出目录必须尚不存在，避免覆盖实验。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 runtime/bin/python -m unittest discover -s trajectory_prediction -p 'test_*.py' -v

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 runtime/bin/python -u trajectory_prediction/run_baselines.py \
  --split mini_val --output trajectory_prediction/outputs/mini_val_v1

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 runtime/bin/python -u trajectory_prediction/run_baselines.py \
  --split val --output trajectory_prediction/outputs/val_v1

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 runtime/bin/python trajectory_prediction/audit_outputs.py \
  trajectory_prediction/outputs/val_v1
```

只用 CPU，不重新读取图像/点云推理；需 nuScenes 元数据、检测 JSON、雷达观测缓存及已有跟踪参考文件。现有 Python 3.8.20 / nuScenes-devkit 1.1.11 环境可运行，不修改环境。

## 输入与代码

- `motion.py`：CV、数值稳定的 CTRV 积分、仅依赖历史的转率估计、固定 GT 身份的未来标签读取。
- `run_baselines.py`：缓存校验、五分支重放、状态与预测导出、分组指标、共同样本对照。
- `audit_outputs.py`：独立读导出文件重新计算 ADE/FDE，核对数量、固定关联 ID、回退行为及协方差。
- `report_results.py`：从最终 JSON 生成结果表；`extract_cases.py`：保存雷达速度更新、CTRV 的最大改善与退化案例，明确按结果选例，不代替整体指标。
- `test_motion.py` / `test_pipeline.py`：解析几何、朝向跨 ±π、因果约束、标签时间插值、禁止标签身份跳换、匹配唯一性、指标、回调兼容性。
- 上级 `run_bevfusion_tracking.py` 仅增加可选 `on_state` 回调，不改变原有跟踪结果字段或默认行为；服务器保留修改前备份。

mini 输入：`mini_val/camera_selection_v1/all6/pred_instances_3d/results_nusc.json`。

完整 val 输入：`full_val/predictions/pred_instances_3d/results_nusc.json`。

两个划分各自使用 `tracking_five_radars_v1/five_radar_updates.json`，保持原有“从五路候选中选择代表观测”的方式。不是五路独立速度约束联合更新。

## 五个跟踪输入分支

| 分支 | 速度更新 | 关联 |
|---|---|---|
| `no_radar` | 无雷达卡尔曼 | 原位置关联 |
| `radar_fixed` | 雷达径向更新 | 强制重放 `no_radar` 的匹配；逐帧核对 ID 完全相同 |
| `radar_position` | 雷达径向更新 | 正常位置关联 |
| `radar_association` | 雷达径向更新 | 原雷达辅助关联，权重 0.5，NIS cap 4 |
| `penalty8` | 雷达径向更新 | 原雷达辅助关联 + 不匹配代价 8 |

每个分支均运行 CV 和 CTRV。`no_radar` / `radar_position` 逐框核对历史保存结果；完整 val 还核对 `radar_association` / `penalty8`，包括 ID、框几何、类别、分数和速度（绝对容差 1e-10）。

默认以同一检测框中心为预测起点，使用分支对应的卡尔曼速度，使 `no_radar` vs `radar_fixed` 能隔离速度更新贡献。若指定 `--position-source filtered`，位置也会变化，此时只能称“状态更新对照”。滤波位置和完整协方差在两种模式下都导出。

## 预测与历史

- 全局坐标系 XY，单位米；速度 m/s；时间为真实微秒时间戳。
- 截止当前帧的最近 2 秒历史，按实际跟踪 ID 组织；不使用 GT 修补 ID，不跨场景连接。
- 预测偏移 `[0.5, 1, 1.5, 2, 2.5, 3]` 秒。
- CV：`p(t+τ) = p(t) + v(t)τ`。
- CTRV：对盒体朝向解包后做线性拟合，得到恒定角速度，再积分旋转的速度向量。初始运动方向来自速度向量，支持车辆倒车，不强制把盒体朝向作为行驶方向。
- CTRV 至少需要 3 次真实检测观测、跨度 ≥0.9 秒、相邻实际观测间隔 ≤0.75 秒、当前速度 ≥1m/s；历史相邻朝向变化率若超过 0.6rad/s 则回退 CV。上述参数在完整 val 前固定，未进行预测参数搜索。
- 缺测状态仍按卡尔曼预测导出，但不把预测出来的盒体朝向当成新的测量；第一版只在当前存在检测框时发布预测，不对纯外推轨迹发布预测。
- 历史不足、历史间断、低速、朝向跳变分别统计回退原因。回退也有完整预测，不通过丢弃困难样本降低误差。

## 自定义评估协议

这是基于检测/跟踪输出的下游预测评估，不是官方 nuScenes prediction challenge。

1. 评估 `vehicle.car`，当前 GT 至少有一个 LiDAR 或 radar 点，距当前 ego XY 不超过 50m；预测框也限制 50m，检测置信度 ≥0.1。
2. 按检测分数从高到低，在当前帧同类 GT 中做一对一最近中心匹配，严格距离 <2m。先匹配所有当前符合条件的 GT，再判断能否评估未来，避免未来标签完整性影响匹配目标。
3. 固定当前匹配到的 GT instance，沿 `sample_annotation.next` 读取未来；使用真实采样时间线性插值到固定 0.5s 网格。禁止外推；标注间隙 >0.75s 或未来不足 3s 的锚点排除。
4. ADE@3s 是 6 个未来点 XY 欧氏误差的均值；FDE@1/2/3s 分别取第 2/4/6 点。所有时长均使用同一批具备完整 3s 标签的样本，另外提供 ADE@1/2s。
5. 同时报告符合条件的 GT 数、匹配预测数、覆盖率、未匹配预测数、因未来不足而不能评分的数量。ADE/FDE 是成功匹配后的条件误差，不是含漏检/误检惩罚的端到端综合分数。
6. 每分支输出所有样本、运动/静止、当前有/无雷达、运动且有雷达，以及直行/转弯/加减速分组。运动定义为 GT 未来 6 段平均速度 ≥1m/s；转弯优先定义为有效运动段方向净变化 ≥15°；否则首尾各两段均速变化 ≥1m/s 归为加减速。这些是评估标签，绝不进入预测器。
7. 统计是“目标×当前帧”级平均，相邻窗口相关；不同组的独立目标数可能重叠。分场景指标一并保存，不声称样本独立或统计显著性。

## 输出与可追溯性

- `summary.json`：最终完成结果；`summary.partial.json` 仅用于进度恢复分析，不表示整个实验完成。
- `manifest.json`：输入文件、参考结果与运行源代码的路径和 SHA-256。
- `*_states.jsonl.gz`：每帧活动车辆的实际 ID、时间、状态、协方差、朝向、分数、轨迹年龄、缺测标记、雷达更新标记。
- `*_forecasts.jsonl.gz`：每个预测锚点的 CV / CTRV 轨迹、回退原因、实际历史长度；`evaluation` 块独立保存 GT 标签，`errors_m` 用于复算。
- `audit.json`：导出文件审计结果。
- `cases.json`：带 sample token、真实实例、预测和误差的四个诊断案例，供后续回放与面试讲解。
- 吞吐统计只覆盖 CPU 上联合 CV/CTRV 调用（含历史处理），不包含检测、跟踪和 I/O，不能写成全链路实时性能。

GRU 使用官方 train 内固定的 560/140 场景划分，实际训练 126,553 个满足历史条件的有标签锚点，运行 50 轮并由开发集选中第 43 轮。完整 val 上，同一 penalty8 跟踪输入、同一 33,855 个评分锚点：CV / CTRV / GRU 的 ADE@3s 为 0.9058 / 0.8875 / 0.7099m，FDE@3s 为 1.6399 / 1.6091 / 1.2588m。GRU 不使用 val 选模；代价 8 曾使用 val 选参，继续披露这一边界。
