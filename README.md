# BEVFusion Radar Tracking and Trajectory Prediction

基于预训练 BEVFusion 检测结果的毫米波雷达辅助跟踪与短期车辆轨迹预测。
本项目实现雷达径向速度更新、可拒绝关联的多目标跟踪，以及基于真实跟踪历史的 GRU 残差预测。BEVFusion 检测器使用官方预训练权重，新增训练针对 GRU。

```mermaid
flowchart LR
 A[预训练 BEVFusion 检测框] --> C[时空对齐与目标关联]
 B[五路毫米波雷达] --> C
 C --> D[卡尔曼滤波与轨迹管理]
 D --> E[2 秒因果历史]
 E --> F[CV / CTRV / GRU]
 F --> G[未来 3 秒轨迹与配对评测]
```

## 实现内容

- 在全局 XY 状态中融合雷达径向速度，保留完整协方差与缺测状态。
- 对照固定关联、雷达辅助关联与不匹配代价，区分速度更新和轨迹关联的贡献。
- 使用单层 GRU + MLP 学习 CV 残差；20,492 个参数，短历史回退 CV。
- 记录固定 GT 匹配、覆盖率、运动分组和逐场景指标，提供导出复算与因果性测试。

## 历史结果

nuScenes 完整 val，150 场景、6,019 帧；同一跟踪输入、同一 **33,855 个成功匹配且未来标签完整的车辆锚点**：

| 预测器 | ADE@3s（m） | FDE@3s（m） |
|---|---:|---:|
| CV | 0.9058 | 1.6399 |
| CTRV | 0.8875 | 1.6091 |
| GRU 残差 | **0.7099** | **1.2588** |

这是自定义的检测/跟踪下游预测评测，**不是 nuScenes prediction challenge 榜单结果**。
ADE/FDE 不包含漏检和误检惩罚。GRU 在官方 train 内按 560/140 场景划分训练/开发集，未使用 val 选 GRU 权重；上游不匹配代价 8 曾使用 val 选参。仅有一个 GRU 训练种子。

详细指标见 [实验报告](docs/GRU_RESULTS.md)，特征和训练方式见 [GRU 说明](docs/GRU.md)，评估定义见 [协议](docs/PROTOCOL.md)。

## 快速检查

建议 Linux、Python 3.8/3.9。历史跟踪环境为 PyTorch 2.1.0、NumPy 1.24.4、SciPy 1.10.1、nuScenes-devkit 1.1.11。

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python tools/check_source.py
python tools/run_tests.py
```

测试使用合成轨迹，不需要下载 nuScenes。完整 BEVFusion 推理还需要单独配置 [MMDetection3D v1.4.0](https://github.com/open-mmlab/mmdetection3d/tree/v1.4.0/projects/BEVFusion) 及其 CUDA 扩展；该部分不由上述轻量依赖安装覆盖。

## 训练与评测入口

在数据、预训练检测 JSON、雷达观测缓存和跟踪参考结果准备完成后：

```bash
python trajectory_prediction/run_baselines.py --split val \
  --dataroot /path/to/nuscenes --output outputs/baselines_val

python trajectory_prediction/train_gru.py \
  --data /path/to/gru_data_v2 --output outputs/gru_run --device cuda:0

python trajectory_prediction/evaluate_gru.py \
  --data /path/to/gru_data_v2/val.npz --checkpoint outputs/gru_run/best.pt \
  --baseline /path/to/baseline_summary.json --output outputs/gru_val --device cpu
```

输入目录约定与中间产物见 [复现说明](docs/REPRODUCE.md)。新实验使用新的输出目录，不覆盖历史记录。

## 代码导航

| 文件 | 功能 |
|---|---|
| `run_bevfusion_tracking.py` | 状态滤波、轨迹生命周期和基础关联 |
| `run_bevfusion_radar_tracking.py` | 雷达观测与径向速度融合 |
| `run_bevfusion_optional_matching.py` | 允许未匹配的关联策略 |
| `trajectory_prediction/motion.py` | CV / CTRV 与未来标签构建 |
| `trajectory_prediction/gru_model.py` | 历史编码、坐标变换与残差网络 |
| `trajectory_prediction/test_*.py` | 因果性、坐标一致性和轨迹边界检查 |

## 与道路分割项目联动

已将本项目按时间戳保存的雷达跟踪状态与 GRU 预测接入 [BEV 道路分割与动态占据回放](https://github.com/Chenzz-L/bev-road-segmentation#连续场景回放与动态占据)。演示包含 40 个连续真实关键帧、约 19.50 秒，自车行驶约 128.52 米；道路模型逐帧推理，车辆预测同步更新为未来占据，并从当前有地面证据的道路候选区中排除。

该联动复用已有模型和因果预测缓存，没有新增跟踪或 GRU 训练。动态运动范围限于小汽车，属于离线感知展示，不包含自车路径规划。实现、复现输入及独立评估结果统一维护在[道路仓库说明](https://github.com/Chenzz-L/bev-road-segmentation/blob/codex/initial-release/docs/DYNAMIC_REPLAY.md)。

## 致谢

基于 [MMDetection3D / BEVFusion](https://github.com/open-mmlab/mmdetection3d/tree/v1.4.0/projects/BEVFusion) 和 [nuScenes-devkit](https://github.com/nutonomy/nuscenes-devkit)。检测模型与数据的来源归属原作者。

## 使用边界

代码来自实际项目，仓库整理不等于重新执行完整训练与全数据评测。历史结果、数据范围和选参限制分别在文档中披露；合成输入的测试不代表真实数据集精度。
数据集、个人信息、服务器配置、模型权重和中间特征不随源码发布。请按各数据集和预训练模型的官方说明获取所需文件。
