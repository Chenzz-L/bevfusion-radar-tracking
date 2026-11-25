# GRU 残差轨迹预测实现

本阶段训练的是新的轻量轨迹预测器。BEVFusion 权重保持官方预训练状态，仅用于生成 train 检测输入。主跟踪分支固定为五雷达辅助关联 + 不匹配代价 8，与此前 CV/CTRV 对照一致。

## 已完成结果

正式训练使用 `gru_data_v2`：训练集 150,405 个有标签锚点，其中 126,553 个满足 GRU 历史条件；开发集 35,621 个评分锚点。固定划分为 560/140 场景，有预测锚点的场景为 559/138；空场景名单保存在 `train_dataset.json`，没有补造样本。

实际运行 50 轮，开发集选中第 43 轮。开发集 CV ADE 为 0.7783m，选中 GRU 为 0.5940m。完整 val 上，CV / CTRV / GRU 的整体 ADE@3s 为 0.9058 / 0.8875 / 0.7099m，FDE@3s 为 1.6399 / 1.6091 / 1.2588m；运动、转弯及其他分组见 [完整实验报告](GRU_RESULTS.md)。

导出复算、场景互斥、checkpoint 与训练数据哈希审计均通过。已有 9 项基线测试通过，GRU 的 6 项测试（含空场景回归测试）通过；真实 train 场景的端到端样本/梯度检查也通过。训练曲线、权重和全部 val 预测已同步到本地 `results/gru_v1`。只运行一次随机种子，不声称每个场景都改善。

## 数据检查与划分

初始检查：官方 train 元数据齐全，700 场景、28,130 帧；所需传感器文件 579,230 个，已有 13,917 个、缺少 565,313 个，没有完整可用场景，也没有 train 检测缓存。

恢复后全量复查通过：579,230 个所需文件全部存在且非空，缺失 0 个，700 个场景均完整；十个来源归档均通过解压完整性校验。本地审计记录见 `results/gru_v1/final_data_audit.json`。

- 在官方 train 内，将 `sha256('gru-residual-v1:' + scene_name)` 排序，前 140 场景作为开发集，余下 560 场景作为训练集。
- 划分在训练前冻结，三组场景互不重叠；不声称来自不同采集日志。
- 无符合协议预测锚点的场景保留为空记录，单独报告；不补造样本。发现这一边界后，正式样本改存 `gru_data_v2` 并全部重建，旧 `gru_data_v1` 中间缓存不参与训练。
- 第 2、4、9 个压缩包复用此前通过校验的修复文件；已知损坏的第 7 个重新恢复并验证 S3 multipart ETag，再用 gzip CRC 验证读取。
- 第 7 包此前已存在的 756 个旧文件不复用；全部所需文件从已修复压缩包重新解压到训练缓存。
- 只补齐推理所需的六相机关键帧、LiDAR 关键帧与最多九个历史 sweep、五雷达最新因果观测。
- 初始传感器目录：`/path/to/workspace/nuscenes_trainval_val`。NAS 小文件 I/O 较慢，因此保留已恢复文件，改为在 `/path/to/cache/bevfusion_gru_train_cache_v1` 完整重解压 train 传感器。元数据与地图通过符号链接读取原目录。
- 传感器体积按每通道 30 个文件估算约 198 GiB，缓存磁盘初始可用约 400 GiB；解压过程保留至少 50 GiB 余量。准确数据路径保存在 `train_data_v1/data_root.json`。模型、检测结果、代码和实验报告仍保存到 NAS 项目目录。

## 输入和模型

历史按真实跟踪 ID 构建，不用 GT 身份修复轨迹。保留当前及过去 2 秒状态（最多 6 个记录），缺测时保留滤波外推状态和缺测标记。

每个时刻有 15 维特征：

| 特征 | 维度 | 处理 |
|---|---:|---|
| 滤波位置 | 2 | 相对当前检测中心，旋转到当前检测朝向坐标系，除以 10m |
| 滤波速度 | 2 | 同一局部坐标系，除以 10m/s |
| 相对朝向 | 2 | sin / cos |
| 相对时间 | 1 | 相对当前时间，除以 2s |
| 当前是否真实观测 | 1 | 缺测标记 |
| 雷达是否更新 | 1 | 真实更新标记 |
| 检测分数 | 1 | 缺测时为最近观测分数 |
| 轨迹年龄 | 1 | 截断到 2s 后归一化 |
| 状态标准差 | 4 | 协方差先旋转到局部坐标系，再提取对角标准差，除以 5 |

固定尺度归一化，不从 val 拟合统计量。GT 位置、速度、身份和未来轨迹不进入网络特征。

模型为单层 GRU（hidden=64）接两层 MLP，20,492 个参数；输出未来六个时刻的二维 CV 残差，按预测时长/3s 缩放。最后一层零初始化，因此训练前严格等于 CV。

输出公式：`预测全局位置 = CV全局位置 + 局部残差 × 当前坐标旋转的逆变换`。

少于 3 次真实观测，或真实观测跨度不足 0.9s 时回退 CV。缺测标记可进入 GRU，模型不丢弃其他困难样本。

## 训练与选择

- 只训练有完整标签、且历史满足 GRU 条件的 train 锚点；GT 仅用来构造相对 CV 的监督残差。
- 种子 17，AdamW，学习率 1e-3，weight decay 1e-4，batch=512，梯度范数裁剪为 5。
- 均匀锚点采样，SmoothL1 损失（beta=1m），最多 50 epoch，开发集连续 8 epoch 无改善则停止。
- 用全部有标签的 dev 锚点 ADE@3s 选择权重，包括短历史的 CV 回退样本；初始化的 CV 也作为 epoch 0 候选。
- `train_gru.py` 不读取 `val.npz`。训练完成后固化 checkpoint SHA-256，再运行一次完整 val 评估。
- 一次随机种子实验，不声称多次重复实验的稳定性。

## 代码入口

- `prepare_train.py`：官方 train 文件清单、固定划分、按包恢复。
- `recover_archive07.py`：已知损坏的第 7 包恢复与官方对象校验。
- `infer_train.py`：按压缩包生成无 GT 输入的检测索引、格式化推理结果合并。
- `pipeline_train.py`：在文件恢复后安排分片推理，接续特征构建、训练和最终评估。
- GPU 通过 UUID 指定，避免 CUDA 默认排序与 `nvidia-smi` 序号不一致；使用对应物理编号 4/5/6 的 RTX 5880。
- `build_gru_dataset.py`：真实跟踪历史及标签数组；源代码/输入哈希不一致时拒绝复用训练缓存。
- `gru_model.py`：因果特征编码和 GRU。
- `train_gru.py`：只读取 train/dev 的训练与 checkpoint 选择。
- `evaluate_gru.py`：相同 val 锚点上的 CV/CTRV/GRU 对照，并断言 CV、CTRV 完整复现旧指标。
- `test_gru.py`：未来信息拒绝、GT 不进特征、坐标不变性、残差旋回、padding、不改变 CV 初始化及可学习性测试。
- `smoke_train_scene.py`：在真实 train 场景上验证雷达、跟踪历史、特征、损失和梯度；不保存模型权重。
- `audit_gru.py` / `report_gru.py` / `plot_training.py`：独立复算、生成实际结果报告和训练曲线。

服务器运行产物位于 `BEVFusion/trajectory_prediction/`：

- `train_data_v1/split.json`：固定场景名单；`initial_data_audit.json` 保留补齐前检查结果。
- `train_data_v1/partXX_predictions/`：固定 BEVFusion 权重产生的 train 检测；`detections.json` 为完整合并结果。
- `gru_data_v2/{train,dev,val}.npz`：特征、基线、标签及评估元数据。训练时只把 `features`、`length` 喂给网络。
- `gru_run_v1/{config,history,training_summary}.json` 和 `best.pt`：训练记录与选定权重。
- `outputs/gru_val_v1/summary.json`：已完成的完整 val 对照结果，包含逐组和逐场景指标。
- `outputs/gru_zero_smoke/`：仅用于检查评估管线的零残差模型，不是训练成果。

评估继续使用此前的 50m、car、当前帧一对一匹配、固定真值身份和完整 3s 标签口径。成功匹配后的 ADE/FDE 不包含漏检/误检惩罚；代价 8 曾在 val 上选择，继续披露这一限制。

## 复现入口

在服务器 `BEVFusion` 项目根目录运行，已有流水线支持复用完成的检测分片和结果：

```bash
runtime/bin/python trajectory_prediction/pipeline_train.py
runtime/bin/python trajectory_prediction/audit_gru.py \
  --output trajectory_prediction/outputs/gru_val_v1 \
  --training trajectory_prediction/gru_run_v1 --data trajectory_prediction/gru_data_v2
```

独立重复训练时使用新的输出目录，避免覆盖已选中权重；GPU 用实际设备 UUID 指定：

```bash
CUDA_VISIBLE_DEVICES=GPU-09bdba2a-2229-aeaa-5015-32b950691d33 \
  runtime/bin/python trajectory_prediction/train_gru.py \
  --data trajectory_prediction/gru_data_v2 --output trajectory_prediction/gru_repeat_run
runtime/bin/python trajectory_prediction/evaluate_gru.py \
  --data trajectory_prediction/gru_data_v2/val.npz \
  --checkpoint trajectory_prediction/gru_repeat_run/best.pt \
  --baseline trajectory_prediction/outputs/val_v1/summary.json \
  --output trajectory_prediction/outputs/gru_repeat_val
```
