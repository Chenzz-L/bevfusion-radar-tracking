# 数据与复现约定

核心测试无需数据。完整跟踪/预测实验需要用户自备 nuScenes trainval、官方地图、预训练 BEVFusion 检测结果及雷达缓存。

仓库保留了原研究脚本的相对目录约定：可将此仓库克隆为工作区下的 `BEVFusion`，数据目录位于同级 `nuscenes_trainval_val`。也可对支持的入口传入 `--dataroot` / `--project`；以各脚本 `--help` 为准。

```text
workspace/
├── nuscenes_trainval_val/     # maps, samples, sweeps, v1.0-trainval
└── BEVFusion/                # 本仓库
    ├── full_val/
    │   ├── predictions/pred_instances_3d/results_nusc.json
    │   └── tracking_five_radars_v1/five_radar_updates.json
    └── trajectory_prediction/
        ├── train_data_v1/    # split.json, data_root.json, detections.json
        └── gru_data_v2/      # train/dev/val.npz，历史特征与监督标签
```

雷达观测、跟踪参考分支和各类哈希校验文件不是下载后自动存在的；依次完成雷达审计、跟踪对照和特征构建后才能训练 GRU。`run_baselines.py` 保留了对历史参考结果的核对，因此不能把任意检测 JSON 当作已完成的整套缓存。

`build_gru_dataset.py` 给出样本构建实现。原工程中的数据恢复、归档修复和服务器调度脚本未纳入展示仓库；本仓库不提供自动下载 nuScenes 的脚本。

旧文档中的 `runtime/bin/python` 表示原实验解释器，迁移时换成当前环境的 `python`。旧文档中的 `/path/to/...` 均为替换后的示例路径。当前发布保留源代码和历史结果，未从原始传感器文件重新跑全量实验。
