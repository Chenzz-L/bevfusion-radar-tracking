"""Render actual GRU training and frozen full-val comparison results."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation', type=Path, required=True)
    parser.add_argument('--training', type=Path, required=True)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = json.loads(args.evaluation.read_text())
    training = json.loads(args.training.read_text())
    dataset = json.loads(args.dataset.read_text())
    assert result['checkpoint_sha256'] == training['checkpoint_sha256']
    c = result['coverage']
    lines = ['# GRU 残差轨迹预测：训练记录与完整 val 结果', '',
        '只训练了轨迹预测 GRU；BEVFusion 使用原有官方预训练权重。跟踪输入固定为雷达辅助关联 + 不匹配代价 8。', '',
        f"训练/开发场景：{dataset['train']['scenes']} / {dataset['dev']['scenes']}，均来自官方 train，按场景互斥。",
        f"训练集有标签锚点 {dataset['train']['labeled']:,} 个，其中满足 GRU 历史要求 {dataset['train']['usable_labeled']:,} 个；"
        f"开发集有标签锚点 {dataset['dev']['labeled']:,} 个。", '',
        f"有预测锚点的训练/开发场景：{dataset['train']['scenes_with_predictions']} / "
        f"{dataset['dev']['scenes_with_predictions']}；空场景保留在清单中，不构造虚假样本。", '',
        f"模型参数 {training['parameters']:,}；实际运行 {training['epochs_run']} epoch，开发集选中 epoch {training['best_epoch']}。",
        f"开发集 CV ADE@3s={training['dev_cv_ade_m']:.4f}m，选中模型 ADE@3s={training['dev_ade_m']:.4f}m。",
        f"固定权重 SHA-256：`{training['checkpoint_sha256']}`。", '',
        f"完整 val：150 场景、6,019 帧；发布预测 {c['prediction_anchors']:,} 个，"
        f"评分 {c['scored_prediction_anchors']:,} 个，符合协议的 GT 覆盖率 {100*c['eligible_gt_coverage']:.2f}%。",
        f"GRU 实际使用 {result['usage']['gru_used']:,} 次，短历史 CV 回退 {result['usage']['cv_fallback']:,} 次。", '',
        'CV 和 CTRV 指标已逐组复现前一阶段记录；GRU 使用完全相同的锚点、标签与起点。', '']
    groups = [('all', '全部评分车辆'), ('moving', '运动车辆'), ('stationary', '静止车辆'),
              ('moving_radar_supported', '运动且当前有雷达'), ('turning', '转弯'),
              ('straight_steady', '近似匀速直行'), ('accelerating_or_braking', '加减速')]
    for group, title in groups:
        stat = result['models']['cv'][group]
        lines.extend([f'## {title}', '', f"{stat['count']:,} 个锚点，{stat['distinct_targets']:,} 个不同车辆。单位：米。", '',
                      '| 预测器 | ADE@3s | FDE@1s | FDE@2s | FDE@3s |', '|---|---:|---:|---:|---:|'])
        for model in ('cv', 'ctrv', 'gru'):
            m = result['models'][model][group]
            lines.append(f"| {model.upper()} | {m['ade_3s_m']:.4f} | {m['fde_1s_m']:.4f} | "
                         f"{m['fde_2s_m']:.4f} | {m['fde_3s_m']:.4f} |")
        lines.append('')
    lines.extend(['## 对照与边界', ''])
    for comparator in ('cv', 'ctrv'):
        a, b = result['models'][comparator]['all'], result['models']['gru']['all']
        lines.append(f"- 全部评分车辆，GRU 相对 {comparator.upper()}：ADE 降低率 "
                     f"{100*(1-b['ade_3s_m']/a['ade_3s_m']):.2f}%，FDE@3s 降低率 "
                     f"{100*(1-b['fde_3s_m']/a['fde_3s_m']):.2f}%（负值表示退化）。")
        changes = [(name, values['gru']['ade_3s_m']-values[comparator]['ade_3s_m'])
                   for name, values in result['per_scene'].items() if values['gru']['count']]
        improved = sum(change < 0 for _, change in changes)
        worsened = sum(change > 0 for _, change in changes)
        worst_scene, worst_change = max(changes, key=lambda item: item[1])
        lines.append(f"- {len(changes)} 个有评分锚点的场景中，相对 {comparator.upper()}："
                     f"{improved} 个场景 ADE 改善、{worsened} 个退化；"
                     f"最大退化为 {worst_scene}，ADE 增加 {worst_change:.4f}m。")
    lines.extend(['- 模型按开发集 ADE 选择，完整 val 不参与梯度更新、归一化统计或早停选择。',
        '- 代价 8 曾使用 val 选参；预训练检测器本身使用官方 train 训练，不能把 GRU 的场景划分称为整个感知系统的全新独立测试。',
        '- 这是成功匹配后的条件预测误差，不包含漏检/误检惩罚，不是官方 prediction challenge 成绩。',
        '- 一次种子实验；相邻轨迹窗口有关联，不声称统计独立或显著性。',
        '- 无地图和邻车交互输入；成功与退化场景均应结合分组结果解释。', '',
        '## 实验文件', '',
        '- `audit.json`：逐条导出指标复算、回退一致性与场景/哈希审计。',
        '- `history.json`、`config.json`、`training_summary.json`、`best.pt`：完整训练记录及选中权重。',
        '- `training_curve.png` / `training_curve.svg`：训练损失和开发集选模曲线。',
        '- `forecasts.jsonl.gz`：包括未匹配锚点和 CV 回退的全部预测，支持复查具体案例。', ''])
    args.output.write_text('\n'.join(lines), encoding='utf-8')


if __name__ == '__main__':
    main()
