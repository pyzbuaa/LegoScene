# 短动作采集的质量筛选与统计

先按 [三维导航环境](navigation_3d.md) 准备 USD、仿真环境与空闲 GPU。[短动作示例](../config/navigation.actions.example.json)分别为平地、上楼和下楼设置实走配额。把 `scenes` 换成不同建筑的 USD 及楼层文件，也可以指定 `scene_root`、已验收清单或已有 XYZ 地图。目录约定见[批量采集指南](batch_collection.md)。

```bash
cfg=config/navigation.actions.example.json
out=runs/short_actions
bash scripts/collect_navigation3d.sh --batch "$cfg" --output "$out" --plan-only
bash scripts/collect_navigation3d.sh --batch "$cfg" --output "$out" --resume --gpus 0
```

预览只产生地图及候选。正式执行前检查 progress.json 里的 failed_scenes、skipped 和 rejected。切换代码、源场景或采样设置时，用新的输出目录。预览后开始实走或恢复同一批次时使用 `--resume`。钻桌仅支持[静态规划预览](navigation_3d.md#在-cpu-上试跑四类规划)，不纳入物理验收。使用一个新种子补采时需要跨批次检查路线 key，避免重复计数。

## 楼梯支撑

环境通道和脚尖的实测坐标保持不变。对抬高的足端，沿梯段的路线高度仅用于定位候选支撑层。只有实际投影覆盖、在一步高差内、平坦且高度唯一的踏面才可代替脚高参与支撑余量计算。足端抬升还必须超过支撑容差。重叠的同高单元可以合并。踏面边界有歧义、斜面、空洞、水平平台或低抬脚保留原估计。首尾缓坡仅在恰好一侧紧邻同向梯段且存在真实高差时纳入。两侧都有梯段的连接段保留平台原有的支撑判断，以免在转弯时丢失保护。当前余量、预测余量和横向采样采用一致的高度依据。steps.jsonl 中的 foot_xyz_m 仍为原始脚位，corridor.foot_support_reference_z_m 为用于支撑估计的高度，并非接触传感器。

下楼短动作在简化路径时保留高处平台最后一个支撑点。继续检查净空、支撑连续性、出口方向与距离。

## 质量门槛

物理成功后，生成指令之前，检查全部控制状态。以下任一条件都会拒收整条示范。原始日志仍保留，拒收项不占训练配额。

- recovery_used 表示使用进度脱困、随机扰动脱困、转向恢复、平台恢复或单腿辅助。
- excessive_rollback 表示沿同一有向航段，从历史最远位置回退超过 0.25 米。切换航段时重新统计，允许正常折返。缺少航点编号的旧日志只在单段起终点能核对时计算。
- reverse_stair_leg 表示生成描述的分段算法检测到反向爬升或下行。
- outside_environment 表示有机身参考点未被环境通道覆盖。
- incomplete_motion 表示存在失败状态或缺少末尾停车。

版本 1 的回退门槛定义在 legoscene/navigation/spatial/quality.py。普通速度修正不算脱困。捕获目录的 trajectory_quality.json 和 result.json 保存审查结论。独立运行指令阶段时，输出目录也会写入质量报告。导出会重新检查原始状态，避免历史指令文件绕过筛选。

## 解读统计

- statistics.json 按 overall、by_scene、by_group、by_scene_group 汇总。progress.json 保留每条路线和分组的中间结果，dataset 指向已校验的导出。内容按检查点覆盖，续采时不要把历史快照相加。
- routes 只计已有 attempt 目录的候选路线。attempts 包含失败重试，retries 为额外次数。首试和重试后成功均要求仿真状态为 success 且观测元数据完整。first_rate、final_rate、accepted_rate 的分母都为 routes。启动或校验错误会计入失败，零分母写 null。
- accepted 是通过质量筛选的示范条数。只有 phase 为 finished 且 dataset 非空时才能确认训练包已导出。通过条数不足时返回码 2，已导出的合格样本仍可使用。
- attempt_failures 按尝试统计原因，rejections 按最终拒收路线统计，quality_flags 是多选标签。规划失败、场景错误和缺少候选另列，不混入实走分母。按成功配额补采的完成比例不能用作模型成功率。
