# 多场景、单动作和长路线采集

从仓库根目录运行。先按[三维采集指南](navigation_3d.md#准备物理采集)设置场景文件和仿真环境。默认配置支持平地、上楼和下楼。使用同一套输入完成这三类任务的候选预览与实走。

## 先看候选，再实走

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
cfg=config/navigation.collection.example.json
out=runs/my_batch
bash scripts/collect_navigation3d.sh --batch "$cfg" --output "$out" --plan-only
python -m json.tool "$out/progress.json"
bash scripts/collect_navigation3d.sh --batch "$cfg" --output "$out" --resume --gpus 0
```

首次运行使用新目录。预览仅建图并生成首轮候选，不启动 Go2。可以跳过预览，直接运行最后一行并去掉 `--resume`。续采必须保留原配置、场景清单和中间产物。若改了输入资产、地图配置或配额，请另开输出目录。按实际空闲 GPU 修改列表，同一张卡在本批次同时只运行一次实走。每次实走进程退出后才会复用该卡。

## 怎样选场景

[示例](../config/navigation.collection.example.json)直接指定一栋双层建筑和各层语义 JSON。相对路径以批配置所在目录为基准。要批量采集，复制该文件并把 `scenes` 换为以下任一来源，按数据集修改 `asset_metadata`，需要时用 `map_config` 指定统一建图配置。

- `"scene_root": "../runs/buildings"` 递归寻找每栋楼的 `scene.usda` 和 `floor_N/scene.json`。楼名取自建筑目录名。遇到 `acceptance.json` 时，只读取其通过验收的建筑，停止下钻该目录。
- `"acceptance": "../runs/buildings/acceptance.json"` 从生成器验收报告读取通过的 runs。
- `"scenes": [{"navigation":"../runs/my_xyz_map"}]` 复用已完成的 XYZ 地图。也可以列出多栋建筑，或按示例逐项写 `id`、`usd`、`floors`。同一建筑或同一源文件不能重复登记。

默认选择 train。目录可按 train、val、test 分组，也可写 `"scene_splits":{"train":["house_a"],"val":["house_b"],"test":[]}` 或提供等价的 JSON 文件路径。清单应覆盖全部建筑且不相交。每批用 `split` 选择一个集合。各层属于同一栋楼。未分组的建筑默认归 train。每栋建筑建图一次，多个任务共享该图。

## 两类轨迹

| 配置 | 对每栋所选建筑的含义 |
| --- | --- |
| `actions` | 分别设置 `flat`、`upstairs`、`downstairs` 的实走成功条数。平地默认 1–4 米。楼梯只保留短接近段、楼梯及平台、短离开段。 |
| `journeys` | 设置自动的长路线成功总数。默认在连通支撑面上选起终点，按 6–80 米筛选，允许同层、向上或向下跨层。不会要求每一条都过楼梯。 |
| `fixed_journeys` | 逐条指定建筑及地面 XYZ，不按每栋重复添加。固定点不可通行或实走失败时记录缺口，不偷换起终点。 |

如需预览桌下空间，请参照[四类规划示例](navigation_3d.md#在-cpu-上试跑四类规划)。批配置中的 `actions.under_table` 仅在 `--plan-only` 下可设为正数。生成的钻桌候选带有 `planning_only=true`。正式采集会拒绝含钻桌配额的批次，包括从这种预览直接续采。请在新配置中移除该配额或设为零，并使用新的输出目录。

只需保留计划采集的配置项。若只采跨层长路线，可在 `journeys` 内增加 `"task_types": ["upstairs","downstairs"]`。若需要物体终点，设置 `"endpoint_mode":"object"`，用房间代表起点和可通过关系指认的目标，默认每个目标每轮最多一条。可进一步指定 `target_ids` 和 `episodes_per_target`。默认的 `support` 不要求目标附近存在物体。

以下字段可放在示例的最外层。坐标单位是米，Z 为地面高度。可选的 `instruction` 会优先作为主指令。该例使用示例场景的点位，其他场景需换成相应坐标。

```json
"fixed_journeys": [
  {
    "scene_id": "scene02_native_xyz",
    "start_position_m": [6.58, 5.04, 0.0],
    "goal_position_m": [3.50, 3.92, 3.2]
  }
]
```

短动作和长路线使用同一套三维支撑图、A*、环境凸多面体和 Go2 控制器。平地的默认外缘余量为 5 cm，梯段为 10 cm。楼梯动作筛选上下平台的进出空间，不要求在楼梯中线行走。

## 训练通道

批采只在导出成功实走时生成[有方向的局部训练通道](navigation_3d.md#从实走轨迹生成训练通道)。从 `progress.json` 的 `dataset` 打开索引，读取 `training_corridor` 和 `training_annotations`。环境几何仍供规划和控制使用。续采的导出目录名包含训练标注版本，原有的旧格式导出目录会保留。已完成的旧训练包也可以用 `scripts/label_navigation_dataset.py` 单独补标。

## 指令、质量控制与续采

- 先验收实走，再由实测位姿、楼层和目标描述生成中英文 `short`、`detailed`。动作以短句为主，例如“上楼”。长路线按顺序描述距离、转向、梯段、目标和停车。角度与距离经过简化，不能用作控制器真值。主字段 `instruction` 按 `language` 选择 zh 或 en，人工指定的文本原样保留。无需在线语言模型或密钥。
- 配额只统计成功实走。分组优先覆盖不同目标或终点区域及楼层对。同一组跨轮去重。每轮按剩余条数乘 `candidate_factor` 选候选，首轮受 `round_size` 限制。后续按新种子补足，物体目标模式会扩展有序候选范围。自动组最多 `max_rounds` 轮。
- 上楼时，控制器按当前路线的上坡方向和四足支撑判断是否已完全踏上平台。在平台边缘停滞时，先尝试短时向前迈步。满足姿态和边缘距离检查后，可暂时调整一条腿的关节目标。若偏航时一只前脚被低一级台阶卡住，优先调整该脚，再处理后脚。执行记录中的 `front_step_assist`、`rear_step_assist` 标出这些时刻。折返时，若四脚已进入有支撑的平台，机身沿下一段水平路线前进超过 12 厘米、垂直和横向误差均小于 12 厘米，且仍处于该段之内，则继续前进，避免掉头重访身后的中间拐点。该判断不适用于最终目标。没有额外的机器人中心通道或楼梯中线约束。
- 对启用恢复扰动的上楼样本，首轮实走若为 `stuck` 或 `timeout`，且 `retries` 至少为 1，允许在重试预算内再实走一次。起终点、通道、路线、时限、验收条件不变，恢复扰动的种子加 1。每次实走单独记录在 `attempt_*`，实际种子见 `episode.json` 的 `effective_progress_recovery.sampling_seed`。重试前的物理拒收原因保留在 `result.json` 的 `initial_rejection`。统计首轮通过率时只读取初次实走。已写入拒收结果的旧候选不会因 `--resume` 自动重跑。
- 跌倒、卡住、越界等失败保留诊断，不进训练集。仿真异常最多额外重试 `retries` 次，每次进程上限 `timeout_s` 秒。相机标定超差重试后仍失败时拒收该条，自动组继续换候选。其他持续异常暂停该组，修复后用原命令加 `--resume`。采集中断后先确认原进程已退出。续采校验成功记录并跳过已完成的实走。
- `manifest.json` 固定输入清单。查看 `progress.json` 的 `successes`、`requested`、`quota_met`、`failed_scenes` 和各组的 `remaining`、`skipped`、`error`、`rollouts`。原始任务与日志在 `scenes/<建筑>/<组>/round_*/`。候选条数和实走条数分开记录。
- 完成后从 `progress.json` 的 `dataset` 读取本次校验过的导出目录。主索引是 `episodes.jsonl`，仅含成功记录。没有成功样本时不生成空数据集。正式采集返回 0 表示配额已满，2 表示存在缺口，1 表示配置或运行错误。预览返回 0 仅表示规划过程没有报错。

批次组织与目标覆盖参考 [VLNVerse 项目](https://sihaoevery.github.io/vlnverse/) 链接的 [VLNTube 批处理入口](https://github.com/william13077/VLNTube/blob/main/vistube/run_pipeline.sh)和[目标选择代码](https://github.com/william13077/VLNTube/blob/main/vistube/stage3_render_video.py)。本项目保留自身的物理实走和数据格式。
