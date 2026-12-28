# Go2 三维导航数据采集

这套可选流程从 LegoScene 建筑的 USD 和分层元数据构建三维支撑图，自动采样起终点并用 A* 搜索路径。环境通道用于筛选候选和约束 Go2 执行。物理轨迹通过验收后，导出器再沿实测路线生成用于训练的局部凸多面体通道。

原有二维命令、配置和数据格式均保留。三维流程有独立的建图、采样、实走、指令和导出入口，批采由 [collect_navigation3d.sh](../scripts/collect_navigation3d.sh) 调用。需要多栋建筑、长短路线配额、补采或断点续采时，参阅[批量采集](batch_collection.md)和[短动作验收](short_actions.md)。

## 在 CPU 上试跑四类规划

在 Linux 仓库根目录使用项目的 Python 环境。以下命令通过现有的 `assets` 依赖组安装 USD、SciPy 和 Pillow。示例脚本会在一个新目录生成两层平台、十级台阶和有横向开口的矮桌。无需模型权重、API 密钥或 Isaac Sim。

```bash
uv sync --extra assets
source .venv/bin/activate
python scripts/make_navigation3d_demo.py runs/demo_inputs
bash scripts/collect_navigation3d.sh --batch runs/demo_inputs/batch.json \
  --output runs/demo_plan --plan-only
python -m json.tool runs/demo_plan/progress.json
```

在 `progress.json` 的 `groups` 里检查平地、钻桌、上楼、下楼的候选。随附示例预期 `candidates=4` 且 `successes=0`。进入各轮 `tasks` 目录，读取 `episodes.jsonl` 中的三维路点和 `environment_corridor.cells`。预览阶段没有物理执行，`robot_traversal_verified` 为 `false`，也不会生成训练样本。再次运行请换新目录。

## 准备物理采集

1. 复制[多场景配置](../config/navigation.collection.example.json)或[四个短动作配置](../config/navigation.actions.example.json)，填入建筑 USD 和每层的场景 JSON。路径以对应 JSON 所在目录为基准。没有物体语义目录时可去掉 `asset_metadata`，物体目标模式需要有效的语义信息。Scene02 路径用于展示文件布局，场景资产由使用者提供。
2. 将 `map_config` 指向一份[统一地图配置](../config/navigation.spatial.xyz.scene02.unified.json)。如果复制了配置，检查其中与路径相关的字段，尤其是 `planning.passage_execution_config`。按 USD 中实际地板与踏面的 prim 路径设置 `walkable_prim_patterns`。场景应以米为单位、Z 轴向上，并包含碰撞几何和真实支撑面。
3. 在普通和[低姿态配置](../config/navigation.spatial.xyz.scene02.wtw-crouch.json)的 `locomotion` 中指定 Isaac Sim 与 Isaac Lab 2.x 可用的 Python、Isaac Lab 根目录、本地 Go2 USD 和策略文件。CPU 建图和仿真可以使用不同解释器。批采外层默认使用 `python3`，可设置 `LEGOSCENE_CPU_PYTHON`。仿真子进程使用 `locomotion.python`。
4. 平地和上下楼使用 [NaVILA-Bench](https://github.com/yang-zj1026/NaVILA-Bench) 的 Go2 vision 策略。钻桌使用 Walk These Ways Go2 的 `body_latest.jit`、`adaptation_module_latest.jit` 和 `actuator_network.pt`，后两个路径在[步态配置](../config/navigation.spatial.wtw-profile.example.json)中。模型、机器人和场景资产均不随代码分发。控制器出处和许可见 [locomotion](../legoscene/navigation/locomotion/)。
5. 先按[批量采集示例](batch_collection.md)运行 `--plan-only`。确认没有失败场景、路线类型和目标数量符合预期，再用同一套输入、同一输出目录和空闲 GPU 执行 `--resume --gpus 0`。更改场景或控制器配置后，请使用新的输出目录。

## 每个时刻怎样对齐

| 记录 | 可以读取的信息 |
| --- | --- |
| 规划任务 | 楼层、起终点、指令、A* 路点、通道凸体和平面约束 |
| 控制状态 | `index`、`time_s`、机身位姿和速度、关节、足端、运动命令和通道余量。低姿态任务另有姿态阶段 |
| 相机帧 | RGB、深度、相机内外参、时间和 `state_index` |
| 训练标注 | 每个状态对应的轨迹段、凸体归属、左右几何净空、支撑面、顶部和监督掩码 |

用 `episodes.jsonl` 中的路径查找样本文件。控制状态通常为 50 Hz，相机约为 10 Hz。跨频率关联使用 `state_index` 并核对时间戳。路径长度和姿态来自执行记录，候选点的几何可行性与物理验收结果分别保留。

## 自动选择四类任务的起终点

默认配置 `config/navigation.spatial.xyz.scene02.unified.json` 设定 `planning.minimum_headroom_m = 0.33`。平地、上楼、下楼、钻桌在同一张支撑图中选点和运行 A*。33 厘米指相对当地支撑面的垂直净空，含等于阈值的情况。水平宽度、支撑连续性、台阶高度和边的连续碰撞检查仍然有效。构图和路线简化时检查支撑面外缘的 5 厘米余量，相邻踏面在允许高度差内连通。选出的路径还需满足对应步态的净空和姿态要求。

首次使用一个场景，或改变净空、场景、支撑层和碰撞设置后，需要重新建图。历史地图按创建时的参数读取。输出目录须是新目录。

```bash
python scripts/build_navigation3d.py --output runs/my_xyz_map
python scripts/sample_navigation3d.py \
  --navigation runs/my_xyz_map \
  --per-task 1 --seed 1025 --output runs/my_xyz_tasks
```

- `planning_paths.jsonl` 保存通过长度初筛的自动规划路径。`execution_certified=false` 表示尚未通过控制器的静态通道检查，这些路径不进入可执行的 `episodes.jsonl`。两种文件均不能代替实走成功记录。
- 低姿态控制器仍要求原有机身包络有足够空间，广义通行图的 33 厘米阈值不能保证能完成实走。例如净空 35 厘米的候选允许规划，仍可能被低姿态执行检查拒绝。控制器按采集任务选择，普通导航不会自动在途中切换到钻桌控制器。
- 如需复现旧版双图实验，可以用旧站姿地图搭配 `--passage-navigation` 指定旧低姿态图。新图只传一次 `--navigation`。

- 平地仅在同一标高的 XYZ 子图中采样连通的两个点。它不能借其他楼层绕行。上楼和下楼使用整个支撑图，按楼层的实际标高限定方向。
- 钻桌使用统一支撑图和低姿态控制器。从 LegoScene 的 USD 实例名筛选桌子，在同一楼层的真实桌面下检查竖向净空、桌腿和连续支撑，再沿 X 或 Y 方向选取桌子两侧的可行节点。必须留出降姿、恢复站立和停车空间。当前支持轴向直穿，无法识别的物体或只能斜穿、转弯的开口不会自动入选。原始最短路径和拟合后的路线都要通过桌底，绕开的路径会被拒绝。
- 几何参考 A* 对给定起终点累加三维欧氏边长。实际行走路线在相同支撑图上使用离障碍及支撑表面外缘的软代价，转弯时优先利用具有足够同标高支撑空间的区域，并检查所用步态的净空条件。路程上限较紧时逐步降低软代价权重。参考最短路和实际行走路线分别记录。路径简化保留已有的边缘净空与必要转弯点，起终点与路程上限保持有效。钻桌任务还要求指定物体的桌下穿越条件成立。
- 查看 `suite.json` 的各类数量和 `complete`。四个子目录可分别传给 `scripts/render_navigation3d.py --tasks`，各自保留地图、控制器和校验信息。未达到配额时命令返回失败，已有结果和每类的 `sampling_report.json` 可用于排查。
- 每条任务的 `navigation_source.support_node_ids` 可在对应的 `support_graph.npz` 中重建 A* 路径。`reference_path_xyz_m` 和 `reference_length_m` 是统一地图上的最短路。`execution_rerouted` 表示是否为控制器重新选路。`execution_reference_path_xyz_m` 和 `execution_reference_length_m` 记录送入通道拟合的执行参考路线及其长度。`corridor_ground_path_xyz_m` 和 `corridor_ground_length_m` 是拟合后的通道地面线。`route.waypoints` 是控制器目标。物理实走里程应从采集到的机身状态计算。
- 单独采样某一类时，使用 `--navigation` 和 `--config`，例如 `{"endpoint_mode":"support","task_types":["upstairs"],"max_episodes":5,"seed":1025,"max_path_m":60}`。在同一地图上单独采钻桌时设置 `"task_types":["under_table"]`。普通任务默认最短 4 米，钻桌最短距离由净空和姿态切换决定。配置 `min_path_m` 可以显式指定下限。

## 从实走轨迹生成训练通道

采样和控制读取环境几何。实走通过物理验收后，单条导出和批量导出都会为带环境标注的样本增加训练通道。此步骤只使用 CPU。仅规划时还没有实测轨迹，不能生成这层监督。

| 数据集索引字段 | 用法 |
| --- | --- |
| `environment_corridor`、`environment_annotations` | 环境凸多面体及每个状态的全部空间归属，用于检查可通行空间和物理记录 |
| `navigation_corridor`、`navigation_annotations` | V2 实走路线窗口、支撑面、顶障和原始横截面，保留作几何复核 |
| `training_corridor`、`training_annotations` | 训练时成对读取。按时间排序的凸多面体和逐状态目标，频率为 50 Hz |
| `motion_envelopes` | 由记录中的 Go2 USD、关节顺序、关节角和根位姿重建的六向整机包络，绑定状态和资产摘要 |
| `passage_corridor` | 钻桌任务中，以碰撞网格求出的桌下地面连通空间 |
| `training_uncovered_state_count`、`training_height_count` | 未覆盖的机身中心采样数、可用于高度监督的状态数 |

### 轨迹窗口与局部横截面

原始导航窗口以实测机身水平轨迹为中心按时间拟合，容差 4 cm，单段最多 50 cm，两端各延伸 8 cm。宽度先在机身中心高度沿轨迹法线计算，取同一支撑层包含中心的连续开口。开口宽度不超过 2 m 时保留完整开口，允许左右不对称。更宽的空间，普通平地按左右各 35 cm，楼梯和低净空段按左右各 1 m 设置局部窗口。再与真实的环境凸体逐个求交，不跨墙壁、桌腿或空洞补凸包。以上范围不扣除狗的宽度或执行余量。低净空段的识别阈值为 60 cm，独立于采样所需的低姿态最小净空。

训练标注从 V3 起，在桌下净空重建、相邻踏面补全与运动高度裁剪之后，再限制沿实走轨迹的宽度变化。采样、A*、环境通道和低层控制保持原有行为。

1. 在各时刻的机身参考点高度沿局部法线求连通截面，取每个短段内共同可用的左右范围。按轨迹的水平进度双向计算总宽度上限，参考公式为 `W(s) = min_i(W_i + k |s - s_i|)`。默认 `k = 1.20`，沿路线前进 10 cm 时，名义窗口的总宽度最多变化 12 cm。停步期间没有额外的扩张距离。
2. 在各段的局部坐标系内分配左右空间。某一侧受阻时可向另一侧偏移。用进入、稳定、离开三个阶段的侧面半空间逐个裁剪原凸体，保留原来的所有障碍平面、桌底斜面与踏面。若机身轨迹轻微偏离拟合轴，裁剪面会为已记录的机身参考点保留空间。
3. `width_taper.max_span_change_m_per_m` 记录名义总宽变化率。各段的 `taper_start_m`、`taper_end_m` 按左、右顺序保存窗口半宽。实际连通宽度仍以裁剪后逐状态测量为准。遇到障碍、换向或支撑面变化时，局部截面可以更窄，变化率不构成全身通行保证。

V4 在宽度渐变之后处理楼梯折返。两端需有同向升降的台阶，进出方向相反，平台轨迹至少 40 cm，且全段位于同一个已验证的水平环境凸体内。识别时按水平进度向两侧各观察最多约 1.2 m，检查进出方向向量的夹角余弦小于 −0.3。缺失支撑、跨障碍分块、跨层、斜面及钻桌数据均不做此处理。

对每段实际开口取中点和半宽，以内接 32 边形近似圆端。先把各圆端裁回各自的侧面约束及原平台，再构造平台内共享的凸包，最后逐段重新裁剪。只允许窗口沿局部行进方向向两端各延长最多一个平台段的最大开口宽度。原有左右边界、地面、顶面和环境约束继续生效。重新计算每个状态的横截面，任一侧净空变化超过 1 微米则停止导出。训练通道的 `landing_turns` 记录环境凸体 ID 和左闭右开的段索引范围。原始轨迹和未加圆角的导航窗口仍保留。

最终的 `left_clearance_m` 和 `right_clearance_m` 在训练凸体上重新计算，仅取当前段内包含机身中心的连续横截面。两者相加得到该位置的训练宽度，可能受窗口边缘限制。原始宽度保存在同名字段加 `source_` 前缀的字段中。单个凸体上的 `width_m` 是投影跨度。判断整机能否通过还要考虑身体扫过的区域、足端和执行状态。

### 高度监督

- 平地和楼梯按实际支撑面取下边界。用实走时的关节角和朝向做正向运动学，计算各连杆的可见网格与碰撞体包络。在每个局部凸体中，取水平投影与其相交的邻近时刻的最高点，顶部预留 10 cm，再按现场顶障裁剪。楼梯按踏面分开，允许身体同时跨过数级。顶部余量不改变横向范围和脚下支撑面。转向时，只有实走中确实跨过、共享边缘且高差在允许范围内的相邻踏面，才会补入同一横截面。每级保留独立的凸体和支撑面。
- 钻桌段从地面量到当地第一个上方障碍物，有横梁时取横梁底部，桌腿占地剔除。斜顶沿平面计算。仅有净空下限时记为 `prior_lower_bound` 并关闭高度监督。桌前、桌后的正常行走仍按运动包络设置。桌下局部重建要求同一水平支撑面和记录中一致的 `overhead_passage.prim_path`。
- 高台支撑突变记录在 `support_jumps` 中。逐状态 `motion_phase` 可提供 `step_up` 或 `step_down`。只有记录中明确标出腾空阶段（如 `flight`）且采集方已验证空中自由空间、在 episode 上写入 `aerial_free_space_validated=true`，才使用腾空包络的底部和顶部。腾空下边界向下留 2 cm，上边界向上留 10 cm，两者均受环境限制。混合起落阶段以逐状态上下界为准。证据不足的过渡段标为 `unverified_transition`，不参与高度监督。当前流程未添加高台跳跃控制器。
- `floor_z_m` 和 `ceiling_z_m` 是世界坐标上下界，`height_m` 为垂直跨度，单位米。只对 `covered` 且 `height_mask` 为真的状态计算高度损失。保留 `height_status` 区分实测净空和动作范围。`body_clearance_conflict` 为真提示保守包围盒存在垂直净空冲突，空值表示证据不足。精确桌下净高可单独监督。该筛查无法证明整机无碰撞或动态可达。
- `A @ xyz <= b` 为单个凸体的半空间约束，`vertices` 给出顶点。台阶边缘允许共面连接，长度和高度均以米计。

每行的 `segment_index` 定位当前有向段。`tangent_xy` 是沿实走进度的水平单位向量，原地不动的整条样本用零向量。`progress_m` 是拟合路线的水平累计进度，单位米。段的 `state_range` 是左闭右开的状态索引区间。逐状态的 `containing_cell_ids` 只列出当前段内实际包含机身参考点的凸体。同一点折返时可有不同的方向和编号。环境越界状态保留 `covered=false` 和空列表。训练时对未覆盖状态使用掩码。训练标签包含未来实走信息，在线推理时应避免把它们当观测输入。

以下示例从新导出目录读取一帧及其训练目标。

```python
import json
from pathlib import Path

root = Path("runs/my_dataset")
episode = json.loads((root / "episodes.jsonl").read_text().splitlines()[0])
nav = json.loads((root / episode["training_corridor"]).read_text())
frame = json.loads((root / episode["frames"]).read_text().splitlines()[0])
target = json.loads((root / episode["training_annotations"]).read_text().splitlines()[frame["state_index"]])
segment = nav["segments"][target["segment_index"]]
by_id = {c["id"]: c for c in nav["cells"]}
polyhedra = [by_id[name] for name in segment["cell_ids"]]
```

三维导出脚本根据来源的 `schema_version` 校验格式。请将二维和三维样本分别导出。二维用户可继续使用原有命令。

已有环境通道的旧数据可以离线升级为新训练包。命令保留原包，复制 RGB-D 到新目录。统一导出、批量采集最终导出和离线升级都使用同一套训练标注。生成时需要安装项目的 assets 依赖，能读取记录所用的 Go2 USD，钻桌还需要原始场景 USD。生成后校验可以脱离原始 USD，按包内保存的几何证据复算标签。

新导出的训练通道使用 `training_height_version=7`，仍可读取和核验 1 至 6 版。除了各时刻机身中心的覆盖，还会检查相邻中心连线是否被凸体并集连续覆盖。若接缝出现空隙，依次尝试 1、2、4、8 mm 的局部重叠，并保留父凸体限制。仍有空隙时拒绝导出。旧包升级前请保留原始实走、机器人几何与场景文件。

```bash
python scripts/label_navigation_dataset.py --dataset "$OLD_DATASET" --output "$NEW_DATASET"
python scripts/export_navigation3d_dataset.py --verify "$NEW_DATASET"
```

### 查看带通道的录像

渲染需要 OpenCV（`cv2`）、Pillow 和带 H.264 编码器的 FFmpeg。如需单独准备，可安装 `opencv-python-headless` 和 `pillow`。单视角从训练包读取前视 RGB、光轴深度、内外参以及实走标注。双视角另外需要同一条原始录像的 `steps.jsonl`、跟拍图像、DejaVu Sans 和中文字体。多条轨迹的包用 `--episode-id` 指定其中一条，单条包可省略。

```bash
python scripts/render_training_corridor.py --dataset "$NEW_DATASET" --episode-id "$EPISODE" \
  --output front.mp4
python scripts/render_training_corridor.py --dataset "$NEW_DATASET" --episode-id "$EPISODE" \
  --overview-dir "$RAW_EPISODE_DIR" --font "$CJK_FONT" --output paired.mp4
```

青色半透明面标记局部通道。外缘按实测深度处理遮挡，相邻凸体内部的共边不描线。橙色箭头沿实走轨迹投影在支撑面附近，显示时对步态抖动做小幅平滑（偏移最多 2.5 cm），不改动原始坐标。默认向前展示约 3.2 m。V4 折返前只画到平台末端，进入平台后保留连续的平台外轮廓并显示回程梯段。真实踏步、平台和墙体交界处仍保留棱边。加 `--preview` 可把预览帧写入新目录。上楼双视角末尾默认切换到同步前视 1.5 秒以避开跟拍相机遮挡，`--front-tail-s 0` 可取消切换。保留原始 RGB-D 用于训练，带标注的视频只用于复核。

## 用于采样和控制的环境通道

`sample_navigation3d.py` 生成的自动任务和固定起终点任务均使用一套环境几何。给定地面路线后，环境几何取决于场景碰撞体、支撑面和环境测量设置。单独为地面路线生成标签时可以完全跳过机器人地图和策略。

- 采样和控制使用 `environment_corridor.json`。每个凸体含世界坐标顶点、半空间 `A @ xyz <= b`、支撑平面、水平长度 `length_xy_m`、宽度 `width_m` 与沿世界 Z 轴的高度 `height_m`。单位为米。
- 执行读取同一份 `environment_corridor`。平地、钻桌、水平平台的默认余量为 5 cm。原有建图和端点净空检查仍使用 `planning.environment_margin_m`，默认 0.05 米。相邻踏面及重叠单元先取并集，内部连接面保持连通。
- 新采样的上楼、下楼任务另存 `route.stair_edge_margin_m`，默认 0.10 米。可在建图时设置 `planning.stair_edge_margin_m`，取值范围为基础余量至 0.20 米。规划器与控制器按路段高差和坡度识别楼梯，高差绝对值超过 1.5 cm 且坡度绝对值超过 10% 时沿路径左右法向检查支撑。这样可避免接近段的终点落在首级台阶上就提前转向。10 cm 是两侧各自的总软余量。额外代价用于路径选择及机身和足端的运动预测，保留原始可通行图、训练几何、前后方向余量与平台转向条件。实际使用的侧向余量记录在 `steps.jsonl` 的 `corridor.edge_margin_m`。
- 使用既有地图重新采样即可采用新的默认值。已保存的单余量任务按其记录的参数执行和复核。
- 每个状态在 `environment_annotations.jsonl` 有一行，包括 `state_index`、`time_s`、`root_xyz_m`、`containing_cell_ids` 和 `covered`。RGB-D 帧用 `frame.state_index` 查找同一时刻。重叠时保留全部单元，未覆盖时返回空列表并计数。旧版样本没有这组字段，仍可按原格式读取。

环境生成器从 USD 碰撞三角形提取支撑面，沿路线按踏面边缘和上方障碍切分，逐面扩展凸体。楼梯相邻单元可在踏步边界共面相接。桌板、横梁和桌腿可能形成多层、宽度不同的局部空间。地面空洞、墙体和障碍不能穿入单元内部。结果为沿路线的保守局部覆盖，无法保证全局最大体积或完整机身可通行。若 `ceiling_limited=false`，高度截到 `planning.environment_survey_height_m`（默认 4 米），表示在该范围内没有遇到更低的顶障。台阶连接高度与坡度可由 `planning.max_step_m` 和 `planning.max_grade` 设置。

以下命令只用 CPU。第一种输入为地面 XYZ 点的 JSON 数组，配置只需 `scene_usd`、`walkable_prim_patterns`，可选 `planning`。第二种使用历史物理数据，写入独立的索引与标注，可重复指定同一场景的多个 `--dataset`。输出目录必须是新目录。

```bash
python scripts/build_environment_corridor.py \
  --config "$MAP_CONFIG" \
  --ground-path "$GROUND_PATH" \
  --output runs/environment_upstairs_example
python scripts/build_environment_corridor.py \
  --config "$MAP_CONFIG" --dataset "$DATASET_DIR" \
  --output runs/environment_table_labels
```

补标时会校验场景、路线、源数据索引、轨迹、状态和帧记录，原 RGB-D 图像保持在源目录，按索引关联。没有重新进行仿真，也没有重新检查图像像素。如需包含 RGB-D 的可移植完整数据集，按下文的采样、实走与导出流程生成。

## 构图

```bash
python scripts/build_navigation3d.py --output runs/new_run/navigation
```

默认配置使用 Scene02 布局模板。接入自有场景时可传入楼层 JSON 和建筑 USD，`--scene` 可以重复。下面演示复用原有导航配置的建图分辨率。

```bash
python scripts/build_navigation3d.py \
  --scene "$RUN_DIR/floor_1/scene.json" \
  --scene "$RUN_DIR/floor_2/scene.json" \
  --usd "$RUN_DIR/scene.usda" \
  --asset-metadata "$RUN_DIR/assets/manifest.json" \
  --config config/navigation.example.json \
  --output "$NAV_DIR"
```

地图包含 `support_graph.npz`（XYZ 节点与检查通过的边）和 `metadata.json`（场景、楼层、配置和输入校验和）。需要雷达网格时，构图会在输出目录准备场景包装层，引用原场景。

## 在同一个采样入口设置起终点

填写世界坐标系下的地面 `[x,y,z]`，单位米。以下示例在 Scene02 从一楼到二楼。

```bash
python scripts/sample_navigation3d.py \
  --navigation runs/new_run/navigation \
  --start 15.5 6.8 0 \
  --goal 14.5 6.58 3.2 \
  --instruction "上楼到二层办公室。" \
  --output runs/new_run/tasks
```

坐标会经过支撑检查和碰撞检查，再接入已有 XYZ 图。可站立且连通时，原样保留输入坐标并自动生成中间路段。批量输入可用 `--config`，其中 `fixed_tasks` 每项包含 `start_position_m`、`goal_position_m` 和 `instruction`，可选指定 `goal_yaw_rad`。指令原文随任务和数据集保存。

物体目标模式可复用原有采样参数并显式指定 `endpoint_mode` 为 `object`。例如在已有语义资产和目标的场景中，可以执行以下命令。

```bash
printf '%s\n' '{"endpoint_mode":"object","max_episodes":5,"seed":1025}' > "$NAV_DIR/../object_sampling.json"
python scripts/sample_navigation3d.py \
  --navigation "$NAV_DIR" \
  --config "$NAV_DIR/../object_sampling.json" \
  --output "$TASKS_DIR"
```

物体目标模式检查终点到物体之间的三维遮挡。传入原来的 `--observation-config` 可进一步要求真实终点帧中目标实例的像素数达到阈值，使用 Go2 自带相机。采样结果包含 `episodes.jsonl`、凸多面体、来源和拒绝原因，物体目标模式还保留 `scene_graph.json`、`goals.json` 和 `targets.json`。

### 统一路径跟踪

四类任务均沿支撑图上的路线行走。采样器仅在连续地面支撑和障碍净空通过检查的情况下合并路段。楼梯转向与进出位置来自 A* 路线。Go2 的底层步态、上下楼速度调整和限次脱困继续处理物理执行。

- `steps.jsonl` 记录实际根节点所属的环境单元、外缘距离 `corridor.root_slack_m`、预测距离、`foot_xyz_m` 和足端支撑边界距离。环境边缘余量作为速度和转向代价，当前状态偏离通道时继续记录实际覆盖情况。
- 上楼进入平台时，控制器在环境支撑面中检查四个足端的水平投影。平台高度容差与规划器相同，均为 1.5 cm。前脚已上平台、后脚尚未完全跨过末级且前方仍有支撑时，沿来路方向继续走，暂缓转向和随机脱困，记录 `corridor.landing_crossing`。投影表示脚下的几何支撑范围，不代表四脚同时触地。平台接下一段上坡时先调整朝向。
- 下坡段根据坡度与实测足端边缘余量提前降低速度，转向幅度也随之限制。转向无实际航向进展时尝试低速移动转向。跨层任务沿全部路点使用原有的限次动作脱困。对于支撑充分且近似水平的区域，阻塞转向时交替尝试前进和小幅后退转向。批量运行可加 `--skip-failed`。达到目标且通过真实物理记录检查的任务可导出。环境覆盖率与物理成功状态分别记录。

## 采集、指令和导出

```bash
python scripts/render_navigation3d.py --tasks "$TASKS_DIR" --output "$OBS_DIR" --gpu 0
python scripts/generate_navigation3d_instructions.py \
  --tasks "$TASKS_DIR" --observations "$OBS_DIR" --language zh --output "$INST_DIR"
python scripts/export_navigation3d_dataset.py \
  --source "$TASKS_DIR" "$OBS_DIR" "$INST_DIR" --output "$DATASET_DIR"
python scripts/export_navigation3d_dataset.py --verify "$DATASET_DIR"
```

用 `--episode-id` 可只实跑某一任务，`--skip-failed` 可让批量采集继续处理后续任务。Go2 每 20 毫秒记录一次物理状态，约每 100 毫秒采一组 RGB-D。导出同时包含规划路点、实际 XYZ 轨迹、关节和控制记录、相机标定及每步所在的凸多面体。配置可见性检查时，还保存终点目标掩码。


## Go2 低姿态穿过桌下

桌下数据使用相同的构图、采样、物理观测和导出脚本。
[钻桌控制器配置](../config/navigation.spatial.xyz.scene02.wtw-crouch.json)加载 Walk These Ways Go2 策略及适应网络。每个控制状态的 `wtw_behavior_command` 有 15 维，第 4 维表示相对机身高度命令。

采样配置里的 `fixed_tasks` 可附带 `passage_prim_path`，指定穿过哪个有碰撞几何的 USD
物体。起终点需要位于物体两侧，并留出机身空间。规划同时检查地面支撑、桌腿和桌面，
生成桌板和桌腿之间的真实环境凸多面体。实跑确认机器狗经过桌板下方并完全离开，
将所有刚体对目标碰撞体的接触力和实际桌下根部高度写入验收记录。

固定低姿态示例在物理热身时降低机身。自动 `under_table` 任务会从站立开始，按实测位置调节 WTW 第四维高度命令，在进入桌下前趴低，完全离开桌底后恢复站立。程序记录 `posture_phase`、`height_offset_command_m` 和实测机身位置。站立恢复不足或接触桌子会判失败。
