# LegoScene

面向 VLN 的场景构建项目，通过 LangGraph 编排建筑生成流程。


## 安装

需要 Python 3.10 或更高版本，使用 uv 管理环境。安装 uv 后，在项目根目录执行：

```bash
uv sync
```

## LLM模型配置

将 `config/llm.example.json` 复制为 `config/llm.json`：

```bash
cp config/llm.example.json config/llm.json
```

填写 `base_url`、`model` 和 `api_key`。接口需兼容 OpenAI Chat Completions，模型需支持图片输入，规划阶段会发送建筑轮廓图。  可选字段 `max_tokens` 设置输出 token 预算及上限，未填写时默认为 `20000`.

## 资产库准备
可选择以下任意资产库，或自定义资产库。
### Objaverse库

本项目接入的是 **Objaverse-THOR（ObjaTHOR）2023_09_23**：读取已处理的 THOR 网格、上游标注和 CLIP/SBERT 特征，选中资产后按需转换为 USD。

1. **安装项目所需依赖**

   在项目根目录执行：

   ```bash
   uv sync --extra assets --extra retrieval
   ```

2. **下载原始资产、标注和特征**

   已有以下完整目录时可跳过下载。首次准备可使用上游 [ObjaTHOR 下载工具](https://github.com/allenai/objathor/tree/main/objathor/dataset)，在独立的 Python 3.11 临时环境中执行：

   ```bash
   uv run --no-project --python 3.11 --with objathor python -m objathor.dataset.download_assets --version 2023_09_23
   uv run --no-project --python 3.11 --with objathor python -m objathor.dataset.download_annotations --version 2023_09_23
   uv run --no-project --python 3.11 --with objathor python -m objathor.dataset.download_features --version 2023_09_23
   ```

   默认下载到 `~/.objathor-assets/2023_09_23/`。需要自定义下载根目录时，在上述三个命令中分别添加 `--path /path/to/objathor-assets`，数据会放在其 `2023_09_23/` 子目录。准备完成后的必要目录结构为：

   ```text
   ~/.objathor-assets/2023_09_23/
     annotations.json.gz
     features/
       clip_features.pkl
       sbert_features.pkl
     assets/
       <uid>/
         <uid>.pkl.gz
         albedo.jpg       # 纹理文件按资产实际情况保留
         ...
   ```

3. **配置资产路径**

   使用 [config/scene.objaverse.example.json](config/scene.objaverse.example.json)，根据实际下载位置调整其中的 `assets`：

   ```json
   "assets": {
     "source": "Objaverse-THOR",
     "metadata": "~/.objathor-assets/2023_09_23/annotations.json.gz",
     "root": "~/.objathor-assets/2023_09_23/assets",
     "features": "~/.objathor-assets/2023_09_23/features",
     "retrieval_threshold": 31
   }
   ```

   | 参数 | 含义 |
   | --- | --- |
   | `source` | 固定为 `Objaverse-THOR`，选择对应的资产读取及转换实现。 |
   | `metadata` | 上游资产标注文件。 |
   | `root` | 原始资产根目录，其下直接包含各个 `<uid>/` 目录。 |
   | `features` | `clip_features.pkl` 和 `sbert_features.pkl` 所在目录；省略时使用标注文件旁的 `features/`。 |
   | `retrieval_threshold` | 独立检索工具的 CLIP 筛选阈值，保留分数严格大于阈值的候选。分数为各视角最大余弦相似度乘以 100。完整场景生成沿用 MANSION 的固定初选阈值 `31` 和恢复阈值 `20`，不使用此配置覆盖它们。 |

   路径支持 `~` 和绝对路径；相对路径以配置文件所在目录为基准。其他建筑、几何和灯光参数仍在同一配置文件中设置。

4. **准备查询模型权重**

   上游特征已提供资产端的向量，检索需求文本仍需本地 CLIP/SBERT 查询模型。
   后续场景检索离线加载这些权重；仅有资产特征文件、没有查询模型权重时仍无法检索。

5. **验证检索和按需转换**

   ```bash
   uv run --extra assets --extra retrieval python scripts/retrieve_objaverse.py \
     "ergonomic mesh office chair" \
     --scene-config config/scene.objaverse.example.json \
     --output .cache/objaverse-preparation-check \
     --mount FLOOR --size-m 0.6 0.6 0.9 --limit 2
   ```

   此步骤不调用 LLM。查看输出的 `retrieval.json` 是否包含候选，以及 `assets/<uid>/model.usdc` 是否生成；没有候选时不能视为转换已验证，可检查本地资产、查询描述和筛选阈值。转换产物包含本次运行的 `assets/manifest.json`；后续场景与其 `assets/` 目录一起保存，原始下载库保持原样。

### ArtVIP库
TODO.

接入流程为：

**原始资产 → 注册测量 → 六视角渲染 → 多模态标注 → 特征提取 → 配置加载。**

以下命令均在项目根目录执行，将 `/path/to/ArtVIP` 和 Isaac Sim 路径替换为实际位置。

1. **准备环境与模型配置**

   需要完整的 USD 资产及其纹理、依赖文件；渲染需要 Isaac Sim 和可用的 NVIDIA GPU；标注需要支持多图片输入的模型接口。

   ```bash
   cd /home/pyz/ws/scene_ws/LegoScene
   uv sync --extra assets --extra retrieval
   ```

2. **注册资产并测量几何**

   扫描 USD 入口，检查依赖，测量尺寸并保存归一化变换。

   ```bash
   uv run --extra assets python scripts/register_artvip.py \
     /path/to/ArtVIP \
     --measure \
     --output /path/to/artvip.measured.json
   ```

3. **使用 Isaac Sim 渲染六视角图片**

   这一步使用 **Isaac Sim 自带的 Python**，脚本已按 Isaac Sim 5.1 的接口适配，6.2 可使用相同命令。先将脚本依赖安装到项目缓存目录：

   ```bash
   uv pip install --python /path/to/isaac-sim/kit/python/bin/python3 \
     --target .cache/isaac-python \
     'pydantic>=2,<3' 'pillow>=10.1,<14'
   ```

   脚本会自动加载上述缓存目录中的补充依赖。再渲染六视角图片：

   ```bash
   /path/to/isaac-sim/python.sh scripts/render_artvip.py \
     /path/to/artvip.measured.json \
     --evidence-dir .cache/resources/artvip-evidence
   ```

4. **调用VLM模型进行标注**

   根据六张图片判断类别、描述、安装方式和功能正面。

   ```bash
   uv run --extra assets python scripts/annotate_artvip.py \
     /path/to/artvip.measured.json \
     --output /path/to/artvip.prepared.v2.json \
     --evidence-dir .cache/resources/artvip-evidence \
     --llm-config config/llm.json
   ```

5. **提取检索特征**

   在本机提取 CLIP 图片特征和 SBERT 文本特征。首次执行需要下载模型权重。

   ```bash
   uv run --extra assets --extra retrieval python scripts/extract_artvip_features.py \
     /path/to/artvip.prepared.v2.json \
     --output-dir .cache/resources \
     --evidence-dir .cache/resources/artvip-evidence \
     --device auto
   ```

   输出：

   ```text
   .cache/resources/artvip.features.npz
   .cache/resources/artvip.features.json
   ```


6. **配置场景使用该资产库**

   ```bash
   cp -n config/scene.example.json config/scene.json
   ```

   修改 `config/scene.json` 中的 `assets`，保留其他建筑配置：

   ```json
   {
     "assets": {
       "root": "/path/to/ArtVIP",
       "metadata": "../.cache/resources/artvip.prepared.v2.json",
       "features": "../.cache/resources",
       "retrieval_threshold": 28,
       "retrieval_device": "auto"
     }
   }
   ```

## 场景生成

完成上面的模型配置和资产库准备后，在项目根目录执行完整场景生成：

```bash
uv run --extra assets --extra retrieval python scripts/run.py \
  --scene-config config/scene.objaverse.example.json \
  --llm-config config/llm.json \
  --until usd
```

`--scene-config` 指定资产库、建筑需求、楼层数、面积、几何和灯光配置；使用 ArtVIP 时替换为准备好的 `config/scene.json`。`--llm-config` 指定模型配置，`--until usd` 执行到最终 USD 导出。

终端开头用独立框线展示本次执行的主阶段及子阶段；运行日志固定显示 `[主阶段/子阶段][楼层][房间]`，例如 `[资产选型/审核][F1][restrooms]`，并发输出也能看出任务归属。长任务每 10 秒用 `......` 汇总一次当前活动，重复警告合并显示。需要查看详细选型与求解过程时，在命令末尾加 `--log-level DEBUG`；也可使用 `WARNING` 或 `ERROR` 进一步减少输出。日志级别只控制终端，完整诊断始终追加到运行目录的 `run.log`，异常堆栈写入 `error.log`。LLM 输入在请求前保存到 `logs/llm/<编号>.request.json`，原始响应保存到对应 `.response.txt`，解析失败也保留；恢复运行时继续编号。终端失败时显示原因和错误日志路径，CLI 返回非零退出码。

室内门连接优先生成配置尺寸的门洞。共享墙段放不下标准门洞及两端净距时，若拆墙后的连续通道净宽达到 `2 × (placement.robot_radius_m + placement.wall_clearance_m)`，程序会移除对应共享墙段并记录为开放连接；通道仍太窄则报错。拆除只影响选中的共享墙段，保留相邻墙体；外门和楼梯入口继续使用原有尺寸要求。转换记录保存在 `structure.json` 的 `door_connection_fallbacks` 中，恢复运行时也使用同样规则。

本次结果保存在 `<building.output_dir>/<需求名称>_<时间戳>/`，终端最后输出 `[LegoScene] USD scene: .../scene.usda`。主要产物如下，`<n>` 表示楼层编号：

| 文件或目录 | 说明 |
| --- | --- |
| `scene.usda` | 整栋建筑的最终 USD 入口，包含建筑结构、门洞、家具、程序化楼梯及灯光，可在 Isaac Sim 中打开。 |
| `assets/`（Objaverse） | 本次运行按需转换的资产 USD、纹理和原始标注；`manifest.json` 记录资产身份、尺寸及引用路径。移动场景时与 `scene.usda` 一起保留。 |
| `building_program.json` | 全楼功能规划、各层房间需求及材质描述。 |
| `floorplans_manifest.json` | 各层户型及建筑规划的路径清单，用于恢复已有运行。 |
| `floor_<n>/floorplan.json` | 该层户型，包含建筑边界、房间多边形及拓扑关系；复制楼层也独立保存。 |
| `floor_<n>/structure.json` | 该层墙面、门窗计划等原生结构数据。 |
| `floor_<n>/scene_selected.json`、`scene_floor.json` | 该层资产选型结果与原生地面布局结果，用于检查选型和摆放。 |
| `floor_<n>/scene.json` | 该层最终场景数据，记录房间、墙体、门洞、物体位姿及楼梯几何，供后续导航地图生成读取。 |
| `floor_<n>/stairs.json` | 该层程序化楼梯的参数、几何部件和校验结果。 |
| `scene.validation.json`、`layout_validation.json` | USD 导出校验及各层布局检查结果。 |
| `structure_summary.json`、`objects_summary.json`、`floor_summary.json`、`stairs_summary.json` | 各阶段的完成状态与失败信息。 |
| 根目录及 `floor_<n>/` 下的 PNG | 建筑轮廓、拓扑及户型生长等可视化图片。 |
| `temp/` | 原始模型响应、中间规划文件、阶段快照和调试诊断。 |
| `run.log`、`error.log`、`logs/llm/` | 完整运行诊断、错误堆栈及逐次模型输入输出；恢复运行时保留已有记录。 |


## 导航数据生成

当前只支持单层数据生成。   
按以下顺序执行：**单层导航地图 → 目标与轨迹采样 → 第一视角观测 → 导航指令 → 数据集导出**。前三步使用 Isaac Sim 自带的 Python；指令生成和数据集导出使用项目的 uv 环境。

完成资产库、LLM 配置及下述 Isaac Sim Python 依赖准备后，可一键执行场景生成及全部数据生成步骤：

```bash
ISAAC_SIM=/path/to/isaac-sim bash scripts/run_demo.sh
```

默认使用 `config/scene.objaverse.example.json` 生成整栋场景，为第 `1` 层生成中文导航数据，沿用采样示例的最多 `5` 条轨迹限制。结果统一保存到 `<building.output_dir>/demo_<时间戳>_<进程号>/`，最终数据集位于其中的 `vln_dataset/`。任一步失败立即停止并保留已有产物。

可通过环境变量更换配置及楼层，例如使用 ArtVIP 配置：

```bash
ISAAC_SIM=/path/to/isaac-sim SCENE_CONFIG=config/scene.json \
  FLOOR=1 LANGUAGE=zh bash scripts/run_demo.sh
```

支持 `LLM_CONFIG`、`NAV_CONFIG`、`SAMPLING_CONFIG`、`OBSERVATION_CONFIG` 和 `RUN_NAME`；相对路径以项目根目录为准。指令生成要求配置 KIMI 多模态模型。执行 `bash scripts/run_demo.sh --help` 查看完整用法。

以下命令在项目根目录、同一终端中依次执行。先填写已生成的场景目录和 Isaac Sim 安装目录：

```bash
RUN_DIR=/path/to/generated_run
ISAAC_SIM=/path/to/isaac-sim
NAV_DIR="$RUN_DIR/navigation/floor_1"
TASKS_DIR="$RUN_DIR/tasks/floor_1"
OBS_DIR="$RUN_DIR/observations/floor_1"
INST_DIR="$RUN_DIR/instructions/floor_1"
DATASET_DIR="$RUN_DIR/vln_dataset"
```

Isaac Sim Python 需要 Pydantic 2、Pillow、Shapely 2.1 及 SciPy。首次使用时可将依赖安装到项目缓存；脚本会自动加载该目录：

```bash
uv pip install --python "$ISAAC_SIM/kit/python/bin/python3" \
  --target .cache/isaac-python \
  'pydantic>=2,<3' 'pillow>=10.1,<14' 'shapely>=2.1,<3' 'scipy>=1.11,<2'
```

地图、采样、观测及数据集导出的输出目录须为新目录；指令生成允许在输入、模型和参数一致时续跑。各阶段会核对上游来源哈希，修改场景、配置或上游文件后，需要重新生成受影响的后续数据。

### 1. 生成单层导航地图

```bash
"$ISAAC_SIM/python.sh" scripts/build_navigation.py \
  --scene "$RUN_DIR/floor_1/scene.json" \
  --usd "$RUN_DIR/scene.usda" \
  --config config/navigation.example.json \
  --output "$NAV_DIR"
```

主要参数：

| 参数 | 含义 |
| --- | --- |
| `--scene` | 本层最终 `scene.json`，提供房间、楼层标高和语义。 |
| `--usd` | 整栋场景的最终 USD，提供真实碰撞几何和地面。 |
| `--config` | 狗尺寸和地图配置，使用 `config/navigation.example.json`。 |
| `agent.collision_proxy.radius_m`、`height_m` | 固定站立姿态的圆柱身体代理尺寸，示例为半径 `0.18` 米、高度 `0.30` 米。 |
| `agent.horizontal_margin_m`、`vertical_margin_m` | 碰撞检查附加安全余量，示例均为 `0.03` 米。 |
| `navigation.resolution_m` | 栅格分辨率，示例为 `0.05` 米；越小地图越细，检查量越大。 |

`$NAV_DIR` 主要产物：`occupancy.npy` 为可通行位置（`1` 可通行，`0` 阻挡）；`edges.npy` 记录相邻栅格间通过碰撞检查的移动连接；`components.npy` 为连通区域编号；`preview.png` 为地图预览；`metadata.json` 保存配置、坐标约定和源文件身份。

当前导航按单层、固定姿态处理，不支持上下楼梯或跨层路线。其他楼层分别更换 `--scene` 和对应输出目录执行。

生成原理：

1. **提取该层地面**：`scene.json` 的 `floor_index` 和 `elevation_m` 确定楼层及导航平面；`rooms` 的排列顺序用于定位 USD 中的 `Room_0`、`Room_1` 等地面，`rooms[].type` 用于排除楼梯、电梯区域的地面。实际支撑范围从 USD 中该标高的水平地面顶面提取，保留真实孔洞。`rooms[].vertices` 只用于在预览图上绘制房间轮廓。两份输入须来自同一次生成，房间顺序须一致。
2. **逐点检查能否站立**：按 `resolution_m` 在地面包围范围内采样栅格中心，用固定尺寸的身体代理执行 PhysX 碰撞查询。代理的整个底面必须位于支撑地面内，且身体不能与场景碰撞，满足后将该中心标为 `occupancy=1`。家具位置、形状和障碍碰撞以最终 USD 中启用的碰撞体为准，不直接读取 `scene.json` 的家具坐标或尺寸，也不调用 LLM。
3. **逐段检查能否移动**：对上下左右相邻的可站立中心，检查身体代理沿两点之间平移时的扫掠区域是否始终有地面支撑，并执行双向碰撞扫掠查询。通过后才在 `edges.npy` 中建立连接；文件只存向 `+X`、`+Y` 的连接，寻路时按双向使用。两个中心都可站立，不代表中间一定可通过，例如两点之间可能存在薄墙或细桌腿，因此不能只凭 `occupancy.npy` 寻路。
4. **标记连通区域**：沿已检查的连接做广度优先遍历，将互相可达的中心标为同一连通区域，保存至 `components.npy`。预览图用不同颜色显示不同连通区域，阻挡中心标为 `0`。

这张地图表示指定身体尺寸和固定姿态下的静态几何可通行性，不是实际机器人行走验证。场景保持 USD 中写入的静态姿态，不会自动移动家具、开门或让主体趴下。桌底能否通过取决于身体高度、桌腿和横撑等实际碰撞几何；若资产使用封住桌底的整体碰撞体，桌底也会被判为阻挡。

`config/navigation.example.json` 参数含义与用法如下，所有带 `_m` 的值均以米为单位：

| 参数 | 示例值 | 含义及对地图生成的作用 |
| --- | --- | --- |
| `agent.id` | `"small_dog"` | 主体身份标记，写入元数据并供后续采样、观测配置匹配。名称本身不改变可通行区域，也不会加载狗模型。 |
| `agent.posture` | `"standing"` | 固定身体姿态，目前只接受 `standing`，不会自动切换到趴下、侧身或跳跃姿态。实际检查体积由下面的尺寸参数决定。 |
| `agent.collision_proxy.type` | `"cylinder"` | 身体代理形状，目前只支持竖直圆柱；碰撞查询使用外接 32 边形柱体保守近似该圆柱。 |
| `agent.collision_proxy.radius_m` | `0.18` | 身体代理的水平半径，必须大于 `0`。半径越大，所需通道越宽，能靠近墙体、家具的位置越少。 |
| `agent.collision_proxy.height_m` | `0.30` | 身体代理从地面向上的高度，必须大于 `0`。影响桌底、横梁等位置是否有足够净高，不是相机高度。 |
| `agent.horizontal_margin_m` | `0.03` | 加到身体半径上的水平安全余量，须大于等于 `0`，默认 `0.03`。增大会使地图更保守，不改变场景中的家具位置。 |
| `agent.vertical_margin_m` | `0.03` | 加到身体高度上的竖直安全余量，须大于等于 `0`，默认 `0.03`。增大会提高通过桌底等空间所需的净高。 |
| `navigation.resolution_m` | `0.05` | 相邻栅格中心的水平间距，必须大于 `0`，默认 `0.05`。控制采样密度，不改变主体尺寸或安全余量；更细的采样有助于发现窄通道中的可行中心，但检查量和存储量也会增加。 |

示例配置参与检查的有效尺寸为：

```text
有效半径 = radius_m + horizontal_margin_m = 0.18 + 0.03 = 0.21 米
有效直径 = 2 × 有效半径 = 0.42 米
有效高度 = height_m + vertical_margin_m = 0.30 + 0.03 = 0.33 米
```

因此，宽 `0.40` 米的通道或净高 `0.32` 米的桌底会被判为无法通过；圆柱的外接多边形近似还会使检查略保守。将分辨率从 `0.05` 改为 `0.025` 米后，同一范围的格点数量约为原来的 `4` 倍，但身体代理尺寸保持不变。

楼层通过命令行 `--scene` 选择，相机位置、视角和图像分辨率由独立的观测配置控制。整份导航配置会写入元数据并计算哈希，后续阶段校验其一致性；修改配置后须重新生成对应地图及受影响的后续数据。

### 2. 选择目标并采样轨迹

```bash
"$ISAAC_SIM/python.sh" scripts/sample_navigation.py \
  --navigation "$NAV_DIR" \
  --config config/navigation.sampling.example.json \
  --asset-metadata "$RUN_DIR/assets/manifest.json" \
  --observation-config config/navigation.observation.example.json \
  --output "$TASKS_DIR"
```

主要参数：

| 参数 | 含义 |
| --- | --- |
| `--navigation` | 上一步完成的地图目录。 |
| `--config` | 轨迹采样配置，必须使用 `navigation.sampling.example.json`，不能传狗尺寸的 `navigation.example.json`。 |
| `--asset-metadata` | 提供目标类别。Objaverse 使用本次运行的 `assets/manifest.json`；ArtVIP 使用准备好的资产清单。缺少类别的普通资产按 `unknown` 过滤。 |
| `--observation-config` | 指定终点相机和目标可见性要求；传入后，采样时即渲染检查目标。省略时只做几何检查。 |
| `seed` | 随机种子，默认 `1025`。 |
| `episodes_per_target` | 每个筛选后的**关系目标**最多采几条，默认 `5`，范围 `1～5`；同一物体可能对应多个关系目标。 |
| `max_episodes` | 本次采样成功轨迹总数上限。示例设为 `5`，达到后停止采样，便于快速 demo；设为 `null` 或删除该字段则不限制总数。 |
| `min_path_m`、`max_path_m` | 路线平移距离范围。最小值为 `null` 时使用地图的 `80` 个栅格长度，`0.05` 米分辨率下为 `4` 米；最大值默认 `15` 米。 |
| `min_goal_distance_m`、`max_goal_distance_m` | 终点候选相对目标包围盒所选面的中心的水平采样半径，默认均为 `1.5` 米。 |
| `target_ids` | 可选的目标 USD 实例路径列表；空列表表示不额外限定实例。 |
| `planner.forward_step_m`、`turn_angle_deg` | 前进和原地转向动作粒度，默认 `0.25` 米和 `15` 度。 |
| `planner.position_resolution_m`、`goal_tolerance_m` | 搜索位置去重精度和到达位置容差，默认均为 `0.125` 米。 |
| `planner.turn_cost_m` | 每次转向的搜索代价，默认 `0.025`，参与路线排序，不计入平移距离。 |
| `planner.max_expansions` | 单次 A* 搜索的节点扩展上限，默认 `50000`。 |

目标选择和起终点候选采样沿用 VLNTube 流程。

未写出的参数使用默认值。`episodes_per_target=1` 控制每个关系目标的数量，`max_episodes=1` 才控制全局最多一条；实际仍须找到有效路线。

快速 demo 可将 `max_episodes` 设为 `1`，只生成一条成功轨迹；若希望展示多个目标，可同时将 `episodes_per_target` 设为 `1`、`max_episodes` 设为 `5`，每个关系目标最多一条，总计最多五条。该上限减少路径规划和后续渲染的工作量，物体关系图仍会完整构建；若难以找到有效路线，采样仍可能耗时。

`$TASKS_DIR` 主要产物：

| 文件 | 内容 |
| --- | --- |
| `scene_graph.json`、`goals.json` | 物体空间关系图及筛选后的关系目标。 |
| `targets.json` | 获得有效终点候选的目标及其类别、实例路径、观察位姿。 |
| `episodes.jsonl` | 每行一条成功轨迹，包含起终点、目标关系、`reference_states`、`actions` 和距离。状态为 `[x, y, z, yaw]`，位置单位米、朝向单位弧度。 |
| `sampling_report.json` | 请求与成功数量、配置、来源哈希及失败原因统计；成功数量可能小于请求数量。 |
| `preview.png` | 地图上的参考路线预览。 |

动作编号为 `0=stop`、`1=forward`、`2=turn_left`、`3=turn_right`。这里验证的是身体代理的碰撞和移动，`robot_traversal_verified` 仍为 `false`，不代表真实狗模型已完成回放。

可选：导出轨迹动画供 Isaac Sim 查看，不影响后续数据生成：

```bash
uv run --extra assets python scripts/visualize_navigation.py \
  --tasks "$TASKS_DIR" --output "$RUN_DIR/trajectory_preview/floor_1" \
  --frames-per-action 6 --fps 24
```

产物为 `trajectories.usda` 和包含轨迹图例的 `visualization.json`。`--frames-per-action`、`--fps` 只控制预览动画；可用 `--episode-id <ID>` 选择轨迹。若要同时生成 `overview.png`，改用 `"$ISAAC_SIM/python.sh"` 执行并追加 `--render`。

### 3. 采集第一视角观测

```bash
"$ISAAC_SIM/python.sh" scripts/render_navigation.py \
  --tasks "$TASKS_DIR" \
  --config config/navigation.observation.example.json \
  --output "$OBS_DIR"
```

主要参数：

| 参数 | 含义 |
| --- | --- |
| `--tasks` | 上一步的任务目录；按已保存的轨迹状态逐帧渲染。 |
| `--config` | 独立的相机观测配置，使用 `navigation.observation.example.json`。 |
| `agent_id` | 必须与导航地图中的 `agent.id` 一致，示例为 `small_dog`。 |
| `camera.offset_m` | 相机相对地面身体参考点的位置，坐标为前、左、上；示例 `[0.15, 0, 0.25]`，相机高 `25` 厘米。 |
| `camera.rotation_rpy_deg` | 安装角度，依次为 roll、pitch、yaw，单位度。 |
| `camera.resolution`、`horizontal_fov_deg` | 图像宽高与水平视场角，示例为 `224×224`、`90` 度。 |
| `camera.clipping_range_m` | 近远裁剪距离，示例为 `[0.01, 20]` 米。 |
| `goal_min_visible_pixels` | 终点图像中目标实例至少可见的像素数，默认 `64`；采样阶段和本阶段应使用同一份观测配置。 |

`$OBS_DIR/episodes/<episode_id>/` 中保存 `rgb/*.png`、`depth/*.npy`、`frames.jsonl`、`goal_mask.png` 和 `episode.json`。深度是沿图像平面法向的米制 `float32` 数据，无效值为 `0`；`frames.jsonl` 记录状态、相机位姿、图像路径及下一动作。`goal_mask.png` 是终点目标掩码，`episode.json` 记录终点可见性。根目录 `metadata.json` 汇总配置、来源、帧数和每条任务结果。

一条轨迹的 `N` 个动作对应 `N+1` 帧，停止动作重复终点状态；最后一帧的下一动作为空。观测使用原场景灯光和材质，不使用轨迹预览中的辅助图形。

### 4. 生成路线与目标指令

```bash
uv run --extra assets python scripts/generate_navigation_instructions.py \
  --tasks "$TASKS_DIR" \
  --observations "$OBS_DIR" \
  --llm-config config/llm.json \
  --language zh --max-frames 30 \
  --output "$INST_DIR"
```

主要参数：

| 参数 | 含义 |
| --- | --- |
| `--tasks`、`--observations` | 对应的任务和完整观测目录，按 episode ID 关联。 |
| `--llm-config` | 现有 KIMI 多模态模型配置，默认 `config/llm.json`。 |
| `--language` | 最终路线和增强目标指令的语言，`zh` 为中文、`en` 为英文，默认 `en`。 |
| `--max-frames` | 每条路线最多输入的 RGB 帧数，范围 `2～30`，默认 `30`；另输入一张终点目标掩码。 |
| `--episode-id` | 可重复指定，只生成选中的轨迹；未选择的任务保留待处理状态。 |
| `--feedback` | 可选 JSON 文件，将 episode ID 映射到人工核对的事实备注，加入路线提示词。 |

一次执行同时生成完整自然语言路线，以及“十条目标模板 → 图像描述 → 融合 → formal/natural/casual 三种风格”的目标增强。目标统一为到达附近并停下。终点未通过可见性检查的轨迹跳过；同一关系目标只增强一次，失败结果可在相同输出目录续跑。

`$INST_DIR` 主要产物：

| 文件 | 内容 |
| --- | --- |
| `instructions.jsonl` | 最终路线指令及任务关联，路线文本读取 `instruction`。 |
| `inst_img_sequence.json` | VLNTube 风格的路线汇总，含图像序列路径及采样帧数。 |
| `goal_inst.json` | 每个关系目标的十条固定英文模板。 |
| `goal_inst_aug_enhance.json` | 图像描述和最终三种风格目标指令；读取 `augmented_instructions.formal`、`.natural`、`.casual`。`--language zh` 时这些最终文本为中文，继承的 `instruction` 模板字段仍为英文。 |
| `generation_report.json`、`goal_enhancement_report.json` | 路线与目标增强的完成、失败、跳过和待处理情况。 |
| `run.json`、`episodes/`、`goal_enhancement/` | 运行身份、请求、原始响应和断点续跑检查点。 |

语言、模型、提示词或源输入变化时使用新输出目录。报告中的生成成功表示流程和格式通过，`semantic_review=not_performed`，尚未进行指令语义验收。

### 5. 导出并验证 VLN 数据集

```bash
uv run --extra assets python scripts/export_navigation_dataset.py \
  --source "$TASKS_DIR" "$OBS_DIR" "$INST_DIR" \
  --output "$DATASET_DIR"

uv run --extra assets python scripts/export_navigation_dataset.py \
  --verify "$DATASET_DIR"
```

`--source` 按顺序接任务、观测和指令三个目录，可重复传入以合并多个场景或楼层。`--output` 为新的数据集目录。默认全部样本进入训练集；可用 `--scene-splits /path/to/splits.json` 提供 `train`、`val`、`test` 的场景 ID 列表，按场景划分，覆盖全部场景且不重复。`--verify` 独立检查已有数据集，不与导出参数混用。

主要产物：

```text
vln_dataset/
  metadata.json
  episodes.jsonl
  splits/
    train.txt
    val.txt
    test.txt
  episodes/<episode_id>/
    trajectory.json
    frames.jsonl
    rgb/*.png
    depth/*.npy
```

`episodes.jsonl` 为训练索引，包含任务与场景身份、目标、路线文本、轨迹和观测相对路径；有目标增强结果时还包含 `goal_instruction` 的三种风格文本。`trajectory.json` 保存原始动作和参考状态，`frames.jsonl` 关联每帧 RGB、深度及相机位姿。`metadata.json` 保存配置、坐标和动作约定、来源哈希、总量及跳过记录；`splits/*.txt` 每行一个 episode ID。

## 代码结构与许可

- `legoscene/layout/`：建筑轮廓、栅格转换、房间几何生长、能量评分及户型汇总。
- `legoscene/planning/`：建筑功能、材质、核心区域、房间拓扑、切分顺序及 LLM 种子规划。
- `legoscene/pipeline/`：配置、运行状态及 LangGraph 流程编排。
- `legoscene/llm.py`：OpenAI 兼容模型接口。
- `legoscene/assets/`：ArtVIP 注册与检索、USD 测量、Objaverse-THOR 标注读取和按需转换。
- `legoscene/procedural/`：室内物体模板、参数采样、显式放置及部件几何校验。
- `legoscene/scene/`：建筑结构、家具规划与布局、材质灯光及 USD 输出。
- `scripts/run.py`：运行入口。
- `tests/`：测试用例。

相关参考 MANSION，原代码使用 Apache-2.0 许可证，见 [LICENSE](LICENSE)。
