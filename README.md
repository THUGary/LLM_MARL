## 任务图完成模式（accomplish modes）

当前仅支持两种完成模式：

- immediate：节点判定为完成后，立即释放其代理并从图中移除。
- condition：节点先判定完成，然后等待给定条件满足（例如 `{'type':'node_accomplished','node':'X'}`）后才释放与移除。

说明：不再支持 `stay`、`after-steps`、`instruction` 等其他模式；如配置了未支持的值，会被视为 `immediate`。

## LLM_MAS — 使用与任务图说明

本文档说明如何运行 demo、任务图的数据结构与语义、动态任务插入规则，以及各任务类型的关键行为与调试输出。

### 快速开始
- 依赖：需要 `pygame` 用于渲染；控制台可能提示缺少 `transformers/torch`（deepseek 模型），这对 demo 非必需，可忽略。

运行 demo（示例）：

```bash
/home/user0/anaconda3/envs/Gym/bin/python /home/user0/LLM_MAS/main.py
```

必要时安装 pygame：

```bash
pip install pygame
```

### 任务图（Task Graph）数据结构
任务图是一个字典：`{ node_id: node_def, ... }`。节点定义（简化版）：

- `type`: `gather` | `spread` | `pursuit` | `clear`
- `params`: 任务参数（随类型变化）
- `agent_ids`（可选）: 指定参与的追捕者列表；缺省则由任务策略挑选空闲者
- `children`（可选）: 子节点列表，元素为 `{'id': '<child>'}`（无逐边条件）
- `accomplish`: 完成模式，仅支持 `immediate` 或 `condition`

图语义：节点在“没有任何父节点”（即所有父节点已被移除）时变为可执行。去除逐边触发条件，依赖纯粹由拓扑结构决定。

### 完成模式（再次强调）
- immediate：节点完成后立刻释放参与 agent 并移除节点。
- condition：节点完成后等待条件成立再释放与移除。当前条件表达式由环境求值器支持以下几种：
  - `{'type':'node_finished','node':'X'}`
  - `{'type':'nodes_finished','nodes':['A','B']}`
  - `{'type':'node_accomplished','node':'X'}`
  - `{'type':'nodes_accomplished','nodes':['A','B']}`
（不支持 instruction/after_steps 等其他类型）

### “完成”判定的松弛距离
默认欧氏距离容差（单位：格）：`config.FINISH_TOLERANCE_DEFAULT=8`，可按任务类型覆盖（如 `FINISH_TOLERANCE_SPREAD`）。当所有该节点参与的 agent 与各自目标的距离 ≤ 容差，即视为节点已完成。

### 动态任务插入（env.submit_task）
接口：

```python
env.submit_task(node_id, node_def, parents=None, children=None, priority=0, replace=False)
```

- parents/children：添加边 parent→node 和 node→child（存在即生效）
- priority：多个待处理任务按优先级降序处理
- replace=True：按“最新需求优先”重构图（移除冲突节点、重建边、插入新节点）
- 关键规则：如果新节点作为某“正在执行”节点的父节点接入，会立即停止该子节点（释放其 agent，移出 active），随后按依赖执行新父节点

### 日志与可视化
- 每次结构变化时打印“整图视图”：每个节点一行，包含 parents/children，并用 `*` 标记“正在执行”的节点（active 且未 finished）。
- 每秒打印一次当前执行中的节点列表：[TaskGraph] executing: id(type), ...
- 可导出 Graphviz DOT：`TaskGraph.to_dot()`（需自行写文件）

### 任务类型要点
- gather：挑选与目标直线连通（无障碍）的空闲追捕者按 BFS 距离最近分配到 `position`
- spread：在 `post_radius` 的圆周上均匀布点；要求中心与目标点直线可达；被选 agent 与中心需 LoS
- pursuit：环点必须与圆心 LoS；被选 agent 必须与圆心 LoS 且与其分配的环点 LoS；不进入圆内部
- clear：若 agent→目标的直线遇障，则将目标截断为障碍前一格；按边界均匀分配

### 场景与结构组织
- 场景定义集中在 `task_scenarios.py`，`main.py` 通过 `get_demo_graph()` 加载。
- 配置项见 `config.py`（网格尺寸、步频、容差、障碍、调试开关等）。

### 已知提示
- 控制台如提示缺少 `transformers/torch`，这是模型相关可选依赖，与本 demo 无关；仅渲染与任务图功能时可忽略。
