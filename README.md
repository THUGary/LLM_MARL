## LLM_MAS — 任务图（Task Graph）初始化指南

本文档用中文说明如何在 `main.py` 中构造并加载任务图（Task Graph），以及常用节点类型、参数格式、触发条件和调试方法。

### 前提
- 已安装本仓库所需依赖（如果需要渲染，必须安装 `pygame`）。
- 推荐使用项目作者创建的 conda 环境（示例）：

```bash
# 在你的环境中运行 demo
/home/user0/anaconda3/envs/Gym/bin/python /home/user0/LLM_MAS/main.py
```

如果运行时报错找不到 `pygame`，请在对应环境中安装：

```bash
conda activate Gym
pip install pygame
```

### TaskGraph 简要说明（数据结构）
TaskGraph 使用一个字典表示图结构：`{ node_id: node_def, ... }`。
每个节点 `node_def` 是一个 dict，常见字段如下：

- `type`：节点类型，字符串，常见值：`gather`、`pursuit`、`spread`、`clear`。
- `params`：节点参数（取决于 `type`）。
- `agent_ids`（可选）：显式要分配的 agent id 列表；若缺省，系统会在空闲的 agent 中挑选。
- `children`（可选）：子节点列表，每项为 `{'id': '<child_node_id>', 'condition': <cond>}`。
- `accomplish`（可选，已更新）：完成模式配置，形如 `{'mode': 'stay' | 'immediate' | 'condition', 'condition': {...}}`。
  - `stay`：节点完成后保持占用（不自动释放），需要外部逻辑来处理；
  - `immediate`：当节点被判断“已完成”时，立即释放和移除该节点；
  - `condition`：节点完成后等待 `condition` 条件满足才释放和移除（`condition` 的表达式由环境求值）。

#### 条件（condition）类型（含图边条件与 accomplish.condition）
- `{'type':'always'}` 或省略：总是触发。
- `{'type':'immediate'}`：立即触发（等同于 always）。
- `{'type':'after_steps','steps': N}`：在父节点激活且经过 >= N 步后触发。
- `{'type':'instruction'}`：需要外部发送 `signal(node_id)` 才触发（可在 TaskGraph 中或由外部事件触发）。
- `{'type':'condition','expr': ...}`：委托 `Environment._tg_condition_eval(node_id, expr)` 来判断，常用于基于环境状态的条件（例如捕获数量）。

TaskGraph 支持通过环境求值器的条件表达式（examples）：

- `{'type':'node_finished','node': '<node_id>'}`：判断某个节点分配的 agent 是否“已完成”；
- `{'type':'nodes_finished','nodes': ['<id1>', '<id2>', ...]}`：多个节点均“已完成”；
- `{'type':'node_accomplished','node': '<node_id>'}`：判断某个节点是否已完成并从图中移除；
- `{'type':'nodes_accomplished','nodes': ['<id1>', '<id2>', ...]}`：多个节点均“已完成并移除”。

### 常见节点类型与 `params` 示例

- gather
  - 作用：把若干追捕者（pursuers）聚集到 `position`。
  - params 示例：`{'position': (x, y), 'min_agents': 10}`。

- pursuit
  - 作用：在圆周上按半径 `radius` 布局若干追捕者（形成包围/追击阵型）。
  - params 示例：`{'position': (x, y), 'radius': 20, 'min_agents': 8}`。

- spread
  - 作用：把在 `radius` 内的追捕者均匀布置到 `post_radius` 的圆周上。
  - params 示例：`{'position': (x, y), 'radius': 10, 'post_radius': 25}`。

- clear
  - 作用：从矩形一侧向对侧清扫并在对侧均匀分配目标点。
  - params 示例：`{'rect': (x1, y1, x2, y2), 'direction': 'left-to-right', 'start_band': 1, 'min_agents': 4}`。

- accomplish
  - 说明：不再作为单独的节点类型使用，而是作为节点的完成模式（见上文 `accomplish` 字段）。

### “松弛完成”判定（Loose Finish Tolerance）

为了避免“必须精确到达目标格子”的过于严格判定，环境为所有任务类型引入了“松弛完成”阈值：当一个 agent 与其目标点的距离不超过一定容差时，即认为该 agent 已完成。默认采用欧氏距离（Euclidean）。

- 全局默认：`config.FINISH_TOLERANCE_DEFAULT = 8`
- 按任务覆盖（可选）：
  - `config.FINISH_TOLERANCE_GATHER`
  - `config.FINISH_TOLERANCE_PURSUIT`
  - `config.FINISH_TOLERANCE_SPREAD`
  - `config.FINISH_TOLERANCE_CLEAR`

节点完成判定使用上述容差：若该节点被分配的所有 agent 都满足“未被占用 / 无目标 / 距目标 ≤ 容差”，则认为 `node_finished`。

注意：如果你更倾向于使用“曼哈顿距离（L1）”，可以在 `env._tg_condition_eval` 中将 `math.hypot` 替换为 `abs(dx)+abs(dy)`。

### 在 `main.py` 中初始化任务图的示例

下面是 `main.py` 中演示的一个简单图（已更新的语义，摘自 `main.py`）：

```python
graph = {
  'nodeA': {
    'type': 'gather',
    'params': {'position': (40, 40), 'min_agents': 10},
    'accomplish': {'mode': 'immediate'},
    'children': [{'id': 'node_join'}]
  },
  'nodeB': {
    'type': 'gather',
    'params': {'position': (80, 40), 'min_agents': 10},
    'accomplish': {'mode': 'immediate'},
    'children': [{'id': 'node_join'}]
  },
  'node_join': {
    'type': 'pursuit',
    'params': {'position': (60, 60), 'radius': 8, 'min_agents': 16},
    'accomplish': {'mode': 'immediate'}
  }
}

env.load_task_graph(graph)
```

说明：
- `env.load_task_graph(graph)` 会把 `graph` 传入 `TaskGraph.initialize(...)`。
- 如果不传 `start_nodes`，TaskGraph 会自动把没有入边（incoming edge）的节点作为起始节点并激活它们；也可以通过 `env.load_task_graph(graph, start_nodes=['node_gather'])` 指定起点。

### 任务分配时机与调试

- 分配只在节点“进入”（entry）时发生一次：也就是 TaskGraph 激活某个节点的第一步（内部以 `counters[node_id] == 0` 判定）。这能避免节点在后续步骤重复分配更多 agent。
- 当分配时，代码会在被分配的 agent 对象上设置 `agent.assigned_node = '<node_id>'`（如果 action 调用时传入了 node_id），便于追踪是谁把 agent 分配到哪个节点。
- 若你看到“分配过多 agent”问题，请检查：
  - TaskGraph 是否有多个并行激活的节点（多个节点可能同时分配）；
  - 节点定义中的 `agent_ids` 是否被省略（省略时系统会在所有 free agent 中选择）；
  - 节点的 `min_agents` 与实际空闲 agent 数量是否匹配。

### 使用 `instruction` 类型的完成信号

当某个子边使用 `{'type':'instruction'}` 条件时，需要外部发送信号：

```python
env.signal('node_id', name='instruction')
```

`TaskGraph.signal(node_id, name)` 会把信号写入内部表，子节点在 `_eval_condition` 时会检查该信号。

### 运行与确认

启动 `main.py`（窗口渲染）并观察日志：

```bash
/home/user0/anaconda3/envs/Gym/bin/python /home/user0/LLM_MAS/main.py
```

运行时，`main.py` 每秒会在控制台打印当前活动节点类型（仅类型，如 `gather`、`pursuit` 或 `accomplish`），方便追踪图的执行。另外可以通过查看 agent 对象的 `assigned_node` 字段来确认具体分配。

### 常见问题与快速修复
- 如果渲染报错：确认 `pygame` 已在当前 Python 环境安装。
- 如果任务没有分配任何 agent：确认节点的 `min_agents` 小于等于可用（free）agent 数，或为节点显式提供 `agent_ids`。
- 如果希望改为“优先圆外，但若不足则从圆内补足”的 `pursuit` 策略，请修改 `env.pursuit` 的实现（当前仓库实现可能是严格“只选圆外”或“优先圆外再补内”之一，按需调整）。

----

如果你希望，我可以：
- 把 README 翻译成英文并补充更多示例；
- 在 `main.py` 中加入更多示例图（多节点、子节点条件示例）；
- 在运行时打印更详细的分配日志（每次分配时打印 node_id、选中 agent id 列表）。

请选择接下来要执行的操作，或告诉我你要的特定示例。
