# 网格与渲染参数
GRID_SIZE = 240
CELL_SIZE = 3
FPS = 10

# step 频率（每秒调用 env.step 的次数）
STEP_HZ = 10


# 逃逸者的避让半径（基于四邻接 BFS 的步数）
EVADER_AVOID_RADIUS = 15

# 追捕者的自动追击半径（仅对“未被分配任务”的追捕者生效）
PURSUER_CHASE_RADIUS = 10

#竖直障碍
OBSTACLES = [(10, y) for y in range(0, 50)] + [(50, y) for y in range(50, 100)] + [(90, y) for y in range(0, 150)] + [(130, y) for y in range(100, 200)] + [(170, y) for y in range(150, 240)]

# 任务“宽松完成”判定的默认距离阈值（单位：格，欧氏距离）
# 当所有被该节点分配的追捕者与各自目标点的距离 <= 该阈值时，视为该节点已完成。
# 若存在以下可选覆盖项，则优先使用：
#   FINISH_TOLERANCE_GATHER / _PURSUIT / _SPREAD / _CLEAR
FINISH_TOLERANCE_DEFAULT = 8

# 可选：按任务类型覆盖默认容差
# 例如：
# FINISH_TOLERANCE_GATHER = 8
# FINISH_TOLERANCE_PURSUIT = 8
# FINISH_TOLERANCE_SPREAD = 8
# FINISH_TOLERANCE_CLEAR = 8

# 调试与日志开关
# 控制 Env._tg_condition_eval 中的详细诊断打印（[TG-DIAG]），默认关闭
DEBUG_TG_DIAG = False

