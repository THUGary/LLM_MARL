"""
Task: gather (matches env.gather behavior)
Select k nearest untasked pursuers to a target position using BFS distance and assign them.
"""
from typing import Dict, Any
import math


def gather(env, task_gather: Dict[str, Any], node_id=None):
    target_pos = task_gather['position']
    min_agents = int(task_gather.get('min_agents', len(env.pursuers)))

    # 如果目标格被障碍占据，移到最近可行格点
    tx, ty = int(round(target_pos[0])), int(round(target_pos[1]))
    if (tx, ty) in env.obstacles or not (0 <= tx < env.grid_size and 0 <= ty < env.grid_size):
        tgt = env._nearest_valid_point(tx, ty, max_dr=10)
    else:
        tgt = (tx, ty)

    # LoS 检查（直线无障碍）
    def _los_clear(x0, y0, x1, y1):
        x0 = int(round(x0)); y0 = int(round(y0))
        x1 = int(round(x1)); y1 = int(round(y1))
        dx = abs(x1 - x0)
        dy = -abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx + dy
        x, y = x0, y0
        while True:
            if not (x == x0 and y == y0):
                if (x, y) in env.obstacles:
                    return False
            if x == x1 and y == y1:
                break
            e2 = 2 * err
            if e2 >= dy:
                err += dy
                x += sx
            if e2 <= dx:
                err += dx
                y += sy
        return True

    # 仅选择未被分配任务且与目标中心有直线连通的追捕者
    eligible = [a for a in env.pursuers if not getattr(a, 'tasked', False) and _los_clear(a.position[0], a.position[1], tgt[0], tgt[1])]
    # 按 BFS 距离从目标处选择 k 个最近者
    selected = env._k_nearest(eligible, tgt, min_agents)

    selected_set = set(selected)
    for agent in env.pursuers:
        if agent in selected_set:
            if not getattr(agent, 'tasked', False):
                agent.target_position = list(tgt)
                agent.tasked = True
                if node_id is not None:
                    setattr(agent, 'assigned_node', node_id)
        else:
            # 仅清理空闲者的旧目标；已分配者不改动
            if not getattr(agent, 'tasked', False):
                agent.target_position = None

    return selected
