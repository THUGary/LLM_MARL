"""
Task: clear, mirrors env.clear behavior (directional sweep with even targets on opposite edge).
"""
from typing import Dict, Any


def clear(env, task_clear: Dict[str, Any], node_id=None):
    """
    从起始边外侧清扫到对侧边，并在对侧边上平均分布目标点。
    现在同时包含矩形内部的未分配追捕者，它们也会前往对侧边界。

    - left-to-right: 选 x < x1 且 y ∈ [y1,y2] 的未分配追捕者（外侧优先）+ 矩形内者，目标放到 x2。
    - right-to-left: 选 x > x2 且 y ∈ [y1,y2] 的未分配追捕者（外侧优先）+ 矩形内者，目标放到 x1。
    - top-to-bottom: 选 y < y1 且 x ∈ [x1,x2] 的未分配追捕者（外侧优先）+ 矩形内者，目标放到 y2。
    - bottom-to-top: 选 y > y2 且 x ∈ [x1,x2] 的未分配追捕者（外侧优先）+ 矩形内者，目标放到 y1。

    参数:
      - rect: (x1,y1,x2,y2)
      - direction: 方向
      - start_band: 起始边外侧的优先带宽
      - min_agents: 至少需要的人数（尽力满足；不会限制上限）
    """
    x1, y1, x2, y2 = task_clear.get('rect', (0, 0, env.grid_size - 1, env.grid_size - 1))
    x1, x2 = sorted((max(0, min(env.grid_size - 1, x1)),
                     max(0, min(env.grid_size - 1, x2))))
    y1, y2 = sorted((max(0, min(env.grid_size - 1, y1)),
                     max(0, min(env.grid_size - 1, y2))))
    direction = task_clear.get('direction', 'left-to-right')
    start_band = max(0, int(task_clear.get('start_band', 1)))
    min_needed = int(task_clear.get('min_agents', 0))

    inside_rect = lambda a: x1 <= a.position[0] <= x2 and y1 <= a.position[1] <= y2

    if direction in ('left-to-right', 'right-to-left'):
        opp_edge_x = x2 if direction == 'left-to-right' else x1
        if direction == 'left-to-right':
            outside_proj = lambda a: (a.position[0] < x1) and (y1 <= a.position[1] <= y2)
            start_distance = lambda a: (x1 - a.position[0])  # 外侧距离左边界
            inside_start_distance = lambda a: (a.position[0] - x1)  # 内部距左边界
        else:
            outside_proj = lambda a: (a.position[0] > x2) and (y1 <= a.position[1] <= y2)
            start_distance = lambda a: (a.position[0] - x2)  # 外侧距离右边界
            inside_start_distance = lambda a: (x2 - a.position[0])  # 内部距右边界
        sort_key_agent = lambda a: a.position[1]  # 按 y 配对
        sort_key_target = lambda p: p[1]
        capacity = (y2 - y1 + 1)

        def make_targets_even(n):
            if n <= 0:
                return []
            n = min(n, capacity)
            stepf = capacity / float(n)
            idxs = [min(capacity - 1, int(i * stepf + stepf / 2)) for i in range(n)]
            ys = [y1 + k for k in idxs]
            return [env._nearest_valid_point(opp_edge_x, yy, max_dr=5) for yy in ys]

    elif direction in ('top-to-bottom', 'bottom-to-top'):
        opp_edge_y = y2 if direction == 'top-to-bottom' else y1
        if direction == 'top-to-bottom':
            outside_proj = lambda a: (a.position[1] < y1) and (x1 <= a.position[0] <= x2)
            start_distance = lambda a: (y1 - a.position[1])  # 外侧距离上边界
            inside_start_distance = lambda a: (a.position[1] - y1)  # 内部距上边界
        else:
            outside_proj = lambda a: (a.position[1] > y2) and (x1 <= a.position[0] <= x2)
            start_distance = lambda a: (a.position[1] - y2)  # 外侧距离下边界
            inside_start_distance = lambda a: (y2 - a.position[1])  # 内部距下边界
        sort_key_agent = lambda a: a.position[0]  # 按 x 配对
        sort_key_target = lambda p: p[0]
        capacity = (x2 - x1 + 1)

        def make_targets_even(n):
            if n <= 0:
                return []
            n = min(n, capacity)
            stepf = capacity / float(n)
            idxs = [min(capacity - 1, int(i * stepf + stepf / 2)) for i in range(n)]
            xs = [x1 + k for k in idxs]
            return [env._nearest_valid_point(xx, opp_edge_y, max_dr=5) for xx in xs]
    else:
        return []

    # 候选：未分配，且位于起始边外侧投影带或矩形内部
    free = [p for p in env.pursuers if not getattr(p, 'tasked', False)]
    outside = [p for p in free if outside_proj(p)]
    inside = [p for p in free if inside_rect(p) and not outside_proj(p)]

    # 外侧优先：先起始带内，再其余按与起始边距离；内部按“距起始边距离”排序
    band_out = [p for p in outside if start_distance(p) <= start_band]
    rest_out = [p for p in outside if p not in band_out]
    rest_out.sort(key=start_distance)
    inside.sort(key=inside_start_distance)

    ordered = band_out + rest_out + inside
    if not ordered:
        return []

    # 分配数量：不超过候选与边界容量；min_agents 为下限，不做上限
    assign_n = min(len(ordered), capacity)
    if assign_n <= 0:
        return []

    # 若无法达到 min_agents，仅能尽力分配
    # 均匀生成目标点并一一配对
    picked = sorted(ordered[:assign_n], key=sort_key_agent)
    targets = make_targets_even(assign_n)
    targets_sorted = sorted(targets, key=sort_key_target)

    def _bresenham_line(x0, y0, x1, y1):
        """Return list of grid points on the discrete straight line from (x0,y0) to (x1,y1), inclusive."""
        points = []
        dx = abs(x1 - x0)
        dy = abs(y1 - y0)
        x, y = x0, y0
        sx = 1 if x1 >= x0 else -1
        sy = 1 if y1 >= y0 else -1
        if dx >= dy:
            err = dx // 2
            while True:
                points.append((x, y))
                if x == x1 and y == y1:
                    break
                x += sx
                err -= dy
                if err < 0:
                    y += sy
                    err += dx
        else:
            err = dy // 2
            while True:
                points.append((x, y))
                if x == x1 and y == y1:
                    break
                y += sy
                err -= dx
                if err < 0:
                    x += sx
                    err += dy
        return points

    for agent, tgt in zip(picked, targets_sorted):
        # 默认目标为计算得到的目标点
        tx, ty = int(tgt[0]), int(tgt[1])
        ax, ay = int(agent.position[0]), int(agent.position[1])
        line = _bresenham_line(ax, ay, tx, ty)
        # 检查从 agent 到 target 的直线路径上是否有障碍（跳过 agent 本身）
        blocked_idx = None
        for i, p in enumerate(line[1:], start=1):
            if p in env.obstacles:
                blocked_idx = i
                break

        if blocked_idx is not None:
            # 将目标设置为障碍前的格子（即遇到第一个障碍点之前的位置）
            # blocked_idx >= 1, 所以 blocked_idx-1 有意义（可能等于 0 -> agent 自身位置）
            new_tgt = line[blocked_idx - 1]
        else:
            new_tgt = line[-1]

        agent.target_position = [int(new_tgt[0]), int(new_tgt[1])]
        agent.tasked = True
        if node_id is not None:
            setattr(agent, 'assigned_node', node_id)

    return picked
