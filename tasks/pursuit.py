"""
Task: pursuit (encircle), mirrors env.pursuit behavior with LoS filtering and BFS-based selection.
"""
from typing import Dict, Any, Optional, Tuple, List
import math


def pursuit(env, task_pursuit: Dict[str, Any], node_id=None):
    cx, cy = task_pursuit['position']
    radius = int(task_pursuit.get('radius', 10))
    bfs_radius: Optional[int] = task_pursuit.get('bfs_radius')
    k = int(task_pursuit.get('min_agents', len(env.pursuers)))

    # 确保中心格点不是障碍，若是则移动到最近可行点
    ccx, ccy = int(round(cx)), int(round(cy))
    if (ccx, ccy) in env.obstacles or not (0 <= ccx < env.grid_size and 0 <= ccy < env.grid_size):
        ccx, ccy = env._nearest_valid_point(ccx, ccy, max_dr=10)

    # 仅选择位于目标圆外且未被分配任务的追捕者，且 agent->center 直线可通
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

    # 仅选择位于圆外、未被分配，且与圆心直线可通的追捕者
    free = [p for p in env.pursuers if not getattr(p, 'tasked', False)]
    outside = [p for p in free if math.hypot(p.position[0] - ccx, p.position[1] - ccy) > radius and _los_clear(p.position[0], p.position[1], ccx, ccy)]
    k = max(0, min(k, len(outside)))
    if k == 0:
        return []

    selected = env._k_nearest(outside, (cx, cy), k)
    selected_set = set(selected)

    # 仅使用“与圆心连线未被障碍阻断”的圆周格点作为槽位
    def _los_clear(x0, y0, x1, y1):
        x0 = int(round(x0)); y0 = int(round(y0))
        x1 = int(round(x1)); y1 = int(round(y1))
        # 边界与终点障碍检查
        if not (0 <= x1 < env.grid_size and 0 <= y1 < env.grid_size):
            return False
        if (x1, y1) in env.obstacles:
            return False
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

    def _bresenham_points(x0: int, y0: int, x1: int, y1: int):
        """Yield grid points from (x0,y0) to (x1,y1) inclusive using Bresenham."""
        dx = abs(x1 - x0)
        dy = -abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx + dy
        x, y = x0, y0
        while True:
            yield (x, y)
            if x == x1 and y == y1:
                break
            e2 = 2 * err
            if e2 >= dy:
                err += dy
                x += sx
            if e2 <= dx:
                err += dx
                y += sy

    angle_points: List[Tuple[float, Tuple[int, int]]] = []
    if bfs_radius is not None:
        # Build ring points from BFS shell: df(center)==bfs_radius along multiple angles
        df = env.compute_distance_field((ccx, ccy))
        for i in range(max(1, k)):
            theta = 2.0 * math.pi * i / float(max(1, k))
            far = int(round((bfs_radius + 5) * math.cos(theta)))
            fbr = int(round((bfs_radius + 5) * math.sin(theta)))
            ex, ey = cx + far, cy + fbr
            best = None
            for (px, py) in _bresenham_points(ccx, ccy, ex, ey):
                if (px, py) == (ccx, ccy):
                    continue
                if (px, py) in env.obstacles or not (0 <= px < env.grid_size and 0 <= py < env.grid_size):
                    break
                if df.get((px, py)) == bfs_radius:
                    if _los_clear(ccx, ccy, px, py):
                        best = (px, py)
                        break
            if best is not None:
                angle_points.append((theta, best))
    else:
        for i in range(max(1, k)):
            theta = 2.0 * math.pi * i / float(max(1, k))
            tx = ccx + radius * math.cos(theta)
            ty = ccy + radius * math.sin(theta)
            xi = int(round(tx))
            yi = int(round(ty))
            if _los_clear(ccx, ccy, xi, yi):
                angle_points.append((theta, (xi, yi)))
    if not angle_points:
        return []
    angle_points.sort(key=lambda t: t[0])
    ring_points = [pt for _, pt in angle_points]  # candidate ring points with center->point LoS
    if not ring_points:
        return []

    def angle_from_center(pos):
        return math.atan2(pos[1] - ccy, pos[0] - ccx)

    selected_sorted = sorted(selected, key=lambda a: angle_from_center(a.position))
    ring_sorted = sorted(ring_points, key=lambda p: angle_from_center(p))

    used = set()  # indices in ring_sorted that are already assigned
    assigned_agents: List = []

    # helper to test direct LoS from agent to a ring point
    def agent_to_point_clear(agent, pt):
        ax, ay = int(round(agent.position[0])), int(round(agent.position[1]))
        tx, ty = int(pt[0]), int(pt[1])
        for (px, py) in _bresenham_points(ax, ay, tx, ty):
            if (px, py) == (ax, ay):
                continue
            if (px, py) in env.obstacles:
                return False
        return True

    for p in selected_sorted:
        if getattr(p, 'tasked', False):
            continue
        # find a ring slot with direct LoS from agent to target
        chosen_idx = None
        for idx, pt in enumerate(ring_sorted):
            if idx in used:
                continue
            # ensure agent -> center LoS (already filtered) and agent -> target LoS
            if not agent_to_point_clear(p, pt):
                continue
            chosen_idx = idx
            break
        if chosen_idx is None:
            # no suitable target, skip this agent
            continue
        tgt = ring_sorted[chosen_idx]
        used.add(chosen_idx)
        p.target_position = [int(tgt[0]), int(tgt[1])]
        p.tasked = True
        if node_id is not None:
            setattr(p, 'assigned_node', node_id)
        assigned_agents.append(p)

    # return only agents that satisfied LoS to center and chosen target
    return assigned_agents
