"""
Task: spread, mirrors env.spread behavior.
"""
from typing import Dict, Any
import math
import config


def spread(env, task_spread: Dict[str, Any], node_id=None):
    """
    将 radius 内的追捕者平均分布到以 position 为圆心、post_radius 为半径的圆周上。
    已被分配(tasked=True)的个体不会被重新分配。
    """
    cx, cy = task_spread['position']
    inner_r = int(task_spread.get('radius', 10))
    outer_r = int(task_spread.get('post_radius', inner_r + 10))
    select_bfs_radius = task_spread.get('select_bfs_radius')

    # 确保中心不是障碍；若是则移动到最近可行点
    ccx, ccy = int(round(cx)), int(round(cy))
    if (ccx, ccy) in env.obstacles or not (0 <= ccx < env.grid_size and 0 <= ccy < env.grid_size):
        ccx, ccy = env._nearest_valid_point(ccx, ccy, max_dr=10)

    # 直线视线检查：agent->center 和 center->target 必须直线无障碍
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

    # 仅选择半径内且未分配的追捕者，且 agent->center 有直线视线
    inside = [p for p in env.pursuers if not getattr(p, 'tasked', False) and _los_clear(p.position[0], p.position[1], ccx, ccy)]
    if select_bfs_radius is not None:
        df = env.compute_distance_field((ccx, ccy))
        inside = [p for p in inside if df.get((p.position[0], p.position[1]), float('inf')) <= select_bfs_radius]
        # Stable ordering by BFS distance
        inside.sort(key=lambda a: df.get((a.position[0], a.position[1]), float('inf')))
    else:
        inside = [p for p in inside if math.hypot(p.position[0] - ccx, p.position[1] - ccy) <= inner_r]
    if not inside:
        return []

    k = len(inside)
    # 生成环上目标点：优先使用 BFS 壳层（若提供），否则按欧氏外圈生成
    ring_points = []
    post_bfs_radius = task_spread.get('post_bfs_radius')
    if post_bfs_radius is not None:
        df2 = env.compute_distance_field((ccx, ccy))
        shell = [(x, y) for x in range(env.grid_size) for y in range(env.grid_size) if df2.get((x, y)) == post_bfs_radius]
        if shell:
            shell.sort(key=lambda p: math.atan2(p[1] - ccy, p[0] - ccx))
            n = len(shell)
            step = n / float(k) if k > 0 else 1
            idxs = [min(n - 1, int(i * step + step / 2)) for i in range(k)]
            cand = [shell[i] for i in idxs]
            # 保留与中心直线可达的点
            ring_points = [p for p in cand if _los_clear(ccx, ccy, p[0], p[1])]
    if not ring_points:
        for i in range(k):
            theta = 2.0 * math.pi * i / k
            tx = ccx + outer_r * math.cos(theta)
            ty = ccy + outer_r * math.sin(theta)
            pt = env._nearest_valid_point(tx, ty, max_dr=5)
            if _los_clear(ccx, ccy, pt[0], pt[1]):
                ring_points.append(pt)

    def angle_from_center(pos):
        return math.atan2(pos[1] - cy, pos[0] - cx)

    # 按与中心的角度排序，减少交叉
    inside_sorted = sorted(inside, key=lambda a: angle_from_center(a.position))
    ring_sorted = sorted(ring_points, key=lambda p: angle_from_center(p))

    for p, tgt in zip(inside_sorted, ring_sorted):
        p.target_position = list(tgt)
        p.tasked = True
        if node_id is not None:
            setattr(p, 'assigned_node', node_id)

        # (silenced) previously printed average distance diagnostics
        # kept for potential future debugging; avoid noisy logs by default
        # try:
        #     node_name = node_id if node_id is not None else '<unnamed>'
        #     default_tol = getattr(config, 'FINISH_TOLERANCE_DEFAULT', 8)
        #     key = 'FINISH_TOLERANCE_SPREAD'
        #     tol = getattr(config, key, default_tol)
        #     assigned = list(zip(inside_sorted, ring_sorted))
        #     dists = [math.hypot(a.position[0] - tgt[0], a.position[1] - tgt[1]) for a, tgt in assigned]
        #     avg = sum(dists) / len(dists) if dists else 0.0
        #     print(f"[TG-SPREAD] node={node_name} assigned={len(dists)} avg_dist={avg:.2f} tol={tol}")
        # except Exception:
        #     pass

    return inside
