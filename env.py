try:
    import pygame
except Exception:
    pygame = None
import sys
import time
import config
from agent import Agent, Pursuer, Evader
from task_graph import TaskGraph
from random import randint
import random
import math
from collections import deque
from tasks import gather as task_gather
from tasks import pursuit as task_pursuit
from tasks import spread as task_spread
from tasks import clear as task_clear

class Environment:
    def __init__(self, grid_size=10, cell_size=48):
        self.obstacles = set()
        self.agents = []
        self.agents_positions = set()
        self.pursuers = []
        self.evaders = []
        self.grid_size = grid_size
        self.cell_size = cell_size
        # task graph manager (decoupled)
        self.tg = TaskGraph(condition_evaluator=self._tg_condition_eval, action_callback=self._tg_action)
        # dynamic queue for runtime graph edits
        self._pending_tasks = []  # entries: {id, def, parents, children, priority, replace}
        self._dyn_id_counter = 0
        # 生成障碍物（来自配置）
        for ox, oy in getattr(config, 'OBSTACLES', []):
            # 仅添加在边界内的障碍
            if 0 <= ox < self.grid_size and 0 <= oy < self.grid_size:
                self.add_obstacle(ox, oy)

        for i in range(100):
            px = randint(0, config.GRID_SIZE - 1)
            py = randint(0, config.GRID_SIZE - 1)
            while not self.is_valid_position(px, py):
                px = randint(0, config.GRID_SIZE - 1)
                py = randint(0, config.GRID_SIZE - 1)
            ag = Pursuer([px, py], i + 1)
            self.add_agent(ag)

        for i in range(100):
            px = randint(0, config.GRID_SIZE - 1)
            py = randint(0, config.GRID_SIZE - 1)
            while not self.is_valid_position(px, py):
                px = randint(0, config.GRID_SIZE - 1)
                py = randint(0, config.GRID_SIZE - 1)
            ag = Evader([px, py], i + 51)
            self.add_agent(ag)

    def add_obstacle(self, x, y):
        self.obstacles.add((x, y))
    
    def is_valid_position(self, x, y):
        # also check bounds
        if x < 0 or y < 0 or x >= self.grid_size or y >= self.grid_size:
            return False
        return (x, y) not in self.obstacles and (x, y) not in self.agents_positions

    def add_agent(self, agent):
        self.agents.append(agent)
        self.agents_positions.add((agent.position[0], agent.position[1]))
        if isinstance(agent, Pursuer):
            self.pursuers.append(agent)
        elif isinstance(agent, Evader):
            self.evaders.append(agent)
    
    def step(self):
        # apply dynamic submissions before stepping the graph
        self._process_pending_tasks()
        # process task graph first to (re)assign targets or accomplish tasks
        if self.tg is not None:
            self.tg.step()

        # 先为逃逸者构建“到最近追捕者”的多源 BFS 距离场（仅障碍阻挡）
        pursuer_sources = [(p.position[0], p.position[1]) for p in self.pursuers]
        dist_to_pursuer = self._compute_multi_source_distance(pursuer_sources) if pursuer_sources else {}
        # 为追捕者提供“到最近未被捕逃逸者”的距离场
        ev_sources = [(e.position[0], e.position[1]) for e in self.evaders if not getattr(e, 'captured', False)]
        dist_to_evader = self._compute_multi_source_distance(ev_sources) if ev_sources else {}

        for agent in self.agents:
            if agent.target_position is not None:
                move = agent.move_toward_target(self)
                if move != (0,0):
                    self.agents_positions.add((agent.position[0], agent.position[1]))
                    self.agents_positions.discard((agent.position[0]-move[0], agent.position[1]-move[1]))
            else:
                # 仅对逃逸者添加“接近则远离”的行为（策略在 agent.Evader 内实现）
                if isinstance(agent, Evader):
                    threshold = getattr(config, 'EVADER_AVOID_RADIUS', 5)
                    move = agent.decide_avoid_move(self, dist_to_pursuer, threshold)
                    if move != (0, 0):
                        agent.position[0] += move[0]
                        agent.position[1] += move[1]
                        self.agents_positions.add((agent.position[0], agent.position[1]))
                        self.agents_positions.discard((agent.position[0]-move[0], agent.position[1]-move[1]))
                elif isinstance(agent, Pursuer):
                    # 未被分配任务的追捕者自动追击 10 格内的逃逸者（决策在 Pursuer.autonomous_chase 内）
                    chase_r = getattr(config, 'PURSUER_CHASE_RADIUS', 10)
                    move = agent.autonomous_chase(self, dist_to_evader, chase_r)
                    if move != (0, 0):
                        agent.position[0] += move[0]
                        agent.position[1] += move[1]
                        self.agents_positions.add((agent.position[0], agent.position[1]))
                        self.agents_positions.discard((agent.position[0]-move[0], agent.position[1]-move[1]))
                        # 触碰则捕获
                        ex, ey = agent.position
                        ev = self._find_evader_at(ex, ey)
                        if ev is not None and not getattr(ev, 'captured', False):
                            ev.captured = True
                            ev.target_position = None

    def get_observevation(self):
        # return the positions of obstacles and other agents relative to the agent
        obs = {
            'obstacles': list(self.obstacles),
            'agents': [(agent.position, agent.id, agent.target_position) for agent in self.agents]
        }
        return obs
    
    def act(self, task):
        for task_name, task_params in task.items():
            if task_name == 'gather':
                if isinstance(task_params, list):
                    for t in task_params:
                        self.gather(t)
                else:
                    self.gather(task_params)
            # other tasks can be added here
            elif task_name == 'pursuit':
                if isinstance(task_params, list):
                    for t in task_params:
                        self.pursuit(t)
                else:
                    self.pursuit(task_params)
            elif task_name == 'spread':
                if isinstance(task_params, list):
                    for t in task_params:
                        self.spread(t)
                else:
                    self.spread(task_params)
            elif task_name == 'clear':
                if isinstance(task_params, list):
                    for t in task_params:
                        self.clear(t)
                else:
                    self.clear(task_params)

    # Task graph API (delegates to TaskGraph)
    def load_task_graph(self, graph, start_nodes=None):
        """Load and initialize a task graph (delegates to `task_graph.TaskGraph`)."""
        self.tg.initialize(graph, start_nodes=start_nodes)

    # ---------- Dynamic graph API ----------
    def submit_task(self,
                    node_id: str,
                    node_def: dict,
                    *,
                    parents: list = None,
                    children: list = None,
                    priority: int = 0,
                    replace: bool = False):
        """
        Schedule a dynamic graph update for next step.
        - node_id: id for the new node (auto-suffixed if exists)
        - node_def: standard TaskGraph node definition
        - parents: list of parent node ids (edges parent->node)
        - children: list of child node ids (edges node->child)
        - priority: higher processed first when multiple pending
        - replace: if True, reconstruct graph to satisfy latest demand (remove conflicts and rewire)
        """
        self._pending_tasks.append({
            'id': node_id,
            'def': node_def or {},
            'parents': list(parents or []),
            'children': list(children or []),
            'priority': int(priority),
            'replace': bool(replace),
        })

    def _current_assignments(self):
        """Return mapping node_id -> set(agent_ids) for currently assigned pursuers."""
        m = {}
        for p in self.pursuers:
            nid = getattr(p, 'assigned_node', None)
            if nid:
                m.setdefault(nid, set()).add(p.id)
        return m

    def _process_pending_tasks(self):
        if not self._pending_tasks:
            return
        # process by priority (high -> low)
        self._pending_tasks.sort(key=lambda x: x['priority'], reverse=True)
        while self._pending_tasks:
            item = self._pending_tasks.pop(0)
            base_id = item['id']
            node_def = item['def']
            parents = item['parents']
            children = item['children']
            replace = item['replace']

            # ensure unique id
            nid = base_id
            while self.tg.get_node(nid) is not None:
                self._dyn_id_counter += 1
                nid = f"{base_id}_{self._dyn_id_counter}"

            # detect conflicts: overlapping agent_ids with currently assigned nodes
            new_ids = set(node_def.get('agent_ids', []) or [])
            conflicts = set()
            if new_ids:
                assign = self._current_assignments()
                for onid, aids in assign.items():
                    if new_ids & aids:
                        conflicts.add(onid)

            # reconstruct graph if replace or conflicts exist
            if replace or conflicts:
                # Build a new graph: copy existing nodes then remove conflicting nodes
                new_graph = {k: v for k, v in self.tg.nodes.items() if k not in conflicts}
                # Insert the new node
                new_graph[nid] = node_def
                # Rebuild edges excluding removed nodes
                for p, chs in self.tg.children.items():
                    if p in conflicts:
                        continue
                    for c in chs:
                        if c in conflicts:
                            continue
                        if p in new_graph and c in new_graph:
                            new_graph[p].setdefault('children', [])
                            if {'id': c} not in new_graph[p]['children']:
                                new_graph[p]['children'].append({'id': c})
                # Connect requested parents/children if they exist in new_graph
                for pr in parents:
                    if pr in new_graph:
                        new_graph[pr].setdefault('children', [])
                        if {'id': nid} not in new_graph[pr]['children']:
                            new_graph[pr]['children'].append({'id': nid})
                for ch in children:
                    if ch in new_graph:
                        new_graph[nid].setdefault('children', [])
                        if {'id': ch} not in new_graph[nid]['children']:
                            new_graph[nid]['children'].append({'id': ch})
                # Reinitialize (accomplish semantics will be recomputed)
                self.tg.initialize(new_graph, start_nodes=None)
                # Release agents from removed nodes immediately
                for p in self.pursuers:
                    if getattr(p, 'assigned_node', None) in conflicts:
                        p.tasked = False
                        p.target_position = None
                        try:
                            delattr(p, 'assigned_node')
                        except Exception:
                            pass
                # If the new node becomes a parent of any node that was executing,
                # stop those child nodes immediately (release their agents) so they don't continue moving.
                for ch in children:
                    if self.tg.get_node(ch) is not None:
                        try:
                            self._stop_executing_node(ch)
                        except Exception:
                            pass
                # Optional: print graph after reconstruction
                try:
                    self.print_task_graph()
                except Exception:
                    pass
                continue

            # No reconstruction: insert node & add edges where possible
            try:
                self.tg.insert_node(nid, node_def, parent=None)
            except Exception:
                # fallback: if exists, modify in place
                pass
            for pr in parents:
                if self.tg.get_node(pr) is not None:
                    try:
                        self.tg.add_edge(pr, nid)
                    except Exception:
                        pass
            for ch in children:
                if self.tg.get_node(ch) is not None:
                    try:
                        # If child is currently executing, stop it before adding a new parent
                        was_exec = False
                        if self.tg.is_active(ch):
                            try:
                                finished = bool(self._tg_condition_eval(ch, {'type': 'node_finished', 'node': ch}))
                                was_exec = not finished
                            except Exception:
                                was_exec = True
                        self.tg.add_edge(nid, ch)
                        if was_exec:
                            self._stop_executing_node(ch)
                    except Exception:
                        pass
            try:
                self.print_task_graph()
            except Exception:
                pass

    # ---------- Graph printing helpers ----------
    def print_task_graph(self):
        """Print current task graph as a whole with executing marks, parents and children per node."""
        print("\n=== Task Graph (current) ===")
        self.tg.pretty_print_whole()
        print("===========================\n")

    def signal(self, node_id: str, name: str = 'instruction'):
        """No-op compatibility shim; instruction-based accomplish not supported."""
        if self.tg:
            self.tg.signal(node_id, name)

    # ---------- Control helpers ----------
    def _is_executing_node(self, nid: str) -> bool:
        """Return True if a node is active and not finished (i.e., executing)."""
        try:
            if not self.tg or not self.tg.is_active(nid):
                return False
            finished = bool(self._tg_condition_eval(nid, {'type': 'node_finished', 'node': nid}))
            return not finished
        except Exception:
            return nid in (self.tg.get_active_nodes() if self.tg else set())

    def _stop_executing_node(self, nid: str):
        """Immediately stop a node: release its assigned agents and deactivate it in the graph."""
        # release agents assigned to this node
        for p in self.pursuers:
            if getattr(p, 'assigned_node', None) == nid:
                p.tasked = False
                p.target_position = None
                try:
                    delattr(p, 'assigned_node')
                except Exception:
                    pass
        # deactivate in task graph: remove from active and reset counter to ensure fresh first tick later
        try:
            if self.tg:
                self.tg.active.discard(nid)
                self.tg.counters.pop(nid, None)
                if hasattr(self.tg, '_finished_reported'):
                    self.tg._finished_reported.discard(nid)
        except Exception:
            pass

    def _tg_condition_eval(self, node_id, expr):
        """Evaluate condition expressions delegated from TaskGraph."""
        if expr is None:
            return False
        # node_finished: whether all agents assigned to a given node have finished
        # their movement (reached targets or have been released).
        if isinstance(expr, dict) and expr.get('type') == 'node_finished':
            target_node = expr.get('node')
            if not target_node:
                return False
            # resolve assigned agents: prefer explicit agent_ids defined on node,
            # otherwise use the agent.assigned_node attribute set when assigned.
            node_def = self.tg.get_node(target_node) if self.tg else None
            assigned = []
            if node_def and node_def.get('agent_ids'):
                ids = set(node_def.get('agent_ids', []))
                assigned = [p for p in self.pursuers if p.id in ids]
            else:
                assigned = [p for p in self.pursuers if getattr(p, 'assigned_node', None) == target_node]

            # if there are no assigned agents, treat as finished
            if not assigned:
                return True

            # choose loose finish tolerance (Euclidean)
            default_tol = getattr(config, 'FINISH_TOLERANCE_DEFAULT', 8)
            ntype = node_def.get('type') if node_def else None
            tol = default_tol
            if ntype:
                key = f'FINISH_TOLERANCE_{ntype.upper()}'
                tol = getattr(config, key, default_tol)

            def agent_finished(a):
                # finished if not tasked, or no target, or within tolerance of target
                if not getattr(a, 'tasked', False):
                    return True
                if a.target_position is None:
                    return True
                try:
                    ax, ay = float(a.position[0]), float(a.position[1])
                    tx, ty = float(a.target_position[0]), float(a.target_position[1])
                    dist = math.hypot(ax - tx, ay - ty)
                    return dist <= tol
                except Exception:
                    return False

            # debug: if node is a spread, print per-agent diagnostics to explain finish decisions
            try:
                if node_def and (node_def.get('type') or '').lower() == 'spread':
                    if getattr(config, 'DEBUG_TG_DIAG', False):
                        infos = []
                        for a in assigned:
                            tasked = getattr(a, 'tasked', False)
                            tgt = a.target_position
                            if tgt is None:
                                d = None
                            else:
                                d = math.hypot(float(a.position[0]) - float(tgt[0]), float(a.position[1]) - float(tgt[1]))
                            infos.append((a.id, tasked, tgt, d))
                        print(f"[TG-DIAG] node_finished check for {target_node}: tol={tol} assigned={len(assigned)} details={infos}")
            except Exception:
                pass

            return all(agent_finished(a) for a in assigned)

        # nodes_finished: wait until multiple nodes' assigned agents are finished
        if isinstance(expr, dict) and expr.get('type') == 'nodes_finished':
            nodes = expr.get('nodes') or []
            if isinstance(nodes, str):
                nodes = [nodes]
            if not nodes:
                return True
            for n in nodes:
                ok = self._tg_condition_eval(node_id, {'type': 'node_finished', 'node': n})
                if not ok:
                    return False
            return True
        # node_accomplished: whether a given node has been accomplished (removed from graph)
        if isinstance(expr, dict) and expr.get('type') == 'node_accomplished':
            target_node = expr.get('node')
            if not target_node or not self.tg:
                return False
            # A node is considered accomplished once it's removed from the graph
            return self.tg.get_node(target_node) is None
        # nodes_accomplished: whether all given nodes have been accomplished
        if isinstance(expr, dict) and expr.get('type') == 'nodes_accomplished':
            nodes = expr.get('nodes') or []
            if isinstance(nodes, str):
                nodes = [nodes]
            if not nodes:
                return True
            for n in nodes:
                if not self._tg_condition_eval(node_id, {'type': 'node_accomplished', 'node': n}):
                    return False
            return True
        # unknown expression
        return False

    def _tg_action(self, nid, node):
        """Action callback invoked by TaskGraph for each active node.
        This mirrors the previous _apply_node_action behavior but works as a callback.
        """
        ntype = node.get('type')
        params = node.get('params', {})
        agent_ids = node.get('agent_ids')

        def get_pursuers_by_ids(ids):
            res = []
            for pid in ids:
                for p in self.pursuers:
                    if p.id == pid:
                        res.append(p)
                        break
            return res

        # Only apply assignment/release actions on the first tick the node is active
        first_tick = False
        try:
            first_tick = (self.tg.counters.get(nid, 0) == 0)
        except Exception:
            first_tick = False

        if ntype == 'accomplish':
            # Release agents immediately; prefer releasing only agents that
            # were assigned to this specific node (by assigned_node). If
            # explicit agent_ids are provided, release those; otherwise
            # release only pursuers whose assigned_node matches nid.
            if agent_ids:
                for p in get_pursuers_by_ids(agent_ids):
                    p.tasked = False
                    p.target_position = None
                    try:
                        if hasattr(p, 'assigned_node') and getattr(p, 'assigned_node') == nid:
                            delattr(p, 'assigned_node')
                    except Exception:
                        pass
            else:
                for p in self.pursuers:
                    if getattr(p, 'assigned_node', None) == nid:
                        p.tasked = False
                        p.target_position = None
                        try:
                            delattr(p, 'assigned_node')
                        except Exception:
                            pass
            return

        if agent_ids:
            purs = get_pursuers_by_ids(agent_ids)
            if first_tick:
                if ntype == 'gather':
                    pos = params.get('position')
                    if pos is None:
                        return
                    for p in purs:
                        p.target_position = list(pos)
                        p.tasked = True
                        setattr(p, 'assigned_node', nid)
                elif ntype == 'pursuit':
                    cx, cy = params.get('position', (0,0))
                    radius = int(params.get('radius', 10))
                    k = len(purs)
                    if k == 0:
                        return
                    ring_points = []
                    for i in range(k):
                        theta = 2.0 * math.pi * i / k
                        tx = cx + radius * math.cos(theta)
                        ty = cy + radius * math.sin(theta)
                        ring_points.append(self._nearest_valid_point(tx, ty, max_dr=5))
                    def angle_from_center(pos):
                        return math.atan2(pos[1] - cy, pos[0] - cx)
                    purs_sorted = sorted(purs, key=lambda a: angle_from_center(a.position))
                    ring_sorted = sorted(ring_points, key=lambda p: angle_from_center(p))
                    for p, tgt in zip(purs_sorted, ring_sorted):
                        p.target_position = list(tgt)
                        p.tasked = True
                        setattr(p, 'assigned_node', nid)
                    # (silenced) previously printed average distance diagnostics
                    # try:
                    #     default_tol = getattr(config, 'FINISH_TOLERANCE_DEFAULT', 8)
                    #     key = f'FINISH_TOLERANCE_{(node.get("type") or "").upper()}'
                    #     tol = getattr(config, key, default_tol)
                    #     dists = [math.hypot(a.position[0] - tgt[0], a.position[1] - tgt[1]) for a, tgt in zip(purs_sorted, ring_sorted)]
                    #     avg = sum(dists) / len(dists) if dists else 0.0
                    #     print(f"[TG-SPREAD] node={nid} assigned={len(dists)} avg_dist={avg:.2f} tol={tol}")
                    # except Exception:
                    #     pass
                elif ntype == 'spread':
                    cx, cy = params.get('position', (0,0))
                    outer_r = int(params.get('post_radius', params.get('radius', 10) + 10))
                    k = len(purs)
                    if k == 0:
                        return
                    ring_points = []
                    for i in range(k):
                        theta = 2.0 * math.pi * i / k
                        tx = cx + outer_r * math.cos(theta)
                        ty = cy + outer_r * math.sin(theta)
                        ring_points.append(self._nearest_valid_point(tx, ty, max_dr=5))
                    def angle_from_center(pos):
                        return math.atan2(pos[1] - cy, pos[0] - cx)
                    purs_sorted = sorted(purs, key=lambda a: angle_from_center(a.position))
                    ring_sorted = sorted(ring_points, key=lambda p: angle_from_center(p))
                    for p, tgt in zip(purs_sorted, ring_sorted):
                        p.target_position = list(tgt)
                        p.tasked = True
                        setattr(p, 'assigned_node', nid)
                elif ntype == 'clear':
                    rect = params.get('rect', (0,0,self.grid_size-1,self.grid_size-1))
                    direction = params.get('direction', 'left-to-right')
                    x1, y1, x2, y2 = rect
                    x1, x2 = sorted((max(0, min(self.grid_size - 1, x1)), max(0, min(self.grid_size - 1, x2))))
                    y1, y2 = sorted((max(0, min(self.grid_size - 1, y1)), max(0, min(self.grid_size - 1, y2))))
                    capacity = (y2 - y1 + 1) if direction in ('left-to-right','right-to-left') else (x2 - x1 + 1)
                    n = min(len(purs), capacity)
                    if n <= 0:
                        return
                    if direction in ('left-to-right','right-to-left'):
                        opp_edge_x = x2 if direction == 'left-to-right' else x1
                        stepf = capacity / float(n)
                        idxs = [min(capacity - 1, int(i * stepf + stepf / 2)) for i in range(n)]
                        ys = [y1 + k for k in idxs]
                        targets = [self._nearest_valid_point(opp_edge_x, yy, max_dr=5) for yy in ys]
                        sort_key_agent = lambda a: a.position[1]
                        sort_key_target = lambda p: p[1]
                    else:
                        opp_edge_y = y2 if direction == 'top-to-bottom' else y1
                        stepf = capacity / float(n)
                        idxs = [min(capacity - 1, int(i * stepf + stepf / 2)) for i in range(n)]
                        xs = [x1 + k for k in idxs]
                        targets = [self._nearest_valid_point(xx, opp_edge_y, max_dr=5) for xx in xs]
                        sort_key_agent = lambda a: a.position[0]
                        sort_key_target = lambda p: p[0]
                    picked = sorted(purs, key=sort_key_agent)[:n]
                    targets_sorted = sorted(targets, key=sort_key_target)
                    for agent_obj, tgt in zip(picked, targets_sorted):
                        agent_obj.target_position = list(tgt)
                        agent_obj.tasked = True
                        setattr(agent_obj, 'assigned_node', nid)
            # do nothing on subsequent ticks; assignments were applied on first_tick
            return
        else:
            if first_tick:
                if ntype == 'gather':
                    self.gather({'position': params.get('position'), 'min_agents': params.get('min_agents', len(self.pursuers))}, node_id=nid)
                elif ntype == 'pursuit':
                    self.pursuit({'position': params.get('position'), 'radius': params.get('radius', 10), 'min_agents': params.get('min_agents', len(self.pursuers))}, node_id=nid)
                elif ntype == 'spread':
                    self.spread({'position': params.get('position'), 'radius': params.get('radius', 10), 'post_radius': params.get('post_radius', params.get('radius', 10) + 10)}, node_id=nid)
                elif ntype == 'clear':
                    self.clear({'rect': params.get('rect'), 'direction': params.get('direction', 'left-to-right'), 'start_band': params.get('start_band', 1), 'min_agents': params.get('min_agents', 0)}, node_id=nid)
            # do nothing on subsequent ticks
    
    def _k_nearest(self, agents, target_pos, k):
        # 使用考虑障碍物阻挡的“曼哈顿最短路径长度”（四邻接）进行排序；无路则视为无穷大并过滤
        # 为效率，先从目标点做一次 BFS，得到全图距离场
        field = self.compute_distance_field(tuple(target_pos))
        scored = []
        for a in agents:
            dist = field.get((a.position[0], a.position[1]), float('inf'))
            if math.isfinite(dist):
                scored.append((dist, a))
        scored.sort(key=lambda x: x[0])
        return [a for _, a in scored][:max(0, int(k))]

    def shortest_path_length(self, start, goal):
        """
        计算从 start 到 goal 的最短路径步数（四方向），仅将障碍物视为不可通行。
        若不可达，返回 float('inf')。

        - start/goal: (x, y)
        """
        sx, sy = start
        gx, gy = goal
        # 边界裁剪
        if not (0 <= sx < self.grid_size and 0 <= sy < self.grid_size):
            return float('inf')
        if not (0 <= gx < self.grid_size and 0 <= gy < self.grid_size):
            return float('inf')
        if (gx, gy) in self.obstacles:
            # 目标点本身不可达
            return float('inf')
        if (sx, sy) == (gx, gy):
            return 0

        # BFS（仅以障碍作为阻挡，不将其它 agent 视为永久阻挡）
        q = deque()
        q.append((sx, sy, 0))
        visited = set([(sx, sy)])
        dirs = [(1, 0), (-1, 0), (0, 1), (0, -1)]

        while q:
            x, y, d = q.popleft()
            for dx, dy in dirs:
                nx, ny = x + dx, y + dy
                if not (0 <= nx < self.grid_size and 0 <= ny < self.grid_size):
                    continue
                if (nx, ny) in visited:
                    continue
                if (nx, ny) in self.obstacles:
                    continue
                if (nx, ny) == (gx, gy):
                    return d + 1
                visited.add((nx, ny))
                q.append((nx, ny, d + 1))

        return float('inf')

    def compute_distance_field(self, goal):
        """
        从 goal 出发的 BFS 距离场：返回 dict[(x,y)] = 最短步长。
        仅障碍阻挡，不考虑其他 agent 的占位。
        """
        gx, gy = goal
        if not (0 <= gx < self.grid_size and 0 <= gy < self.grid_size):
            return {}
        if (gx, gy) in self.obstacles:
            return {}

        dist = {(gx, gy): 0}
        q = deque([(gx, gy)])
        dirs = [(1, 0), (-1, 0), (0, 1), (0, -1)]
        while q:
            x, y = q.popleft()
            d = dist[(x, y)]
            for dx, dy in dirs:
                nx, ny = x + dx, y + dy
                if not (0 <= nx < self.grid_size and 0 <= ny < self.grid_size):
                    continue
                if (nx, ny) in self.obstacles:
                    continue
                if (nx, ny) in dist:
                    continue
                dist[(nx, ny)] = d + 1
                q.append((nx, ny))
        return dist

    def _find_agent_at(self, x, y, cls=None):
        for a in self.agents:
            if a.position[0] == x and a.position[1] == y:
                if cls is None or isinstance(a, cls):
                    return a
        return None

    def _find_evader_at(self, x, y):
        ev = self._find_agent_at(x, y, Evader)
        return ev

    def _find_pursuer_at(self, x, y):
        pu = self._find_agent_at(x, y, Pursuer)
        return pu

    def _compute_multi_source_distance(self, sources):
        """
        多源 BFS：计算到最近源点的最短步数（四邻接），仅障碍阻挡。
        sources: 列表[(x,y)]
        返回: dict[(x,y)] = 距离
        """
        from collections import deque
        q = deque()
        dist = {}
        dirs = [(1,0), (-1,0), (0,1), (0,-1)]
        for sx, sy in sources:
            if 0 <= sx < self.grid_size and 0 <= sy < self.grid_size and (sx, sy) not in self.obstacles:
                dist[(sx, sy)] = 0
                q.append((sx, sy))
        while q:
            x, y = q.popleft()
            d0 = dist[(x, y)]
            for dx, dy in dirs:
                nx, ny = x + dx, y + dy
                if not (0 <= nx < self.grid_size and 0 <= ny < self.grid_size):
                    continue
                if (nx, ny) in self.obstacles:
                    continue
                if (nx, ny) in dist:
                    continue
                dist[(nx, ny)] = d0 + 1
                q.append((nx, ny))
        return dist

    def _nearest_valid_point(self, x, y, max_dr=5):
        # 寻找靠近 (x,y) 的最近可行网格点
        x = int(round(x)); y = int(round(y))
        if self.is_valid_position(x, y):
            return (x, y)
        for r in range(1, max_dr + 1):
            for dx in range(-r, r + 1):
                for dy in range(-r, r + 1):
                    if abs(dx) + abs(dy) > r:
                        continue
                    nx, ny = x + dx, y + dy
                    if self.is_valid_position(nx, ny):
                        return (nx, ny)
        return (max(0, min(self.grid_size - 1, x)),
                max(0, min(self.grid_size - 1, y)))
    
    def gather(self, task_gather_params, node_id=None):
        # delegate to tasks.gather module
        return task_gather(self, task_gather_params, node_id=node_id)

    def pursuit(self, task_pursuit_params, node_id=None):
        # delegate to tasks.pursuit module
        return task_pursuit(self, task_pursuit_params, node_id=node_id)

    def spread(self, task_spread_params, node_id=None):
        # delegate to tasks.spread module
        return task_spread(self, task_spread_params, node_id=node_id)


    def clear(self, task_clear_params, node_id=None):
        # delegate to tasks.clear module
        return task_clear(self, task_clear_params, node_id=node_id)


    def render(self, window_title="Environment", screen=None):
        """
        使用 pygame 渲染网格、障碍物与 agent。
        block=True 会进入渲染循环直到窗口关闭；block=False 则绘制一帧后返回。
        如果提供 step_hz（>0），在渲染循环中按该频率调用 self.step().
        """
        if pygame is None:
            raise RuntimeError("pygame 未安装，无法进行渲染。请先安装 pygame。")

        # draw background
        screen.fill((255, 255, 255))
        size = self.grid_size * self.cell_size

        # draw obstacles
        for (ox, oy) in self.obstacles:
            rect = pygame.Rect(ox * self.cell_size, oy * self.cell_size, self.cell_size, self.cell_size)
            pygame.draw.rect(screen, (150, 40, 40), rect)

        # draw agents
        for agent in self.agents:
            # support position as list or tuple or object with x,y
            pos = agent.position
            try:
                ax, ay = int(pos[0]), int(pos[1])
            except Exception:
                # fallback if position is object with attributes
                ax, ay = int(getattr(pos, 'x', 0)), int(getattr(pos, 'y', 0))

            cx = ax * self.cell_size + self.cell_size // 2
            cy = ay * self.cell_size + self.cell_size // 2
            radius = max(4, self.cell_size // 3)
            if isinstance(agent, Pursuer):
                # draw pursuer color depending on tasked state
                if getattr(agent, 'tasked', False):
                    color = (140, 20, 20)  # dark red for tasked
                else:
                    color = (220, 60, 60)  # normal red for untasked
                pygame.draw.circle(screen, color, (cx, cy), radius)
            elif isinstance(agent, Evader):
                pygame.draw.circle(screen, (60, 160, 220), (cx, cy), radius)
            # draw id if available
            '''
            if hasattr(agent, 'id'):
                font = pygame.font.SysFont(None, max(12, self.cell_size // 3))
                txt = font.render(str(agent.id), True, (10, 10, 10))
                txt_rect = txt.get_rect(center=(cx, cy))
                screen.blit(txt, txt_rect)
            '''
        pygame.display.flip()
