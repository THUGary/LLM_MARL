"""
Independent task graph manager for LLM_MAS.

Provides a TaskGraph class that manages a tree/DAG of task nodes.
Each node represents a task and optional agent ids. Edges represent
dependencies (parent -> child). A node becomes executable when it has
no remaining parents (i.e., all its parents are removed/accomplished).

Features:
- Initialization from a graph dict with multiple start nodes supported
- Dynamic insertion and removal of nodes and edges
- Accomplish as a node property (not a separate node):
    - immediate: once finished, release its agents and remove the node
    - condition: after finished, wait for condition(expr) then release and remove
- Only 'immediate' and 'condition' accomplish modes are supported; others are treated as 'immediate'
- Pluggable callbacks: condition evaluator and action callback

Node format (dict):
    {
        'type': 'gather'|'pursuit'|'spread'|'clear',
        'params': { ... },
        'agent_ids': [1,2,3],  # optional
        'children': [ {'id':'node2'}, ... ],
        'accomplish': {'mode': 'immediate'|'condition', 'condition': {...}}  # optional
    }

This module intentionally does not directly modify environment agents.
Instead, it calls `action_callback(node_id, node_def)` for active nodes
each step and uses `condition_evaluator(node_id, expr)` to evaluate
custom conditions for 'condition' accomplish mode.

"""
from typing import Callable, Dict, Any, Optional, Set, DefaultDict
from collections import defaultdict
import copy


class TaskGraph:
    def __init__(self,
                 condition_evaluator: Optional[Callable[[str, Dict[str, Any]], bool]] = None,
                 action_callback: Optional[Callable[[str, Dict[str, Any]], None]] = None):
        """
        condition_evaluator(node_id, condition) -> bool
            - should return True/False for whether a condition is satisfied

        action_callback(node_id, node_def)
            - invoked for every active node each step; responsible for applying
              assignments/releases against the environment (if desired).
        """
        self.nodes: Dict[str, Dict[str, Any]] = {}
        self.active: Set[str] = set()
        self.counters: Dict[str, int] = {}
        self.activated: Set[str] = set()
        self.condition_evaluator = condition_evaluator
        self.action_callback = action_callback
        # parents/children adjacency for dependency tracking
        self.parents: DefaultDict[str, Set[str]] = defaultdict(set)
        self.children: DefaultDict[str, Set[str]] = defaultdict(set)
        # track nodes we've already reported as "finished" to avoid repeated prints
        self._finished_reported = set()
        # Allowed accomplish modes (restrict to immediate|condition)
        self._allowed_accomplish_modes: Set[str] = {"immediate", "condition"}

    def _sanitize_node_accomplish(self, node: Dict[str, Any]) -> None:
        """Ensure accomplish exists and mode is one of allowed values; default to 'immediate'."""
        ac = node.get('accomplish') or {}
        mode = (ac.get('mode') or 'immediate').lower()
        if mode not in self._allowed_accomplish_modes:
            mode = 'immediate'
        node['accomplish'] = {'mode': mode, **{k: v for k, v in ac.items() if k != 'mode'}}

    def initialize(self, graph: Dict[str, Dict[str, Any]], start_nodes: Optional[list] = None):
        """
        Load graph (mapping node_id -> node_def), sanitize accomplish modes,
        build adjacency, and activate nodes with no parents (if start_nodes is None).
        """
        self.nodes = copy.deepcopy(graph or {})
        self.parents.clear()
        self.children.clear()
        # build dependency adjacency
        for pid, pnode in self.nodes.items():
            # sanitize accomplish mode
            self._sanitize_node_accomplish(pnode)
            for ch in pnode.get('children', []) or []:
                cid = ch['id'] if isinstance(ch, dict) else ch
                if cid in self.nodes:
                    self.parents[cid].add(pid)
                    self.children[pid].add(cid)

        # reset internal state
        self.active.clear()
        self.counters.clear()
        self.activated.clear()

        # determine start nodes
        if start_nodes is None:
            # activate nodes with no parents
            for nid in self.nodes.keys():
                if len(self.parents.get(nid, set())) == 0:
                    self.active.add(nid)
        else:
            for n in start_nodes:
                if n in self.nodes:
                    self.active.add(n)

        for n in list(self.active):
            self.counters[n] = 0
            self.activated.add(n)

    def insert_node(self, node_id: str, node_def: Dict[str, Any], parent: Optional[str] = None):
        """Insert a node and optionally add an edge from parent to this node."""
        if node_id in self.nodes:
            raise ValueError(f"node {node_id} already exists")
        node_copy = copy.deepcopy(node_def)
        self._sanitize_node_accomplish(node_copy)
        self.nodes[node_id] = node_copy
        if parent:
            self.add_edge(parent, node_id)

    def remove_node(self, node_id: str, remove_edges: bool = True):
        """Remove node; optionally remove incoming/outgoing edges."""
        if node_id in self.nodes:
            del self.nodes[node_id]
        # remove from active/counters
        self.active.discard(node_id)
        self.counters.pop(node_id, None)
        self.activated.discard(node_id)
        if remove_edges:
            # remove incoming
            for p in list(self.parents.get(node_id, set())):
                self.children[p].discard(node_id)
            self.parents.pop(node_id, None)
            # remove outgoing
            for c in list(self.children.get(node_id, set())):
                self.parents[c].discard(node_id)
            self.children.pop(node_id, None)
            # also cleanup children lists in stored node defs
            for nid, node in self.nodes.items():
                node['children'] = [ch for ch in (node.get('children', []) or []) if (ch.get('id') if isinstance(ch, dict) else ch) != node_id]
        # After removal, ensure any nodes that became parentless are activated.
        # Recompute parent sets for safety (in case external edits left inconsistencies).
        self.parents.clear()
        self.children.clear()
        for pid, pnode in self.nodes.items():
            for ch in pnode.get('children', []) or []:
                cid = ch['id'] if isinstance(ch, dict) else ch
                if cid in self.nodes:
                    self.parents[cid].add(pid)
                    self.children[pid].add(cid)

        # Activate all nodes that now have no parents and are not yet active.
        for nid in list(self.nodes.keys()):
            if len(self.parents.get(nid, set())) == 0:
                if nid not in self.active:
                    self.active.add(nid)
                    self.counters[nid] = 0
                    self.activated.add(nid)

    def add_edge(self, parent: str, child: str):
        if parent not in self.nodes or child not in self.nodes:
            raise KeyError('parent or child missing')
        if 'children' not in self.nodes[parent]:
            self.nodes[parent]['children'] = []
        self.nodes[parent]['children'].append({'id': child})
        self.parents[child].add(parent)
        self.children[parent].add(child)

    def remove_edge(self, parent: str, child: str):
        if parent in self.nodes:
            self.nodes[parent]['children'] = [ch for ch in (self.nodes[parent].get('children', []) or []) if (ch.get('id') if isinstance(ch, dict) else ch) != child]
        self.parents[child].discard(parent)
        self.children[parent].discard(child)

    def signal(self, node_id: str, name: str = 'instruction'):
        """No-op; kept only for API compatibility (instruction mode not supported)."""
        return

    def step(self):
        """Advance one tick: call action callback for active nodes, increment counters, evaluate transitions."""
        # record current active set so we can detect newly-activated nodes later
        prev_active = set(self.active)

        # call actions for currently active nodes
        for nid in list(prev_active):
            node = self.nodes.get(nid)
            if not node:
                continue
            if self.action_callback:
                self.action_callback(nid, node)
            self.counters[nid] = self.counters.get(nid, 0) + 1

        # determine which active nodes are finished and should accomplish
        to_remove = []
        for nid in list(self.active):
            node = self.nodes.get(nid)
            if not node:
                continue
            # finished?
            finished = False
            if self.condition_evaluator:
                finished = bool(self.condition_evaluator(nid, {'type': 'node_finished', 'node': nid}))
            # silence finished transition prints; keep internal tracking only
            if finished and nid not in self._finished_reported:
                self._finished_reported.add(nid)
            elif not finished and nid in self._finished_reported:
                self._finished_reported.discard(nid)
            # decide accomplish behavior (immediate|condition; others treated as immediate)
            if finished:
                ac = (node.get('accomplish') or {})
                mode = (ac.get('mode') or 'immediate')
                if mode not in self._allowed_accomplish_modes:
                    mode = 'immediate'
                if mode == 'immediate':
                    # release agents (no console prints)
                    if self.action_callback:
                        self.action_callback(nid, {'type': 'accomplish', 'params': {}, 'agent_ids': node.get('agent_ids')})
                    to_remove.append(nid)
                elif mode == 'condition':
                    expr = ac.get('condition')
                    ok = False
                    if self.condition_evaluator:
                        ok = bool(self.condition_evaluator(nid, expr))
                    if ok:
                        if self.action_callback:
                            self.action_callback(nid, {'type': 'accomplish', 'params': {}, 'agent_ids': node.get('agent_ids')})
                        to_remove.append(nid)

        # remove accomplished nodes and activate newly parentless children
        for nid in to_remove:
            # remember its children before removal
            children = list(self.children.get(nid, set()))
            self.remove_node(nid, remove_edges=True)
            # remove_node already activates any nodes that became parentless
            # (and sets counters to 0). We'll call their action_callback
            # immediately below so they get their "first tick" assignments
            # within the same step instead of waiting one full tick.

        # detect newly activated nodes (activated during removals) and
        # immediately invoke action_callback for them so assignments
        # happen without a transient empty-active frame.
        newly_activated = [nid for nid in list(self.active) if nid not in prev_active]
        for nid in newly_activated:
            node = self.nodes.get(nid)
            if not node:
                continue
            if self.action_callback:
                # action_callback implementations (env._tg_action) expect
                # counters[nid] == 0 on first tick; they will check that.
                self.action_callback(nid, node)
            # mark that they've had their first tick
            self.counters[nid] = self.counters.get(nid, 0) + 1
            self.activated.add(nid)

    def _eval_condition(self, nid: str, cond: Dict[str, Any]) -> bool:
        # kept for backward compatibility if needed by users
        if not cond:
            return True
        if cond.get('type') == 'condition':
            if self.condition_evaluator:
                return bool(self.condition_evaluator(nid, cond.get('expr')))
            return False
        return True

    # utilities
    def is_active(self, node_id: str) -> bool:
        return node_id in self.active

    def get_active_nodes(self):
        return set(self.active)

    def get_node(self, node_id: str) -> Optional[Dict[str, Any]]:
        return self.nodes.get(node_id)

    # -------- Utilities for inspection/printing --------
    def get_edges(self):
        """Return list of (parent, child) edges from current adjacency."""
        edges = []
        for p, chs in self.children.items():
            for c in chs:
                edges.append((p, c))
        return edges

    def pretty_print(self):
        """Print a compact view of the graph: nodes, active markers (executing), and children lists.

        A node is marked with '*' only if it's currently active AND not finished
        (i.e., still executing). Nodes that are active but already finished
        (e.g., waiting for a condition) are not starred.
        """
        print("[TaskGraph] nodes:")
        for nid, node in self.nodes.items():
            ntype = node.get('type')
            ac = (node.get('accomplish') or {}).get('mode', 'immediate')
            # compute executing marker: active and not finished
            executing = False
            if nid in self.active and self.condition_evaluator is not None:
                try:
                    finished = bool(self.condition_evaluator(nid, {'type': 'node_finished', 'node': nid}))
                    executing = not finished
                except Exception:
                    executing = True  # if evaluation fails, best-effort mark as executing
            elif nid in self.active:
                executing = True
            active = '*' if executing else ' '
            chs = list(self.children.get(nid, set()))
            print(f" {active} {nid} (type={ntype}, accomplish={ac}) -> children={chs}")
        print("[TaskGraph] edges:")
        for p, c in self.get_edges():
            print(f"  {p} -> {c}")

    def pretty_print_whole(self):
        """Print the whole graph in a single, self-contained listing per node.

        For each node, show: executing mark, basic info, parents, and children.
        This avoids flipping between separate nodes/edges sections.
        """
        print("[TaskGraph] graph (whole):")
        # stable iteration order
        for nid in sorted(self.nodes.keys()):
            node = self.nodes[nid]
            ntype = node.get('type')
            ac = (node.get('accomplish') or {}).get('mode', 'immediate')
            # executing mark (same semantics as pretty_print)
            executing = False
            if nid in self.active and self.condition_evaluator is not None:
                try:
                    finished = bool(self.condition_evaluator(nid, {'type': 'node_finished', 'node': nid}))
                    executing = not finished
                except Exception:
                    executing = True
            elif nid in self.active:
                executing = True
            mark = '*' if executing else ' '
            parents = sorted(list(self.parents.get(nid, set())))
            children = sorted(list(self.children.get(nid, set())))
            print(f" {mark} {nid} (type={ntype}, accomplish={ac}) parents={parents} children={children}")

    def to_dot(self) -> str:
        """Export graphviz DOT string for the current graph (no styling)."""
        lines = ["digraph TaskGraph {"]
        for nid, node in self.nodes.items():
            label = f"{nid}\\n{node.get('type')}"
            # mark active nodes with doublecircle style
            shape = 'doublecircle' if nid in self.active else 'ellipse'
            lines.append(f"  \"{nid}\" [label=\"{label}\", shape={shape}];")
        for p, c in self.get_edges():
            lines.append(f"  \"{p}\" -> \"{c}\";")
        lines.append("}")
        return "\n".join(lines)
