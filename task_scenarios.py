"""
Centralized task graph definitions for LLM_MAS demos.

Usage:
    from task_scenarios import get_demo_graph
    graph = get_demo_graph()

Keep this file free of pygame/env side-effects; only pure data/builders.
"""
from typing import Dict, Any


def get_demo_graph() -> Dict[str, Dict[str, Any]]:
    """Return the demo task graph used by main.py.

    Notes:
    - two parallel gathers (left/right) -> each spawns a spread
    - a corridor clear happens in parallel
    - after both spreads finish, a large pursuit (encircle) node activates
    - clear_corridor uses accomplish condition to wait until 'encircle' is accomplished
    - encircle accomplishes immediately
    """
    return {
        'gather_left': {
            'type': 'gather',
            'params': {'position': (40, 60), 'min_agents': 8},
            'accomplish': {'mode': 'immediate'},
            'children': [{'id': 'spread_left'}]
        },
        'gather_right': {
            'type': 'gather',
            'params': {'position': (120, 60), 'min_agents': 8},
            'accomplish': {'mode': 'immediate'},
            'children': [{'id': 'spread_right'}]
        },
        'spread_left': {
            'type': 'spread',
            'params': {'position': (40, 60), 'radius': 10, 'post_radius': 28},
            'accomplish': {'mode': 'immediate'},
            'children': [{'id': 'encircle'}]
        },
        'spread_right': {
            'type': 'spread',
            'params': {'position': (120, 60), 'radius': 10, 'post_radius': 28},
            'accomplish': {'mode': 'immediate'},
            'children': [{'id': 'encircle'}]
        },
        'clear_corridor': {
            'type': 'clear',
            'params': {'rect': (20, 180, 160, 220), 'direction': 'left-to-right', 'start_band': 1, 'min_agents': 20},
            # wait until 'encircle' node is accomplished (removed) before accomplishing this node
            'accomplish': {'mode': 'condition', 'condition': {'type': 'node_accomplished', 'node': 'encircle'}}
        },
        'encircle': {
            'type': 'pursuit',
            'params': {'position': (80, 80), 'radius': 24, 'min_agents': 20},
            'accomplish': {'mode': 'immediate'}
        }
    }
