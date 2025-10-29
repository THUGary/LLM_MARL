from env import Environment
from agent import Agent, Pursuer, Evader
import config
from random import randint
import pygame
try:
    from llm import llm_task_parse
except Exception:
    llm_task_parse = None
from debug_utils import log_executing
from task_scenarios import get_demo_graph
import time
import time

def main():
    pygame.init()
    pygame.display.set_caption("LLM_MAS Environment")
    running = True
    env = Environment(grid_size=config.GRID_SIZE, cell_size=config.CELL_SIZE)
    screen = pygame.display.set_mode((config.GRID_SIZE * config.CELL_SIZE, config.GRID_SIZE * config.CELL_SIZE))
    # Load the demo task graph from centralized scenarios for better management
    graph = get_demo_graph()

    # schedule: activate the graph, then after a few seconds send an instruction
    # to activate `reinforce_wait` manually as an example of an instruction-triggered node.
    env.load_task_graph(graph)
    interval = 1.0 / config.STEP_HZ if config.STEP_HZ > 0 else 0.1
    start_time = time.time()
    # flags for dynamic submissions
    dyn_submitted_1 = False
    dyn_submitted_2 = False
    try:
        while running:
            if not pygame.display.get_init():
                break
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False 
            # run environment step and render
            env.step()
            time.sleep(interval)
            env.render(window_title="LLM_MAS Environment", screen=pygame.display.get_surface())

            # periodic debug print using utility (every second, throttled)
            log_executing(env, throttle_seconds=1.0)

            # ---- demo: dynamic insertions by time ----
            elapsed = time.time() - start_time
            # 1) After 5s, insert a new pursuit that runs after encircle as a child (no replace)
            if not dyn_submitted_1 and elapsed > 5.0:
                env.submit_task(
                    node_id='tighten_ring',
                    node_def={
                        'type': 'pursuit',
                        'params': {'position': (80, 80), 'radius': 20, 'min_agents': 12},
                        'accomplish': {'mode': 'immediate'}
                    },
                    parents=['encircle'],
                    children=[],
                    priority=5,
                    replace=False
                )
                dyn_submitted_1 = True

            # 2) After 12s, submit a new clear that reconstructs plan (replace)
            if not dyn_submitted_2 and elapsed > 15.0:
                env.submit_task(
                    node_id='dyn_clear',
                    node_def={
                        'type': 'clear',
                        'params': {'rect': (0, 30, 160, 50), 'direction': 'left-to-right', 'start_band': 2, 'min_agents': 15},
                        'accomplish': {'mode': 'immediate'}
                    },
                    parents=[],
                    children=['encircle'],
                    priority=10,
                    replace=True
                )
                dyn_submitted_2 = True
    
    except KeyboardInterrupt:
            print("已接收到中断 (Ctrl+C)，正在退出...")
            running = False

    pygame.quit()


if __name__ == "__main__":
    main()