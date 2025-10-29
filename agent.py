import math
import random
class Agent:
    def __init__(self, position,id):
        self.position = position
        self.id = id
        self.target_position = None
        self.movement = (0,0)
        
    def move_toward_target(self,env):
        # simple greedy move toward target
        move = None
        if self.position[0] < self.target_position[0] and self.position[1] < self.target_position[1]:
            move = (1,1)
        elif self.position[0] < self.target_position[0] and self.position[1] > self.target_position[1]:
            move = (1,-1)
        elif self.position[0] > self.target_position[0] and self.position[1] < self.target_position[1]:
            move = (-1,1)
        elif self.position[0] > self.target_position[0] and self.position[1] > self.target_position[1]:
            move = (-1,-1)
        elif self.position[0] < self.target_position[0]:
            move = (1,0)
        elif self.position[0] > self.target_position[0]:
            move = (-1,0)
        elif self.position[1] < self.target_position[1]:
            move = (0,1)
        elif self.position[1] > self.target_position[1]:
            move = (0,-1)
        else:
            move = (0,0)
        # check if the move is valid
        if env.is_valid_position(self.position[0] + move[0], self.position[1] + move[1]):
            pass
        #else move to the valid drection with the smallest distance to target
        elif abs(self.position[0]-self.target_position[0]) + abs(self.position[1]-self.target_position[1])<= 5:
            move = (0,0)
        else:
            directions = [(1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)]
            min_dist = float('inf')
            best_move = (0,0)
            for d in directions:
                new_x = self.position[0] + d[0]
                new_y = self.position[1] + d[1]
                if env.is_valid_position(new_x, new_y):
                    dist = ((new_x - self.target_position[0])**2 + (new_y - self.target_position[1])**2)**0.5
                    if dist < min_dist:
                        min_dist = dist
                        best_move = d
            move = best_move
        self.movement = move
        self.position[0] += self.movement[0]
        self.position[1] += self.movement[1]
        return self.movement
        


class Pursuer(Agent):
    def __init__(self, position, id):
        super().__init__(position, id)
        self.type = 'pursuer'
        # tasked 表示是否被上层任务分配（gather/pursuit/spread/clear）
        self.tasked = False

    def autonomous_chase(self, env, dist_to_evader, chase_radius=10):
        """
        决定一个四向步伐以靠近最近逃逸者（基于多源距离场 dist_to_evader）。
        - env: Environment 实例（用于检测边界、障碍与占位）
        - dist_to_evader: dict[(x,y)] -> int，多源 BFS 距离场（到最近未被捕的逃逸者）
        - chase_radius: 若当前位置到最近逃逸者的距离 > chase_radius 则不触发追击
        返回: (dx, dy) 或 (0,0) 表示不动。该函数不直接修改位置，由调用方在通过合法性检查后应用移动并处理捕获。
        """
        if getattr(self, 'tasked', False):
            return (0, 0)

        ax, ay = int(self.position[0]), int(self.position[1])
        d = dist_to_evader.get((ax, ay), float('inf'))
        if not (math.isfinite(d) and 0 < d <= chase_radius):
            return (0, 0)

        dirs = [(1,0), (-1,0), (0,1), (0,-1)]
        best = []
        best_val = float('inf')
        for dx, dy in dirs:
            nx, ny = ax + dx, ay + dy
            # 越界或障碍跳过
            if nx < 0 or ny < 0 or nx >= env.grid_size or ny >= env.grid_size:
                continue
            if (nx, ny) in env.obstacles:
                continue
            # 不允许撞上其他追捕者
            occ = env._find_pursuer_at(nx, ny)
            if occ is not None and occ is not self:
                continue
            val = dist_to_evader.get((nx, ny), float('inf'))
            if val < best_val:
                best_val = val
                best = [(dx, dy)]
            elif val == best_val:
                best.append((dx, dy))

        if best and best_val < d:
            return random.choice(best)
        return (0, 0)
    
    def move_toward_target_agent(self, env, target_agent):
        if target_agent is None:
            return
        self.target_position = target_agent.position
        super().move_toward_target(env)

class Evader(Agent):
    def __init__(self, position, id):
        super().__init__(position, id)
        self.type = 'evader'
        self.captured = False
    
    def decide_avoid_move(self, env, dist_to_pursuer, threshold=5):
        """
        根据多源 BFS 距离场 dist_to_pursuer（到最近追捕者的四邻接步数），
        在阈值范围内（<= threshold）选择一个四向相邻步伐，使该距离最大化。
        - env: Environment，提供 is_valid_position
        - dist_to_pursuer: dict[(x,y)] -> int 距离值
        - threshold: 触发避让的最大距离（含）
        返回: (dx, dy)
        """
        if getattr(self, 'captured', False):
            return (0, 0)
        ax, ay = self.position[0], self.position[1]
        d = dist_to_pursuer.get((ax, ay), float('inf'))
        if not (math.isfinite(d) and d <= threshold):
            return (0, 0)

        dirs = [(1, 0), (-1, 0), (0, 1), (0, -1)]
        candidates = []
        best_val = -1
        for dx, dy in dirs:
            nx, ny = ax + dx, ay + dy
            if not env.is_valid_position(nx, ny):
                continue
            val = dist_to_pursuer.get((nx, ny), -1)
            if val > best_val:
                best_val = val
                candidates = [(dx, dy)]
            elif val == best_val:
                candidates.append((dx, dy))

        # 只有当能不变差（>= 当前 d）时才移动，否则保持不动
        if candidates and best_val > d:
            return random.choice(candidates)
        return (0, 0)
