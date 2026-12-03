"""
Distributed Online Rollout for Multivehicle Routing in Unmapped Environments.
DMAR (Decentralised Multiagent Rollout) — extended with:
  • Robot capacity exhaustion (task cost + optional move cost)
  • Dynamic obstacles (exhausted robots block paths)
  • Capacity-aware rollout lookahead (Fix 1 & 2)
  • Base-policy free-agent navigation (Fix 3)
  • Hard collision avoidance in rollout (Fix 4)
  • Detailed per-step event logging
  • IMPROVED VISUALIZATION: Shows clusters BEFORE execution
  • FIX: Non-exhausted agent cells are NOT considered as tasks
"""

import math
import random
import time
from collections import deque, defaultdict
import matplotlib.pyplot as plt
import numpy as np

# =====================================================================
# PART 1 – Model and Preliminaries
# =====================================================================

GRID_SIZE          = 5     # Grid dimension (NxN)
SENSING_RADIUS     = 2     # Sensing & communication radius k
PSI                = 6     # Cluster capacity parameter ψ
MAX_CHILDREN       = 2     # Max children per agent in tree
OBSTACLE_RATIO     = 0.20  # Fraction of cells that are static obstacles
DEFAULT_CAPACITY   = 2     # Starting capacity C for every robot
MOVE_COST_CAPACITY = 0     # Capacity cost per move step (0 = free movement)

CELL_EMPTY    = 0
CELL_OBSTACLE = 1
CELL_TASK     = 2

DIR_OFFSETS = {
    'UP':    (0, -1),
    'DOWN':  (0,  1),
    'LEFT':  (-1, 0),
    'RIGHT': (1,  0),
    'WAIT':  (0,  0),
}

def distance(p1, p2):
    return abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])


# =====================================================================
# PART 2 – Agent Model
# =====================================================================

class DMARAgent:
    def __init__(self, agent_id, initial_pos, capacity=DEFAULT_CAPACITY):
        self.id        = agent_id
        self.position  = initial_pos
        self.capacity  = capacity
        self.exhausted = False

        self.cluster_id = None
        self.parent     = None
        self.children   = []
        self.ldr_flag   = False
        self.msg_flag   = False

        self.local_map = {}
        self.plan      = []

    def get_local_view(self, env, agents=None):
        """
        Sense within radius k.
        Agent cells (non-exhausted, other than self) are skipped — they are
        neither tasks nor obstacles from this agent's perspective.
        """
        view = {}
        for pos in env.get_nodes_in_radius(self.position, SENSING_RADIUS):
            if agents is not None:
                if any(a.position == pos and not a.exhausted and a.id != self.id
                       for a in agents):
                    continue
            if pos in env.obstacles:
                view[pos] = CELL_OBSTACLE
            elif pos in env.tasks:
                view[pos] = CELL_TASK
            else:
                view[pos] = CELL_EMPTY
        return view

    def execute_move(self, move_dir, env, agents=None):
        if self.exhausted:
            return False
        dx, dy  = DIR_OFFSETS[move_dir]
        new_pos = (self.position[0] + dx, self.position[1] + dy)
        if env.is_valid_node(new_pos):
            # Check if new_pos is occupied by an exhausted agent
            if agents is not None:
                if any(a.position == new_pos and a.exhausted for a in agents):
                    return False
            self.position = new_pos
            if MOVE_COST_CAPACITY > 0 and move_dir != 'WAIT':
                self.capacity -= MOVE_COST_CAPACITY
            return True
        return False

    def broadcast_map(self, agents, env):
        for other in agents:
            if other.id == self.id or other.exhausted:
                continue
            if distance(self.position, other.position) <= SENSING_RADIUS:
                other.local_map.update(self.local_map)


# =====================================================================
# PART 3 – Environment Model
# =====================================================================

class GridEnvironment:
    def __init__(self, size):
        self.size      = size
        self.obstacles = set()
        self.tasks     = set()

    def is_valid_node(self, pos):
        x, y = pos
        return 0 <= x < self.size and 0 <= y < self.size and pos not in self.obstacles

    def get_nodes_in_radius(self, center, radius):
        cx, cy = center
        nodes  = []
        for x in range(max(0, cx - radius), min(self.size, cx + radius + 1)):
            for y in range(max(0, cy - radius), min(self.size, cy + radius + 1)):
                if abs(x - cx) + abs(y - cy) <= radius:
                    nodes.append((x, y))
        return nodes

    def remove_task(self, pos):
        if pos in self.tasks:
            self.tasks.remove(pos)
            return True
        return False


# =====================================================================
# PART 4 – Initialisation
# =====================================================================

def initialize_environment(size, obs_ratio, num_tasks, num_agents,
                            capacity=DEFAULT_CAPACITY, seed=42):
    random.seed(seed)
    np.random.seed(seed)

    env        = GridEnvironment(size)
    all_cells  = [(x, y) for x in range(size) for y in range(size)]
    target_obs = int(size * size * obs_ratio)

    attempts = 0
    while len(env.obstacles) < target_obs and attempts < 1000:
        c = random.choice(all_cells)
        if c not in env.obstacles:
            env.obstacles.add(c)
            if not verify_connectivity(env):
                env.obstacles.remove(c)
        attempts += 1

    empty = [c for c in all_cells if c not in env.obstacles]

    # Place agents with minimum distance separation to spread them out
    agent_positions = set()
    agents = []
    for i in range(num_agents):
        available = [c for c in empty
                    if c not in agent_positions
                    and all(distance(c, ap) >= 2 for ap in agent_positions)]
        if not available:
            # Fallback: place without distance constraint
            available = [c for c in empty if c not in agent_positions]
        if not available:
            raise ValueError("Not enough empty cells to place all agents")
        pos = random.choice(available)
        agent_positions.add(pos)
        agents.append(DMARAgent(i + 1, pos, capacity))

    # Place tasks in cells not occupied by agents
    task_pool = [c for c in empty if c not in agent_positions]
    env.tasks = set(random.sample(task_pool, min(num_tasks, len(task_pool))))

    return env, agents


def verify_connectivity(env):
    nodes = [(x, y) for x in range(env.size) for y in range(env.size)
             if (x, y) not in env.obstacles]
    if not nodes:
        return False
    visited = {nodes[0]}
    queue   = deque([nodes[0]])
    while queue:
        cx, cy = queue.popleft()
        for dx, dy in [(-1,0),(1,0),(0,-1),(0,1)]:
            nxt = (cx+dx, cy+dy)
            if (0 <= nxt[0] < env.size and 0 <= nxt[1] < env.size
                    and nxt not in env.obstacles and nxt not in visited):
                visited.add(nxt)
                queue.append(nxt)
    return len(visited) == len(nodes)


# =====================================================================
# PART 5 – Communication Graph
# =====================================================================

def construct_communication_graph(agents):
    adj = defaultdict(list)
    for i, a1 in enumerate(agents):
        if a1.exhausted:
            continue
        for a2 in agents[i+1:]:
            if a2.exhausted:
                continue
            if distance(a1.position, a2.position) <= SENSING_RADIUS:
                adj[a1].append(a2)
                adj[a2].append(a1)
    return adj


# =====================================================================
# PART 6 – SOAC (Self-Organising Agent Clusters)
# =====================================================================

def get_tree_height(node):
    if not node.children:
        return 0
    return 1 + max(get_tree_height(c) for c in node.children)

def get_depth(node):
    d, curr = 0, node.parent
    while curr:
        d   += 1
        curr = curr.parent
    return d

def get_root(node):
    while node.parent:
        node = node.parent
    return node

def re_root_tree(node):
    path = []
    curr = node
    while curr:
        path.append(curr)
        curr = curr.parent
    for i in range(len(path) - 1):
        child, parent = path[i], path[i+1]
        if child in parent.children:
            parent.children.remove(child)
        child.children.append(parent)
        parent.parent = child
    node.parent = None

def update_cluster_id(node, cid):
    node.cluster_id = cid
    for child in node.children:
        update_cluster_id(child, cid)

def run_soac(env, agents):
    # Reset
    for a in agents:
        if a.exhausted:
            continue
        a.cluster_id = None
        a.parent     = None
        a.children   = []
        a.ldr_flag   = False

    # Leader election: agents who can see a task
    for a in agents:
        if a.exhausted:
            continue
        if any(v == CELL_TASK for v in a.get_local_view(env, agents).values()):
            a.ldr_flag = True

    # Suppress lower-id leaders in mutual range
    for a in agents:
        if a.exhausted or not a.ldr_flag:
            continue
        rivals = [x for x in agents
                  if x.id != a.id and not x.exhausted
                  and distance(a.position, x.position) <= SENSING_RADIUS
                  and x.ldr_flag]
        if any(x.id > a.id for x in rivals):
            a.ldr_flag = False

    for a in agents:
        if not a.exhausted and a.ldr_flag:
            a.cluster_id = a.id

    L_psi      = max(1, int(1.5 * (PSI - 2)))
    soac_iters = int(math.ceil(math.log2(PSI)))

    for _ in range(soac_iters):
        # Appending phase
        for a in agents:
            if a.exhausted or a.cluster_id is not None:
                continue
            cands = [x for x in agents
                     if not x.exhausted
                     and distance(a.position, x.position) <= SENSING_RADIUS
                     and x.cluster_id is not None
                     and len(x.children) < MAX_CHILDREN]
            if cands:
                x    = max(cands, key=lambda n: n.id)
                root = get_root(x)
                if max(get_tree_height(root), get_depth(x) + 1) <= L_psi:
                    a.parent = x
                    x.children.append(a)
                    a.cluster_id = x.cluster_id

        # Cluster-join phase
        for a in agents:
            if a.exhausted or a.cluster_id is not None:
                continue
            nb_map = {}
            for x in agents:
                if (not x.exhausted
                        and distance(a.position, x.position) <= SENSING_RADIUS
                        and x.cluster_id is not None):
                    nb_map[x.cluster_id] = x
            keys = list(nb_map.keys())
            if 1 < len(keys) <= MAX_CHILDREN:
                a.cluster_id = a.id
                for cid in keys:
                    xi = nb_map[cid]
                    if len(a.children) < MAX_CHILDREN:
                        re_root_tree(xi)
                        xi.parent = a
                        a.children.append(xi)
                        update_cluster_id(xi, a.id)


def snapshot_clusters(agents):
    clusters = defaultdict(list)
    for a in agents:
        if not a.exhausted and a.cluster_id is not None:
            clusters[a.cluster_id].append(a.id)
    free = [a.id for a in agents if not a.exhausted and a.cluster_id is None]
    parts = []
    for cid in sorted(clusters):
        members = sorted(clusters[cid])
        parts.append(f"Cluster(leader={cid}*, members={members})")
    if free:
        parts.append(f"Free agents={sorted(free)}")
    return " | ".join(parts) if parts else "(no active clusters)"


# =====================================================================
# PART 7 – LMA (Local Map Aggregation)
# =====================================================================

def run_lma(env, agents):
    for a in agents:
        if not a.exhausted:
            a.local_map = a.get_local_view(env, agents)

    leaders = [a for a in agents if not a.exhausted and a.cluster_id == a.id]

    # Downward wave
    for leader in leaders:
        q = deque([leader])
        while q:
            curr = q.popleft()
            for child in curr.children:
                child.local_map.update(curr.local_map)
                q.append(child)

    # Upward wave
    def upward_merge(node):
        for child in node.children:
            upward_merge(child)
            node.local_map.update(child.local_map)

    for leader in leaders:
        upward_merge(leader)

    # Dissolve cluster if no task is reachable by any member
    for leader in leaders:
        tasks_in_map = {p for p, v in leader.local_map.items() if v == CELL_TASK}
        obs_in_map   = {p for p, v in leader.local_map.items() if v == CELL_OBSTACLE}
        map_nodes    = set(leader.local_map.keys())

        if not tasks_in_map:
            dissolve_tree(leader)
            continue

        dist = precompute_distances_to_tasks(tasks_in_map, obs_in_map, map_nodes)

        # Collect all cluster members
        members, stack = [], [leader]
        while stack:
            n = stack.pop()
            members.append(n)
            stack.extend(n.children)

        # Dissolve if no member can reach any task
        if not any(dist.get(m.position) for m in members):
            dissolve_tree(leader)


def dissolve_tree(node):
    node.cluster_id = None
    node.parent     = None
    for child in node.children:
        dissolve_tree(child)
    node.children = []


# =====================================================================
# PART 8 – TMAR (Team-Restricted Multiagent Rollout)
#   Fix 1: capacity-aware cost-to-go simulation
#   Fix 2: exhausted agents become dynamic obstacles in simulation
#   Fix 4: hard collision avoidance (reject duplicate positions)
# =====================================================================

def precompute_distances_to_tasks(tasks, obstacles, map_nodes):
    """BFS from each task outward; dist[pos][task] = shortest path length."""
    dist = {}
    for t in tasks:
        q       = deque([(t, 0)])
        visited = {t}
        while q:
            curr, d = q.popleft()
            dist.setdefault(curr, {})[t] = d
            cx, cy = curr
            for dx, dy in [(-1,0),(1,0),(0,-1),(0,1)]:
                nxt = (cx+dx, cy+dy)
                if nxt in map_nodes and nxt not in obstacles and nxt not in visited:
                    visited.add(nxt)
                    q.append((nxt, d+1))
    return dist


def get_base_policy_step(pos, tasks, obstacles, map_nodes, precomputed_dist):
    if not tasks or pos in tasks:
        return 'WAIT'
    best_t = min(tasks,
                 key=lambda t: precomputed_dist.get(pos, {}).get(t, float('inf')))
    min_d  = precomputed_dist.get(pos, {}).get(best_t, float('inf'))
    if min_d == float('inf'):
        return 'WAIT'
    best_move, best_d = 'WAIT', min_d
    cx, cy = pos
    for move, (dx, dy) in DIR_OFFSETS.items():
        nxt = (cx+dx, cy+dy)
        if nxt in map_nodes and nxt not in obstacles:
            d = precomputed_dist.get(nxt, {}).get(best_t, float('inf'))
            if d < best_d:
                best_d, best_move = d, move
    return best_move


def simulate_base_policy(positions, tasks, obstacles, map_nodes,
                         precomputed_dist, capacities, max_steps=40):
    """
    Fix 1: each agent has its own remaining capacity.
    Fix 2: an agent whose projected capacity hits 0 becomes a dynamic obstacle.
    """
    curr_pos   = list(positions)
    curr_caps  = list(capacities)
    curr_tasks = set(tasks)
    dyn_obs    = set(obstacles)
    total_cost = 0

    for _ in range(max_steps):
        if not curr_tasks:
            break
        # Recompute distances with current dynamic obstacles
        new_dist = precompute_distances_to_tasks(curr_tasks, dyn_obs, map_nodes)

        # Move phase with collision avoidance
        new_positions = list(curr_pos)
        for i in range(len(curr_pos)):
            if curr_caps[i] <= 0:
                continue
            pos    = curr_pos[i]
            move   = get_base_policy_step(pos, curr_tasks, dyn_obs, map_nodes, new_dist)
            dx, dy = DIR_OFFSETS[move]
            if move != 'WAIT':
                nxt = (pos[0]+dx, pos[1]+dy)
                # Check if next position is already occupied by another agent or obstacle
                if nxt not in dyn_obs and nxt not in new_positions[:i]:
                    new_positions[i] = nxt
                    total_cost  += 1
                    if MOVE_COST_CAPACITY > 0:
                        curr_caps[i] -= MOVE_COST_CAPACITY
        curr_pos = new_positions

        # Task consumption
        for i in range(len(curr_pos)):
            if curr_caps[i] > 0 and curr_pos[i] in curr_tasks:
                curr_tasks.remove(curr_pos[i])
                curr_caps[i] -= 1

        # Mark newly exhausted agents as dynamic obstacles (Fix 2)
        for i in range(len(curr_pos)):
            if curr_caps[i] <= 0 and curr_pos[i] not in dyn_obs:
                dyn_obs.add(curr_pos[i])

    total_cost += len(curr_tasks) * 1000
    return total_cost


def run_tmar(agents, base_only=False):
    clusters = defaultdict(list)
    for a in agents:
        if not a.exhausted and a.cluster_id is not None:
            clusters[a.cluster_id].append(a)

    lambda_psi = max(5, int(math.pow(1.5 * (PSI - 2), 2)))

    for cid, members in clusters.items():
        members = sorted(members, key=lambda m: m.id)

        # Find leader (agent whose id == cluster id)
        leader_list = [m for m in members if m.id == cid]
        if not leader_list:
            # Leader exhausted mid-round; skip planning for this cluster
            continue
        leader = leader_list[0]

        map_nodes  = set(leader.local_map.keys())
        obstacles  = {p for p, v in leader.local_map.items() if v == CELL_OBSTACLE}
        tasks      = {p for p, v in leader.local_map.items() if v == CELL_TASK}
        pre_dist   = precompute_distances_to_tasks(tasks, obstacles, map_nodes)

        curr_pos   = [m.position for m in members]
        curr_caps  = [m.capacity  for m in members]   # Fix 1: track capacities
        curr_tasks = set(tasks)

        for m in members:
            m.plan = []

        for _ in range(lambda_psi):
            if not curr_tasks:
                for m in members:
                    m.plan.append('WAIT')
                continue

            base_moves = [get_base_policy_step(p, curr_tasks, obstacles,
                                               map_nodes, pre_dist)
                          for p in curr_pos]

            if base_only:
                joint_moves = base_moves
            else:
                decided_moves = []
                for i in range(len(members)):
                    best_move = 'WAIT'
                    best_cost = float('inf')
                    pos       = curr_pos[i]

                    # Positions already committed this step (Fix 4: hard collision)
                    occupied = set()
                    for j in range(i):
                        dx, dy = DIR_OFFSETS[decided_moves[j]]
                        occupied.add((curr_pos[j][0]+dx, curr_pos[j][1]+dy))

                    for move in ['UP','DOWN','LEFT','RIGHT','WAIT']:
                        dx, dy = DIR_OFFSETS[move]
                        nxt    = (pos[0]+dx, pos[1]+dy)

                        if nxt not in map_nodes or nxt in obstacles:
                            continue
                        if nxt in occupied:          # Fix 4
                            continue

                        # Build joint candidate position list
                        cand = []
                        for j in range(i):
                            ddx, ddy = DIR_OFFSETS[decided_moves[j]]
                            cand.append((curr_pos[j][0]+ddx, curr_pos[j][1]+ddy))
                        cand.append(nxt)
                        for j in range(i+1, len(members)):
                            ddx, ddy = DIR_OFFSETS[base_moves[j]]
                            cand.append((curr_pos[j][0]+ddx, curr_pos[j][1]+ddy))

                        step_cost = sum(1 for mv in decided_moves + [move] + base_moves[i+1:]
                                        if mv != 'WAIT')

                        eval_tasks = set(curr_tasks)
                        for cp in cand:
                            if cp in eval_tasks:
                                eval_tasks.discard(cp)

                        # Fix 1: pass future capacities into simulation
                        future_caps = list(curr_caps)
                        for j, cp in enumerate(cand):
                            if cp in curr_tasks:
                                future_caps[j] -= 1

                        ctg   = simulate_base_policy(cand, eval_tasks, obstacles,
                                                     map_nodes, pre_dist, future_caps)
                        total = step_cost + ctg
                        if total < best_cost:
                            best_cost, best_move = total, move

                    decided_moves.append(best_move)
                joint_moves = decided_moves

            # Commit moves to plans and advance simulation state
            for idx, m in enumerate(members):
                m.plan.append(joint_moves[idx])
                dx, dy         = DIR_OFFSETS[joint_moves[idx]]
                curr_pos[idx]  = (curr_pos[idx][0]+dx, curr_pos[idx][1]+dy)
                if joint_moves[idx] != 'WAIT' and MOVE_COST_CAPACITY > 0:
                    curr_caps[idx] -= MOVE_COST_CAPACITY

            for idx in range(len(members)):
                pos = curr_pos[idx]
                if pos in curr_tasks and curr_caps[idx] > 0:
                    curr_tasks.discard(pos)
                    curr_caps[idx] -= 1

            # Refresh distance map for next planning step
            pre_dist = precompute_distances_to_tasks(curr_tasks, obstacles, map_nodes)


# =====================================================================
# PART 9 – Execution Phase
#   Fix 3: free agents use base policy toward nearest known task
# =====================================================================

def run_execution_phase(env, agents, round_num, global_step_counter):
    """
    Execute planned moves tick-by-tick.
    Returns (moves_executed, updated_global_step_counter).
    Prints: task completions, exhaustions, with step numbers.
    """
    lambda_psi     = max(5, int(math.pow(1.5 * (PSI - 2), 2)))
    moves_executed = 0

    for tick in range(lambda_psi):
        step = global_step_counter + tick + 1

        # --- Movement phase ---
        for a in agents:
            if a.exhausted:
                continue

            if a.cluster_id is not None:
                # Clustered: follow plan
                if tick < len(a.plan):
                    move = a.plan[tick]
                    if a.execute_move(move, env, agents) and move != 'WAIT':
                        moves_executed += 1
            else:
                # Fix 3: Free agent uses base policy toward known tasks
                a.local_map.update(a.get_local_view(env, agents))
                known_tasks = {p for p, v in a.local_map.items()
                               if v == CELL_TASK and p in env.tasks}
                known_obs   = {p for p, v in a.local_map.items() if v == CELL_OBSTACLE}
                known_nodes = set(a.local_map.keys())

                if known_tasks:
                    pre  = precompute_distances_to_tasks(known_tasks, known_obs, known_nodes)
                    move = get_base_policy_step(a.position, known_tasks,
                                                known_obs, known_nodes, pre)
                    # If BFS says WAIT but we know tasks exist → explore instead
                    if move == 'WAIT':
                        valid = [m for m, (dx, dy) in DIR_OFFSETS.items()
                                 if m != 'WAIT'
                                 and env.is_valid_node((a.position[0]+dx, a.position[1]+dy))
                                 and not any(ag.position == (a.position[0]+dx, a.position[1]+dy) and ag.exhausted for ag in agents)]
                        move = random.choice(valid) if valid else 'WAIT'
                else:
                    # No known tasks → random exploration
                    valid = [m for m, (dx, dy) in DIR_OFFSETS.items()
                             if env.is_valid_node((a.position[0]+dx, a.position[1]+dy))
                             and not any(ag.position == (a.position[0]+dx, a.position[1]+dy) and ag.exhausted for ag in agents)]
                    move  = random.choice(valid) if valid else 'WAIT'

                if a.execute_move(move, env, agents) and move != 'WAIT':
                    moves_executed += 1

        # Resolve any collisions: if two active agents are at same position, move one back
        active_agents = [a for a in agents if not a.exhausted]
        positions_map = defaultdict(list)
        for a in active_agents:
            positions_map[a.position].append(a)

        for pos, agents_at_pos in positions_map.items():
            if len(agents_at_pos) > 1:
                # Keep first agent, try to move others back
                for a in agents_at_pos[1:]:
                    # Find valid adjacent cell to move to
                    for move, (dx, dy) in DIR_OFFSETS.items():
                        back_pos = (a.position[0] - dx, a.position[1] - dy)
                        if env.is_valid_node(back_pos) and not any(ag.position == back_pos and ag.id != a.id for ag in agents):
                            a.position = back_pos
                            break

        # --- Task consumption & capacity deduction ---
        for a in agents:
            if a.exhausted:
                continue
            if env.remove_task(a.position):
                a.capacity -= 1
                print(f"  [Step {step:>3}] Robot {a.id} COMPLETED task at "
                      f"{a.position} | remaining capacity: {a.capacity} | "
                      f"tasks left: {len(env.tasks)}")

        # --- Exhaustion check ---
        for a in agents:
            if a.capacity <= 0 and not a.exhausted:
                a.exhausted = True
                env.obstacles.add(a.position)
                a.broadcast_map(agents, env)
                print(f"  [Step {step:>3}] Robot {a.id} EXHAUSTED at {a.position}"
                      f" → cell becomes dynamic obstacle")
                a.cluster_id = None
                a.parent     = None
                a.children   = []

    return moves_executed, global_step_counter + lambda_psi


# =====================================================================
# PART 10 – Solvability Check
# =====================================================================

def is_still_solvable(env, agents):
    """
    Global-knowledge check (simulator side):
    1. Total remaining capacity must be ≥ remaining tasks.
    2. Every task must be reachable from at least one active robot.
    """
    active = [a for a in agents if not a.exhausted]
    if not active:
        return False
    if sum(max(a.capacity, 0) for a in active) < len(env.tasks):
        return False

    # BFS reachability from all active robots combined
    reachable = set()
    for a in active:
        seen, q = {a.position}, deque([a.position])
        while q:
            x, y = q.popleft()
            for dx, dy in [(1,0),(-1,0),(0,1),(0,-1)]:
                n = (x+dx, y+dy)
                if env.is_valid_node(n) and n not in seen:
                    seen.add(n)
                    q.append(n)
        reachable |= seen

    return env.tasks <= reachable


# =====================================================================
# PART 11 – Visualisation
# =====================================================================

def plot_environment(env, agents, round_idx, phase="execution", save_dir="."):
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_facecolor("#ebf1fb")
    ax.set_xticks(np.arange(-0.5, env.size, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, env.size, 1), minor=True)
    ax.grid(which='minor', color='#475569', linestyle='-', linewidth=0.5)

    # Obstacles
    for x, y in env.obstacles:
        ax.add_patch(plt.Rectangle((x-0.5, y-0.5), 1, 1, color='#0f172a', zorder=2))

    # Tasks
    for x, y in env.tasks:
        ax.scatter(x, y, color='#f43f5e', marker='X',
                   s=150, edgecolors='white', linewidths=2, zorder=3)

    # Cluster colour mapping - use cluster ID to determine color (consistent across rounds)
    palette       = ['#3b82f6','#10b981','#a855f7','#f59e0b','#06b6d4','#ec4899']
    cluster_color = {None: '#94a3b8'}
    unique_cids   = list({a.cluster_id for a in agents if a.cluster_id is not None})
    for cid in unique_cids:
        cluster_color[cid] = palette[(cid - 1) % len(palette)]  # Use cluster ID itself for color

    # Tree edges
    for a in agents:
        if a.parent and not a.exhausted:
            px, py = a.parent.position
            ax.plot([a.position[0], px], [a.position[1], py],
                    color='#64748b', linestyle='--', linewidth=1.5, zorder=4, alpha=0.6)

    # Agents
    for a in agents:
        c      = '#ff0000' if a.exhausted else cluster_color.get(a.cluster_id, '#94a3b8')
        marker = 'X' if a.exhausted else 'o'
        ax.scatter(a.position[0], a.position[1], color=c, marker=marker,
                   s=1500, edgecolors='white', linewidths=2.5, zorder=5)

        label = f"{a.id}✗" if a.exhausted else str(a.id)
        ax.text(a.position[0], a.position[1], label,
                color='black', fontsize=19, weight='bold',
                ha='center', va='center', zorder=6)

        cap_text = f"C:{a.capacity}"
        ax.text(a.position[0], a.position[1] + 0.38, cap_text,
                color='black', fontsize=16, weight='bold',
                ha='center', va='center', zorder=6,
                bbox=dict(boxstyle='round,pad=0.25', facecolor=c, alpha=0.75))

    ax.set_xlim(-0.5, env.size - 0.5)
    ax.set_ylim(-0.5, env.size - 0.5)
    ax.invert_yaxis()

    phase_label = "Cluster Formation" if phase == "cluster" else "Post-Execution"
    ax.set_title(f"DMAR — Round {round_idx} ({phase_label})",
                 fontsize=14, weight='bold', pad=20)

    # Manual legend
    legend_elements = []
    for cid in sorted(unique_cids):
        legend_elements.append(
            plt.Line2D([0],[0], marker='o', color='w',
                       markerfacecolor=cluster_color[cid], markersize=10,
                       label=f'Cluster {cid}'))
    legend_elements.append(
        plt.Line2D([0],[0], marker='o', color='w',
                   markerfacecolor='#94a3b8', markersize=10, label='Free Agent'))
    legend_elements.append(
        plt.Line2D([0],[0], marker='X', color='w',
                   markerfacecolor='#ff0000', markersize=10, label='Exhausted'))
    legend_elements.append(
        plt.Line2D([0],[0], marker='X', color='w',
                   markerfacecolor='#f43f5e', markersize=10, label='Task'))
    ax.legend(handles=legend_elements, loc='upper right', fontsize=9)

    plt.tight_layout()
    fname = f"{save_dir}/dmar_round_{round_idx}_{phase}.png"
    plt.savefig(fname, dpi=150, facecolor="#f0f1f4")
    plt.close()
    return fname


# =====================================================================
# PART 12 – Full Simulation Loop
# =====================================================================

def run_simulation(size, obs_ratio, num_tasks, num_agents,
                   capacity=DEFAULT_CAPACITY, base_only=False, seed=42,
                   verbose=False):
    env, agents = initialize_environment(size, obs_ratio, num_tasks,
                                         num_agents, capacity, seed)
    total_steps = 0
    total_moves = 0
    rounds      = 0
    max_rounds  = 200
    round_stats = []
    global_step = 0

    while env.tasks and rounds < max_rounds:
        if not is_still_solvable(env, agents):
            if verbose:
                print("  Remaining tasks unreachable or capacity insufficient — stopping.")
            break

        run_soac(env, agents)
        run_lma(env, agents)
        run_tmar(agents, base_only=base_only)

        if verbose:
            print(f"\n{'='*60}")
            print(f"  ROUND {rounds+1} — {snapshot_clusters(agents)}")
            print(f"{'='*60}")

        moves_in_round, global_step = run_execution_phase(env, agents,
                                                          rounds + 1, global_step)

        if verbose:
            run_soac(env, agents)
            print(f"  → tasks left: {len(env.tasks)} | "
                  f"next clusters: {snapshot_clusters(agents)}")

        num_clusters    = len({a.cluster_id for a in agents if a.cluster_id is not None})
        clustered_count = sum(1 for a in agents if a.cluster_id is not None)
        rounds         += 1
        lambda_psi      = max(5, int(math.pow(1.5 * (PSI - 2), 2)))
        total_steps    += lambda_psi
        total_moves    += moves_in_round

        round_stats.append({
            'round':            rounds,
            'remaining_tasks':  len(env.tasks),
            'active_clusters':  num_clusters,
            'clustered_agents': clustered_count,
            'moves_in_round':   moves_in_round,
        })

    return total_steps, total_moves, rounds, round_stats


# =====================================================================
# PART 13 – Rollout Benchmark
# =====================================================================

def run_rollout_benchmark():
    print("\n--- Starting Rollout Performance Evaluation ---")
    num_runs        = 5
    move_results    = []
    runtime_results = []

    for run_idx in range(num_runs):
        seed = 100 + run_idx
        t0   = time.time()
        _, moves, rounds, _ = run_simulation(
            GRID_SIZE, OBSTACLE_RATIO,
            num_tasks=10, num_agents=6,
            capacity=DEFAULT_CAPACITY,
            base_only=False, seed=seed
        )
        rt = time.time() - t0
        move_results.append(moves)
        runtime_results.append(rt)
        print(f"  Run {run_idx+1} | seed={seed} | moves={moves} | "
              f"rounds={rounds} | runtime={rt:.4f}s")

    avg_m = np.mean(move_results)
    avg_t = np.mean(runtime_results)
    print(f"\n  Average moves   : {avg_m:.2f}")
    print(f"  Average runtime : {avg_t:.4f}s")
    return avg_m, avg_t


# =====================================================================
# Main
# =====================================================================

if __name__ == '__main__':
    print("=" * 65)
    print("    DMAR SIMULATION ENGINE — Capacity Extension")
    print("=" * 65)
    print(f"\nConfig:")
    print(f"  Grid size         : {GRID_SIZE}x{GRID_SIZE}")
    print(f"  Sensing radius    : {SENSING_RADIUS}")
    print(f"  Default capacity  : {DEFAULT_CAPACITY}")
    print(f"  Move cost         : {MOVE_COST_CAPACITY} capacity unit(s) per step")
    print(f"  Obstacle ratio    : {OBSTACLE_RATIO*100:.0f}%")

    # ── Single detailed run ───────────────────────────────────────────
    print("\n" + "─" * 65)
    print("  SINGLE DETAILED RUN (verbose, seed=42)")
    print("─" * 65)

    env, agents = initialize_environment(GRID_SIZE, OBSTACLE_RATIO,
                                         num_tasks=10, num_agents=6, seed=42)
    print(f"\nEnvironment:")
    print(f"  Static obstacles : {len(env.obstacles)}")
    print(f"  Tasks            : {len(env.tasks)} at {sorted(env.tasks)}")
    print(f"  Agents           : {[(a.id, a.position, f'cap={a.capacity}') for a in agents]}")

    # Initial state plot
    plot_environment(env, agents, 0, phase="cluster")

    round_idx   = 0
    global_step = 0
    max_rounds  = 15

    while env.tasks and round_idx < max_rounds:
        if not is_still_solvable(env, agents):
            print("\n  ⚠ Remaining tasks unreachable or capacity insufficient — stopping.")
            break

        run_soac(env, agents)
        run_lma(env, agents)
        run_tmar(agents, base_only=False)

        cluster_str = snapshot_clusters(agents)
        print(f"\n{'='*65}")
        print(f"  ROUND {round_idx+1}  |  tasks remaining: {len(env.tasks)}")
        print(f"  Cluster formation: {cluster_str}")
        print(f"{'='*65}")

        # Plot BEFORE execution (cluster formation)
        plot_environment(env, agents, round_idx + 1, phase="cluster")

        moves, global_step = run_execution_phase(env, agents, round_idx + 1, global_step)

        # Plot AFTER execution
        plot_environment(env, agents, round_idx + 1, phase="execution")

        # Peek at next round's cluster state
        run_soac(env, agents)
        next_cluster = snapshot_clusters(agents)
        active    = sum(1 for a in agents if not a.exhausted)
        exhausted = sum(1 for a in agents if a.exhausted)

        print(f"\n  ── Round {round_idx+1} summary ──────────────────────────────")
        print(f"     Moves this round    : {moves}")
        print(f"     Tasks remaining     : {len(env.tasks)}")
        print(f"     Active robots       : {active}  |  Exhausted: {exhausted}")
        print(f"     Next cluster state  : {next_cluster}")
        print(f"     Robot positions     : "
              f"{[(a.id, a.position, a.capacity) for a in agents if not a.exhausted]}")

        round_idx += 1

    # Final status
    if not env.tasks:
        print(f"\n✓ All tasks completed in {round_idx} round(s) "
              f"({global_step} total steps).")
    else:
        print(f"\n✗ Stopped after {round_idx} round(s) — "
              f"{len(env.tasks)} task(s) remain.")

    print(f"\nPlots saved:")
    print(f"  dmar_round_0_cluster.png   (initial state)")
    print(f"  dmar_round_N_cluster.png   (before each round's execution)")
    print(f"  dmar_round_N_execution.png (after each round's execution)")

    # ── Benchmark ─────────────────────────────────────────────────────
    print("\n" + "─" * 65)
    print("  ROLLOUT BENCHMARK (5 runs)")
    print("─" * 65)
    avg_moves, avg_runtime = run_rollout_benchmark()

    print("\n" + "=" * 65)
    print("  BENCHMARK COMPLETE")
    print(f"  Average movement cost : {avg_moves:.2f} moves")
    print(f"  Average runtime       : {avg_runtime:.4f} seconds")
    print("=" * 65)