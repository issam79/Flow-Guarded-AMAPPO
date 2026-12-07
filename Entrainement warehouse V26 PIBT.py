import matplotlib.pyplot as plt
import os, glob, copy, time, random, gc, sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from numba import njit
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.ndimage import uniform_filter
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Categorical

try:
    from google.colab import drive, files
    drive.mount('/content/drive')
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

np.random.seed(2026); random.seed(2026); torch.manual_seed(2026)
HAS_CUDA = torch.cuda.is_available()
device = torch.device("cuda" if HAS_CUDA else "cpu")
if HAS_CUDA:
    torch.cuda.manual_seed_all(2026)
    torch.backends.cudnn.benchmark = True
else:
    torch.set_num_threads(max(1, os.cpu_count() or 2))
print(f"[FLOWGUARD-AMAPPO v26 + PIBT] : Execution sur {device}")
class ConfigV26:
    view_size = 9
    in_channels = 6
    internal_dim = 15
    multiscale_dim = 6
    hidden_dim = 128
    action_dim = 5

    dijkstra_congestion_weight = 8.5
    dijkstra_blocked_weight = 4.0
    aisle_backprop_penalty = 14.0
    aisle_occupancy_penalty = 6.5
    highway_narrow_penalty = 25.0
    highway_wide_penalty = 1.5
    altruism_reward_weight = 0.25

    frontier_window_steps = 120
    stage_dispersion_episodes = 4
    stagnation_threshold = 1
    dist_norm_scale = 120.0

    battery_move_cost = 0.020
    battery_wait_cost = 0.005
    battery_task_recharge = 18.0
    battery_low_threshold = 12.0
    network_noise_prob = 0.08

    lr_actor = 3e-4
    lr_critic = 1e-3
    weight_decay = 1e-4
    gamma = 0.98
    gae_lambda = 0.95
    clip_param = 0.2
    dijkstra_refresh_interval = 1               # Refresh à chaque pas sur Small (TP max)
    ppo_epochs = 4 if HAS_CUDA else 1           # 1 passe PPO sur CPU (divise par 2 le temps d'update)
    seq_batch_size = 256 if HAS_CUDA else 512   # Batchs plus larges = moins d'itérations CPU


    seq_len = 16
    
    entropy_coef = 0.018
    value_coef = 0.5
    max_grad_norm = 0.5
    eps_start_rl = 0.55
    eps_end_rl = 0.08
    lambda_distill_bc = 1.0
    lambda_distill_rl = 0.55
class UniversalMAPPOActor(nn.Module):
    def __init__(self, cfg: ConfigV26):
        super().__init__()
        self.view_size, self.hidden_dim = cfg.view_size, cfg.hidden_dim
        self.cnn = nn.Sequential(
            nn.Conv2d(cfg.in_channels, 32, kernel_size=3, padding=1), nn.GroupNorm(4, 32), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.GroupNorm(8, 64), nn.ReLU(), nn.Flatten()
        )
        self.fc_input = nn.Linear(64 * cfg.view_size * cfg.view_size + cfg.internal_dim, cfg.hidden_dim)
        self.relu = nn.ReLU()
        self.gru = nn.GRU(cfg.hidden_dim, cfg.hidden_dim, batch_first=True)
        self.action_head = nn.Linear(cfg.hidden_dim, cfg.action_dim)

    def forward(self, local_maps, internal_states, hidden_state, action_masks=None):
        is_seq = (local_maps.dim() == 5)
        B, T = (local_maps.shape[0], local_maps.shape[1]) if is_seq else (local_maps.size(0), 1)
        maps_flat = local_maps.reshape(B * T, *local_maps.shape[-3:])
        int_flat = internal_states.reshape(B * T, -1)
        x_seq = self.relu(self.fc_input(torch.cat((self.cnn(maps_flat), int_flat), dim=-1))).view(B, T, self.hidden_dim)
        if hidden_state.dim() == 2: hidden_state = hidden_state.unsqueeze(0)
        gru_out, next_hidden = self.gru(x_seq, hidden_state)
        logits = self.action_head(gru_out)
        if not is_seq:
            logits, next_hidden = logits.squeeze(1), next_hidden.squeeze(0)
        if action_masks is not None:
            logits = logits.masked_fill(action_masks == 0, -1e4)
        return logits, next_hidden

class UniversalMAPPOCritic(nn.Module):
    def __init__(self, cfg: ConfigV26):
        super().__init__()
        self.view_size, self.hidden_dim = cfg.view_size, cfg.hidden_dim
        self.cnn = nn.Sequential(
            nn.Conv2d(cfg.in_channels, 32, kernel_size=3, padding=1), nn.GroupNorm(4, 32), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.GroupNorm(8, 64), nn.ReLU(), nn.Flatten()
        )
        self.fc_input = nn.Sequential(
            nn.Linear(64 * cfg.view_size * cfg.view_size + cfg.internal_dim + cfg.multiscale_dim, cfg.hidden_dim), nn.ReLU()
        )
        self.gru = nn.GRU(cfg.hidden_dim, cfg.hidden_dim, batch_first=True)
        self.value_head = nn.Linear(cfg.hidden_dim, 1)

    def forward(self, local_maps, internal_states, multiscale_density, hidden_state):
        is_seq = (local_maps.dim() == 5)
        B, T = (local_maps.shape[0], local_maps.shape[1]) if is_seq else (local_maps.size(0), 1)
        x = torch.cat((self.cnn(local_maps.reshape(B * T, *local_maps.shape[-3:])),
                       internal_states.reshape(B * T, -1), multiscale_density.reshape(B * T, -1)), dim=-1)
        x_seq = self.fc_input(x).view(B, T, self.hidden_dim)
        if hidden_state.dim() == 2: hidden_state = hidden_state.unsqueeze(0)
        gru_out, next_hidden = self.gru(x_seq, hidden_state)
        values = self.value_head(gru_out)
        return (values, next_hidden) if is_seq else (values.squeeze(1), next_hidden.squeeze(0))
@njit
def _pibt_step_njit(aid, blocked_by, orig_1d, ranked_actions, neighbors_1d,
                    orig_occ, final_1d, occupied_next, visited):
    visited[aid] = True
    curr_c = orig_1d[aid]
    for k in range(5):
        act = ranked_actions[aid, k]
        next_c = neighbors_1d[curr_c, act]
        if occupied_next[next_c] or (next_c == blocked_by and next_c != curr_c):
            continue
        occ = orig_occ[next_c]
        if occ == -1 or occ == aid or (visited[occ] and final_1d[occ] != next_c):
            final_1d[aid] = next_c
            occupied_next[next_c] = True
            return True
        if not visited[occ]:
            occupied_next[next_c] = True
            if _pibt_step_njit(occ, curr_c, orig_1d, ranked_actions, neighbors_1d,
                               orig_occ, final_1d, occupied_next, visited):
                final_1d[aid] = next_c
                return True
            occupied_next[next_c] = False
    if not occupied_next[curr_c]:
        final_1d[aid] = curr_c
        occupied_next[curr_c] = True
    return False

@njit
def _numba_pibt_shield_core(orig_1d, ranked_actions, order, neighbors_1d, num_cells):
    N = len(orig_1d)
    orig_occ = np.full(num_cells, -1, dtype=np.int32)
    for idx in range(N):
        orig_occ[orig_1d[idx]] = idx
    final_1d = orig_1d.copy()
    occupied_next = np.zeros(num_cells, dtype=np.bool_)
    visited = np.zeros(N, dtype=np.bool_)

    for idx_o in range(N):
        i = order[idx_o]
        if not visited[i]:
            _pibt_step_njit(i, -1, orig_1d, ranked_actions, neighbors_1d,
                            orig_occ, final_1d, occupied_next, visited)

    changed = True
    while changed:
        changed = False
        is_stat = np.zeros(num_cells, dtype=np.bool_)
        for idx in range(N):
            if final_1d[idx] == orig_1d[idx]:
                is_stat[final_1d[idx]] = True
        for idx in range(N):
            c = final_1d[idx]
            if c != orig_1d[idx]:
                occ = orig_occ[c]
                if is_stat[c] or (occ != -1 and final_1d[occ] == orig_1d[idx]):
                    final_1d[idx] = orig_1d[idx]
                    changed = True
        claimed = np.full(num_cells, -1, dtype=np.int32)
        for idx_o in range(N):
            i = order[idx_o]
            c = final_1d[i]
            if c != orig_1d[i]:
                if claimed[c] == -1:
                    claimed[c] = i
                else:
                    final_1d[i] = orig_1d[i]
                    changed = True
    return final_1d, orig_occ
class DynamicMultiAgentRolloutBuffer:
    def __init__(self, num_steps, cfg: ConfigV26):
        self.num_steps, self.cfg, self.ptr, self.active_agents, self.local_maps = num_steps, cfg, 0, 0, None

    def resize_buffers(self, num_agents):
        self.release_memory()
        self.active_agents = num_agents
        V, C, I, M, A, H = self.cfg.view_size, self.cfg.in_channels, self.cfg.internal_dim, self.cfg.multiscale_dim, self.cfg.action_dim, self.cfg.hidden_dim
        self.local_maps = np.zeros((self.num_steps, num_agents, C, V, V), dtype=np.float16)
        self.internal_states = np.zeros((self.num_steps, num_agents, I), dtype=np.float32)
        self.multiscale_densities = np.zeros((self.num_steps, num_agents, M), dtype=np.float32)
        self.action_masks = np.zeros((self.num_steps, num_agents, A), dtype=np.float32)
        self.actions = np.zeros((self.num_steps, num_agents), dtype=np.int64)
        self.expert_actions = np.zeros((self.num_steps, num_agents), dtype=np.int64)
        self.is_policy_action = np.zeros((self.num_steps, num_agents), dtype=np.float32)
        self.rewards = np.zeros((self.num_steps, num_agents), dtype=np.float32)
        self.values = np.zeros((self.num_steps + 1, num_agents), dtype=np.float32)
        self.log_probs = np.zeros((self.num_steps, num_agents), dtype=np.float32)
        self.actor_hidden_states = np.zeros((self.num_steps + 1, num_agents, H), dtype=np.float32)
        self.critic_hidden_states = np.zeros((self.num_steps + 1, num_agents, H), dtype=np.float32)

    def insert(self, local_maps, internal_states, multiscale_densities, action_masks,
               actions, expert_actions, is_policy_action, rewards, values, log_probs, actor_h, critic_h):
        if self.ptr < self.num_steps:
            self.local_maps[self.ptr] = local_maps.astype(np.float16)
            self.internal_states[self.ptr] = internal_states
            self.multiscale_densities[self.ptr] = multiscale_densities
            self.action_masks[self.ptr] = action_masks
            self.actions[self.ptr] = actions
            self.expert_actions[self.ptr] = expert_actions
            self.is_policy_action[self.ptr] = is_policy_action
            self.rewards[self.ptr] = rewards
            self.values[self.ptr] = values.flatten()
            self.log_probs[self.ptr] = log_probs
            self.actor_hidden_states[self.ptr] = actor_h
            self.critic_hidden_states[self.ptr] = critic_h
            self.ptr += 1

    def clear(self):
        self.ptr = 0
        if self.local_maps is not None:
            self.values.fill(0.0); self.rewards.fill(0.0)

    def release_memory(self):
        self.local_maps, self.ptr, self.active_agents = None, 0, 0
        gc.collect()
class FlowGuardMultiMapWorld:
    def __init__(self, num_agents=250, cfg: ConfigV26 = None, map_configs=None, agents_dir="/content/sample_data"):
        self.cfg = cfg or ConfigV26()
        self.agents_dir, self.current_num_agents = agents_dir, num_agents
        self.view_size, self.radius = self.cfg.view_size, self.cfg.view_size // 2
        self.moves_dy = np.array((-1, 1, 0, 0, 0), dtype=np.int32)
        self.moves_dx = np.array((0, 0, -1, 1, 0), dtype=np.int32)
        self.opposite_action = np.array((1, 0, 3, 2, 4), dtype=np.int32)

        if map_configs is None:
            map_configs = ({"name": "sortation", "map": "/content/sample_data/sortation_small.map",
                            "tasks": "/content/sample_data/sortation_small.tasks",
                            "agents": "/content/sample_data/sortation_small.agents"},)

        self.map_bank = {}
        for m_cfg in map_configs:
            self._register_map(m_cfg["name"], m_cfg["map"], m_cfg["tasks"], m_cfg.get("agents"))
        self.active_map_name = next(iter(self.map_bank.keys()))
        self._activate_map(self.active_map_name)
        self.reset()

    def _register_map(self, name, map_file, tasks_file, agents_file=None):
        h, w, grid = self._load_map_file(map_file)
        num_cells = h * w
        valid_slots = list(zip(*np.where(grid == 0)))
        total_free = max(1, len(valid_slots))

        neighbors_1d = np.zeros((num_cells, 5), dtype=np.int32)
        static_valid_1d = np.zeros((num_cells, 5), dtype=np.float32)
        ys, xs = np.divmod(np.arange(num_cells, dtype=np.int32), w)
        is_free = (grid[ys, xs] == 0)

        for a in range(5):
            ny, nx = ys + self.moves_dy[a], xs + self.moves_dx[a]
            in_b = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
            ny_c, nx_c = np.clip(ny, 0, h - 1), np.clip(nx, 0, w - 1)
            val = is_free & in_b & (grid[ny_c, nx_c] == 0)
            neighbors_1d[:, a] = np.where(val, ny_c * w + nx_c, ys * w + xs)
            static_valid_1d[:, a] = val.astype(np.float32)
        static_valid_1d[:, 4] = 1.0

        narrow_aisle_1d = np.zeros(num_cells, dtype=np.float32)
        for idx in range(num_cells):
            if is_free[idx] and ((static_valid_1d[idx, 0] == 0 and static_valid_1d[idx, 1] == 0) or
                                 (static_valid_1d[idx, 2] == 0 and static_valid_1d[idx, 3] == 0)):
                narrow_aisle_1d[idx] = 1.0

        self.neighbors_1d, self.static_valid_1d = neighbors_1d, static_valid_1d
        grid_patches = sliding_window_view(np.pad(grid.astype(np.float32), self.radius, constant_values=1.0), (self.view_size, self.view_size))
        dir_flow, scalar_flow, against_hw = self._build_topological_flow(h, w, grid)
        flow_patches = sliding_window_view(np.pad(scalar_flow, self.radius, constant_values=0.0), (self.view_size, self.view_size))
        tasks = self._load_tasks_file(tasks_file, h, w, grid)
        presets = self._discover_agents_files(self.agents_dir, name, h, w, grid, explicit_file=agents_file)

        self.map_bank[name] = {
            "height": h, "width": w, "grid_map": grid, "num_cells": num_cells,
            "valid_slots": valid_slots, "total_free_cells": total_free,
            "neighbors_1d": neighbors_1d, "static_valid_mask_1d": static_valid_1d,
            "narrow_aisle_1d": narrow_aisle_1d, "grid_patches": grid_patches,
            "dir_flow_bonus_1d": dir_flow.reshape(num_cells, 5),
            "against_highway_1d": against_hw, "flow_patches": flow_patches,
            "master_tasks": tasks, "agents_presets": presets, "raw_dist": {}, "padded_dist": {}
        }

    def _activate_map(self, name):
        self.active_map_name = name
        m = self.map_bank[name]
        self.height, self.width, self.grid_map = m["height"], m["width"], m["grid_map"]
        self.num_cells, self.valid_slots, self.total_free_cells = m["num_cells"], m["valid_slots"], m["total_free_cells"]
        self.neighbors_1d, self.static_valid_mask_1d = m["neighbors_1d"], m["static_valid_mask_1d"]
        self.narrow_aisle_1d, self.grid_patches = m["narrow_aisle_1d"], m["grid_patches"]
        self.dir_flow_bonus_1d, self.against_highway_1d = m["dir_flow_bonus_1d"], m["against_highway_1d"]
        self.flow_patches, self.master_tasks_list = m["flow_patches"], m["master_tasks"]
        self.league_agents_presets = m["agents_presets"]
        self.raw_distance_matrices, self.padded_distance_matrices = m["raw_dist"], m["padded_dist"]
        self.congestion_cost_map = np.zeros((self.height, self.width), dtype=np.float32)
        self.prev_congestion_map = np.zeros((self.height, self.width), dtype=np.float32)
    def _build_topological_flow(self, h, w, grid):
        num_cells = h * w
        dir_bonus = np.zeros((h, w, 5), dtype=np.float32)
        scalar_flow = np.zeros((h, w), dtype=np.float32)
        against_hw = np.zeros((num_cells, 4), dtype=np.float32)
        col_parity, v_cnt = np.zeros(w, dtype=np.int32), 0
        for x in range(w):
            if np.any(grid[4:-4, x] == 0):
                if np.sum(grid[4:-4, x] == 1) == 0:
                    v_cnt += 1; col_parity[x] = 1 if (v_cnt % 2 == 0) else -1
                else: col_parity[x] = 1 if (x % 2 == 0) else -1
        row_parity, h_cnt = np.zeros(h, dtype=np.int32), 0
        for y in range(h):
            if np.any(grid[y, 4:-4] == 0):
                if np.sum(grid[y, 4:-4] == 1) == 0:
                    h_cnt += 1; row_parity[y] = 1 if (h_cnt % 2 == 0) else -1
                else: row_parity[y] = 1 if (y % 2 == 0) else -1

        for y in range(h):
            for x in range(w):
                if grid[y, x] == 0:
                    cid = y * w + x
                    vp, hp = col_parity[x], row_parity[y]
                    dir_bonus[y, x, 1], dir_bonus[y, x, 0] = 0.85 * vp, -0.85 * vp
                    dir_bonus[y, x, 3], dir_bonus[y, x, 2] = 0.85 * hp, -0.85 * hp
                    against_hw[cid, 0 if vp == 1 else 1] = 1.0
                    against_hw[cid, 2 if hp == 1 else 3] = 1.0
                    scalar_flow[y, x] = 0.25 * (vp + hp)
                    up_f, dn_f = (y > 0 and grid[y - 1, x] == 0), (y < h - 1 and grid[y + 1, x] == 0)
                    lt_f, rt_f = (x > 0 and grid[y, x - 1] == 0), (x < w - 1 and grid[y, x + 1] == 0)
                    if (not up_f) and (not dn_f) and lt_f and rt_f:
                        if ((x > 1 and grid[y - 1, x - 1] == 1 and grid[y + 1, x - 1] == 1) or
                            (x < w - 2 and grid[y - 1, x + 1] == 1 and grid[y + 1, x + 1] == 1)):
                            fa = 2 if hp == 1 else 3
                            self.static_valid_1d[cid, fa] = 0.0; self.neighbors_1d[cid, fa] = cid
                    elif (not lt_f) and (not rt_f) and up_f and dn_f:
                        if ((y > 1 and grid[y - 1, x - 1] == 1 and grid[y - 1, x + 1] == 1) or
                            (y < h - 2 and grid[y + 1, x - 1] == 1 and grid[y + 1, x + 1] == 1)):
                            fa = 0 if vp == 1 else 1
                            self.static_valid_1d[cid, fa] = 0.0; self.neighbors_1d[cid, fa] = cid
        return dir_bonus, scalar_flow, against_hw

    def _load_map_file(self, map_file):
        with open(map_file, 'r') as f:
            lines = [l.strip() for l in f.readlines() if l.strip()]
        h, w, start = 33, 57, 0
        for idx, l in enumerate(lines):
            if l.startswith("height"):
                h = int(l.split()[1])
            elif l.startswith("width"):
                w = int(l.split()[1])
            elif l.startswith("map"):
                start = idx + 1
                break
        grid = np.zeros((h, w), dtype=np.int8)
        for y, l in enumerate(lines[start:start + h]):
            for x, ch in enumerate(l[:w]):
                grid[y, x] = 0 if ch in ('.', 'E', 'S') else 1
        return h, w, grid

    def _load_tasks_file(self, tasks_file, h, w, grid):
        tasks = []
        with open(tasks_file, 'r') as f:
            raw = [l.strip() for l in f.readlines() if l.strip() and not l.startswith('#')]
        if raw:
            fp = raw.pop(0).split()
            if len(fp) == 1 and int(fp[0]) != len(raw):
                raw.insert(0, fp[0])
        for l in raw:
            p = l.split()
            if len(p) == 1:
                y, x = divmod(int(p[0]), w)
            elif len(p) >= 2:
                a, b = int(p[0]), int(p[1])
                y, x = (b, a) if (a >= h or b >= w) else (a, b)
            else:
                continue
            if 0 <= y < h and 0 <= x < w and grid[y, x] == 0:
                tasks.append((y, x))
        return tasks

    def _discover_agents_files(self, agents_dir, map_prefix, h, w, grid, explicit_file=None):
        presets, files_found = {}, []
        if explicit_file and os.path.exists(explicit_file):
            files_found.append(explicit_file)
        files_found.extend(sorted(glob.glob(os.path.join(agents_dir, f"*{map_prefix}*.agents"))))
        for fp in files_found:
            try:
                with open(fp, "r") as f:
                    raw = [l.strip() for l in f.readlines() if l.strip() and not l.startswith("#")]
                if not raw:
                    continue
                cnt = int(raw.pop(0).split()[0])
                coords, seen = [], set()
                for l in raw[:cnt]:
                    p = l.split()
                    if len(p) == 1:
                        y, x = divmod(int(p[0]), w)
                    else:
                        a, b = int(p[0]), int(p[1])
                        y, x = (b, a) if (a >= h or b >= w) else (a, b)
                    if 0 <= y < h and 0 <= x < w and grid[y, x] == 0 and (y, x) not in seen:
                        seen.add((y, x))
                        coords.append((y, x))
                if len(coords) >= cnt:
                    presets[cnt] = coords
            except Exception:
                pass
        return presets

    def _update_distance_caches(self, force_recompute=False):
        if (not force_recompute and (self.current_step_idx % self.cfg.dijkstra_refresh_interval != 0) and len(self.raw_distance_matrices) > 0):
            missing = [(ty, tx) for ty, tx in set(zip(self.targets_y.tolist(), self.targets_x.tolist())) if (ty, tx) not in self.raw_distance_matrices]
            if not missing: return

        cong_1d = self.congestion_cost_map.reshape(-1)
        blocked_grid = np.zeros((self.height, self.width), dtype=np.float32)
        occ_grid = np.zeros((self.height, self.width), dtype=np.float32)
        if self.agents_y is not None:
            occ_grid[self.agents_y, self.agents_x] = 1.0
            if self.steps_blocked is not None:
                blocked_grid[self.agents_y[self.steps_blocked > 0], self.agents_x[self.steps_blocked > 0]] = 1.0

        occ_ratio = float(len(self.agents_y)) / float(self.total_free_cells) if self.agents_y is not None else 0.0
        density_factor = max(0.0, (occ_ratio - 0.25) / 0.20)
        blocked_1d = blocked_grid.reshape(-1)
        aisle_occ_penalty = occ_grid.reshape(-1) * self.narrow_aisle_1d * self.cfg.aisle_occupancy_penalty
        aisle_jam_1d = blocked_1d * self.narrow_aisle_1d * self.cfg.aisle_backprop_penalty * density_factor
        cell_entry_cost = (1.0 + self.cfg.dijkstra_congestion_weight * cong_1d + self.cfg.dijkstra_blocked_weight * blocked_1d + aisle_jam_1d + aisle_occ_penalty)

        rows, cols, weights = [], [], []
        for a in range(4):
            u_nodes = np.flatnonzero(self.static_valid_mask_1d[:, a] > 0.5)
            v_nodes = self.neighbors_1d[u_nodes, a]
            in_narrow = np.maximum(self.narrow_aisle_1d[u_nodes], self.narrow_aisle_1d[v_nodes])
            arc_w = cell_entry_cost[v_nodes] + self.against_highway_1d[u_nodes, a] * np.where(in_narrow > 0.5, self.cfg.highway_narrow_penalty, self.cfg.highway_wide_penalty)
            rows.append(v_nodes); cols.append(u_nodes); weights.append(arc_w)

        rev_graph = csr_matrix((np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))), shape=(self.num_cells, self.num_cells))
        unique_targets = list(set(zip(self.targets_y.tolist(), self.targets_x.tolist())))
        target_1d = [ty * self.width + tx for ty, tx in unique_targets]
        n_workers = min(8, os.cpu_count() or 2)
        if len(target_1d) > 16 and n_workers > 1:
            chunks = [c.tolist() for c in np.array_split(target_1d, n_workers) if len(c) > 0]
            with ThreadPoolExecutor(max_workers=len(chunks)) as ex:
                res_list = list(ex.map(lambda idx_c: dijkstra(csgraph=rev_graph, directed=True, indices=idx_c), chunks))
            dist_all = np.vstack([r[None, :] if r.ndim == 1 else r for r in res_list])
        else:
            dist_all = dijkstra(csgraph=rev_graph, directed=True, indices=target_1d)
            if dist_all.ndim == 1: dist_all = dist_all[None, :]

        for idx_t, (ty, tx) in enumerate(unique_targets):
            d_map = np.nan_to_num(dist_all[idx_t], posinf=9999.0).reshape(self.height, self.width).astype(np.float32)
            self.raw_distance_matrices[(ty, tx)] = d_map
            self.padded_distance_matrices[(ty, tx)] = sliding_window_view(np.pad(d_map, self.radius, constant_values=9999.0), (self.view_size, self.view_size))
    def _pop_next_league_task(self, current_pos=None):
        if not self.task_queue: self.task_queue.extend(self.master_tasks_list)
        nxt = self.task_queue.popleft(); self.task_queue.append(nxt)
        if current_pos is not None and nxt == current_pos and len(self.task_queue) > 1:
            nxt = self.task_queue.popleft(); self.task_queue.append(nxt)
        return nxt

    def set_population_and_map(self, num_agents, map_name=None):
        self.current_num_agents = num_agents
        if map_name in self.map_bank and map_name != self.active_map_name: self._activate_map(map_name)

    def clean_distance_caches(self, max_entries=3000):
        if len(self.raw_distance_matrices) > max_entries:
            active_t = set(zip(self.targets_y.tolist(), self.targets_x.tolist()))
            rem = [k for k in self.raw_distance_matrices.keys() if k not in active_t]
            for k in rem[:len(rem) // 2]:
                del self.raw_distance_matrices[k]; del self.padded_distance_matrices[k]
            gc.collect()

    def update_dynamic_traffic_costs(self):
        traffic = np.zeros((self.height, self.width), dtype=np.float32)
        np.add.at(traffic, (self.agents_y, self.agents_x), 1.0)
        smoothed = uniform_filter(traffic, size=3, mode='constant', cval=0.0)
        self.congestion_cost_map = np.clip(0.3 * self.prev_congestion_map + 0.7 * smoothed, 0.0, 5.0)
        self.prev_congestion_map = self.congestion_cost_map

    def reset(self, epsilon_expert=0.4, is_dispersion_phase=False, apply_network_noise=False):
        num_agents = min(self.current_num_agents, len(self.valid_slots))
        slots_a = self.league_agents_presets[num_agents][:num_agents] if num_agents in self.league_agents_presets else random.sample(self.valid_slots, num_agents)
        arr_a = np.array(slots_a, dtype=np.int32)
        self.agents_y, self.agents_x = arr_a[:, 0].copy(), arr_a[:, 1].copy()
        self.task_queue = deque(self.master_tasks_list)
        arr_t = np.array([self._pop_next_league_task((int(self.agents_y[i]), int(self.agents_x[i]))) for i in range(num_agents)], dtype=np.int32)
        self.targets_y, self.targets_x = arr_t[:, 0].copy(), arr_t[:, 1].copy()
        self.steps_blocked = np.zeros(num_agents, dtype=np.int32)
        self.last_actions = np.full(num_agents, 4, dtype=np.int32)
        self.batteries = np.random.uniform(45.0, 100.0, size=num_agents).astype(np.float32)
        self.actor_hidden_states = np.zeros((num_agents, self.cfg.hidden_dim), dtype=np.float32)
        self.critic_hidden_states = np.zeros((num_agents, self.cfg.hidden_dim), dtype=np.float32)
        self.current_eps_expert, self.current_step_idx = float(epsilon_expert), 0
        self.is_dispersion_phase, self.apply_network_noise = bool(is_dispersion_phase), bool(apply_network_noise)
        self.prev_congestion_map.fill(0.0); self.update_dynamic_traffic_costs(); self._update_distance_caches(force_recompute=True)

    def extract_observations_fully_vectorized(self, agent_bids=None):
        N = len(self.agents_y)
        local_maps = np.zeros((N, self.cfg.in_channels, self.view_size, self.view_size), dtype=np.float32)
        internal_states = np.zeros((N, self.cfg.internal_dim), dtype=np.float32)
        agent_grid = np.zeros((self.height, self.width), dtype=np.float32)
        agent_grid[self.agents_y, self.agents_x] = 1.0

        local_maps[:, 0] = self.grid_patches[self.agents_y, self.agents_x]
        local_maps[:, 1] = sliding_window_view(np.pad(agent_grid, self.radius), (self.view_size, self.view_size))[self.agents_y, self.agents_x]
        local_maps[:, 1, self.radius, self.radius] = 0.0
        local_maps[:, 3] = sliding_window_view(np.pad(self.congestion_cost_map / 5.0, self.radius, constant_values=1.0), (self.view_size, self.view_size))[self.agents_y, self.agents_x]
        local_maps[:, 4] = self.flow_patches[self.agents_y, self.agents_x]

        rel_y, rel_x = self.targets_y - self.agents_y + self.radius, self.targets_x - self.agents_x + self.radius
        v_idx = np.flatnonzero((rel_y >= 0) & (rel_y < self.view_size) & (rel_x >= 0) & (rel_x < self.view_size))
        local_maps[v_idx, 5, rel_y[v_idx], rel_x[v_idx]] = 1.0

        if self.apply_network_noise and self.cfg.network_noise_prob > 0:
            drop_mask = (np.random.rand(N, 1, self.view_size, self.view_size) < self.cfg.network_noise_prob)
            local_maps[:, 1:2] = np.where(drop_mask, 0.0, local_maps[:, 1:2])

        min_dists = np.zeros(N, dtype=np.float32)
        target_pairs = self.targets_y.astype(np.int64) * self.width + self.targets_x.astype(np.int64)
        unique_t, inv_idx = np.unique(target_pairs, return_inverse=True)
        curr_1d = self.agents_y * self.width + self.agents_x
        valid_masks = self.static_valid_mask_1d[curr_1d]
        cand_1d = self.neighbors_1d[curr_1d, :4]
        cand_y, cand_x = np.divmod(cand_1d, self.width)
        neighbor_dists = np.full((N, 4), 9999.0, dtype=np.float32)

        for idx_u, t_id in enumerate(unique_t):
            ty, tx = divmod(int(t_id), self.width)
            d_map, d_patches = self.raw_distance_matrices[(ty, tx)], self.padded_distance_matrices[(ty, tx)]
            m_u = (inv_idx == idx_u)
            ay, ax = self.agents_y[m_u], self.agents_x[m_u]
            curr_d = d_map[ay, ax].astype(np.float32)
            min_dists[m_u] = curr_d
            local_maps[m_u, 2] = np.clip((curr_d[:, None, None] - d_patches[ay, ax]) / max(float(self.radius), 1.0), -1.5, 1.5)
            neighbor_dists[m_u] = d_map[cand_y[m_u], cand_x[m_u]].astype(np.float32)

        d7 = uniform_filter(agent_grid, size=7, mode='constant')[self.agents_y, self.agents_x]
        d15 = uniform_filter(agent_grid, size=15, mode='constant')[self.agents_y, self.agents_x]
        d31 = uniform_filter(agent_grid, size=31, mode='constant')[self.agents_y, self.agents_x]

        if agent_bids is None:
            free_exits = np.sum((valid_masks[:, :4] > 0.5) & (agent_grid[cand_y, cand_x] == 0.0), axis=1).astype(np.float32)
            f_decay = max(0.35, 1.0 - (self.current_step_idx / max(float(self.cfg.frontier_window_steps), 1.0)))
            if self.is_dispersion_phase: f_decay = max(f_decay, 0.90)
            agent_bids = (self.steps_blocked.astype(np.float32) * 100.0 + 40.0 / (min_dists + 1.0) +
                          np.maximum(0.0, (self.cfg.battery_low_threshold - self.batteries) * 2.5) +
                          f_decay * (d7 > 0.12).astype(np.float32) * free_exits * 35.0 -
                          self.congestion_cost_map[self.agents_y, self.agents_x] + np.random.uniform(0.0, 0.5, size=N)).astype(np.float32)

        internal_states[:, 0] = self.batteries / 100.0
        internal_states[:, 1] = np.minimum(self.steps_blocked.astype(np.float32) / 20.0, 1.0)
        internal_states[:, 2] = np.minimum(agent_bids / 1000.0, 1.0)
        internal_states[:, 3] = np.tanh(min_dists / self.cfg.dist_norm_scale)
        internal_states[:, 4:8] = np.where(valid_masks[:, :4] > 0.5, np.clip(min_dists[:, None] - neighbor_dists, -1.0, 1.0), -1.0)
        dy_t, dx_t = (self.targets_y - self.agents_y).astype(np.float32), (self.targets_x - self.agents_x).astype(np.float32)
        norms = np.hypot(dy_t, dx_t) + 1e-6
        internal_states[:, 8], internal_states[:, 9] = dy_t / norms, dx_t / norms
        internal_states[np.arange(N), 10 + self.last_actions] = 1.0

        ms_density = np.stack((d7, d15, d31, (self.steps_blocked > 0).astype(np.float32),
                               self.congestion_cost_map[self.agents_y, self.agents_x] / 5.0, internal_states[:, 3]), axis=-1)
        return (np.nan_to_num(local_maps, nan=0.0), np.nan_to_num(internal_states, nan=0.0),
                min_dists, np.nan_to_num(ms_density, nan=0.0), agent_bids, d7, agent_grid)
    def get_expert_actions_vectorized(self, min_dists, agent_bids, d7, agent_grid):
        N = len(self.agents_y)
        curr_1d = self.agents_y * self.width + self.agents_x
        valid_masks = self.static_valid_mask_1d[curr_1d]
        cand_1d = self.neighbors_1d[curr_1d, :4]
        cand_y, cand_x = np.divmod(cand_1d, self.width)
        is_valid = (valid_masks[:, :4] > 0.5)
        is_empty = is_valid & (agent_grid[cand_y, cand_x] == 0.0)

        occ_ratio = float(N) / float(self.total_free_cells)
        in_dense = ((d7 > max(0.16, occ_ratio * 1.15)) | (self.steps_blocked >= 2)) & (min_dists > 8.0)
        dispersion_pull = np.where(in_dense[:, None] & is_empty, -1.10 if self.is_dispersion_phase else -0.60, 0.0)

        blocked_grid = np.zeros((self.height, self.width), dtype=np.float32)
        blocked_grid[self.agents_y[self.steps_blocked > 0], self.agents_x[self.steps_blocked > 0]] = 1.0
        blocked_penalty = blocked_grid[cand_y, cand_x] * 0.95
        flow_bonus = self.dir_flow_bonus_1d[curr_1d, :4] * (min_dists > 2.0).astype(np.float32)[:, None]

        rev_actions = self.opposite_action[self.last_actions]
        rev_penalty = np.zeros((N, 4), dtype=np.float32)
        has_prev = (self.last_actions < 4)
        in_narrow = (self.narrow_aisle_1d[curr_1d] > 0.5) & (min_dists > 1.0)
        rev_penalty[has_prev, rev_actions[has_prev]] = np.where(in_narrow[has_prev], 8.0, 0.45)

        target_pairs = self.targets_y.astype(np.int64) * self.width + self.targets_x.astype(np.int64)
        unique_t, inv_idx = np.unique(target_pairs, return_inverse=True)
        total_costs = np.full((N, 4), 1e9, dtype=np.float32)
        for idx_u, t_id in enumerate(unique_t):
            ty, tx = divmod(int(t_id), self.width)
            m_u = (inv_idx == idx_u)
            total_costs[m_u] = (self.raw_distance_matrices[(ty, tx)][cand_y[m_u], cand_x[m_u]].astype(np.float32) +
                                dispersion_pull[m_u] + blocked_penalty[m_u] + rev_penalty[m_u] - flow_bonus[m_u])

        total_costs = np.where(is_valid, total_costs + np.random.uniform(-0.05, 0.05, size=(N, 4)), 1e9)
        expert_actions = np.where(min_dists > 0.0, np.argmin(total_costs, axis=1), 4)

        for idx in np.flatnonzero(self.steps_blocked >= 2):
            v_dirs = np.flatnonzero(is_valid[idx])
            if len(v_dirs) > 0:
                is_emp = np.array([1.0 if agent_grid[cand_y[idx, d], cand_x[idx, d]] == 0.0 else 0.0 for d in v_dirs])
                lat_bonus = np.array([1.5 if (self.last_actions[idx] < 4 and (d // 2) != (self.last_actions[idx] // 2)) else 0.0 for d in v_dirs])
                scores = is_emp * 3.0 + lat_bonus + self.dir_flow_bonus_1d[curr_1d[idx], v_dirs] + np.random.uniform(-0.2, 0.2, len(v_dirs))
                expert_actions[idx] = v_dirs[np.argmax(scores)]
        return expert_actions

    def execute_lifecycle_step(self, actor_model, critic_model, buffer, deterministic=False):
        N = len(self.agents_y)
        self.update_dynamic_traffic_costs()
        local_maps, internal_states, min_dists, ms_density, agent_bids, d7, agent_grid = self.extract_observations_fully_vectorized()
        curr_1d = self.agents_y * self.width + self.agents_x
        action_masks = self.static_valid_mask_1d[curr_1d]

        h_act_in, h_crit_in = self.actor_hidden_states.copy(), self.critic_hidden_states.copy()
        with torch.no_grad():
            logits, t_ha = actor_model(torch.from_numpy(local_maps).to(device), torch.from_numpy(internal_states).to(device),
                                     torch.from_numpy(h_act_in).to(device), torch.from_numpy(action_masks).to(device))
            logits = torch.nan_to_num(logits, nan=0.0).masked_fill(torch.from_numpy(action_masks).to(device) == 0, -1e4)
            dist = Categorical(logits=logits)
            sampled = torch.argmax(logits, dim=-1) if deterministic else dist.sample()
            log_probs = dist.log_prob(sampled).cpu().numpy().astype(np.float32)
            ranked = torch.argsort(logits, dim=-1, descending=True).to(torch.int32).cpu().numpy()
            vals, t_hc = critic_model(torch.from_numpy(local_maps).to(device), torch.from_numpy(internal_states).to(device),
                                      torch.from_numpy(ms_density).to(device), torch.from_numpy(h_crit_in).to(device))

        self.actor_hidden_states, self.critic_hidden_states = t_ha.cpu().numpy(), t_hc.cpu().numpy()
        policy_actions = sampled.cpu().numpy()
        expert_actions = self.get_expert_actions_vectorized(min_dists, agent_bids, d7, agent_grid)

        if deterministic or self.current_eps_expert <= 0.0:
            chosen_actions, is_pol = policy_actions, np.ones(N, dtype=np.float32)
        else:
            use_exp = (np.random.rand(N) < self.current_eps_expert)
            chosen_actions = np.where(use_exp, expert_actions, policy_actions)
            is_pol = (~use_exp).astype(np.float32)

        # Injection de l'action choisie en tete de preference PIBT
        pibt_ranked = ranked.copy()
        for idx in range(N):
            ca = int(chosen_actions[idx])
            if pibt_ranked[idx, 0] != ca:
                pos = np.where(pibt_ranked[idx] == ca)[0]
                if len(pos) > 0:
                    p = int(pos[0])
                    pibt_ranked[idx, 1:p + 1] = pibt_ranked[idx, :p]
                    pibt_ranked[idx, 0] = ca


        old_y, old_x = self.agents_y.copy(), self.agents_x.copy()
        des_1d = self.neighbors_1d[curr_1d, chosen_actions].astype(np.int32)
        final_1d, orig_occ = _numba_pibt_shield_core(curr_1d.astype(np.int32), pibt_ranked, np.argsort(-agent_bids).astype(np.int32), self.neighbors_1d, self.num_cells)
        new_y, new_x = np.divmod(final_1d, self.width)
        new_y, new_x = new_y.astype(np.int32), new_x.astype(np.int32)
        step_conf = int(np.sum(final_1d != des_1d))
        step_col = (N - len(np.unique(final_1d))) + sum(1 for i in range(N) if final_1d[i] != curr_1d[i] and orig_occ[final_1d[i]] != -1 and final_1d[orig_occ[final_1d[i]]] == curr_1d[i]) // 2

        real_actions = np.full(N, 4, dtype=np.int64)
        real_actions[new_y - old_y == -1] = 0; real_actions[new_y - old_y == 1] = 1
        real_actions[new_x - old_x == -1] = 2; real_actions[new_x - old_x == 1] = 3
        is_pol[real_actions != chosen_actions] = 0.0

        new_dists = np.zeros(N, dtype=np.float32)
        target_pairs = self.targets_y.astype(np.int64) * self.width + self.targets_x.astype(np.int64)
        unique_t, inv_idx = np.unique(target_pairs, return_inverse=True)
        for idx_u, t_id in enumerate(unique_t):
            ty, tx = divmod(int(t_id), self.width)
            m_u = (inv_idx == idx_u)
            new_dists[m_u] = self.raw_distance_matrices[(ty, tx)][new_y[m_u], new_x[m_u]].astype(np.float32)

        moved_mask = (new_y != old_y) | (new_x != old_x)
        self.batteries = np.maximum(5.0, self.batteries - np.where(moved_mask, self.cfg.battery_move_cost, self.cfg.battery_wait_cost))
        rewards = np.zeros(N, dtype=np.float32)
        rewards[~moved_mask] = -0.12
        rewards[moved_mask & (new_dists < min_dists)] = 0.80
        rewards[moved_mask & (new_dists >= min_dists)] = -0.02
        rewards[moved_mask & (self.steps_blocked >= 2)] += 0.35

        new_1d = new_y * self.width + new_x
        beneficiary = np.full(self.num_cells, -1, dtype=np.int32)
        advancing = moved_mask & (new_dists < min_dists)
        beneficiary[new_1d[advancing]] = np.flatnonzero(advancing)
        yielded_to = beneficiary[curr_1d]
        valid_yield = moved_mask & (yielded_to != -1) & (yielded_to != np.arange(N))
        if np.any(valid_yield):
            higher_prio = agent_bids[yielded_to[valid_yield]] > agent_bids[valid_yield]
            rewards[np.flatnonzero(valid_yield)[higher_prio]] += self.cfg.altruism_reward_weight

        is_rev = moved_mask & (self.last_actions < 4) & (real_actions == self.opposite_action[self.last_actions])
        rewards[is_rev] -= 0.15
        rewards += self.dir_flow_bonus_1d[curr_1d, real_actions] * (min_dists > 2.0).astype(np.float32) * 0.20
        rewards[self.batteries < self.cfg.battery_low_threshold] -= 0.05

        captured = (new_y == self.targets_y) & (new_x == self.targets_x)
        targets_captured = int(np.sum(captured))
        rewards[captured] += 10.0
        self.batteries[captured] = np.minimum(100.0, self.batteries[captured] + self.cfg.battery_task_recharge)
        if targets_captured > 0:
            rewards += (targets_captured * 0.25) / max(N, 1)
            self.actor_hidden_states[captured] = 0.0; self.critic_hidden_states[captured] = 0.0

        self.steps_blocked = np.where(moved_mask, 0, self.steps_blocked + 1)
        self.last_actions = np.where(captured, 4, real_actions.astype(np.int32))
        for idx in np.flatnonzero(captured):
            self.targets_y[idx], self.targets_x[idx] = self._pop_next_league_task((int(new_y[idx]), int(new_x[idx])))

        if buffer is not None:
            buffer.insert(local_maps, internal_states, ms_density, action_masks, chosen_actions,
                          expert_actions, is_pol, rewards, vals.cpu().numpy(), log_probs, h_act_in, h_crit_in)

        self.agents_y, self.agents_x = new_y, new_x
        self.current_step_idx += 1
        self._update_distance_caches()
        return int(np.sum(~moved_mask)), targets_captured, int(np.sum(moved_mask)), step_conf, 0, step_col
def train_mappo_epoch(actor, critic, opt_a, opt_c, buffer, lambda_distill=0.55, cfg: ConfigV26 = None):
    cfg = cfg or ConfigV26()
    torch.set_grad_enabled(True)
    actor.train()
    critic.train()
    num_steps, num_agents, C, V, _ = buffer.local_maps.shape
    I, M, A, H = cfg.internal_dim, cfg.multiscale_dim, cfg.action_dim, cfg.hidden_dim

    advantages = np.zeros_like(buffer.rewards)
    last_gae = np.zeros(num_agents, dtype=np.float32)
    for t in reversed(range(num_steps)):
        delta = buffer.rewards[t] + cfg.gamma * buffer.values[t + 1] - buffer.values[t]
        last_gae = delta + cfg.gamma * cfg.gae_lambda * last_gae
        advantages[t] = last_gae
    returns = advantages + buffer.values[:-1]

    pol_sum = np.sum(buffer.is_policy_action)
    if pol_sum > 1.0:
        adv_mean = np.sum(advantages * buffer.is_policy_action) / pol_sum
        adv_var = np.sum(((advantages - adv_mean) ** 2) * buffer.is_policy_action) / pol_sum
        advantages = (advantages - adv_mean) / (np.sqrt(adv_var) + 1e-8)
    else:
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    seq_len = cfg.seq_len
    n_chunks = num_steps // seq_len
    u_steps = n_chunks * seq_len

    def reshape_seq(arr, tail_shape):
        return arr[:u_steps].reshape(n_chunks, seq_len, num_agents, *tail_shape).transpose(
            0, 2, 1, *range(3, 3 + len(tail_shape))
        ).reshape(-1, seq_len, *tail_shape)

    lm_s = reshape_seq(buffer.local_maps, (C, V, V))
    int_s = reshape_seq(buffer.internal_states, (I,))
    ms_s = reshape_seq(buffer.multiscale_densities, (M,))
    mask_s = reshape_seq(buffer.action_masks, (A,))
    act_s = reshape_seq(buffer.actions, ())
    exp_s = reshape_seq(buffer.expert_actions, ())
    pol_s = reshape_seq(buffer.is_policy_action, ())
    lp_s = reshape_seq(buffer.log_probs, ())
    ret_s = reshape_seq(returns, ())[:, :, None]
    adv_s = reshape_seq(advantages, ())
    ha0 = buffer.actor_hidden_states[0:u_steps:seq_len].reshape(-1, H)
    hc0 = buffer.critic_hidden_states[0:u_steps:seq_len].reshape(-1, H)
    tot_seqs = len(lm_s)
    tot_ppo, tot_dist, tot_val, steps = 0.0, 0.0, 0.0, 0

    for _ in range(cfg.ppo_epochs):
        perm = torch.randperm(tot_seqs)
        for s in range(0, tot_seqs, cfg.seq_batch_size):
            idx = perm[s:s + cfg.seq_batch_size]
            t_lm = torch.tensor(lm_s[idx], dtype=torch.float32, device=device)
            t_int = torch.tensor(int_s[idx], dtype=torch.float32, device=device)
            t_ms = torch.tensor(ms_s[idx], dtype=torch.float32, device=device)
            t_masks = torch.tensor(mask_s[idx], dtype=torch.float32, device=device)
            t_act = torch.tensor(act_s[idx], dtype=torch.long, device=device)
            t_exp = torch.tensor(exp_s[idx], dtype=torch.long, device=device)
            t_pol = torch.tensor(pol_s[idx], dtype=torch.float32, device=device)
            t_lp = torch.tensor(lp_s[idx], dtype=torch.float32, device=device)
            t_ret = torch.tensor(ret_s[idx], dtype=torch.float32, device=device)
            t_adv = torch.tensor(adv_s[idx], dtype=torch.float32, device=device)
            t_ha0 = torch.tensor(ha0[idx], dtype=torch.float32, device=device)
            t_hc0 = torch.tensor(hc0[idx], dtype=torch.float32, device=device)

            logits, _ = actor(t_lm, t_int, t_ha0, t_masks)
            dist = Categorical(logits=logits)
            new_lp = dist.log_prob(t_act)
            ent = dist.entropy()

            pol_cnt = torch.sum(t_pol)
            if pol_cnt > 0:
                ratios = torch.exp(torch.clamp(new_lp - t_lp, -10.0, 10.0))
                surr1 = ratios * t_adv
                surr2 = torch.clamp(ratios, 1.0 - cfg.clip_param, 1.0 + cfg.clip_param) * t_adv
                ppo_loss = torch.sum(-torch.min(surr1, surr2) * t_pol) / pol_cnt
            else:
                ppo_loss = torch.tensor(0.0, device=device)

            act_exp_mask = (t_exp < 4).float().reshape(-1)
            if torch.sum(act_exp_mask) > 0:
                raw_ce = F.cross_entropy(logits.reshape(-1, A), t_exp.reshape(-1), reduction='none')
                distill_loss = torch.sum(raw_ce * act_exp_mask) / torch.sum(act_exp_mask)
            else:
                distill_loss = torch.tensor(0.0, device=device)

            actor_loss = (0.5 * ppo_loss) + (lambda_distill * distill_loss) - (cfg.entropy_coef * ent.mean())
            vals, _ = critic(t_lm, t_int, t_ms, t_hc0)
            val_loss = F.mse_loss(vals, t_ret)

            opt_a.zero_grad()
            actor_loss.backward()
            nn.utils.clip_grad_norm_(actor.parameters(), cfg.max_grad_norm)
            opt_a.step()

            opt_c.zero_grad()
            val_loss.backward()
            nn.utils.clip_grad_norm_(critic.parameters(), cfg.max_grad_norm)
            opt_c.step()

            tot_ppo += ppo_loss.item()
            tot_dist += distill_loss.item()
            tot_val += val_loss.item()
            steps += 1

    d = max(steps, 1)
    return tot_ppo / d, tot_dist / d, tot_val / d
if __name__ == "__main__":
    cfg = ConfigV26()
    SAVE_DIR = "/content/drive/MyDrive" if os.path.exists("/content/drive/MyDrive") else "/content"
    world = FlowGuardMultiMapWorld(num_agents=250, cfg=cfg)
    map_names = list(world.map_bank.keys())

    actor = UniversalMAPPOActor(cfg).to(device)
    critic = UniversalMAPPOCritic(cfg).to(device)
    opt_a = optim.AdamW(actor.parameters(), lr=cfg.lr_actor, weight_decay=cfg.weight_decay)
    opt_c = optim.AdamW(critic.parameters(), lr=cfg.lr_critic, weight_decay=cfg.weight_decay)

    curriculum = (
        {"agents": 150, "episodes": 4, "steps": 350},
        {"agents": 250, "episodes": 4, "steps": 350},
        {"agents": 350, "episodes": 6, "steps": 450},
        {"agents": 450, "episodes": 6, "steps": 500},
        {"agents": 500, "episodes": 6, "steps": 500},
        {"agents": 600, "episodes": 8, "steps": 500},
    )

    eps_exp = cfg.eps_start_rl
    lam_dist = cfg.lambda_distill_rl
    best_scores_by_key = {}
    best_ckpt = None
    buffer = DynamicMultiAgentRolloutBuffer(num_steps=500, cfg=cfg)
    global_ep = 1
    best_model_path = os.path.join(SAVE_DIR, "best_actor_sortation_v26.pth")
    final_model_path = os.path.join(SAVE_DIR, "actor_sortation_v26.pth")

    print("Demarrage entrainement FLOWGUARD-AMAPPO v26 (PIBT + Multi-thread)...", flush=True)

    for st_idx, st in enumerate(curriculum):
        n_ag, n_ep, n_steps = st["agents"], st["episodes"], st["steps"]
        buffer.num_steps = n_steps
        buffer.resize_buffers(n_ag)

        for ep in range(1, n_ep + 1):
            t0 = time.time()
            buffer.clear()

            m_name = map_names[(global_ep - 1) % len(map_names)]
            world.set_population_and_map(n_ag, m_name)
            occ = float(n_ag) / float(world.total_free_cells)

            is_eval = (ep >= n_ep - 1)
            is_bc = (st_idx == 0 and ep <= 2)
            is_disp = (st_idx > 0 and ep <= cfg.stage_dispersion_episodes)
            use_noise = (not is_eval and not is_bc and ep % 2 == 0)

            if is_eval:
                c_eps, c_lam = 0.0, 0.0
            elif is_bc:
                c_eps, c_lam = 1.0, cfg.lambda_distill_bc
            elif occ >= 0.25:
                c_eps = max(0.12, eps_exp * 0.65)
                c_lam = 0.35
            else:
                c_eps, c_lam = eps_exp, lam_dist

            world.reset(epsilon_expert=c_eps, is_dispersion_phase=is_disp, apply_network_noise=use_noise)
            actor.eval()
            critic.eval()

            ep_targets, ep_col = 0, 0
            for step_i in range(1, n_steps + 1):
                _, t_cap, _, _, _, col = world.execute_lifecycle_step(actor, critic, buffer, deterministic=is_eval)
                ep_targets += t_cap
                ep_col += col
                if step_i % 100 == 0 or step_i == 1:
                    print(
                        f"  [Ep {global_ep:02d}] Step {step_i:3d}/{n_steps} | "
                        f"TP:{ep_targets / step_i:5.2f} | Temps:{time.time() - t0:5.1f}s",
                        flush=True
                    )

            tp = ep_targets / float(n_steps)
            key = (n_ag, m_name)
            prev_best = best_scores_by_key.get(key, 0.0)
            backtracked = False

            if is_eval and prev_best > 0.0 and tp < 0.85 * prev_best and best_ckpt is not None:
                actor.load_state_dict(best_ckpt["actor"])
                critic.load_state_dict(best_ckpt["critic"])
                for pg in opt_a.param_groups:
                    pg['lr'] = max(5e-5, pg['lr'] * 0.85)
                backtracked = True
            elif is_eval and tp >= prev_best:
                best_scores_by_key[key] = tp
                best_ckpt = {
                    "actor": {k: v.cpu().clone() for k, v in actor.state_dict().items()},
                    "critic": {k: v.cpu().clone() for k, v in critic.state_dict().items()}
                }
                torch.save(actor.state_dict(), best_model_path)

            ppo_l, dist_l, val_l = 0.0, 0.0, 0.0
            if not is_eval and not backtracked:
                with torch.no_grad():
                    lm_e, int_e, _, ms_e, _, _, _ = world.extract_observations_fully_vectorized()
                    v_e, _ = critic(
                        torch.from_numpy(lm_e).to(device),
                        torch.from_numpy(int_e).to(device),
                        torch.from_numpy(ms_e).to(device),
                        torch.from_numpy(world.critic_hidden_states).to(device)
                    )
                    buffer.values[-1] = v_e.cpu().numpy().flatten()
                ppo_l, dist_l, val_l = train_mappo_epoch(actor, critic, opt_a, opt_c, buffer, c_lam, cfg)

            if not is_eval and not is_bc:
                eps_exp = max(cfg.eps_end_rl, eps_exp * 0.90)
                lam_dist = max(0.25, lam_dist * 0.96)

            world.clean_distance_caches(max_entries=1200)
            gc.collect()
            if HAS_CUDA:
                torch.cuda.empty_cache()

            ms_step = ((time.time() - t0) / n_steps) * 1000.0
            tag = "[BACKTRACK]" if backtracked else ("[EVAL-100%]" if is_eval else ("[BC-INIT]" if is_bc else f"[RL eps={c_eps:.2f}]"))
            print(
                f"Ep {global_ep:02d} {tag} [{m_name.upper():9s}] | Ag:{n_ag:3d} ({occ*100:4.1f}%) | "
                f"TP:{tp:5.2f} obj/st | Col:{ep_col:2d} | PPO:{ppo_l:.3f} | Dist:{dist_l:.3f} | {ms_step:5.1f} ms/st",
                flush=True
            )
            global_ep += 1

    buffer.release_memory()
    torch.save(actor.state_dict(), final_model_path)
    if IN_COLAB:
        files.download(final_model_path)
        if os.path.exists(best_model_path):
            files.download(best_model_path)
    print(f"Entrainement v26 termine : {best_model_path}", flush=True)

