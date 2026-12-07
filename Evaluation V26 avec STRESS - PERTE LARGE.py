import os, glob, time, random, gc, tracemalloc
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import matplotlib.pyplot as plt
from numba import njit
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.ndimage import uniform_filter
import torch
import torch.nn as nn

try:
    from google.colab import files, drive
    if not os.path.exists("/content/drive/MyDrive"):
        drive.mount('/content/drive')
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

np.random.seed(2026)
random.seed(2026)
torch.manual_seed(2026)

HAS_CUDA = torch.cuda.is_available()
device = torch.device("cuda" if HAS_CUDA else "cpu")
if HAS_CUDA:
    torch.cuda.manual_seed_all(2026)
    torch.backends.cudnn.benchmark = True
else:
    torch.set_num_threads(max(1, os.cpu_count() or 2))


class LargeEvalv26Config:
    view_size = 9
    in_channels = 6
    internal_dim = 15
    hidden_dim = 128
    action_dim = 5
    dist_norm_scale = 120.0

    dijkstra_congestion_weight = 8.5
    dijkstra_blocked_weight = 4.0
    aisle_backprop_penalty = 14.0
    aisle_occupancy_penalty = 6.5
    highway_narrow_penalty = 25.0
    highway_wide_penalty = 1.5

    dijkstra_refresh_interval = 16 if HAS_CUDA else 40
    dijkstra_fraction_per_step = 0.05  # 5% des cibles par pas (cycle complet en 20 pas)

    max_cached_targets = 25000
    frontier_window_steps = 120
    stagnation_threshold = 1

    battery_move_cost = 0.020
    battery_wait_cost = 0.005
    battery_task_recharge = 18.0
    battery_low_threshold = 12.0
    network_noise_prob = 0.0  # Mettre 0.20 pour tester avec 20% de perte reseau
    stress_all_channels = True

    use_amp_fp16 = HAS_CUDA
    inference_batch_size: int = 4096


class UniversalMAPPOActor(nn.Module):
    def __init__(self, cfg: LargeEvalv26Config):
        super().__init__()
        self.view_size, self.hidden_dim = cfg.view_size, cfg.hidden_dim
        self.cnn = nn.Sequential(
            nn.Conv2d(cfg.in_channels, 32, kernel_size=3, padding=1),
            nn.GroupNorm(4, 32), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.GroupNorm(8, 64), nn.ReLU(),
            nn.Flatten()
        )
        self.fc_input = nn.Linear(64 * cfg.view_size * cfg.view_size + cfg.internal_dim, cfg.hidden_dim)
        self.relu = nn.ReLU()
        self.gru = nn.GRU(cfg.hidden_dim, cfg.hidden_dim, batch_first=True)
        self.action_head = nn.Linear(cfg.hidden_dim, cfg.action_dim)

    def forward(self, local_maps, internal_states, hidden_state, action_masks=None):
        B = local_maps.size(0)
        x = torch.cat((self.cnn(local_maps), internal_states), dim=-1)
        x_seq = self.relu(self.fc_input(x)).view(B, 1, self.hidden_dim)
        if hidden_state.dim() == 2:
            hidden_state = hidden_state.unsqueeze(0)
        gru_out, next_hidden = self.gru(x_seq, hidden_state)
        logits = self.action_head(gru_out).squeeze(1)
        next_hidden = next_hidden.squeeze(0)
        if action_masks is not None:
            logits = logits.masked_fill(action_masks == 0, -1e4)
        return logits, next_hidden


@njit
def _pibt_step_njit(aid, blocked_by, orig_1d, ranked_actions, neighbors_1d,
                    orig_occ, final_1d, occupied_next, visited, msg_count):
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
            msg_count[0] += 1
            occupied_next[next_c] = True
            if _pibt_step_njit(occ, curr_c, orig_1d, ranked_actions, neighbors_1d,
                               orig_occ, final_1d, occupied_next, visited, msg_count):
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
    msg_count = np.zeros(1, dtype=np.int64)

    for idx_o in range(N):
        i = order[idx_o]
        if not visited[i]:
            _pibt_step_njit(i, -1, orig_1d, ranked_actions, neighbors_1d,
                            orig_occ, final_1d, occupied_next, visited, msg_count)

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
    return final_1d, orig_occ, int(msg_count[0])


@njit
def _extract_clean_dist_patches_njit(d_map, ay, ax, radius, inv_radius, out_patches, out_min_dists):
    H, W = d_map.shape
    M = len(ay)
    V = 2 * radius + 1
    for i in range(M):
        y0 = ay[i]
        x0 = ax[i]
        cd = d_map[y0, x0]
        out_min_dists[i] = cd
        for dy in range(V):
            yy = y0 + dy - radius
            for dx in range(V):
                xx = x0 + dx - radius
                if 0 <= yy < H and 0 <= xx < W:
                    val = d_map[yy, xx]
                else:
                    val = 9999.0
                diff = (cd - val) * inv_radius
                if diff > 1.5:
                    diff = 1.5
                elif diff < -1.5:
                    diff = -1.5
                out_patches[i, dy, dx] = diff


class FlowGuardLargev26World:
    def __init__(self, map_file, tasks_file, agents_file=None, agents_dir="/content/sample_data", cfg: LargeEvalv26Config = None):
        self.cfg = cfg or LargeEvalv26Config()
        self.view_size = self.cfg.view_size
        self.radius = self.view_size // 2
        self.moves_dy = np.array((-1, 1, 0, 0, 0), dtype=np.int32)
        self.moves_dx = np.array((0, 0, -1, 1, 0), dtype=np.int32)
        self.opposite_action = np.array((1, 0, 3, 2, 4), dtype=np.int32)

        self.map_file = map_file
        self.map_tag = "sortation" if "sortation" in os.path.basename(map_file).lower() else "warehouse"
        self.height, self.width, self.grid_map = self._load_map(map_file)
        self.num_cells = self.height * self.width
        self.valid_slots = list(zip(*np.where(self.grid_map == 0)))
        self.total_free_cells = max(1, len(self.valid_slots))

        self._build_static_graph()
        p_grid = np.pad(self.grid_map.astype(np.float32), self.radius, mode='constant', constant_values=1.0)
        self.grid_patches = sliding_window_view(p_grid, (self.view_size, self.view_size))
        self._build_topological_flow()

        self.master_tasks = self._load_tasks(tasks_file)
        self.agents_presets = self._discover_agents(agents_dir, self.map_tag, explicit_file=agents_file)
        self.raw_dist = {}
        self.agents_y, self.steps_blocked = None, None

    def _load_map(self, map_file):
        with open(map_file, 'r') as f:
            lines = [l.strip() for l in f.readlines() if l.strip()]
        h, w, start = 140, 500, 0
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

    def _load_tasks(self, tasks_file):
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
                y, x = divmod(int(p[0]), self.width)
            elif len(p) >= 2:
                a, b = int(p[0]), int(p[1])
                y, x = (b, a) if (a >= self.height or b >= self.width) else (a, b)
            else:
                continue
            if 0 <= y < self.height and 0 <= x < self.width and self.grid_map[y, x] == 0:
                tasks.append((y, x))
        return tasks

    def _discover_agents(self, agents_dir, map_tag, explicit_file=None):
        presets, files_found = {}, []
        if explicit_file and os.path.exists(explicit_file):
            files_found.append(explicit_file)
        for fp in sorted(glob.glob(os.path.join(agents_dir, f"*{map_tag}*.agents"))):
            if fp not in files_found:
                files_found.append(fp)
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
                        y, x = divmod(int(p[0]), self.width)
                    else:
                        a, b = int(p[0]), int(p[1])
                        y, x = (b, a) if (a >= self.height or b >= self.width) else (a, b)
                    if 0 <= y < self.height and 0 <= x < self.width and self.grid_map[y, x] == 0 and (y, x) not in seen:
                        seen.add((y, x))
                        coords.append((y, x))
                if len(coords) >= cnt:
                    presets[cnt] = coords
                    print(f"Preset .agents charge : {os.path.basename(fp)} ({len(coords)} positions)", flush=True)
            except Exception:
                pass
        return presets

    def _build_static_graph(self):
        self.base_neighbors_1d = np.zeros((self.num_cells, 5), dtype=np.int32)
        self.base_valid_1d = np.zeros((self.num_cells, 5), dtype=np.float32)
        ys, xs = np.divmod(np.arange(self.num_cells, dtype=np.int32), self.width)
        is_free = (self.grid_map[ys, xs] == 0)
        for a in range(5):
            ny, nx = ys + self.moves_dy[a], xs + self.moves_dx[a]
            in_b = (ny >= 0) & (ny < self.height) & (nx >= 0) & (nx < self.width)
            ny_c, nx_c = np.clip(ny, 0, self.height - 1), np.clip(nx, 0, self.width - 1)
            val = is_free & in_b & (self.grid_map[ny_c, nx_c] == 0)
            self.base_neighbors_1d[:, a] = np.where(val, ny_c * self.width + nx_c, ys * self.width + xs)
            self.base_valid_1d[:, a] = val.astype(np.float32)
        self.base_valid_1d[:, 4] = 1.0
        self.neighbors_1d = self.base_neighbors_1d.copy()
        self.static_valid_1d = self.base_valid_1d.copy()
        self.narrow_aisle_1d = np.zeros(self.num_cells, dtype=np.float32)
        for idx in range(self.num_cells):
            if is_free[idx] and ((self.static_valid_1d[idx, 0] == 0 and self.static_valid_1d[idx, 1] == 0) or
                                 (self.static_valid_1d[idx, 2] == 0 and self.static_valid_1d[idx, 3] == 0)):
                self.narrow_aisle_1d[idx] = 1.0
        self.free_cells_1d = np.flatnonzero(is_free).astype(np.int32)
        self.num_free = len(self.free_cells_1d)
        self.cell_to_free = np.full(self.num_cells, -1, dtype=np.int32)
        self.cell_to_free[self.free_cells_1d] = np.arange(self.num_free, dtype=np.int32)

    def _build_topological_flow(self):
        dir_bonus = np.zeros((self.height, self.width, 5), dtype=np.float32)
        scalar_flow = np.zeros((self.height, self.width), dtype=np.float32)
        self.against_hw_1d = np.zeros((self.num_cells, 4), dtype=np.float32)
        col_p, v_cnt = np.zeros(self.width, dtype=np.int32), 0
        for x in range(self.width):
            if np.any(self.grid_map[4:-4, x] == 0):
                if np.sum(self.grid_map[4:-4, x] == 1) == 0:
                    v_cnt += 1
                    col_p[x] = 1 if (v_cnt % 2 == 0) else -1
                else:
                    col_p[x] = 1 if (x % 2 == 0) else -1
        row_p, h_cnt = np.zeros(self.height, dtype=np.int32), 0
        for y in range(self.height):
            if np.any(self.grid_map[y, 4:-4] == 0):
                if np.sum(self.grid_map[y, 4:-4] == 1) == 0:
                    h_cnt += 1
                    row_p[y] = 1 if (h_cnt % 2 == 0) else -1
                else:
                    row_p[y] = 1 if (y % 2 == 0) else -1

        for y in range(self.height):
            for x in range(self.width):
                if self.grid_map[y, x] == 0:
                    cid = y * self.width + x
                    vp, hp = col_p[x], row_p[y]
                    dir_bonus[y, x, 1], dir_bonus[y, x, 0] = 0.85 * vp, -0.85 * vp
                    dir_bonus[y, x, 3], dir_bonus[y, x, 2] = 0.85 * hp, -0.85 * hp
                    self.against_hw_1d[cid, 0 if vp == 1 else 1] = 1.0
                    self.against_hw_1d[cid, 2 if hp == 1 else 3] = 1.0
                    scalar_flow[y, x] = 0.25 * (vp + hp)
                    up_f = (y > 0 and self.grid_map[y - 1, x] == 0)
                    dn_f = (y < self.height - 1 and self.grid_map[y + 1, x] == 0)
                    lt_f = (x > 0 and self.grid_map[y, x - 1] == 0)
                    rt_f = (x < self.width - 1 and self.grid_map[y, x + 1] == 0)
                    if (not up_f) and (not dn_f) and lt_f and rt_f:
                        if ((x > 1 and self.grid_map[y - 1, x - 1] == 1 and self.grid_map[y + 1, x - 1] == 1) or
                            (x < self.width - 2 and self.grid_map[y - 1, x + 1] == 1 and self.grid_map[y + 1, x + 1] == 1)):
                            fa = 2 if hp == 1 else 3
                            self.static_valid_1d[cid, fa] = 0.0
                            self.neighbors_1d[cid, fa] = cid
                    elif (not lt_f) and (not rt_f) and up_f and dn_f:
                        if ((y > 1 and self.grid_map[y - 1, x - 1] == 1 and self.grid_map[y - 1, x + 1] == 1) or
                            (y < self.height - 2 and self.grid_map[y + 1, x - 1] == 1 and self.grid_map[y + 1, x + 1] == 1)):
                            fa = 0 if vp == 1 else 1
                            self.static_valid_1d[cid, fa] = 0.0
                            self.neighbors_1d[cid, fa] = cid

        self.oneway_neighbors_1d, self.oneway_valid_1d = self.neighbors_1d.copy(), self.static_valid_1d.copy()
        self.dir_flow_bonus_1d = dir_bonus.reshape(self.num_cells, 5)
        self.flow_patches = sliding_window_view(
            np.pad(scalar_flow, self.radius, mode='constant', constant_values=0.0),
            (self.view_size, self.view_size)
        )

    def _update_traffic_and_dijkstra(self, force=False, explicit_targets=None):
        traffic = np.zeros((self.height, self.width), dtype=np.float32)
        self.last_rx_dropped = 0
        if self.agents_y is not None:
            if self.cfg.stress_all_channels and self.cfg.network_noise_prob > 0.0:
                rx_mask = (np.random.rand(len(self.agents_y)) >= self.cfg.network_noise_prob)
                self.last_rx_dropped = int(np.sum(~rx_mask))
                np.add.at(traffic, (self.agents_y[rx_mask], self.agents_x[rx_mask]), 1.0)
            else:
                np.add.at(traffic, (self.agents_y, self.agents_x), 1.0)


        smoothed = uniform_filter(traffic, size=3, mode='constant', cval=0.0)
        self.congestion_map = np.clip(0.3 * self.prev_cong_map + 0.7 * smoothed, 0.0, 5.0)
        self.prev_cong_map = self.congestion_map

        if explicit_targets is not None:
            active_targets = set(explicit_targets)
        else:
            active_targets = set(zip(self.targets_y.tolist(), self.targets_x.tolist()))

        active_list = list(active_targets)
        if force or len(self.raw_dist) == 0:
            targets_to_compute = active_list
        else:
            missing = [t for t in active_list if t not in self.raw_dist]
            n_refresh = max(1, int(len(active_list) * self.cfg.dijkstra_fraction_per_step))
            start_idx = (self.step_idx * n_refresh) % max(1, len(active_list))
            rolling = active_list[start_idx : start_idx + n_refresh]
            targets_to_compute = list(set(missing + rolling))

        blk_grid = np.zeros((self.height, self.width), dtype=np.float32)
        if self.agents_y is not None and self.steps_blocked is not None:
            blk_grid[self.agents_y[self.steps_blocked > 0], self.agents_x[self.steps_blocked > 0]] = 1.0

        occ_ratio = float(len(self.agents_y)) / float(self.total_free_cells) if self.agents_y is not None else 0.0
        density_factor = max(0.0, (occ_ratio - 0.25) / 0.20)
        blocked_1d = blk_grid.reshape(-1)
        aisle_occ_penalty = traffic.reshape(-1) * self.narrow_aisle_1d * self.cfg.aisle_occupancy_penalty
        aisle_jam_1d = blocked_1d * self.narrow_aisle_1d * self.cfg.aisle_backprop_penalty * density_factor
        cell_cost = (1.0 + self.cfg.dijkstra_congestion_weight * self.congestion_map.reshape(-1) +
                     self.cfg.dijkstra_blocked_weight * blocked_1d + aisle_jam_1d + aisle_occ_penalty)

        rows, cols, weights = [], [], []
        for a in range(4):
            u = np.flatnonzero(self.static_valid_1d[:, a] > 0.5)
            v = self.neighbors_1d[u, a]
            in_nar = np.maximum(self.narrow_aisle_1d[u], self.narrow_aisle_1d[v])
            arc_w = cell_cost[v] + self.against_hw_1d[u, a] * np.where(
                in_nar > 0.5, self.cfg.highway_narrow_penalty, self.cfg.highway_wide_penalty
            )
            rows.append(self.cell_to_free[v])
            cols.append(self.cell_to_free[u])
            weights.append(arc_w)

        w_int = np.round(np.concatenate(weights) * 100.0).astype(np.int32)
        rev_g = csr_matrix((w_int, (np.concatenate(rows), np.concatenate(cols))), shape=(self.num_free, self.num_free))

        n_workers = min(8, os.cpu_count() or 2)
        for start_i in range(0, len(targets_to_compute), 1500):
            batch_t = targets_to_compute[start_i:start_i + 1500]
            target_indices = [int(self.cell_to_free[ty * self.width + tx]) for ty, tx in batch_t]

            if len(target_indices) > 32 and n_workers > 1:
                chunks = [c.tolist() for c in np.array_split(target_indices, n_workers) if len(c) > 0]
                with ThreadPoolExecutor(max_workers=len(chunks)) as ex:
                    res_list = list(ex.map(lambda idx_c: dijkstra(csgraph=rev_g, directed=True, indices=idx_c), chunks))
                dist_chunk = np.vstack([r[None, :] if r.ndim == 1 else r for r in res_list])
            else:
                dist_chunk = dijkstra(csgraph=rev_g, directed=True, indices=target_indices)
                if dist_chunk.ndim == 1:
                    dist_chunk = dist_chunk[None, :]

            for i_t, (ty, tx) in enumerate(batch_t):
                full_buf = np.full(self.num_cells, 9999.0, dtype=np.float16)
                d_f16 = np.clip(np.nan_to_num(dist_chunk[i_t] * 0.01, posinf=9999.0), 0.0, 9999.0).astype(np.float16)
                full_buf[self.free_cells_1d] = d_f16
                self.raw_dist[(ty, tx)] = full_buf.reshape(self.height, self.width)

            del dist_chunk

    def _pop_next_task(self, current_pos=None):
        if not self.task_queue:
            self.task_queue.extend(self.master_tasks)
        nxt = self.task_queue.popleft()
        self.task_queue.append(nxt)
        if current_pos is not None and nxt == current_pos and len(self.task_queue) > 1:
            nxt = self.task_queue.popleft()
            self.task_queue.append(nxt)
        return nxt

    def reset(self, num_agents=10000):
        n = min(num_agents, len(self.valid_slots))

        # Alignement strict avec l'entrainement : sens uniques toujours actifs
        self.neighbors_1d, self.static_valid_1d = self.oneway_neighbors_1d.copy(), self.oneway_valid_1d.copy()

        best_preset = next((self.agents_presets[k][:n] for k in sorted(self.agents_presets.keys()) if k >= n), None)
        arr_a = np.array(best_preset if best_preset is not None else random.sample(self.valid_slots, n), dtype=np.int32)
        self.agents_y, self.agents_x = arr_a[:, 0].copy(), arr_a[:, 1].copy()

        self.task_queue = deque(self.master_tasks)
        arr_t = np.array([self._pop_next_task((int(self.agents_y[i]), int(self.agents_x[i]))) for i in range(n)], dtype=np.int32)
        self.targets_y, self.targets_x = arr_t[:, 0].copy(), arr_t[:, 1].copy()

        self.steps_blocked = np.zeros(n, dtype=np.int32)
        self.last_actions = np.full(n, 4, dtype=np.int32)
        # Alignement strict avec l'entrainement : batteries initiales entre 45% et 100%
        self.batteries = np.random.uniform(45.0, 100.0, size=n).astype(np.float32)
        self.actor_hidden = torch.zeros((n, self.cfg.hidden_dim), dtype=torch.float32, device=device)
        self.step_idx = 0
        self.congestion_map = np.zeros((self.height, self.width), dtype=np.float32)
        self.prev_cong_map = np.zeros((self.height, self.width), dtype=np.float32)
        self.raw_dist.clear()
        gc.collect()

        cache_dir = "/content/drive/MyDrive" if os.path.exists("/content/drive/MyDrive") else "/content"
        cache_path = os.path.join(cache_dir, f"{self.map_tag}_large_dijkstra_f16.npz")

        if os.path.exists(cache_path):
            print(f"Chargement du cache Dijkstra initial ({os.path.basename(cache_path)})...", flush=True)
            data = np.load(cache_path)
            self.raw_dist = {tuple(map(int, k.split('_'))): data[k] for k in data.files}
            print(f"Cache initial charge : {len(self.raw_dist)} cibles pretes.", flush=True)
            self._update_traffic_and_dijkstra(force=True)
        else:
            all_unique_tasks = sorted(list(set(self.master_tasks)))
            print(f"Pre-calcul Dijkstra initial ({self.map_tag}) : {len(all_unique_tasks)} cibles uniques...", flush=True)
            self._update_traffic_and_dijkstra(force=True, explicit_targets=all_unique_tasks)
            print(f"Sauvegarde du cache sur disque ({os.path.basename(cache_path)})...", flush=True)
            np.savez(cache_path, **{f"{ty}_{tx}": arr for (ty, tx), arr in self.raw_dist.items()})

    def step(self, actor_model):
        N = len(self.agents_y)
        t_algo_0 = time.perf_counter()

        # Mise a jour dynamique du trafic et recalcul periodique de Dijkstra
        self._update_traffic_and_dijkstra(force=False)

        local_maps = np.zeros((N, self.cfg.in_channels, self.view_size, self.view_size), dtype=np.float32)
        internal_states = np.zeros((N, self.cfg.internal_dim), dtype=np.float32)

        # Alignement strict avec l'entrainement : Canal 1 binaire (0.0 / 1.0)
        agent_grid = np.zeros((self.height, self.width), dtype=np.float32)
        agent_grid[self.agents_y, self.agents_x] = 1.0

        local_maps[:, 0] = self.grid_patches[self.agents_y, self.agents_x]
        local_maps[:, 1] = sliding_window_view(np.pad(agent_grid, self.radius), (self.view_size, self.view_size))[self.agents_y, self.agents_x]
        local_maps[:, 1, self.radius, self.radius] = 0.0
        local_maps[:, 3] = sliding_window_view(np.pad(self.congestion_map / 5.0, self.radius, constant_values=1.0), (self.view_size, self.view_size))[self.agents_y, self.agents_x]
        local_maps[:, 4] = self.flow_patches[self.agents_y, self.agents_x]

        ry, rx = self.targets_y - self.agents_y + self.radius, self.targets_x - self.agents_x + self.radius
        v_idx = np.flatnonzero((ry >= 0) & (ry < self.view_size) & (rx >= 0) & (rx < self.view_size))
        local_maps[v_idx, 5, ry[v_idx], rx[v_idx]] = 1.0
       
        if self.cfg.network_noise_prob > 0.0:
            drop_mask = (np.random.rand(N, self.view_size, self.view_size) < self.cfg.network_noise_prob)
            local_maps[:, 1] = np.where(drop_mask, 0.0, local_maps[:, 1])

            if self.cfg.stress_all_channels:
                drop_cong = (np.random.rand(N, self.view_size, self.view_size) < self.cfg.network_noise_prob)
                local_maps[:, 3] = np.where(drop_cong, 0.0, local_maps[:, 3])

       


        min_dists = np.zeros(N, dtype=np.float32)
        t_pairs = self.targets_y.astype(np.int64) * self.width + self.targets_x.astype(np.int64)
        uniq_t, inv_idx = np.unique(t_pairs, return_inverse=True)
        curr_1d = self.agents_y * self.width + self.agents_x
        valid_masks = self.static_valid_1d[curr_1d]
        cand_1d = self.neighbors_1d[curr_1d, :4]
        cand_y, cand_x = np.divmod(cand_1d, self.width)
        neigh_dists = np.full((N, 4), 9999.0, dtype=np.float32)

        inv_radius = 1.0 / max(float(self.radius), 1.0)
        for i_u, t_id in enumerate(uniq_t):
            ty, tx = divmod(int(t_id), self.width)
            d_map = self.raw_dist[(ty, tx)].astype(np.float32)
            m_u = np.flatnonzero(inv_idx == i_u)
            ay, ax = self.agents_y[m_u], self.agents_x[m_u]
            patches_u = np.empty((len(m_u), self.view_size, self.view_size), dtype=np.float32)
            md_u = np.empty(len(m_u), dtype=np.float32)
            _extract_clean_dist_patches_njit(d_map, ay, ax, self.radius, inv_radius, patches_u, md_u)
            local_maps[m_u, 2] = patches_u
            min_dists[m_u] = md_u
            neigh_dists[m_u] = d_map[cand_y[m_u], cand_x[m_u]]

        # Alignement strict sur l'entrainement : pas de double comptage de congestion sur neigh_dists
        d7 = uniform_filter(agent_grid, size=7, mode='constant')[self.agents_y, self.agents_x]
        free_exits = np.sum((valid_masks[:, :4] > 0.5) & (agent_grid[cand_y, cand_x] == 0.0), axis=1).astype(np.float32)
        f_decay = max(0.35, 1.0 - (self.step_idx / float(self.cfg.frontier_window_steps)))
        bat_urg = np.maximum(0.0, (self.cfg.battery_low_threshold - self.batteries) * 2.5)
        bids = (
            self.steps_blocked.astype(np.float32) * 100.0
            + 40.0 / (min_dists + 1.0)
            + bat_urg
            + f_decay * (d7 > 0.12).astype(np.float32) * free_exits * 35.0
            - self.congestion_map[self.agents_y, self.agents_x]
            + np.random.uniform(0.0, 0.5, size=N)
        ).astype(np.float32)

        # Simulation optionnelle de perte de paquets sur les encheres PIBT
        if self.cfg.network_noise_prob > 0.0:
            bid_lost = (np.random.rand(N) < self.cfg.network_noise_prob)
            bids = np.where(bid_lost, np.random.uniform(0.0, 0.5, size=N).astype(np.float32), bids)


        internal_states[:, 0] = self.batteries / 100.0
        internal_states[:, 1] = np.minimum(self.steps_blocked / 20.0, 1.0)
        internal_states[:, 2] = np.minimum(bids / 1000.0, 1.0)
        internal_states[:, 3] = np.tanh(min_dists / self.cfg.dist_norm_scale)

        internal_states[:, 4:8] = np.where(valid_masks[:, :4] > 0.5, np.clip(min_dists[:, None] - neigh_dists, -1.0, 1.0), -1.0)
        dy_t, dx_t = (self.targets_y - self.agents_y).astype(np.float32), (self.targets_x - self.agents_x).astype(np.float32)
        norms = np.hypot(dy_t, dx_t) + 1e-6
        internal_states[:, 8], internal_states[:, 9] = dy_t / norms, dx_t / norms
        internal_states[np.arange(N), 10 + self.last_actions] = 1.0

        ranked_actions = np.empty((N, 5), dtype=np.int32)
        with torch.inference_mode():
            for start_b in range(0, N, self.cfg.inference_batch_size):
                end_b = min(start_b + self.cfg.inference_batch_size, N)
                t_lm = torch.from_numpy(local_maps[start_b:end_b]).to(device, non_blocking=HAS_CUDA)
                if not HAS_CUDA:
                    t_lm = t_lm.contiguous(memory_format=torch.channels_last)
                t_in = torch.from_numpy(internal_states[start_b:end_b]).to(device, non_blocking=HAS_CUDA)
                t_mk = torch.from_numpy(valid_masks[start_b:end_b]).to(device, non_blocking=HAS_CUDA)
                t_ha = self.actor_hidden[start_b:end_b]
                if self.cfg.use_amp_fp16:
                    with torch.amp.autocast('cuda', dtype=torch.float16):
                        logits, next_ha = actor_model(t_lm, t_in, t_ha, t_mk)
                else:
                    logits, next_ha = actor_model(t_lm, t_in, t_ha, t_mk)
                self.actor_hidden[start_b:end_b] = next_ha
                ranked_actions[start_b:end_b] = torch.argsort(logits, dim=-1, descending=True).to(torch.int32).cpu().numpy()

        old_y, old_x = self.agents_y.copy(), self.agents_x.copy()
        des_1d = self.neighbors_1d[curr_1d, ranked_actions[:, 0]].astype(np.int32)
        final_1d, orig_occ, push_msgs = _numba_pibt_shield_core(
            curr_1d.astype(np.int32), ranked_actions, np.argsort(-bids).astype(np.int32), self.neighbors_1d, self.num_cells
        )
        if HAS_CUDA:
            torch.cuda.synchronize()
        algo_dt = time.perf_counter() - t_algo_0

        new_y, new_x = np.divmod(final_1d, self.width)
        new_y, new_x = new_y.astype(np.int32), new_x.astype(np.int32)
        conflicts = int(np.sum(final_1d != des_1d))
        collisions = (N - len(np.unique(final_1d))) + sum(
            1 for i in range(N)
            if final_1d[i] != curr_1d[i] and orig_occ[final_1d[i]] != -1 and final_1d[orig_occ[final_1d[i]]] == curr_1d[i]
        ) // 2

        real_act = np.full(N, 4, dtype=np.int64)
        real_act[new_y - old_y == -1] = 0
        real_act[new_y - old_y == 1] = 1
        real_act[new_x - old_x == -1] = 2
        real_act[new_x - old_x == 1] = 3

        moved = (new_y != old_y) | (new_x != old_x)
        self.batteries = np.maximum(5.0, self.batteries - np.where(moved, self.cfg.battery_move_cost, self.cfg.battery_wait_cost))
        captured = (new_y == self.targets_y) & (new_x == self.targets_x)
        self.last_captured = captured
        t_cap = int(np.sum(captured))

        if t_cap > 0:
            self.batteries[captured] = np.minimum(100.0, self.batteries[captured] + self.cfg.battery_task_recharge)
            cap_idx = np.flatnonzero(captured)
            self.actor_hidden[torch.from_numpy(cap_idx).to(device)] = 0.0
            for idx in cap_idx:
                self.targets_y[idx], self.targets_x[idx] = self._pop_next_task((int(new_y[idx]), int(new_x[idx])))

        self.steps_blocked = np.where(moved, 0, self.steps_blocked + 1)
        self.last_actions = np.where(captured, 4, real_act.astype(np.int32))
        self.agents_y, self.agents_x = new_y, new_x
        self.step_idx += 1
        return t_cap, collisions, conflicts, int(push_msgs + np.sum(bids > 50.0)), algo_dt

    def save_large_dispersion_screenshot(self, filename, map_label, throughput):
        plt.figure(figsize=(18, 6), dpi=220)
        canvas = np.ones((self.height, self.width, 3), dtype=np.float32)
        cong_norm = np.clip(self.congestion_map / 3.0, 0.0, 1.0)
        canvas[:, :, 1] -= cong_norm * 0.20
        canvas[:, :, 2] -= cong_norm * 0.45
        canvas[self.grid_map == 1] = (0.15, 0.15, 0.15)
        plt.imshow(canvas, interpolation='nearest', aspect='auto')
        plt.scatter(self.agents_x, self.agents_y, c='dodgerblue', s=2.8, marker='s', alpha=0.85, label=f'Agents (N={len(self.agents_y)})')
        plt.scatter(self.targets_x, self.targets_y, c='crimson', s=3.6, marker='x', linewidths=0.45, alpha=0.75, label='Tasks')
        plt.title(f"FlowGuard v26 + PIBT ({device.type.upper()}) | {map_label} (N={len(self.agents_y)}) | TP: {throughput:.2f} obj/step", fontweight='bold')
        plt.legend(loc='upper right')
        plt.tight_layout()
        plt.savefig(filename, bbox_inches='tight')
        plt.close('all')
        if IN_COLAB:
            files.download(filename)
            time.sleep(2.0)


if __name__ == "__main__":
    hw_name = torch.cuda.get_device_name(0) if HAS_CUDA else f"CPU ({torch.get_num_threads()} threads)"

    EVAL_STEPS = 3200
    WARMUP_STEPS = 500
    PRINT_EVERY = 50

    SAVE_DIR = "/content/drive/MyDrive/FlowGuard_Large_Eval_v26_Fixed" if os.path.exists("/content/drive/MyDrive") else "/content"
    os.makedirs(SAVE_DIR, exist_ok=True)
    cfg = LargeEvalv26Config()
    RUN_TAG = "large_10k_aligned"

    benchmark_plan = (
        {
            "label": "Sortation Large",
            "short": "sortation_large",
            "model_candidates": (
                "/content/drive/MyDrive/best_actor_sortation_v26.pth",
                "/content/drive/MyDrive/actor_sortation_v26.pth",
                "/content/sample_data/actor_sortation_v26.pth",
            ),
            "map": "/content/sample_data/sortation_large.map",
            "tasks": "/content/sample_data/sortation_large.tasks",
            "agents": "/content/sample_data/sortation_large.agents",
            "counts": (10000,),
        },
    )

    excel_large = os.path.join(SAVE_DIR, f"FlowGuard_v26_PIBT_{RUN_TAG}_{device.type}.xlsx")
    large_results = []

    for m_info in benchmark_plan:
        model_path = next((p for p in m_info["model_candidates"] if os.path.exists(p)), None)
        if not os.path.exists(m_info["map"]) or model_path is None:
            print(f"Carte ou acteur introuvable pour {m_info['label']}.", flush=True)
            continue

        actor = UniversalMAPPOActor(cfg).to(device)
        actor.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        actor.eval()
        actor.cnn = actor.cnn.to(memory_format=torch.channels_last)

        print(f"=== {m_info['label'].upper()} | Acteur: {os.path.basename(model_path)} | {hw_name} ===", flush=True)
        world = FlowGuardLargev26World(m_info["map"], m_info["tasks"], agents_file=m_info["agents"], cfg=cfg)

        for n_req in m_info["counts"]:
            gc.collect()
            if HAS_CUDA:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            tracemalloc.start()

            t_init = time.time()
            world.reset(n_req)
            init_sec = time.time() - t_init
            n_act = len(world.agents_y)
            occ_pct = (n_act / world.total_free_cells) * 100.0
            print(f"--- N={n_act} ({occ_pct:.1f}%) | Init Dijkstra: {init_sec:.2f}s ---", flush=True)

            tot_tasks = steady_tasks = tot_col = tot_conf = tot_msgs = lorr_ok = total_moves = max_stag = 0
            tot_algo_sec = 0.0
            t0 = time.time()
            tasks_per_agent = np.zeros(n_act, dtype=np.int32)
            total_packets_sent = 0
            total_packets_dropped = 0
            for step_i in range(1, EVAL_STEPS + 1):
                t_c, col, conf, msgs, algo_dt = world.step(actor)
                total_packets_sent += n_act
                total_packets_dropped += getattr(world, "last_rx_dropped", 0)
                if algo_dt <= 1.0:
                    lorr_ok += 1
                tasks_per_agent += world.last_captured.astype(np.int32)
                total_moves += int(np.sum(world.steps_blocked == 0))
                max_stag = max(max_stag, int(np.max(world.steps_blocked)))
                tot_tasks += t_c
                if step_i > WARMUP_STEPS:
                    steady_tasks += t_c
                tot_col += col
                tot_conf += conf
                tot_msgs += msgs
                tot_algo_sec += algo_dt

                if step_i % PRINT_EVERY == 0 or step_i == 1:
                    cur_ram, _ = tracemalloc.get_traced_memory()
                    print(
                        f"[{m_info['short']} N={n_act}] Step {step_i:4d}/{EVAL_STEPS} | "
                        f"TP:{tot_tasks / step_i:5.2f} | Col:{tot_col} | "
                        f"Algo:{(tot_algo_sec / step_i) * 1000:5.1f}ms | "
                        f"Sim:{((time.time() - t0) / step_i) * 1000:6.1f}ms | "
                        f"RAM:{cur_ram / (1024 ** 2):6.1f}Mo",
                        flush=True,
                    )

            elapsed = time.time() - t0
            _, peak_ram = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            tp = tot_tasks / float(EVAL_STEPS)
            tp_steady = steady_tasks / float(max(1, EVAL_STEPS - WARMUP_STEPS))
            sum_k, sum_k2 = float(np.sum(tasks_per_agent)), float(np.sum(tasks_per_agent ** 2))
            jain = (sum_k ** 2) / (n_act * sum_k2) if sum_k2 > 0 else 0.0
            vram_mb = (torch.cuda.max_memory_allocated() / (1024 ** 2)) if HAS_CUDA else 0.0
            
            
            actual_loss_pct = (total_packets_dropped / max(1, total_packets_sent)) * 100.0
            large_results.append({
                "Carte": m_info["label"],
                "Perte_Reseau_%": round(cfg.network_noise_prob * 100, 1),
                "Materiel": hw_name,
                "Nb_Agents": n_act,
                "Densite_%": round(occ_pct, 2),
                "Taches_Accomplies": tot_tasks,
                "Throughput_obj_step": round(tp, 3),
                "TP_Regime_Permanent": round(tp_steady, 3),
                "Collisions": tot_col,
                "Conflits_PIBT": tot_conf,
                "Temps_Moyen_ms_step": round((elapsed / EVAL_STEPS) * 1000, 2),
                "Latence_Algo_ms_step": round((tot_algo_sec / EVAL_STEPS) * 1000, 2),
                "Conformite_LoRR_%": round((lorr_ok / EVAL_STEPS) * 100, 2),
                "Pic_RAM_Mo": round(peak_ram / (1024 ** 2), 2),
                "Pic_VRAM_Mo": round(vram_mb, 2),
                "Mobilite_Active_%": round((total_moves / (EVAL_STEPS * n_act)) * 100, 2),
                "Indice_Equite_Jain": round(jain, 4),
                "Blocage_Max_Steps": max_stag,
                "Stress_All_Channels": bool(cfg.stress_all_channels),
                "Target_Loss_%": round(cfg.network_noise_prob * 100.0, 2),
                "Actual_Telemetry_Loss_%": round(actual_loss_pct, 2),
            })

            pd.DataFrame(large_results).to_excel(excel_large, index=False)
            snap_path = os.path.join(SAVE_DIR, f"disp_pibt_{m_info['short']}_{n_act}_{device.type}.png")
            world.save_large_dispersion_screenshot(snap_path, m_info["label"], tp)
            world.raw_dist.clear()
            gc.collect()

        del world
        gc.collect()

    print(f"Benchmark termine : {excel_large}", flush=True)
    if IN_COLAB and os.path.exists(excel_large):
        files.download(excel_large)
