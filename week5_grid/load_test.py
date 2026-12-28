import csv
import math
import numpy as np


def xy2cell(x_m, y_m, origin_x, origin_y, res):
    col = math.floor((x_m - origin_x) / res)
    row = math.floor((y_m - origin_y) / res)
    return int(col), int(row)


def is_in_map(col, row, w, h):
    return 0 <= col < w and 0 <= row < h


def bresenham(col0, row0, col1, row1):
    points = []
    if col0 == col1 and row0 == row1:
        return [(col0, row0)]

    dx = col1 - col0
    dy = row1 - row0
    sx = 1 if dx > 0 else -1
    sy = 1 if dy > 0 else -1
    dx = abs(dx)
    dy = abs(dy)
    err = dx - dy
    c, r = col0, row0

    while True:
        points.append((c, r))
        if c == col1 and r == row1:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            c += sx
        if e2 < dx:
            err += dx
            r += sy

    return points


def log2prob(logval):
    return 1.0 / (1.0 + np.exp(-logval))


def score_single_ray(log_odds, observed, origin_cell, hit_cell, w, h):
    c0, r0 = origin_cell
    c1, r1 = hit_cell

    if not (is_in_map(c0, r0, w, h) and is_in_map(c1, r1, w, h)):
        return None

    path = bresenham(c0, r0, c1, r1)
    if len(path) == 0:
        return None

    free_path = path[:-1]
    hit_c, hit_r = path[-1]
    total_log_score = 0.0

    for cc, rr in free_path:
        if not observed[rr, cc]:
            continue
        p_occ = log2prob(log_odds[rr, cc])
        total_log_score += math.log(1.0 - p_occ)

    if observed[hit_r, hit_c]:
        p_occ_hit = log2prob(log_odds[hit_r, hit_c])
        total_log_score += math.log(p_occ_hit)

    return total_log_score


# 从保存好的文件里读回地图参数
data = np.load("grid_map.npz")
origin_x_load = float(data["origin_x"])
origin_y_load = float(data["origin_y"])
res_load = float(data["resolution"])
w_load = int(data["width"])
h_load = int(data["height"])
log_odds_load = data["log_odds"]
observed_load = data["observed"]

print("====读回栅格参数校验====")
print(f"origin = ({origin_x_load:.3f}, {origin_y_load:.3f})")
print(f"resolution = {res_load:.3f} m/cell")
print(f"width = {w_load}, height = {h_load}")
print(f"log_odds shape = {log_odds_load.shape}")
print(f"observed shape = {observed_load.shape}")
print(f"已观测格子数 = {int(np.sum(observed_load))}")

# 从有效数据里取第一条光束（也就是 beam 23）
with open("points_valid.csv", "r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    first_beam = next(reader)

print("\n====使用的光束====")
print(first_beam)

ox = float(first_beam["origin_x_m"])
oy = float(first_beam["origin_y_m"])
hx = float(first_beam["hit_x_m"])
hy = float(first_beam["hit_y_m"])

test_oc = xy2cell(ox, oy, origin_x_load, origin_y_load, res_load)
test_hc = xy2cell(hx, hy, origin_x_load, origin_y_load, res_load)

print(f"origin_cell = {test_oc}")
print(f"hit_cell = {test_hc}")

score_origin = score_single_ray(
    log_odds_load,
    observed_load,
    test_oc,
    test_hc,
    w_load,
    h_load
)

shifted_hc = (test_hc[0] + 2, test_hc[1])
score_shift = score_single_ray(
    log_odds_load,
    observed_load,
    test_oc,
    shifted_hc,
    w_load,
    h_load
)

print("\n====单束射线评分====")
print(f"原始命中点评分 = {score_origin:.6f}")
print(f"命中点向右偏移 2 格后评分 = {score_shift:.6f}")

if score_origin is not None and score_shift is not None:
    print(f"两者差值（原始 - 偏移）= {score_origin - score_shift:.6f}")
else:
    print("有格子超出地图范围，无法计算评分")
