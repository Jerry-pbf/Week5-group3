import csv
import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def xy2cell(x_m, y_m, origin_x, origin_y, res):
    col = math.floor((x_m - origin_x) / res)
    row = math.floor((y_m - origin_y) / res)
    return int(col), int(row)


def cell2xy(col, row, origin_x, origin_y, res):
    cx = origin_x + (col + 0.5) * res
    cy = origin_y + (row + 0.5) * res
    return cx, cy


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


def update_ray(log_odds, observed, origin_cell, hit_cell, width, height, log_min, log_max, log_occ_inc, log_free_inc):
    c0, r0 = origin_cell
    c1, r1 = hit_cell
    if not (is_in_map(c0, r0, width, height) and is_in_map(c1, r1, width, height)):
        return log_odds, observed
    path = bresenham(c0, r0, c1, r1)
    if len(path) == 0:
        return log_odds, observed

    free_cells = path[:-1]
    hc, hr = path[-1]

    if c0 == c1 and r0 == r1:
        observed[hr, hc] = True
        log_odds[hr, hc] = np.clip(log_odds[hr, hc] + log_occ_inc, log_min, log_max)
        return log_odds, observed

    for (cc, rr) in free_cells:
        observed[rr, cc] = True
        log_odds[rr, cc] = np.clip(log_odds[rr, cc] + log_free_inc, log_min, log_max)
    observed[hr, hc] = True
    log_odds[hr, hc] = np.clip(log_odds[hr, hc] + log_occ_inc, log_min, log_max)
    return log_odds, observed


def main():
    beams = []
    with open("points_valid.csv", "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            beam = {
                "beam_id": int(row["beam_id"]),
                "origin_x": float(row["origin_x_m"]),
                "origin_y": float(row["origin_y_m"]),
                "hit_x": float(row["hit_x_m"]),
                "hit_y": float(row["hit_y_m"])
            }
            beams.append(beam)

    all_x = []
    all_y = []
    for b in beams:
        all_x.append(b["origin_x"])
        all_x.append(b["hit_x"])
        all_y.append(b["origin_y"])
        all_y.append(b["hit_y"])
    min_x_raw, max_x_raw = min(all_x), max(all_x)
    min_y_raw, max_y_raw = min(all_y), max(all_y)
    print(f"原始坐标范围 x:[{min_x_raw:.2f},{max_x_raw:.2f}], y:[{min_y_raw:.2f},{max_y_raw:.2f}]")

    margin = 0.3
    resolution = 0.05
    origin_x = min_x_raw - margin
    origin_y = min_y_raw - margin
    map_max_x = max_x_raw + margin
    map_max_y = max_y_raw + margin

    width = math.ceil((map_max_x - origin_x) / resolution)
    height = math.ceil((map_max_y - origin_y) / resolution)

    print("========地图参数========")
    print(f"resolution={resolution} m/cell")
    print(f"origin(x,y)=({origin_x:.3f},{origin_y:.3f}) m 左下角")
    print(f"width(col数)={width}, height(row数)={height}")
    print(f"地图米制范围 x:[{origin_x:.3f},{origin_x + width * resolution:.3f}]")
    print(f"地图米制范围 y:[{origin_y:.3f},{origin_y + height * resolution:.3f}]")

    cell_table = []
    for b in beams:
        c_o, r_o = xy2cell(b["origin_x"], b["origin_y"], origin_x, origin_y, resolution)
        c_h, r_h = xy2cell(b["hit_x"], b["hit_y"], origin_x, origin_y, resolution)
        o_in = is_in_map(c_o, r_o, width, height)
        h_in = is_in_map(c_h, r_h, width, height)
        cell_table.append({
            "beam_id": b["beam_id"],
            "origin_xy_m": (b["origin_x"], b["origin_y"]),
            "origin_cell": (c_o, r_o),
            "origin_inmap": o_in,
            "hit_xy_m": (b["hit_x"], b["hit_y"]),
            "hit_cell": (c_h, r_h),
            "hit_inmap": h_in
        })

    print("\n====前5束射线起终点格号====")
    for item in cell_table[:5]:
        print(item)
    # --------------------------
    # 📸【截图1】这里终端输出，截图！用于报告任务1
    # --------------------------

    log_min = -3.5
    log_max = 3.5
    log_occ_inc = 0.8
    log_free_inc = -0.8

    log_odds = np.zeros((height, width), dtype=np.float32)
    observed = np.zeros((height, width), dtype=bool)

    for item in cell_table:
        oc = item["origin_cell"]
        hc = item["hit_cell"]
        update_ray(log_odds, observed, oc, hc, width, height, log_min, log_max, log_occ_inc, log_free_inc)

    total_cells = width * height
    obs_cnt = np.sum(observed)
    unknown_cnt = total_cells - obs_cnt
    print(f"\n====栅格统计====")
    print(f"总格子数:{total_cells},已观测:{obs_cnt},未知:{unknown_cnt}")
    # --------------------------
    # 📸【截图2】这里终端输出，截图！用于报告任务2
    # --------------------------

    prob_map = log2prob(log_odds)
    vis_map = np.zeros((height, width, 3))
    vis_map[:] = [0.4, 0.4, 0.4]
    mask_obs = observed
    vis_map[(mask_obs) & (prob_map < 0.5)] = [0.2, 0.6, 0.9]
    vis_map[(mask_obs) & (prob_map >= 0.5)] = [0.9, 0.2, 0.2]

    plt.figure(figsize=(8, 8))
    plt.imshow(vis_map, origin="lower")
    plt.title("Occupancy grid: red=occ, blue=free, gray=unknown")
    plt.savefig("week5_grid.png", dpi=150)
    print("\n已输出 week5_grid.png")
    # --------------------------
    # 📸【截图3】把week5_grid.png拷贝到spice共享文件夹，Mac打开截图，报告任务2放此图
    # --------------------------

    save_dict = {
        "origin_x": origin_x,
        "origin_y": origin_y,
        "resolution": resolution,
        "width": width,
        "height": height,
        "log_min": log_min,
        "log_max": log_max,
        "log_occ_inc": log_occ_inc,
        "log_free_inc": log_free_inc,
        "log_odds": log_odds,
        "observed": observed
    }
    np.savez_compressed("grid_map.npz", **save_dict)
    print("已保存 grid_map.npz")

    test_cell_c, test_cell_r = cell_table[20]["hit_cell"]
    log_test = log_odds.copy()
    obs_test = observed.copy()
    print(f"\n====边界饱和测试，格子({test_cell_c},{test_cell_r})====")
    print(f"初始log_odds = {log_test[test_cell_r, test_cell_c]:.3f} 概率={log2prob(log_test[test_cell_r, test_cell_c]):.3f}")
    for i in range(10):
        log_test[test_cell_r, test_cell_c] = np.clip(log_test[test_cell_r, test_cell_c] + log_occ_inc, log_min, log_max)
    print(f"连续10次命中后 log={log_test[test_cell_r, test_cell_c]:.3f} p={log2prob(log_test[test_cell_r, test_cell_c]):.3f}")
    for i in range(4):
        log_test[test_cell_r, test_cell_c] = np.clip(log_test[test_cell_r, test_cell_c] + log_free_inc, log_min, log_max)
    print(f"再加4次空闲证据后 log={log_test[test_cell_r, test_cell_c]:.3f} p={log2prob(log_test[test_cell_r, test_cell_c]):.3f}")
    # --------------------------
    # 📸【截图4】饱和测试终端输出截图！报告任务3边界测试
    # --------------------------


if __name__ == "__main__":
    main()
