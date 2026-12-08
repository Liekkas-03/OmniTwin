#!/usr/bin/env python3
"""Unified 6-metric scene coverage extractor & evaluator for RoboTwin (Stock & Ours).

Core 6 metrics (computed on Clean successful episodes by default):
  1. Target Tabletop 5cm Grid Coverage (cells & area cm^2, per-role averaged)
  2. Target Spatial Entropy (bits, log2 on 5cm grid, per-role averaged)
  3. Target Head-Camera Image-Plane Coverage (%, 16x12 grid on Large_D435, per-role averaged)
  4. Workzone Clutter 5cm Grid Coverage (%, x in [-0.35, 0.35], y in [-0.25, 0.15])
  5. Nearest-Clutter Distance d_min (median cm, AABB-to-AABB) & Near-Field (<10cm) Rate (%)
  6. Front-Tall Clutter (h >= 10cm, y < 0, |x| <= 0.35) Episode Rate (%) & Mean Count / ep

Supports:
  - In-run extraction via `extract_scene_layout(task_env)` (<2 ms, no rendering)
  - Direct aggregation via `compute_6_metrics(records, tasks, subset="clean")`
  - Plan-free backfill CLI for existing summary.json (no cuRobo needed)
  - Cross-run Fixed-Budget + Equal-N Bootstrap comparison CLI
"""

import argparse
import copy
import json
import math
import os
import subprocess
import sys
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml

REPO_ROOT = "/data2/cwd/rt_project/RoboTwin"
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

# Grid & threshold constants (shared across Official Stock and Ours)
CELL_SIZE_M = 0.05  # 5 cm x 5 cm
TABLE_X_LIM = (-0.60, 0.60)
TABLE_Y_LIM = (-0.35, 0.35)
WORKZONE_X_LIM = (-0.35, 0.35)
WORKZONE_Y_LIM = (-0.25, 0.15)
WORKZONE_NX = int(round((WORKZONE_X_LIM[1] - WORKZONE_X_LIM[0]) / CELL_SIZE_M))  # 14
WORKZONE_NY = int(round((WORKZONE_Y_LIM[1] - WORKZONE_Y_LIM[0]) / CELL_SIZE_M))  # 8
WORKZONE_TOTAL_CELLS = WORKZONE_NX * WORKZONE_NY  # 112

IMG_GRID_W = 16
IMG_GRID_H = 12
IMG_TOTAL_CELLS = IMG_GRID_W * IMG_GRID_H  # 192

NEAR_CLUTTER_THRESH_CM = 10.0
TALL_CLUTTER_HEIGHT_M = 0.10
FRONT_CLUTTER_Y_MAX = 0.0
FRONT_CLUTTER_X_ABS_MAX = 0.35

_CAMERA_CONFIG_CACHE = None
_SKIP_ATTR_NAMES = {
    "table", "wall", "ground", "floor", "desk", "robot", "scene",
    "cameras", "cluttered_obj", "cluttered_objs", "cluttered_objects",
    "record_cluttered_objects", "_s100_clutter_entities", "_eval_clutter_entities",
}
_SKIP_ENTITY_NAMES = {"table", "wall", "ground", "floor", ""}


def _load_camera_configs() -> dict:
    global _CAMERA_CONFIG_CACHE
    if _CAMERA_CONFIG_CACHE is None:
        cfg_path = os.path.join(REPO_ROOT, "env_cfg", "task_config", "_camera_config.yml")
        if os.path.isfile(cfg_path):
            with open(cfg_path, "r", encoding="utf-8") as f:
                _CAMERA_CONFIG_CACHE = yaml.safe_load(f) or {}
        else:
            _CAMERA_CONFIG_CACHE = {}
    return _CAMERA_CONFIG_CACHE


def _get_head_camera_frustum(task_env):
    """Return (C, fwd, right, up, tan_x, tan_y) for active head camera (no rendering needed)."""
    pos = np.array([-0.032, -0.45, 1.35], dtype=float)
    fwd = np.array([0.0, 0.6, -0.8], dtype=float)
    left = np.array([-1.0, 0.0, 0.0], dtype=float)
    cam_type = "Large_D435"

    emb_cfg = getattr(task_env, "left_embodiment_config", None) or {}
    for cam_item in emb_cfg.get("static_camera_list", []):
        if cam_item.get("name") == "head_camera":
            if "position" in cam_item:
                pos = np.array(cam_item["position"], dtype=float)
            if "forward" in cam_item:
                fwd = np.array(cam_item["forward"], dtype=float)
            if "left" in cam_item:
                left = np.array(cam_item["left"], dtype=float)
            break

    task_cam_cfg = getattr(task_env, "camera_config", None) or {}
    if isinstance(task_cam_cfg, dict) and task_cam_cfg.get("head_camera_type"):
        cam_type = task_cam_cfg["head_camera_type"]
    elif hasattr(task_env, "head_camera_type") and task_env.head_camera_type:
        cam_type = task_env.head_camera_type

    cam_cfgs = _load_camera_configs()
    c_spec = cam_cfgs.get(cam_type, cam_cfgs.get("Large_D435", {"fovy": 37, "w": 640, "h": 480}))
    fovy_rad = math.radians(float(c_spec.get("fovy", 37.0)))
    aspect = float(c_spec.get("w", 640)) / float(c_spec.get("h", 480))

    fwd = fwd / np.linalg.norm(fwd)
    left = left / np.linalg.norm(left)
    right = -left
    up = np.cross(fwd, left)
    up = up / np.linalg.norm(up)

    tan_y = math.tan(fovy_rad / 2.0)
    tan_x = tan_y * aspect
    return pos, fwd, right, up, tan_x, tan_y


def _project_point_uv(pt: Sequence[float], frustum) -> Tuple[float, float, bool]:
    C, fwd, right, up, tan_x, tan_y = frustum
    v = np.asarray(pt, dtype=float) - C
    depth = float(np.dot(v, fwd))
    if depth <= 0.1:
        return -1.0, -1.0, False
    nx = float(np.dot(v, right)) / (depth * tan_x)
    ny = float(np.dot(v, up)) / (depth * tan_y)
    u = 0.5 * (nx + 1.0)
    v_norm = 0.5 * (1.0 - ny)
    in_view = (0.0 <= u <= 1.0) and (0.0 <= v_norm <= 1.0)
    return round(u, 4), round(v_norm, 4), bool(in_view)


def _entity_world_aabb(entity, fallback_half: float = 0.03) -> Tuple[List[float], List[float]]:
    """Return tight world-space ([x0, y0, z0], [x1, y1, z1]) for a SAPIEN Entity or Articulation."""
    import sapien

    # Handle Articulation (multi-link): union of link render AABBs
    if hasattr(entity, "get_links"):
        mins, maxs = [], []
        for link in entity.get_links():
            ent = getattr(link, "entity", link)
            rc = ent.find_component_by_type(sapien.render.RenderBodyComponent) if hasattr(ent, "find_component_by_type") else None
            if rc is not None:
                try:
                    bb = np.asarray(rc.compute_global_aabb_tight(), dtype=float)
                    if bb.shape == (2, 3) and np.all(np.isfinite(bb)):
                        mins.append(bb[0])
                        maxs.append(bb[1])
                except Exception:
                    pass
        if mins:
            return np.min(mins, axis=0).tolist(), np.max(maxs, axis=0).tolist()
        p = np.asarray(entity.get_root_pose().p, dtype=float)
        return (p - fallback_half).tolist(), (p + fallback_half).tolist()

    # Single SAPIEN Entity
    if hasattr(entity, "find_component_by_type"):
        rc = entity.find_component_by_type(sapien.render.RenderBodyComponent)
        if rc is not None:
            try:
                bb = np.asarray(rc.compute_global_aabb_tight(), dtype=float)
                if bb.shape == (2, 3) and np.all(np.isfinite(bb)):
                    return bb[0].tolist(), bb[1].tolist()
            except Exception:
                pass
    p = np.asarray(entity.get_pose().p, dtype=float)
    return (p - fallback_half).tolist(), (p + fallback_half).tolist()


def _wrapper_world_aabb(actor_wrapper) -> Tuple[List[float], List[float]]:
    """World AABB for RoboTwin Actor / ArticulationActor wrapper."""
    raw = getattr(actor_wrapper, "actor", actor_wrapper)
    bb_min, bb_max = _entity_world_aabb(raw)
    # If render component was missing and fell back to tiny box, use config extents if available
    span = np.asarray(bb_max) - np.asarray(bb_min)
    cfg = getattr(actor_wrapper, "config", None)
    if np.allclose(span, 0.06, atol=1e-4) and isinstance(cfg, dict) and cfg.get("extents") is not None:
        ext = np.abs(np.asarray(cfg["extents"], dtype=float))
        scale = np.abs(np.asarray(cfg.get("scale", 1.0), dtype=float))
        if cfg.get("center") == [0, 0, 0] and "contact_points_pose" in cfg and ext.shape == scale.shape and np.allclose(ext, scale):
            he = ext
        else:
            he = (ext * scale) / 2.0
        pose = actor_wrapper.get_pose()
        mat = pose.to_transformation_matrix()
        corners = np.array(
            [[-1, -1, -1], [-1, -1, 1], [-1, 1, -1], [-1, 1, 1],
             [1, -1, -1], [1, -1, 1], [1, 1, -1], [1, 1, 1]], dtype=float
        ) * he
        wpts = (mat[:3, :3] @ corners.T + mat[:3, 3:4]).T
        return np.min(wpts, axis=0).tolist(), np.max(wpts, axis=0).tolist()
    return bb_min, bb_max


def extract_scene_layout(task_env) -> Dict[str, Any]:
    """Extract compact, model-agnostic target & clutter geometry immediately after setup_demo()."""
    from envs.utils.actor_utils import Actor, ArticulationActor

    frustum = _get_head_camera_frustum(task_env)
    table_z = float(0.74 + float(getattr(task_env, "table_z_bias", 0.0)))

    # 1. Surviving clutter entities (single source of truth in both Stock and Ours)
    clutter_entities = []
    if hasattr(task_env, "_clutter_init_poses") and getattr(task_env, "_clutter_init_poses"):
        clutter_entities = [e for _, _, e in task_env._clutter_init_poses]
    elif hasattr(task_env, "_s100_clutter_entities") and getattr(task_env, "_s100_clutter_entities"):
        clutter_entities = list(task_env._s100_clutter_entities)
    elif hasattr(task_env, "_eval_clutter_entities") and getattr(task_env, "_eval_clutter_entities"):
        clutter_entities = list(task_env._eval_clutter_entities)

    live_scene_ents = set(task_env.scene.get_all_actors()) | set(task_env.scene.get_all_articulations())
    clutter_entities = [e for e in clutter_entities if e in live_scene_ents]
    clutter_set = set(clutter_entities)
    clutter_records = []
    for e in clutter_entities:
        try:
            bb_min, bb_max = _entity_world_aabb(e)
            cx = 0.5 * (bb_min[0] + bb_max[0])
            cy = 0.5 * (bb_min[1] + bb_max[1])
            cz = 0.5 * (bb_min[2] + bb_max[2])
            height = max(0.0, float(bb_max[2]) - table_z)
            u, v, in_view = _project_point_uv((cx, cy, cz), frustum)
            clutter_records.append({
                "name": e.get_name(),
                "xy": [round(cx, 4), round(cy, 4)],
                "aabb_xy": [round(bb_min[0], 4), round(bb_min[1], 4), round(bb_max[0], 4), round(bb_max[1], 4)],
                "h": round(height, 4),
                "uv": [u, v],
                "in_view": in_view,
            })
        except Exception:
            continue

    # 2. Task targets via stable attribute roles on task_env
    robot_ents = set()
    robot_obj = getattr(task_env, "robot", None)
    if robot_obj is not None:
        for attr in ("left_entity", "right_entity", "robot"):
            r_art = getattr(robot_obj, attr, None)
            if r_art is not None:
                robot_ents.add(r_art)
                if hasattr(r_art, "get_links"):
                    for lk in r_art.get_links():
                        robot_ents.add(getattr(lk, "entity", lk))

    seen_raw = set()
    target_records = []

    def _add_target(role: str, wrapper):
        raw = getattr(wrapper, "actor", wrapper)
        if raw not in live_scene_ents or raw in seen_raw or raw in clutter_set or raw in robot_ents:
            return
        ename = raw.get_name() if hasattr(raw, "get_name") else ""
        if ename in _SKIP_ENTITY_NAMES:
            return
        seen_raw.add(raw)
        try:
            bb_min, bb_max = _wrapper_world_aabb(wrapper)
            cx = 0.5 * (bb_min[0] + bb_max[0])
            cy = 0.5 * (bb_min[1] + bb_max[1])
            cz = 0.5 * (bb_min[2] + bb_max[2])
            # Ignore stray off-table or underground entities (e.g., hidden placeholders)
            if cz < 0.25:
                return
            u, v, in_view = _project_point_uv((cx, cy, cz), frustum)
            target_records.append({
                "role": role,
                "name": ename or role,
                "xy": [round(cx, 4), round(cy, 4)],
                "aabb_xy": [round(bb_min[0], 4), round(bb_min[1], 4), round(bb_max[0], 4), round(bb_max[1], 4)],
                "uv": [u, v],
                "in_view": in_view,
            })
        except Exception:
            pass

    for attr_name in sorted(task_env.__dict__.keys()):
        if attr_name.startswith("_") or attr_name in _SKIP_ATTR_NAMES or "clutter" in attr_name.lower():
            continue
        val = task_env.__dict__[attr_name]
        if isinstance(val, (Actor, ArticulationActor)):
            _add_target(attr_name, val)
        elif isinstance(val, (list, tuple)) and val and all(isinstance(x, (Actor, ArticulationActor)) for x in val):
            for idx, item in enumerate(val):
                _add_target(f"{attr_name}[{idx}]", item)

    return {
        "table_z": round(table_z, 4),
        "targets": target_records,
        "clutters": clutter_records,
    }


def _xy_to_cell(x: float, y: float, x_lim=TABLE_X_LIM, y_lim=TABLE_Y_LIM) -> Optional[Tuple[int, int]]:
    if not (x_lim[0] <= x < x_lim[1] and y_lim[0] <= y < y_lim[1]):
        return None
    ix = int(math.floor((x - x_lim[0]) / CELL_SIZE_M))
    iy = int(math.floor((y - y_lim[0]) / CELL_SIZE_M))
    return ix, iy


def _uv_to_cell(u: float, v: float, in_view: bool) -> Optional[Tuple[int, int]]:
    if not in_view or not (0.0 <= u <= 1.0 and 0.0 <= v <= 1.0):
        return None
    iu = min(IMG_GRID_W - 1, int(math.floor(u * IMG_GRID_W)))
    iv = min(IMG_GRID_H - 1, int(math.floor(v * IMG_GRID_H)))
    return iu, iv


def _aabb_xy_dist_cm(a: Sequence[float], b: Sequence[float]) -> float:
    dx = max(0.0, max(a[0] - b[2], b[0] - a[2]))
    dy = max(0.0, max(a[1] - b[3], b[1] - a[3]))
    return math.hypot(dx, dy) * 100.0


def _compute_task_metrics(task_records: List[dict]) -> Dict[str, Any]:
    """Compute the 6 core metrics on a list of successful episode records (each having 'layout')."""
    recs = [r for r in task_records if isinstance(r.get("layout"), dict)]
    n = len(recs)
    if n == 0:
        return {
            "n_eps": 0,
            "n_roles": 0,
            "target_grid_cells": 0.0,
            "target_grid_area_cm2": 0.0,
            "target_entropy_bits": 0.0,
            "target_img_cov_pct": 0.0,
            "workzone_clutter_cov_pct": 0.0,
            "nearest_clutter_dmin_cm": None,
            "near_clutter_10cm_pct": 0.0,
            "front_tall_ep_pct": 0.0,
            "front_tall_mean": 0.0,
        }

    # Group target points by role across episodes
    role_table_cells: Dict[str, Counter] = {}
    role_img_cells: Dict[str, set] = {}

    wz_clutter_cells = set()
    dmin_all_targets: List[float] = []
    eps_with_near10 = 0
    eps_with_front_tall = 0
    front_tall_counts: List[int] = []

    for r in recs:
        lay = r["layout"]
        targets = lay.get("targets", [])
        clutters = lay.get("clutters", [])

        # Target metrics accumulation
        ep_has_near10 = False
        for t in targets:
            role = t["role"]
            c_tbl = _xy_to_cell(t["xy"][0], t["xy"][1])
            role_table_cells.setdefault(role, Counter())
            if c_tbl is not None and t.get("in_view", False):
                role_table_cells[role][c_tbl] += 1

            role_img_cells.setdefault(role, set())
            c_img = _uv_to_cell(t["uv"][0], t["uv"][1], t.get("in_view", False))
            if c_img is not None:
                role_img_cells[role].add(c_img)

            # Nearest clutter AABB-to-AABB distance for this target
            if clutters:
                t_bb = t["aabb_xy"]
                d_min = min(_aabb_xy_dist_cm(t_bb, c["aabb_xy"]) for c in clutters)
                dmin_all_targets.append(d_min)
                if d_min < NEAR_CLUTTER_THRESH_CM:
                    ep_has_near10 = True

        if ep_has_near10:
            eps_with_near10 += 1

        # Clutter workzone & front-tall accumulation
        ft_cnt = 0
        for c in clutters:
            cx, cy = c["xy"]
            c_wz = _xy_to_cell(cx, cy, WORKZONE_X_LIM, WORKZONE_Y_LIM)
            if c_wz is not None:
                wz_clutter_cells.add(c_wz)
            if (
                float(c.get("h", 0.0)) >= TALL_CLUTTER_HEIGHT_M
                and cy < FRONT_CLUTTER_Y_MAX
                and abs(cx) <= FRONT_CLUTTER_X_ABS_MAX
            ):
                ft_cnt += 1
        front_tall_counts.append(ft_cnt)
        if ft_cnt >= 1:
            eps_with_front_tall += 1

    roles = sorted(role_table_cells.keys())
    if roles:
        cells_per_role = [len(role_table_cells[role]) for role in roles]
        ent_per_role = []
        for role in roles:
            cnts = role_table_cells[role]
            tot = sum(cnts.values())
            if tot > 0:
                h = -sum((v / tot) * math.log2(v / tot) for v in cnts.values() if v > 0)
            else:
                h = 0.0
            ent_per_role.append(h)
        img_cov_per_role = [100.0 * len(role_img_cells[role]) / IMG_TOTAL_CELLS for role in roles]

        mean_cells = float(np.mean(cells_per_role))
        mean_ent = float(np.mean(ent_per_role))
        mean_img_cov = float(np.mean(img_cov_per_role))
    else:
        mean_cells = mean_ent = mean_img_cov = 0.0

    wz_cov_pct = 100.0 * len(wz_clutter_cells) / WORKZONE_TOTAL_CELLS
    dmin_med = float(np.median(dmin_all_targets)) if dmin_all_targets else None

    return {
        "n_eps": n,
        "n_roles": len(roles),
        "target_grid_cells": round(mean_cells, 2),
        "target_grid_area_cm2": round(mean_cells * 25.0, 1),
        "target_entropy_bits": round(mean_ent, 3),
        "target_img_cov_pct": round(mean_img_cov, 2),
        "workzone_clutter_cov_pct": round(wz_cov_pct, 2),
        "nearest_clutter_dmin_cm": round(dmin_med, 2) if dmin_med is not None else None,
        "near_clutter_10cm_pct": round(100.0 * eps_with_near10 / n, 1),
        "front_tall_ep_pct": round(100.0 * eps_with_front_tall / n, 1),
        "front_tall_mean": round(float(np.mean(front_tall_counts)), 2),
    }


def _aggregate_macro(rows: List[dict], subset: str, total_tasks: int, missing_layout_eps: int, excluded_tasks: List[str]) -> Dict[str, Any]:
    dmins = [m["nearest_clutter_dmin_cm"] for m in rows if m["nearest_clutter_dmin_cm"] is not None]

    def _avg(key: str, nd: int = 2) -> float:
        return round(float(np.mean([m[key] for m in rows])), nd) if rows else 0.0

    return {
        "subset": subset,
        "total_tasks": total_tasks,
        "tasks_with_eps": sum(1 for m in rows if m["n_eps"] > 0),
        "included_tasks": len(rows),
        "excluded_zero_ep_tasks": excluded_tasks,
        "total_eps": sum(m["n_eps"] for m in rows),
        "missing_layout_eps": missing_layout_eps,
        "target_grid_cells": _avg("target_grid_cells", 2),
        "target_grid_area_cm2": _avg("target_grid_area_cm2", 1),
        "target_entropy_bits": _avg("target_entropy_bits", 3),
        "target_img_cov_pct": _avg("target_img_cov_pct", 2),
        "workzone_clutter_cov_pct": _avg("workzone_clutter_cov_pct", 2),
        "nearest_clutter_dmin_cm": round(float(np.mean(dmins)), 2) if dmins else None,
        "near_clutter_10cm_pct": _avg("near_clutter_10cm_pct", 1),
        "front_tall_ep_pct": _avg("front_tall_ep_pct", 1),
        "front_tall_mean": _avg("front_tall_mean", 2),
    }


def compute_6_metrics(records: List[dict], tasks: Sequence[str], subset: str = "clean") -> Dict[str, Any]:
    assert subset in ("clean", "gen_ok")
    by_task: Dict[str, List[dict]] = {t: [] for t in tasks}
    missing_by_task: Dict[str, int] = {t: 0 for t in tasks}
    for r in records:
        if r.get(subset) and r.get("task") in by_task:
            if isinstance(r.get("layout"), dict):
                by_task[r["task"]].append(r)
            else:
                missing_by_task[r["task"]] += 1

    per_task = []
    for t in tasks:
        m = _compute_task_metrics(by_task[t])
        m["task"] = t
        m["missing_layout_eps"] = missing_by_task[t]
        per_task.append(m)

    active = [m for m in per_task if m["n_eps"] > 0]
    excluded = [m["task"] for m in per_task if m["n_eps"] == 0]
    total_missing = sum(missing_by_task.values())

    macro_active = _aggregate_macro(active, subset, len(tasks), total_missing, excluded)
    macro_all = _aggregate_macro(per_task, subset, len(tasks), total_missing, excluded)
    return {"macro": macro_active, "macro_all_tasks": macro_all, "per_task": per_task}


def format_metrics_table(cov: Dict[str, Any], title: str = "6-Metric Scene Coverage") -> str:
    m = cov["macro"]
    lines = [
        f"\n=== {title} (subset={m['subset']}, active={m['tasks_with_eps']}/{m['total_tasks']}, eps={m['total_eps']}, missing_layout={m['missing_layout_eps']}) ===",
        "| Metric | Macro Avg |",
        "|---|---:|",
        f"| 1. Target 5cm Grid Cov (cells / cm^2) | {m['target_grid_cells']:.2f} ({m['target_grid_area_cm2']:.1f} cm^2) |",
        f"| 2. Target Spatial Entropy (bits) | {m['target_entropy_bits']:.3f} |",
        f"| 3. Target Head-Cam Image Cov (%) | {m['target_img_cov_pct']:.2f}% |",
        f"| 4. Workzone Clutter 5cm Grid Cov (%) | {m['workzone_clutter_cov_pct']:.2f}% |",
        f"| 5. Nearest Clutter d_min (cm) / <10cm (%) | {m['nearest_clutter_dmin_cm']} cm / {m['near_clutter_10cm_pct']:.1f}% |",
        f"| 6. Front-Tall Clutter (>=10cm, y<0) Ep% / Mean | {m['front_tall_ep_pct']:.1f}% / {m['front_tall_mean']:.2f} |",
    ]
    return "\n".join(lines)


def compare_equal_n(sum_a: dict, sum_b: dict, subset_a: str = "clean", subset_b: str = "clean", n_boot: int = 100, seed: int = 0) -> Dict[str, Any]:
    tasks = sorted(set(sum_a["config"]["tasks"]) & set(sum_b["config"]["tasks"]))
    cov_a = compute_6_metrics(sum_a["results"], tasks, subset=subset_a)
    cov_b = compute_6_metrics(sum_b["results"], tasks, subset=subset_b)

    by_a: Dict[str, List[dict]] = {t: [] for t in tasks}
    by_b: Dict[str, List[dict]] = {t: [] for t in tasks}
    for r in sum_a["results"]:
        if r.get(subset_a) and r["task"] in by_a and isinstance(r.get("layout"), dict):
            by_a[r["task"]].append(r)
    for r in sum_b["results"]:
        if r.get(subset_b) and r["task"] in by_b and isinstance(r.get("layout"), dict):
            by_b[r["task"]].append(r)

    paired_tasks = [t for t in tasks if by_a[t] and by_b[t]]
    only_a_tasks = [t for t in tasks if by_a[t] and not by_b[t]]
    only_b_tasks = [t for t in tasks if not by_a[t] and by_b[t]]
    both_zero_tasks = [t for t in tasks if not by_a[t] and not by_b[t]]

    cov_a_paired = compute_6_metrics(sum_a["results"], paired_tasks, subset=subset_a)
    cov_b_paired = compute_6_metrics(sum_b["results"], paired_tasks, subset=subset_b)

    rng = np.random.default_rng(seed)
    keys = [
        "target_grid_cells", "target_grid_area_cm2", "target_entropy_bits",
        "target_img_cov_pct", "workzone_clutter_cov_pct", "nearest_clutter_dmin_cm",
        "near_clutter_10cm_pct", "front_tall_ep_pct", "front_tall_mean",
    ]
    eq_a_tasks, eq_b_tasks = [], []
    for t in paired_tasks:
        la, lb = by_a[t], by_b[t]
        n_eq = min(len(la), len(lb))
        ma_samples, mb_samples = [], []
        for _ in range(n_boot):
            sa = la if len(la) == n_eq else [la[i] for i in rng.choice(len(la), size=n_eq, replace=False)]
            sb = lb if len(lb) == n_eq else [lb[i] for i in rng.choice(len(lb), size=n_eq, replace=False)]
            ma_samples.append(_compute_task_metrics(sa))
            mb_samples.append(_compute_task_metrics(sb))
        for dst, samples in ((eq_a_tasks, ma_samples), (eq_b_tasks, mb_samples)):
            row = {"task": t, "n_eq": n_eq}
            for k in keys:
                vals = [s[k] for s in samples if s[k] is not None]
                row[k] = float(np.mean(vals)) if vals else None
            dst.append(row)

    def _macro_eq(rows):
        out = {"paired_tasks": len(rows), "total_eq_eps": sum(r["n_eq"] for r in rows)}
        for k in keys:
            vals = [r[k] for r in rows if r[k] is not None]
            out[k] = round(float(np.mean(vals)), 3 if "entropy" in k else 2) if vals else None
        return out

    return {
        "alignment": {
            "common_tasks_total": len(tasks),
            "paired_active_tasks": len(paired_tasks),
            "only_a_active_tasks": only_a_tasks,
            "only_b_active_tasks": only_b_tasks,
            "both_zero_tasks": both_zero_tasks,
            "missing_layout_a": cov_a["macro"]["missing_layout_eps"],
            "missing_layout_b": cov_b["macro"]["missing_layout_eps"],
        },
        "fixed_budget_all_common_a": cov_a["macro_all_tasks"],
        "fixed_budget_all_common_b": cov_b["macro_all_tasks"],
        "fixed_budget_paired_a": cov_a_paired["macro"],
        "fixed_budget_paired_b": cov_b_paired["macro"],
        "equal_n_paired_a": _macro_eq(eq_a_tasks),
        "equal_n_paired_b": _macro_eq(eq_b_tasks),
    }


def _backfill_worker(args):
    if args.obstacle_true:
        import Ours.obstacle_true  # noqa: F401
    if args.custom_dr:
        import Ours.custom_dr.true_random_dr as trdr
        assert trdr._PATCHED
        if args.padding is not None:
            import Ours.custom_dr.custom_prohibit_and_clutter as cpac
            orig_rb = cpac.rebuild_per_object_prohibit_areas
            pad_val = float(args.padding)
            cpac.rebuild_per_object_prohibit_areas = lambda te, padding=pad_val: orig_rb(te, padding=pad_val)
            trdr.rebuild_per_object_prohibit_areas = cpac.rebuild_per_object_prohibit_areas

    import envs._base_task as bt_mod
    if not args.obstacle_true:
        orig_gc = bt_mod.Base_Task.get_cluttered_table

        def _obs_gc(self, *a, **kw):
            before = set(self.scene.get_all_actors())
            res = orig_gc(self, *a, **kw)
            self._eval_clutter_entities = [e for e in self.scene.get_all_actors() if e not in before]
            return res

        bt_mod.Base_Task.get_cluttered_table = _obs_gc

    import scripts.collect_data as cd
    from envs._GLOBAL_CONFIGS import CONFIGS_PATH
    from Ours.eval_plan import build_base_args

    jobs = json.loads(args._jobs_json)  # list of [task, [seeds]]
    out_map = {}
    for task_name, seeds in jobs:
        base_args = build_base_args(task_name, args.task_config, args.camera, cd, CONFIGS_PATH)
        base_args["need_plan"] = False
        task_env = cd.class_decorator(task_name)
        t0 = time.time()
        ok = 0
        for s in seeds:
            try:
                ra = copy.deepcopy(base_args)
                task_env._eval_clutter_entities = []
                task_env.setup_demo(now_ep_num=0, seed=s, **ra)
                out_map[f"{task_name}::{s}"] = extract_scene_layout(task_env)
                ok += 1
            except Exception:
                pass
            finally:
                try:
                    task_env.close_env()
                except Exception:
                    pass
        print(f"[GPU {args._gpu}] BACKFILL {task_name}: {ok}/{len(seeds)} layouts ({time.time()-t0:.1f}s)", flush=True)

    with open(args._out, "w", encoding="utf-8") as f:
        json.dump(out_map, f, ensure_ascii=False)


def _run_backfill(args):
    os.chdir(REPO_ROOT)
    with open(args.summary, "r", encoding="utf-8") as f:
        data = json.load(f)
    cfg = data["config"]
    tasks = cfg["tasks"]
    custom_dr = cfg.get("custom_dr", False) if args.custom_dr is None else args.custom_dr
    obstacle_true = cfg.get("obstacle_true", False) if args.obstacle_true is None else args.obstacle_true
    task_config = cfg.get("task_config", "demo_randomized")
    camera = cfg.get("camera", "Large_D435")
    padding = cfg.get("padding", None)

    # Guard against reconstructing historical runs (e.g. v0_naive/v1_reach) with newer DR/stability rules
    if not args.force and custom_dr:
        import Ours.custom_dr.true_random_dr as trdr
        import Ours.custom_dr.custom_prohibit_and_clutter as cpac
        aw = cfg.get("arm_workspace") or {}
        if aw:
            cur_td = float(getattr(trdr, "ARM_REACH_R_MAX_TOPDOWN", getattr(trdr, "ARM_REACH_R_MAX", 0.50)))
            cur_hz = float(getattr(trdr, "ARM_REACH_R_MAX_HORIZ", cur_td))
            exp_td = float(aw.get("reach_r_max_topdown", aw.get("reach_r_max", cur_td)))
            exp_hz = float(aw.get("reach_r_max_horiz", exp_td))
            if abs(exp_td - cur_td) > 1e-6 or abs(exp_hz - cur_hz) > 1e-6:
                raise RuntimeError(
                    f"Backfill blocked: summary arm_workspace={aw} does not match current custom_dr "
                    f"(R_TOPDOWN={cur_td}, R_HORIZ={cur_hz}). "
                    f"Run backfill in an isolated checkout of that exact commit, or pass --force."
                )
        tot = data.get("total") or {}
        unst_rate = float(tot.get("unstable", 0)) / max(1, int(tot.get("attempts", 1)))
        if obstacle_true and hasattr(cpac, "spawn_additional_cluttered_objects") and unst_rate > 0.12:
            raise RuntimeError(
                f"Backfill blocked: summary unstable rate is {unst_rate:.1%} (>12%), indicating a pre-1B historical run "
                f"(e.g. v1_reach), while current code has Option 1B clutter refill enabled. "
                f"Run backfill in an isolated checkout of that exact commit, or pass --force."
            )

    by_task: Dict[str, List[int]] = {}
    for r in data["results"]:
        if (r.get("gen_ok") or r.get("clean")) and not isinstance(r.get("layout"), dict):
            by_task.setdefault(r["task"], []).append(int(r["seed"]))

    gpus = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    task_items = sorted(by_task.items(), key=lambda kv: -len(kv[1]))
    buckets = {g: [] for g in gpus}
    loads = {g: 0 for g in gpus}
    for t, seeds in task_items:
        g = min(gpus, key=lambda gid: loads[gid])
        buckets[g].append([t, sorted(seeds)])
        loads[g] += len(seeds)

    tmp_dir = os.path.dirname(os.path.abspath(args.summary))
    procs, out_files = [], []
    t0 = time.time()
    for g, jlist in buckets.items():
        if not jlist:
            continue
        of = os.path.join(tmp_dir, f"_backfill_gpu{g}.json")
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(g)
        env["PYTHONUNBUFFERED"] = "1"
        cmd = [
            sys.executable, os.path.abspath(__file__), "backfill-worker",
            "--_gpu", str(g), "--_jobs_json", json.dumps(jlist), "--_out", of,
            "--task_config", task_config, "--camera", camera,
        ]
        if custom_dr:
            cmd.append("--custom_dr")
        if obstacle_true:
            cmd.append("--obstacle_true")
        if padding is not None:
            cmd.extend(["--padding", str(padding)])
        procs.append((g, subprocess.Popen(cmd, cwd=REPO_ROOT, env=env)))
        out_files.append(of)

    for g, p in procs:
        rc = p.wait()
        if rc != 0:
            raise RuntimeError(f"Backfill GPU {g} failed with rc={rc}")

    merged_layouts = {}
    for of in out_files:
        if os.path.isfile(of):
            merged_layouts.update(json.load(open(of, "r", encoding="utf-8")))
            os.remove(of)

    filled = 0
    for r in data["results"]:
        k = f"{r['task']}::{r['seed']}"
        if k in merged_layouts:
            r["layout"] = merged_layouts[k]
            filled += 1

    data["coverage_clean"] = compute_6_metrics(data["results"], tasks, subset="clean")
    data["coverage_gen_ok"] = compute_6_metrics(data["results"], tasks, subset="gen_ok")
    with open(args.summary, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"[BACKFILL DONE] filled={filled} layouts in {time.time()-t0:.1f}s -> {args.summary}")
    print(format_metrics_table(data["coverage_clean"], "Backfilled Clean Coverage"))


def main():
    ap = argparse.ArgumentParser(description="Unified 6-metric scene coverage tool.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_bf = sub.add_parser("backfill", help="Plan-free backfill of layout & 6 metrics into an existing summary.json")
    p_bf.add_argument("--summary", required=True)
    p_bf.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    p_bf.add_argument("--custom_dr", type=int, default=None)
    p_bf.add_argument("--obstacle_true", type=int, default=None)
    p_bf.add_argument("--force", action="store_true", help="Override historical-version safety check")

    p_bw = sub.add_parser("backfill-worker", help=argparse.SUPPRESS)
    p_bw.add_argument("--_gpu", type=int, required=True)
    p_bw.add_argument("--_jobs_json", required=True)
    p_bw.add_argument("--_out", required=True)
    p_bw.add_argument("--task_config", default="demo_randomized")
    p_bw.add_argument("--camera", default="Large_D435")
    p_bw.add_argument("--custom_dr", action="store_true")
    p_bw.add_argument("--obstacle_true", action="store_true")
    p_bw.add_argument("--padding", type=float, default=None)

    p_cmp = sub.add_parser("compare", help="Compare two summary.json files (Fixed-Budget & Equal-N Bootstrap)")
    p_cmp.add_argument("--a", required=True, help="First summary.json (e.g. Official Stock)")
    p_cmp.add_argument("--b", required=True, help="Second summary.json (e.g. Ours v2_stable)")
    p_cmp.add_argument("--subset_a", default="clean", choices=["clean", "gen_ok"])
    p_cmp.add_argument("--subset_b", default="clean", choices=["clean", "gen_ok"])
    p_cmp.add_argument("--n_boot", type=int, default=100)

    args = ap.parse_args()
    if args.cmd == "backfill":
        _run_backfill(args)
    elif args.cmd == "backfill-worker":
        _backfill_worker(args)
    elif args.cmd == "compare":
        sa = json.load(open(args.a, "r", encoding="utf-8"))
        sb = json.load(open(args.b, "r", encoding="utf-8"))
        res = compare_equal_n(sa, sb, subset_a=args.subset_a, subset_b=args.subset_b, n_boot=args.n_boot)
        print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
