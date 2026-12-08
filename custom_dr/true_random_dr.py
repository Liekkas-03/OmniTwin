import ast
import functools
import importlib
import inspect
import math
import os
import sys
import xml.etree.ElementTree as ET
import yaml
import numpy as np
import sapien.core as sapien

REPO_ROOT = "/data2/cwd/rt_project/RoboTwin"
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import envs._base_task as _base_task_mod
import envs.utils as _utils_mod
_create_actor_mod = importlib.import_module("envs.utils.create_actor")
_rand_create_actor_mod = importlib.import_module("envs.utils.rand_create_actor")

from Ours.custom_dr.custom_prohibit_and_clutter import (
    TABLE_HALF_X,
    TABLE_HALF_Y,
    custom_add_prohibit_area,
    custom_get_cluttered_table,
    get_actor_world_xy_aabb,
    rebuild_per_object_prohibit_areas,
)
from Ours.custom_dr.expert_graph import get_task_expert_graph

_PATCHED = False
_ACTIVE_TASK_ENV = None

_ORIG_RAND_POSE = _rand_create_actor_mod.rand_pose
_ORIG_CREATORS = {
    "create_actor": _create_actor_mod.create_actor,
    "create_box": _create_actor_mod.create_box,
    "create_obj": _create_actor_mod.create_obj,
    "create_glb": _create_actor_mod.create_glb,
    "create_urdf_obj": _create_actor_mod.create_urdf_obj,
    "create_sapien_urdf_obj": _create_actor_mod.create_sapien_urdf_obj,
    "create_visual_box": _create_actor_mod.create_visual_box,
}

# Match original 50-episode demo resolution (640x480 Large_D435 for head & wrist)
DEFAULT_CAMERA_TYPE = "Large_D435"
CAMERA_BORDER_MARGIN = 0.04

# Unified wrist-angle reach parameters (directly measured RoboTwin benchmark medians, zero task tuning):
#   - GRASP_OBJ_Z_M   : median contact height above table across all 368 graspable RoboTwin assets (6.2 cm)
#   - PRE_GRASP_DIS_M : median grasp_actor(pre_grasp_dis) across all 50 RoboTwin tasks (8.0 cm)
DEFAULT_TABLE_Z = 0.741
GRASP_OBJ_Z_M = 0.062
PRE_GRASP_DIS_M = 0.080
ARM_MIDLINE_MARGIN = 0.02


def _compute_urdf_arm_geometry(embodiment_dir: str, table_z: float = DEFAULT_TABLE_Z):
    """Derive shoulder coordinates and two-tier reach (R_top, R_side) directly from URDF + config.yml."""
    cfg_path = os.path.join(embodiment_dir, "config.yml")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    urdf_rel = cfg.get("urdf_path", "")
    urdf_path = os.path.normpath(os.path.join(embodiment_dir, urdf_rel))
    gripper_bias = float(cfg.get("gripper_bias", 0.12))
    arm_joint_lists = cfg.get("arm_joints_name") or []

    root = ET.parse(urdf_path).getroot()
    joints = {}
    child_to_joint = {}
    for j in root.findall("joint"):
        jname = j.attrib.get("name", "")
        orig = j.find("origin")
        xyz = np.fromstring(orig.attrib.get("xyz", "0 0 0"), sep=" ") if orig is not None else np.zeros(3)
        par = j.find("parent").attrib.get("link", "") if j.find("parent") is not None else ""
        chd = j.find("child").attrib.get("link", "") if j.find("child") is not None else ""
        joints[jname] = (par, chd, xyz)
        if chd:
            child_to_joint[chd] = jname

    # Robot base pose in world frame (robot_pose = [[x, y, z, qw, qx, qy, qz]])
    rpose = (cfg.get("robot_pose") or [[0.0, -0.65, 0.0, 0.70710678, 0.0, 0.0, 0.70710678]])[0]
    base_xyz = np.array(rpose[:3], dtype=float)
    qw, qx, qy, qz = [float(v) for v in rpose[3:7]]
    qn = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz) or 1.0
    qw, qx, qy, qz = qw / qn, qx / qn, qy / qn, qz / qn
    R_base = np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ], dtype=float)

    def _chain_to_root_xyz(start_joint_name: str) -> np.ndarray:
        pos = np.zeros(3, dtype=float)
        cur = start_joint_name
        seen = set()
        while cur and cur in joints and cur not in seen:
            seen.add(cur)
            par, _, xyz = joints[cur]
            pos = pos + xyz
            cur = child_to_joint.get(par)
        return pos

    # Extract shoulder world XY for left & right arms
    shoulders_xy = []
    for jlist in arm_joint_lists[:2]:
        if jlist and jlist[0] in joints:
            p_local = _chain_to_root_xyz(jlist[0])
            p_world = base_xyz + R_base @ p_local
            shoulders_xy.append((round(float(p_world[0]), 4), round(float(p_world[1]), 4)))

    # Extract link lengths from primary arm joint chain [j1, j2, j3, j4, j5, j6]
    jlist = arm_joint_lists[0]
    j1_xyz = _chain_to_root_xyz(jlist[0])
    # Shoulder pitch height above table (through j2)
    j2_xyz = joints[jlist[1]][2]
    z_sh = float((base_xyz + R_base @ (j1_xyz + j2_xyz))[2])
    h_sh = z_sh - float(table_z)

    # L0: shoulder yaw-to-pitch horizontal offset
    l0 = float(math.hypot(j2_xyz[0], j2_xyz[1]))
    # L12: upper arm + forearm total length (j3 + j4)
    l1 = float(np.linalg.norm(joints[jlist[2]][2]))
    l2 = float(np.linalg.norm(joints[jlist[3]][2]))
    l12 = l1 + l2
    # L_ee: wrist center to gripper tip (net wrist vector j5..j_end + gripper_bias)
    wrist_vec = np.zeros(3, dtype=float)
    for jn in jlist[4:]:
        wrist_vec = wrist_vec + joints[jn][2]
    l_ee = float(np.linalg.norm(wrist_vec)) + gripper_bias

    # Unified closed-form wrist-angle reach R(theta):
    #   R(theta) = L0 + sqrt(L12^2 - (h_obj + (L_ee + d_pre)*sin(theta) - h_sh)^2) + 0.5 * L_ee * cos(theta)
    def _eval_r(sin_theta: float) -> float:
        st = max(0.0, min(1.0, float(sin_theta)))
        ct = math.sqrt(max(0.0, 1.0 - st * st))
        dz = (GRASP_OBJ_Z_M + (l_ee + PRE_GRASP_DIS_M) * st) - h_sh
        return float(l0 + math.sqrt(max(0.0, l12 * l12 - dz * dz)) + 0.5 * l_ee * ct)

    r_top = _eval_r(1.0)
    r_side = _eval_r(0.0)

    return {
        "left_shoulder_xy": shoulders_xy[0] if len(shoulders_xy) > 0 else (-0.297, -0.420),
        "right_shoulder_xy": shoulders_xy[1] if len(shoulders_xy) > 1 else (0.306, -0.419),
        "h_sh": h_sh,
        "l0": l0,
        "l12": l12,
        "l_ee": l_ee,
        "r_top": float(r_top),
        "r_side": float(r_side),
    }


_DEFAULT_ARM_GEOM = _compute_urdf_arm_geometry(
    os.path.join(REPO_ROOT, "assets", "embodiments", "aloha-agilex")
)
ARM_LEFT_SHOULDER_XY = _DEFAULT_ARM_GEOM["left_shoulder_xy"]
ARM_RIGHT_SHOULDER_XY = _DEFAULT_ARM_GEOM["right_shoulder_xy"]
ARM_REACH_R_MAX_TOPDOWN = _DEFAULT_ARM_GEOM["r_top"]
ARM_REACH_R_MAX_HORIZ = _DEFAULT_ARM_GEOM["r_side"]


def _reach_from_down_comp(down_comp: float, geom: dict = _DEFAULT_ARM_GEOM) -> float:
    """Unified wrist-angle reach formula R(theta) with sin(theta) = down_comp."""
    st = max(0.0, min(1.0, float(down_comp)))
    ct = math.sqrt(max(0.0, 1.0 - st * st))
    dz = (GRASP_OBJ_Z_M + (geom["l_ee"] + PRE_GRASP_DIS_M) * st) - geom["h_sh"]
    return float(
        geom["l0"]
        + math.sqrt(max(0.0, geom["l12"] * geom["l12"] - dz * dz))
        + 0.5 * geom["l_ee"] * ct
    )
BULKY_FIXED_MIN_DEPTH_M = 0.16
BULKY_FIXED_MIN_HEIGHT_M = 0.15

_CAMERA_CONFIG_CACHE = None


def _load_camera_configs():
    global _CAMERA_CONFIG_CACHE
    if _CAMERA_CONFIG_CACHE is None:
        cfg_path = os.path.join(REPO_ROOT, "env_cfg", "task_config", "_camera_config.yml")
        with open(cfg_path, "r", encoding="utf-8") as f:
            _CAMERA_CONFIG_CACHE = yaml.safe_load(f) or {}
    return _CAMERA_CONFIG_CACHE


def _get_head_camera_frustum(task_env):
    """Return (C, fwd, right, up, tan_x, tan_y) of the active head_camera in world space."""
    pos = np.array([-0.032, -0.45, 1.35], dtype=float)
    fwd = np.array([0.0, 0.6, -0.8], dtype=float)
    left = np.array([-1.0, 0.0, 0.0], dtype=float)
    cam_type = DEFAULT_CAMERA_TYPE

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


def _point_in_camera_view(pt, frustum, border_margin: float = CAMERA_BORDER_MARGIN) -> bool:
    C, fwd, right, up, tan_x, tan_y = frustum
    v = np.asarray(pt, dtype=float) - C
    depth = float(np.dot(v, fwd))
    if depth <= 0.1:
        return False
    limit = 1.0 - border_margin
    nx = float(np.dot(v, right)) / (depth * tan_x)
    ny = float(np.dot(v, up)) / (depth * tan_y)
    return abs(nx) <= limit and abs(ny) <= limit


def _actor_in_camera_view(aabb, z_span, frustum, border_margin: float = CAMERA_BORDER_MARGIN) -> bool:
    x0, y0, x1, y1 = aabb
    z_min, z_max = z_span
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    cz = 0.5 * (z_min + z_max)
    check_pts = [
        (cx, cy, cz),
        (x0, y0, z_min),
        (x0, y1, z_min),
        (x1, y0, z_min),
        (x1, y1, z_min),
    ]
    return all(_point_in_camera_view(pt, frustum, border_margin=border_margin) for pt in check_pts)


def _camera_near_y(frustum, z_val: float = 0.741, border_margin: float = CAMERA_BORDER_MARGIN) -> float:
    """Exact near-edge y where the bottom of head_camera frustum intersects plane z=z_val."""
    C, fwd, _, up, _, tan_y = frustum
    limit = 1.0 - border_margin
    d = fwd - limit * tan_y * up
    if abs(d[2]) < 1e-6:
        return -TABLE_HALF_Y
    t = (z_val - C[2]) / d[2]
    return float(C[1] + t * d[1])


def _estimate_actor_reach_rmax(actor) -> float:
    """Estimate safe shoulder reach R_max from actor's world-space grasp approach vectors.

    In RoboTwin (envs/_base_task.py:get_grasp_pose), gripper +x approach vector in world frame is
    -contact_matrix[:3, 1]. Vertical top-down grasps (down_comp ~ 1) have IK limit ~0.50m (with +14cm lift),
    whereas horizontal/angled grasps (down_comp ~ 0) extend up to ~0.76m (capped at 0.66m with 10cm margin).
    """
    if not hasattr(actor, "iter_contact_points"):
        return ARM_REACH_R_MAX_TOPDOWN
    downs = []
    try:
        for _, mat in actor.iter_contact_points("matrix"):
            arr = np.asarray(mat, dtype=float)
            if arr.shape == (4, 4):
                app = -arr[:3, 1]
                n = float(np.linalg.norm(app))
                if n > 1e-6:
                    downs.append(max(0.0, float(-app[2] / n)))
    except Exception:
        return ARM_REACH_R_MAX_TOPDOWN
    if not downs:
        return ARM_REACH_R_MAX_TOPDOWN
    down_med = float(np.median(downs))
    return _reach_from_down_comp(down_med)


def _proposal_xy_bounds(x_mode: str, r_max: float, contact_y_offset: float = 0.0):
    """Exact mathematical bounding box enclosing F_AST(W_L(r_max), W_R(r_max)) for fast rejection sampling."""
    lx, ly = ARM_LEFT_SHOULDER_XY
    rx, ry = ARM_RIGHT_SHOULDER_XY
    if x_mode == "left":
        px_lo, px_hi = lx - r_max, -ARM_MIDLINE_MARGIN
        py_hi = ly + r_max + contact_y_offset
    elif x_mode == "right":
        px_lo, px_hi = ARM_MIDLINE_MARGIN, rx + r_max
        py_hi = ry + r_max + contact_y_offset
    elif x_mode == "center":
        px_lo, px_hi = rx - r_max, lx + r_max
        py_hi = min(ly, ry) + r_max + contact_y_offset
    else:
        px_lo, px_hi = lx - r_max, rx + r_max
        py_hi = max(ly, ry) + r_max + contact_y_offset
    return (px_lo, px_hi), (-TABLE_HALF_Y, py_hi)


def _arm_reach_flags(x: float, y_eff: float, r_max: float = ARM_REACH_R_MAX_TOPDOWN):
    r_max2 = r_max * r_max
    d_left2 = (x - ARM_LEFT_SHOULDER_XY[0]) ** 2 + (y_eff - ARM_LEFT_SHOULDER_XY[1]) ** 2
    d_right2 = (x - ARM_RIGHT_SHOULDER_XY[0]) ** 2 + (y_eff - ARM_RIGHT_SHOULDER_XY[1]) ** 2
    return (d_left2 <= r_max2), (d_right2 <= r_max2)


def _point_in_arm_workspace(
    x: float,
    y: float,
    x_mode: str = "full",
    r_max: float = ARM_REACH_R_MAX_TOPDOWN,
    contact_y_offset: float = 0.0,
    y_min_override=None,
) -> bool:
    if x_mode == "left" and x > -ARM_MIDLINE_MARGIN:
        return False
    if x_mode == "right" and x < ARM_MIDLINE_MARGIN:
        return False
    if y_min_override is not None and y < y_min_override:
        return False
    y_eff = y - contact_y_offset

    left_ok, right_ok = _arm_reach_flags(x, y_eff, r_max=r_max)
    if x_mode == "left":
        return left_ok
    if x_mode == "right":
        return right_ok
    if x_mode == "center":
        return left_ok and right_ok
    return left_ok or right_ok


def _sample_xy_in_camera_view(
    task_env,
    z_val: float,
    pad_x: float = 0.03,
    pad_y: float = 0.03,
    x_mode: str = "full",
    r_max: float = ARM_REACH_R_MAX_TOPDOWN,
    contact_y_offset: float = 0.0,
    max_tries: int = 300,
):
    tx, ty = getattr(task_env, "table_xy_bias", [0.0, 0.0])
    frustum = _get_head_camera_frustum(task_env)
    (px_lo, px_hi), (py_lo, py_hi) = _proposal_xy_bounds(x_mode, r_max, contact_y_offset=contact_y_offset)
    cam_y_near = _camera_near_y(frustum, z_val=z_val)
    x_lo = max(-TABLE_HALF_X + tx + pad_x, px_lo)
    x_hi = min(TABLE_HALF_X + tx - pad_x, px_hi)
    y_lo = max(-TABLE_HALF_Y + ty + pad_y, py_lo, cam_y_near)
    y_hi = min(TABLE_HALF_Y + ty - pad_y, py_hi)
    if x_lo > x_hi:
        x_lo = x_hi = 0.0
    if y_lo > y_hi:
        y_lo = y_hi = -0.08

    for _ in range(max_tries):
        x = float(np.random.uniform(x_lo, x_hi))
        y = float(np.random.uniform(y_lo, y_hi))
        if _point_in_arm_workspace(
            x, y, x_mode=x_mode, r_max=r_max, contact_y_offset=contact_y_offset
        ) and _point_in_camera_view((x, y, z_val), frustum):
            return x, y

    return 0.5 * (x_lo + x_hi), 0.5 * (y_lo + y_hi)


def _boxes_overlap_xy(a, b) -> bool:
    return not (a[2] <= b[0] or a[0] >= b[2] or a[3] <= b[1] or a[1] >= b[3])


def _set_actor_xy(actor, nx: float, ny: float):
    cur_pose = actor.get_pose()
    new_pose = sapien.Pose([nx, ny, float(cur_pose.p[2])], cur_pose.q)
    raw = getattr(actor, "actor", actor)
    if hasattr(raw, "set_root_pose"):
        raw.set_root_pose(new_pose)
    else:
        raw.set_pose(new_pose)


def _infer_caller_attr(task_env, graph: dict):
    """Find self.<attr> name being assigned at the call site inside task_env.load_actors()."""
    line_to_attr = graph.get("line_to_attr") or {}
    if not line_to_attr:
        return None
    f = inspect.currentframe()
    try:
        for _ in range(10):
            if f is None:
                break
            if f.f_code.co_name == "load_actors" and f.f_locals.get("self") is task_env:
                return line_to_attr.get(f.f_lineno)
            f = f.f_back
    finally:
        del f
    return None


def _resolve_zone_from_expert_graph(task_env, attr: str, graph: dict) -> str:
    """Resolve one of the 4 dual-arm topology zones (left/right/center/full) from AST + live state."""
    if not attr:
        return "full"

    raw_region = graph.get("attr_region", {}).get(attr, "full")
    placed = getattr(task_env, "_custom_placed_attr_xy", {})

    # 1. Resolve instance-level self.arm_tag or self.<flag> ternary (set in load_actors);
    # if self.arm_tag is not yet set (assigned later in play_once), fall through to Step 4 same_arm_pairs.
    if raw_region == "self_arm_tag":
        arm_s = str(getattr(task_env, "arm_tag", "")).lower()
        if arm_s in ("left", "right"):
            return arm_s
    if raw_region == "self_arm_tag_opposite":
        arm_s = str(getattr(task_env, "arm_tag", "")).lower()
        if arm_s in ("left", "right"):
            return {"left": "right", "right": "left"}[arm_s]
    if raw_region.startswith("self_cond:"):
        _, flag, op, val_s, t_arm, f_arm = raw_region.split(":", 5)
        if hasattr(task_env, flag):
            cur = getattr(task_env, flag)
            try:
                rhs = ast.literal_eval(val_s)
                ops = {
                    "==": cur == rhs, "!=": cur != rhs,
                    ">": cur > rhs, "<": cur < rhs,
                    ">=": cur >= rhs, "<=": cur <= rhs,
                }
                return t_arm if ops[op] else f_arm
            except Exception:
                pass
        return "center"

    # 2. Resolve dynamic opposite-arm handover destination (e.g., handover_block.target_box)
    if raw_region == "dynamic_x_opposite":
        for a, b in graph.get("opposite_pairs", []):
            partner = b if a == attr else (a if b == attr else None)
            if partner and partner in placed:
                px, _ = placed[partner]
                return "right" if px < 0 else "left"
        return "center"

    # 3. Direct 4-zone static/dual-arm topology
    if raw_region in ("left", "right", "center"):
        return raw_region

    # 4. Dynamic "full" actor with an already-placed same-arm partner -> match partner's executing arm side
    opp_set = {tuple(sorted(p)) for p in graph.get("opposite_pairs", [])}
    attr_regions = graph.get("attr_region", {})
    for a, b in graph.get("same_arm_pairs", []):
        partner = b if a == attr else (a if b == attr else None)
        if partner and partner in placed:
            if tuple(sorted((attr, partner))) in opp_set:
                continue
            if attr_regions.get(partner) == "center":
                continue
            px, _ = placed[partner]
            return "left" if px < 0.0 else "right"

    return "full"


def _custom_rand_pose(
    xlim=None,
    ylim=None,
    zlim=[0.741],
    ylim_prop=False,
    rotate_rand=False,
    rotate_lim=[0, 0, 0],
    qpos=[1, 0, 0, 0],
    region: str = None,
) -> sapien.Pose:
    """Sampling entry compatible with legacy calls AND zero-xlim/ylim new tasks."""
    task_env = _ACTIVE_TASK_ENV
    if task_env is not None and getattr(task_env, "_in_custom_load_actors", False):
        z_sample = float(zlim[0]) if len(zlim) < 2 else float(np.random.uniform(zlim[0], zlim[1]))
        # Provisional spread inside workspace so legacy load_actors() overlap loops terminate on 1st try;
        # final region-constrained placement happens in _wrap_creator using play_once() AST graph.
        x, y = _sample_xy_in_camera_view(
            task_env,
            z_val=z_sample,
            pad_x=0.03,
            pad_y=0.03,
            x_mode=region if region in ("left", "right", "center", "full") else "full",
        )
        pose = _ORIG_RAND_POSE(
            xlim=[x, x],
            ylim=[y, y],
            zlim=[z_sample, z_sample],
            ylim_prop=False,
            rotate_rand=rotate_rand,
            rotate_lim=rotate_lim,
            qpos=qpos,
        )
        if not hasattr(task_env, "_custom_rand_pose_records"):
            task_env._custom_rand_pose_records = []
        task_env._custom_rand_pose_records.append((float(pose.p[0]), float(pose.p[1]), region, bool(rotate_rand)))
        return pose

    if xlim is None:
        xlim = [-TABLE_HALF_X + 0.05, TABLE_HALF_X - 0.05]
    if ylim is None:
        ylim = [-TABLE_HALF_Y + 0.05, TABLE_HALF_Y - 0.05]
    return _ORIG_RAND_POSE(
        xlim=xlim,
        ylim=ylim,
        zlim=zlim,
        ylim_prop=ylim_prop,
        rotate_rand=rotate_rand,
        rotate_lim=rotate_lim,
        qpos=qpos,
    )


def _match_rand_pose_record(task_env, x: float, y: float):
    for rx, ry, region, rot_rand in reversed(getattr(task_env, "_custom_rand_pose_records", [])):
        if abs(rx - x) < 1e-4 and abs(ry - y) < 1e-4:
            return True, region, rot_rand
    return False, None, False


def _wrap_creator(fn_name: str, orig_fn):
    @functools.wraps(orig_fn)
    def _wrapped(*args, **kwargs):
        actor = orig_fn(*args, **kwargs)
        if actor is None:
            return None

        if fn_name == "create_box":
            half_size = kwargs.get("half_size", args[2] if len(args) > 2 else None)
            if half_size is not None:
                actor._custom_half_extents = np.array(half_size, dtype=float)

        task_env = _ACTIVE_TASK_ENV
        if task_env is None or not getattr(task_env, "_in_custom_load_actors", False):
            return actor

        cur_p = actor.get_pose().p
        came_from_rand_pose, explicit_region, came_from_rotate_rand = _match_rand_pose_record(
            task_env, float(cur_p[0]), float(cur_p[1])
        )

        # Preserve fixed-pose static environment actors (e.g., floor dustbin z~0, fixed pads)
        if bool(kwargs.get("is_static", False)) and not came_from_rand_pose:
            if float(cur_p[2]) >= 0.30:
                aabb, _, _, (z_min, z_max) = get_actor_world_xy_aabb(actor, padding=0.015)
                task_env._custom_target_actors.append(actor)
                task_env._custom_target_records.append((aabb, (z_min, z_max)))
            return actor

        tx, ty = getattr(task_env, "table_xy_bias", [0.0, 0.0])
        frustum = _get_head_camera_frustum(task_env)
        padding = 0.015
        aabb, (cx, cy, _), _, (z_min, z_max) = get_actor_world_xy_aabb(actor, padding=padding)

        graph = get_task_expert_graph(type(task_env))
        attr = _infer_caller_attr(task_env, graph)
        depth_y = (aabb[3] - aabb[1]) - 2.0 * padding
        height_z = z_max - z_min
        is_rotatable = bool(kwargs.get("rotate_rand", False)) or came_from_rotate_rand
        is_bulky_fixed = (
            (bool(kwargs.get("fix_root_link", False)) or (attr in graph.get("fixed_base_attrs", set())))
            and (not is_rotatable)
            and depth_y >= BULKY_FIXED_MIN_DEPTH_M
            and height_z >= BULKY_FIXED_MIN_HEIGHT_M
        )
        if explicit_region in ("left", "right", "center", "full"):
            x_mode = explicit_region
        else:
            x_mode = _resolve_zone_from_expert_graph(task_env, attr, graph)

        hx = 0.5 * (aabb[2] - aabb[0])
        hy = 0.5 * (aabb[3] - aabb[1])
        r_max = _estimate_actor_reach_rmax(actor)
        cam_y_near = _camera_near_y(frustum, z_val=z_min)
        if is_bulky_fixed:
            # Align bulky fixed appliance front contact face & 90-deg door opening sweep to physical workspace
            width_x = (aabb[2] - aabb[0]) - 2.0 * padding
            contact_y_offset = depth_y
            # Door swing pulls back toward robot, so keep front face within conservative top-down reach
            r_max = min(r_max, ARM_REACH_R_MAX_TOPDOWN)
            (px_lo, px_hi), (_, py_hi) = _proposal_xy_bounds(x_mode, r_max, contact_y_offset=contact_y_offset)
            y_min_sweep = max(-TABLE_HALF_Y + ty + hy, cam_y_near + 0.5 * depth_y + width_x)
            min_x = max(-TABLE_HALF_X + tx + hx, px_lo)
            max_x = min(TABLE_HALF_X + tx - hx, px_hi)
            min_y = y_min_sweep
            max_y = min(TABLE_HALF_Y + ty - hy, py_hi)
            if min_y > max_y:
                min_y = max_y = min(TABLE_HALF_Y + ty - hy, py_hi)
        else:
            contact_y_offset = 0.0
            y_min_sweep = None
            (px_lo, px_hi), (_, py_hi) = _proposal_xy_bounds(x_mode, r_max, contact_y_offset=0.0)
            min_x = max(-TABLE_HALF_X + tx + hx, px_lo)
            max_x = min(TABLE_HALF_X + tx - hx, px_hi)
            min_y = max(-TABLE_HALF_Y + ty + hy, cam_y_near)
            max_y = min(TABLE_HALF_Y + ty - hy, py_hi)

        def _is_valid(cand_aabb, cand_z_span, border_margin=CAMERA_BORDER_MARGIN):
            if cand_aabb[0] < -TABLE_HALF_X + tx or cand_aabb[2] > TABLE_HALF_X + tx:
                return False
            cand_cx = 0.5 * (cand_aabb[0] + cand_aabb[2])
            cand_cy = 0.5 * (cand_aabb[1] + cand_aabb[3])
            if is_bulky_fixed:
                if cand_aabb[1] < -TABLE_HALF_Y + ty or cand_cy > TABLE_HALF_Y + ty:
                    return False
            else:
                if cand_aabb[1] < -TABLE_HALF_Y + ty or cand_aabb[3] > TABLE_HALF_Y + ty:
                    return False
            if not _point_in_arm_workspace(
                cand_cx,
                cand_cy,
                x_mode=x_mode,
                r_max=r_max,
                contact_y_offset=contact_y_offset,
                y_min_override=y_min_sweep,
            ):
                return False
            if not _actor_in_camera_view(cand_aabb, cand_z_span, frustum, border_margin=border_margin):
                return False
            for prev_box, prev_z in task_env._custom_target_records:
                # Only resolve collision if Z spans overlap (allows vertical stacking if any)
                if cand_z_span[1] > prev_z[0] + 0.005 and prev_z[1] > cand_z_span[0] + 0.005:
                    if _boxes_overlap_xy(cand_aabb, prev_box):
                        return False
            return True

        need_resample = (not came_from_rand_pose) or (not _is_valid(aabb, (z_min, z_max)))

        def _no_target_overlap(cand_aabb, cand_z_span):
            for prev_box, prev_z in task_env._custom_target_records:
                if cand_z_span[1] > prev_z[0] + 0.005 and prev_z[1] > cand_z_span[0] + 0.005:
                    if _boxes_overlap_xy(cand_aabb, prev_box):
                        return False
            return True

        if need_resample:
            orig_x, orig_y = float(cur_p[0]), float(cur_p[1])
            dx_off = cx - orig_x
            dy_off = cy - orig_y
            placed = False
            if min_x <= max_x and min_y <= max_y:
                for _ in range(300):
                    nx = float(np.random.uniform(min_x, max_x)) - dx_off
                    ny = float(np.random.uniform(min_y, max_y)) - dy_off
                    _set_actor_xy(actor, nx, ny)
                    cand_aabb, _, _, cand_z = get_actor_world_xy_aabb(actor, padding=padding)
                    if _is_valid(cand_aabb, cand_z):
                        aabb = cand_aabb
                        z_min, z_max = cand_z
                        placed = True
                        break
                # Relax border margin slightly for very large actors if 300 tries didn't fit
                if not placed:
                    for _ in range(150):
                        nx = float(np.random.uniform(min_x, max_x)) - dx_off
                        ny = float(np.random.uniform(min_y, max_y)) - dy_off
                        _set_actor_xy(actor, nx, ny)
                        cand_aabb, _, _, cand_z = get_actor_world_xy_aabb(actor, padding=padding)
                        if _is_valid(cand_aabb, cand_z, border_margin=0.0):
                            aabb = cand_aabb
                            z_min, z_max = cand_z
                            placed = True
                            break
            # Safety fallback: widen x slightly within tabletop/reach envelope but NEVER leave overlapping another target
            if not placed:
                (full_x_lo, full_x_hi), (_, full_y_hi) = _proposal_xy_bounds(
                    "full", r_max, contact_y_offset=contact_y_offset
                )
                fb_x_lo = max(-TABLE_HALF_X + tx + hx, full_x_lo)
                fb_x_hi = min(TABLE_HALF_X + tx - hx, full_x_hi)
                fb_y_lo = min_y if min_y <= max_y else max(-TABLE_HALF_Y + ty + hy, cam_y_near)
                fb_y_hi = max_y if min_y <= max_y else min(TABLE_HALF_Y + ty - hy, full_y_hi)
                if x_mode == "left":
                    fb_x_hi = min(fb_x_hi, 0.05)
                elif x_mode == "right":
                    fb_x_lo = max(fb_x_lo, -0.05)
                if fb_x_lo <= fb_x_hi and fb_y_lo <= fb_y_hi:
                    for _ in range(250):
                        nx = float(np.random.uniform(fb_x_lo, fb_x_hi)) - dx_off
                        ny = float(np.random.uniform(fb_y_lo, fb_y_hi)) - dy_off
                        _set_actor_xy(actor, nx, ny)
                        cand_aabb, _, _, cand_z = get_actor_world_xy_aabb(actor, padding=padding)
                        if (
                            _no_target_overlap(cand_aabb, cand_z)
                            and _point_in_arm_workspace(
                                0.5 * (cand_aabb[0] + cand_aabb[2]),
                                0.5 * (cand_aabb[1] + cand_aabb[3]),
                                x_mode="full",
                                r_max=r_max,
                                contact_y_offset=contact_y_offset,
                                y_min_override=y_min_sweep,
                            )
                            and _actor_in_camera_view(cand_aabb, cand_z, frustum, border_margin=0.0)
                        ):
                            aabb = cand_aabb
                            z_min, z_max = cand_z
                            placed = True
                            break
            if not placed:
                _set_actor_xy(actor, orig_x, orig_y)
                aabb, _, _, (z_min, z_max) = get_actor_world_xy_aabb(actor, padding=padding)
            else:
                # Keep caller's sapien.Pose object in sync when actor was shifted (e.g. dump_bin_bigbin garbage spheres)
                new_p = actor.get_pose().p
                pose_arg = kwargs.get("pose")
                if pose_arg is None and len(args) > 1 and isinstance(args[1], sapien.Pose):
                    pose_arg = args[1]
                if isinstance(pose_arg, sapien.Pose):
                    pose_arg.set_p([float(new_p[0]), float(new_p[1]), float(pose_arg.p[2])])
            cx = 0.5 * (aabb[0] + aabb[2])
            cy = 0.5 * (aabb[1] + aabb[3])

        task_env._custom_target_actors.append(actor)
        task_env._custom_target_records.append((aabb, (z_min, z_max)))
        if attr:
            task_env._custom_placed_attr_xy[attr] = (cx, cy)
        return actor

    return _wrapped


def _sync_module_bindings(mod):
    if hasattr(mod, "rand_pose") and getattr(mod, "rand_pose") is _ORIG_RAND_POSE:
        setattr(mod, "rand_pose", _custom_rand_pose)
    for cname, orig_fn in _ORIG_CREATORS.items():
        if hasattr(mod, cname) and getattr(mod, cname) is orig_fn:
            setattr(mod, cname, getattr(_create_actor_mod, cname))


def apply_global_patches():
    global _PATCHED
    if _PATCHED:
        return
    _PATCHED = True

    _rand_create_actor_mod.rand_pose = _custom_rand_pose
    _utils_mod.rand_pose = _custom_rand_pose

    for cname, orig_fn in _ORIG_CREATORS.items():
        wrapped = _wrap_creator(cname, orig_fn)
        setattr(_create_actor_mod, cname, wrapped)
        setattr(_rand_create_actor_mod, cname, wrapped)
        setattr(_utils_mod, cname, wrapped)

    for mname, mod in list(sys.modules.items()):
        if mname.startswith("envs."):
            _sync_module_bindings(mod)

    orig_import_module = importlib.import_module

    @functools.wraps(orig_import_module)
    def _patched_import_module(name, package=None):
        mod = orig_import_module(name, package=package)
        if name.startswith("envs."):
            _sync_module_bindings(mod)
        return mod

    importlib.import_module = _patched_import_module

    Base_Task = _base_task_mod.Base_Task
    orig_init_task_env = Base_Task._init_task_env_

    def _patched_add_prohibit_area(self, actor, padding=0.04):
        return custom_add_prohibit_area(self, actor, padding=padding)

    def _patched_get_cluttered_table(
        self,
        cluttered_numbers=10,
        xlim=[-0.59, 0.59],
        ylim=[-0.34, 0.34],
        zlim=[0.741],
    ):
        return custom_get_cluttered_table(
            self,
            cluttered_numbers=cluttered_numbers,
            xlim=xlim,
            ylim=ylim,
            zlim=zlim,
        )

    @functools.wraps(orig_init_task_env)
    def _patched_init_task_env(self, *args, **kwargs):
        if not getattr(self, "_custom_load_actors_wrapped", False):
            orig_load_actors = self.load_actors

            @functools.wraps(orig_load_actors)
            def _wrapped_load_actors():
                global _ACTIVE_TASK_ENV
                self._in_custom_load_actors = True
                self._custom_target_actors = []
                self._custom_target_records = []
                self._custom_rand_pose_records = []
                self._custom_placed_attr_xy = {}
                # Clear stale per-episode arm/condition flags on reused task_env instances
                if hasattr(self, "arm_tag"):
                    try:
                        delattr(self, "arm_tag")
                    except Exception:
                        pass
                _graph = get_task_expert_graph(self.__class__)
                for _reg in (_graph.get("attr_region") or {}).values():
                    if isinstance(_reg, str) and _reg.startswith("self_cond:"):
                        _flag = _reg.split(":", 2)[1]
                        if _flag and hasattr(self, _flag):
                            try:
                                delattr(self, _flag)
                            except Exception:
                                pass
                _ACTIVE_TASK_ENV = self
                try:
                    res = orig_load_actors()
                finally:
                    self._in_custom_load_actors = False
                    _ACTIVE_TASK_ENV = None

                rebuild_per_object_prohibit_areas(self, padding=0.04)
                return res

            self.load_actors = _wrapped_load_actors
            self._custom_load_actors_wrapped = True

        return orig_init_task_env(self, *args, **kwargs)

    Base_Task.add_prohibit_area = _patched_add_prohibit_area
    Base_Task.get_cluttered_table = _patched_get_cluttered_table
    Base_Task._init_task_env_ = _patched_init_task_env


apply_global_patches()
