import functools
import importlib
import math
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import sapien.core as sapien
import yaml

import envs._base_task as _base_task_mod
import envs.utils as _envs_utils_mod
importlib.import_module("envs.utils.create_actor")
importlib.import_module("envs.utils.rand_create_actor")
_create_actor_mod = sys.modules["envs.utils.create_actor"]
_rand_create_actor_mod = sys.modules["envs.utils.rand_create_actor"]

from .custom_prohibit_and_clutter import (
    TABLE_HALF_X,
    TABLE_HALF_Y,
    custom_add_prohibit_area,
    custom_get_cluttered_table,
    get_actor_world_xy_aabb,
    rebuild_per_object_prohibit_areas,
)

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
}

# Match original 50-episode demo resolution (640x480 Large_D435 for head & wrist)
DEFAULT_CAMERA_TYPE = "Large_D435"
CAMERA_BORDER_MARGIN = 0.04  # keep target objects at least 4% inside image borders

# Aloha-Agilex dual-arm tabletop reachable workspace (derived from URDF shoulder poses & link lengths)
ARM_LEFT_SHOULDER_XY = (-0.297, -0.420)
ARM_RIGHT_SHOULDER_XY = (0.306, -0.419)
ARM_REACH_R_MIN = 0.14
ARM_REACH_R_MAX = 0.50
ARM_WORKSPACE_X_LIM = (-0.32, 0.32)
ARM_WORKSPACE_Y_LIM = (-0.22, 0.05)
ARM_CENTER_TIGHT_X_LIM = (-0.06, 0.06)
ARM_CENTER_WIDE_X_LIM = (-0.15, 0.15)
REAR_OBJECT_HANDLE_OFFSET_Y = 0.18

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
    # Defaults match aloha-agilex head_camera + Large_D435
    pos = np.array([-0.032, -0.45, 1.35], dtype=float)
    fwd = np.array([0.0, 0.6, -0.8], dtype=float)
    left = np.array([-1.0, 0.0, 0.0], dtype=float)
    cam_type = DEFAULT_CAMERA_TYPE

    # Read actual static head_camera definition from robot embodiment config if available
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

    # Resolve fovy & aspect from task's active head_camera_type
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
    """Check that the actor's 4 base footprint corners and 3D center are cleanly inside head_camera FOV."""
    x0, y0, x1, y1 = aabb
    z_min, z_max = z_span
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    cz = 0.5 * (z_min + z_max)
    check_pts = (
        (x0, y0, z_min),
        (x0, y1, z_min),
        (x1, y0, z_min),
        (x1, y1, z_min),
        (cx, cy, cz),
    )
    return all(_point_in_camera_view(p, frustum, border_margin=border_margin) for p in check_pts)


def _parse_lim(lim):
    if lim is None:
        return None
    try:
        n = len(lim)
    except TypeError:
        v = float(lim)
        return (v, v)
    if n == 0:
        return None
    if n == 1:
        v = float(lim[0])
        return (v, v)
    a, b = float(lim[0]), float(lim[1])
    return (min(a, b), max(a, b))


def _classify_region(xlim, ylim):
    """Infer side/center x_mode and optional rear-edge y_override from task-specified xlim/ylim."""
    x_lim = _parse_lim(xlim)
    if x_lim is None:
        x_mode = "full"
    else:
        lo, hi = x_lim
        width = hi - lo
        mid = 0.5 * (lo + hi)
        if hi <= 0.02 and lo < -0.02:
            x_mode = "left"
        elif lo >= -0.02 and hi > 0.02:
            x_mode = "right"
        elif width <= 0.12 and abs(mid) <= 0.08:
            x_mode = "center_tight"
        elif width <= 0.30 and abs(mid) <= 0.08:
            x_mode = "center_wide"
        else:
            x_mode = "full"

    y_lim = _parse_lim(ylim)
    y_override = None
    if y_lim is not None and y_lim[0] >= 0.14:
        y_lo = max(0.14, y_lim[0] - 0.015)
        y_hi = min(max(y_lim[1] + 0.015, y_lo + 0.02), TABLE_HALF_Y - 0.12)
        if y_lo > y_hi:
            y_hi = y_lo
        y_override = (y_lo, y_hi)

    return x_mode, y_override


def _region_x_bounds(x_mode: str):
    if x_mode == "left":
        return (ARM_WORKSPACE_X_LIM[0], -0.02)
    if x_mode == "right":
        return (0.02, ARM_WORKSPACE_X_LIM[1])
    if x_mode == "center_tight":
        return ARM_CENTER_TIGHT_X_LIM
    if x_mode == "center_wide":
        return ARM_CENTER_WIDE_X_LIM
    return ARM_WORKSPACE_X_LIM


def _point_in_arm_workspace(x: float, y: float, x_mode: str = "full", y_override=None) -> bool:
    """Return True iff tabletop point (x, y) lies inside the required Aloha arm reachable region."""
    rx_lo, rx_hi = _region_x_bounds(x_mode)
    if not (rx_lo <= x <= rx_hi):
        return False
    if y_override is not None:
        if not (y_override[0] <= y <= y_override[1]):
            return False
        y_eff = y - REAR_OBJECT_HANDLE_OFFSET_Y
    else:
        if not (ARM_WORKSPACE_Y_LIM[0] <= y <= ARM_WORKSPACE_Y_LIM[1]):
            return False
        y_eff = y

    r_min2 = ARM_REACH_R_MIN * ARM_REACH_R_MIN
    r_max2 = ARM_REACH_R_MAX * ARM_REACH_R_MAX
    d_left2 = (x - ARM_LEFT_SHOULDER_XY[0]) ** 2 + (y_eff - ARM_LEFT_SHOULDER_XY[1]) ** 2
    d_right2 = (x - ARM_RIGHT_SHOULDER_XY[0]) ** 2 + (y_eff - ARM_RIGHT_SHOULDER_XY[1]) ** 2
    left_ok = r_min2 <= d_left2 <= r_max2
    right_ok = r_min2 <= d_right2 <= r_max2
    if x_mode == "left":
        return left_ok
    if x_mode == "right":
        return right_ok
    if x_mode in ("center_tight", "center_wide"):
        return left_ok and right_ok
    return left_ok or right_ok


def _sample_xy_in_camera_view(
    task_env,
    z_val: float,
    pad_x: float = 0.03,
    pad_y: float = 0.03,
    x_mode: str = "full",
    y_override=None,
):
    """Sample (x, y) area-uniformly inside (head_camera FOV & required arm workspace & tabletop)."""
    tx, ty = getattr(task_env, "table_xy_bias", [0.0, 0.0])
    frustum = _get_head_camera_frustum(task_env)

    rx_lo, rx_hi = _region_x_bounds(x_mode)
    x_lo = max(-TABLE_HALF_X + tx + pad_x, rx_lo)
    x_hi = min(TABLE_HALF_X + tx - pad_x, rx_hi)
    if y_override is not None:
        y_lo, y_hi = y_override[0], y_override[1]
    else:
        y_lo = max(-TABLE_HALF_Y + ty + pad_y, ARM_WORKSPACE_Y_LIM[0])
        y_hi = min(TABLE_HALF_Y + ty - pad_y, ARM_WORKSPACE_Y_LIM[1])

    if x_lo > x_hi:
        x_lo = x_hi = 0.5 * (rx_lo + rx_hi)
    if y_lo > y_hi:
        y_lo = y_hi = -0.08 if y_override is None else y_override[0]

    for _ in range(300):
        x = float(np.random.uniform(x_lo, x_hi))
        y = float(np.random.uniform(y_lo, y_hi))
        if _point_in_arm_workspace(x, y, x_mode=x_mode, y_override=y_override) and _point_in_camera_view(
            (x, y, z_val), frustum, border_margin=CAMERA_BORDER_MARGIN
        ):
            return x, y

    # Fallback inside the requested region
    fx = -0.18 if x_mode == "left" else (0.18 if x_mode == "right" else 0.0)
    fy = 0.5 * (y_override[0] + y_override[1]) if y_override is not None else -0.12
    return fx, fy


def _boxes_overlap_xy(a, b) -> bool:
    return not (a[2] <= b[0] or a[0] >= b[2] or a[3] <= b[1] or a[1] >= b[3])


def _set_actor_xy(actor, nx: float, ny: float):
    cur_pose = actor.get_pose()
    new_pose = sapien.Pose([nx, ny, float(cur_pose.p[2])], cur_pose.q)
    if hasattr(actor.actor, "set_root_pose"):
        actor.actor.set_root_pose(new_pose)
    else:
        actor.actor.set_pose(new_pose)


def _custom_rand_pose(
    xlim,
    ylim,
    zlim=[0.741],
    ylim_prop=False,
    rotate_rand=False,
    rotate_lim=[0, 0, 0],
    qpos=[1, 0, 0, 0],
) -> sapien.Pose:
    """Override per-task cramped xlim/ylim while preserving side/center/rear reachability semantics."""
    task_env = _ACTIVE_TASK_ENV
    if task_env is not None and getattr(task_env, "_in_custom_load_actors", False):
        if len(zlim) < 2:
            z_sample = float(zlim[0])
        else:
            z_sample = float(np.random.uniform(zlim[0], zlim[1]))
        x_mode, y_override = _classify_region(xlim, ylim)
        x, y = _sample_xy_in_camera_view(
            task_env,
            z_val=z_sample,
            pad_x=0.03,
            pad_y=0.03,
            x_mode=x_mode,
            y_override=y_override,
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
        if not hasattr(task_env, "_custom_rand_pose_xys"):
            task_env._custom_rand_pose_xys = []
        task_env._custom_rand_pose_xys.append(
            (float(pose.p[0]), float(pose.p[1]), x_mode, y_override)
        )
        return pose

    return _ORIG_RAND_POSE(
        xlim=xlim,
        ylim=ylim,
        zlim=zlim,
        ylim_prop=ylim_prop,
        rotate_rand=rotate_rand,
        rotate_lim=rotate_lim,
        qpos=qpos,
    )


def _find_rand_pose_record(task_env, x: float, y: float):
    for rec in reversed(getattr(task_env, "_custom_rand_pose_xys", [])):
        rx, ry, x_mode, y_override = rec
        if abs(rx - x) < 1e-4 and abs(ry - y) < 1e-4:
            return True, x_mode, y_override
    return False, "full", None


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
        came_from_rand_pose, x_mode, y_override = _find_rand_pose_record(
            task_env, float(cur_p[0]), float(cur_p[1])
        )

        # Preserve fixed-pose static environment actors (e.g. floor dustbin z~0, fixed shoe-box / target mat z~0.60-0.75)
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
        hx = 0.5 * (aabb[2] - aabb[0])
        hy = 0.5 * (aabb[3] - aabb[1])

        rx_lo, rx_hi = _region_x_bounds(x_mode)
        min_x = max(-TABLE_HALF_X + tx + hx, rx_lo)
        max_x = min(TABLE_HALF_X + tx - hx, rx_hi)
        if y_override is not None:
            min_y, max_y = y_override[0], y_override[1]
        else:
            min_y = max(-TABLE_HALF_Y + ty + hy, ARM_WORKSPACE_Y_LIM[0])
            max_y = min(TABLE_HALF_Y + ty - hy, ARM_WORKSPACE_Y_LIM[1])

        def _is_valid(cand_aabb, cand_z_span, border_margin=CAMERA_BORDER_MARGIN):
            if cand_aabb[0] < -TABLE_HALF_X + tx or cand_aabb[2] > TABLE_HALF_X + tx:
                return False
            cand_cx = 0.5 * (cand_aabb[0] + cand_aabb[2])
            cand_cy = 0.5 * (cand_aabb[1] + cand_aabb[3])
            if y_override is not None:
                if cand_aabb[1] < -TABLE_HALF_Y + ty or cand_cy > TABLE_HALF_Y + ty:
                    return False
            else:
                if cand_aabb[1] < -TABLE_HALF_Y + ty or cand_aabb[3] > TABLE_HALF_Y + ty:
                    return False
            if not _point_in_arm_workspace(cand_cx, cand_cy, x_mode=x_mode, y_override=y_override):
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
            # Safety fallback: widen x slightly within tabletop/camera but NEVER leave overlapping another target
            if not placed:
                fb_x_lo = max(-TABLE_HALF_X + tx + hx, ARM_WORKSPACE_X_LIM[0])
                fb_x_hi = min(TABLE_HALF_X + tx - hx, ARM_WORKSPACE_X_LIM[1])
                fb_y_lo = min_y if min_y <= max_y else ARM_WORKSPACE_Y_LIM[0]
                fb_y_hi = max_y if min_y <= max_y else ARM_WORKSPACE_Y_LIM[1]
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
                        if _no_target_overlap(cand_aabb, cand_z) and _point_in_arm_workspace(
                            0.5 * (cand_aabb[0] + cand_aabb[2]),
                            0.5 * (cand_aabb[1] + cand_aabb[3]),
                            x_mode="full",
                            y_override=y_override,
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

        task_env._custom_target_actors.append(actor)
        task_env._custom_target_records.append((aabb, (z_min, z_max)))
        return actor

    return _wrapped


_WRAPPED_CREATORS = {k: _wrap_creator(k, v) for k, v in _ORIG_CREATORS.items()}


def _sync_module_bindings(mod):
    if mod is None or not hasattr(mod, "__dict__"):
        return
    d = mod.__dict__
    if "rand_pose" in d:
        d["rand_pose"] = _custom_rand_pose
    for name, fn in _WRAPPED_CREATORS.items():
        if name in d:
            d[name] = fn


def apply_global_patches():
    """Patch Base_Task, envs.utils, and all task modules without modifying source files."""
    global _PATCHED
    if _PATCHED:
        return
    _PATCHED = True

    # 1. Patch utility modules
    for mod in (_rand_create_actor_mod, _create_actor_mod, _envs_utils_mod):
        _sync_module_bindings(mod)

    # 2. Patch all already-imported envs.* task modules
    for mname, mod in list(sys.modules.items()):
        if mname.startswith("envs."):
            _sync_module_bindings(mod)

    # 3. Hook importlib.import_module so dynamically imported tasks get rebound too
    orig_import_module = importlib.import_module

    @functools.wraps(orig_import_module)
    def _patched_import_module(name, package=None):
        mod = orig_import_module(name, package=package)
        if name.startswith("envs."):
            _sync_module_bindings(mod)
        return mod

    importlib.import_module = _patched_import_module

    # 4. Patch Base_Task methods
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
                self._custom_rand_pose_xys = []
                _ACTIVE_TASK_ENV = self
                try:
                    res = orig_load_actors()
                finally:
                    self._in_custom_load_actors = False
                    _ACTIVE_TASK_ENV = None

                # Enforce strict per-object prohibited boxes only (discard corridor / merged boxes)
                rebuild_per_object_prohibit_areas(self, padding=0.04)
                return res

            self.load_actors = _wrapped_load_actors
            self._custom_load_actors_wrapped = True

        return orig_init_task_env(self, *args, **kwargs)

    Base_Task.add_prohibit_area = _patched_add_prohibit_area
    Base_Task.get_cluttered_table = _patched_get_cluttered_table
    Base_Task._init_task_env_ = _patched_init_task_env


apply_global_patches()


if __name__ == "__main__":
    from argparse import ArgumentParser
    import torch.multiprocessing as mp
    from scripts.test_render import Sapien_TEST
    import scripts.collect_data as collect_data_mod

    Sapien_TEST()
    mp.set_start_method("spawn", force=True)

    parser = ArgumentParser()
    parser.add_argument("task_name", type=str)
    parser.add_argument("task_config", type=str)
    parser.add_argument("--save_path", type=str, default=None, help="Optional override for save_path")
    parser.add_argument("--episode_num", type=int, default=None, help="Optional override for episode_num")
    parser.add_argument(
        "--camera_type",
        type=str,
        default=DEFAULT_CAMERA_TYPE,
        help="Head & wrist camera type (default: Large_D435 640x480 to match original demo)",
    )
    args_cli = parser.parse_args()

    orig_run = collect_data_mod.run

    @functools.wraps(orig_run)
    def _patched_run(TASK_ENV, run_args):
        if args_cli.save_path is not None:
            run_args["save_path"] = os.path.join(
                args_cli.save_path,
                run_args["task_config"],
                str(run_args["task_name"]),
                os.path.basename(run_args["save_path"]),
            )
        if args_cli.episode_num is not None:
            run_args["episode_num"] = args_cli.episode_num
        if args_cli.camera_type:
            run_args.setdefault("camera", {})
            run_args["camera"]["head_camera_type"] = args_cli.camera_type
            run_args["camera"]["wrist_camera_type"] = args_cli.camera_type
        return orig_run(TASK_ENV, run_args)

    collect_data_mod.run = _patched_run

    collect_data_mod.main(task_name=args_cli.task_name, task_config=args_cli.task_config)
