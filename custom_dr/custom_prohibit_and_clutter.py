import json
import math
from pathlib import Path

import numpy as np
import sapien.core as sapien
import transforms3d as t3d

from envs.utils import transforms
from envs.utils.actor_utils import Actor, ArticulationActor
from envs.utils.create_actor import create_actor
from envs.utils.rand_create_cluttered_actor import (
    create_cluttered_urdf_obj,
    check_overlap,
    get_available_cluttered_objects,
)

TABLE_HALF_X = 0.59
TABLE_HALF_Y = 0.34


def get_actor_half_extents(actor) -> np.ndarray:
    """Return accurate unrotated local half-extents (hx, hy, hz) for Actor / ArticulationActor."""
    if hasattr(actor, "_custom_half_extents"):
        return np.array(actor._custom_half_extents, dtype=float)

    actor_data = getattr(actor, "config", None) or {}
    extents = actor_data.get("extents", None)
    scale = actor_data.get("scale", 1.0)

    if extents is None:
        return np.array([0.05, 0.05, 0.05], dtype=float)

    ext_arr = np.array(extents, dtype=float)
    scale_arr = np.array(scale, dtype=float)

    # create_box stores extents=half_size and scale=half_size together
    if (
        actor_data.get("center") == [0, 0, 0]
        and "contact_points_pose" in actor_data
        and ext_arr.shape == scale_arr.shape
        and np.allclose(ext_arr, scale_arr)
    ):
        return np.abs(ext_arr)

    return np.abs(ext_arr * scale_arr) / 2.0


def get_actor_world_xy_aabb(actor, padding: float = 0.04):
    """Compute world-space tight XY AABB [x_min, y_min, x_max, y_max] and center/radius for one actor."""
    actor_pose = actor.get_pose()
    half_extents = get_actor_half_extents(actor)
    corners = (
        np.array(
            [
                [-1, -1, -1],
                [-1, -1, 1],
                [-1, 1, -1],
                [-1, 1, 1],
                [1, -1, -1],
                [1, -1, 1],
                [1, 1, -1],
                [1, 1, 1],
            ],
            dtype=float,
        )
        * half_extents
    )

    mat = actor_pose.to_transformation_matrix()
    world_pts = (mat[:3, :3] @ corners.T + mat[:3, 3:4]).T

    x_min = float(np.min(world_pts[:, 0]) - padding)
    x_max = float(np.max(world_pts[:, 0]) + padding)
    y_min = float(np.min(world_pts[:, 1]) - padding)
    y_max = float(np.max(world_pts[:, 1]) + padding)
    z_min = float(np.min(world_pts[:, 2]))
    z_max = float(np.max(world_pts[:, 2]))

    cx = 0.5 * (x_min + x_max)
    cy = 0.5 * (y_min + y_max)
    cz = 0.5 * (z_min + z_max)
    radius = float(0.5 * math.hypot(x_max - x_min, y_max - y_min))
    return [x_min, y_min, x_max, y_max], (cx, cy, cz), radius, (z_min, z_max)


def custom_add_prohibit_area(
    task_env,
    actor,
    padding: float = 0.04,
):
    """Add an independent tight prohibited box around a single target object."""
    if isinstance(actor, (sapien.Pose, list, np.ndarray)):
        actor_pose = transforms._toPose(actor)
        half_size = np.array([0.05, 0.05, 0.05], dtype=float)
        corners = (
            np.array(
                [
                    [-1, -1, -1],
                    [-1, -1, 1],
                    [-1, 1, -1],
                    [-1, 1, 1],
                    [1, -1, -1],
                    [1, -1, 1],
                    [1, 1, -1],
                    [1, 1, 1],
                ],
                dtype=float,
            )
            * half_size
        )
        mat = actor_pose.to_transformation_matrix()
        pts = mat[:3, :3] @ corners.T + mat[:3, 3:4]
        box = [
            float(np.min(pts[0]) - padding),
            float(np.min(pts[1]) - padding),
            float(np.max(pts[0]) + padding),
            float(np.max(pts[1]) + padding),
        ]
    else:
        box, _, _, _ = get_actor_world_xy_aabb(actor, padding=padding)

    task_env.prohibited_area.append(box)
    return box


def custom_rand_pose_cluttered(
    xlim,
    ylim,
    zlim,
    ylim_prop=False,
    rotate_rand=False,
    rotate_lim=[0, 0, 0],
    qpos=[1, 0, 0, 0],
    size_dict=None,
    obj_radius=0.1,
    z_offset=0.001,
    z_max=0,
    prohibited_area=None,
    obj_margin=0.005,
    table_xy_bias=(0.0, 0.0),
):
    """Sample a cluttered pose anywhere on the table outside per-object prohibited boxes (no front height limit)."""
    if len(xlim) < 2 or xlim[1] < xlim[0]:
        xlim = np.array([xlim[0], xlim[0]])
    if len(ylim) < 2 or ylim[1] < ylim[0]:
        ylim = np.array([ylim[0], ylim[0]])
    if len(zlim) < 2 or zlim[1] < zlim[0]:
        zlim = np.array([zlim[0], zlim[0]])

    size_dict = size_dict or []
    prohibited_area = prohibited_area or []
    tx, ty = table_xy_bias[0], table_xy_bias[1]

    times = 0
    while True:
        times += 1
        if times > 100:
            return False, None
        x = np.random.uniform(xlim[0], xlim[1])
        y = np.random.uniform(ylim[0], ylim[1])
        new_obj_radius = obj_radius + obj_margin

        if (
            x - new_obj_radius < -0.6 + tx
            or x + new_obj_radius > 0.6 + tx
            or y - new_obj_radius < -0.34 + ty
            or y + new_obj_radius > 0.34 + ty
        ):
            continue

        is_overlap = False
        for area in prohibited_area:
            if check_overlap(new_obj_radius, x, y, area):
                is_overlap = True
                break
        if is_overlap:
            continue

        if len(size_dict) > 0:
            distances = np.sqrt(
                (np.array([sub[0] for sub in size_dict]) - x) ** 2
                + (np.array([sub[1] for sub in size_dict]) - y) ** 2
            )
            max_distances = np.array([sub[3] + new_obj_radius + obj_margin for sub in size_dict])
            if not np.all(distances > max_distances):
                continue

        if y + new_obj_radius < ylim[1]:
            break

    z = np.random.uniform(zlim[0], zlim[1]) - z_offset

    rotate = qpos
    if rotate_rand:
        angles = [np.random.uniform(-rotate_lim[i], rotate_lim[i]) for i in range(3)]
        rotate_quat = t3d.euler.euler2quat(angles[0], angles[1], angles[2])
        rotate = t3d.quaternions.qmult(rotate, rotate_quat)

    return True, sapien.Pose([x, y, z], rotate)


def custom_rand_create_cluttered_actor(
    scene,
    modelname: str,
    modelid: str,
    modeltype: str,
    xlim,
    ylim,
    zlim,
    ylim_prop=False,
    rotate_rand=False,
    rotate_lim=[0, 0, 0],
    qpos=None,
    scale=(1, 1, 1),
    convex=True,
    is_static=False,
    size_dict=None,
    obj_radius=0.1,
    z_offset=0.001,
    z_max=0,
    fix_root_link=True,
    prohibited_area=None,
    table_xy_bias=(0.0, 0.0),
):
    if qpos is None:
        if modeltype == "glb":
            qpos = [0.707107, 0.707107, 0, 0]
            rotate_lim = [rotate_lim[0], rotate_lim[2], rotate_lim[1]]
        else:
            qpos = [1, 0, 0, 0]

    success, obj_pose = custom_rand_pose_cluttered(
        xlim=xlim,
        ylim=ylim,
        zlim=zlim,
        ylim_prop=ylim_prop,
        rotate_rand=rotate_rand,
        rotate_lim=rotate_lim,
        qpos=qpos,
        size_dict=size_dict,
        obj_radius=obj_radius,
        z_offset=z_offset,
        z_max=z_max,
        prohibited_area=prohibited_area,
        table_xy_bias=table_xy_bias,
    )

    if not success:
        return False, None

    if modeltype == "urdf":
        obj = create_cluttered_urdf_obj(
            scene=scene,
            pose=obj_pose,
            modelname=f"objects/objaverse/{modelname}/{modelid}",
            scale=scale if isinstance(scale, float) else scale[0],
            fix_root_link=fix_root_link,
        )
        if obj is None:
            return False, None
        return True, obj

    obj = create_actor(
        scene=scene,
        pose=obj_pose,
        modelname=modelname,
        scale=scale,
        convex=convex,
        is_static=is_static,
        model_id=modelid,
    )
    if obj is None:
        return False, None
    return True, obj


def rebuild_per_object_prohibit_areas(task_env, padding: float = 0.04):
    """Replace any combined/corridor prohibited areas with tight individual per-object boxes."""
    task_env.prohibited_area = []
    task_env.size_dict = []
    for actor in getattr(task_env, "_custom_target_actors", []):
        if actor is None:
            continue
        custom_add_prohibit_area(task_env, actor, padding=padding)
        _, (cx, cy, cz), radius, _ = get_actor_world_xy_aabb(actor, padding=padding)
        task_env.size_dict.append([cx, cy, cz, radius])


def custom_get_cluttered_table(
    task_env,
    cluttered_numbers=10,
    xlim=[-0.59, 0.59],
    ylim=[-0.34, 0.34],
    zlim=[0.741],
):
    """Place cluttered objects truly randomly anywhere outside individual target objects' boxes."""
    task_env.record_cluttered_objects = []
    task_env._clutter_entity_meta = {}
    rebuild_per_object_prohibit_areas(task_env, padding=0.04)

    xlim_eff = [xlim[0] + task_env.table_xy_bias[0], xlim[1] + task_env.table_xy_bias[0]]
    ylim_eff = [ylim[0] + task_env.table_xy_bias[1], ylim[1] + task_env.table_xy_bias[1]]
    task_env._last_clutter_spawn_cfg = {
        "xlim": xlim_eff,
        "ylim": ylim_eff,
        "zlim": list(zlim),
        "target_size_dict": [list(row) for row in task_env.size_dict],
    }

    if np.random.rand() < task_env.clean_background_rate:
        task_env.size_dict = None
        task_env.cluttered_objs = []
        return

    task_objects_list = []
    for entity in task_env.scene.get_all_actors():
        actor_name = entity.get_name()
        if actor_name in ("", "table", "wall", "ground"):
            continue
        task_objects_list.append(actor_name)
    task_env.obj_names, task_env.cluttered_item_info = get_available_cluttered_objects(task_objects_list)

    success_count = _spawn_clutter_batch(
        task_env,
        count=cluttered_numbers,
        xlim=xlim_eff,
        ylim=ylim_eff,
        zlim=zlim,
        max_try=50,
    )

    if success_count < cluttered_numbers:
        print(f"Warning: Only {success_count} cluttered objects are placed on the table.")

    task_env.size_dict = None
    task_env.cluttered_objs = []


def _spawn_clutter_batch(task_env, count: int, xlim, ylim, zlim, max_try: int = 50) -> int:
    success_count = 0
    trys = 0
    while success_count < count and trys < max_try:
        obj = np.random.randint(len(task_env.obj_names))
        obj_name = task_env.obj_names[obj]
        obj_idx = np.random.randint(len(task_env.cluttered_item_info[obj_name]["ids"]))
        obj_idx = task_env.cluttered_item_info[obj_name]["ids"][obj_idx]
        obj_radius = task_env.cluttered_item_info[obj_name]["params"][obj_idx]["radius"]
        obj_offset = task_env.cluttered_item_info[obj_name]["params"][obj_idx]["z_offset"]
        obj_maxz = task_env.cluttered_item_info[obj_name]["params"][obj_idx]["z_max"]

        success, task_env.cluttered_obj = custom_rand_create_cluttered_actor(
            task_env.scene,
            xlim=xlim,
            ylim=ylim,
            zlim=np.array(zlim) + task_env.table_z_bias,
            modelname=obj_name,
            modelid=obj_idx,
            modeltype=task_env.cluttered_item_info[obj_name]["type"],
            rotate_rand=True,
            rotate_lim=[0, 0, math.pi],
            size_dict=task_env.size_dict,
            obj_radius=obj_radius,
            z_offset=obj_offset,
            z_max=obj_maxz,
            prohibited_area=task_env.prohibited_area,
            table_xy_bias=task_env.table_xy_bias,
        )
        if not success or task_env.cluttered_obj is None:
            trys += 1
            continue
        task_env.cluttered_obj.set_name(f"{obj_name}")
        task_env.cluttered_objs.append(task_env.cluttered_obj)
        pose = task_env.cluttered_obj.get_pose().p.tolist()
        pose.append(obj_radius)
        task_env.size_dict.append(pose)
        success_count += 1
        rec = {"object_type": obj_name, "object_index": obj_idx}
        task_env.record_cluttered_objects.append(rec)
        ent = getattr(task_env.cluttered_obj, "actor", task_env.cluttered_obj)
        if not hasattr(task_env, "_clutter_entity_meta"):
            task_env._clutter_entity_meta = {}
        task_env._clutter_entity_meta[ent] = {"radius": float(obj_radius), "record": rec}
    return success_count


def spawn_additional_cluttered_objects(task_env, count: int, surviving_clutter_entities) -> int:
    """Refill `count` replacement clutter objects avoiding targets and all surviving clutter."""
    if count <= 0:
        return 0
    cfg = getattr(task_env, "_last_clutter_spawn_cfg", None)
    if not cfg or not getattr(task_env, "obj_names", None):
        return 0
    meta = getattr(task_env, "_clutter_entity_meta", {}) or {}
    size_dict = [list(row) for row in cfg.get("target_size_dict", [])]
    for ent in surviving_clutter_entities:
        try:
            p = ent.get_pose().p
            r = meta.get(ent, {}).get("radius", 0.08)
            size_dict.append([float(p[0]), float(p[1]), float(p[2]), float(r)])
        except Exception:
            continue
    task_env.size_dict = size_dict
    task_env.cluttered_objs = []
    added = _spawn_clutter_batch(
        task_env,
        count=count,
        xlim=cfg["xlim"],
        ylim=cfg["ylim"],
        zlim=cfg["zlim"],
        max_try=max(30, count * 15),
    )
    task_env.size_dict = None
    task_env.cluttered_objs = []
    return added
