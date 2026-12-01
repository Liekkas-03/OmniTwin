import functools
import importlib
import sys

from envs.utils.action import ArmTag
from envs._GLOBAL_CONFIGS import GRASP_DIRECTION_DIC

_PATCHED = False


def _play_once_hanging_mug(self):
    grasp_arm_tag = ArmTag("left")
    hang_arm_tag = ArmTag("right")

    self.move(self.grasp_actor(self.mug, arm_tag=grasp_arm_tag, pre_grasp_dis=0.05))
    self.move(self.move_by_displacement(arm_tag=grasp_arm_tag, z=0.07))

    self.move(
        self.place_actor(
            self.mug,
            arm_tag=grasp_arm_tag,
            target_pose=self.middle_pos,
            pre_dis=0.05,
            dis=0.0,
            constrain="free",
        )
    )
    self.move(self.move_by_displacement(arm_tag=grasp_arm_tag, z=0.07))

    self.move(
        self.back_to_origin(grasp_arm_tag),
        self.grasp_actor(self.mug, arm_tag=hang_arm_tag, pre_grasp_dis=0.05),
    )
    self.move(self.move_by_displacement(arm_tag=hang_arm_tag, z=0.07, quat=GRASP_DIRECTION_DIC["front"]))

    target_pose = self.rack.get_functional_point(0)
    self.move(
        self.place_actor(
            self.mug,
            arm_tag=hang_arm_tag,
            target_pose=target_pose,
            functional_point_id=0,
            constrain="align",
            pre_dis=0.05,
            dis=-0.05,
            pre_dis_axis="fp",
        )
    )
    # Retreat in world Z (instead of local arm axis into rack/back wall)
    self.move(self.move_by_displacement(arm_tag=hang_arm_tag, z=0.05, move_axis="world"))
    self.info["info"] = {"{A}": f"039_mug/base{self.mug_id}", "{B}": "040_rack/base0"}
    return self.info


def _play_once_place_cans_plasticbox(self):
    arm_tag_left = ArmTag("left")
    arm_tag_right = ArmTag("right")

    self.move(
        self.grasp_actor(self.object1, arm_tag=arm_tag_left, pre_grasp_dis=0.07),
        self.grasp_actor(self.object2, arm_tag=arm_tag_right, pre_grasp_dis=0.07),
    )

    # Clear plasticbox rim (~10cm) without over-extending arm at z=0.20
    self.move(
        self.move_by_displacement(arm_tag=arm_tag_left, z=0.13),
        self.move_by_displacement(arm_tag=arm_tag_right, z=0.13),
    )

    self.move(
        self.place_actor(
            self.object1,
            arm_tag=arm_tag_left,
            target_pose=self.plasticbox.get_functional_point(1),
            constrain="free",
            pre_dis=0.1,
        )
    )
    self.move(self.move_by_displacement(arm_tag=arm_tag_left, z=0.08))

    self.move(
        self.back_to_origin(arm_tag=arm_tag_left),
        self.place_actor(
            self.object2,
            arm_tag=arm_tag_right,
            target_pose=self.plasticbox.get_functional_point(0),
            constrain="free",
            pre_dis=0.1,
        ),
    )
    self.move(self.move_by_displacement(arm_tag=arm_tag_right, z=0.08))
    self.move(self.back_to_origin(arm_tag=arm_tag_right))

    self.info["info"] = {
        "{A}": f"071_can/base{self.object1_id}",
        "{B}": f"062_plasticbox/base{self.plasticbox_id}",
        "{C}": f"071_can/base{self.object2_id}",
    }
    return self.info


def _play_once_place_bread_basket(self):
    def remove_bread(idx, num):
        arm_tag = ArmTag("right" if self.bread[idx].get_pose().p[0] > 0 else "left")
        self.move(self.grasp_actor(self.bread[idx], arm_tag=arm_tag, pre_grasp_dis=0.07))
        # Lift in world Z (instead of tilted local arm axis)
        self.move(self.move_by_displacement(arm_tag=arm_tag, z=0.10, move_axis="world"))

        breadbasket_pose = self.breadbasket.get_functional_point(0)
        self.move(
            self.place_actor(
                self.bread[idx],
                arm_tag=arm_tag,
                target_pose=breadbasket_pose,
                constrain="free",
                pre_dis=0.12,
            )
        )
        if num == 0:
            self.move(self.move_by_displacement(arm_tag=arm_tag, z=0.10, move_axis="world"))
        else:
            self.move(self.open_gripper(arm_tag=arm_tag))

    def remove():
        idx = 0 if self.bread[0].get_pose().p[0] < 0 else 1
        self.move(
            self.grasp_actor(self.bread[idx], arm_tag="left", pre_grasp_dis=0.05),
            self.grasp_actor(self.bread[idx ^ 1], arm_tag="right", pre_grasp_dis=0.07),
        )
        # Lift in world Z (instead of tilted local arm axis)
        self.move(
            self.move_by_displacement(arm_tag="left", z=0.08, move_axis="world"),
            self.move_by_displacement(arm_tag="right", z=0.08, move_axis="world"),
        )

        breadbasket_pose = self.breadbasket.get_functional_point(0)
        self.move(
            self.place_actor(
                self.bread[idx],
                arm_tag="left",
                target_pose=breadbasket_pose,
                constrain="free",
                pre_dis=0.12,
            )
        )
        self.move(self.move_by_displacement(arm_tag="left", z=0.10, move_axis="world"))
        self.move(
            self.back_to_origin(arm_tag="left"),
            self.place_actor(
                self.bread[idx ^ 1],
                arm_tag="right",
                target_pose=breadbasket_pose,
                constrain="free",
                pre_dis=0.12,
                dis=0.05,
            ),
        )

    arm_info = None
    if len(self.bread) <= 1 or (self.bread[0].get_pose().p[0] * self.bread[1].get_pose().p[0]) > 0:
        if len(self.bread) == 1:
            remove_bread(0, 0)
            arm_info = "left" if self.bread[0].get_pose().p[0] < 0 else "right"
        else:
            idx = 0 if self.bread[0].get_pose().p[1] < self.bread[1].get_pose().p[1] else 1
            arm_info = "left" if self.bread[0].get_pose().p[0] < 0 else "right"
            remove_bread(idx, 0)
            remove_bread(idx ^ 1, 1)
    else:
        remove()
        arm_info = "dual"

    self.info["info"] = {
        "{A}": f"076_breadbasket/base{self.basket_id}",
        "{B}": f"075_bread/base{self.bread_id[0]}",
        "{a}": arm_info,
    }
    if len(self.bread) == 2:
        self.info["info"]["{C}"] = f"075_bread/base{self.bread_id[1]}"
    return self.info


PATCHED_TASKS = {
    "hanging_mug": _play_once_hanging_mug,
    "place_cans_plasticbox": _play_once_place_cans_plasticbox,
    "place_bread_basket": _play_once_place_bread_basket,
}


def _patch_task_module(name: str, mod):
    if mod is None or not name.startswith("envs."):
        return
    task_name = name.split(".", 1)[1]
    fn = PATCHED_TASKS.get(task_name)
    if fn is None:
        return
    cls = getattr(mod, task_name, None)
    if cls is not None:
        cls.play_once = fn


def apply_expert_patches():
    global _PATCHED
    if _PATCHED:
        return
    _PATCHED = True

    for mname, mod in list(sys.modules.items()):
        _patch_task_module(mname, mod)

    orig_import_module = importlib.import_module

    @functools.wraps(orig_import_module)
    def _patched_import_module(name, package=None):
        mod = orig_import_module(name, package=package)
        _patch_task_module(name, mod)
        return mod

    importlib.import_module = _patched_import_module
