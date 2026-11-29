import importlib
import importlib.util
import os
import sys

_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_DIR, "..", ".."))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

_PATCHED = False


def _load_into_sys_modules(mod_name: str, file_path: str):
    spec = importlib.util.spec_from_file_location(mod_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {mod_name} from {file_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    parent_name, _, attr = mod_name.rpartition(".")
    if parent_name and parent_name in sys.modules:
        setattr(sys.modules[parent_name], attr, mod)
    return mod


def apply_obstacle_true_patches():
    """Inject Ours/obstacle_true/{planner,robot,_base_task}.py into envs.* without touching envs/."""
    global _PATCHED
    if _PATCHED:
        return
    _PATCHED = True

    importlib.import_module("envs")
    importlib.import_module("envs.robot")

    _load_into_sys_modules("envs.robot.planner", os.path.join(_DIR, "planner.py"))
    _load_into_sys_modules("envs.robot.robot", os.path.join(_DIR, "robot.py"))
    _load_into_sys_modules("envs._base_task", os.path.join(_DIR, "_base_task.py"))

    # If Ours.custom_dr.true_random_dr was imported BEFORE Ours.obstacle_true,
    # re-bind its Base_Task hooks onto the newly injected Base_Task.
    for mod_key in ("Ours.custom_dr.true_random_dr", "custom_dr.true_random_dr"):
        trdr = sys.modules.get(mod_key)
        if trdr is not None and getattr(trdr, "_PATCHED", False):
            trdr._base_task_mod = sys.modules["envs._base_task"]
            trdr._PATCHED = False
            trdr.apply_global_patches()


apply_obstacle_true_patches()
