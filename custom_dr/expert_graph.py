"""Static AST extractor of Object-Arm Interaction Graphs from RoboTwin expert code.

Infers per-object placement regions (`left`, `right`, `center`,
`full`, `self_arm_tag`, `self_arm_tag_opposite`, `dynamic_x_opposite`, plus
`same_arm_pairs` and `opposite_pairs`) directly from `play_once()` and helper methods
WITHOUT reading any hand-written `xlim` / `ylim`.
"""

import ast
import inspect
import re
from typing import Any, Dict, List, Optional, Set, Tuple

_GRAPH_CACHE: Dict[type, Dict[str, Any]] = {}
_SKIP_ATTRS = {
    "self", "info", "arm_tag", "robot", "scene", "table", "wall", "ground",
    "prohibited_area", "last_gripper", "last_actor", "plan_success", "actor_pose", "table_z_bias", "bread_id",
}


def _extract_self_attrs(expr_src: str) -> List[str]:
    return [a for a in re.findall(r"self\.([a-zA-Z_][a-zA-Z0-9_]*)", expr_src) if a not in _SKIP_ATTRS]


def _classify_arm_expr(expr_src: str, arm_vars: Dict[str, str], param_map: Dict[str, str]) -> str:
    s = expr_src.strip()
    if s in param_map:
        return param_map[s]
    if s in arm_vars:
        return arm_vars[s]
    if ".opposite" in s:
        base = s.replace(".opposite", "").strip()
        brole = _classify_arm_expr(base, arm_vars, param_map)
        if brole.startswith("self_cond:"):
            parts = brole.split(":", 5)
            return f"self_cond:{parts[1]}:{parts[2]}:{parts[3]}:{parts[5]}:{parts[4]}"
        return {
            "left": "right",
            "right": "left",
            "self_arm_tag": "self_arm_tag_opposite",
            "self_arm_tag_opposite": "self_arm_tag",
            "dynamic_x": "dynamic_x_opposite",
            "dynamic_other": "dynamic_other",
        }.get(brole, "dynamic_other")
    if s == "self.arm_tag" or s == "ArmTag(self.arm_tag)":
        return "self_arm_tag"
    if "if " in s and "else" in s:
        if any(tok in s for tok in (".p[0]", "pose[0]", "pos[0]")):
            return "dynamic_x"
        m = re.search(
            r"""['"](left|right)['"]\s+if\s+self\.([a-zA-Z_][a-zA-Z0-9_]*)\s*(==|!=|>|<|>=|<=)\s*([-+]?\d+(?:\.\d+)?|['"][^'"]*['"]|True|False)\s+else\s+['"](left|right)['"]""",
            s,
        )
        if m:
            t_arm, flag, op, val, f_arm = m.groups()
            return f"self_cond:{flag}:{op}:{val}:{t_arm}:{f_arm}"
        return "dynamic_other"
    if '"left"' in s or "'left'" in s:
        if '"right"' in s or "'right'" in s:
            return "dynamic_other"
        return "left"
    if '"right"' in s or "'right'" in s:
        return "right"
    if "ArmTag(" in s:
        inner = s[s.find("ArmTag(") + 7:s.rfind(")")].strip()
        if inner and inner != s:
            return _classify_arm_expr(inner, arm_vars, param_map)
    return "unknown"


def _analyze_function(
    fn_node: ast.FunctionDef,
    methods: Dict[str, ast.FunctionDef],
    obj_roles: Dict[str, Set[str]],
    same_arm_pairs: Set[Tuple[str, str]],
    opposite_pairs: Set[Tuple[str, str]],
    param_obj_map: Optional[Dict[str, str]] = None,
    param_arm_map: Optional[Dict[str, str]] = None,
    visited: Optional[Set[Tuple[str, Tuple[Tuple[str, str], ...]]]] = None,
    self_pose_aliases: Optional[Dict[str, Set[str]]] = None,
    picked_up_objs: Optional[Set[str]] = None,
):
    param_obj_map = dict(param_obj_map or {})
    param_arm_map = dict(param_arm_map or {})
    visited = visited if visited is not None else set()

    visit_key = (fn_node.name, tuple(sorted(param_obj_map.items())) + tuple(sorted(param_arm_map.items())))
    if visit_key in visited:
        return
    visited.add(visit_key)

    arm_vars: Dict[str, str] = {}
    pose_var_objs: Dict[str, Set[str]] = {}
    arm_var_touched_objs: Dict[str, Set[str]] = {}

    for node in ast.walk(fn_node):
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            t_node = node.targets[0]
            if isinstance(t_node, ast.Name):
                vname = t_node.id
                vsrc = ast.unparse(node.value)
                if (
                    "ArmTag" in vsrc
                    or ".opposite" in vsrc
                    or vsrc in ("'left'", '"left"', "'right'", '"right"', "self.arm_tag")
                    or vsrc in arm_vars
                    or ("arm" in vname.lower() and ("left" in vsrc or "right" in vsrc or "arm" in vsrc.lower()))
                ):
                    role = _classify_arm_expr(vsrc, arm_vars, param_arm_map)
                    if role != "unknown":
                        arm_vars[vname] = role
                attrs = set(_extract_self_attrs(vsrc))
                for pname, real_obj in param_obj_map.items():
                    if re.search(rf"\b{re.escape(pname)}\b", vsrc):
                        attrs.add(real_obj)
                if attrs:
                    pose_var_objs.setdefault(vname, set()).update(attrs)
        elif isinstance(node, ast.FunctionDef) and node is not fn_node:
            _analyze_function(
                node, methods, obj_roles, same_arm_pairs, opposite_pairs,
                param_obj_map=param_obj_map, param_arm_map=param_arm_map, visited=visited,
            )

    # Transitive closure on pose_var_objs (handles f0 = self.basket...; place_pose = f0 if ... else f1)
    for _ in range(2):
        for node in ast.walk(fn_node):
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                vname = node.targets[0].id
                vsrc = ast.unparse(node.value)
                for pv, pobjs in list(pose_var_objs.items()):
                    if pv != vname and re.search(rf"\b{re.escape(pv)}\b", vsrc):
                        pose_var_objs.setdefault(vname, set()).update(pobjs)

    def _resolve_objs(expr_node) -> Set[str]:
        s = ast.unparse(expr_node)
        out = set(_extract_self_attrs(s))
        for pname, real_obj in param_obj_map.items():
            if re.search(rf"\b{re.escape(pname)}\b", s):
                out.add(real_obj)
        if isinstance(expr_node, ast.Name) and expr_node.id in pose_var_objs:
            out.update(pose_var_objs[expr_node.id])
        else:
            for pv, pobjs in pose_var_objs.items():
                if re.search(rf"\b{re.escape(pv)}\b", s):
                    out.update(pobjs)
        if self_pose_aliases:
            for a in list(out):
                if a in self_pose_aliases:
                    out.discard(a)
                    out.update(self_pose_aliases[a])
        return out

    # Identify simultaneous dual-arm grasps of the SAME object inside a single self.move(a1, a2)
    simul_grasp_ids: Set[int] = set()
    for n in ast.walk(fn_node):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "move":
            if len(n.args) >= 2:
                grasps = [
                    sub for sub in ast.walk(n)
                    if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and sub.func.attr == "grasp_actor"
                ]
                if len(grasps) >= 2:
                    g_objs = [_resolve_objs(g.args[0]) if g.args else set() for g in grasps]
                    for i in range(len(grasps)):
                        for j in range(i + 1, len(grasps)):
                            if g_objs[i] & g_objs[j]:
                                simul_grasp_ids.add(id(grasps[i]))
                                simul_grasp_ids.add(id(grasps[j]))

    if picked_up_objs is None:
        picked_up_objs = set()
    calls_ordered = sorted(
        (n for n in ast.walk(fn_node) if isinstance(n, ast.Call)),
        key=lambda n: (getattr(n, "lineno", 0), getattr(n, "col_offset", 0)),
    )
    for node in calls_ordered:
        if isinstance(node.func, ast.Attribute):
            fname = node.func.attr
            if fname in ("grasp_actor", "place_actor", "get_grasp_pose", "move_to_pose"):
                arm_expr = None
                for kw in node.keywords:
                    if kw.arg == "arm_tag":
                        arm_expr = kw.value
                        break
                if arm_expr is None:
                    if fname == "move_to_pose" and len(node.args) >= 1:
                        arm_expr = node.args[0]
                    elif fname in ("grasp_actor", "place_actor") and len(node.args) >= 2:
                        arm_expr = node.args[1]
                arm_key = ast.unparse(arm_expr) if arm_expr is not None else ""
                arm_role = _classify_arm_expr(arm_key, arm_vars, param_arm_map) if arm_expr is not None else "unknown"

                src_objs = set() if fname == "move_to_pose" else (_resolve_objs(node.args[0]) if node.args else set())
                dst_objs = set()
                if fname == "move_to_pose" and len(node.args) >= 2:
                    dst_objs.update(_resolve_objs(node.args[1]))
                for kw in node.keywords:
                    if kw.arg == "target_pose":
                        dst_objs.update(_resolve_objs(kw.value))

                is_simul_grasp = (fname == "grasp_actor" and id(node) in simul_grasp_ids)
                for o in src_objs:
                    if is_simul_grasp or o not in picked_up_objs:
                        obj_roles.setdefault(o, set()).add(arm_role)
                    if fname == "grasp_actor" and not is_simul_grasp:
                        picked_up_objs.add(o)
                    if arm_key:
                        arm_var_touched_objs.setdefault(arm_key, set()).add(o)
                for o in dst_objs:
                    if o not in picked_up_objs:
                        obj_roles.setdefault(o, set()).add(arm_role)
                    if arm_key:
                        arm_var_touched_objs.setdefault(arm_key, set()).add(o)

                for a in src_objs:
                    for b in dst_objs:
                        if a != b and b not in picked_up_objs:
                            same_arm_pairs.add(tuple(sorted((a, b))))

            elif isinstance(node.func.value, ast.Name) and node.func.value.id == "self" and fname in methods:
                helper = methods[fname]
                arg_names = [a.arg for a in helper.args.args if a.arg != "self"]
                sub_obj_map = dict(param_obj_map)
                sub_arm_map = dict(param_arm_map)
                for idx, arg_node in enumerate(node.args):
                    if idx < len(arg_names):
                        aname = arg_names[idx]
                        objs = _resolve_objs(arg_node)
                        if len(objs) == 1:
                            sub_obj_map[aname] = next(iter(objs))
                        ar = _classify_arm_expr(ast.unparse(arg_node), arm_vars, param_arm_map)
                        if ar != "unknown":
                            sub_arm_map[aname] = ar
                for kw in node.keywords:
                    if kw.arg in arg_names:
                        objs = _resolve_objs(kw.value)
                        if len(objs) == 1:
                            sub_obj_map[kw.arg] = next(iter(objs))
                        ar = _classify_arm_expr(ast.unparse(kw.value), arm_vars, param_arm_map)
                        if ar != "unknown":
                            sub_arm_map[kw.arg] = ar
                _analyze_function(
                    helper, methods, obj_roles, same_arm_pairs, opposite_pairs,
                    param_obj_map=sub_obj_map, param_arm_map=sub_arm_map, visited=visited,
                    self_pose_aliases=self_pose_aliases, picked_up_objs=picked_up_objs,
                )

    for ak1, objs1 in arm_var_touched_objs.items():
        for ak2, objs2 in arm_var_touched_objs.items():
            if ak1 >= ak2:
                continue
            r1 = _classify_arm_expr(ak1, arm_vars, param_arm_map)
            r2 = _classify_arm_expr(ak2, arm_vars, param_arm_map)
            if {r1, r2} in ({"dynamic_x", "dynamic_x_opposite"}, {"self_arm_tag", "self_arm_tag_opposite"}):
                for a in objs1:
                    for b in objs2:
                        if a != b:
                            opposite_pairs.add(tuple(sorted((a, b))))


def _extract_load_actor_bindings(cls_node: ast.ClassDef, line_offset: int = 0) -> Tuple[Dict[int, str], Set[str], Set[str], Dict[str, Set[str]]]:
    """Map source line numbers of creator calls inside load_actors() to self.<attr> names."""
    line_to_attr: Dict[int, str] = {}
    fixed_base_attrs: Set[str] = set()
    list_attrs: Set[str] = set()
    load_fn = None
    for item in cls_node.body:
        if isinstance(item, ast.FunctionDef) and item.name == "load_actors":
            load_fn = item
            break
    if load_fn is None:
        return line_to_attr, fixed_base_attrs, list_attrs, {}

    local_actor_to_self: Dict[str, str] = {}
    for node in ast.walk(load_fn):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "append":
            if isinstance(node.func.value, ast.Attribute) and isinstance(node.func.value.value, ast.Name) and node.func.value.value.id == "self":
                la = node.func.value.attr
                if la not in _SKIP_ATTRS:
                    list_attrs.add(la)
                    for ln in range(node.lineno, (node.end_lineno or node.lineno) + 1):
                        line_to_attr[ln + line_offset] = la
                    if node.args and isinstance(node.args[0], ast.Name):
                        local_actor_to_self[node.args[0].id] = la

    def _is_creator_call(cname: str) -> bool:
        cl = cname.lower()
        return ("create" in cl or "load_actor" in cl) and "table" not in cl and "wall" not in cl

    for node in ast.walk(load_fn):
        t_node = None
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            t_node = node.targets[0]
        elif isinstance(node, ast.AnnAssign):
            t_node = node.target

        if t_node is not None:
            attr = None
            if isinstance(t_node, ast.Attribute) and isinstance(t_node.value, ast.Name) and t_node.value.id == "self":
                attr = t_node.attr
            elif isinstance(t_node, ast.Subscript) and isinstance(t_node.value, ast.Attribute):
                if isinstance(t_node.value.value, ast.Name) and t_node.value.value.id == "self":
                    attr = t_node.value.attr
            elif isinstance(t_node, ast.Name) and t_node.id in local_actor_to_self:
                attr = local_actor_to_self[t_node.id]

            if attr and isinstance(node.value, ast.Call):
                call = node.value
                cname = call.func.id if isinstance(call.func, ast.Name) else (
                    call.func.attr if isinstance(call.func, ast.Attribute) else ""
                )
                if _is_creator_call(cname):
                    for ln in range(call.lineno, (call.end_lineno or call.lineno) + 1):
                        line_to_attr[ln + line_offset] = attr
                    kws = {kw.arg: ast.unparse(kw.value) for kw in call.keywords if kw.arg}
                    if kws.get("fix_root_link") == "True" and kws.get("rotate_rand") != "True":
                        fixed_base_attrs.add(attr)

    # Trace self.<pose_attr> derived from created actors inside load_actors()
    created_now = set(line_to_attr.values())
    local_pose_objs: Dict[str, Set[str]] = {}
    self_pose_aliases: Dict[str, Set[str]] = {}
    for node in sorted(ast.walk(load_fn), key=lambda n: (getattr(n, "lineno", 0), getattr(n, "col_offset", 0))):
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            t_node = node.targets[0]
            vsrc = ast.unparse(node.value)
            refs = {a for a in re.findall(r"self\.([a-zA-Z_][a-zA-Z0-9_]*)", vsrc) if a in created_now}
            for lv, lobjs in local_pose_objs.items():
                if re.search(rf"\b{re.escape(lv)}\b", vsrc):
                    refs.update(lobjs)
            if isinstance(t_node, ast.Name) and refs:
                local_pose_objs.setdefault(t_node.id, set()).update(refs)
            elif isinstance(t_node, ast.Attribute) and isinstance(t_node.value, ast.Name) and t_node.value.id == "self":
                if t_node.attr not in created_now and t_node.attr not in _SKIP_ATTRS and refs:
                    self_pose_aliases.setdefault(t_node.attr, set()).update(refs)

    return line_to_attr, fixed_base_attrs, list_attrs, self_pose_aliases


def get_task_expert_graph(task_cls: type) -> Dict[str, Any]:
    """Return cached Object-Arm Interaction Graph derived purely from task_cls source AST."""
    if task_cls in _GRAPH_CACHE:
        return _GRAPH_CACHE[task_cls]

    result = {
        "attr_region": {},
        "same_arm_pairs": [],
        "opposite_pairs": [],
        "line_to_attr": {},
        "fixed_base_attrs": set(),
        "max_lift_z": 0.0,
        "max_pre_dis": 0.10,
        "has_in_place_quat": False,
        "uses_grasp_actor": True,
    }
    try:
        src_lines, start_lineno = inspect.getsourcelines(task_cls)
        line_offset = start_lineno - 1
        src = "".join(src_lines)
        tree = ast.parse(src)
        cls_node = next((n for n in tree.body if isinstance(n, ast.ClassDef)), None)
        if cls_node is None:
            _GRAPH_CACHE[task_cls] = result
            return result

        methods: Dict[str, ast.FunctionDef] = {
            n.name: n for n in cls_node.body if isinstance(n, ast.FunctionDef)
        }
        play_fn = methods.get("play_once")
        if play_fn is None:
            _GRAPH_CACHE[task_cls] = result
            return result

        line_to_attr, fixed_base_attrs, list_attrs, self_pose_aliases = _extract_load_actor_bindings(cls_node, line_offset=line_offset)

        obj_roles: Dict[str, Set[str]] = {}
        same_arm_pairs: Set[Tuple[str, str]] = set()
        opposite_pairs: Set[Tuple[str, str]] = set()
        _analyze_function(play_fn, methods, obj_roles, same_arm_pairs, opposite_pairs, self_pose_aliases=self_pose_aliases)
        created_attrs = set(line_to_attr.values()) | {
            k for k in obj_roles.keys()
            if not k.endswith("_pose") and not k.endswith("_pos") and k != "qpose_tag"
        }

        attr_region: Dict[str, str] = {}
        for attr in sorted(created_attrs):
            roles = obj_roles.get(attr, set()) - {"unknown"}
            if attr in list_attrs and ("left" in roles and "right" in roles):
                attr_region[attr] = "full"
            elif "left" in roles and "right" in roles:
                attr_region[attr] = "center"
            elif roles == {"left"}:
                attr_region[attr] = "left"
            elif roles == {"right"}:
                attr_region[attr] = "right"
            elif "self_arm_tag" in roles and "self_arm_tag_opposite" in roles:
                attr_region[attr] = "center"
            elif "self_arm_tag" in roles:
                attr_region[attr] = "self_arm_tag"
            elif "self_arm_tag_opposite" in roles:
                attr_region[attr] = "self_arm_tag_opposite"
            elif len(roles) == 1 and next(iter(roles)).startswith("self_cond:"):
                attr_region[attr] = next(iter(roles))
            elif any(r.startswith("self_cond:") for r in roles):
                attr_region[attr] = "center"
            elif "dynamic_other" in roles:
                attr_region[attr] = "center"
            elif "dynamic_x" in roles and "dynamic_x_opposite" in roles:
                attr_region[attr] = "full"
            elif "dynamic_x_opposite" in roles:
                attr_region[attr] = "dynamic_x_opposite"
            elif "dynamic_x" in roles:
                attr_region[attr] = "full"
            else:
                attr_region[attr] = "full"

        clean_same = sorted(p for p in same_arm_pairs if p[0] in created_attrs and p[1] in created_attrs)
        clean_opp = sorted(p for p in opposite_pairs if p[0] in created_attrs and p[1] in created_attrs)

        # Extract action-envelope kinematics metadata from play_once & helper methods (zero task priors)
        max_lift_z = 0.0
        max_pre_dis = 0.0
        has_in_place_quat = False
        uses_grasp_actor = False
        for m_name, m_node in methods.items():
            if m_name in ("setup_demo", "load_actors", "check_success"):
                continue
            for call in ast.walk(m_node):
                if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute):
                    fn_nm = call.func.attr
                    if fn_nm == "grasp_actor":
                        uses_grasp_actor = True
                        for kw in call.keywords:
                            if kw.arg == "pre_grasp_dis" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, (int, float)):
                                max_pre_dis = max(max_pre_dis, float(kw.value.value))
                    elif fn_nm == "place_actor":
                        for kw in call.keywords:
                            if kw.arg == "pre_dis" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, (int, float)):
                                max_pre_dis = max(max_pre_dis, float(kw.value.value))
                    elif fn_nm == "get_grasp_pose":
                        for kw in call.keywords:
                            if kw.arg == "pre_dis" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, (int, float)):
                                max_pre_dis = max(max_pre_dis, float(kw.value.value))
                    elif fn_nm == "move_by_displacement":
                        for kw in call.keywords:
                            if kw.arg == "z" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, (int, float)):
                                if float(kw.value.value) > max_lift_z:
                                    max_lift_z = float(kw.value.value)
                            elif kw.arg == "quat" and not (isinstance(kw.value, ast.Constant) and kw.value.value is None):
                                has_in_place_quat = True

        result = {
            "attr_region": attr_region,
            "same_arm_pairs": clean_same,
            "opposite_pairs": clean_opp,
            "line_to_attr": line_to_attr,
            "fixed_base_attrs": fixed_base_attrs,
            "max_lift_z": float(max_lift_z),
            "max_pre_dis": float(max_pre_dis if max_pre_dis > 0.0 else 0.10),
            "has_in_place_quat": bool(has_in_place_quat),
            "uses_grasp_actor": bool(uses_grasp_actor),
        }
    except Exception:
        pass

    _GRAPH_CACHE[task_cls] = result
    return result


if __name__ == "__main__":
    import importlib, pathlib, sys
    sys.path.insert(0, "/data2/cwd/rt_project/RoboTwin")
    env_dir = pathlib.Path("/data2/cwd/rt_project/RoboTwin/envs")
    skip = {"__init__.py", "_base_task.py", "_GLOBAL_CONFIGS.py", "model_utils.py"}
    tasks = sorted(p.stem for p in env_dir.glob("*.py") if p.name not in skip)
    print(f"=== Auditing AST Object-Arm Graph across all {len(tasks)} tasks (ZERO xlim/ylim read) ===")
    empty = []
    for t in tasks:
        mod = importlib.import_module(f"envs.{t}")
        cls = getattr(mod, t)
        g = get_task_expert_graph(cls)
        if not g["attr_region"]:
            empty.append(t)
        extras = []
        if g["same_arm_pairs"]:
            extras.append(f"same_arm={g['same_arm_pairs']}")
        if g["opposite_pairs"]:
            extras.append(f"opp={g['opposite_pairs']}")
        if g["fixed_base_attrs"]:
            extras.append(f"rear_fix={sorted(g['fixed_base_attrs'])}")
        ext_s = (" | " + ", ".join(extras)) if extras else ""
        print(f"  {t:26s}: {g['attr_region']}{ext_s}")
    print(f"\nEMPTY tasks: {len(empty)} -> {empty}")
