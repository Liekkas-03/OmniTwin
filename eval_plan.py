#!/usr/bin/env python3
"""Reusable multi-GPU planning-only evaluator for RoboTwin (with optional Ours.custom_dr / Ours.obstacle_true)."""

import argparse
import copy
import glob
import inspect
import json
import math
import os
import pickle
import re
import shutil
import subprocess
import sys
import time
from collections import Counter

import numpy as np
import yaml

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def discover_all_tasks():
    """Return sorted list of all task names in envs/*.py that subclass Base_Task."""
    envs_dir = os.path.join(REPO_ROOT, "envs")
    tasks = []
    for path in sorted(glob.glob(os.path.join(envs_dir, "*.py"))):
        bn = os.path.basename(path)
        if bn.startswith("_"):
            continue
        name = bn[:-3]
        try:
            txt = open(path, "r", encoding="utf-8", errors="ignore").read()
        except Exception:
            continue
        if re.search(rf"class\s+{re.escape(name)}\s*\(\s*Base_Task\s*\)", txt):
            tasks.append(name)
    return tasks


def quat_angle_deg(q0, q1) -> float:
    q0 = np.asarray(q0, dtype=float)
    q1 = np.asarray(q1, dtype=float)
    n0, n1 = np.linalg.norm(q0), np.linalg.norm(q1)
    if n0 < 1e-8 or n1 < 1e-8:
        return 0.0
    dot = min(1.0, max(-1.0, abs(float(np.dot(q0 / n0, q1 / n1)))))
    return float(2.0 * math.degrees(math.acos(dot)))


def detect_free_gpus(max_used_mib: int = 1000):
    """Return list of GPU indices with memory usage strictly below max_used_mib."""
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    free = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2 and int(parts[1]) < max_used_mib:
            free.append(int(parts[0]))
    return free


def apply_runtime_overrides(args):
    """Apply optional CLI overrides (--padding, --activation_dist, --trajopt_seeds) without modifying source files."""
    if args.custom_dr and args.padding is not None:
        import Ours.custom_dr.custom_prohibit_and_clutter as cpac
        import Ours.custom_dr.true_random_dr as trdr

        orig_rebuild = cpac.rebuild_per_object_prohibit_areas
        pad_val = float(args.padding)

        def _override_rebuild(task_env, padding=pad_val):
            return orig_rebuild(task_env, padding=pad_val)

        cpac.rebuild_per_object_prohibit_areas = _override_rebuild
        trdr.rebuild_per_object_prohibit_areas = _override_rebuild

    if args.activation_dist is not None or args.trajopt_seeds is not None:
        from curobo.wrap.reacher.motion_gen import MotionGenConfig

        orig_load = MotionGenConfig.load_from_robot_config
        act_dist = args.activation_dist
        seeds = args.trajopt_seeds

        def _override_load(*a, **kw):
            if act_dist is not None:
                kw["collision_activation_distance"] = float(act_dist)
            if seeds is not None and "num_graph_seeds" not in kw:
                kw["num_trajopt_seeds"] = int(seeds)
            return orig_load(*a, **kw)

        MotionGenConfig.load_from_robot_config = staticmethod(_override_load)


def build_base_args(task_name: str, task_config: str, camera_type: str, cd, CONFIGS_PATH: str):
    with open(os.path.join(CONFIGS_PATH, f"{task_config}.yml"), "r", encoding="utf-8") as f:
        run_args = yaml.load(f.read(), Loader=yaml.FullLoader)
    run_args["task_name"] = task_name
    run_args["task_config"] = task_config
    with open(os.path.join(CONFIGS_PATH, "_embodiment_config.yml"), "r", encoding="utf-8") as f:
        emb_types = yaml.load(f.read(), Loader=yaml.FullLoader)
    emb = run_args.get("embodiment")
    run_args["left_robot_file"] = emb_types[emb[0]]["file_path"]
    run_args["right_robot_file"] = emb_types[emb[0]]["file_path"]
    run_args["dual_arm_embodied"] = True
    run_args["left_embodiment_config"] = cd.get_embodiment_config(run_args["left_robot_file"])
    run_args["right_embodiment_config"] = cd.get_embodiment_config(run_args["right_robot_file"])
    run_args["embodiment_name"] = str(emb[0])
    run_args["render_freq"] = 0
    run_args["use_seed"] = False
    run_args["save_data"] = False
    run_args["collect_data"] = False
    run_args["need_plan"] = True
    if camera_type:
        run_args["camera"] = dict(run_args["camera"])
        run_args["camera"]["head_camera_type"] = camera_type
        run_args["camera"]["wrist_camera_type"] = camera_type
    return run_args


def run_worker(args):
    if args.obstacle_true:
        import Ours.obstacle_true  # noqa: F401
    if args.custom_dr:
        import Ours.custom_dr.true_random_dr as trdr
        assert trdr._PATCHED
    if args.expert_fix:
        import Ours.expert_fix as efix
        assert efix.PATCHED_TASKS
    extract_scene_layout = None
    if args.record_layout:
        from Ours.scene_metrics import extract_scene_layout

    apply_runtime_overrides(args)

    import envs._base_task as bt_mod

    if args.obstacle_true:
        assert "/Ours/obstacle_true/_base_task.py" in bt_mod.__file__, bt_mod.__file__
    else:
        assert "/envs/_base_task.py" in bt_mod.__file__, bt_mod.__file__

    orig_get_clutter = bt_mod.Base_Task.get_cluttered_table

    def _obs_get_cluttered_table(self, *a, **kw):
        before = set(self.scene.get_all_actors())
        res = orig_get_clutter(self, *a, **kw)
        self._eval_clutter_entities = [e for e in self.scene.get_all_actors() if e not in before]
        return res

    bt_mod.Base_Task.get_cluttered_table = _obs_get_cluttered_table

    import scripts.collect_data as cd
    from envs._GLOBAL_CONFIGS import CONFIGS_PATH

    jobs = json.loads(args._jobs_json)
    all_results = []
    mode_tag = (
        f"custom_dr={int(args.custom_dr)} obstacle_true={int(args.obstacle_true)} "
        f"pad={args.padding} act={args.activation_dist} seeds={args.trajopt_seeds} save_traj={int(args.save_traj)}"
    )

    for task_name, s0, s1 in jobs:
        seeds = list(range(s0, s1))
        base_args = build_base_args(task_name, args.task_config, args.camera, cd, CONFIGS_PATH)
        task_env = cd.class_decorator(task_name)

        staging_dir = ""
        if args.save_traj and args._staging_dir:
            staging_dir = os.path.join(args._staging_dir, task_name)
            os.makedirs(staging_dir, exist_ok=True)

        warm_ok = False
        for wseed in [999, 998, 997, 996, 995]:
            try:
                task_env.setup_demo(now_ep_num=0, seed=wseed, **copy.deepcopy(base_args))
                warm_ok = True
                break
            except Exception:
                pass
            finally:
                try:
                    task_env.close_env()
                except Exception:
                    pass
        print(f"[GPU {args._gpu}] START {task_name} [{s0}..{s1-1}] ({mode_tag}, warmup={warm_ok})", flush=True)

        task_res = []
        for idx, seed in enumerate(seeds, 1):
            t0 = time.time()
            try:
                ra = copy.deepcopy(base_args)
                ra["left_joint_path"] = []
                ra["right_joint_path"] = []
                task_env._eval_clutter_entities = []
                task_env.setup_demo(now_ep_num=0, seed=seed, **ra)
                scene_layout = extract_scene_layout(task_env) if extract_scene_layout is not None else None
                use_task_clutter_api = hasattr(task_env, "check_clutter_no_collision")
                snaps = []
                if not use_task_clutter_api:
                    clut_ents = getattr(task_env, "_s100_clutter_entities", None)
                    if clut_ents is None:
                        clut_ents = getattr(task_env, "_eval_clutter_entities", [])
                    snaps = [
                        (np.array(e.get_pose().p, dtype=float), np.array(e.get_pose().q, dtype=float), e)
                        for e in clut_ents
                    ]
                task_env.play_once()
                plan_ok = bool(task_env.plan_success)
                check_ok = bool(task_env.check_success()) if plan_ok else False
                joints_ok = True
                if plan_ok and check_ok and hasattr(task_env, "planned_joints_legal"):
                    joints_ok, _ = task_env.planned_joints_legal()
                    joints_ok = bool(joints_ok)

                if use_task_clutter_api:
                    clutter_ok, max_dp_cm, max_rot_deg = task_env.check_clutter_no_collision(
                        args.max_dp_cm, args.max_rot_deg
                    )
                    clutter_ok = bool(clutter_ok)
                    max_dp_cm = float(max_dp_cm)
                    max_rot_deg = float(max_rot_deg)
                    collided_clutters = (
                        task_env.get_clutter_collision_details(args.max_dp_cm, args.max_rot_deg)
                        if hasattr(task_env, "get_clutter_collision_details")
                        else []
                    )
                else:
                    max_dp_cm, max_rot_deg = 0.0, 0.0
                    collided_clutters = []
                    for p0, q0, e in snaps:
                        ep = e.get_pose()
                        dp = float(np.linalg.norm(np.array(ep.p, dtype=float) - p0)) * 100.0
                        drot = quat_angle_deg(q0, ep.q)
                        if dp > max_dp_cm:
                            max_dp_cm = dp
                        if drot > max_rot_deg:
                            max_rot_deg = drot
                        if dp >= args.max_dp_cm or drot >= args.max_rot_deg:
                            collided_clutters.append({
                                "name": e.get_name(),
                                "dp_cm": round(dp, 2),
                                "rot_deg": round(drot, 1),
                            })
                    clutter_ok = bool(max_dp_cm < args.max_dp_cm and max_rot_deg < args.max_rot_deg)
                gen_ok = bool(plan_ok and check_ok and joints_ok)
                clean = bool(gen_ok and clutter_ok)

                traj_saved = False
                if args.save_traj and staging_dir and plan_ok:
                    traj_path = os.path.join(staging_dir, f"seed_{seed}.pkl")
                    traj_data = {
                        "left_joint_path": copy.deepcopy(getattr(task_env, "left_joint_path", [])),
                        "right_joint_path": copy.deepcopy(getattr(task_env, "right_joint_path", [])),
                    }
                    with open(traj_path, "wb") as tfh:
                        pickle.dump(traj_data, tfh)
                    traj_saved = True

                rec = {
                    "task": task_name,
                    "seed": seed,
                    "gpu": args._gpu,
                    "plan_ok": plan_ok,
                    "check_ok": check_ok,
                    "joints_ok": joints_ok,
                    "gen_ok": gen_ok,
                    "clutter_ok": clutter_ok,
                    "clean": clean,
                    "max_dp_cm": round(max_dp_cm, 2),
                    "max_rot_deg": round(max_rot_deg, 1),
                    "collided_clutters": collided_clutters,
                    "traj_saved": traj_saved,
                    "sec": round(time.time() - t0, 1),
                    "error": "",
                }
                if scene_layout is not None and (gen_ok or clean):
                    rec["layout"] = scene_layout
            except Exception as ex:
                rec = {
                    "task": task_name,
                    "seed": seed,
                    "gpu": args._gpu,
                    "plan_ok": False,
                    "check_ok": False,
                    "joints_ok": False,
                    "gen_ok": False,
                    "clutter_ok": False,
                    "clean": False,
                    "max_dp_cm": 0.0,
                    "max_rot_deg": 0.0,
                    "collided_clutters": [],
                    "traj_saved": False,
                    "sec": round(time.time() - t0, 1),
                    "error": f"{type(ex).__name__}: {ex}",
                }
            finally:
                try:
                    task_env.close_env()
                except Exception:
                    pass

            task_res.append(rec)
            all_results.append(rec)
            if idx % 5 == 0 or idx == len(seeds):
                with open(args._out, "w", encoding="utf-8") as fh:
                    json.dump(all_results, fh, indent=2, ensure_ascii=False)
            tag = (
                "CLEAN" if rec["clean"]
                else ("GEN_COL" if rec["gen_ok"]
                else ("JFAIL" if (rec["plan_ok"] and rec["check_ok"] and not rec["joints_ok"])
                else ("ERR" if rec["error"] else ("CHKFAIL" if rec["plan_ok"] else "PFAIL"))))
            )
            if idx % 10 == 0 or idx <= 2 or idx == len(seeds):
                print(
                    f"[GPU {args._gpu}] {task_name} ({idx}/{len(seeds)}) s={seed} -> {tag} "
                    f"dp={rec['max_dp_cm']}cm ({rec['sec']}s) {rec['error'][:65]}",
                    flush=True,
                )

        print(
            f"[GPU {args._gpu}] DONE {task_name} [{s0}..{s1-1}] "
            f"gen={sum(1 for r in task_res if r['gen_ok'])} clean={sum(1 for r in task_res if r['clean'])}",
            flush=True,
        )


def build_gpu_schedule(tasks, start_seed: int, attempts: int, gpus):
    gpu_jobs = {g: [] for g in gpus}
    n_tasks = len(tasks)
    n_gpus = len(gpus)
    if n_gpus >= n_tasks:
        base_g = n_gpus // n_tasks
        rem_g = n_gpus % n_tasks
        gi = 0
        for ti, task in enumerate(tasks):
            k = base_g + (1 if ti < rem_g else 0)
            chunk = attempts // k
            rem_s = attempts % k
            cur = start_seed
            for j in range(k):
                sz = chunk + (1 if j < rem_s else 0)
                if sz > 0:
                    gpu_jobs[gpus[gi]].append((task, cur, cur + sz))
                cur += sz
                gi += 1
    else:
        for ti, task in enumerate(tasks):
            g = gpus[ti % n_gpus]
            gpu_jobs[g].append((task, start_seed, start_seed + attempts))
    return {g: jobs for g, jobs in gpu_jobs.items() if jobs}


def finalize_trajectories(out_dir: str, staging_root: str, merged, tasks):
    """Organize staged per-seed pkls into collect_data-compatible traj/<task>/{seed.txt,_traj_data/episode*.pkl} + debug_traj/."""
    by_task = {}
    for r in merged:
        by_task.setdefault(r["task"], []).append(r)

    traj_stats = {"clean_saved": 0, "debug_saved": 0}
    traj_root = os.path.join(out_dir, "traj")
    for task in tasks:
        rs = sorted(by_task.get(task, []), key=lambda x: x["seed"])
        t_dir = os.path.join(traj_root, task)
        clean_dir = os.path.join(t_dir, "_traj_data")
        debug_dir = os.path.join(t_dir, "debug_traj")
        os.makedirs(clean_dir, exist_ok=True)
        os.makedirs(debug_dir, exist_ok=True)

        clean_seeds = []
        for r in rs:
            if not r.get("traj_saved"):
                continue
            src = os.path.join(staging_root, task, f"seed_{r['seed']}.pkl")
            if not os.path.exists(src):
                continue
            if r["clean"]:
                ep_idx = len(clean_seeds)
                dst = os.path.join(clean_dir, f"episode{ep_idx}.pkl")
                shutil.move(src, dst)
                clean_seeds.append(r["seed"])
                traj_stats["clean_saved"] += 1
            else:
                tag = (
                    "colgen" if r["gen_ok"]
                    else ("jfail" if (r["check_ok"] and not r["joints_ok"]) else "chkfail")
                )
                dst = os.path.join(debug_dir, f"{tag}_seed_{r['seed']}.pkl")
                shutil.move(src, dst)
                traj_stats["debug_saved"] += 1

        with open(os.path.join(t_dir, "seed.txt"), "w", encoding="utf-8") as sf:
            sf.write(" ".join(str(s) for s in clean_seeds))

    if os.path.isdir(staging_root):
        shutil.rmtree(staging_root, ignore_errors=True)
    return traj_stats


def summarize(records, tasks):
    by_task = {}
    for r in records:
        by_task.setdefault(r["task"], []).append(r)

    rows = []
    tot = Counter()
    for task in tasks:
        rs = by_task.get(task, [])
        n = len(rs)
        unstable = sum(1 for r in rs if r["error"].startswith("UnStableError"))
        other_errs = Counter(
            r["error"].split(":")[0]
            for r in rs
            if r["error"] and not r["error"].startswith("UnStableError")
        )
        other_err_n = sum(other_errs.values())
        plan_ok = sum(1 for r in rs if r["plan_ok"])
        check_ok = sum(1 for r in rs if r["check_ok"])
        gen_ok = sum(1 for r in rs if r["gen_ok"])
        joint_fail = check_ok - gen_ok
        clean = sum(1 for r in rs if r["clean"])
        col_gen = gen_ok - clean
        chk_fail = plan_ok - check_ok
        pfail = n - unstable - other_err_n - plan_ok
        valid = n - unstable
        row = {
            "task": task,
            "attempts": n,
            "unstable": unstable,
            "valid": valid,
            "plan_ok": plan_ok,
            "gen_ok": gen_ok,
            "clean": clean,
            "col_gen": col_gen,
            "joint_fail": joint_fail,
            "other_err": other_err_n,
            "other_err_types": dict(other_errs),
            "pfail": pfail,
            "chk_fail": chk_fail,
            "valid_gen_pct": round(100.0 * gen_ok / valid, 1) if valid else 0.0,
            "valid_clean_pct": round(100.0 * clean / valid, 1) if valid else 0.0,
        }
        rows.append(row)
        for k in ("attempts", "unstable", "valid", "plan_ok", "gen_ok", "clean", "col_gen", "joint_fail", "other_err", "pfail", "chk_fail"):
            tot[k] += row[k]

    total_row = {
        "task": "TOTAL",
        **{k: tot[k] for k in ("attempts", "unstable", "valid", "plan_ok", "gen_ok", "clean", "col_gen", "joint_fail", "other_err", "pfail", "chk_fail")},
        "valid_gen_pct": round(100.0 * tot["gen_ok"] / tot["valid"], 1) if tot["valid"] else 0.0,
        "valid_clean_pct": round(100.0 * tot["clean"] / tot["valid"], 1) if tot["valid"] else 0.0,
    }
    return rows, total_row


def resolve_effective_config(args, tasks, gpus):
    """Collect CLI arguments and actual effective module defaults (arm workspace & cuRobo buffers)."""
    eff_padding = args.padding
    arm_workspace = None
    if args.custom_dr:
        import Ours.custom_dr.custom_prohibit_and_clutter as cpac
        import Ours.custom_dr.true_random_dr as trdr
        if eff_padding is None:
            sig = inspect.signature(cpac.rebuild_per_object_prohibit_areas)
            eff_padding = float(sig.parameters["padding"].default)
        arm_workspace = {
            "left_shoulder_xy": list(trdr.ARM_LEFT_SHOULDER_XY),
            "right_shoulder_xy": list(trdr.ARM_RIGHT_SHOULDER_XY),
            "reach_r_min": float(getattr(trdr, "ARM_REACH_R_MIN", 0.0)),
            "reach_r_max_topdown": float(trdr.ARM_REACH_R_MAX_TOPDOWN),
            "reach_r_max_horiz": float(trdr.ARM_REACH_R_MAX_HORIZ),
            "midline_margin": float(trdr.ARM_MIDLINE_MARGIN),
            "camera_border_margin": float(trdr.CAMERA_BORDER_MARGIN),
        }

    eff_act_dist = args.activation_dist
    eff_seeds = args.trajopt_seeds
    planner_path = os.path.join(REPO_ROOT, "envs", "robot", "planner.py")
    if os.path.exists(planner_path):
        ptxt = open(planner_path, "r", encoding="utf-8").read()
        if eff_act_dist is None:
            m = re.search(r"collision_activation_distance\s*=\s*([0-9.]+)", ptxt)
            eff_act_dist = float(m.group(1)) if m else 0.025
        if eff_seeds is None:
            m = re.search(r"num_trajopt_seeds\s*=\s*(\d+)", ptxt)
            eff_seeds = int(m.group(1)) if m else 1

    sphere_buffer = None
    curobo_yml = os.path.join(REPO_ROOT, "assets", "embodiments", "aloha-agilex", "curobo_left.yml")
    if os.path.exists(curobo_yml):
        m = re.search(r"collision_sphere_buffer\s*:\s*([0-9.]+)", open(curobo_yml, "r", encoding="utf-8").read())
        if m:
            sphere_buffer = float(m.group(1))

    return {
        "tasks": tasks,
        "num_tasks": len(tasks),
        "start_seed": args.start_seed,
        "attempts": args.attempts,
        "task_config": args.task_config,
        "camera": args.camera,
        "custom_dr": args.custom_dr,
        "obstacle_true": args.obstacle_true,
        "expert_fix": args.expert_fix,
        "record_layout": args.record_layout,
        "save_traj": args.save_traj,
        "padding": eff_padding,
        "activation_dist": eff_act_dist,
        "trajopt_seeds": eff_seeds,
        "collision_sphere_buffer": sphere_buffer,
        "arm_workspace": arm_workspace,
        "max_dp_cm": args.max_dp_cm,
        "max_rot_deg": args.max_rot_deg,
        "gpus": gpus,
    }


def run_master(args):
    if len(args.tasks) == 1 and args.tasks[0].lower() == "all":
        tasks = discover_all_tasks()
        print(f"[MASTER] Discovered all {len(tasks)} tasks from envs/", flush=True)
    else:
        tasks = list(args.tasks)

    if args.gpus.strip().lower() == "auto":
        gpus = detect_free_gpus(max_used_mib=1000)
        if not gpus:
            raise RuntimeError("No free GPUs (<1000 MiB used) found! Please specify --gpus manually.")
        print(f"[MASTER] Auto-selected free GPUs: {gpus}", flush=True)
    else:
        gpus = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
        if not gpus:
            raise ValueError("No GPUs specified.")

    if not args.out_dir:
        mode = (
            ("customDR_" if args.custom_dr else "origDR_")
            + ("obsTrue" if args.obstacle_true else "obsFalse")
        )
        if args.padding is not None:
            mode += f"_pad{args.padding}"
        if args.activation_dist is not None:
            mode += f"_act{args.activation_dist}"
        if args.trajopt_seeds is not None:
            mode += f"_s{args.trajopt_seeds}"
        ts = time.strftime("%Y%m%d_%H%M%S")
        args.out_dir = os.path.join(REPO_ROOT, "Ours", "eval_results", f"{mode}_{ts}")
    os.makedirs(args.out_dir, exist_ok=True)

    staging_root = os.path.join(args.out_dir, "_staging_traj") if args.save_traj else ""
    if staging_root:
        os.makedirs(staging_root, exist_ok=True)

    schedule = build_gpu_schedule(tasks, args.start_seed, args.attempts, gpus)
    procs = []
    out_files = []
    t_all = time.time()

    for gpu_id, jobs in schedule.items():
        of = os.path.join(args.out_dir, f"worker_gpu{gpu_id}.json")
        lf = os.path.join(args.out_dir, f"worker_gpu{gpu_id}.log")
        if os.path.exists(of):
            os.remove(of)
        print(f"[MASTER] Launch GPU {gpu_id}: {len(jobs)} jobs -> {[j[0] for j in jobs]}", flush=True)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        env["PYTHONUNBUFFERED"] = "1"
        cmd = [
            sys.executable,
            os.path.abspath(__file__),
            "--_worker",
            "--_gpu", str(gpu_id),
            "--_jobs_json", json.dumps(jobs),
            "--_out", of,
            "--task_config", args.task_config,
            "--camera", args.camera,
            "--max_dp_cm", str(args.max_dp_cm),
            "--max_rot_deg", str(args.max_rot_deg),
        ]
        if args.custom_dr:
            cmd.append("--custom_dr")
        if args.obstacle_true:
            cmd.append("--obstacle_true")
        if args.expert_fix:
            cmd.append("--expert_fix")
        if args.record_layout:
            cmd.append("--record_layout")
        if args.save_traj:
            cmd.extend(["--save_traj", "--_staging_dir", staging_root])
        if args.padding is not None:
            cmd.extend(["--padding", str(args.padding)])
        if args.activation_dist is not None:
            cmd.extend(["--activation_dist", str(args.activation_dist)])
        if args.trajopt_seeds is not None:
            cmd.extend(["--trajopt_seeds", str(args.trajopt_seeds)])
        log_fh = open(lf, "w", encoding="utf-8")
        p = subprocess.Popen(cmd, cwd=REPO_ROOT, env=env, stdout=log_fh, stderr=subprocess.STDOUT)
        procs.append((gpu_id, p, log_fh))
        out_files.append(of)

    exit_codes = {}
    for gpu_id, p, log_fh in procs:
        rc = p.wait()
        log_fh.close()
        exit_codes[f"gpu{gpu_id}"] = rc
        print(f"[MASTER] GPU {gpu_id} finished rc={rc}", flush=True)

    merged = []
    for of in out_files:
        if os.path.exists(of):
            with open(of, "r", encoding="utf-8") as f:
                merged.extend(json.load(f))
    task_order = {t: i for i, t in enumerate(tasks)}
    merged.sort(key=lambda r: (task_order.get(r["task"], 999), r["seed"]))

    traj_stats = None
    if args.save_traj:
        traj_stats = finalize_trajectories(args.out_dir, staging_root, merged, tasks)
        print(f"[MASTER] Trajectories finalized: {traj_stats}", flush=True)

    rows, total_row = summarize(merged, tasks)
    elapsed_s = round(time.time() - t_all, 1)
    coverage_clean = None
    coverage_gen_ok = None
    if args.record_layout:
        from Ours.scene_metrics import compute_6_metrics, format_metrics_table
        coverage_clean = compute_6_metrics(merged, tasks, subset="clean")
        coverage_gen_ok = compute_6_metrics(merged, tasks, subset="gen_ok")

    summary = {
        "config": resolve_effective_config(args, tasks, gpus),
        "elapsed_s": elapsed_s,
        "exit_codes": exit_codes,
        "traj_stats": traj_stats,
        "coverage_clean": coverage_clean,
        "coverage_gen_ok": coverage_gen_ok,
        "per_task": rows,
        "total": total_row,
        "results": merged,
    }
    final_path = os.path.join(args.out_dir, "summary.json")
    with open(final_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n[MASTER] ALL DONE in {elapsed_s}s -> {final_path}")
    print("| Task | Tries | UnStable | Valid | GenOK | Clean | ColGen | JFail | OtherErr | PFAIL | ChkFail | Valid Gen% | Valid Clean% |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows + [total_row]:
        print(
            f"| {r['task']} | {r['attempts']} | {r['unstable']} | {r['valid']} | "
            f"{r['gen_ok']} | {r['clean']} | {r['col_gen']} | {r['joint_fail']} | "
            f"{r['other_err']} | {r['pfail']} | {r['chk_fail']} | "
            f"{r['valid_gen_pct']:.1f}% | {r['valid_clean_pct']:.1f}% |"
        )
    if coverage_clean is not None:
        print(format_metrics_table(coverage_clean, "6-Metric Scene Coverage (Clean)"))
        if not args.obstacle_true:
            print(format_metrics_table(coverage_gen_ok, "6-Metric Scene Coverage (Raw GenOK)"))


def parse_args():
    ap = argparse.ArgumentParser(description="Multi-GPU planning-only evaluator for RoboTwin Ours modules.")
    ap.add_argument("--tasks", nargs="+", default=["click_bell"], help="Task name(s) or 'all' for all 50 RoboTwin tasks")
    ap.add_argument("--attempts", type=int, default=100, help="Number of seed attempts per task (default: 100)")
    ap.add_argument("--start_seed", type=int, default=0, help="Starting seed (default: 0)")
    ap.add_argument("--task_config", type=str, default="demo_randomized", help="Task config YAML name")
    ap.add_argument("--camera", type=str, default="Large_D435", help="Camera type override (empty to keep YAML default)")
    ap.add_argument("--custom_dr", action="store_true", help="Enable Ours.custom_dr.true_random_dr")
    ap.add_argument("--obstacle_true", action="store_true", help="Enable Ours.obstacle_true")
    ap.add_argument("--expert_fix", action="store_true", help="Enable Ours/expert_fix compliant play_once patches")
    ap.add_argument("--record_layout", action="store_true", help="Record initial target/clutter layout and compute 6-metric scene coverage")
    ap.add_argument("--save_traj", action="store_true", help="Save seed.txt + _traj_data/episode*.pkl (clean) and debug_traj/*.pkl (ColGen/ChkFail/JFail)")
    ap.add_argument("--padding", type=float, default=None, help="Runtime override for custom_dr prohibit padding (m)")
    ap.add_argument("--activation_dist", type=float, default=None, help="Runtime override for cuRobo collision_activation_distance (m)")
    ap.add_argument("--trajopt_seeds", type=int, default=None, help="Runtime override for single-arm num_trajopt_seeds")
    ap.add_argument("--gpus", type=str, default="auto", help="Comma-separated GPU IDs or 'auto' (default: auto)")
    ap.add_argument("--out_dir", type=str, default="", help="Output directory (auto-generated if omitted)")
    ap.add_argument("--max_dp_cm", type=float, default=1.5, help="Clutter collision displacement threshold (cm)")
    ap.add_argument("--max_rot_deg", type=float, default=8.0, help="Clutter collision rotation threshold (deg)")
    # Internal worker arguments
    ap.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--_gpu", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--_jobs_json", type=str, default="[]", help=argparse.SUPPRESS)
    ap.add_argument("--_out", type=str, default="", help=argparse.SUPPRESS)
    ap.add_argument("--_staging_dir", type=str, default="", help=argparse.SUPPRESS)
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args._worker:
        run_worker(args)
    else:
        run_master(args)
