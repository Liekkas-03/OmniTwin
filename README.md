# OmniTwin

Full-workspace domain randomization (`custom_dr`) and obstacle-aware collision-free planning & filtering (`obstacle_true`) built as a zero-intrusion overlay on top of RoboTwin (base commit `ea8b21121ebb3cd201ff5b3fe361944ac94eda3f`).

## Structure
- `custom_dr/`: Full-workspace target sampling (`Large_D435` FOV ∩ Aloha dual-arm reachable workspace), tight per-object prohibit boxes (`padding=0.04`), and full-table clutter generation.
- `obstacle_true/`: Runtime-injected `planner.py`, `robot.py`, `_base_task.py`, and `collect_data.py` adding clutter OBBs into cuRobo (`collision_activation_distance=0.01`, `num_trajopt_seeds=1`), final clutter collision filtering (`max_dp < 1.5 cm`, `max_rot < 8 deg`), and violated-clutter contact attribution.
- `eval_plan.py`: Multi-GPU planning-only evaluator with `--tasks all`, `--save_traj`, `--gpus auto`, and runtime hyperparameter overrides.
- `baseline/`: 50-task × 100-attempt baseline evaluation snapshot (`summary.json` with 307 `ColGen` contact attributions + `master.log`).
