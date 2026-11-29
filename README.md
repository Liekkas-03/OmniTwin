# OmniTwin

Full-workspace domain randomization (`custom_dr`) and final clutter-collision filtering & contact attribution (`obstacle_true`) built as a zero-intrusion overlay on top of RoboTwin (base commit `ea8b21121ebb3cd201ff5b3fe361944ac94eda3f`).

## Structure
- `custom_dr/`: Full-workspace target sampling (`Large_D435` FOV ∩ Aloha dual-arm reachable workspace), tight per-object prohibit boxes (`padding=0.04`), and full-table clutter generation.
- `obstacle_true/`: Runtime-injected `_base_task.py` and `collect_data.py` providing final clutter collision filtering (`max_dp < 1.5 cm`, `max_rot < 8 deg`) and violated-clutter contact attribution (`first_hitter`, `primary_hitter`, `hitters`) on top of stock empty-table cuRobo planning.
- `eval_plan.py`: Multi-GPU planning-only evaluator with `--tasks all`, `--save_traj`, `--gpus auto`, and runtime hyperparameter overrides.
- `baseline/`: 50-task × 100-attempt baseline evaluation snapshot (`summary.json` with 307 `ColGen` contact attributions + `master.log`).
