from __future__ import annotations

from src.core.problem import LinearTask, SolveResult
from src.methods.mimohod.primal_simplex import (
    EPS,
    _build_solution,
    _delta_values,
    _make_step,
    _normalize_task_with_mapping,
    _pivot,
    _prepare_table,
    _solve_table,
    _validate_task,
)


def _solve_artificial_normalized(
    original: LinearTask,
    task: LinearTask,
    variable_mapping: list[list[tuple[int, float]]],
    var_names: list[str],
    table: dict | None = None,
) -> SolveResult:
    if table is None:
        table = _prepare_table(task, var_names=var_names)
    n_art = table["n_art"]

    if n_art == 0:
        result = _solve_table(task, task["objective_coefficients"], table=table)
        return _build_solution(original, task, variable_mapping, result)

    total = table["total_cols"]
    art = set(range(total - n_art, total))

    aux_c = [0.0] * total
    for j in art:
        aux_c[j] = -1.0

    phase1 = _solve_table(task, aux_c, table=table)
    phase1_steps = phase1["steps"]
    for st in phase1_steps:
        st["phase"] = 1
    table = phase1["table"]

    if phase1["status"] == "iteration_limit":
        return {
            "status": "iteration_limit",
            "plan": None,
            "objective_value": None,
            "steps": phase1_steps,
            "message": "Превышен лимит итераций в фазе 1.",
        }

    has_positive_art = any(
        abs(table["b"][i]) > 1e-7
        for i, col in enumerate(table["basis"])
        if col in art
    )
    if phase1["status"] != "optimal" or has_positive_art:
        return {
            "status": "infeasible",
            "plan": None,
            "objective_value": None,
            "steps": phase1_steps,
            "message": "Исходная система несовместна: искусственные переменные не обнуляются.",
        }

    did_cleanup_pivot = False
    drop_rows: set[int] = set()
    for i, col in enumerate(list(table["basis"])):
        if col not in art:
            continue
        table["b"][i] = 0.0
        j = next(
            (
                col_idx for col_idx in range(total)
                if col_idx not in art
                and col_idx not in table["basis"]
                and table["A"][i][col_idx] > EPS
            ),
            None,
        )
        if j is None:
            j = next(
                (
                    col_idx for col_idx in range(total)
                    if col_idx not in art
                    and col_idx not in table["basis"]
                    and abs(table["A"][i][col_idx]) > EPS
                ),
                None,
            )
        if j is not None:
            if not did_cleanup_pivot and phase1_steps and phase1_steps[-1]["step"] == "optimal":
                phase1_steps.pop()
            deltas = _delta_values(table, aux_c)
            step = _make_step(table, "pivot", len(phase1_steps), deltas, entering=j, leaving=i)
            step["phase"] = 1
            phase1_steps.append(step)
            _pivot(table, i, j)
            did_cleanup_pivot = True
        else:
            drop_rows.add(i)

    if did_cleanup_pivot:
        deltas = _delta_values(table, aux_c)
        opt_step = _make_step(table, "optimal", len(phase1_steps), deltas)
        opt_step["phase"] = 1
        phase1_steps.append(opt_step)

    if drop_rows:
        keep = [i for i in range(len(table["A"])) if i not in drop_rows]
        table["A"] = [table["A"][i] for i in keep]
        table["b"] = [table["b"][i] for i in keep]
        table["basis"] = [table["basis"][i] for i in keep]

    phase2 = _solve_table(task, task["objective_coefficients"], table=table, forbidden=art)
    for st in phase2["steps"]:
        st["phase"] = 2
    steps = phase1_steps + phase2["steps"]

    return _build_solution(
        original,
        task,
        variable_mapping,
        {"status": phase2["status"], "table": phase2["table"], "steps": steps},
    )


def solve_artificial_basis(task: LinearTask) -> SolveResult:
    """Метод искусственного базиса (двухфазный)."""
    err = _validate_task(task)
    if err is not None:
        return err

    normalized_task, variable_mapping, var_names = _normalize_task_with_mapping(task)
    return _solve_artificial_normalized(task, normalized_task, variable_mapping, var_names)
