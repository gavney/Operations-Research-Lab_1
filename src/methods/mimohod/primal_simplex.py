from __future__ import annotations

from src.core.problem import LinearTask, SolveResult

EPS = 1e-9


def _clean_zero(value: float) -> float:
    return 0.0 if abs(value) < 1e-12 else value


def _validate_task(task: LinearTask) -> SolveResult | None:
    obj = task.get("objective_coefficients")
    matrix = task.get("constraint_matrix")
    rhs = task.get("right_sides")
    signs = task.get("constraint_signs")
    if not obj or not matrix or rhs is None or signs is None:
        return {
            "status": "infeasible",
            "plan": None,
            "objective_value": None,
            "steps": [],
            "message": "Задача пуста или не заданы обязательные поля.",
        }
    if len(rhs) != len(matrix) or len(signs) != len(matrix):
        return {
            "status": "infeasible",
            "plan": None,
            "objective_value": None,
            "steps": [],
            "message": "Размеры матрицы, знаков и правых частей не согласованы.",
        }
    if any(len(row) != len(obj) for row in matrix):
        return {
            "status": "infeasible",
            "plan": None,
            "objective_value": None,
            "steps": [],
            "message": "Число коэффициентов строки не совпадает с числом переменных.",
        }
    if any(sign not in ("<=", ">=", "=") for sign in signs):
        return {
            "status": "infeasible",
            "plan": None,
            "objective_value": None,
            "steps": [],
            "message": "Поддерживаются только знаки <=, >=, =.",
        }
    xi_signs = task.get("constraint_signs_of_xi")
    if xi_signs is not None:
        if len(xi_signs) != len(obj):
            return {
                "status": "infeasible",
                "plan": None,
                "objective_value": None,
                "steps": [],
                "message": "Число знаков переменных не совпадает с числом переменных.",
            }
        if any(sign not in (">=", "<=", "∀") for sign in xi_signs):
            return {
                "status": "infeasible",
                "plan": None,
                "objective_value": None,
                "steps": [],
                "message": "Поддерживаются только знаки переменных >=, <=, ∀.",
            }
    return None


def _normalize_variable_signs(task: LinearTask):
    """Преобразует x <= 0 и свободные переменные в неотрицательные переменные."""
    obj = [float(x) for x in task["objective_coefficients"]]
    A = [[float(v) for v in row] for row in task["constraint_matrix"]]
    xi_signs = list(task.get("constraint_signs_of_xi") or [">="] * len(obj))

    normalized_obj: list[float] = []
    normalized_A = [[] for _ in A]
    mapping: list[list[tuple[int, float]]] = []
    var_names: list[str] = []

    for j, xi_sign in enumerate(xi_signs):
        col = len(normalized_obj)
        if xi_sign == "<=":
            normalized_obj.append(-obj[j])
            for i in range(len(A)):
                normalized_A[i].append(-A[i][j])
            mapping.append([(col, -1.0)])
            var_names.append(f"x{j + 1}'")
        elif xi_sign == "∀":
            normalized_obj.append(obj[j])
            normalized_obj.append(-obj[j])
            for i in range(len(A)):
                normalized_A[i].append(A[i][j])
                normalized_A[i].append(-A[i][j])
            mapping.append([(col, 1.0), (col + 1, -1.0)])
            var_names.append(f"x{j + 1}+")
            var_names.append(f"x{j + 1}-")
        else:
            normalized_obj.append(obj[j])
            for i in range(len(A)):
                normalized_A[i].append(A[i][j])
            mapping.append([(col, 1.0)])
            var_names.append(f"x{j + 1}")

    normalized = LinearTask(
        objective_coefficients=normalized_obj,
        constraint_matrix=normalized_A,
        constraint_signs=list(task["constraint_signs"]),
        right_sides=[float(v) for v in task["right_sides"]],
        maximize=task["maximize"],
        constraint_signs_of_xi=[">="] * len(normalized_obj),
    )
    return normalized, mapping, var_names


def _restore_original_plan(normalized_plan: list[float], mapping: list[list[tuple[int, float]]]) -> list[float]:
    plan = [0.0] * len(mapping)
    for j, terms in enumerate(mapping):
        plan[j] = _clean_zero(sum(coefficient * normalized_plan[col] for col, coefficient in terms))
    return plan


def _normalize_task_with_mapping(task: LinearTask):
    """Приводим задачу к виду max, b >= 0 и неотрицательным переменным."""
    variable_normalized, mapping, var_names = _normalize_variable_signs(task)
    obj = list(variable_normalized["objective_coefficients"])
    A = [list(row) for row in variable_normalized["constraint_matrix"]]
    b = list(variable_normalized["right_sides"])
    signs = list(variable_normalized["constraint_signs"])

    if not variable_normalized["maximize"]:
        obj = [-x for x in obj]

    new_task = LinearTask(
        objective_coefficients=obj,
        constraint_matrix=A,
        constraint_signs=signs,
        right_sides=b,
        maximize=True,
        constraint_signs_of_xi=[">="] * len(obj),
    )

    for i, sign in enumerate(new_task["constraint_signs"]):
        if new_task["right_sides"][i] < 0:
            new_task["right_sides"][i] = -new_task["right_sides"][i]
            new_task["constraint_matrix"][i] = [-v for v in new_task["constraint_matrix"][i]]
            if sign == ">=":
                new_task["constraint_signs"][i] = "<="
            elif sign == "<=":
                new_task["constraint_signs"][i] = ">="

    return new_task, mapping, var_names


def _find_basis_var(rows: list[list[float]], rhs: list[float], signs: list[str],
                    row_idx: int, n_original: int, used_cols: set[int]) -> tuple[int, float] | None:
    m = len(rows)
    for j in range(n_original):
        if j in used_cols:
            continue
        if abs(rows[row_idx][j] - 1.0) < EPS and all(abs(rows[k][j]) < EPS for k in range(m) if k != row_idx):
            return j, 1.0
    for j in range(n_original):
        if j in used_cols:
            continue
        if not all(abs(rows[k][j]) < EPS for k in range(m) if k != row_idx):
            continue
        val = rows[row_idx][j]
        if val > EPS or (signs[row_idx] == "=" and abs(rhs[row_idx]) < EPS and abs(val) > EPS):
            return j, val
    return None


def _prepare_table(task: LinearTask, var_names: list[str] | None = None):
    """Строим табличную форму с единичным начальным базисом."""
    obj = list(task["objective_coefficients"])
    rows = task["constraint_matrix"]
    rhs = list(task["right_sides"])
    signs = list(task["constraint_signs"])

    n_original = len(obj)
    if var_names is None:
        var_names = [f"x{j + 1}" for j in range(n_original)]

    row_basis: list[tuple[int, float] | None] = [None] * len(rows)
    used_cols: set[int] = set()
    slack_names = []
    surplus_names = []
    artificial_names = []
    total_cols = n_original

    for i, sign in enumerate(signs):
        if sign == "<=":
            slack_names.append(f"s{i + 1}")
            total_cols += 1
        elif sign in (">=", "="):
            if sign == ">=":
                surplus_names.append(f"u{i + 1}")
                total_cols += 1
            found = _find_basis_var(rows, rhs, signs, i, n_original, used_cols)
            if found is not None:
                row_basis[i] = found
                used_cols.add(found[0])
            else:
                artificial_names.append(f"w{i + 1}")
                total_cols += 1

    matrix = [[0.0 for _ in range(total_cols)] for _ in range(len(rows))]
    scaled_rhs = [_clean_zero(v) for v in rhs]
    obj_vec = [0.0 for _ in range(total_cols)]
    basis = []

    for j in range(n_original):
        obj_vec[j] = obj[j]

    slack_col = n_original
    surplus_col = slack_col + len(slack_names)
    artificial_col = surplus_col + len(surplus_names)

    for i, sign in enumerate(signs):
        row = [0.0 for _ in range(total_cols)]
        found = row_basis[i]
        scale = found[1] if found is not None else 1.0
        for j in range(n_original):
            row[j] = _clean_zero(rows[i][j] / scale)
        if found is not None:
            row[found[0]] = 1.0
            scaled_rhs[i] = _clean_zero(scaled_rhs[i] / scale)

        if sign == "<=":
            row[slack_col] = 1.0
            basis.append(slack_col)
            slack_col += 1
        elif sign == ">=":
            row[surplus_col] = -1.0
            surplus_col += 1
            if found is not None:
                basis.append(found[0])
            else:
                row[artificial_col] = 1.0
                basis.append(artificial_col)
                artificial_col += 1
        elif sign == "=":
            if found is not None:
                basis.append(found[0])
            else:
                row[artificial_col] = 1.0
                basis.append(artificial_col)
                artificial_col += 1

        matrix[i] = row

    return {
        "A": matrix,
        "b": scaled_rhs,
        "c": obj_vec,
        "basis": basis,
        "var_names": list(var_names) + slack_names + surplus_names + artificial_names,
        "total_cols": total_cols,
        "n_art": len(artificial_names),
    }


def _delta_values(table: dict, objective: list[float]) -> list[float]:
    A = table["A"]
    basis = table["basis"]
    m = len(A)
    n = len(objective)
    c_B = [objective[basis[i]] for i in range(m)]
    deltas = []
    for j in range(n):
        val = sum(c_B[i] * A[i][j] for i in range(m)) - objective[j]
        deltas.append(0.0 if abs(val) < 1e-12 else val)
    return deltas


def _pivot(table: dict, row: int, col: int) -> None:
    A = table["A"]
    b = table["b"]
    p = A[row][col]
    if abs(p) < EPS:
        raise ValueError("Нулевой ведущий элемент.")

    for j in range(len(A[row])):
        A[row][j] = _clean_zero(A[row][j] / p)
    A[row][col] = 1.0
    b[row] = _clean_zero(b[row] / p)
    if -EPS < b[row] < 0.0:
        b[row] = 0.0

    for i in range(len(A)):
        if i == row:
            continue
        factor = A[i][col]
        if abs(factor) < EPS:
            A[i][col] = 0.0
            continue
        for j in range(len(A[i])):
            A[i][j] = _clean_zero(A[i][j] - factor * A[row][j])
        A[i][col] = 0.0
        b[i] = _clean_zero(b[i] - factor * b[row])
        if -EPS < b[i] < 0.0:
            b[i] = 0.0

    table["basis"][row] = col


def _make_step(table: dict, kind: str, iteration: int, deltas: list[float],
               entering: int | None = None, leaving: int | None = None) -> dict:
    c, basis = table["c"], table["basis"]
    return {
        "step": kind,
        "iteration": iteration,
        "basis": list(basis),
        "A": [row[:] for row in table["A"]],
        "b": table["b"][:],
        "deltas": deltas[:],
        "value": _clean_zero(sum(c[basis[i]] * table["b"][i] for i in range(len(basis)))),
        "var_names": list(table["var_names"]),
        "entering": entering,
        "leaving": leaving,
    }


def _solve_table(task: LinearTask, objective: list[float], max_iter: int = 1000,
                 table: dict | None = None, forbidden=()) -> dict:
    if table is None:
        table = _prepare_table(task)
    table["c"] = list(objective) + [0.0] * (table["total_cols"] - len(objective))
    steps: list[dict] = []
    degenerate_streak = 0

    for _ in range(max_iter):
        deltas = _delta_values(table, table["c"])
        basis_set = set(table["basis"])
        cand = [
            j for j in range(len(deltas))
            if j not in forbidden and j not in basis_set and deltas[j] < -EPS
        ]
        if not cand:
            steps.append(_make_step(table, "optimal", len(steps), deltas))
            return {"table": table, "steps": steps, "status": "optimal"}

        if degenerate_streak > 0:
            entering = cand[0]
        else:
            entering = min(cand, key=lambda j: deltas[j])

        rows = [
            (max(0.0, table["b"][i]) / table["A"][i][entering], i)
            for i in range(len(table["A"]))
            if table["A"][i][entering] > EPS
        ]
        if not rows:
            steps.append(_make_step(table, "unbounded", len(steps), deltas, entering))
            return {"table": table, "steps": steps, "status": "unbounded"}

        min_ratio = min(r for r, _ in rows)
        ratio_tol = EPS * max(1.0, min_ratio)
        tied = [i for r, i in rows if r <= min_ratio + ratio_tol]
        leaving = min(tied, key=lambda i: table["basis"][i])

        steps.append(_make_step(table, "pivot", len(steps), deltas, entering, leaving))
        _pivot(table, leaving, entering)
        degenerate_streak = degenerate_streak + 1 if min_ratio <= EPS else 0

    return {"table": table, "steps": steps, "status": "iteration_limit"}


def _build_solution(original: LinearTask, task: LinearTask, variable_mapping, result: dict) -> SolveResult:
    status = result["status"]
    if status != "optimal":
        message = (
            "Целевая функция не ограничена."
            if status == "unbounded"
            else "Превышен лимит итераций."
        )
        return {
            "status": status,
            "plan": None,
            "objective_value": None,
            "steps": result["steps"],
            "message": message,
        }

    table = result["table"]
    n = len(original["objective_coefficients"])
    normalized_plan = [0.0] * len(task["objective_coefficients"])
    for row_idx, col in enumerate(table["basis"]):
        if col < len(normalized_plan):
            normalized_plan[col] = table["b"][row_idx]

    plan = _restore_original_plan(normalized_plan, variable_mapping)
    objective_value = _clean_zero(sum(original["objective_coefficients"][j] * plan[j] for j in range(n)))

    return {
        "status": "optimal",
        "plan": plan,
        "objective_value": objective_value,
        "steps": result["steps"],
        "message": None,
    }


def solve_primal_simplex(task: LinearTask) -> SolveResult:
    """Прямой симплекс по шагам из лекции: max, b>=0, канонический вид."""
    err = _validate_task(task)
    if err is not None:
        return err

    original = task
    normalized_task, variable_mapping, var_names = _normalize_task_with_mapping(task)
    table = _prepare_table(normalized_task, var_names=var_names)

    if table["n_art"] > 0:
        from src.methods.mimohod.artificial_basis import _solve_artificial_normalized
        return _solve_artificial_normalized(original, normalized_task, variable_mapping, var_names, table=table)

    result = _solve_table(normalized_task, normalized_task["objective_coefficients"], max_iter=1000, table=table)
    return _build_solution(original, normalized_task, variable_mapping, result)
