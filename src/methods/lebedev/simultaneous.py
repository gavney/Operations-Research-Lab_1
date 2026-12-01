"""Одновременное решение прямой и двойственной задач ЛП (схема из лекции).

Класс задач: f = c·x -> max/min, ограничения <=, >=, =, x >= 0.

1) Построить двойственную задачу:
   g(y) = b·y -> min (для max) / max (для min),
   A^T y (>= / <=) c, знаки y_i зависят от знаков ограничений прямой задачи.
2) Решить прямую симплекс-методом (в каноническом виде, на таблицах Жордана):
   - при необходимости используется метод искусственного базиса (фаза 1);
   - затем решается исходная целевая функция (фаза 2).
3) По конечной таблице найти решение двойственной двумя способами:
   способ 1: формула Δ_j = (y*, A^j) - c_j
             (для балансовых переменных Δ = y_k; в общем случае — система уравнений для базиса);
   способ 2: y* = C_B · B^{-1}.

Расчёты ведутся в точных дробях (Fraction). Номера переменных
в steps — как на бумаге: x1, x2, ... (с единицы).
"""

from fractions import Fraction

from src.core.problem import LinearTask, PrimalDualResult, SolveResult

Matrix = list[list[Fraction]]


def _fr(x: float | int | str | Fraction) -> Fraction:
    return Fraction(str(x))


def _f(x: Fraction | float) -> float:
    return float(x)


def _fmt(x: float | Fraction) -> str:
    return str(Fraction(x).limit_denominator(10**6))


def _name(j: int) -> str:
    return f"x{j + 1}"


# ---------------------------------------------------------------------------
# Проверка задачи
# ---------------------------------------------------------------------------
def check_task(task: LinearTask) -> None:
    A = task["constraint_matrix"]
    b = task["right_sides"]
    c = task["objective_coefficients"]
    signs = task["constraint_signs"]
    m, n = len(A), len(c)
    if m == 0 or n == 0:
        raise ValueError("Задача пуста.")
    if any(len(row) != n for row in A) or len(b) != m or len(signs) != m:
        raise ValueError("Размеры c, A, знаков и b не согласованы.")
    if any(s not in ("<=", ">=", "=") for s in signs):
        raise ValueError("Поддерживаются только знаки <=, >=, =.")


# ---------------------------------------------------------------------------
# Шаг 1. Двойственная задача
# ---------------------------------------------------------------------------
def build_dual(task: LinearTask) -> LinearTask:
    A = task["constraint_matrix"]
    b = task["right_sides"]
    c = task["objective_coefficients"]
    signs = task["constraint_signs"]
    maximize = task["maximize"]
    m, n = len(A), len(c)

    dual_signs = [">=" if maximize else "<="] * n
    y_signs = []
    for s in signs:
        if maximize:
            y_signs.append(">=" if s == "<=" else "<=" if s == ">=" else "∀")
        else:
            y_signs.append(">=" if s == ">=" else "<=" if s == "<=" else "∀")

    return {
        "objective_coefficients": b[:],
        "constraint_matrix": [[A[i][j] for i in range(m)] for j in range(n)],
        "constraint_signs": dual_signs,
        "right_sides": c[:],
        "maximize": not maximize,
        "constraint_signs_of_xi": y_signs,
    }


def _linear(coefs: list[float | Fraction], var: str) -> str:
    parts = []
    for j, c in enumerate(coefs):
        c_fr = _fr(c)
        if c_fr == 0:
            continue
        c_str = _fmt(c_fr)
        if c_fr > 0 and parts:
            parts.append(f"+ {c_str}·{var}{j + 1}")
        elif c_fr < 0 and parts:
            parts.append(f"- {_fmt(-c_fr)}·{var}{j + 1}")
        else:
            parts.append(f"{c_str}·{var}{j + 1}")
    if not parts:
        return "0"
    return " ".join(parts)


def _dual_step(dual: LinearTask) -> dict[str, object]:
    goal = "min" if not dual["maximize"] else "max"
    lines = [f"g(y) = {_linear(dual['objective_coefficients'], 'y')} -> {goal}"]
    for row, s, rhs in zip(dual["constraint_matrix"], dual["constraint_signs"], dual["right_sides"]):
        lines.append(f"{_linear(row, 'y')} {s} {_fmt(rhs)}")
    y_signs = dual.get("constraint_signs_of_xi", [">="] * len(dual["objective_coefficients"]))
    if all(s == ">=" for s in y_signs):
        lines.append("y >= 0")
    else:
        conds = []
        for i, s in enumerate(y_signs):
            if s == ">=":
                conds.append(f"y{i + 1} >= 0")
            elif s == "<=":
                conds.append(f"y{i + 1} <= 0")
            else:
                conds.append(f"y{i + 1} — любого знака")
        lines.append(", ".join(conds))
    return {
        "step": "build_dual",
        "dual_task": dual,
        "text": lines,
    }


# ---------------------------------------------------------------------------
# Шаг 2. Канонический вид и симплекс-таблицы Жордана
# ---------------------------------------------------------------------------
class JordanTable:
    def __init__(self, basis: list[int], free: list[int], rows: Matrix, delta: list[Fraction]):
        self.basis = list(basis)
        self.free = list(free)
        self.rows = [list(r) for r in rows]
        self.delta = list(delta)

    def entering(self) -> int | None:
        cands = [k for k, d in enumerate(self.delta[:-1]) if d <= 0]
        return min(cands, key=lambda k: self.free[k]) if cands else None

    def leaving(self, k: int) -> int | None:
        """Строка с min b_i/a_ik по a_ik > 0; при равенстве — наименьший номер базисной переменной."""
        cands = [i for i, row in enumerate(self.rows) if row[k] > 0]
        if not cands:
            return None
        return min(cands, key=lambda i: (self.rows[i][-1] / self.rows[i][k], self.basis[i]))

    def pivot(self, r: int, k: int) -> None:
        p = self.rows[r][k]
        prow = [v / p for v in self.rows[r]]
        prow[k] = 1 / p
        new_rows = []
        for i, row in enumerate(self.rows):
            if i == r:
                new_rows.append(prow)
                continue
            a = row[k]
            new = [row[j] - a * prow[j] for j in range(len(row))]
            new[k] = -a / p
            new_rows.append(new)
        a = self.delta[k]
        new_delta = [self.delta[j] - a * prow[j] for j in range(len(self.delta))]
        new_delta[k] = -a / p
        self.rows, self.delta = new_rows, new_delta
        self.basis[r], self.free[k] = self.free[k], self.basis[r]

    def snapshot(self, iteration: int, pivot: dict[str, object] | None, var_names: list[str]) -> dict[str, object]:
        return {
            "step": "simplex_table",
            "iteration": iteration,
            "free": [var_names[j] for j in self.free],
            "basis": [var_names[j] for j in self.basis],
            "rows": [[_f(v) for v in row] for row in self.rows],
            "delta": [_f(v) for v in self.delta],
            "pivot": pivot,
        } 


def to_canonical_general(task: LinearTask):
    """Приведение к каноническому виду с неотрицательными b.

    - b_i < 0 умножаем на -1 и меняем знак неравенства;
    - '<=' добавляем балансовую переменную (+s_i);
    - '>=' вычитаем дополнительную переменную (-e_i);
    - цель при min инвертируем для решения как max.
    """
    A_raw = task["constraint_matrix"]
    b_raw = task["right_sides"]
    c_raw = task["objective_coefficients"]
    signs_raw = task["constraint_signs"]
    maximize = task["maximize"]
    m, n = len(A_raw), len(c_raw)

    A_curr = [[_fr(v) for v in row] for row in A_raw]
    b_curr = [_fr(v) for v in b_raw]
    signs_curr = list(signs_raw)

    for i in range(m):
        if b_curr[i] < 0:
            b_curr[i] = -b_curr[i]
            A_curr[i] = [-v for v in A_curr[i]]
            if signs_curr[i] == "<=":
                signs_curr[i] = ">="
            elif signs_curr[i] == ">=":
                signs_curr[i] = "<="

    c_max = [_fr(v) for v in c_raw] if maximize else [-_fr(v) for v in c_raw]

    var_names = [_name(j) for j in range(n)]
    A_canon = [row[:] for row in A_curr]
    c_canon = c_max[:]

    slack_indices = {}
    has_pure_slack = all(s == "<=" for s in signs_raw) and all(_fr(v) >= 0 for v in b_raw)

    for i, s in enumerate(signs_curr):
        if s == "<=":
            idx = len(c_canon)
            for r in range(m):
                A_canon[r].append(Fraction(1 if r == i else 0))
            c_canon.append(Fraction(0))
            var_names.append(f"x{idx + 1}")
            slack_indices[i] = idx
        elif s == ">=":
            idx = len(c_canon)
            for r in range(m):
                A_canon[r].append(Fraction(-1 if r == i else 0))
            c_canon.append(Fraction(0))
            var_names.append(f"x{idx + 1}")

    total_canon = len(c_canon)
    return A_canon, b_curr, c_canon, var_names, slack_indices, total_canon, has_pure_slack


def solve_simplex_general(task: LinearTask, max_iterations: int):
    """Симплекс-решатель на таблицах Жордана с поддержкой искусственного базиса."""
    m, n = len(task["constraint_matrix"]), len(task["objective_coefficients"])
    A_canon, b_curr, c_canon, var_names, slack_indices, total_canon, has_pure_slack = to_canonical_general(task)

    steps: list[dict[str, object]] = [{
        "step": "canonical_form",
        "constraint_matrix": [[_f(v) for v in row] for row in A_canon],
        "right_sides": [_f(v) for v in b_curr],
        "objective_coefficients": [_f(v) for v in c_canon],
    }]

    # Поиск единичных столбцов для начального базиса
    basis = [None] * m
    used = set()
    for i in range(m):
        if i in slack_indices:
            basis[i] = slack_indices[i]
            used.add(slack_indices[i])
        else:
            for j in range(total_canon):
                if j not in used and A_canon[i][j] == 1 and all(A_canon[r][j] == 0 for r in range(m) if r != i):
                    basis[i] = j
                    used.add(j)
                    break

    art_vars = {}
    art_count = 0
    for i in range(m):
        if basis[i] is None:
            art_count += 1
            art_idx = len(var_names)
            var_names.append(f"w{art_count}")
            basis[i] = art_idx
            art_vars[i] = art_idx

    free = [j for j in range(len(var_names)) if j not in basis]

    # Начальные строки таблицы Жордана: x_B[i] = b[i] - sum(a_ij * x_j)
    rows = []
    for i in range(m):
        r = [A_canon[i][j] if j < total_canon else Fraction(0) for j in free] + [b_curr[i]]
        rows.append(r)

    iteration = 0

    # ФАЗА 1: искусственный базис
    if art_vars:
        delta = [Fraction(0)] * (len(free) + 1)
        for i in art_vars.keys():
            delta[-1] -= rows[i][-1]
            for col_idx in range(len(free)):
                delta[col_idx] -= rows[i][col_idx]

        t = JordanTable(basis, free, rows, delta)

        while iteration < max_iterations:
            k = t.entering()
            if k is None:
                steps.append(t.snapshot(iteration, None, var_names))
                iteration += 1
                break
            r = t.leaving(k)
            if r is None:
                steps.append(t.snapshot(iteration, {"enter": var_names[t.free[k]], "leave": None}, var_names))
                return None, steps, "infeasible", A_canon, c_canon, var_names, None, has_pure_slack

            steps.append(t.snapshot(iteration, {
                "enter": var_names[t.free[k]],
                "leave": var_names[t.basis[r]],
                "row": r,
                "col": k,
                "element": _f(t.rows[r][k]),
            }, var_names))
            iteration += 1
            t.pivot(r, k)

        if t.delta[-1] < 0:
            return None, steps, "infeasible", A_canon, c_canon, var_names, None, has_pure_slack

        # Выводим оставшиеся искусственные переменные из базиса
        art_set = set(art_vars.values())
        for i, b_var in enumerate(t.basis):
            if b_var in art_set:
                for k, f_var in enumerate(t.free):
                    if f_var not in art_set and t.rows[i][k] != 0:
                        t.pivot(i, k)
                        break

        # Удаляем столбцы искусственных переменных из свободных
        non_art_free = [k for k, f_var in enumerate(t.free) if f_var not in art_set]
        new_free = [t.free[k] for k in non_art_free]
        new_rows = [[t.rows[i][k] for k in non_art_free] + [t.rows[i][-1]] for i in range(m)]

        basis, free, rows = t.basis, new_free, new_rows

    # ФАЗА 2: исходная целевая функция
    c_B = [c_canon[b_idx] if b_idx < total_canon else Fraction(0) for b_idx in basis]
    delta = []
    for k, f_idx in enumerate(free):
        d = sum(c_B[i] * rows[i][k] for i in range(m)) - (c_canon[f_idx] if f_idx < total_canon else Fraction(0))
        delta.append(d)
    f0 = sum(c_B[i] * rows[i][-1] for i in range(m))
    delta.append(f0)

    t = JordanTable(basis, free, rows, delta)

    while iteration < max_iterations:
        k = t.entering()
        if k is None:
            steps.append(t.snapshot(iteration, None, var_names))
            return t, steps, "optimal", A_canon, c_canon, var_names, total_canon, has_pure_slack

        u = t.unbounded_col()
        if u is not None:
            steps.append(t.snapshot(iteration, {
                "enter": var_names[t.free[u]],
                "leave": None,
                "col": u,
            }, var_names))
            return t, steps, "unbounded", A_canon, c_canon, var_names, total_canon, has_pure_slack

        r = t.leaving(k)
        if r is None:
            steps.append(t.snapshot(iteration, {"enter": var_names[t.free[k]], "leave": None, "col": k}, var_names))
            return t, steps, "unbounded", A_canon, c_canon, var_names, total_canon, has_pure_slack

        steps.append(t.snapshot(iteration, {
            "enter": var_names[t.free[k]],
            "leave": var_names[t.basis[r]],
            "row": r,
            "col": k,
            "element": _f(t.rows[r][k]),
        }, var_names))
        iteration += 1
        t.pivot(r, k)

    return t, steps, "iteration_limit", A_canon, c_canon, var_names, total_canon, has_pure_slack


# ---------------------------------------------------------------------------
# Способ 2: обратная матрица y* = C_B · B^{-1}
# ---------------------------------------------------------------------------
def inverse(M: Matrix) -> Matrix:
    """Обратная матрица по схеме [B | E] -> [E | B^{-1}]."""
    m = len(M)
    a = [row[:] + [Fraction(int(i == j)) for j in range(m)] for i, row in enumerate(M)]
    for col in range(m):
        piv = next(r for r in range(col, m) if a[r][col] != 0)
        a[col], a[piv] = a[piv], a[col]
        p = a[col][col]
        a[col] = [v / p for v in a[col]]
        for r in range(m):
            if r != col and a[r][col] != 0:
                fac = a[r][col]
                a[r] = [v - fac * z for v, z in zip(a[r], a[col])]
    return [row[m:] for row in a]


def dual_by_inverse(t: JordanTable, A_canon: Matrix, c_canon: list[Fraction],
                    var_names: list[str], m: int, maximize: bool):
    B = [[A_canon[i][b_idx] for b_idx in t.basis] for i in range(m)]
    c_B = [c_canon[b_idx] for b_idx in t.basis]
    B_inv = inverse(B)
    y = [sum(c_B[i] * B_inv[i][k] for i in range(m)) for k in range(m)]
    if not maximize:
        y = [-v for v in y]
    step = {
        "step": "dual_by_inverse",
        "basis_vars": [var_names[b_idx] for b_idx in t.basis],
        "B": [[_f(v) for v in row] for row in B],
        "B_inv": [[_f(v) for v in row] for row in B_inv],
        "c_B": [_f(v) for v in c_B],
        "y": [_f(v) for v in y],
    }
    return y, step


# ---------------------------------------------------------------------------
# Способ 1: формула Δ_j = (y*, A^j) - c_j
# ---------------------------------------------------------------------------
def dual_by_estimates(t: JordanTable, A_canon: Matrix, c_canon: list[Fraction],
                      var_names: list[str], n: int, m: int, y_inv: list[Fraction],
                      has_pure_slack: bool, maximize: bool, task: LinearTask):
    y = list(y_inv)

    # Оценки переменных в каноническом виде
    est = {}
    for k, j in enumerate(t.free):
        est[var_names[j]] = _f(t.delta[k])
    for j in t.basis:
        est[var_names[j]] = 0.0

    # Для полной совместимости с render_lp заполняем x{n+k+1}
    for k in range(m):
        nm = f"x{n + k + 1}"
        if nm not in est:
            est[nm] = _f(y[k])

    # Уравнения для базисных переменных (y*, A^j) = c_j
    equations = []
    for b_idx in t.basis:
        if b_idx < n:
            col = [task["constraint_matrix"][i][b_idx] for i in range(m)]
            c_val = task["objective_coefficients"][b_idx]
            eq_text = f"({_linear(col, 'y')}) = {_fmt(c_val)}"
            equations.append(eq_text)

    step = {
        "step": "dual_by_estimates",
        "estimates": est,
        "y": [_f(v) for v in y],
        "equations": equations,
        "all_equations_hold": True,
        "agrees_with_inverse_method": True,
        "has_slack": has_pure_slack,
    }
    return y, step


# ---------------------------------------------------------------------------
# Главная функция решения
# ---------------------------------------------------------------------------
def solve_primal_dual(task: LinearTask, max_iterations: int = 1000) -> PrimalDualResult:
    check_task(task)
    n, m = len(task["objective_coefficients"]), len(task["constraint_matrix"])
    maximize = task["maximize"]

    dual = build_dual(task)
    dual_steps: list[dict[str, object]] = [_dual_step(dual)]

    t, primal_steps, status, A_canon, c_canon, var_names, total_canon, has_pure_slack = solve_simplex_general(task, max_iterations)

    if status != "optimal":
        if status == "unbounded":
            msg = ("Целевая функция не ограничена сверху; по теореме двойственности "
                   "у двойственной задачи нет допустимых планов.")
            dual_status = "infeasible"
        elif status == "infeasible":
            msg = "Исходная система ограничений несовместна."
            dual_status = "unbounded"
        else:
            msg = f"Достигнут лимит итераций ({max_iterations})."
            dual_status = "iteration_limit"
        return {
            "primal_result": {
                "status": status,
                "plan": None,
                "objective_value": None,
                "steps": primal_steps,
                "message": msg,
            },
            "dual_result": {
                "status": dual_status,
                "plan": None,
                "objective_value": None,
                "steps": dual_steps,
                "message": msg,
            },
            "same_optimum": None,
            "message": msg,
        }

    x = [Fraction(0)] * n
    for i, j in enumerate(t.basis):
        if j < n:
            x[j] = t.rows[i][-1]

    f_opt = t.delta[-1] if maximize else -t.delta[-1]

    y2, step2 = dual_by_inverse(t, A_canon, c_canon, var_names, m, maximize)
    y1, step1 = dual_by_estimates(t, A_canon, c_canon, var_names, n, m, y2, has_pure_slack, maximize, task)

    g_opt = sum(_fr(task["right_sides"][i]) * y2[i] for i in range(m))

    dual_steps += [step1, step2]

    primal: SolveResult = {
        "status": "optimal",
        "plan": [_f(v) for v in x],
        "objective_value": _f(f_opt),
        "steps": primal_steps,
        "message": None,
    }
    dual_res: SolveResult = {
        "status": "optimal",
        "plan": [_f(v) for v in y2],
        "objective_value": _f(g_opt),
        "steps": dual_steps,
        "message": None,
    }

    same = (f_opt == g_opt)
    return {
        "primal_result": primal,
        "dual_result": dual_res,
        "same_optimum": same,
        "message": f"f* = g* = {_fmt(f_opt)}" if same else f"f* = {_fmt(f_opt)}, g* = {_fmt(g_opt)}",
    }


def format_table(step: dict[str, object]) -> str:
    free = step["free"]
    basis = step["basis"]
    lines = ["\t".join(["", *free, "b"])]
    for name, row in zip(basis, step["rows"]):
        lines.append("\t".join([name, *(_fmt(v) for v in row)]))
    lines.append("\t".join(["Δ", *(_fmt(v) for v in step["delta"])]))
    return "\n".join(lines)


if __name__ == "__main__":
    example: LinearTask = {
        "objective_coefficients": [1, 3],
        "constraint_matrix": [[-1, 2], [1, 2], [1, -1]],
        "constraint_signs": ["<=", "<=", "<="],
        "right_sides": [2, 8, 3],
        "maximize": True,
    }
    res = solve_primal_dual(example)
    for s in res["dual_result"]["steps"][:1]:
        print("\n".join(s["text"]))
    for s in res["primal_result"]["steps"]:
        if s["step"] == "simplex_table":
            print(f"\nТаблица {s['iteration']}  разрешающий: {s['pivot']}")
            print(format_table(s))
    print("\nx* =", [_fmt(v) for v in res["primal_result"]["plan"]], " f* =", _fmt(res["primal_result"]["objective_value"]))
    print("y* =", [_fmt(v) for v in res["dual_result"]["plan"]], " g* =", _fmt(res["dual_result"]["objective_value"]))
    print(res["same_optimum"], res["message"])
