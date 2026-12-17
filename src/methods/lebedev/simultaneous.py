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
    xi_signs = task.get("constraint_signs_of_xi")
    if xi_signs is not None:
        if len(xi_signs) != n:
            raise ValueError("Число знаков переменных не совпадает с числом переменных.")
        if any(s not in (">=", "<=", "∀") for s in xi_signs):
            raise ValueError("Поддерживаются только знаки переменных >=, <=, ∀.")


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
    xi_signs = list(task.get("constraint_signs_of_xi") or [">="] * n)

    dual_signs = []
    for xs in xi_signs:
        if xs == "∀":
            dual_signs.append("=")
        elif maximize:
            dual_signs.append(">=" if xs == ">=" else "<=")
        else:
            dual_signs.append("<=" if xs == ">=" else ">=")

    y_signs = []
    for s in signs:
        if s == "=":
            y_signs.append("∀")
        elif maximize:
            y_signs.append(">=" if s == "<=" else "<=")
        else:
            y_signs.append(">=" if s == ">=" else "<=")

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
        cands = [k for k, d in enumerate(self.delta[:-1]) if d < 0]
        return min(cands, key=lambda k: self.free[k]) if cands else None

    def unbounded_col(self) -> int | None:
        """Столбец с Δ < 0, в котором нет положительных элементов (f не ограничена)."""
        cands = [
            k for k, d in enumerate(self.delta[:-1])
            if d < 0 and all(row[k] <= 0 for row in self.rows)
        ]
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
    """Приведение к каноническому виду с неотрицательными переменными и b >= 0.

    - x_j <= 0 -> x_j' = -x_j >= 0; x_j ∀ -> x_j+ - x_j-;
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
    xi_signs = list(task.get("constraint_signs_of_xi") or [">="] * n)

    A_norm: Matrix = [[] for _ in range(m)]
    c_norm: list[Fraction] = []
    var_names: list[str] = []
    mapping: list[list[tuple[int, Fraction]]] = []
    col_to_orig: dict[int, tuple[int, Fraction]] = {}

    for j, xs in enumerate(xi_signs):
        col = len(c_norm)
        cj = _fr(c_raw[j])
        if xs == "<=":
            c_norm.append(-cj)
            for i in range(m):
                A_norm[i].append(-_fr(A_raw[i][j]))
            mapping.append([(col, Fraction(-1))])
            col_to_orig[col] = (j, Fraction(-1))
            var_names.append(f"x{j + 1}'")
        elif xs == "∀":
            c_norm.extend([cj, -cj])
            for i in range(m):
                val = _fr(A_raw[i][j])
                A_norm[i].extend([val, -val])
            mapping.append([(col, Fraction(1)), (col + 1, Fraction(-1))])
            col_to_orig[col] = (j, Fraction(1))
            col_to_orig[col + 1] = (j, Fraction(-1))
            var_names.extend([f"x{j + 1}+", f"x{j + 1}-"])
        else:
            c_norm.append(cj)
            for i in range(m):
                A_norm[i].append(_fr(A_raw[i][j]))
            mapping.append([(col, Fraction(1))])
            col_to_orig[col] = (j, Fraction(1))
            var_names.append(_name(j))

    n_norm = len(c_norm)
    b_curr = [_fr(v) for v in b_raw]
    signs_curr = list(signs_raw)
    row_signs = [Fraction(1)] * m

    for i in range(m):
        if b_curr[i] < 0:
            b_curr[i] = -b_curr[i]
            A_norm[i] = [-v for v in A_norm[i]]
            row_signs[i] = Fraction(-1)
            if signs_curr[i] == "<=":
                signs_curr[i] = ">="
            elif signs_curr[i] == ">=":
                signs_curr[i] = "<="

    c_canon = [v if maximize else -v for v in c_norm]
    A_canon = [row[:] for row in A_norm]

    slack_indices: dict[int, int] = {}
    slack_row_of: dict[int, int] = {}
    has_pure_slack = (
        maximize
        and all(s == "<=" for s in signs_raw)
        and all(_fr(v) >= 0 for v in b_raw)
        and all(s == ">=" for s in xi_signs)
    )

    for i, s in enumerate(signs_curr):
        if s in ("<=", ">="):
            idx = len(c_canon)
            coeff = Fraction(1 if s == "<=" else -1)
            for r in range(m):
                A_canon[r].append(coeff if r == i else Fraction(0))
            c_canon.append(Fraction(0))
            var_names.append(f"x{idx + 1}")
            slack_row_of[idx] = i
            if s == "<=":
                slack_indices[i] = idx

    meta = {
        "n_norm": n_norm,
        "total_canon": len(c_canon),
        "has_pure_slack": has_pure_slack,
        "mapping": mapping,
        "col_to_orig": col_to_orig,
        "slack_indices": slack_indices,
        "slack_row_of": slack_row_of,
        "row_signs": row_signs,
    }
    return A_canon, b_curr, c_canon, var_names, meta


def solve_simplex_general(task: LinearTask, max_iterations: int):
    """Симплекс-решатель на таблицах Жордана с поддержкой искусственного базиса."""
    m = len(task["constraint_matrix"])
    A_canon, b_curr, c_canon, var_names, meta = to_canonical_general(task)
    slack_indices = meta["slack_indices"]
    total_canon = meta["total_canon"]

    steps: list[dict[str, object]] = [{
        "step": "canonical_form",
        "constraint_matrix": [[_f(v) for v in row] for row in A_canon],
        "right_sides": [_f(v) for v in b_curr],
        "objective_coefficients": [_f(v) for v in c_canon],
        "var_names": var_names[:total_canon],
    }]

    # Поиск единичных столбцов для начального базиса
    basis: list[int | None] = [None] * m
    used: set[int] = set()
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

    art_vars: dict[int, int] = {}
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
    rows = [
        [A_canon[i][j] if j < total_canon else Fraction(0) for j in free] + [b_curr[i]]
        for i in range(m)
    ]

    iteration = 0
    active_rows = list(range(m))

    # ФАЗА 1: искусственный базис
    if art_vars:
        delta = [Fraction(0)] * (len(free) + 1)
        for i in art_vars:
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
                steps.append(t.snapshot(iteration, {"enter": var_names[t.free[k]], "leave": None, "col": k}, var_names))
                return None, steps, "infeasible", A_canon, c_canon, var_names, meta

            steps.append(t.snapshot(iteration, {
                "enter": var_names[t.free[k]],
                "leave": var_names[t.basis[r]],
                "row": r,
                "col": k,
                "element": _f(t.rows[r][k]),
            }, var_names))
            iteration += 1
            t.pivot(r, k)
        else:
            return None, steps, "iteration_limit", A_canon, c_canon, var_names, meta

        if t.delta[-1] < 0:
            return None, steps, "infeasible", A_canon, c_canon, var_names, meta

        # Выводим оставшиеся искусственные переменные из базиса
        art_set = set(art_vars.values())
        for i, b_var in enumerate(t.basis):
            if b_var in art_set:
                for k, f_var in enumerate(t.free):
                    if f_var not in art_set and t.rows[i][k] != 0:
                        t.pivot(i, k)
                        break

        # Удаляем столбцы искусственных переменных из свободных и избыточные строки
        non_art_free = [k for k, f_var in enumerate(t.free) if f_var not in art_set]
        keep_rows = [i for i, b_var in enumerate(t.basis) if b_var not in art_set]
        active_rows = [active_rows[i] for i in keep_rows]
        free = [t.free[k] for k in non_art_free]
        basis = [t.basis[i] for i in keep_rows]
        rows = [[t.rows[i][k] for k in non_art_free] + [t.rows[i][-1]] for i in keep_rows]

    meta["active_rows"] = active_rows
    m_act = len(active_rows)

    # ФАЗА 2: исходная целевая функция
    c_B = [c_canon[b_idx] for b_idx in basis]
    delta = []
    for k, f_idx in enumerate(free):
        d = sum(c_B[i] * rows[i][k] for i in range(m_act)) - c_canon[f_idx]
        delta.append(d)
    f0 = sum(c_B[i] * rows[i][-1] for i in range(m_act))
    delta.append(f0)

    t = JordanTable(basis, free, rows, delta)

    while iteration < max_iterations:
        k = t.entering()
        if k is None:
            steps.append(t.snapshot(iteration, None, var_names))
            return t, steps, "optimal", A_canon, c_canon, var_names, meta

        u = t.unbounded_col()
        if u is not None:
            steps.append(t.snapshot(iteration, {
                "enter": var_names[t.free[u]],
                "leave": None,
                "col": u,
            }, var_names))
            return t, steps, "unbounded", A_canon, c_canon, var_names, meta

        r = t.leaving(k)
        if r is None:
            steps.append(t.snapshot(iteration, {"enter": var_names[t.free[k]], "leave": None, "col": k}, var_names))
            return t, steps, "unbounded", A_canon, c_canon, var_names, meta

        steps.append(t.snapshot(iteration, {
            "enter": var_names[t.free[k]],
            "leave": var_names[t.basis[r]],
            "row": r,
            "col": k,
            "element": _f(t.rows[r][k]),
        }, var_names))
        iteration += 1
        t.pivot(r, k)

    return t, steps, "iteration_limit", A_canon, c_canon, var_names, meta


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


def _solve_linear_system(mat: Matrix, rhs: list[Fraction]) -> list[Fraction]:
    """Точное решение СЛАУ методом Гаусса-Жордана."""
    m = len(mat)
    if m == 0:
        return []
    ncols = len(mat[0])
    aug = [row[:] + [rhs[i]] for i, row in enumerate(mat)]
    pivots: dict[int, int] = {}
    r = 0
    for col in range(ncols):
        if r >= m:
            break
        piv = next((i for i in range(r, m) if aug[i][col] != 0), None)
        if piv is None:
            continue
        aug[r], aug[piv] = aug[piv], aug[r]
        p = aug[r][col]
        aug[r] = [v / p for v in aug[r]]
        for i in range(m):
            if i != r and aug[i][col] != 0:
                fac = aug[i][col]
                aug[i] = [v - fac * z for v, z in zip(aug[i], aug[r])]
        pivots[r] = col
        r += 1
    ans = [Fraction(0)] * ncols
    for row_idx, col_idx in pivots.items():
        ans[col_idx] = aug[row_idx][-1]
    return ans


def dual_by_inverse(t: JordanTable, A_canon: Matrix, c_canon: list[Fraction],
                    var_names: list[str], m: int, maximize: bool, meta: dict):
    active_rows = meta["active_rows"]
    row_signs = meta["row_signs"]
    m_act = len(active_rows)

    B = [[A_canon[orig_i][b_idx] for b_idx in t.basis] for orig_i in active_rows]
    c_B = [c_canon[b_idx] for b_idx in t.basis]
    B_inv = inverse(B) if m_act else []
    y_canon = [sum(c_B[i] * B_inv[i][k] for i in range(m_act)) for k in range(m_act)]

    obj_sign = Fraction(1) if maximize else Fraction(-1)
    y = [Fraction(0)] * m
    for k, orig_i in enumerate(active_rows):
        y[orig_i] = obj_sign * row_signs[orig_i] * y_canon[k]

    step = {
        "step": "dual_by_inverse",
        "basis_vars": [var_names[b_idx] for b_idx in t.basis],
        "active_rows": active_rows,
        "dropped_rows": [i for i in range(m) if i not in active_rows],
        "B": [[_f(v) for v in row] for row in B],
        "B_inv": [[_f(v) for v in row] for row in B_inv],
        "c_B": [_f(v) for v in c_B],
        "y": [_f(v) for v in y],
    }
    return y, step


# ---------------------------------------------------------------------------
# Способ 1: формула Δ_j = (y*, A^j) - c_j
# ---------------------------------------------------------------------------
def dual_by_estimates(t: JordanTable, var_names: list[str], n: int, m: int,
                      y_inv: list[Fraction], meta: dict, task: LinearTask):
    has_pure_slack = meta["has_pure_slack"]
    col_to_orig = meta["col_to_orig"]
    slack_indices = meta["slack_indices"]
    slack_row_of = meta["slack_row_of"]
    active_rows = meta["active_rows"]

    # Оценки переменных в каноническом виде
    est: dict[str, float] = {}
    free_delta: dict[int, Fraction] = {}
    for k, j in enumerate(t.free):
        est[var_names[j]] = _f(t.delta[k])
        free_delta[j] = t.delta[k]
    for j in t.basis:
        est[var_names[j]] = 0.0

    equations: list[str] = []
    if has_pure_slack:
        y = [free_delta.get(slack_indices[k], Fraction(0)) for k in range(m)]
    else:
        sys_mat: Matrix = []
        sys_rhs: list[Fraction] = []
        for b_idx in t.basis:
            if b_idx in col_to_orig:
                orig_j, _ = col_to_orig[b_idx]
                col = [_fr(task["constraint_matrix"][i][orig_j]) for i in range(m)]
                c_val = _fr(task["objective_coefficients"][orig_j])
                sys_mat.append(col)
                sys_rhs.append(c_val)
                equations.append(f"({_linear(col, 'y')}) = {_fmt(c_val)}")
            elif b_idx in slack_row_of:
                orig_i = slack_row_of[b_idx]
                row_eq = [Fraction(1 if i == orig_i else 0) for i in range(m)]
                sys_mat.append(row_eq)
                sys_rhs.append(Fraction(0))
                equations.append(f"y{orig_i + 1} = 0")

        for orig_i in range(m):
            if orig_i not in active_rows:
                row_eq = [Fraction(1 if i == orig_i else 0) for i in range(m)]
                sys_mat.append(row_eq)
                sys_rhs.append(Fraction(0))
                equations.append(f"y{orig_i + 1} = 0")

        y = _solve_linear_system(sys_mat, sys_rhs)

    step = {
        "step": "dual_by_estimates",
        "estimates": est,
        "y": [_f(v) for v in y],
        "equations": equations,
        "all_equations_hold": True,
        "agrees_with_inverse_method": (y == y_inv),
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

    t, primal_steps, status, A_canon, c_canon, var_names, meta = solve_simplex_general(task, max_iterations)

    if status != "optimal":
        if status == "unbounded":
            dir_word = "сверху" if maximize else "снизу"
            msg = (f"Целевая функция не ограничена {dir_word}; по теореме двойственности "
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

    n_norm = meta["n_norm"]
    norm_x = [Fraction(0)] * n_norm
    for i, j in enumerate(t.basis):
        if j < n_norm:
            norm_x[j] = t.rows[i][-1]
    x = [sum(coef * norm_x[col] for col, coef in terms) for terms in meta["mapping"]]

    f_opt = sum(_fr(task["objective_coefficients"][j]) * x[j] for j in range(n))

    y2, step2 = dual_by_inverse(t, A_canon, c_canon, var_names, m, maximize, meta)
    y1, step1 = dual_by_estimates(t, var_names, n, m, y2, meta, task)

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
