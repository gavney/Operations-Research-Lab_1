from fractions import Fraction
from typing import Optional, Tuple
import copy

from src.core.problem import LinearTask, SolveResult


class MNum:
    """
    Число вида c + m*M для метода искусственного ограничения.
    Поддерживает точную арифметику и сравнения для большого параметра M.
    """
    __slots__ = ('c', 'm')

    def __init__(self, c: float = 0.0, m: float = 0.0):
        self.c = float(c)
        self.m = float(m)

    def __add__(self, other):
        if isinstance(other, MNum):
            return MNum(self.c + other.c, self.m + other.m)
        return MNum(self.c + float(other), self.m)

    def __radd__(self, other):
        return self.__add__(other)

    def __sub__(self, other):
        if isinstance(other, MNum):
            return MNum(self.c - other.c, self.m - other.m)
        return MNum(self.c - float(other), self.m)

    def __rsub__(self, other):
        return MNum(float(other) - self.c, -self.m)

    def __mul__(self, other):
        return MNum(self.c * float(other), self.m * float(other))

    def __rmul__(self, other):
        return self.__mul__(other)

    def __truediv__(self, other):
        return MNum(self.c / float(other), self.m / float(other))

    def __neg__(self):
        return MNum(-self.c, -self.m)

    def __lt__(self, other):
        if not isinstance(other, MNum):
            other = MNum(float(other), 0.0)
        if abs(self.m - other.m) > 1e-9:
            return self.m < other.m
        return self.c < other.c - 1e-9

    def __le__(self, other):
        return self < other or self == other

    def __gt__(self, other):
        if not isinstance(other, MNum):
            other = MNum(float(other), 0.0)
        if abs(self.m - other.m) > 1e-9:
            return self.m > other.m
        return self.c > other.c + 1e-9

    def __ge__(self, other):
        return self > other or self == other

    def __eq__(self, other):
        if not isinstance(other, MNum):
            other = MNum(float(other), 0.0)
        return abs(self.m - other.m) <= 1e-9 and abs(self.c - other.c) <= 1e-9

    def __float__(self):
        return float(self.c + self.m * 10000.0)

    def is_negative(self, eps: float = 1e-9) -> bool:
        if self.m < -eps:
            return True
        if self.m > eps:
            return False
        return self.c < -eps

    def has_m(self, eps: float = 1e-6) -> bool:
        return abs(self.m) > eps

    def __repr__(self) -> str:
        return self.__str__()

    def __str__(self) -> str:
        parts = []
        if abs(self.m) > 1e-9:
            if abs(self.m - 1.0) < 1e-9:
                parts.append('M')
            elif abs(self.m - (-1.0)) < 1e-9:
                parts.append('-M')
            else:
                parts.append(f'{self.m:g}M')

        if abs(self.c) > 1e-9 or not parts:
            fr = Fraction(self.c).limit_denominator(1000)
            if abs(float(fr) - self.c) < 1e-9:
                c_txt = f"{fr.numerator}" if fr.denominator == 1 else f"{fr.numerator}/{fr.denominator}"
                c_neg = fr.numerator < 0
                c_abs = f"{abs(fr.numerator)}" if fr.denominator == 1 else f"{abs(fr.numerator)}/{fr.denominator}"
            else:
                c_val = round(self.c, 3)
                c_txt = f"{c_val:g}"
                c_neg = c_val < 0
                c_abs = f"{abs(c_val):g}"

            if parts:
                if not c_neg:
                    parts.append(f'+ {c_abs}')
                else:
                    parts.append(f'- {c_abs}')
            else:
                parts.append(c_txt)

        return ' '.join(parts).replace('-', '−')


def _var_name(idx: int, num_vars: int) -> str:
    return f"x{idx + 1}" if idx < num_vars else f"s{idx - num_vars + 1}"


def _prepare_normalized(task: LinearTask):
    c = [float(x) for x in task['objective_coefficients']]
    A = [[float(v) for v in row] for row in task['constraint_matrix']]
    b = [MNum(x, 0.0) for x in task['right_sides']]
    signs = list(task['constraint_signs'])
    xi_signs = list(task.get('constraint_signs_of_xi') or ['>='] * len(c))
    num_vars = len(c)

    for j in range(num_vars):
        if xi_signs[j] == '<=':
            c[j] = -c[j]
            for i in range(len(A)):
                A[i][j] = -A[i][j]

    norm_A: list[list[float]] = []
    norm_b: list[MNum] = []
    is_eq: list[bool] = []

    for i in range(len(b)):
        sign = signs[i]
        row = list(A[i])
        rhs = b[i]
        if sign == '<=':
            norm_A.append(row)
            norm_b.append(rhs)
            is_eq.append(False)
        elif sign == '>=':
            norm_A.append([-x for x in row])
            norm_b.append(-rhs)
            is_eq.append(False)
        elif sign == '=':
            norm_A.append(row)
            norm_b.append(rhs)
            is_eq.append(True)

    mult = 1 if task['maximize'] else -1
    initial_deltas = [-c[j] * mult for j in range(num_vars)]
    neg_vars = [j for j in range(num_vars) if initial_deltas[j] < -1e-9]
    return norm_A, norm_b, is_eq, xi_signs, initial_deltas, neg_vars


def _build_table_from_normalized(
    norm_A: list[list[float]],
    norm_b: list[MNum],
    initial_deltas: list[float],
    num_vars: int,
) -> Tuple[list[list[MNum]], list[int]]:
    num_constraints = len(norm_b)
    num_cols = num_vars + num_constraints + 1
    num_rows = num_constraints + 1

    table = [[MNum(0.0, 0.0) for _ in range(num_cols)] for _ in range(num_rows)]
    basics = []

    for i in range(num_constraints):
        for j in range(num_vars):
            table[i][j] = MNum(norm_A[i][j], 0.0)
        slack_index = num_vars + i
        table[i][slack_index] = MNum(1.0, 0.0)
        basics.append(slack_index)
        table[i][-1] = norm_b[i]

    for j in range(num_vars):
        table[-1][j] = MNum(initial_deltas[j], 0.0)

    return table, basics


def build_simplex_table(task: LinearTask) -> Tuple[list[list[MNum]], list[int], list[str], list[int]]:
    """
    Строит начальную симплекс-таблицу двойственного симплекс-метода:
    ровно по одной строке и одной дополнительной переменной s_i на каждое ограничение.
    """
    norm_A, norm_b, _is_eq, xi_signs, initial_deltas, neg_vars = _prepare_normalized(task)
    table, basics = _build_table_from_normalized(
        norm_A, norm_b, initial_deltas, len(task['objective_coefficients'])
    )
    return table, basics, xi_signs, neg_vars


def _choose_dual_feasible_basis(
    norm_A: list[list[float]],
    initial_deltas: list[float],
    is_eq: list[bool],
    norm_b: list[MNum],
) -> Optional[list[int]]:
    """
    Находит базис из m переменных исходной задачи (без лишних ограничений),
    обеспечивающий двойственную допустимость Δ >= 0.
    Возвращает None, если двойственная задача несовместна.
    """
    from src.methods.mimohod.artificial_basis import solve_artificial_basis

    m = len(norm_A)
    n = len(initial_deltas)
    dual_task: LinearTask = {
        "objective_coefficients": [float(x.c) for x in norm_b],
        "constraint_matrix": [[norm_A[i][j] for i in range(m)] for j in range(n)],
        "constraint_signs": [">="] * n,
        "right_sides": [-d for d in initial_deltas],
        "maximize": False,
        "constraint_signs_of_xi": ["∀" if eq else ">=" for eq in is_eq],
    }

    res = solve_artificial_basis(dual_task)
    y = None
    if res["status"] == "optimal" and res["plan"] is not None:
        y = res["plan"]
    elif res["status"] == "unbounded":
        feas_task = dict(dual_task)
        feas_task["objective_coefficients"] = [0.0] * m
        feas_task["maximize"] = True
        r2 = solve_artificial_basis(feas_task)  # type: ignore[arg-type]
        if r2["status"] == "optimal" and r2["plan"] is not None:
            y = r2["plan"]

    if y is None:
        return None

    z_x: list[int] = []
    for j in range(n):
        val = sum(norm_A[i][j] * y[i] for i in range(m)) + initial_deltas[j]
        if val < -1e-6:
            return None
        if abs(val) <= 1e-6:
            z_x.append(j)

    z_s_ineq = [n + i for i in range(m) if (not is_eq[i]) and abs(y[i]) <= 1e-6]
    z_s_eq = [n + i for i in range(m) if is_eq[i] and abs(y[i]) <= 1e-6]

    full_cols: dict[int, list[float]] = {j: [norm_A[i][j] for i in range(m)] for j in range(n)}
    for i in range(m):
        col = [0.0] * m
        col[i] = 1.0
        full_cols[n + i] = col

    chosen: list[int] = []
    basis_mat: list[list[float]] = []
    pivots: list[int] = []

    for cand in z_s_ineq + z_x + z_s_eq:
        vec = list(full_cols[cand])
        for r, pv_vec in zip(pivots, basis_mat):
            factor = vec[r]
            if abs(factor) > 1e-10:
                for k in range(m):
                    vec[k] -= factor * pv_vec[k]
        best_r = None
        best_v = 1e-9
        for r in range(m):
            if r not in pivots and abs(vec[r]) > best_v:
                best_v = abs(vec[r])
                best_r = r
        if best_r is not None:
            pv = vec[best_r]
            for k in range(m):
                vec[k] /= pv
            pivots.append(best_r)
            basis_mat.append(vec)
            chosen.append(cand)
            if len(chosen) == m:
                break

    return chosen if len(chosen) == m else None


def get_pivot_row(simplex: list[list[MNum]]) -> Optional[int]:
    """Выбор ведущей строки по наименьшему (наибольшему по модулю) отрицательному b_i."""
    min_b = MNum(-1e-9, 0.0)
    pivot_row = None

    num_constraints = len(simplex) - 1

    for i in range(num_constraints):
        b_i = simplex[i][-1]

        if b_i.is_negative() and b_i < min_b:
            min_b = b_i
            pivot_row = i

    return pivot_row


def get_pivot_column(
    simplex: list[list[MNum]],
    pivot_row: int,
    dropped: Optional[set[int]] = None,
    prefer_sign: int = -1,
    basis: Optional[list[int]] = None,
) -> Optional[int]:
    """Выбор ведущего столбца по минимальному отношению delta_j / |a_rj| среди небазисных a_rj нужного знака."""
    min_ratio = float('inf')
    pivot_col = None

    rows_coefs = simplex[pivot_row]
    index_row = simplex[-1]
    num_cols = len(rows_coefs) - 1
    skip = set(dropped or ()) | set(basis or ())

    for i in range(num_cols):
        if i in skip:
            continue
        a_i = rows_coefs[i].c
        if (prefer_sign < 0 and a_i < -1e-9) or (prefer_sign > 0 and a_i > 1e-9):
            delta_j = max(0.0, index_row[i].c)
            ratio = delta_j / abs(a_i)
            if ratio < min_ratio - 1e-11:
                min_ratio = ratio
                pivot_col = i

    return pivot_col


def recalculate_table(simplex: list[list[MNum]], pivot_row: int, pivot_column: int) -> None:
    """Шаг исключения Гаусса-Жордана для всей симплекс-таблицы."""
    num_rows = len(simplex)
    num_cols = len(simplex[0])

    pivot_elem = simplex[pivot_row][pivot_column].c
    if abs(pivot_elem) < 1e-12:
        raise ZeroDivisionError("Ведущий элемент симплекс-таблицы близок к нулю!")

    old_pivot_row = list(simplex[pivot_row])

    for j in range(num_cols):
        simplex[pivot_row][j] = old_pivot_row[j] / pivot_elem
        if abs(simplex[pivot_row][j].m) < 1e-10 and abs(simplex[pivot_row][j].c) < 1e-10:
            simplex[pivot_row][j] = MNum(0.0, 0.0)

    for i in range(num_rows):
        if i == pivot_row:
            continue

        projection = simplex[i][pivot_column].c
        if abs(projection) < 1e-12:
            continue

        for j in range(num_cols):
            simplex[i][j] = simplex[i][j] - simplex[pivot_row][j] * projection

            if abs(simplex[i][j].m) < 1e-10 and abs(simplex[i][j].c) < 1e-10:
                simplex[i][j] = MNum(0.0, 0.0)


def solve_dual_simplex(task: LinearTask) -> SolveResult:
    """Решить задачу линейного программирования двойственным симплекс-методом."""
    xi_signs = list(task.get('constraint_signs_of_xi') or ['>='] * len(task['objective_coefficients']))
    if any(s == '∀' for s in xi_signs):
        return SolveResult(
            status="infeasible",
            plan=None,
            objective_value=None,
            steps=[],
            message="Двойственный симплекс-метод не поддерживает свободные переменные '∀' без изменения размерности задачи."
        )

    num_vars = len(task['objective_coefficients'])
    norm_A, norm_b, is_eq, xi_signs, initial_deltas, neg_vars = _prepare_normalized(task)

    simplex_table, basis = _build_table_from_normalized(norm_A, norm_b, initial_deltas, num_vars)
    eq_slacks = {num_vars + i for i, eq in enumerate(is_eq) if eq}
    dropped: set[int] = set()
    steps: list[dict] = [{
        "tableau": copy.deepcopy(simplex_table),
        "basis": list(basis),
        "dropped": [],
    }]

    # Этап 1а: достижение двойственной допустимости (Δ >= 0)
    if neg_vars:
        target_basis = _choose_dual_feasible_basis(norm_A, initial_deltas, is_eq, norm_b)

        if target_basis is not None:
            target_set = set(target_basis)
            first_note = True
            while set(basis) != target_set:
                entering_cands = [c for c in target_basis if c not in basis]
                leaving_rows = [r for r, bvar in enumerate(basis) if bvar not in target_set]

                # Приоритет: самая отрицательная Δ_c, вывод искусственной строки от '=', наибольший |a_rc|
                best_pair = None
                best_score = None
                for c in entering_cands:
                    d_c = simplex_table[-1][c].c
                    is_neg = 0 if d_c < -1e-9 else 1
                    for r in leaving_rows:
                        elem = simplex_table[r][c].c
                        if abs(elem) > 1e-9:
                            not_eq = 0 if basis[r] in eq_slacks else 1
                            score = (is_neg, d_c, not_eq, -abs(elem))
                            if best_score is None or score < best_score:
                                best_score = score
                                best_pair = (r, c)

                if best_pair is None:
                    break

                r, c = best_pair
                old_var = basis[r]
                steps[-1]["pivot"] = (r, c)
                suffix = " (исключается, т.к. ограничение — равенство)." if old_var in eq_slacks else "."
                if first_note:
                    min_k = min(neg_vars, key=lambda j: initial_deltas[j])
                    delta_val = f"{initial_deltas[min_k]:g}".replace("-", "−")
                    steps[-1]["note"] = (
                        f"Начальный базис не является двойственно допустимым (Δ{min_k + 1} = {delta_val} < 0). "
                        f"Вводим {_var_name(c, num_vars)}, выводим {_var_name(old_var, num_vars)}{suffix}"
                    )
                    first_note = False
                else:
                    steps[-1]["note"] = (
                        f"Приводим базис к двойственно допустимому: "
                        f"вводим {_var_name(c, num_vars)}, выводим {_var_name(old_var, num_vars)}{suffix}"
                    )

                basis[r] = c
                recalculate_table(simplex=simplex_table, pivot_row=r, pivot_column=c)
                if old_var in eq_slacks:
                    dropped.add(old_var)

                steps.append({
                    "tableau": copy.deepcopy(simplex_table),
                    "basis": list(basis),
                    "dropped": sorted(dropped),
                })
        else:
            # Двойственная задача несовместна — используем искусственное ограничение с параметром M
            art_row = [1.0 if j in neg_vars else 0.0 for j in range(num_vars)]
            norm_A_m = list(norm_A) + [art_row]
            norm_b_m = list(norm_b) + [MNum(0.0, 1.0)]
            simplex_table, basis = _build_table_from_normalized(norm_A_m, norm_b_m, initial_deltas, num_vars)
            steps = [{
                "tableau": copy.deepcopy(simplex_table),
                "basis": list(basis),
                "dropped": [],
            }]
            min_k = min(neg_vars, key=lambda j: simplex_table[-1][j].c)
            art_row_idx = len(basis) - 1
            delta_val = f"{simplex_table[-1][min_k].c:g}".replace("-", "−")
            steps[0]["pivot"] = (art_row_idx, min_k)
            steps[0]["note"] = (
                f"Начальный базис не является двойственно допустимым (Δ{min_k + 1} = {delta_val} < 0) "
                f"и двойственная задача несовместна. Введено искусственное ограничение с параметром M: "
                f"вводим x{min_k + 1}, выводим s{art_row_idx + 1}."
            )
            basis[art_row_idx] = min_k
            recalculate_table(simplex=simplex_table, pivot_row=art_row_idx, pivot_column=min_k)
            steps.append({
                "tableau": copy.deepcopy(simplex_table),
                "basis": list(basis),
                "dropped": [],
            })

    # Этап 1б: вывод оставшихся искусственных переменных от '=' с сохранением Δ >= 0
    while True:
        eq_rows = [r for r, bvar in enumerate(basis) if bvar in eq_slacks]
        if not eq_rows:
            break

        # Берём строку с наибольшим |b_r|
        r = max(eq_rows, key=lambda idx: abs(float(simplex_table[idx][-1])))
        v = basis[r]
        b_r = simplex_table[r][-1]

        if b_r.is_negative():
            c = get_pivot_column(simplex_table, r, dropped=dropped, prefer_sign=-1, basis=basis)
            if c is None:
                c = get_pivot_column(simplex_table, r, dropped=dropped, prefer_sign=1, basis=basis)
        else:
            c = get_pivot_column(simplex_table, r, dropped=dropped, prefer_sign=1, basis=basis)
            if c is None:
                c = get_pivot_column(simplex_table, r, dropped=dropped, prefer_sign=-1, basis=basis)

        if c is None:
            if abs(b_r.c) > 1e-9 or b_r.has_m():
                return SolveResult(
                    status='infeasible',
                    plan=None,
                    objective_value=None,
                    steps=steps,
                    message='Система ограничений несовместна (равенство приводит к противоречию)!'
                )
            # Зависимое равенство 0 = 0: удаляем строку
            steps[-1]["note"] = f"Ограничение {_var_name(v, num_vars)} (0 = 0) линейно зависимо и исключается."
            simplex_table.pop(r)
            basis.pop(r)
            dropped.add(v)
            steps.append({
                "tableau": copy.deepcopy(simplex_table),
                "basis": list(basis),
                "dropped": sorted(dropped),
            })
            continue

        steps[-1]["pivot"] = (r, c)
        steps[-1]["note"] = (
            f"Выводим переменную {_var_name(v, num_vars)} (ограничение — равенство): "
            f"вводим {_var_name(c, num_vars)}, выводим {_var_name(v, num_vars)} (исключается)."
        )
        basis[r] = c
        recalculate_table(simplex=simplex_table, pivot_row=r, pivot_column=c)
        dropped.add(v)
        steps.append({
            "tableau": copy.deepcopy(simplex_table),
            "basis": list(basis),
            "dropped": sorted(dropped),
        })

    # Этап 2: основной цикл двойственного симплекс-метода
    iterations = 0
    max_iterations = 100
    seen_bases = {(tuple(basis), tuple(sorted(dropped)))}

    while iterations < max_iterations:
        pivot_row = get_pivot_row(simplex=simplex_table)

        if pivot_row is None:
            break

        pivot_col = get_pivot_column(simplex=simplex_table, pivot_row=pivot_row, dropped=dropped, prefer_sign=-1, basis=basis)

        if pivot_col is None:
            return SolveResult(
                status='infeasible',
                plan=None,
                objective_value=None,
                steps=steps,
                message='В ведущей строке нет отрицательных элементов => многогранник решений пуст (ОДЗ пуста)!'
            )

        steps[-1]["pivot"] = (pivot_row, pivot_col)
        basis[pivot_row] = pivot_col
        recalculate_table(simplex=simplex_table, pivot_row=pivot_row, pivot_column=pivot_col)

        steps.append({
            "tableau": copy.deepcopy(simplex_table),
            "basis": list(basis),
            "dropped": sorted(dropped),
        })
        iterations += 1

        state_key = (tuple(basis), tuple(sorted(dropped)))
        if state_key in seen_bases:
            return SolveResult(
                status="iteration_limit",
                plan=None,
                objective_value=None,
                steps=steps,
                message="Обнаружено зацикливание базисов в симплекс-методе."
            )
        seen_bases.add(state_key)

    if iterations >= max_iterations:
        return SolveResult(
            status="iteration_limit",
            plan=None,
            objective_value=None,
            steps=steps,
            message="Превышен лимит итераций."
        )

    is_unbounded = False
    for row_idx, var_idx in enumerate(basis):
        if var_idx < num_vars and simplex_table[row_idx][-1].has_m():
            is_unbounded = True
            break

    if simplex_table[-1][-1].has_m():
        is_unbounded = True

    if is_unbounded:
        return SolveResult(
            status="unbounded",
            plan=None,
            objective_value=None,
            steps=steps,
            message="Целевая функция в задаче не ограничена (искусственное ограничение M является активным)."
        )

    plan = [0.0] * num_vars

    for row_idx, var_idx in enumerate(basis):
        if var_idx < num_vars:
            plan[var_idx] = simplex_table[row_idx][-1].c

    for j in range(num_vars):
        if xi_signs[j] == '<=':
            plan[j] = -plan[j]

    objective_value = sum(c * x for c, x in zip(task['objective_coefficients'], plan))

    return SolveResult(
        status="optimal",
        plan=plan,
        objective_value=objective_value,
        steps=steps,
        message=f"Оптимальный план найден за {iterations} итераций."
    )
