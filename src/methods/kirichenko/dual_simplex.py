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
            c_val = round(self.c, 4)
            if abs(c_val - round(c_val)) < 1e-9:
                c_val = int(round(c_val))
            if parts:
                if c_val > 0:
                    parts.append(f'+ {c_val}')
                elif c_val < 0:
                    parts.append(f'- {abs(c_val)}')
            else:
                parts.append(f'{c_val}')

        return ' '.join(parts).replace('-', '−')


def build_simplex_table(task: LinearTask) -> Tuple[list[list[MNum]], list[int], list[str], list[int]]:
    """
    Строит начальную симплекс-таблицу двойственного симплекс-метода.
    Выполняет замену переменных для x_j <= 0 (x_j' = -x_j >= 0)
    и расщепление равенств '=' на два противоположных неравенства '<=' и '>='.
    При наличии отрицательных оценок Δ_j < 0 добавляет искусственное ограничение вида
    sum_{j in neg} x_j <= M для обеспечения начальной двойственной допустимости.
    """
    c = list(task['objective_coefficients'])
    A = [list(row) for row in task['constraint_matrix']]
    b = [MNum(x, 0.0) for x in task['right_sides']]
    signs = list(task['constraint_signs'])
    xi_signs = list(task.get('constraint_signs_of_xi') or ['>='] * len(c))

    num_vars = len(c)


    for j in range(num_vars):
        if xi_signs[j] == '<=':
            c[j] = -c[j]
            for i in range(len(A)):
                A[i][j] = -A[i][j]


    norm_A = []
    norm_b = []

    for i in range(len(b)):
        sign = signs[i]
        row = list(A[i])
        rhs = b[i]

        if sign == '<=':
            norm_A.append(row)
            norm_b.append(rhs)
        elif sign == '>=':
            norm_A.append([-x for x in row])
            norm_b.append(-rhs)
        elif sign == '=':
            norm_A.append(row)
            norm_b.append(rhs)
            norm_A.append([-x for x in row])
            norm_b.append(-rhs)

    mult = 1 if task['maximize'] else -1
    initial_deltas = [-c[j] * mult for j in range(num_vars)]
    neg_vars = [j for j in range(num_vars) if initial_deltas[j] < -1e-9]

    if neg_vars:
        art_row = [1.0 if j in neg_vars else 0.0 for j in range(num_vars)]
        norm_A.append(art_row)
        norm_b.append(MNum(0.0, 1.0))  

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

    return table, basics, xi_signs, neg_vars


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


def get_pivot_column(simplex: list[list[MNum]], pivot_row: int) -> Optional[int]:
    """Выбор ведущего столбца по минимальному отношению delta_j / |a_rj| среди a_rj < 0 (правило Бланда)."""
    min_ratio = float('inf')
    pivot_col = None

    rows_coefs = simplex[pivot_row]
    index_row = simplex[-1]

    num_cols = len(rows_coefs) - 1

    for i in range(num_cols):
        a_i = rows_coefs[i].c

        if a_i < -1e-9:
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

    simplex_table, basis, xi_signs, neg_vars = build_simplex_table(task=task)
    steps = [{"tableau": copy.deepcopy(simplex_table), "basis": list(basis)}]

    if neg_vars:
        min_k = min(neg_vars, key=lambda j: simplex_table[-1][j].c)
        art_row_idx = len(basis) - 1

        steps[0]["note"] = (
            f"Начальный базис не является двойственно допустимым (Δ_{min_k + 1} = {simplex_table[-1][min_k].c:g} < 0). "
            f"Введено искусственное ограничение с параметром M."
        )

        # Выполняем предварительный шаг по обнулению отрицательной оценки
        basis[art_row_idx] = min_k
        recalculate_table(simplex=simplex_table, pivot_row=art_row_idx, pivot_column=min_k)

        steps.append({
            "tableau": copy.deepcopy(simplex_table),
            "basis": list(basis),
            "note": f"Подготовительный шаг: ввели x{min_k + 1} вместо s{art_row_idx + 1} для достижения двойственной допустимости."
        })

    iterations = 0
    max_iterations = 100
    seen_bases = {tuple(basis)}

    while iterations < max_iterations:
        pivot_row = get_pivot_row(simplex=simplex_table)

        if pivot_row is None:
            break

        pivot_col = get_pivot_column(simplex=simplex_table, pivot_row=pivot_row)

        if pivot_col is None:
            return SolveResult(
                status='infeasible',
                plan=None,
                objective_value=None,
                steps=steps,
                message='В ведущей строке нет отрицательных элементов => многогранник решений пуст (ОДЗ пуста)!'
            )

        basis[pivot_row] = pivot_col
        recalculate_table(simplex=simplex_table, pivot_row=pivot_row, pivot_column=pivot_col)

        steps.append({"tableau": copy.deepcopy(simplex_table), "basis": list(basis)})
        iterations += 1

        b_tuple = tuple(basis)
        if b_tuple in seen_bases:
            return SolveResult(
                status="iteration_limit",
                plan=None,
                objective_value=None,
                steps=steps,
                message="Обнаружено зацикливание базисов в симплекс-методе."
            )
        seen_bases.add(b_tuple)

    if iterations >= max_iterations:
        return SolveResult(
            status="iteration_limit",
            plan=None,
            objective_value=None,
            steps=steps,
            message="Превышен лимит итераций."
        )

    num_vars = len(task['objective_coefficients'])

    is_unbounded = False
    for row_idx, var_idx in enumerate(basis):
        if var_idx < num_vars:
            val = simplex_table[row_idx][-1]
            if val.has_m():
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