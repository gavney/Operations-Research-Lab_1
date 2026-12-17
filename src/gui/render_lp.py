"""Вывод решений задач ЛП (симплекс-методы, двойственность, проверка плана) страницами тетради."""
from fractions import Fraction

from .blocks import FORM, Gap, H, PageBreak, S, T, TableBlock, _n


def f(v) -> str:
    """Число: целое, дробь (если красиво) или десятичное; минус — типографский."""
    if isinstance(v, str):
        return v.replace("-", "−")
    if hasattr(v, "m") or type(v).__name__ == "MNum":
        return str(v)
    v = float(v)
    if abs(v - round(v)) < 1e-9:
        s = str(int(round(v)))
    else:
        fr = Fraction(v).limit_denominator(1000)
        s = f"{fr.numerator}/{fr.denominator}" if abs(float(fr) - v) < 1e-9 else f"{v:.3f}".rstrip("0")
    return s.replace("-", "−")


def lin(coefs, prefix="x", names=None) -> str:
    parts = []
    for j, c in enumerate(coefs):
        if abs(c) < 1e-12:
            continue
        mag = abs(c)
        vname = names[j] if names and j < len(names) else f"{prefix}{j + 1}"
        term = (f"{f(mag)}" if abs(mag - 1) > 1e-12 else "") + vname
        parts.append(("− " if c < 0 else "+ ") + term if parts else ("−" if c < 0 else "") + term)
    return " ".join(parts) if parts else "0"


def task_blocks(task, title="Дано"):
    sign_txt = {"<=": "≤", ">=": "≥", "=": "=", "∀": "любое"}
    out = S(f"{title}:", "red")
    out += FORM(f"f(x) = {lin(task['objective_coefficients'])} → {'max' if task['maximize'] else 'min'}", "black")
    for row, s, b in zip(task["constraint_matrix"], task["constraint_signs"], task["right_sides"]):
        out += FORM(f"{lin(row)} {sign_txt[s]} {f(b)}", "black", 2)
    xs = task.get("constraint_signs_of_xi") or [">="] * len(task["objective_coefficients"])
    if all(s == ">=" for s in xs):
        out += FORM(f"x1, …, x{len(xs)} ≥ 0", "black", 2)
    else:
        out += FORM(",  ".join(f"x{j + 1} {sign_txt[s]}" + (" 0" if s != "∀" else "") for j, s in enumerate(xs)), "black", 2)
    return out


def _vec(v):
    return "(" + "; ".join(f(x) for x in v) + ")"


# ---------------------------------------------------------------------------
def basis_table(st, names=None, label=""):
    """Жорданова таблица как в конспекте: сверху — только небазисные переменные, слева — базисные.
    Переменная никогда не стоит и в столбце, и в строке. Искусственные w после выхода из базиса
    остаются в шапке в фазе 1 и вычёркиваются (не показываются) в фазе 2."""
    names = names or st["var_names"]
    A, b, basis = st["A"], st["b"], st["basis"]
    basic = set(basis)
    free = [j for j in range(len(names)) if j not in basic
            and not (st.get("phase") == 2 and names[j].startswith("w"))]
    rows = [[f(A[i][j]) for j in free] + [f(b[i])] for i in range(len(A))]
    pivot = None
    if st.get("leaving") is not None:
        pivot = (st["leaving"], free.index(st["entering"]))
    return TableBlock([names[j] for j in free] + ["b"], [names[c] for c in basis], rows, "Δ",
                      [f(st["deltas"][j]) for j in free] + [f(st["value"])], pivot=pivot,
                      hl_row=st.get("leaving"), hl_col=pivot[1] if pivot else None, corner=label)


def primal_blocks(task, res, title="Симплекс-метод"):
    blocks = H(title, "red") + task_blocks(task)
    phase = None
    for st in res["steps"]:
        if st.get("phase") != phase:
            phase = st.get("phase")
            if phase:
                blocks.append(PageBreak())
                blocks += S("Фаза 1: вспомогательная задача F = −Σw → max" if phase == 1
                            else "Фаза 2: искусственные переменные убраны, решаем исходную f", "blue")
        names = st["var_names"]
        blocks += S(f"Таблица {st['iteration'] + 1}", "green")
        blocks.append(basis_table(st))
        e, l = st["entering"], st["leaving"]
        if st["step"] == "optimal":
            blocks += T("Все Δj ≥ 0 — план оптимален.", "green", bold=True)
        elif st["step"] == "unbounded":
            blocks += T(f"В столбце {names[e]} нет положительных элементов — функция не ограничена.", "red")
        else:
            ratios = [f"{f(st['b'][i])}/{f(st['A'][i][e])}" for i in range(len(st["A"])) if st["A"][i][e] > 1e-9]
            blocks += T(f"Ведущий столбец {names[e]} (наименьшая Δ = {f(st['deltas'][e])}). "
                        f"Отношения b/a: {'; '.join(ratios)} — ведущая строка {names[st['basis'][l]]}. "
                        f"Вводим {names[e]}, выводим {names[st['basis'][l]]}.", "orange")
    return blocks + _result(task, res)


def _result(task, res):
    blocks = [PageBreak()] + H("Ответ", "red")
    if res["status"] == "optimal":
        n = len(res["plan"])
        blocks += FORM("x* = " + _vec(res["plan"]), "blue", 0)
        blocks += T(f"f* = {f(res['objective_value'])}", "red", size=24, bold=True)
        blocks += T("Метод завершён.", "green")
    else:
        names = {"infeasible": "Задача не имеет допустимых планов.", "unbounded": "Функция не ограничена.",
                 "iteration_limit": "Превышен лимит итераций."}
        blocks += T(res.get("message") or names.get(res["status"], res["status"]), "red")
    return blocks


# ---------------------------------------------------------------------------
def dual_blocks(task, res):
    blocks = H("Двойственный симплекс-метод", "red") + task_blocks(task)
    n = len(task["objective_coefficients"])
    steps = res["steps"]
    if not steps:
        return blocks + _result(task, res)
    m = len(steps[0]["tableau"]) - 1
    names = [f"x{j + 1}" for j in range(n)] + [f"s{i + 1}" for i in range(m)]

    def name(c):
        return names[c]

    for k, st in enumerate(steps):
        t, basis = st["tableau"], st["basis"]
        m_cur = len(t) - 1
        dropped = set(st.get("dropped") or ())
        free = [j for j in range(len(names)) if j not in set(basis) and j not in dropped]
        rows = [[f(t[i][j]) for j in free] + [f(t[i][-1])] for i in range(m_cur)]
        nxt = steps[k + 1]["basis"] if k + 1 < len(steps) else None
        row = col = None
        if st.get("pivot") is not None:
            row, col = st["pivot"]
        elif nxt and len(nxt) == m_cur:
            row = next((i for i in range(m_cur) if nxt[i] != basis[i]), None)
            col = nxt[row] if row is not None else None
        blocks += S(f"Таблица {k + 1}", "green")
        pc = free.index(col) if (col is not None and col in free) else None
        blocks.append(TableBlock([names[j] for j in free] + ["b"], [name(c) for c in basis], rows, "Δ",
                                 [f(t[-1][j]) for j in free] + [f(t[-1][-1])],
                                 pivot=(row, pc) if (row is not None and pc is not None) else None,
                                 hl_row=row, hl_col=pc))
        if st.get("note"):
            blocks += T(st["note"], "orange")
        elif row is not None and col is not None:
            neg = f(t[row][-1])
            blocks += T(f"Ведущая строка {name(basis[row])} (b = {neg} — наименьшее отрицательное). "
                        f"Ведущий столбец {name(col)} (наименьшее Δ/|a| среди отрицательных a). "
                        f"Вводим {name(col)}, выводим {name(basis[row])}.", "orange")
        elif k == len(steps) - 1:
            if res["status"] == "optimal":
                blocks += T("Все b ≥ 0 — план оптимален.", "green", bold=True)
    return blocks + _result(task, res)


# ---------------------------------------------------------------------------
def simultaneous_blocks(task, res, way="formula"):
    blocks = H("Одновременное решение прямой и двойственной задач", "green")
    blocks += task_blocks(task)
    p, d = res["primal_result"], res["dual_result"]
    dual_steps = d["steps"]
    blocks += S("1) Строим двойственную задачу", "blue")
    for ln in dual_steps[0]["text"]:
        blocks += FORM(ln.replace("·", ""), "green")
    blocks += S("2) Решаем прямую симплекс-методом, переходим к каноническому виду", "blue")
    for st in p["steps"]:
        if st["step"] == "canonical_form":
            A, b = st["constraint_matrix"], st["right_sides"]
            vnames = st.get("var_names")
            for row, rhs in zip(A, b):
                blocks += FORM(lin(row, names=vnames) + f" = {f(rhs)}", "black", 2)
            blocks += FORM("f(x) = " + lin(st["objective_coefficients"], names=vnames) + " → max", "black", 2)
        elif st["step"] == "simplex_table":
            piv = st["pivot"]
            blocks += S(f"Таблица {st['iteration'] + 1}", "purple")
            rows = [[f(v) for v in r] for r in st["rows"]]
            pv = (piv["row"], piv["col"]) if piv and piv.get("leave") else None
            hl_col = piv["col"] if piv and "col" in piv else (pv[1] if pv else None)
            blocks.append(TableBlock(st["free"] + ["b"], st["basis"], rows, "Δ", [f(v) for v in st["delta"]],
                                     pivot=pv, hl_row=pv[0] if pv else None, hl_col=hl_col))
            if pv:
                blocks += T(f"Вводим {piv['enter']}, выводим {piv['leave']}.", "orange")
            elif piv:
                blocks += T(f"Столбец {piv['enter']} без положительных элементов — f не ограничена.", "red")
            else:
                blocks += T("Все Δj ≥ 0 — план оптимален.", "green", bold=True)
    if p["status"] != "optimal":
        return blocks + [PageBreak()] + H("Ответ", "red") + T(res["message"] or "", "red")
    blocks += FORM("x* = " + _vec(p["plan"]) + f",   f* = {f(p['objective_value'])}", "blue", 0)
    blocks.append(PageBreak())
    blocks += S("3) Решение двойственной задачи по конечной таблице", "blue")
    s1, s2 = dual_steps[1], dual_steps[2]
    n, m = len(task["objective_coefficients"]), len(task["constraint_matrix"])
    if way == "inverse":
        blocks += S("Способ 2: обратная матрица, y* = C_B · B⁻¹", "green")
        if s2["B"]:
            m_act = len(s2["B"])
            act_rows = s2.get("active_rows", list(range(m)))
            blocks += T("Базисные переменные конечной таблицы: " + ", ".join(s2["basis_vars"]) +
                        ". Составляем B из столбцов A^j базисных переменных (из канонического вида) "
                        "и вектор C_B из их коэффициентов в целевой функции.", "black")
            blocks += FORM("C_B = " + _vec(s2["c_B"]), "black")
            blocks.append(TableBlock(["A" + v[1:] for v in s2["basis_vars"]], [""] * m_act,
                                     [[f(v) for v in r] for r in s2["B"]], corner="B"))
            blocks += T("Находим обратную матрицу B⁻¹ (схема [B | E] → [E | B⁻¹]):", "black")
            blocks.append(TableBlock([f"y{k + 1}" for k in act_rows], list(s2["basis_vars"]),
                                     [[f(v) for v in r] for r in s2["B_inv"]], corner="B⁻¹"))
        if s2.get("dropped_rows"):
            blocks += T("Линейно зависимые ограничения исключены, соответствующие yi = 0.", "grey")
        blocks += FORM("y* = C_B · B⁻¹ = " + _vec(s2["y"]), "red")
        y_used = s2["y"]
    else:
        blocks += S("Способ 1: формула Δj = (y*, A^j) − c_j", "green")
        if s1.get("has_slack", True):
            blocks += T("Δj — оценки из конечной таблицы. Для балансовых переменных A^j — единичный вектор, "
                        "а c_j = 0, поэтому Δj = y_k (k — номер строки, где стоит единица).", "black")
            for k in range(m):
                nm = f"x{n + k + 1}"
                e = _vec([1 if i == k else 0 for i in range(m)])
                val = s1["estimates"].get(nm, s1["y"][k])
                blocks += FORM(f"Δ{n + k + 1} = (y*, A{n + k + 1}) − c{n + k + 1}:   {f(val)} = "
                               f"(y1; …; y{m})·{e} − 0   ⇒   y{k + 1} = {f(s1['y'][k])}", "black", 2)
        else:
            blocks += T("Δj — оценки из конечной таблицы. По формуле связи Δj = (y*, A^j) − c_j. "
                        "Для базисных переменных конечной таблицы Δj = 0, поэтому (y*, A^j) = c_j:", "black")
            for eq in s1.get("equations", []):
                blocks += FORM(eq, "black", 2)
            blocks += T("Решая полученную систему уравнений относительно y, находим:", "black")
        blocks += FORM("y* = " + _vec(s1["y"]), "red")
        y_used = s1["y"]
    blocks += T("Проверка вторым способом совпала." if s1.get("agrees_with_inverse_method")
                else "Способы разошлись — где-то ошибка!", "green")
    blocks.append(PageBreak())
    blocks += H("Ответ", "red")
    blocks += FORM("x* = " + _vec(p["plan"]) + f",   f* = {f(p['objective_value'])}", "blue", 0)
    blocks += FORM("y* = " + _vec(y_used) + f",   g* = {f(d['objective_value'])}", "red", 0)
    blocks += T(f"f* = g* = {f(p['objective_value'])} — по теореме двойственности решения оптимальны."
                if res["same_optimum"] else "f* ≠ g* — где-то ошибка.", "green", bold=True)
    return blocks


# ---------------------------------------------------------------------------
def check_blocks(task, plan, res, mod):
    sg = {"<=": "≤", ">=": "≥", "=": "=", "∀": "любое"}
    blocks = H("Проверка плана на оптимальность", "orange") + task_blocks(task)
    blocks += FORM("Проверяем план x° = " + _vec(plan), "blue", 0)

    # 1) допустимость: только сообщаем, решение продолжаем
    viol = mod.is_plan_normal(task=task, plan=plan)
    blocks += S("1) План допустим для прямой задачи?", "orange")
    if viol:
        for v in viol:
            blocks += FORM(v, "red")
        blocks += T("План недопустим, но проверку продолжаем: смотрим, что получится в двойственной задаче.", "black")
    else:
        blocks += T("Все ограничения и знаки переменных выполнены.", "green")

    # 2) множества
    dual = mod.create_reverb_matrix(task=task)
    Ix, Jx = mod.create_Ix(task, plan), mod.create_Jx(plan)
    blocks += S("2) Множества J(x) и I(x)", "orange")
    blocks += FORM("J(x) — номера ненулевых координат плана:  J(x) = {" + ", ".join(map(str, sorted(Jx))) + "}", "black")
    blocks += FORM("I(x) — номера строк, где ограничение выполнено строго:  I(x) = {" + ", ".join(map(str, sorted(Ix))) + "}", "black")
    blocks += T("По теореме о дополняющей нежёсткости: для j из J(x) j-е ограничение двойственной задачи "
                "должно быть равенством, а для i из I(x) должно быть yi = 0.", "grey")

    # 3) двойственная задача + знаки y
    blocks += S("3) Двойственная задача", "orange")
    blocks += FORM(f"g(y) = {lin(dual['objective_coefficients'], 'y')} → {'max' if dual['maximize'] else 'min'}", "green")
    for row, s, b in zip(dual["constraint_matrix"], dual["constraint_signs"], dual["right_sides"]):
        blocks += FORM(f"{lin(row, 'y')} {sg[s]} {f(b)}", "green", 2)
    ys = dual["constraint_signs_of_xi"]
    blocks += FORM(",  ".join(f"y{i + 1} {sg[s]}" + (" 0" if s != "∀" else "") for i, s in enumerate(ys)), "green", 2)

    # 4) система для y
    blocks += S("4) Система для y", "orange")
    try:
        sysm = mod.build_equations_system(dual_task=dual, Ix=Ix, Jx=Jx)
        if not sysm["constraint_matrix"]:
            blocks += T("J(x) пуст — уравнений нет, все yi берём равными 0.", "black")
        for j, (row, b) in enumerate(zip(sysm["constraint_matrix"], sysm["right_sides"])):
            blocks += FORM(lin(row, "y") + f" = {f(b)}", "black", 2)
        if Ix:
            blocks += T("Из системы убраны yi для i из I(x): " + ", ".join(f"y{i}" for i in sorted(Ix)) + " (они равны 0).", "grey")
    except ValueError as e:
        blocks += T(str(e), "red")

    # 5) решение и проверка
    blocks += S("5) Решение системы и проверка допустимости y", "orange")
    y = res["estimates"]
    if y is None:
        blocks += T("Система для y несовместна (получилось уравнение вида 0 = c, c ≠ 0), "
                    "значит подходящего y не существует.", "red")
    else:
        blocks += FORM("y* = " + _vec(y), "red")
        dual_viol = mod.check_dual_contradictions(dual_task=dual, y_star=y, Jx=Jx)
        if dual_viol:
            blocks += T("y* не годится как план двойственной задачи:", "red")
            for v in dual_viol:
                blocks += FORM(v, "red", 2)
        else:
            blocks += T("y* допустим: знаки yi и остальные ограничения двойственной задачи выполнены.", "green")

    blocks += S("Вывод", "orange")
    if res["is_optimal"]:
        blocks += T(res["message"], "green", size=22, bold=True)
    else:
        reason = ("система для y несовместна" if y is None
                  else "в системе для y возникли противоречия" if not viol or dual_viol
                  else "план недопустим")
        blocks += T(f"{res['message']} Причина: {reason}.", "red", size=22, bold=True)
    return blocks