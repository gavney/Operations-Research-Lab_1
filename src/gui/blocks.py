"""Блоки содержимого листа: строки, формулы, таблицы. Всё считается в клетках."""
import math
import re

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QFontMetricsF, QPainter, QPen, QPolygonF

from .theme import G, INK, MARGIN_COL, PAGE_COLS, color, hand

TEXT_W = (PAGE_COLS - MARGIN_COL - 2) * G
_SUB = re.compile(r"(?<![A-Za-zА-Яа-я])([xyuvswcbaABΔ])(\d+)")


def _small(font: QFont) -> QFont:
    f = QFont(font)
    f.setPixelSize(max(9, int(font.pixelSize() * 0.66)))
    return f


def rich_width(text: str, font: QFont) -> float:
    fm, sm = QFontMetricsF(font), QFontMetricsF(_small(font))
    w, pos = 0.0, 0
    for m in _SUB.finditer(text):
        w += fm.horizontalAdvance(text[pos:m.start()] + m.group(1)) + sm.horizontalAdvance(m.group(2))
        pos = m.end()
    return w + fm.horizontalAdvance(text[pos:])


def draw_rich(p: QPainter, x: float, base: float, text: str, font: QFont, col) -> float:
    """Текст с нижними индексами (x1 -> x с маленькой 1). Возвращает x конца."""
    p.setPen(color(col))
    fm, sf = QFontMetricsF(font), _small(font)
    sm = QFontMetricsF(sf)
    cx, pos = x, 0
    for m in _SUB.finditer(text):
        seg = text[pos:m.start()] + m.group(1)
        p.setFont(font)
        p.drawText(QPointF(cx, base), seg)
        cx += fm.horizontalAdvance(seg)
        p.setFont(sf)
        p.drawText(QPointF(cx, base + font.pixelSize() * 0.2), m.group(2))
        cx += sm.horizontalAdvance(m.group(2))
        pos = m.end()
    rest = text[pos:]
    p.setFont(font)
    p.drawText(QPointF(cx, base), rest)
    return cx + fm.horizontalAdvance(rest)


def draw_centered(p, cx, cy, text, font, col):
    w = rich_width(text, font)
    draw_rich(p, cx - w / 2, cy + font.pixelSize() * 0.32, text, font, col)


class Block:
    rows = 1

    def paint(self, p: QPainter, x: float, y: float) -> None: ...


class Gap(Block):
    def __init__(self, rows=1):
        self.rows = rows


class PageBreak(Block):
    rows = 0


class TextLine(Block):
    def __init__(self, text, col="blue", indent=0.0, size=20, bold=False):
        self.text, self.col, self.indent, self.size, self.bold = text, col, indent, size, bold

    def paint(self, p, x, y):
        draw_rich(p, x + self.indent * G, y + G - 7, self.text, hand(self.size, self.bold), self.col)


class Heading(Block):
    """Заголовок: если не влезает в ширину листа — переносится на следующую строку."""

    def __init__(self, text, col="red"):
        self.text, self.col = text, col
        self.lines = wrap(text, hand(30, True), TEXT_W)
        self.rows = 2 * len(self.lines)

    def paint(self, p, x, y):
        font = hand(30, True)
        for k, ln in enumerate(self.lines):
            by = y + 2 * G * k
            end = draw_rich(p, x, by + 2 * G - 8, ln, font, self.col)
            p.setPen(QPen(color(self.col), 2))
            p.drawLine(QPointF(x, by + 2 * G - 2), QPointF(min(end, x + TEXT_W), by + 2 * G - 2))


def wrap(text: str, font: QFont, maxw: float) -> list[str]:
    lines, cur = [], ""
    for word in text.split(" "):
        trial = (cur + " " + word).strip()
        if cur and rich_width(trial, font) > maxw:
            lines.append(cur)
            cur = word
        else:
            cur = trial
    lines.append(cur)
    return lines


def T(text: str, col="blue", indent=0.0, size=20, bold=False) -> list[Block]:
    """Абзац: переносится по ширине листа, каждая строка — на своей линейке."""
    out: list[Block] = []
    font = hand(size, bold)
    for para in text.split("\n"):
        for ln in wrap(para, font, TEXT_W - indent * G):
            out.append(TextLine(ln, col, indent, size, bold))
    return out


def H(text, col="red") -> list[Block]:
    return [Heading(text, col)]


def S(text, col="purple") -> list[Block]:
    """Подзаголовок (шаг решения)."""
    return [Gap(1)] + T(text, col, size=22, bold=True)


def FORM(text, col="black", indent=1.0) -> list[Block]:
    return T(text, col, indent, size=21)


class TableBlock(Block):
    """Таблица с подписями строк и столбцов, нижней строкой (Δ), выделением ведущего элемента."""

    def __init__(self, header, row_labels, rows, footer_label=None, footer=None, pivot=None,
                 hl_row=None, hl_col=None, col="blue", corner=""):
        self.header, self.row_labels, self.data = header, row_labels, rows
        self.footer_label, self.footer = footer_label, footer
        self.pivot, self.hl_row, self.hl_col, self.col, self.corner = pivot, hl_row, hl_col, col, corner
        self.rows = 2 * (1 + len(rows) + (1 if footer else 0)) + 1

    def paint(self, p, x, y):
        ncols = len(self.header)
        lw = 3 * G
        cw = min(3 * G, (TEXT_W - lw - G) / max(ncols, 1))
        rh = 2 * G
        nrows = 1 + len(self.data) + (1 if self.footer else 0)
        W, Hh = lw + cw * ncols, rh * nrows
        font = hand(21)
        # выделения
        p.setPen(Qt.NoPen)
        if self.hl_row is not None:
            p.setBrush(QColor(255, 224, 120, 110))
            p.drawRect(QRectF(x, y + rh * (1 + self.hl_row), W, rh))
        if self.hl_col is not None:
            p.setBrush(QColor(255, 224, 120, 110))
            p.drawRect(QRectF(x + lw + cw * self.hl_col, y, cw, Hh))
        p.setBrush(Qt.NoBrush)
        ink = QPen(color(self.col), 2)
        p.setPen(ink)
        p.drawRect(QRectF(x, y, W, Hh))
        for k in range(1, nrows):
            p.drawLine(QPointF(x, y + rh * k), QPointF(x + W, y + rh * k))
        for k in range(ncols):
            p.drawLine(QPointF(x + lw + cw * k, y), QPointF(x + lw + cw * k, y + Hh))
        p.setPen(QPen(color(self.col), 3))
        p.drawLine(QPointF(x, y + rh), QPointF(x + W, y + rh))
        p.drawLine(QPointF(x + lw, y), QPointF(x + lw, y + Hh))
        if self.footer:
            p.drawLine(QPointF(x, y + rh * (nrows - 1)), QPointF(x + W, y + rh * (nrows - 1)))
        # тексты
        draw_centered(p, x + lw / 2, y + rh / 2, self.corner, font, "grey")
        for j, h in enumerate(self.header):
            draw_centered(p, x + lw + cw * (j + 0.5), y + rh / 2, h, font, self.col)
        for i, row in enumerate(self.data):
            draw_centered(p, x + lw / 2, y + rh * (1.5 + i), self.row_labels[i], font, self.col)
            for j, v in enumerate(row):
                draw_centered(p, x + lw + cw * (j + 0.5), y + rh * (1.5 + i), v, font, "black")
        if self.footer:
            ry = y + rh * (nrows - 0.5)
            draw_centered(p, x + lw / 2, ry, self.footer_label or "Δ", font, "red")
            for j, v in enumerate(self.footer):
                draw_centered(p, x + lw + cw * (j + 0.5), ry, v, font, "red")
        if self.pivot:
            r, c = self.pivot
            p.setPen(QPen(color("orange"), 3))
            p.drawEllipse(QRectF(x + lw + cw * c + 4, y + rh * (1 + r) + 5, cw - 8, rh - 10))


def _circle_sign(p, cx, cy, sign, col):
    r = G * 0.36
    p.setPen(QPen(color(col), 2))
    p.setBrush(Qt.NoBrush)
    p.drawEllipse(QPointF(cx, cy), r, r)
    p.drawLine(QPointF(cx - r * 0.55, cy), QPointF(cx + r * 0.55, cy))
    if sign == "+":
        p.drawLine(QPointF(cx, cy - r * 0.55), QPointF(cx, cy + r * 0.55))


class TransportBlock(Block):
    """Транспортная таблица как в лекции: тариф — в правом верхнем углу клетки,
    перевозка — по центру, Δ — слева внизу, ⊕/⊖ — справа внизу, u справа и v снизу."""

    def __init__(self, task, plan=None, basis=None, u=None, v=None, deltas=None, cycle=None,
                 entering=None, fict_row=False, fict_col=False, col="blue"):
        self.tariffs, self.supplies, self.demands = task["tariffs"], task["supplies"], task["demands"]
        self.plan, self.basis = plan, {tuple(c) for c in (basis or [])}
        self.u, self.v, self.deltas, self.cycle = u, v, deltas, cycle or []
        self.entering, self.fict_row, self.fict_col, self.col = entering, fict_row, fict_col, col
        self.m, self.n = len(self.supplies), len(self.demands)
        self.rows = 2 + 3 * self.m + (2 if v is not None else 0) + 1

    def paint(self, p, x, y):
        m, n = self.m, self.n
        lab_w, sup_w, u_w = 2 * G, 3 * G, (3 * G if self.u is not None else 0)
        cw = min(4 * G, (TEXT_W - lab_w - sup_w - u_w) / n)
        ch, hh = 3 * G, 2 * G
        x0 = x + lab_w + sup_w
        W = lab_w + sup_w + cw * n + u_w
        vh = 2 * G if self.v is not None else 0
        Hh = hh + ch * m + vh
        font, big, small = hand(21), hand(24, True), hand(15)
        ink = color(self.col)

        p.setPen(QPen(ink, 1.6))
        p.setBrush(Qt.NoBrush)
        p.drawRect(QRectF(x, y, W, Hh))
        for i in range(1, m):
            p.drawLine(QPointF(x, y + hh + ch * i), QPointF(x + W - u_w, y + hh + ch * i))
        for j in range(1, n):
            p.drawLine(QPointF(x0 + cw * j, y), QPointF(x0 + cw * j, y + Hh - vh))
        p.setPen(QPen(ink, 3))
        p.drawLine(QPointF(x, y + hh), QPointF(x + W - u_w, y + hh))
        p.drawLine(QPointF(x0, y), QPointF(x0, y + Hh - vh))
        if u_w:
            p.drawLine(QPointF(x + W - u_w, y), QPointF(x + W - u_w, y + Hh))
        if vh:
            p.drawLine(QPointF(x, y + Hh - vh), QPointF(x + W, y + Hh - vh))
        p.setPen(QPen(ink, 1.4))
        p.drawLine(QPointF(x, y), QPointF(x0, y + hh))     # «заказы/запасы»
        p.drawLine(QPointF(x + lab_w, y + hh), QPointF(x + lab_w, y + Hh - vh))
        p.setFont(small)
        p.setPen(color("grey"))
        p.drawText(QPointF(x0 - G * 2.3, y + G * 0.7), "заказы")
        p.drawText(QPointF(x + 4, y + hh - 6), "запасы")

        for j in range(n):
            cx = x0 + cw * (j + 0.5)
            name = f"B{j + 1}" + ("*" if self.fict_col and j == n - 1 else "")
            draw_centered(p, cx, y + G * 0.55, name, font, self.col)
            draw_centered(p, cx, y + G * 1.45, _n(self.demands[j]), font, "black")
        if u_w:
            draw_centered(p, x + W - u_w / 2, y + hh / 2, "u", big, "red")
        for i in range(m):
            cy = y + hh + ch * (i + 0.5)
            name = f"A{i + 1}" + ("*" if self.fict_row and i == m - 1 else "")
            draw_centered(p, x + lab_w / 2, cy, name, font, self.col)
            draw_centered(p, x + lab_w + sup_w / 2, cy, _n(self.supplies[i]), font, "black")
            if u_w:
                draw_centered(p, x + W - u_w / 2, cy, _n(self.u[i]), font, "red")
            for j in range(n):
                cx0, cy0 = x0 + cw * j, y + hh + ch * i
                # тариф в рамочке справа вверху
                bw, bh = G * 1.15, G * 0.85
                p.setPen(QPen(color("grey"), 1.2))
                p.drawRect(QRectF(cx0 + cw - bw, cy0, bw, bh))
                draw_centered(p, cx0 + cw - bw / 2, cy0 + bh / 2, _n(self.tariffs[i][j]), small, "grey")
                if (i, j) in self.basis and self.plan is not None:
                    draw_centered(p, cx0 + cw / 2, cy0 + ch * 0.58, _n(self.plan[i][j]), big, "blue")
                elif self.deltas is not None and self.deltas[i][j] is not None:
                    d = self.deltas[i][j]
                    draw_rich(p, cx0 + 5, cy0 + ch - 6, _n(d), small, "red" if d < -1e-9 else "green")
        if self.v is not None:
            draw_centered(p, x + lab_w + sup_w / 2, y + Hh - vh / 2, "v", big, "red")
            for j in range(n):
                draw_centered(p, x0 + cw * (j + 0.5), y + Hh - vh / 2, _n(self.v[j]), font, "red")

        if self.cycle:
            pts = []
            for a, b, s in self.cycle:
                pts.append(QPointF(x0 + cw * b + cw * 0.14, y + hh + ch * a + ch * 0.2))
            pen = QPen(color("purple"), 2.4, Qt.DashLine)
            p.setPen(pen)
            p.drawPolygon(QPolygonF(pts))
            for (a, b, s), pt in zip(self.cycle, pts):
                p.setBrush(color("purple"))
                p.setPen(Qt.NoPen)
                p.drawEllipse(pt, 3.5, 3.5)
                p.setBrush(Qt.NoBrush)
                cx0, cy0 = x0 + cw * b, y + hh + ch * a
                _circle_sign(p, cx0 + cw - G * 0.55, cy0 + ch - G * 0.55, s, "purple")


def _n(v) -> str:
    if v is None:
        return ""
    v = float(v)
    if abs(v - round(v)) < 1e-9:
        return str(int(round(v)))
    from fractions import Fraction
    fr = Fraction(v).limit_denominator(1000)
    if abs(float(fr) - v) < 1e-9:
        return f"{fr.numerator}/{fr.denominator}"
    return f"{v:.3f}".rstrip("0").rstrip(".")


def _heading_need(blocks: list[Block], idx: int, rows_per_page: int) -> int:
    """Сколько строк нужно заголовку вместе со следующим блоком, чтобы не отрываться от него."""
    b = blocks[idx]
    gap = 0
    j = idx + 1
    while j < len(blocks) and isinstance(blocks[j], Gap):
        gap += blocks[j].rows
        j += 1
    if j >= len(blocks) or isinstance(blocks[j], PageBreak):
        return b.rows
    nb = blocks[j]
    if isinstance(nb, (TableBlock, TransportBlock)):
        total = b.rows + gap + nb.rows
        return total if total <= rows_per_page else b.rows
    follow = 0
    while j < len(blocks) and not isinstance(blocks[j], PageBreak) and follow < 3:
        follow += blocks[j].rows
        j += 1
    return b.rows + gap + min(3, follow)


def paginate(blocks: list[Block], rows_per_page: int = 26) -> list[list[tuple[int, Block]]]:
    pages: list[list[tuple[int, Block]]] = [[]]
    r = 0
    for k, b in enumerate(blocks):
        if isinstance(b, PageBreak):
            if pages[-1]:
                pages.append([])
                r = 0
            continue
        need = b.rows
        if isinstance(b, Heading) or (isinstance(b, TextLine) and b.bold):
            need = _heading_need(blocks, k, rows_per_page)
        if r + need > rows_per_page and pages[-1]:
            pages.append([])
            r = 0
        if isinstance(b, Gap) and r == 0:
            continue
        pages[-1].append((r, b))
        r += b.rows
    return pages
