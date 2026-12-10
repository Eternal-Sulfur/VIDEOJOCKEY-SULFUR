"""SULFUR - dat.tabla node."""
from ...engine.core import P, register
from ._base import DatBase


@register
class TablaDAT(DatBase):
    TYPE, LABEL = "dat.tabla", "Table DAT"
    BASE = "table"
    ORDER = 370
    HELP = "Comma separated table. In expressions: op('table1')[row, col]."
    PARAMS = [P("texto", "code", "nombre,valor\nvelocidad,0.5\ncolor,1", "Rows (CSV)")]

    def rows(self):
        return [[c.strip() for c in ln.split(",")] for ln in str(self.p("texto")).splitlines() if ln.strip()]

    def text(self):
        return str(self.p("texto"))

    def cell(self, r, c):
        rows = self.rows()
        if isinstance(c, str):
            c = rows[0].index(c) if rows and c in rows[0] else 0
        if isinstance(r, str):
            r = next((i for i, row in enumerate(rows) if row and row[0] == r), 0)
        v = rows[r][c]
        try:
            return float(v)
        except ValueError:
            return v

    def __getitem__(self, k):
        if isinstance(k, tuple):
            return self.cell(*k)
        return self.rows()[k]
