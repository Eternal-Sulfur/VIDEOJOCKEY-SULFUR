"""SULFUR - Value nodes (like TD CHOPs). Shared bases and helpers for this family."""
from ...engine.core import Node, VAL


class ValBase(Node):
    OUT = VAL
    CAT = "Values"
    NAMES = ["v"]

    def __init__(self, *a):
        super().__init__(*a)
        self.ch = [0.0] * len(self.NAMES)

    def channels(self):
        return self.ch

    def channel_names(self):
        return list(self.NAMES)[:len(self.ch)] + [f"c{i}" for i in range(len(self.NAMES), len(self.ch))]

    def in_chans(self, i):
        src = self.inp(i)
        if src is None or src.OUT != VAL:
            return None
        return list(src.channels())
