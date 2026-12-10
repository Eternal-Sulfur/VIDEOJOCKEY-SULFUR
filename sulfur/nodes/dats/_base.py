"""SULFUR - Data nodes (DAT). Shared bases and helpers for this family."""
from ...engine.core import DAT, Node


class DatBase(Node):
    OUT = DAT
    CAT = "Data"
    TIME_DEPENDENT = False

    def text(self):
        return ""
