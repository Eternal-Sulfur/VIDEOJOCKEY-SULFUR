"""SULFUR - top.texto node."""
import numpy as np
from ...engine.core import DAT, P, register
from ._base import TOPBase, copiar


def _buscar_fuente(path, size):
    from PIL import ImageFont
    cands = []
    if path:
        cands.append(path)
    cands += ["C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/arial.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/System/Library/Fonts/Helvetica.ttc"]
    for c in cands:
        try:
            return ImageFont.truetype(c, size)
        except Exception:
            continue
    return ImageFont.load_default(size)


@register
class Texto(TOPBase):
    TYPE, LABEL, CAT = "top.texto", "Text", "Generators"
    BASE = "text"
    ORDER = 40
    HELP = "Draws text. Connect a Text DAT to use its contents."
    INPUTS = [("Text DAT", DAT)]
    PARAMS = [
        P("texto", "text", "SULFUR", "Text"),
        P("fuente", "file", "", "Font (.ttf)", filetypes=["*.ttf", "*.otf"]),
        P("tamano", "float", 160.0, "Size", 8, 800),
        P("color", "rgba", [1, 1, 1, 1], "Color"), P("fondo", "rgba", [0, 0, 0, 0], "Background"),
        P("posicion", "xy", [0.5, 0.5], "Position"),
        P("alinear", "menu", "centro", "Align", options=["izquierda", "centro", "derecha"], option_labels=["left", "center", "right"]),
        P("interlineado", "float", 1.1, "Line spacing", 0.5, 3),
    ]

    def cook(self):
        from PIL import Image, ImageDraw
        src = self.inp(0)
        txt = src.text() if src is not None and hasattr(src, "text") else str(self.p("texto"))
        w, h = self.out_size()
        size = max(4, int(self.p("tamano") * h / 1080))
        key = (txt, self.p("fuente"), size, tuple(self.p("color")), tuple(self.p("fondo")),
               tuple(self.p("posicion")), self.p("alinear"), self.p("interlineado"), w, h)
        if key == getattr(self, "_key", None) and getattr(self, "tex", None) is not None \
                and self.tex.size == (w, h) and self.tex.dtype == self.out_dtype():
            return
        self._key = key
        bg = self.p("fondo")
        img = Image.new("RGBA", (w, h), tuple(int(c * 255) for c in bg))
        d = ImageDraw.Draw(img)
        font = _buscar_fuente(self.p("fuente"), size)
        al = {"izquierda": "left", "centro": "center", "derecha": "right"}[self.p("alinear")]
        anchor = {"left": "la", "center": "ma", "right": "ra"}[al]
        bbox = d.multiline_textbbox((0, 0), txt, font=font, align=al, spacing=int(size * (self.p("interlineado") - 1)))
        th = bbox[3] - bbox[1]
        px, py = self.p("posicion")
        x, y = px * w, (1 - py) * h - th / 2 - bbox[1]
        col = tuple(int(c * 255) for c in self.p("color"))
        d.multiline_text((x, y), txt, font=font, fill=col, align=al, anchor=anchor,
                         spacing=int(size * (self.p("interlineado") - 1)))
        a = np.asarray(img).astype("f4") / 255.0
        a[..., :3] *= a[..., 3:4]
        a = (a[::-1] * 255).astype("u1")
        # the text is drawn in 8 bits, then copied into the output (its size and pixel format)
        up = getattr(self, "_up", None)
        if up is None or up.size != (w, h):
            self.gpu.idle()
            if up is not None:
                up.release()
            self._up = up = self.ctx.texture((w, h), 4, dtype="f1")
        up.write(a.tobytes())
        copiar(self.gpu, up, self.target())
