"""Genera los recursos del logo de SULFUR a partir de sulfur/assets/logo_fuente.png (logo dorado sobre negro).
Estilo: verde Matrix (#00FF41) con glitch.

  sulfur/assets/logo.png           logo verde Matrix con glitch, fondo transparente (512 px de ancho)
  sulfur/assets/sulfur.ico         ícono de Windows (16..256 px), limpio para que se lea chico
  sulfur/assets/icono.png          el mismo ícono en PNG (ventana de glfw)
  sulfur/assets/splash_fondo.png   pantalla de carga: fondo y marco
  sulfur/assets/splash_frente.png  pantalla de carga: logo + "SULFUR" con su brillo (RGBA)
  sulfur/assets/glifos.png         katakana espejados y dígitos para la lluvia estilo Matrix
  sulfur/assets/splash.png         primer cuadro de la animación (se ve al instante y si no hay numpy/Pillow)

La animación glitch se genera en vivo en sulfur/splash_anim.py. Las fuentes solo se usan aquí (el texto
queda dibujado en las imágenes), así que la PC donde corre SULFUR no las necesita.
Uso: python herramientas/crear_logo.py [--video vista.mp4]   (--video: 6 s de la animación, para revisarla)
"""
import os
import random
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS = os.path.join(RAIZ, "sulfur", "assets")
sys.path.insert(0, RAIZ)

F_TITULO = "/usr/share/fonts/truetype/google-fonts/ofl/archivoblack/ArchivoBlack-Regular.ttf"   # OFL
F_MONO = "/usr/share/fonts/truetype/google-fonts/ofl/anonymouspro/AnonymousPro-Bold.ttf"        # OFL
F_KANA = ("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 5)                          # Noto Sans Mono CJK JP

W, H = 720, 450                       # pantalla de carga
# rampa verde Matrix: negro -> verde profundo -> verde fósforo -> casi blanco
RAMPA = [(0.00, (0, 10, 3)), (0.30, (0, 59, 0)), (0.55, (0, 143, 17)), (0.82, (0, 255, 65)), (1.00, (190, 255, 205))]


def fuente(ruta, tam, indice=0):
    try:
        return ImageFont.truetype(ruta, tam, index=indice)
    except Exception:
        import imgui_bundle
        return ImageFont.truetype(os.path.join(os.path.dirname(imgui_bundle.__file__), "assets", "fonts",
                                               "Inconsolata-Medium.ttf"), tam)


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def rampa(x):
    pos = np.array([p for p, _ in RAMPA]); col = np.array([c for _, c in RAMPA], np.float32) / 255
    return np.stack([np.interp(x, pos, col[:, k]) for k in range(3)], -1)


def matrix(src, lineas=True, con_glow=True, glitch=0, semilla=7):
    """Logo dorado sobre negro -> verde Matrix RGBA. glitch: cuántas bandas corridas quedan fijas."""
    a = np.asarray(src.convert("RGB")).astype(np.float32) / 255.0
    h, w = a.shape[:2]
    lum = a.max(-1)
    forma = smooth(0.30, 0.55, lum)
    luz = np.clip((lum - 0.40) / 0.60, 0, 1) * np.clip(a[..., 0] / np.maximum(lum, 1e-3), 0, 1)
    espec = np.clip((a[..., 2] - 0.55) / 0.45, 0, 1) * luz
    yy = np.mgrid[0:h, 0:w][0].astype(np.float32)
    # un degradé vertical suave (más brillante arriba, como un monitor) y los reflejos casi blancos
    x = 0.30 + 0.55 * luz * (1.0 - 0.18 * yy / h) + 0.25 * espec
    col = rampa(np.clip(x, 0, 1))
    if lineas:
        col *= (0.72 + 0.28 * (np.sin(yy * np.pi / 3.0) ** 2))[..., None]
    rgba = np.dstack([np.clip(col, 0, 1), forma])
    if glitch:
        r = random.Random(semilla)
        ys = np.where(forma.max(1) > 0.5)[0]
        for _ in range(glitch):
            y = r.randint(int(ys.min()), int(ys.max()))
            alto = r.randint(2, max(3, h // 60))
            rgba[y:y + alto] = np.roll(rgba[y:y + alto], r.choice((-1, 1)) * r.randint(w // 80, w // 22), axis=1)
        # fantasma verde corrido a la derecha (aberración en un solo color)
        fantasma = np.roll(rgba, w // 160, axis=1)
        rgba[..., :3] = np.maximum(rgba[..., :3], fantasma[..., :3] * np.array([0.0, 0.55, 0.15]) * fantasma[..., 3:4])
        rgba[..., 3] = np.maximum(rgba[..., 3], fantasma[..., 3] * 0.35)
    im = Image.fromarray((rgba * 255 + 0.5).astype(np.uint8), "RGBA")
    if not con_glow:
        return im
    glow_a = im.getchannel("A").filter(ImageFilter.GaussianBlur(w / 60))
    glow = Image.new("RGBA", im.size, (0, 255, 65, 0))
    glow.putalpha(glow_a.point(lambda v: int(v * 0.85)))
    return Image.alpha_composite(glow, im)


def recortar(im, margen=0.06):
    x0, y0, x1, y1 = im.getchannel("A").point(lambda v: 255 if v > 8 else 0).getbbox()
    m = int(max(x1 - x0, y1 - y0) * margen)
    return im.crop((max(0, x0 - m), max(0, y0 - m), min(im.width, x1 + m), min(im.height, y1 + m)))


def cuadrado(im):
    lado = max(im.size)
    c = Image.new("RGBA", (lado, lado), (0, 0, 0, 0))
    c.paste(im, ((lado - im.width) // 2, (lado - im.height) // 2), im)
    return c


def texto_con_tracking(d, xy, texto, f, tracking, **kw):
    x, y = xy
    for ch in texto:
        d.text((x, y), ch, font=f, **kw)
        x += d.textlength(ch, font=f) + tracking


def ancho_tracking(d, texto, f, tracking):
    return sum(d.textlength(ch, font=f) for ch in texto) + tracking * (len(texto) - 1)


def fondo():
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    vineta = 1.0 - 0.55 * (((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2)
    base = np.array([0, 7, 2], np.float32)[None, None] * np.clip(vineta, 0.3, 1)[..., None]
    im = Image.fromarray(base.astype(np.uint8), "RGB")
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, W - 1, H - 1), outline=(0, 120, 30), width=2)
    for (x, y, sx, sy) in ((8, 8, 1, 1), (W - 9, 8, -1, 1), (8, H - 9, 1, -1), (W - 9, H - 9, -1, -1)):
        d.line((x, y, x + 22 * sx, y), fill=(0, 255, 65), width=2)        # esquinas tipo visor
        d.line((x, y, x, y + 22 * sy), fill=(0, 255, 65), width=2)
    f = fuente(F_MONO, 12)
    d.text((18, H - 24), "v0.1  //  boot sequence", font=f, fill=(0, 110, 28))
    d.text((W - 18 - d.textlength("MIT  open source", font=f), H - 24), "MIT  open source", font=f, fill=(0, 110, 28))
    return im


def frente(logo):
    s = 2
    im = Image.new("RGBA", (W * s, H * s), (0, 0, 0, 0))
    lg = logo.copy()
    lg.thumbnail((int(W * s * 0.60), int(H * s * 0.50)), Image.LANCZOS)
    im.alpha_composite(lg, ((W * s - lg.width) // 2, int(H * s * 0.07)))
    # SULFUR grueso, con tracking ancho
    f = fuente(F_TITULO, 66 * s)
    d = ImageDraw.Draw(im)
    texto, tr = "SULFUR", 20 * s
    tw = ancho_tracking(d, texto, f, tr)
    ty = int(H * s * 0.60)
    tx = (W * s - tw) / 2
    capa = Image.new("RGBA", im.size, (0, 0, 0, 0))
    texto_con_tracking(ImageDraw.Draw(capa), (tx, ty), texto, f, tr, fill=(0, 255, 65, 255))
    im.alpha_composite(capa.filter(ImageFilter.GaussianBlur(14 * s)))
    im.alpha_composite(capa.filter(ImageFilter.GaussianBlur(4 * s)))
    # letras: verde Matrix con degradé vertical y una ranura horizontal (corte digital)
    letras = Image.new("L", im.size, 0)
    texto_con_tracking(ImageDraw.Draw(letras), (tx, ty), texto, f, tr, fill=255)
    a = np.asarray(letras).astype(np.float32) / 255
    ys = np.where(a.max(1) > 0.5)[0]
    t0, t1 = ys.min(), ys.max()
    yy = np.arange(im.height, dtype=np.float32)[:, None]
    grad = np.clip((yy - t0) / max(1, t1 - t0), 0, 1)
    col = rampa(np.clip(0.98 - 0.22 * grad, 0, 1) * np.ones_like(a))
    corte = ((yy > t0 + (t1 - t0) * 0.56) & (yy < t0 + (t1 - t0) * 0.56 + 3 * s)).astype(np.float32)
    a = a * (1 - corte)
    im.alpha_composite(Image.fromarray((np.dstack([col, a]) * 255).astype(np.uint8), "RGBA"))
    f2 = fuente(F_MONO, 15 * s)
    sub = "N O D E - B A S E D   L I V E   V I S U A L S"
    d = ImageDraw.Draw(im)
    d.text(((W * s - d.textlength(sub, font=f2)) / 2, int(H * s * 0.80)), sub, font=f2, fill=(0, 190, 50, 255))
    return im.resize((W, H), Image.LANCZOS)


def glifos(alto=18):
    """Atlas en una fila: katakana de ancho medio espejados (como en Matrix), dígitos y símbolos."""
    ancho = alto * 3 // 4
    f = fuente(F_KANA[0], alto - 2, F_KANA[1])
    chars = [chr(c) for c in range(0xFF66, 0xFF9E)] + list("0123456789") + list("Z:.=*+<>|")
    im = Image.new("L", (ancho * len(chars), alto), 0)
    for i, ch in enumerate(chars):
        cel = Image.new("L", (ancho, alto), 0)
        dc = ImageDraw.Draw(cel)
        x0, y0, x1, y1 = dc.textbbox((0, 0), ch, font=f)
        dc.text(((ancho - (x1 - x0)) / 2 - x0, (alto - (y1 - y0)) / 2 - y0), ch, font=f, fill=255)
        if ch >= "\uff00":
            cel = cel.transpose(Image.FLIP_LEFT_RIGHT)
        im.paste(cel, (i * ancho, 0))
    return im


def main():
    src = Image.open(os.path.join(ASSETS, "logo_fuente.png"))
    chico = recortar(matrix(src, glitch=6))
    chico.thumbnail((512, 512), Image.LANCZOS)
    chico.save(os.path.join(ASSETS, "logo.png"))
    ico = cuadrado(recortar(matrix(src, lineas=False, con_glow=False), 0.01))
    ico.resize((256, 256), Image.LANCZOS).save(os.path.join(ASSETS, "icono.png"))
    ico.save(os.path.join(ASSETS, "sulfur.ico"), sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64),
                                                         (128, 128), (256, 256)])
    fondo().save(os.path.join(ASSETS, "splash_fondo.png"))
    frente(recortar(matrix(src))).save(os.path.join(ASSETS, "splash_frente.png"))
    glifos().save(os.path.join(ASSETS, "glifos.png"))
    from sulfur.splash_anim import Animacion, FPS
    an = Animacion(semilla=3)
    for _ in range(int(FPS * 0.8)):                   # un cuadro ya asentado, sin glitch, con lluvia
        cuadro = an.cuadro()
    cuadro.save(os.path.join(ASSETS, "splash.png"))
    if "--video" in sys.argv:
        salida = sys.argv[sys.argv.index("--video") + 1]
        import imageio.v2 as imageio
        an = Animacion(semilla=11)
        with imageio.get_writer(salida, fps=FPS, codec="libx264", quality=9, macro_block_size=1) as wv:
            for _ in range(FPS * 6):
                wv.append_data(np.asarray(an.cuadro()))
        print("video:", salida)
    print("listo:", ", ".join(sorted(f for f in os.listdir(ASSETS) if f != "logo_fuente.png")))


if __name__ == "__main__":
    main()
