"""Genera los recursos del logo de SULFUR a partir de sulfur/assets/logo_fuente.png (logo dorado sobre negro):

  sulfur/assets/logo.png     logo verde holográfico con fondo transparente (512 px de ancho)
  sulfur/assets/splash.png   pantalla de carga: logo + "SULFUR", estilo CRT (como el tema de la app)
  sulfur/assets/sulfur.ico   ícono de Windows (16..256 px) para el acceso directo y la ventana
  sulfur/assets/icono.png    el mismo ícono en PNG (ventana de glfw)

Uso: python herramientas/crear_logo.py
"""
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS = os.path.join(RAIZ, "sulfur", "assets")


def fuente(tam):
    try:
        import imgui_bundle
        return ImageFont.truetype(os.path.join(os.path.dirname(imgui_bundle.__file__), "assets", "fonts",
                                               "Inconsolata-Medium.ttf"), tam)
    except Exception:
        return ImageFont.load_default()


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def holografico(src, lineas=True, con_glow=True):
    """Logo dorado sobre negro -> verde holográfico RGBA (alfa = la forma)."""
    a = np.asarray(src.convert("RGB")).astype(np.float32) / 255.0
    h, w = a.shape[:2]
    lum = a.max(-1)                                   # el dorado es amarillo: max(r,g,b) es su brillo
    forma = smooth(0.30, 0.55, lum)
    # caras del bisel: el rojo del dorado baja en las caras en sombra
    luz = np.clip((lum - 0.45) / 0.55, 0, 1) * np.clip(a[..., 0] / np.maximum(lum, 1e-3), 0, 1)
    espec = np.clip((a[..., 2] - 0.55) / 0.45, 0, 1) * luz           # reflejos blancos del oro
    # iridiscencia: bandas diagonales que pasan por lima, verde fósforo, esmeralda y cian
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    fase = (xx / w * 1.4 + yy / h * 0.9 + luz * 0.35) % 1.0
    tonos = np.array([[0.62, 1.00, 0.18], [0.16, 1.00, 0.38], [0.00, 0.80, 0.45], [0.05, 0.95, 0.85],
                      [0.62, 1.00, 0.18]])
    pos = fase * (len(tonos) - 1)
    i0 = np.floor(pos).astype(int); t = (pos - i0)[..., None]
    t = t * t * (3 - 2 * t)
    base = tonos[i0] * (1 - t) + tonos[np.minimum(i0 + 1, len(tonos) - 1)] * t
    oscuro = np.array([0.0, 0.16, 0.08])
    col = oscuro + (base - oscuro) * (0.25 + 0.75 * luz[..., None])
    col = col + (np.array([0.82, 1.0, 0.90]) - col) * (espec[..., None] ** 1.5) * 0.85
    if lineas:                                        # líneas de barrido del holograma
        col *= (0.80 + 0.20 * (np.sin(yy * np.pi / 3.0) ** 2))[..., None]
    rgba = np.dstack([np.clip(col, 0, 1), forma])
    im = Image.fromarray((rgba * 255 + 0.5).astype(np.uint8), "RGBA")
    if not con_glow:
        return im
    glow_a = Image.fromarray((forma * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(w / 70))
    glow = Image.new("RGBA", im.size, (40, 255, 120, 0))
    glow.putalpha(glow_a.point(lambda v: int(v * 0.8)))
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


def splash(logo):
    W, H = 640, 400
    s = 2                                             # se dibuja al doble y se reduce (bordes suaves)
    im = Image.new("RGBA", (W * s, H * s), (3, 10, 5, 255))
    d = ImageDraw.Draw(im)
    lg = logo.copy()
    lg.thumbnail((int(W * s * 0.62), int(H * s * 0.52)), Image.LANCZOS)
    im.alpha_composite(lg, ((W * s - lg.width) // 2, int(H * s * 0.10)))
    # "SULFUR" con brillo
    f = fuente(54 * s)
    texto = "S U L F U R"
    tw = d.textlength(texto, font=f)
    ty = int(H * s * 0.66)
    capa = Image.new("RGBA", im.size, (0, 0, 0, 0))
    ImageDraw.Draw(capa).text(((W * s - tw) / 2, ty), texto, font=f, fill=(60, 255, 140, 255))
    brillo = capa.filter(ImageFilter.GaussianBlur(10 * s))
    im.alpha_composite(brillo)
    im.alpha_composite(brillo)
    d = ImageDraw.Draw(im)
    d.text(((W * s - tw) / 2, ty), texto, font=f, fill=(190, 255, 215, 255))
    f2 = fuente(15 * s)
    sub = "node-based live visuals"
    d.text(((W * s - d.textlength(sub, font=f2)) / 2, int(H * s * 0.82)), sub, font=f2, fill=(60, 170, 95, 255))
    # marco y líneas CRT
    d.rectangle((s, s, W * s - 1 - s, H * s - 1 - s), outline=(40, 200, 100, 255), width=2 * s)
    im = im.resize((W, H), Image.LANCZOS)
    a = np.asarray(im).astype(np.float32)
    a[1::3, :, :3] *= 0.80
    return Image.fromarray(a.astype(np.uint8), "RGBA").convert("RGB")


def main():
    src = Image.open(os.path.join(ASSETS, "logo_fuente.png"))
    logo = recortar(holografico(src))
    logo_g = logo.copy()
    logo_g.thumbnail((512, 512), Image.LANCZOS)
    logo_g.save(os.path.join(ASSETS, "logo.png"))
    splash(logo).save(os.path.join(ASSETS, "splash.png"))
    # ícono: sin líneas de barrido (en 16 px solo ensucian) y cuadrado
    ico = cuadrado(recortar(holografico(src, lineas=False, con_glow=False), 0.01))
    ico.resize((256, 256), Image.LANCZOS).save(os.path.join(ASSETS, "icono.png"))
    ico.save(os.path.join(ASSETS, "sulfur.ico"), sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64),
                                                         (128, 128), (256, 256)])
    print("listo:", ", ".join(sorted(f for f in os.listdir(ASSETS) if f != "logo_fuente.png")))


if __name__ == "__main__":
    main()
