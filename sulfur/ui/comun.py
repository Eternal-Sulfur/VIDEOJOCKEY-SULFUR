"""SULFUR - shared UI constants and helpers (formats, resolutions, keys, small shaders)."""
import logging, os
import glfw
from imgui_bundle import imgui
from ..engine.core import DAT, GEO, TOP, VAL

log = logging.getLogger("sulfur")

ImVec2, ImVec4 = imgui.ImVec2, imgui.ImVec4

# the sulfur/ package folder (this file lives one level below it)
AQUI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DEMOS = os.path.join(os.path.dirname(AQUI), "demos")

ACENTO = (0.45, 1.0, 0.55, 1.0)  # verde fósforo

def appdata():
    base = os.environ.get("APPDATA") or os.path.expanduser("~/.config")
    d = os.path.join(base, "SULFUR")
    os.makedirs(d, exist_ok=True)
    return d

RESOLUCIONES = [(1280, 720), (1920, 1080), (2560, 1440), (3840, 2160), (1080, 1920), (2160, 3840),
                (1080, 1350), (1080, 1080), (1280, 1280), (2160, 2160)]

FORMATOS = [
    ("MP4 H.264 (high quality)", ".mp4", ["-c:v", "libx264", "-preset", "slow", "-crf", "14", "-pix_fmt", "yuv420p",
                                          "-movflags", "+faststart"], False),
    ("MP4 H.264 NVIDIA (fast)", ".mp4", ["-c:v", "h264_nvenc", "-preset", "p6", "-cq", "16", "-b:v", "0",
                                           "-pix_fmt", "yuv420p"], False),
    ("MP4 H.265 / HEVC", ".mp4", ["-c:v", "libx265", "-crf", "16", "-pix_fmt", "yuv420p", "-tag:v", "hvc1"], False),
    ("MOV ProRes 422 HQ", ".mov", ["-c:v", "prores_ks", "-profile:v", "3", "-pix_fmt", "yuv422p10le"], False),
    ("MOV ProRes 4444 (with alpha)", ".mov", ["-c:v", "prores_ks", "-profile:v", "4", "-pix_fmt", "yuva444p10le"], True),
    ("MOV HAP (Resolume)", ".mov", ["-c:v", "hap", "-format", "hap_q"], False),
    ("PNG sequence (with alpha)", ".png", ["-c:v", "png"], True),
]

TECLAS = {**{chr(c): getattr(glfw, f"KEY_{chr(c).upper()}") for c in range(ord("a"), ord("z") + 1)},
          **{str(d): getattr(glfw, f"KEY_{d}") for d in range(10)},
          "space": glfw.KEY_SPACE, "up": glfw.KEY_UP, "down": glfw.KEY_DOWN, "left": glfw.KEY_LEFT,
          "right": glfw.KEY_RIGHT, "enter": glfw.KEY_ENTER}

CONV_SRC = """uniform int uAlfa; out vec4 fragColor;
void main(){ vec4 c = texture(sTD2DInputs[0], vec2(vUV.s, 1.0 - vUV.t));
 if(uAlfa==1){ fragColor = vec4(c.a > 1e-5 ? c.rgb/c.a : vec3(0.0), c.a); }
 else fragColor = vec4(c.rgb, 1.0); }"""

OUT_VS = """#version 330
in vec2 in_pos; out vec2 uv; uniform vec2 uEsc;
void main(){ uv = in_pos*0.5 + 0.5; gl_Position = vec4(in_pos*uEsc, 0.0, 1.0); }"""

OUT_FS = """#version 330
uniform sampler2D uTex; in vec2 uv; out vec4 f;
void main(){ vec4 c = texture(uTex, uv); f = vec4(c.rgb, 1.0); }"""

def pin_in(nid, i):
    return nid * 64 + i + 1

def pin_out(nid):
    return nid * 64 + 63

EJEMPLOS = [("Visualizer (start)", "start.sulfur"), ("Meditation (3D particles)", "meditation.sulfur"),
            ("Noise feedback", "noise_feedback.sulfur"), ("Webcam to particles", "webcam_to_particles.sulfur"),
            ("TouchDesigner-style GLSL", "td_style_glsl.sulfur"), ("3D model with lights", "3d_model_with_lights.sulfur")]

FAMILIAS = [("TOP", "Image"), ("CHOP", "Values"), ("3D", "Geometry & scene"), ("DAT", "Data")]

FAM_TIPO = {"TOP": TOP, "CHOP": VAL, "3D": GEO, "DAT": DAT}

ORDEN_CATS = ["Generators", "Filters", "Compositing", "3D", "Code", "Output", "Values", "Data"]

def familia(cls):
    return {TOP: "TOP", VAL: "CHOP", DAT: "DAT"}.get(cls.OUT, "3D")

def col4(c, a=1.0):
    return ImVec4(c[0], c[1], c[2], a)
