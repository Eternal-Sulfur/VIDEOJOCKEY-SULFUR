"""SULFUR - English user interface.

Node ids, parameter keys and menu values stay as they are internally (so saved projects keep
working); everything the user sees is translated here."""

NODES = {
    "top.constante": ("Constant", "constant", "A solid color."),
    "top.rampa": ("Ramp", "ramp", "Linear, radial or circular gradient between two colors."),
    "top.ruido": ("Noise", "noise", "Animated fractal simplex noise."),
    "top.texto": ("Text", "text", "Draws text. Connect a Text DAT to use its contents."),
    "top.video": ("Movie File In", "moviefilein", "Plays a video file in a loop."),
    "top.camara": ("Webcam", "webcam", "Webcam or capture card input."),
    "top.nivel": ("Level", "level", "Brightness, contrast, gamma, saturation, hue, invert and opacity."),
    "top.umbral": ("Threshold", "thresh", "Splits lights from darks. Outputs black & white or a cutout with alpha."),
    "top.key": ("Key (chroma / luma)", "key", "Keys out a color (green screen) or brightness, leaving a clean alpha."),
    "top.comp": ("Composite", "comp", "Layers the Foreground over the Background with blend modes (over, add, multiply...)."),
    "top.transformar": ("Transform", "transform", "Move, scale and rotate the image."),
    "top.espejo": ("Mirror / Kaleidoscope", "mirror", "Mirrors the image or turns it into a kaleidoscope."),
    "top.desenfoque": ("Blur", "blur", "Gaussian blur."),
    "top.bloom": ("Bloom", "bloom", "Glow around bright areas, in floating point (never clips)."),
    "top.rgbdelay": ("RGB Delay", "rgbdelay", "Splits the red and blue channels in time and space."),
    "top.feedback": ("Feedback", "feedback",
                     "Outputs the previous frame of whatever you connect. Use it in a loop: "
                     "Composite(Background=video, Foreground=feedback) -> feedback. Zoom, rotation and decay built in."),
    "top.bordes": ("Edge", "edge", "Detects outlines."),
    "top.desplazar": ("Displace", "displace", "Warps the Source using the red/green channels of the Map."),
    "top.lookup": ("Lookup", "lookup", "Colors the image by its brightness using a connected Ramp or two colors."),
    "top.canales": ("Reorder", "reorder", "Reorders or replaces the RGBA channels."),
    "top.selector": ("Switch", "switch", "Picks one of its inputs by index (can be animated with an expression)."),
    "top.null": ("Null", "null", "Passes the image through unchanged (a reference point)."),
    "top.salida": ("Out", "out", "Whatever reaches this node goes to the projector and to export. 'Screen' picks which output."),
    "top.glsl": ("GLSL", "glsl", "Your own pixel shader. Paste your TouchDesigner GLSL almost unchanged."),
    "val.constante": ("Constant", "constant", "Four fixed values (or expressions)."),
    "val.lfo": ("LFO", "lfo", "Low frequency oscillator: sine, triangle, square, saw or pulse."),
    "val.ruido": ("Noise", "noise", "A smooth random value that changes over time."),
    "val.math": ("Math", "math", "Combines A with B, then rescales: (x + pre) * gain + post, or from one range to another."),
    "val.tiempo": ("Time / BPM", "time", "Seconds, frame and pulse at a tempo (bpm)."),
    "val.contador": ("Count", "count", "Counts every time the input (or the key) goes from 0 to 1."),
    "val.velocidad": ("Speed", "speed", "Accumulates: adds the input (or 'value') per second. Great for smooth spinning."),
    "val.lag": ("Lag", "lag", "Smooths sudden changes, with rise and fall times."),
    "val.limite": ("Limit", "limit", "Clamps, loops or bounces the input between min and max."),
    "val.teclado": ("Keyboard In", "keyboard", "One channel per key (letters, numbers, space, up, down, left, right)."),
    "val.analizar": ("Analyze", "analyze", "Average brightness and color of an image (so video can drive parameters)."),
    "dat.texto": ("Text DAT", "textdat", "Free text: for the Text node, GLSL shaders or notes."),
    "dat.tabla": ("Table DAT", "table", "Comma separated table. In expressions: op('table1')[row, col]."),
    "geo.geometria": ("Geometry", "geo", "A 3D mesh: primitives, a test human figure or your file (.obj .glb .stl .ply)."),
    "geo.camara": ("Camera", "cam", "Orbit camera around a target. 'Spin' makes it circle on its own."),
    "geo.luz": ("Light", "light", "Directional light (like the sun) or point light (like a bulb)."),
    "top.render": ("Render", "render", "Draws geometry and particles with a camera and lights. Uses defaults if none are connected."),
    "geo.particulas": ("Particles", "particles",
                       "Turns a Geometry (or a video/image) into GPU particles. They stick to the surface and can "
                       "break away with noise and wind. Connect it to a Render."),
    "top.visualizador": ("Visualizer (WMP style)", "visualizer",
                         "Psychedelic visuals that change on their own, built with the same technique as MilkDrop "
                         "(Winamp / Windows Media Player): warped feedback, waves, shapes, video echo and color cycling. "
                         "Different every time you open it. Connect a value to 'Pulse' to make it beat."),
}

CATS = {"Generar": "Generators", "Filtros": "Filters", "Combinar": "Compositing", "3D": "3D", "Código": "Code",
        "Salida": "Output", "Valores": "Values", "Datos": "Data"}

PAGES = {"Principal": "Main", "Desprender": "Break away", "Dibujo": "Draw", "Emisión": "Emit", "Fuerzas": "Forces",
         "Material": "Material", "Rango": "Range", "Transformar": "Transform", "Uniforms": "Uniforms"}

INPUTS = {"Cámara": "Camera", "Código DAT": "Code DAT", "Disparo": "Trigger", "Entrada": "Input", "Entrada 0": "Input 0",
          "Entrada 1": "Input 1", "Entrada 2": "Input 2", "Fondo": "Background", "Frente": "Foreground",
          "Fuente": "Source", "Fuente (cuadro anterior)": "Source (previous frame)", "Geometría": "Geometry",
          "Imagen": "Image", "Luz 1": "Light 1", "Luz 2": "Light 2", "Mapa": "Map", "Objeto 1": "Object 1",
          "Objeto 2": "Object 2", "Objeto 3": "Object 3", "Objeto 4": "Object 4", "Pulso": "Pulse", "Rampa": "Ramp",
          "Texto DAT": "Text DAT"}

LABELS = {
    "A (mín, máx)": "To (min, max)", "Ajuste": "Fit", "Alfa ←": "Alpha <-", "Alinear": "Align", "Amplitud": "Amplitude",
    "Ancho de pulso": "Pulse width", "Antialias (MSAA x4)": "Antialias (MSAA x4)", "Archivo": "File",
    "Archivo 3D": "3D file", "Arrastre": "Drag", "Azimut (°)": "Azimuth (deg)", "Azul ←": "Blue <-", "BPM": "BPM",
    "BPM del pulso interno": "Internal pulse BPM", "Bajada (s)": "Fall (s)", "Bipolar (-1..1)": "Bipolar (-1..1)",
    "Borde": "Extend", "Brillo": "Brightness", "Bucle": "Loop", "Cambiar cada (s)": "Change every (s)",
    "Campo de visión (°)": "Field of view (deg)", "Canal": "Channel", "Canales": "Channels", "Cantidad": "Amount",
    "Cantidad de pulso": "Pulse amount", "Centrar y ajustar tamaño": "Center and fit size", "Centro": "Center",
    "Color": "Color", "Color A": "Color A", "Color B": "Color B", "Color a quitar": "Key color",
    "Color al desprenderse": "Color when free", "Color claro": "Light color", "Color de la imagen": "Color from image",
    "Color oscuro": "Dark color", "Contenido": "Contents", "Contraste": "Contrast", "Código": "Code",
    "De (mín, máx)": "From (min, max)", "Decaimiento": "Decay", "Desplazar": "Offset",
    "Desplazar azul (px)": "Blue offset (px)", "Desplazar rojo (px)": "Red offset (px)",
    "Desprender (0-1)": "Break away (0-1)", "Desvanecer al morir": "Fade out at death", "Dibujo": "Draw as",
    "Difusión": "Spread", "Dirección": "Direction", "Dispositivo": "Device", "Distancia": "Distance",
    "Dureza del brillo": "Shininess", "Eje de la zona": "Zone axis", "Elevación (°)": "Elevation (deg)",
    "Emisivo (brillo propio)": "Emissive (self glow)", "En color": "Color", "Escala": "Scale",
    "Escala del ruido": "Noise scale", "Especular": "Specular", "Espejo": "Mirror", "Estilo": "Style", "Fase": "Phase",
    "Filas (CSV)": "Rows (CSV)", "Fondo": "Background", "Forma": "Waveform", "Frecuencia": "Frequency",
    "Frecuencia (Hz)": "Frequency (Hz)", "Fuente": "Source", "Fuente (.ttf)": "Font (.ttf)", "Fuerza": "Strength",
    "Fuerza de retorno": "Return force", "Gamma": "Gamma", "Girar (°/s)": "Spin (deg/s)", "Gravedad": "Gravity",
    "Grosor": "Width", "Inicio (s)": "Start (s)", "Intensidad": "Intensity", "Interlineado": "Line spacing",
    "Invertir": "Invert", "Invertir lado": "Flip side", "Invertir zona": "Invert zone",
    "Largo de hebra (cuadros)": "Strand length (frames)", "Luz ambiente": "Ambient light", "Límite": "Limit",
    "Mapa centrado en 0.5": "Map centered at 0.5", "Mapear rango": "Remap range", "Mezcla": "Mix",
    "Mezcla (modo mezcla)": "Mix (mix mode)", "Mirar a": "Look at", "Modo": "Mode", "Multiplicar": "Gain",
    "Máximo": "Max", "Mínimo": "Min", "Nivel blanco": "White level", "Nivel negro": "Black level",
    "Nombre 1": "Name 1", "Nombre 2": "Name 2", "Nombre 3": "Name 3", "Nombre 4": "Name 4", "Octavas": "Octaves",
    "Ocultar oscuros (imagen)": "Hide darks (image)", "Offset": "Offset", "Opacidad": "Opacity",
    "Opacidad de la cola": "Tail opacity", "Opacidad frente": "Foreground opacity", "Operación": "Operation",
    "Pantalla": "Screen", "Paso": "Step", "Pausa": "Pause", "Pivote": "Pivot", "Plano cercano": "Near plane",
    "Plano lejano": "Far plane", "Posición": "Position", "Posición (puntual)": "Position (point)",
    "Quedarse en este": "Stay on this one", "Quitar reflejo": "Despill", "Radio (px)": "Radius (px)",
    "Recortar al rango": "Clamp to range", "Reiniciar": "Reset", "Relieve por brillo (imagen)": "Depth from brightness (image)",
    "Repetir": "Repeat", "Resolución": "Resolution", "Resolución interna": "Internal resolution",
    "Retraso (cuadros)": "Delay (frames)", "Rojo ←": "Red <-", "Rotar": "Rotate", "Rotar (°)": "Rotate (deg)",
    "Rotar (°/cuadro)": "Rotate (deg/frame)", "Rugosidad": "Roughness", "Salida": "Output", "Saturación": "Saturation",
    "Segmentos": "Segments", "Semilla": "Seed", "Semilla (0 = distinta cada vez)": "Seed (0 = new every time)",
    "Siguiente visual": "Next visual", "Sobre original": "Over original", "Suavidad": "Softness",
    "Suavidad de zona": "Zone softness", "Subida (s)": "Rise (s)", "Sumar antes": "Pre add", "Sumar después": "Post add",
    "Tamaño": "Size", "Tamaño de punto": "Point size", "Tamaño del plano (imagen)": "Plane size (image)",
    "Tecla de disparo": "Trigger key", "Teclas": "Keys", "Texto": "Text", "Tiempos por compás": "Beats per bar",
    "Tinte": "Tint", "Tipo": "Type", "Tolerancia": "Tolerance", "Tono": "Hue", "Transición (s)": "Transition (s)",
    "Trasladar": "Translate", "Turbulencia": "Turbulence", "Umbral": "Threshold", "Valor 1": "Value 1",
    "Valor 2": "Value 2", "Valor 3": "Value 3", "Valor 4": "Value 4", "Valor/seg (sin entrada)": "Value/sec (no input)",
    "Velocidad": "Speed", "Velocidad del ruido": "Noise speed", "Ver solo el bloom": "Bloom only", "Verde ←": "Green <-",
    "Vibración pegadas": "Jitter (attached)", "Vida (s)": "Life (s)", "Viento": "Wind",
    "Zona desde (0 abajo, 1 arriba)": "Zone from (0 bottom, 1 top)", "Zoom": "Zoom", "Ángulo": "Angle", "Índice": "Index",
}

OPTIONS = {
    "aclarar": "lighten", "aditiva": "additive", "al azar": "random", "alambre": "wireframe", "alfa": "alpha",
    "alternar": "toggle", "ambas": "both", "ambiente": "ambience", "archivo": "file", "azul": "blue",
    "blanco y negro": "black & white", "bucle": "loop", "caja": "box", "caleidoscopio": "kaleidoscope", "centro": "center",
    "cilindro": "cylinder", "circular": "circular", "completa": "full", "croma": "chroma", "cuadrada": "square",
    "cuatro": "four", "derecha": "right", "detener": "stop", "diferencia": "difference", "direccional": "directional",
    "dividir": "divide", "encajar": "fit inside", "esfera": "sphere", "espejo": "mirror", "estirar": "stretch",
    "explosión": "explosion", "fuego": "fire", "geometría": "geometry", "hebras": "strands", "horizontal": "horizontal",
    "hélice ADN": "DNA helix", "imagen": "image", "izquierda": "left", "lineal": "linear", "llenar": "fill",
    "luma": "luma", "líquido": "liquid", "maniquí de pie": "mannequin standing", "maniquí meditando": "mannequin meditating",
    "mantener": "hold", "media": "half", "mezcla": "mix", "multiplicar": "multiply", "máscara alfa": "alpha mask",
    "máximo": "maximum", "mínimo": "minimum", "normal": "normal", "oculto": "hidden", "orgánico": "organic",
    "oscurecer": "darken", "pantalla": "screen", "plano": "plane", "plasma": "plasma", "potencia": "power",
    "pulso": "pulse", "puntos": "points", "puntual": "point", "radial": "radial", "recortar": "clamp",
    "recorte": "cutout", "remolino": "swirl", "repetir": "repeat", "resta": "subtract", "rojo": "red", "seno": "sine",
    "sierra": "saw", "sin límite": "no limit", "sobre": "over", "solo A": "A only", "suma": "add", "superponer": "overlay",
    "sólido": "solid", "tinta": "ink", "toro": "torus", "transparente": "transparent", "triángulo": "triangle",
    "túnel": "tunnel", "verde": "green", "vertical": "vertical", "zigzag": "zigzag", "toro ": "torus",
}

CHANNELS = {"segundos": "seconds", "cuadro": "frame", "pulso": "pulse", "compas": "bar", "cuenta": "count",
            "ruido": "noise", "alfa": "alpha", "cantidad": "count", "cambios": "changes"}


def opt(v):
    return OPTIONS.get(v, v)


def chan(v):
    return CHANNELS.get(v, v)


def aplicar():
    """Translates every registered node class (labels, help, categories, inputs, parameters)."""
    from .engine.core import REGISTRY
    for t, cls in REGISTRY.items():
        if getattr(cls, "_en", False):
            continue
        if t in NODES:
            cls.LABEL, cls.BASE, cls.HELP = NODES[t]
        cls.CAT = CATS.get(cls.CAT, cls.CAT)
        cls.INPUTS = [(INPUTS.get(l, l), tp) for l, tp in cls.INPUTS]
        for p in cls.PARAMS:
            p.label = LABELS.get(p.label, p.label)
            p.page = PAGES.get(p.page, p.page)
        cls._en = True
