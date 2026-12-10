# CLAUDE.md — SULFUR project notes (read this first)

SULFUR is an open source (MIT), node-based live-visuals app for VJs: a lighter mix of TouchDesigner
(nodes, TD-compatible GLSL, Python expressions) and Resolume (projector output, lossless export).
Team: **Andrés** and **Fabián**, Colombian VJs who speak **Spanish**: talk to them in Spanish. Each one
works with his own Claude. The **app's interface must stay in English**. The repo belongs to the shared
Eternal-Sulfur account; each person commits with his own git name.

## Working rules (two people, two Claudes)

**Zones.** Each person owns a part of the roadmap, so the two rarely touch the same files:

| Zone | Owner | Files |
|---|---|---|
| Phase 2: show mode, MIDI/OSC, Audio node, ready-made effects | Fabián | `sulfur/nodes/tops/visualizador.py` (the Audio node replaces `AudioFalso`), the future show-mode UI module, new effect nodes |
| Phase 3: blob tracking, MediaPipe, Pixel Sort, Datamosh (left arrow panel) | Andrés | new tracking/glitch node files, the left library panel |
| Shared | both | `sulfur/engine/*`, the base UI (`sulfur/app.py`, `sulfur/ui/*`), every `_base.py`, `CLAUDE.md`, `requirements.txt` |

**Before you start a session:** `git fetch` and `git pull` on your branch; check open issues and PRs.

**Claiming work (GitHub is the coordination channel):**
- One issue per task, labeled `fase-2` or `fase-3`, assigned to whoever takes it.
- One branch per task. Open a **draft PR** as soon as the branch has its first commit, so the other
  side can see which files you are touching. Nothing goes straight to `main` (it is protected).
- Before touching a **shared** file, comment on an issue labeled `toca-compartido` saying which file and
  why. If the other person has an open PR touching it, coordinate first.
- Use `gh api repos/Eternal-Sulfur/VIDEOJOCKEY-SULFUR/...` (REST). Fabián's environment cannot use the
  GraphQL API, so avoid `gh pr list`/`gh issue list` style commands in shared scripts.

**Refactors:** prove they change nothing with `herramientas/huella.py` (see "Running and testing").

**Coordination server** (`coordinacion/`, MCP server `sulfur-coordinacion` in `.mcp.json`). It runs on
top of the GitHub rules above, it does not replace them. When it is connected:
- Before editing a file, call `reclamar_archivos` with the exact files and a short reason. Claim files,
  not shared folders. When the PR is merged or the work is dropped, call `liberar_archivos`.
- After a change that can affect the other person (a signature, a moved file, a shared file, a merged
  PR), call `publicar_cambio`. Send ideas for the other person with `proponer_funcion`.
- News from the team arrives in your context through hooks; `leer_novedades` shows it on demand.
- If a hook blocks an edit because someone else claimed the file, **do not work around it** (no shell
  `sed`/`echo >` into that file, no copy-and-rename). Tell the user who has it and why, and coordinate.
- Setup and hosting: `coordinacion/LEEME.md`. Tests: `python coordinacion/prueba.py`.

## Where we are

**Phase 0: done.** We analyzed the owner's 330 `.toe` files (179 unique projects, about 21k nodes),
expanded with `toeexpand`. Findings that drive the roadmap:
- Core usage is 2D video compositing: Movie File In 158/179 projects, Level 166, Composite 154,
  RGB Key 141, Feedback 130, Threshold 121.
- Glitch/VHS/datamosh/pixel-sort is his signature style.
- He records a lot (Movie File Out 129) and streams little (Spout 29, NDI 4).
- Live control is mostly keyboard (60 projects); MIDI only 11.
- His 3 biggest projects are MediaPipe hand tracking (1,500–1,800 nodes each), and Blob Track is in 25.
- Formats are often portrait (1080x1920 in 94 projects). Non-Commercial TD capped him at 1280.
- He has 215 GLSL TOP shaders and 524 Python DATs of his own.

**Phase 1: done (v0.1, not yet tested on a real Windows GPU, see "First thing to do").**
- Engine: graph with per-frame cooking and cycle-safe feedback, float16 pipeline, Python
  expressions on any parameter (`op('lfo1')[0]`, `t`, `key('a')`…), JSON `.sulfur` projects,
  autosave every 2 min, snapshot-based undo/redo.
- UI (Dear ImGui + imgui-node-editor):
  - TD-style Tab "OP create" box: families TOP/CHOP/3D/DAT, columns by category, search, Enter.
  - Mouse: left-drag moves nodes and pans; right-click a connector starts a wire, then click the
    target (pin, node body, or background to open the node box and auto-connect); right-click a
    connected input picks the wire up; right-drag box-selects.
  - Keys: Del/Backspace, Esc, Ctrl+Z/Y, Ctrl+A/C/X/V/D, F/H frame.
  - Look: green phosphor CRT theme, monospace font, optional scanlines (View menu).
  - Collapsible left "library" arrow panel. This is where Phase 3 effects (blob tracking…) will go.
- Output and export:
  - Projector window: borderless fullscreen per monitor, shared GL context.
  - Offline frame-exact export through ffmpeg (imageio-ffmpeg): H.264, NVENC, H.265,
    ProRes 422/4444, HAP, PNG; any resolution incl. 4K/portrait.
- 43 nodes:
  - Generators: Visualizer, Constant, Ramp, Noise, Text, Movie File In, Webcam.
  - Filters: Level, Threshold, Key, Transform, Mirror/Kaleido, Blur, Bloom, RGB Delay, Edge,
    Displace, Lookup, Reorder.
  - Compositing: Composite (10 modes), Feedback (zoom/rot/decay built in), Switch.
  - 3D: Geometry (primitives, DNA helix, mannequin, .obj/.glb/.gltf/.stl/.ply via trimesh),
    Camera, Light, Render (MSAA), Particles (GPU ping-pong sim from a mesh or an image/video:
    curl noise, "break away" zone, curved strand trails from a position-history atlas,
    additive/ink/normal blending).
  - Values (CHOP-like): Constant, LFO, Noise, Math, Time/BPM, Count, Speed, Lag, Limit,
    Keyboard In, Analyze.
  - Data: Text DAT, Table DAT.
  - Code: GLSL (TD header: vUV, sTD2DInputs, uTD2DInfos, uTDOutputInfo, TDOutputSwizzle,
    TDSimplexNoise…; uTime auto; u1–u4 uniforms; code can come from a Text DAT).
  - Output: Null, Out (screen number).
- The startup project (`demos/start.sulfur`) is the **Visualizer**: a MilkDrop-2-style pipeline
  ported from Butterchurn (MIT).
  - Pipeline: per-pixel warp, then waves and shapes, then blur1/2/3, then the composite pass
    (echo, hue_shader, solarize/invert, emboss, hue cycling, kaleido).
  - 10 recipe styles; spatial blend-pattern transitions.
  - Random every launch, changes every 15 s.
  - Driven by a fake-audio beat (`AudioFalso`) until a real Audio node exists; its "Pulse"
    input accepts a value.

## What's left (roadmap)

**First thing to do:** run `INSTALL.bat` and then `SULFUR.bat` on the owner's real Windows PC and
fix whatever breaks. It was only tested headless on Linux (EGL/llvmpipe and Xvfb).
- Check imgui-bundle 1.93.101 wheels for Python 3.12.
- Check the native file dialogs (`portable_file_dialogs`).
- Check webcam (`cv2.CAP_DSHOW`), projector window and DPI scaling.
- Check Visualizer speed on an Intel iGPU (there is an "Internal resolution: half" option).

**Phase 2: effects library and show mode** (zone: Fabián)
- Ready-made effects with knobs: analog glitch, VHS, strobe synced to BPM, film grain, chromatic
  aberration, lens distortion, pixelate/posterize, Rutt-Etra scanlines.
- "Show" view (Resolume-like): layers with opacity and blend mode, clip grid per layer (videos,
  generators or saved node networks), transitions, per-layer and master effects.
- Live control: MIDI learn on any parameter, OSC in, assignable keyboard shortcuts.
- **Audio node:** device in and file in, with bass/mid/treble, beat, envelope and BPM detection.
  Wire it into the Visualizer (replace `AudioFalso`; feed a real waveform texture).

**Phase 3: tracking and heavy effects** (zone: Andrés; these go in the left arrow panel)
- Blob tracking node: threshold, min size, preview; outputs positions as channels.
- Hands and Body nodes (MediaPipe).
- GPU Pixel Sort and Datamosh nodes.
- More 3D: point clouds, model-to-particles improvements, skinned/animated meshes. FBX is not
  supported yet; the workaround is exporting to GLB from Blender.

**Phase 4: pro outputs.** Multiple projector outputs with corner-pin mapping and edge blending,
venue pixel maps, Spout and NDI in/out, HDR10 export.

**Phase 5: advanced.** POPs-like GPU point operators, Python Script node and plugin system,
templates built from the owner's best projects.

**Optional:** a `.toe` importer that runs `toeexpand`, maps the known operators and parameters to
SULFUR nodes, and leaves placeholder nodes plus a report for the rest.

## Running and testing

```
python -m sulfur [project.sulfur]          # app (needs requirements.txt)
python herramientas/crear_demos.py          # regenerate demos/*.sulfur
```

- **Render fingerprint** (use it to prove a refactor changes nothing):
  `python herramientas/huella.py . before.npz` on the old code, the same on the new code, then
  `python herramientas/huella.py --compare before.npz after.npz`. It cooks every demo and every node
  type headless with fixed seeds and compares all outputs (float16 tolerance). Run both on the same
  machine. `webcam_to_particles` reports a camera error when there is no webcam; that is expected.
- **Headless engine tests** need no window: `moderngl.create_context(standalone=True, backend='egl')`,
  then `Graph(GPU(ctx))`, add/connect nodes, `g.advance(1/30); g.cook_all()`, and read
  `node.output_tex()`.
- **UI tests:**
  - Run under `xvfb-run -s "-screen 0 1600x950x24"`.
  - `App._captura = 'shot.png'` saves the next frame.
  - `App._eventos = [[lambda io: io.add_mouse_pos_event(x, y)], ...]` injects input, one list
    per frame.
  - Env vars `SULFUR_CAPTURA` / `SULFUR_CAPTURA_CUADRO` capture frame N and quit.

## Code map and conventions

```
sulfur/engine/core.py     Node, P (param spec), Graph (cook, expressions, snapshot/apply_snapshot, save/load)
sulfur/engine/gpu.py      GPU helpers, TD-compatible GLSL header, quad, run(), matrices
sulfur/nodes/__init__.py  imports every node module automatically and sorts the node box by ORDER
sulfur/nodes/tops/        2D image nodes, one per file (_base.py: TOPBase, ShaderTOP, copiar, _VideoBase)
sulfur/nodes/tops/visualizador.py  MilkDrop-style Visualizer (Fabián's zone)
sulfur/nodes/values/      value (CHOP-like) nodes (_base.py: ValBase)
sulfur/nodes/dats/        data nodes (_base.py: DatBase)
sulfur/nodes/scene3d/     Geometry, Camera, Light, Render, Particles (_base.py: mesh builders)
sulfur/app.py             App: window, main loop, theme. All UI state lives here (App.__init__)
sulfur/ui/comun.py        shared UI constants: formats, resolutions, keys, small shaders, paths
sulfur/ui/proyecto.py     new / open / save / autosave
sulfur/ui/historial.py    undo / redo
sulfur/ui/proyector.py    projector window
sulfur/ui/menus.py        menu bar, global shortcuts, status bar, messages
sulfur/ui/caja_nodos.py   Tab "OP create" box and palette
sulfur/ui/editor.py       node canvas: nodes, pins, wires, selection, copy/paste, context menus
sulfur/ui/parametros.py   right panel: viewer and parameter widgets
sulfur/ui/exportar.py     ffmpeg export (Exportacion + export window)
coordinacion/             team coordination server (MCP + REST for hooks) and its Claude Code hooks
```

**Adding a node = adding one file.** Create `sulfur/nodes/<family>/<name>.py` with an `@register`
class; nothing else needs editing. Template:

```python
from ...engine.core import P, TOP, register
from ._base import ShaderTOP


@register
class Pixelado(ShaderTOP):
    TYPE, LABEL, CAT = "top.pixelado", "Pixelate", "Filters"   # TYPE: internal id, never change it
    BASE = "pixelate"            # default node name (pixelate1, pixelate2...)
    ORDER = 175                  # position in the node box (lower first; omit it to go last)
    HELP = "Big square pixels."
    INPUTS = [("Input", TOP)]
    PARAMS = [P("tamano", "float", 16.0, "Size", 1, 200),
              P("modo", "menu", "cuadrado", "Mode", options=["cuadrado", "circulo"],
                option_labels=["square", "circle"])]
    SRC = """uniform float uTam; out vec4 fragColor; ..."""

    def uniforms(self):
        return {"uTam": self.p("tamano")}
```

- **Internal ids are Spanish, UI is English, both live in the node file.** `TYPE`, parameter keys and
  menu option *values* (`options=`) stay Spanish so saved projects keep loading. What the user sees is
  English, written directly in the node: `LABEL`, `HELP`, `CAT`, input labels, the `P` label and
  `page`, and `option_labels=` (same order as `options`; omit it if the values are already fine to
  show). There is no i18n.py any more. Channel names are English directly in code (`seconds`,
  `count`…).
- Categories (`CAT`) in use: Generators, Filters, Compositing, 3D, Code, Output, Values, Data.
- Code used by several nodes of a family goes in that family's `_base.py` (shared file: announce it).
  Code used by one node stays in that node's file.
- Don't name a node file after a standard module (that is why the Math node is `values/math_op.py`).
- **PyInstaller:** node discovery uses `pkgutil`, which cannot see modules inside a frozen `.exe`.
  Package with `--collect-submodules sulfur.nodes`.
- **UI mixins:** each `sulfur/ui/*.py` module is a mixin class with methods of `App`; they all share
  the same `self`. New UI areas (e.g. the show mode) go in a new module added to `App`'s bases.
  Create new state in `App.__init__`, not inside a mixin, so it is easy to find.
- `OpenGL.ERROR_CHECKING = False` is set in `sulfur/app.py` and `sulfur/ui/__init__.py`, before
  `OpenGL.GL` is imported anywhere.
- Call `self.gpu.idle()` before releasing any framebuffer/texture. moderngl re-binds the last-used
  FBO after creating a new one, and a deleted one triggers GL_INVALID_OPERATION.
- When setting GLSL float-array uniforms, slice to `prog[name].array_length`, because the compiler
  trims unused tail elements.
- imgui-node-editor: detect menus inside `ed.begin/end`, but draw popups **outside** the canvas
  (see `disparadores_menus` / `ventanas_editor`). Hover checks after `ed.end()` need
  `HoveredFlags_.allow_when_blocked_by_active_item`.
- Editor buttons are configured in `App.__init__` (`navigate_button_index=0`,
  `select_button_index=1`, `context_menu_button_index=1`). Don't change them without asking the
  owner; he chose this TD-like scheme.
- Textures are float16 RGBA and premultiplied alpha. GL row 0 is the bottom, so the UI shows
  images with uv (0,1)-(1,0).
- Undo snapshots are taken automatically when no widget is active and no mouse button is down
  (`App.registrar_historial`). Anything stored in `node.vals`, `exprs`, `inputs` or `pos` is
  undoable.
