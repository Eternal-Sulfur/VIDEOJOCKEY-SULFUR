# CLAUDE.md — SULFUR project notes (read this first)

SULFUR is an open source (MIT), node-based live-visuals app for VJs: a lighter mix of TouchDesigner
(nodes, TD-compatible GLSL, Python expressions) and Resolume (projector output, lossless export).
Owner: Eternal-Sulfur, a Colombian VJ who speaks **Spanish**: talk to him in Spanish. The **app's
interface must stay in English**.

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

**Phase 2: effects library and show mode**
- Ready-made effects with knobs: analog glitch, VHS, strobe synced to BPM, film grain, chromatic
  aberration, lens distortion, pixelate/posterize, Rutt-Etra scanlines.
- "Show" view (Resolume-like): layers with opacity and blend mode, clip grid per layer (videos,
  generators or saved node networks), transitions, per-layer and master effects.
- Live control: MIDI learn on any parameter, OSC in, assignable keyboard shortcuts.
- **Audio node:** device in and file in, with bass/mid/treble, beat, envelope and BPM detection.
  Wire it into the Visualizer (replace `AudioFalso`; feed a real waveform texture).

**Phase 3: tracking and heavy effects** (these go in the left arrow panel)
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
sulfur/engine/core.py    Node, P (param spec), Graph (cook, expressions, snapshot/apply_snapshot, save/load)
sulfur/engine/gpu.py     GPU helpers, TD-compatible GLSL header, quad, run(), matrices
sulfur/nodes/tops.py     2D nodes (TOPBase, ShaderTOP: write SRC in TD-style GLSL + PARAMS)
sulfur/nodes/values.py   value (CHOP-like) and DAT nodes
sulfur/nodes/scene3d.py  Geometry, Camera, Light, Render, Particles
sulfur/nodes/visualizador.py  MilkDrop-style Visualizer
sulfur/i18n.py           ALL user-visible text (English) for nodes, params, options, categories
sulfur/app.py            UI, node editor, Tab dialog, undo, projector window, export
```

- **Internal ids are Spanish, UI is English.** Node `TYPE`s (`top.ruido`), parameter keys and menu
  option *values* stay Spanish so saved projects keep loading. Every new node, parameter label,
  page, category, input label or menu option needs an English entry in `sulfur/i18n.py`
  (`NODES`, `LABELS`, `PAGES`, `CATS`, `INPUTS`, `OPTIONS`). Channel names are English directly
  in code (`seconds`, `count`…).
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
- PyOpenGL error checking is disabled on purpose (`OpenGL.ERROR_CHECKING = False`).
- Textures are float16 RGBA and premultiplied alpha. GL row 0 is the bottom, so the UI shows
  images with uv (0,1)-(1,0).
- Undo snapshots are taken automatically when no widget is active and no mouse button is down
  (`App.registrar_historial`). Anything stored in `node.vals`, `exprs`, `inputs` or `pos` is
  undoable.
