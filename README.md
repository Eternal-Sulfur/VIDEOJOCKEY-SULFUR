# SULFUR 0.1 — Phase 1

Open source node-based software for live visuals (MIT license). It takes the best of TouchDesigner (nodes, GLSL, expressions) and aims for the practical side of Resolume (direct projector output, lossless export).

## Setup (once)

1. You need **Python 3.12** (python.org, tick "Add python.exe to PATH").
2. Double-click **INSTALL.bat**. It creates its own `.venv` environment and does not touch your Python.
3. Open **SULFUR.bat**. It starts with the **Visualizer**: psychedelic visuals that change on their own every few seconds and are different every time you open it. It uses the same technique as MilkDrop (the engine behind the classic Winamp and Windows Media Player visualizers): warped feedback, waves, shapes, video echo and color cycling. If your graphics card is slow, set *Internal resolution = half* on the node. The other examples are in File → Examples.

## How to use it

| Action | How |
|---|---|
| Look | Phosphor theme: black and green like a CRT monitor. Scanlines can be turned off in **View → CRT scanlines** (they only affect the interface, never the output) |
| Side library | The little **>** arrow on the left opens it, **<** closes it (blob tracking and more effects will live there) |
| Node box (like TD's OP Create) | **Tab** or right-click the background. Families on top (TOP, CHOP, 3D, DAT), columns by category; type to search, Enter creates the first match |
| Move nodes and the view | **Left-drag** (on a node moves it; on the background pans). Mouse wheel = zoom |
| Wire nodes | **Right-click a connector**, then click the target: another connector or a node body (goes into its first free input). Clicking the background opens the node box and the new node comes connected |
| Wire by dragging | Left-drag from a connector and drop on another connector or on a node |
| Move a wire | Right-click a connected input: picks the wire up so you can take it elsewhere |
| Select several | **Right-drag** draws a selection box |
| Delete | **Delete** or **Backspace** |
| Cancel | **Esc** (cancels the wire or clears the selection) |
| Undo / redo | **Ctrl+Z** / **Ctrl+Y** (or Ctrl+Shift+Z) |
| Select all | **Ctrl+A** |
| Copy / cut / paste / duplicate | **Ctrl+C**, **Ctrl+X**, **Ctrl+V** (pastes at the mouse), **Ctrl+D** |
| See a node big | Select it, or **double-click** to pin it to the viewer |
| Frame | **F** (selection) or **H** (everything) |
| Play / pause | **Ctrl+Space** |
| Projector | **Output** menu (F11 opens and closes) |
| Export | **Export** menu: MP4 H.264/H.265, NVENC, ProRes 422/4444, HAP or PNG, up to 4K |
| Save / open / new | **Ctrl+S** / **Ctrl+O** / **Ctrl+N**. Autosaves every 2 minutes (File → Recover autosave) |

### Expressions and links (like TD)

Right-click any parameter:

- **Link to a value**: pick an LFO, Noise, Math, Keyboard In... and the parameter is animated.
- **Write expression**: short Python, e.g. `op('lfo1')[0]*2`, `sin(t)*45`, `key('a')`, `op('table1')['speed', 1]`, `fit(op('analyze1')['luma'], 0, 1, 0.5, 3)`.

Available: `t` (seconds), `frame`, `op()`, `sin`, `cos`, `pi`, `noise(x)`, `clamp`, `lerp`, `fit`, `key('k')`.

### TouchDesigner-style GLSL

The **GLSL** node accepts your TD shaders almost unchanged: `vUV`, `sTD2DInputs[]`, `uTD2DInfos[]`, `uTDOutputInfo`, `TDOutputSwizzle`, `TDSimplexNoise`, `TDPerlinNoise`, `TDHSVToRGB` and `TDRGBToHSV` are built in. `uTime` is filled automatically. On the **Uniforms** page you set u1–u4, which can also be animated with expressions. The code can come from a **Text DAT** on the fourth input.

### Particles from 3D or video

`Geometry → Particles → Render`. Connect any mesh (.obj .glb .gltf .stl .ply) or an image/video on the **Image** input (with Source = image) and it becomes GPU particles.

- **Break away** frees the particles from a zone (0 bottom, 1 top).
- **Strands** draws curved trails.
- **Ink** paints them dark over a light background.

FBX files are not read yet: export them to GLB from Blender.

## Nodes in this phase

- **Generators:** Visualizer (WMP style), Constant, Ramp, Noise, Text, Movie File In, Webcam.
- **Filters:** Level, Threshold, Key (chroma/luma), Transform, Mirror/Kaleidoscope, Blur, Bloom, RGB Delay, Edge, Displace, Lookup, Reorder.
- **Compositing:** Composite (10 modes), Feedback (with zoom, rotation and decay), Switch.
- **3D:** Geometry (primitives, DNA helix, mannequin, files), Camera, Light, Render (MSAA), Particles.
- **Values:** Constant, LFO, Noise, Math, Time/BPM, Count, Speed, Lag, Limit, Keyboard In, Analyze.
- **Data:** Text DAT, Table DAT.
- **Code:** GLSL.
- **Output:** Null, Out (with a screen number).

Everything is processed in 16-bit floating point, so bloom and feedback never clip. There is no resolution limit.

## Code layout

```
sulfur/engine/core.py   graph, parameters, expressions, save/open
sulfur/engine/gpu.py    OpenGL helpers and the TD-compatible GLSL header
sulfur/nodes/<family>/  one file per node: tops/ (images), values/, dats/, scene3d/
sulfur/app.py           main window and loop
sulfur/ui/*.py          interface by area: editor, node box, parameters, menus, projector, export...
demos/                  example projects
herramientas/           example builder and render fingerprint (huella.py)
```

To make a new node, add one file under `sulfur/nodes/<family>/`: subclass `ShaderTOP`, write its `SRC` in TD-style GLSL and declare its `PARAMS`. It shows up in the library automatically (see CLAUDE.md for a template).

## Error log

`%APPDATA%\SULFUR\sulfur.log`
