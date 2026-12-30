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

**Before you start a session:** `git fetch`; check open issues and PRs. A new task starts from the latest `main`
(`git switch main && git pull && git switch -c <name>/<task>`), not from an old branch: `main` holds everything up to the Glitch and
RGB Corrupt effects. Merge `main` into your branch before asking to merge it, and merge soon: long stacks of drafts are how `main` got weeks behind.

**Claiming work (GitHub is the coordination channel):**
- One issue per task, labeled `fase-2` or `fase-3`, assigned to whoever takes it.
- One branch per task. Open a **draft PR** as soon as the branch has its first commit, so the other
  side can see which files you are touching. Nothing goes straight to `main`: always a PR with the check in green (an agreement,
  GitHub does not enforce it yet).
- Before touching a **shared** file, comment on an issue labeled `toca-compartido` saying which file and
  why. If the other person has an open PR touching it, coordinate first.
- Use `gh api repos/Eternal-Sulfur/VIDEOJOCKEY-SULFUR/...` (REST). Fabián's environment cannot use the
  GraphQL API, so avoid `gh pr list`/`gh issue list` style commands in shared scripts.

**Never break the other one, or a saved project.** `python herramientas/revisar.py` before every PR (GitHub runs it too, `.github/workflows/revisar.yml`):
every node file loads, draws alone and wired, survives save / open / remove; every demo opens; and `herramientas/contrato.json` (the list of node
types, parameters and menu options that saved projects use) lost nothing.
- Adding nodes, parameters or options is always safe: run it with `--anotar` and commit `contrato.json`. If two branches change that file, merge
  `main`, take either side and run `--anotar` again (it adds what is missing from the code).
- Never rename or remove a `TYPE`, a parameter key or a menu value. To retire one, migrate it in the node's `on_load()` (see `tops/video.py`,
  `tops/rampa.py`), take it out of `contrato.json` by hand and say so in the PR.
- New parameters need a default that keeps old projects looking the same.
- A node file that fails to load no longer stops SULFUR (`nodes.FALLOS`; the app names it in the status bar), and a project with nodes this
  SULFUR doesn't have opens without them (`graph.faltan`) and forgets its path, so saving can't overwrite the original.

**Refactors:** prove they change nothing with `herramientas/huella.py` (see "Running and testing").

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
  - Mouse (TD-like, the owner's choice): left-drag on a node moves it; left-drag on the background
    pans (middle button pans anywhere). Wires come out with the LEFT button: drag from a connector and
    drop on a pin, a node body or the background (opens the node box and auto-connects), or click a
    connector and then click the target. Left-click a connected input picks its wire up. Right-click or
    Esc cancels a pending wire. Right-drag box-selects; right-click on the background opens the node box.
    Dropping a wire ON another wire replaces it, like TD (`editor.soltar_sobre_cable`): from an output, the
    new source takes that input (in a MULTI slot it keeps the wire's place); from an input, that input gets
    the wire's source. imgui-node-editor reports nothing while a dragged wire is over a link and hides link
    hovering during the drag, so the drop is remembered (`_cable_desde` -> `_soltar_pend`) and resolved on
    the next frames, when `ed.get_hovered_link()` works again.
  - Keys: Space play/pause, Del/Backspace, Esc, Ctrl+Z/Y, Ctrl+A/C/X/V/D, F/H frame.
  - Nodes are TD-style tiles with a cyber look (`editor.dibujar_nodo`): a chamfered dark plate with a
    neon outline in the family color (`COLOR_NODO`, SULFUR's own set, not TD's: TOP phosphor green,
    values amber, DAT ice white, 3D hologram cyan, camera teal, particles ember, light sulfur yellow), the node's live view inside (`vista_nodo`: image letterboxed with res/ms, channel bars for
    values, text for DATs), HUD corners and scanlines, a left strip of small icons (`iconos_nodo`: ? help,
    fx = Send to Master FX, ! error), input/output tabs that straddle the left/right edges (`dibujar_pin`;
    a MULTI input is a tall slot with one tab per wire plus an empty one) and the name bar under the tile.
    Wires take the source family's color. The editor's own node background/border are transparent
    (`App._estilo_editor`); only its selection frame is used (white-hot, readable over every family color).
  - Each image (TOP) node has a round Display flag at the right of its name bar, like TD's: it pins
    that node to the main viewer (`App.viewer_lock`) until clicked again (double-click also pins).
  - Drag files onto the window (`editor.soltar_archivos`): a `.sulfur` ADDS its nodes, already wired,
    where it is dropped (also File > Import network); a video/image creates a Movie File In, or loads into
    the Movie File In under the mouse. Imported nodes keep their names when free.
  - Look: green phosphor CRT theme, monospace font, optional scanlines (View menu).
  - Collapsible left "library" arrow panel. This is where Phase 3 effects (blob tracking…) will go.
- Output and export:
  - Projector window: borderless fullscreen per monitor, shared GL context.
  - Offline frame-exact export through ffmpeg (imageio-ffmpeg): H.264, NVENC, H.265,
    ProRes 422/4444, HAP, PNG; any resolution incl. 4K/portrait.
- 62 nodes:
  - Generators: Visualizer, Analog Feedback (an SD composite video feedback loop seeded by a worked noise, see
    conventions; also a Master FX), Constant, Ramp, Noise, Rectangle, Text, Movie File In (video or image), Webcam (with a
    one-click Remove Background toggle),
    Video Bank (up to 8 clips or a folder, all kept open; cuts on the beat / by number keys / by index,
    sequential, random or ping-pong; output stays at the project size).
  - Filters: Level, Threshold, Key, Remove Background (neural, see conventions), Particle Image
    (any image -> 3D particles with neural depth, see conventions), Crop, Tint, Grain, Transform, Mirror/Kaleido, Blur, Bloom, God Rays, RGB Delay,
    Edge, Displace, Blow, Lookup, Reorder (optional 2nd input, like TD), Math (TD Range page + mult/add,
    unclamped). Noise takes an optional input like TD's: its RGB is where each pixel samples the noise;
    it also has Type 2D (about 2x faster, like TD's Perlin 2D), Harmonic Spread (TD's; 6 with Roughness
    0.1 gives hairy, fibrous detail) and "Compute blue". Without any of those it uses the exact old shader
    (`SRC`; the full one is `SRC_ENTRADA`), so old projects render the same.
  - Compositing: Composite (12 modes incl. TD luminance difference and average; ONE input that takes any
    number of wires, like TD: first wire = background, the rest go on top),
    Feedback (zoom/rot/decay built in; "Reset while on" for `key('1')`), Switch (also one multi-wire input;
    the index wraps, so `floor(beat) % 5` cycles 5 clips).
  - 3D: Geometry (primitives, DNA helix, mannequin, .obj/.glb/.gltf/.stl/.ply via trimesh), Model (any 3D file with its
    textures, FBX too; see conventions), Vertex Glitch (a filter for 3D only: drips, slices, blocks, shatter),
    Camera (orbit, or Free (TD): translate/rotate/pivot and horizontal FOV, to copy a .toe camera),
    Light, Render (MSAA), Point Cloud (one point per pixel of a positions TOP, RGB = XYZ: TD's instancing of a
    point sprite from a TOP; 1280x1280 = 1.6M points), Particle Sheet (folding smoke sphere with fire, see below), Dust Entity (living dust: magnetism, inner swirls, explode, a flapping six-winged angel, shapes from a mesh or an image, see below), Particles GPU (TD's particlesGpu Palette COMP as one
    node, `scene3d/particulas_gpu.py`: same forces as its compute shader, see below), Particles (GPU ping-pong sim from a mesh or an image/video:
    curl noise, "break away" zone, curved strand trails from a position-history atlas,
    additive/ink/normal blending).
  - Values (CHOP-like): Constant, LFO, Noise, Math, Time/BPM, Count, Speed, Lag, Limit,
    Keyboard In, Gamepad In (TD Joystick channel names: xaxis…slider1/2, b1..b16), Analyze,
    Audio File In (see below).
  - Data: Text DAT, Table DAT.
  - Code: GLSL (TD header: vUV, sTD2DInputs, uTD2DInfos, uTDOutputInfo, TDOutputSwizzle,
    TDSimplexNoise…; uTime auto; u1–u4 uniforms; code can come from a Text DAT).
  - Output: Null, Out (as many as needed; one is on the screen, see "Which Out" under conventions), Movie File Out (TD's: Render = frame-exact offline export of its
    input at any resolution incl. 4K, through the same `Exportacion` as the Export window
    (`graph.pedido_export` -> `App.revisar_pedidos`); Record = live capture to ffmpeg while on; Perform a take = play live, then
    render the same performance, see Takes under conventions).
    Point Cloud's size follows the resolution (1 px at 1080p = 2 px at 4K) so exports look the same.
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
- **Started: Master FX bar** (Ableton-style device rack at the bottom of the window, View > Master FX bar).
  It is inserted right after one node: screen 1's Out by default, or any Null/Out/TOP chosen in the bar's
  Input menu or with node right-click > "Send to Master FX" (that node shows a yellow "FX" tag). Everything
  that reads that node (Out, projector, Export, Movie File Out, the viewer and thumbnails) gets the processed
  image. First effect: **Modular FM** (`fx.modular`, replaced Glitchcore, which was deleted at the owner's request; an
  old project's glitchcore device is skipped on load): a 3D Rutt/Etra scan processor + video FM, after the owner's
  references (Decaying Sun's TouchDesigner "Frequency Modulation" pieces: thin glowing violet beams over a face seen
  as a relief). Built like vade's v002 Rutt/Etra and its three.js port (readymade-ui/rutt-etra, read on GitHub): a
  grid of scan lines lifted in Z by brightness ("extrude"), seen in perspective and rotated, drawn additively,
  plus bloom. Here every beam is a strip of quads from gl_VertexID (a sample every 2 px, no vertex buffers): each
  sample is lifted in Z by the shape (Shape From = Brightness, default, or Depth: neural nearness + 1.5 x its relief
  against a 28-texel blur, on the person's box when Background = Hide) x Extrude, gets the FM zig-zag
  (phase pushed by the shape; Speed integrated, Sync = BPM) and Current sideways in the picture's plane, is
  projected with the camera (Turn / Tilt / Orbit integrated / Sway / Zoom; zoom 1 fills the frame like Particle
  Image), and widened on screen along its normal with a gaussian profile, added in a float buffer. Brightness ~
  m^1.4 with Black Cut, Auto Level (subject's mean from the modulator's top mipmap), Fill (dark parts of the person
  still get dim beams), energy / screen stretch (min 0.35). Then Trails (max feedback), bloom half -> quarter ->
  eighth (Glow), hue-preserving tone map rolling bright beams into white, Aberration, Raster, Grain. The owner wants it FLAT
  ("not 3D: lines that come and give it shape"), so Extrude/Turn/Tilt/Sway default to 0 and the look comes from Flow
  (the beams travel across the picture, integrated; Lines + 1 beams are drawn so one enters as another leaves, and
  each beam keeps its own id for noise/ripple) and Bend (the shape, blurred by Smooth (default 10) together with the
  person mask, pushes each beam sideways in beam spacings, so traveling beams wrap the subject and bunch along its
  silhouette). The modulator keeps brightness nearly sharp (beam light) and the shape soft (beam path). The owner's motion reference
  (decayingsun's post DbTgH25ospi, a 6 s 1080x1920 clip, frames read in the built-in browser by seeking the <video>
  and drawing it to a canvas contact sheet): sparse glowing vertical lines run through the dark and are drawn INTO
  the figure, bunching into a dense drawing of it, with RGB-dithered dots. So: Pull (default 10) bends each beam
  along the slope of the soft shape taken at two wide scales (modulator mipmaps 3 and 5), so lines lean in from far
  away and converge on the silhouette from both sides; Backdrop (default 0.6) keeps beams lit in the dark; Dither
  breaks beams into 3 px dots with per-dot RGB tints (PCG hash in the fragment shader); tint default electric blue;
  Lines 80, Flow 0.4, Smooth 24. After the owner's test on a 4K hand clip ("se ve mal"): a
  beam takes its brightness and shape from where it IS after Pull/Bend (not where it started), so the lines pulled
  into the subject light up and draw it; the FM zig-zag and most of the jitter live only on the subject (background
  lines stay straight and calm, like the reference); Bend defaults to 0 (it made bright jumps on the silhouette);
  Backdrop 0.4. After "with few lines the face already read" (the references): **Draw = Field** (default; the beams
  above are Draw = Beams) is line engraving with a density warp, one pixel pass whatever the line count: the lines are
  the whole numbers of a phase field phi = Lines x C(x)/C(1), C = running sum along the row of 1 + Gather x the
  subject's soft brightness (DENS_SRC at 256x256, blurred ~3x longer along the lines so they curve but never wiggle;
  SUMA_SRC loops the row), so lines bunch into the bright subject; each line's half width = Beam + Width x 0.42 x local
  spacing x brightness at the line's CENTER (read back along phi's gradient), always leaving a dark gap: tone is width,
  like SquiggleDraw / line halftones, and 40-60 lines draw a face. In Field mode MOD_SRC packs raw brightness and the
  subject (Fill only adds thin dim lines, it no longer brightens hair). Glitch page ("dale ese toque cyber glitch",
  read again from the same clip's frames: a big hard-edged rectangle where the lines run the other way as zig-zag rows,
  rows torn sideways, sparse RGB dashes, bright parts broken into cyan/pink scan rows): Glitch (master, default 0.7) x Blocks (0.6)
  (Field only: `_bloques`, CPU, seeded by the step: a tall band held 16 steps + a thin strip held 3, kind 0 = lines
  turn 90 degrees into in-phase triangle-wave rows (Zig-Zag; both phase fields are computed and differentiated
  everywhere, so the cut has no outline), kind 1 = the picture slips sideways), Tear, Sparkle and
  Chroma (SALIDA_SRC, both modes), all on a step clock of Glitch Rate (`_paso_glitch`: per second, or per beat x 0.5
  with Sync = BPM), so exports repeat. Tint default (0.2, 0.48, 1.0). Use Background = Keep for
  visuals without a person (Hide with nobody in frame is black).
  Second effect: **Portal** (`fx.portal`), the owner's M4GICO rig (thunder video -> soft inverted Threshold ->
  luminance-difference Composite -> Displace of a Feedback with offset (0,1) and Extend stretch -> inverted
  Level 0.921 -> Difference with a soft Threshold; Lookup + gamma 0.8; all 8-bit) in two passes with its
  own 8-bit ping-pong state. The storm is the rig's own thunder clip (`sulfur/assets/thunder.mp4`, the owner's, from a
  Resolume pack: kept OUT of the public repo by .gitignore, copied to his PC by hand; played at Clip Speed 3x on the
  timeline, read at <=540p by a `tops.video._Lector`, Storm menu / Thunder Clip file to pick another); without it,
  or with Storm = Internal, an internal storm (cloud noise whose brightness jumps dark/flash/half) stands in. The
  rack hides the knobs of the storm not in use. Checked against the rig fed with the same mask: 0.25% mean difference (Color = 0). By
  default (Color = 1) the output keeps the video's own colors (the owner asked for no black and white): a
  second 8-bit color trail is dragged along the same displaced path (so stretched pixels carry the colors
  they came from), and the portal's brightness is applied as HSV value on that color, so bright portal
  areas stay in the video's pure color instead of turning white (a Luminosity blend made them white). Colors menu
  ("solo sale blanco y negro" with grey inputs): Video colors (that), Palette (the portal's light through a
  `paletas` ramp, gradient map; default Neon) or Rainbow (hue = light + a phase sliding at Color Speed); then Hue
  (YIQ rotation) and Saturation. The color trail pass only runs in Video colors.
  Third effect: **Vision** (`fx.vision`, see conventions): thermal camera / night vision / X-ray / depth map,
  driven by a neural depth map. Fourth: **Particles** (`fx.particulas`): Particle Image on the whole output.
  Fifth: **Sand** (`fx.arena`, see conventions): the image as lit 3D sand that blows apart and flies home, after
  be.of.dao's Substance 1.0 (first written as a node; the owner wanted it as an effect, with the node's pages).
  Sixth: **Analog Feedback** (`fx.feedback_analogo`, same engine as the node, Source = Noise / Input / Both).
  Seventh: **Video Synth** (`fx.video_synth`, see conventions): a glitching analog video synthesizer / colorizer.
  Eighth: **Blob Track** (`fx.blobs`, see conventions): finds things in the picture, follows them and draws over them, 14 looks.
  Ninth: **Old TV / VHS** (`fx.tv`, see conventions): tape, film grain, old television, interference and static, 32 looks.
  Tenth: **Glitch** (`fx.glitch`, see conventions): twelve kinds of digital glitch that come in hits (constant, per second, beat, kick, now and then, by hand).
  Eleventh: **RGB Corrupt** (`fx.rgb_corrupto`, see conventions): breaks the colour and leaves the shapes alone, 18 looks; made to be mixed with Glitch and Old TV.
  See "Master FX" under conventions.
- Ready-made effects with knobs: analog glitch, VHS, strobe synced to BPM, film grain, chromatic
  aberration, lens distortion, pixelate/posterize, Rutt-Etra scanlines.
- "Show" view (Resolume-like): layers with opacity and blend mode, clip grid per layer (videos,
  generators or saved node networks), transitions, per-layer and master effects.
- Live control: MIDI learn on any parameter, OSC in, assignable keyboard shortcuts.
- **Audio node:** started: **Audio File In** (`val.audio_archivo`, see conventions). Exports carry the song (see Audio File In under
  conventions). Still to do: device in (mic/line, Windows loopback), BPM detection.
  Wire it into the Visualizer (replace `AudioFalso`; feed a real waveform texture).

**Phase 3: tracking and heavy effects** (zone: Andrés; these go in the left arrow panel)
- Blob tracking node: threshold, min size, preview; outputs positions as channels. The tracker already exists and is
  independent of the effect: `sulfur/engine/blobs.py` (`Seguidor.paso(rgb, dt, Ajustes)`), so the node is a thin wrapper.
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
python herramientas/crear_estilo_jardin.py  # regenerate demos/estilo_jardin.sulfur (droppable network)
python herramientas/crear_m4gico.py          # regenerate demos/m4gico.sulfur (the owner's M4GICO.4.toe glitch rig)
python herramientas/crear_logo.py           # regenerate the logo, loading screen and icon in sulfur/assets/
python herramientas/crear_dementor.py       # regenerate demos/dementor.sulfur (the owner's Dementor.toe point cloud, 1920x1080)
python herramientas/crear_cosmic.py         # regenerate demos/cosmic_particles.sulfur (the owner's Cosmic Particles.toe, 4K-ready)
python herramientas/crear_esfera_pop.py     # regenerate demos/esfera_pop.sulfur (dust sphere moved by a lookup texture, like zoon_works' "POP Test"; 2M particles)
python herramientas/crear_lamina.py         # regenerate demos/lamina_fuego.sulfur (Particle Sheet: smoke sphere with fire, like incrprl.dsgn's "primary fear"; 1080x1920; audio-reactive through audio1)
python herramientas/crear_entidad.py        # regenerate demos/entidad_polvo.sulfur (Dust Entity live rig: keys 1-6 shapes, E/R/M/S/T/G/C/W)
python herramientas/crear_glitch3d.py       # regenerate demos/glitch_3d.sulfur (Model -> Vertex Glitch melting rig, film look; keys M/G/S)
python herramientas/crear_feedback.py       # regenerate demos/feedback_analogo.sulfur (Analog Feedback 1440x1080, Movie File Out 2880x2160; audio1 -> Kick Zoom)
python herramientas/crear_sinte.py          # regenerate demos/video_synth.sulfur (Video Synth FX on a raymarched bust, 1080x1920; keys S/L/R; movie1 = second video)
python herramientas/crear_blobs.py          # regenerate demos/blob_track.sulfur (Blob Track FX on drifting spheres, 1920x1080; keys N next look, J/F/X; movie1 = second video)
python herramientas/crear_tv.py             # regenerate demos/old_tv.sulfur (Old TV / VHS FX, 1920x1080; keys N next look, Z zap, P power off, B test card)
python herramientas/crear_glitch.py         # regenerate demos/glitch.sulfur (Glitch FX on drifting spheres, 1920x1080; key G hit)
python herramientas/crear_rgb_corrupto.py   # regenerate demos/rgb_corrupt.sulfur (RGB Corrupt FX, with Glitch and Old TV off behind it; key G hit)
python herramientas/crear_arena.py          # regenerate demos/arena.sulfur (Sand FX on null1: the gold logo as 3D sand; keys B/W/X, A..L colored light; audio1 -> Resonance)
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
  - Ctrl shortcuts in injected input need `imgui.Key.mod_ctrl` as well as `left_ctrl`.
  - The Master FX bar takes the bottom ~226 px; tests that click fixed canvas coordinates near the bottom
    should set `app.rack_visible = False`.

## Code map and conventions

```
sulfur/engine/core.py     Node, P (param spec), Graph (cook, expressions, snapshot/apply_snapshot, save/load)
sulfur/engine/gpu.py      GPU helpers, TD-compatible GLSL header, quad, run(), matrices
sulfur/engine/neuronal.py ONNX models: registry, download, background worker (Motor), JBU/temporal/blur GLSL
sulfur/engine/blobs.py    blob detector + tracker (OpenCV, CPU): Seguidor, Ajustes, Blob; used by the Blob Track effect
sulfur/engine/profundidad.py neural depth (models, Profundidad.mapa): used by Vision and Particle Image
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
sulfur/ui/toma.py         takes: window, count-in, REC status (TomaMixin)
sulfur/engine/toma.py     takes: Grabadora (records a performance), Reproductor (performs it again offline), Toma (.take file)
sulfur/ui/rack.py         Master FX bar at the bottom: devices, knobs (RackMixin)
sulfur/nodes/fx/          Master FX effects, one per file (_base.py: FXBase)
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
- **Common page (TD-style), automatic on every TOP.** `TOPBase` appends Output Resolution (Use Input /
  Project / Eighth…8X / Custom + typed `wh` width/height + presets menu), Pixel Format (Use Input / 8-bit /
  16f / 32f), Input Smoothness and Input Extend. In node code use `self.out_size()` / `self.out_dtype()`
  (never `graph.res`), `self.inputs_for_shader(n)` and `sampler=self.sampler()` in `gpu.run`. Generators
  that have their own size (video, webcam) return it from `native_size()`. Pass-through nodes set
  `COMMON = False`. A generator that TD creates at its own size sets `RES_DEFECTO = (w, h)` (Noise is
  256x256, like TD: full-HD noise costs ~20x more); projects saved without `res_modo` keep the project
  size through `on_load()`. `P(..., enable_if=("other_param", [values]))` greys a widget out like TD does.
- **Parameter animation (Resolume-style)**, `sulfur/engine/animacion.py`: every float/int/bool parameter
  has a small button on its left (Basic / Timeline / BPM Sync / Clip Position). Stored in `node.anims`
  (saved, undoable, copied with the node); `Node.p()` returns the animated value (an expression still
  wins). Project tempo: `graph.bpm`, `graph.beat` (also `bpm`/`beat` in expressions), status-bar BPM /
  TAP / RESYNC. Audio FFT will plug in here when the Audio node exists; Envelope is still to do.
- **Multi-wire inputs:** a node with `MULTI = True` has one input (`INPUTS[0]`) that accepts many wires,
  like TD's Composite. Then `node.inputs` is the ordered list of wires (no `None`, may be empty);
  `graph.connect` appends, `graph.disconnect(n, k)` removes wire k, `graph.set_inputs` loads a saved list,
  `node.input_spec(i)` gives the input of wire i. The editor draws it as a long slot (`dibujar_ranura`):
  one row and pin per wire (`pin_in(id, k)`, link id = wire number) plus an empty row for new wires.
  Dropping on any row adds a wire; clicking a row picks up that wire. Composite and Switch are MULTI;
  the same node may come in more than once (like TD).
- **Color ramps and palettes**, `sulfur/nodes/tops/paletas.py`: premium palettes (`PALETAS`; neutral names,
  never a project's name) plus the GLSL helper `rampa(x)` (16 keys max, linear/smooth/step). Param kind `"rampa"` is a list of
  `[pos, r, g, b, a]` keys with its own TD-style widget (click adds a key, drag moves, right-click deletes);
  it has no expressions. Ramp, Lookup and Tint have a Palette menu; editing switches it to Custom.
  Defaults are deep-copied per node, so list defaults are never shared.
- **TD parity notes:** Level has an Order menu (TD: invert first, then range/brightness/gamma/contrast);
  TD Threshold's default comparator "Less" = Invert here; Composite difference has alpha 1 like TD;
  TD works in 8-bit by default, so a ported network that depends on clamping (inverted Level + Difference +
  Feedback) needs Pixel Format 8-bit on its TOPs (SULFUR's default float pipeline keeps negatives and >1).
- Categories (`CAT`) in use: Generators, Filters, Compositing, 3D, Code, Output, Values, Data, FX (Master FX only; not in the Tab box).
- Code used by several nodes of a family goes in that family's `_base.py` (shared file: announce it).
  Code used by one node stays in that node's file.
- Don't name a node file after a standard module (that is why the Math node is `values/math_op.py`).
- **PyInstaller:** node discovery uses `pkgutil`, which cannot see modules inside a frozen `.exe`.
  Package with `--collect-submodules sulfur.nodes` and add `sulfur/assets` as data.
- **Launch and logo:** `SULFUR.bat` and the `SULFUR.lnk` shortcut (made by `herramientas/crear_acceso.ps1`,
  called from INSTALL.bat and on the first SULFUR.bat run) start `pythonw -m sulfur`: no console window.
  `sulfur/__main__.py` first starts `sulfur/splash.py` (tkinter loading screen in its own process, closed
  through its stdin once `App()` exists), sets the Windows AppUserModelID (taskbar icon), sends stdout
  to `%APPDATA%/SULFUR/salida.txt` when there is no console, and shows a message box on a fatal error.
  `herramientas/SULFUR_consola.bat` runs with a console for debugging. Look: Matrix green (#00FF41) with
  glitch. The loading screen animates live (`sulfur/splash_anim.py`, numpy + Pillow, ~6 ms a frame) over
  TV static: the logo comes out of the static (0.3 s), stays clean for at least 1.6 s (small glitches now
  and then if SULFUR is still loading), and once `Splash.close()` says SULFUR is ready it glitches out
  (0.8 s) and collapses like an old TV turning off (~2.9 s in total when SULFUR opens fast). Meanwhile
  `App(visible=False)` loads with its window hidden; `Splash.esperar()` waits for the animation to end and
  `App.mostrar()` shows the window, so SULFUR appears exactly when the TV switches off.
  Windows caches shortcut icons by path, so `sulfur/acceso.py` copies the icon to
  `%APPDATA%/SULFUR/iconos/sulfur_<hash>.ico` and rewrites the shortcuts in the background (no window)
  whenever the logo changes.
  The assets in `sulfur/assets/` (`logo.png`, `sulfur.ico`, `icono.png`, `splash_fondo.png`,
  `splash_frente.png`, `splash.png`) are generated by `herramientas/crear_logo.py` from
  `logo_fuente.png` (`--video x.mp4` renders the whole sequence to review it; the fonts are only
  needed there). `SULFUR_SPLASH=0` turns the loading screen off.
- **UI mixins:** each `sulfur/ui/*.py` module is a mixin class with methods of `App`; they all share
  the same `self`. New UI areas (e.g. the show mode) go in a new module added to `App`'s bases.
  Create new state in `App.__init__`, not inside a mixin, so it is easy to find.
- `OpenGL.ERROR_CHECKING = False` is set in `sulfur/app.py` and `sulfur/ui/__init__.py`, before
  `OpenGL.GL` is imported anywhere.
- Call `self.gpu.idle()` before releasing any framebuffer/texture. moderngl re-binds the last-used
  FBO after creating a new one, and a deleted one triggers GL_INVALID_OPERATION.
- `Node.release()` frees every moderngl object kept in the node's attributes, except what `gpu.es_comun()` says is
  shared (`gpu.black`, cached programs, samplers): Glitch kept `gpu.black` in an attribute and removing it broke every
  node (`'InvalidObject' object has no attribute 'use'`). Never keep ANOTHER node's texture in an attribute.
- When setting GLSL float-array uniforms, slice to `prog[name].array_length`, because the compiler
  trims unused tail elements.
- imgui-node-editor: detect menus inside `ed.begin/end`, but draw popups **outside** the canvas
  (see `disparadores_menus` / `ventanas_editor`). Hover checks after `ed.end()` need
  `HoveredFlags_.allow_when_blocked_by_active_item`.
- Editor buttons are configured in `App.__init__` (`drag_button_index=0`, `select_button_index=1`,
  `context_menu_button_index=1`). `navigate_button_index` is switched every frame by
  `editor.boton_navegar()`: 0 when the mouse is over the background, 2 (middle) when it is over a node
  or pin, because imgui-node-editor gives panning priority over dragging when both use the same button.
  Don't change this scheme without asking the owner; he chose it.
- GLSL random: use the PCG `h21`/`h22` of `neuronal.GLSL_COMUN` (hash on the float's bits), never
  `fract(sin(dot(p, ...))*43758.5)` with pixel coordinates: NVIDIA's sin loses precision on big arguments and the
  grain turns into a diagonal mesh (it looked fine on llvmpipe).
- Textures are float16 RGBA and premultiplied alpha. GL row 0 is the bottom, so the UI shows
  images with uv (0,1)-(1,0).
- **Video decoding** (`nodes/tops/video.py`, `_Lector`; also used by Video Bank): one thread per clip
  decodes toward `L.target`; playback position is time-based (`dt * fps`), so a slow decoder drops frames
  instead of slowing the clip down. When it is behind, the thread skips forward with `cap.grab()` (no color
  conversion) and seeks only for jumps over 4 s: stock and phone clips have a keyframe every 8 s or more,
  and seeking every time it fell 12 frames behind used to make them play at ~0.6x showing 1 frame a
  second. A direct `get(idx)` (export) also sets `target`, so the thread doesn't drag the decoder back.
  Frames come out BGRA (the driver's fast upload path) and the thread itself releases the capture.
  Changing Movie File In's file never freezes SULFUR: the new `_Lector`/`_Imagen` is opened in a thread
  (`_hilo_carga`, waited 0.15 s so images show at once) while the node keeps playing the old file; it is
  swapped in by `_cambiar_lector` when ready (a result for a path that changed again is closed). A failed
  open stays in `_error_carga` and is re-set as `error` every cook. Offline (export) cooks join the thread.
- **Particles GPU** (`geo.particulas_gpu`, PRT, drawn by a Render): a port of TD's particlesGpu palette COMP.
  State = four RGBA32F ping-pong textures, one texel per particle (pos+alive, vel+life left, max life/size/
  spin, color), updated by one MRT fragment pass with the palette compute shader's logic: External, Wind
  (pushes only up to the wind's own speed), Turbulence (Wombat SimplexPerlin3D_Deriv, free with credit),
  max velocity, bounds/Hit, Drag, life, fade in/out. 'Per Frame' births: dead slots are born with probability
  births/dead, where the alive count is the position texture's last mip level (TD uses an atomic counter);
  births are Birth per 1/60 s (TD's frame) at any fps. Drawing: instanced camera-facing quads of 0.1 x size
  world units (TD instances a 0.1 x 0.1 rectangle), antialiased circle via fwidth, so a 4K render is sharp.
  The state survives resolution changes (on_resize does nothing), so a 4K export continues the same sky.
  Beyond TD's node (all off by default, so old projects render the same): a third input 'Flow lookup' (TD POPs'
  "custom particle motion using a lookup texture"): each particle reads a velocity from that image (RGB - 0.5 =
  XYZ) at its longitude/latitude around Translate (or its XY), optionally only along the sphere's surface,
  green also sprays it out (Radial Spray), plus a Hold Shape spring to the Radius; Streak stretches each quad
  along its screen-space velocity (fibers); Shading = Sphere Light lights each particle by its direction from
  Translate (moon phases as the camera orbits).
  Dust quality (the owner wanted zoon_works' "POP Test" realism): Draw As = Points draws GL_POINTS at the
  particle's real projected size; below 1 px it stays 1 px with alpha scaled by its area, and Depth Blur grows the
  point by its distance to Focus Distance with the same energy rule (cheap depth of field). Self Shadow: after the
  sim, `cook` splats every particle from the light (ortho, Shadow Area box around Translate) into a 256x256 RGBA16F
  map, one depth slice per channel (4 slices, normalized by particle count); each drawn particle is dimmed by
  exp(-density in front of it * Self Shadow). Tiny points carry little light, so the demo renders the Render at 2X
  (supersampling, the Bloom brings it back to project size) and raises exposure in a Level (float pipeline).
- **Particle Sheet** (`geo.lamina`, `scene3d/lamina.py`, OUT = GEO so it is drawn in the Render's opaque pass
  with depth): millions of PBR-lit points on 1-4 nested spheres that tear open with a ring and fold like smoke.
  Nothing is simulated and the noise cost does not grow with the particle count: a surface pass computes each
  layer's displaced sphere on an octahedral atlas tile (Surface Detail² texels, RGBA32F; domain-warped
  Wombat noise; the opening sweeps from 'Open From'), a normal pass takes normals from atlas neighbors (one-sided
  at tile borders) and the fire's hot-spot mask (.w), a shadow pass splats the surface texels from the key light
  into the 4-slice density map (like Particles GPU). Each drawn point picks a uniform random direction
  (octEncode, so density is even), reads the atlas bilinearly, adds Thickness/Spray offsets and is shaded in the
  vertex shader: Lambert + translucency + GGX/Schlick specular, self shadow (slice index dithered per point to
  avoid bands), crevices, inner fire light (two-sided, stronger on inner layers) + emissive hot spots, flicker
  and Beat Pulse (graph.beat), hue-preserving ACES (on the max channel so the fire stays red). Fire is scaled by
  the opening, so the closed sphere is dark. Replay Opening sets 'Opening Start' to graph.t. Replay Trigger replays it when it rises above 0.5 (expression `key('r')`).
  Motion = Fluid (advected, `FLUIDO_FS`): the classic surface becomes the "home"; a ping-pong RGBA32F pos/vel
  state of the same atlas is carried by a curl field (cross of two Wombat gradients, 2 octaves; |f| ~3.7 on
  average, so the target velocity is f x Flow x 0.08 R) plus a pull to home (Hold Shape), with velocity inertia
  (mix by 1-exp(-dt/Inertia)) and a soft clamp at 0.8 R from home. Flow Change (the field's own evolution) is
  integrated like Speed. Coherence was measured as atlas-neighbor distance: Flow Scale 0.45 + Hold Shape 1.5 keep
  the p99 near the classic shape's (sheets stretch and roll); larger flow/scale tears them and the bilinear reads
  between torn neighbors smear into fog. The timeline jumping back resets the state to home; paused = frozen.
  Normals, shadow and drawing read `_vista` (the advected state in Fluid mode, `_sup` otherwise).
  Kick / Swirl Kick (Fluid): accelerations added to the velocity (outward / around the vertical), x Radius x dt,
  scaled by the opening: drive them with the beat and hits become gusts the inertia absorbs (never a jump).
  Rotation / Axis Wander / Vortex (Fluid): the home is rotated by an accumulated orientation (`_girar`: CPU,
  Rodrigues step per frame around an axis that wanders by noise, re-orthonormalized by SVD) and twisted around
  that axis, more inside than outside (Vortex radians); the advected smoke follows with inertia, so it tumbles
  and trails. Motion Blur (shutter): the solid pass draws GL_LINES, 2 vertices per particle, the tail at
  pos - velocity x shutter / 30 (velocity read bilinearly from the fluid state); the veil stays points.
  Axis Speed / Axis Jump: the axis eases (0.35 s) toward a noise target whose phase is integrated; a rising edge
  of Axis Jump (strong hits) shifts the noise by the jump count, so it throws the turn into a new direction and
  exports repeat. Stretch / Stretch Drift: a volume-keeping matrix (k along a drifting direction, 1/sqrt(k)
  across) applied to the home after the rotation (uEstira x uRot x home).
  The reference for turning + streaks: zoon_works' "While testing new motion blur".
  Fluff / Fluff Size: the last Fluff x n particles (index >= uNSolido) are a veil around the sheets (gaussian
  depth, fainter further out), drawn in a second pass as soft additive gaussian blobs 3x bigger, depth-tested
  without writing depth (ctx.fbo.depth_mask is restored after).
  Vortex (Motion page): Funnel, then Twist (angle grows with height), then Spin (turns/s). Speed and Spin are
  integrated over time (`_avanzar_fases`; a timeline jump resets to t * rate), so moving them live never jumps.
  The demo is a live rig: keys1 (Keyboard In 't e g c') -> lag1 -> expressions on sheet1: T tornado, E explode,
  G fire flare, C calm, R replay; the Turbulence breathes on the beat. A Text DAT 'controls' lists the keys. Particles is the live count; Export Particles (default 3.5M) is used when `graph.offline`
  (Export window / Movie File Out Render) and Point Size shrinks by sqrt(live/export), so exports are finer at the
  same density. Drawing the points is the GPU cost; Surface Detail sets the noise cost (512 is ~3.5x 256).
  Expanding a .toe: the owner double-clicks `Escritorio/SULFUR/fase0/EXPANDIR_TOE.bat` (TD's toeexpand.exe);
  files copied into `fase0/toes/nuevos` are expanded to `<name>.toe.dir`. A COMP's inputs live in its
  `.network` file (`compinputs`), not in its `.n`.
- **Dust Entity** (`geo.entidad`, `scene3d/entidad.py`, OUT = GEO): Particle Sheet's look with a real simulation.
  State = RGBA32F ping-pong pos (w = visibility) and vel (w = how loose the grain is: dust lighting), plus a
  RGBA16F normal (w = hot-spot mask) and RGBA32F ping-pong home (last frame's home: grains within 1.6 x Radius
  of it are carried by the home's motion, so they keep up with flapping wings at any speed; exploded grains are
  not), 1024 x ceil(n/1024), written by one MRT pass. Each grain has a home on the Shape (0 Sphere, 1 Smoke =
  Particle Sheet's atlas shaders imported from lamina.py, 2 Torus, 3 Angel = `scene3d/angel_alas.py`, a port of
  Fabián's Blender add-on "Generador de Ángeles", preset "Serafín 6", same seed and random call order, so it is
  the Blender model: grains are sampled in each wing's local frame and the GPU applies the add-on's flapping loop
  (per wing: 9° around Z, 15° around Y, a 20° bend, the upper pair first, lower pairs 0.45 rad later and 15%
  weaker; the body bobs and sways), 4 Image = 10-try rejection sampling of input 2's bright pixels, 5 Mesh =
  area-weighted CPU sampling of input 1's mesh with its transform, uploaded only when it changes). Forces: implicit spring-damper to home (stable at any stiffness, per-grain
  stiffness 0.7-1.3), curl-like noise (cross of two Wombat gradients), up to 8 vortices that wander inside the
  cloud (CPU), spiral travel, explosion kick + Hang Time + Snap Back, Scatter, Magnet Boost. Angel/Image/Mesh shapes
  ease chaos and swirls off and firm the magnet (`_fino`). Life = CPU director: breathing, heartbeat and gestures
  chosen on beat crossings, seeded by the beat number (exports repeat). A timeline jump back or a count change
  restarts the simulation (birth from the center). Shape Keys (default 1-6) set Shape from `graph.keys_pressed`.
  Movie File In resolves a relative path that doesn't exist under the current folder against SULFUR's own
  folder (the demo's logo1 uses `sulfur/assets/logo.png`).
- **Model** (`geo.modelo`, `scene3d/modelo.py`) + shared loader/drawer `scene3d/malla3d.py`: glb/gltf/obj/stl/off/plain
  ply through trimesh (Scene graph transforms applied by hand and normals taken from the file or computed with numpy
  `malla3d.normales`: trimesh's own normals fall back to a ~30 s loop without scipy, which SULFUR doesn't install;
  trimesh's 2x2 "no texture" stand-in is ignored), FBX/DAE/3DS/...
  through assimp-py (requirements.txt; `_asegurar_assimp` pip-installs it once like onnxruntime; PreTransformVertices,
  so FBX animation is not played: the bind/first pose), Gaussian-splat .ply (f_dc_*, opacity, scale_*) parsed by hand
  -> soft points sized by the splat. Textures pointing at the author's disk are found by file name, then by material
  name + basecolor/albedo/diffuse, in the model's folder and its parent (Sketchfab source/ + textures/); > 4096 px is
  scaled down. Loaded in a thread (keeps drawing the old model; offline cooks join). Up Axis Auto = Z up when Z is
  1.3x taller than Y (not for glb/fbx). Normalization (center + fit to Size + up axis) lives in `matrix()`, so `mesh`
  (concatenated triangles, for Particles / Dust Entity) stays in file coordinates. Dropping a 3D file on the canvas
  makes a Model (or loads it into the Model under the mouse). Drawing: one interleaved VBO per part (pos, normal, uv,
  color) and one program per primitive kind, VS + GS + FS: the GS is what makes points camera-facing discs (Draw As
  points too) and what the glitch uses per triangle. Lighting: wrap diffuse + Blinn spec + Rim, normal flipped toward
  the viewer (two-sided, survives files wound backwards), Saturation, alpha cut-out < 0.4.
- **Vertex Glitch** (`geo.glitch_vertices`, `scene3d/glitch_vertices.py`): GEO in, GEO out, between a Model/Geometry and
  the Render; it draws the source's parts (shares its buffers; a source under 100k faces with Detail = Auto is
  subdivided 1->4 to ~400k by `malla3d.subdividir`, interpolating every attribute) with the glitch uniforms on. One
  Vertex Glitch per model (a second one in a chain would redraw the source, not the first one's result). The owner's
  reference: a scanned figure melting into hanging streaks, warm light, film grain. World space, S = model size:
  Drip = columns on a noise-warped XZ grid; a dripping column (Density) has a cut height and a length that grows and
  pulls back (1D value noise x Drip Speed); everything under the cut moves down by D x u^p (u = 0 at the cut, 1 at
  the model's foot; Smear sets p), and the column's middle hangs lowest (pointed tips). So streak walls between
  columns are thin at the cut and long at the bottom (icicles) and the texture smears along them. Slices (bands
  slip in XZ), Blocks (coarse boxes snapped to a voxel grid and knocked out) and Jitter (per vertex) change on the
  glitch step (Glitch Rate, per second or per beat x 0.5). GS: Heat = how much the triangle got stretched (max edge
  after / before) + drips + slices/blocks, which brightens the smeared texture toward Heat Color (multiplied, so it
  keeps its detail) plus a little light of its own; Shatter = a slow 3D-noise wave pops faces off along their
  normal and shrinks them. Points drip as vertical streaks (the GS stretches the disc from where it was to where it
  hangs). Demo `glitch_3d.sulfur`: Render -> Bloom -> Level (saturation 0.35) -> Grain, warm key + cool fill;
  audio-reactive through audio1 + lag2 (same rule as Particle Sheet: the smoothed level drives the melting: Drip
  Length, Density, Drip Speed, camera push; the owner wanted the KICK to lead: lag3 = beat with instant rise and 0.3 s
  fall punches Slices, Blocks, Shatter, Jitter, Drip Length, Heat, Bloom, camera and key light on every kick). `crear_glitch3d.py <model> <out.sulfur>` writes it with a model already wired in.
- **Audio File In** (`val.audio_archivo`, `values/audio_archivo.py`): decodes the whole file (any audio, or a
  video's sound) with imageio-ffmpeg to 44.1 kHz stereo float in a background thread (`esperar_carga()` blocks,
  for tests), analyses it once at 100 fps (Hann 2048 FFT: level = RMS, bass 20-150 Hz, mid 150-2000, treble 2-12k,
  each normalized to its own 97th percentile; onsets = rise of 0.7 bass + 0.3 level) and keeps a table smoothed
  with Attack/Release plus a beat envelope (onset over Threshold x local mean, min 0.18 s apart, 80 ms decay).
  `cook` reads the table at `graph.t - Start At + Song Start` (Song Start = the song's second that plays at Start At,
  to skip an intro; Loop wraps), so offline exports react exactly like the preview. Exports mux the sound:
  `Exportacion` (Export window and Movie File Out Render) asks every Audio File In for `pista(t0, dur)` (the exact
  samples the timeline plays, from the timeline second of frame 0 = start + 1/fps, same Start At / Song Start / Loop /
  Volume), mixes them, writes a temp WAV and remuxes with ffmpeg (video stream copied; AAC 320k in .mp4, PCM in
  .mov; a PNG sequence gets the .wav next to it). The Export window's "Include the song" checkbox turns it off.
  Sound: a sounddevice OutputStream (requirements.txt) whose callback follows the timeline and resyncs when it
  drifts more than 0.12 s; silent while paused, exporting, or without sounddevice (the channels still work).
  Channels: level, bass, mid, treble, beat, kick, snare, hat (Gain multiplies the first four). kick/snare/hat are drum
  envelopes (`GOLPES`): the log-compressed rise of a few bands, each normalized to its 99th percentile, minus the rise
  of the bands that would fool it (a snare's broadband noise must not fire the kick or the hats), then the same peak
  picker as beat (threshold x Beat Threshold / 1.6, min gap, fall 0.15 / 0.15 / 0.07 s). Checked on a synthetic loop:
  every kick, snare and hat found, no cross-firing. New channels go at the END of NAMES (expressions use indexes).
  The Particle Sheet demo maps them with
  expressions; Particle Sheet's Vibration (Motion page) jitters every particle each frame in the draw shader.
  Demo rule for fluid audio-reactive motion (the owner's reference: marekmarekmarek1's "Unsteady core"): the
  music never moves the shape directly; it drives integrated rates (Speed, Spin) and Lag-smoothed channels
  (lag2: rise 0.3 s, fall 1.2 s) for twist/swell/turbulence; only the light uses the fast channels, and modestly
  (strobing flashes looked harsh). Dynamics come from: Radius and camera distance following the smoothed level
  (small and calm in soft parts, big on drops), Kick = 22 x beat x (0.25 + level), fire ~ level² (dark when
  quiet, white-hot on loud hits). Particle Sheet's Hot White (Fire page) mixes the hue-preserving tone map with a
  per-channel ACES so the hottest light burns towards white.
- **Sand** (`fx.arena`, `nodes/fx/arena.py`, a Master FX): after be.of.dao's free web tool "Substance 1.0" (the owner's
  reference, read from its Instagram carousel: Motion / Material / Stage / Room / Film panels, Murmuration / Chamber /
  Resonance play modes, kick/snare/hat routing). It processes the rack's input; the other sources are node names
  (`str` params, cooked through `graph.cook`): Depth Node (Depth From = Depth Node), Push Node (TOP), Audio Node (VAL;
  empty = the project's first Audio File In). `PAGINAS_RACK = True`: the rack shows tabs with its pages and only that
  page's knobs + menus/toggles/colors (`controles()` adds rgb; `rack.control` draws a color swatch), Dry/Wet first on
  every page; the tab shown is `App._pagina_fx[fx.id]`. The picture is fitted inside the frame at its own aspect
  (`escala`; as an effect it is the frame's). One grain per cell of a grid jittered 0.7 of a cell; home = pixel at z = (height - 0.5) x Depth x 2 +
  luma detail x Detail x 0.6. Height = brightness by default (no neural network: opt-in rule), neural depth (Fast /
  Quality through `Profundidad`) or the Depth input; Smooth mixes in a quarter-res blur (`_ar_bb`), which also gives
  the normals and the shadow march (the raw height made speckles). Field (half the fitted size): r height, g coverage
  (alpha x Black Cut), b luma, a luma high-pass. Sim (RGBA32F ping-pong, MRT, the push image bound by hand on unit 3:
  the TD header has 3 samplers): pos.w = linger timer, vel.w = looseness. Blow = rank under Blow (60% soft simplex
  noise over the picture + 40% hash, sliding with the sim clock x 0.025, so whole patches tear off and the loose set
  keeps changing) -> timer = Linger; looseness eases in fast (12/s) and out slowly (1.4/s); a one-frame burst kick
  when it breaks. Loose grains are dragged (2.5/s) toward Smoke (curl, rising) + Flow (big slow curl) + Wind (gusty)
  - Gravity; implicit spring-damper home, k = mix(2, 90, Return²) x (1 - loose)². Room: SDF (cube / sphere / cylinder /
  pyramid / diamond) sized on the fitted picture x Room Size and Width/Height/Depth; outside = projected back, normal
  speed removed (Bounce gives some back), 12% tangential friction, so sand piles on walls and floor. Pace scales dt
  and the sim clock (`_t_sim`). Quiet = nothing blown/pushed, the room doesn't cut the picture's box (`_sd_sala` on
  its 8 corners in Python) and Linger/Pace + 6 s have passed: no sim, grains drawn at home (`uDirecto`). Draw: solid
  (Solid >= 0.5: depth-tested discs of at least 2.2 px at 1080p, smaller ones left holes) or soft additive splats
  (energy by coverage); lighting in world space: key (Angle around the picture, Height = elevation from its plane)
  with a 12-step quadratic march through the smooth height toward the light (shadows), wrap for loose dust, fill,
  rim + backscatter of loose dust from a back light, Blinn sparkle on each grain's random facet (mixed into the
  normal 3-15% by Smooth, 85% when loose). Loose grains shrink 40% and their perspective size is capped at 1.5x.
  Embers = a second pass of total x Embers points (vertex k -> grain k / share), flickering soft sprites, additive,
  depth-tested without depth write. Glow (quarter + eighth res) and Film (exposure, contrast around 0.18,
  saturation, hue-preserving shoulder, vignette, aberration, grain seeded by the frame). Colour Keys: graph.keys
  A..L (held) -> hue i/9 x 0.85, eased in 0.08 s / out 0.6 s, tints the key and back lights. Resonance page: six
  routes (kick, snare, hat, low = bass, mid, high = treble; from any VAL with those channel names, else beat / first
  channel) each to a knob (`DESTINOS`) with an amount x the knob's range, added in `q()`; Wander adds deterministic
  sine-noise gusts/wind/orbit/smoke the same way. A Push point (X/Y, Radius) and the Push image (bright = push:
  a webcam with Remove Background, Mode = Mask Only = Murmuration with the body) loosen and shove grains.
  Not ported (Substance's paid version): hand/head tracking (Andrés' MediaPipe zone), per-knob LFOs (SULFUR's
  parameter animation already does that), 3D models as the source (Dust Entity / Particles do).
- **Analog Feedback** (`top.feedback_analogo` node in Generators + `fx.feedback_analogo` Master FX; engine
  `AnalogFeedbackMixin` in `tops/feedback_analogo.py`): the owner's reference is studio.kono's analog feedback loops
  (camera at a monitor through SD composite; read frame by frame: cross-luma zig-zag on bright colored areas,
  dot-crawl glitter growing on the edges like coral, dark peaking halos, soft dark areas, a hand-held camera zooming in
  and out). He wanted it from "a well worked noise", not a camera. Steps at Loop Rate per timeline second (default 50:
  the texture needs iterations to grow; at 25 strong motion smeared it away), max 4 per cook, deterministic (the
  hand = sums of sines of the step's time; seed noise clock and flow integrated per step); paused = frozen, jump back
  = restart from the noise. All at SD (`lineas` x lineas*aspect, default 480), then upscaled. SEMILLA_SRC: one gentle
  domain warp + fBm masses + billow (|noise|) cauliflower, threshold/softness, sparse edge glitter, and a drifting
  chroma (Noise Colour: the carrier only draws its zig-zag where there is color). LAZO_SRC: camera (zoom/turn/drift
  around a wandering center, local warp, Melt along the last state's light gradient), focus blur, Edge = unsharp,
  monitor curve on Y (contrast/brightness/gain, soft shoulder over 0.7, partial S) + AGC = the camera's automatic gain:
  the last state's mean (its top mipmap, `build_mipmaps` each step) pulls the brightness toward Level Target x 2.0.
  Without the AGC the equilibrium was a knife edge (unsharp + clip is a brightening bias: -0.03 grew to white, -0.11
  died to black). Chroma rotated (Hue Drift), scaled (Saturation) and capped at 0.24 so it keeps feeding the carrier;
  Snow; the seed comes in as a crossfade (Seed Mix) + a luma key (Seed Key); the input (node: Seed input; FX: Source)
  is luma-keyed too. SENAL_SRC: encodes each line as Y + I cos + Q sin with the phase flipping every line and every
  step, decodes with a one-period box (luma, Notch mixes it with the raw sample: the rest is the zig-zag), gaussian
  demodulated chroma (Chroma Bandwidth, Chroma Delay, Comb with the line above), horizontal Enhance, Line Jitter (simplex
  per line) and rare Tears; its output IS the next state, so the artifacts are filmed again and grow. SALIDA_SRC:
  scanlines (nearest line mixed in), rolling hum bar, vignette, exposure, Out Saturation, Tint. Audio: Kick Zoom /
  Level Gain from Audio Node (empty = first Audio File In). ~3 passes per step at SD.
  Second pass after "se ve muy granulado / muy fuerte" (matched against the reference by numbers, both scaled to
  674x539, max-channel light: reference mean 0.38-0.49, p95 0.84-0.99, ~0-9% clipped, high-pass |L - 4-neighbor mean|
  0.011-0.024 at 1 px and 0.016-0.053 at 2 px; a native 8x zoom shows vertical carrier stripes ~128 a line in bricks of a
  couple of lines shifted half a stripe, ~240 visible lines, everything soft): 240 lines (one field) and twice the
  samples along a line (W = lines x aspect x 2); Carrier Cycles (128) replaces Carrier Size; Texture adds a carrier
  that follows the light to the luma path only (the chroma never sees it), so the stripes cover every lit area like
  the reference's saturated red; Brick Lines / Brick Shift (phase jump every N lines) and Crawl (slow phase drift; a
  flip every step aliased into grain); low in-loop focus blur so the stripes survive a few loops and the camera warps
  them into moiré; Hardness (the S-curve, default 0.1), Edge 0.35, Enhance 0.4, Contrast 0.95, Snow 0.01, Sparkle 0.1.
  AGC mean = MEDIA_SRC, a 1x1 pass reading a 6x6 grid on mip level 4, bound on unit 3 (the 1x1 mip of a
  non-power-of-two texture read 0.39 for a 0.22 mean). Result: mean 0.36, p95 0.78, hf 0.022 / 0.042.
  Streak (Signal page): the owner rejected bright peak-hold tails ("capas externas") and then a pixel drag ("muy
  cortado bruscamente"). Read again at 8x over consecutive frames: the reference's violet streaks are single lines
  whose chroma phase slips (hue error), a little hotter, with soft ends fading along the line, living many frames and
  drifting; the carrier stripes run straight through them. So: per-line selection by a simplex across lines (0.83 per
  line) that moves slowly in time (Streak Speed), a smoothstep envelope whose start and length (Streak Length) drift,
  and inside it the decoded chroma is rotated by E x Streak Color and pushed toward violet, luma +6%. Streak Stretch
  (default 0) optionally drags the pixels too (`mapX`, eased in). In the state, so the loop films them again.
  Input page (node input / FX Source = Input or Both), after "se ve como una capa superpuesta": the picture is copied
  to the loop's SD size (ENTRADA_SRC, unpremultiplied) and absorbed four ways instead of luma-keyed on top: Input Mix
  (a 0.2 crossfade every step, an analog mixer at low level: the zoom/warp/blur/carrier eat it), Input Shape (the
  monitor gain x mix(1, 0.35 + 1.3 x picture light, Shape): the feedback lives where the picture is lit), Input Warp
  (the picture's light gradient bends where the camera looks) and Seed Shape (the noise seed x the picture's light).
  Hard Key (default 0) is the old crisp luma key. Checked on the hand clip: the hand and the blinds' stripes read
  from inside the texture.
  Glitter (Output page, after the reference's flickering sparkle: clusters of small white/cyan/violet dots on the
  crusty bright edges, a completely new pattern every frame, ~250-800 per 168x134 frame, while the mean light drifts
  slowly): in SALIDA_SRC, one cell per Glitter Size SD samples; a cell fires when the light at mip 1.5 is brighter
  than the region (mip 4.5) and lit, with probability Glitter x 0.5 x that mask, rehashed every 1/60 s; soft dot,
  Glitter Colour tints. Not in the loop (the reference's sparkle never smears). `build_mipmaps` on the state before.
  Displace page (in LAZO_SRC, on `suv` after the camera, so it compounds every step into streams/trails): Direction
  Into the depth / Outward / Right / Left / Up / Down / Swirl, Displace (0 = off) x Displace Map (Loop light, Noise,
  Input light) x 0.012 per step; Glitch Bands = only random horizontal strips (Band Count) move, re-picked at Band Rate.
  Tint Mode (Output page): Colour = multiply by Tint; Palette = gradient map of the output light through a `paletas`
  ramp (Palette menu, default Neon; the rack shows it only in Palette mode), Palette Mix, Palette Shift (slides along
  the ramp and bounces at its ends, so animating it cycles colours without jumps), Keep Colour (the loop's own chroma
  added on top), light over 1 keeps burning past the ramp's end; then Tint.
- **Video Synth** (`fx.video_synth`, `nodes/fx/video_synth.py`): the owner's reference is toadsignal's "NEXUS" reel (3D busts
  and skulls through video hardware on a CRT lying on its side; read frame by frame). It looks like a Rutt/Etra but it
  isn't: over a threshold the light holds, under it the line's circuit rings, and every edge restarts it, so the stripes
  are echoes of the outline above them; colour guns ring at different moments (RGB weave), highlights leak along the line
  (drips), and vertical slabs of the frame jump to another patch every few frames (knobs turned while the frame scans).
  Works in "scan space" (x = time along the line, y = line; `MAPA`, Scan = Down by default) at Lines (480) across the short
  side x 1.5 samples per line-width (max 2048), whatever the output size. A 1D recursive signal can't run in a pixel shader,
  but its parts are associative, so they are exact prefix scans, 4 samples per pass (5 passes for 720 samples; `barre`):
  phase = running sum of the frequency (R32F; frequency bends with the light = Bend), last edge = running max of the edge's
  sample index per channel (RGBA16F: whole numbers are exact up to 2048), leak = running max of light - decay x distance
  (skipped when nothing leaks). Cycles since the edge = phase(here) - Edge Lock x phase(edge). Order: ENTRA (4 taps) ->
  MEDIDA (mean / spread, 1x1, eased: Auto Level) -> AMPLI (contrast, keyer) -> SUAVE x2 (r = light the oscillator reads,
  g = light that bends it) -> LINEA (1 texel per line: frequency, ring (-1 = only highlights), leak decay, raggedness; the
  slabs live here) -> COLOR (levels -> palette / RGB guns / video; edge-aware average + a little noise, so a compressed
  clip's 8x8 blocks don't show in the cuts) -> scans -> PARCHE -> SALE (raster, fringe, colour bandwidth, peaking, glow).
  Raggedness is a bounded phase error (accumulating it turned far echoes into noise).
  Looks: `LOOKS` = 9 patches over `PATRON`; choosing one loads its values at the next cook (`aplica_look`,
  `vals["look_puesto"]`), NOT in on_param_change: undo and loading set parameters in any order and a look in the middle
  overwrote them. Auto Looks (per second / beat / kick) overrides the PATRON keys through `q()` without touching the values
  (keys with an expression or animation keep theirs); Break / Melt / Squeeze are live macros on top of any look. Second Video
  (Mix page): Video Node, or empty = the first Movie File In / Video Bank / Webcam that isn't upstream of the rack; it fills
  the darks or the lights, is differenced, or its light bends the stripes. Everything repeats exactly in exports.
  Tape page ("le falta ese toque retro análogo, pero no tan exagerado"): one last pass over the finished frame
  (`CINTA_SRC`, measured in SD pixels = short side / 480, so 1080p and 4K look the same), all scaled by Vintage (default
  0.5; 0 skips the pass): soft light with overshoot, colour with a tenth of the detail arriving late, trembling lines and
  a head-switch bend at the bottom, streaky tape noise, rare dropouts, a slow tracking band, ghost, washed warm blacks,
  flicker and faint 240 TV lines. Its lines are horizontal by default (that reads as "old video") even when the synth
  scans down; Tape Lines = Like the scan turns them. Auto Level takes a cut to another shot at once (easing flashed).
- **Blob Track** (`fx.blobs`, `nodes/fx/blobs.py`; engine `engine/blobs.py`): the owner asked for "several kinds of blob track,
  professional", after web tools and plug-ins. Two halves. (1) `Seguidor`: a `Precision`-line (216) 8-bit copy of the picture is read
  back and searched on the CPU with OpenCV (1-7 ms): Follow = Motion (against an exponential memory), Bright, Dark, Details (local
  contrast, `Levels` nested thresholds: boxes inside boxes), Colour, Edges, Points (corners + Lucas-Kanade with a backward check).
  Then ids: greedy matching on the predicted place, alpha-beta filter in dt (Smooth), Confirm / Persist, `Blob.azar` = 4 random numbers
  from the id, so every choice repeats in exports. Positions are in picture heights (x 0..aspect, y from the top). (2) the drawing: every
  layer is one instanced draw of quads (`_dibuja`): mesh cells (`cv2.Subdiv2D` Delaunay / Voronoi) -> windows (another image inside the
  box) -> lines (links, trails, outlines) -> box styles (SDF) -> tags -> text (glyph atlas) + HUD. Unit U = short side / 1080 x Graphics,
  so 4K has the same layout. Ink = Invert is not a real inversion (it vanishes over greys): white over dark, black over light, read from
  a blurred copy that includes the windows (`_bt_fondo`, mip level follows U); text decides per glyph and has a shadow of the other ink.
  Labels avoid each other, remember their place (`_sitios`) and hide when there is no room.
  Looks: `LOOKS` over `PATRON`, loaded at the next cook like Video Synth's; `look` also takes an expression (the demo deals them with a
  Count). Takes record the blobs themselves (`Seguidor.guardar` / `poner`, `toma.dato_entre`): the same search on a 4K copy finds a
  slightly different set, and one blob more changes every number after it, so a take is drawn from what was on screen. A plain export
  searches again (deterministic, but its boxes can differ a little from the preview's at another resolution).
- **Old TV / VHS** (`fx.tv`, `nodes/fx/old_tv.py`): the owner's brief: an old-TV filter to render videos, some subtle, some grainy,
  some with interference or static, "very professional"; then "no frames, no fisheye, only the effect, a well made VHS or that old
  grainy style". So it always covers the whole frame: no curvature, corners, TV body, reflections or 4:3 bars (they were built and
  removed; don't bring them back unasked). Nothing is an overlay: the picture goes through the real chain. ENTRA (picture at the
  signal's size: 480 lines on the short side x 1.178 samples per line-width; grade, film weave / dust / scratches / grain; Motion holds
  it at 8-24 fps) -> COLA (tube-camera comet tails) -> LINEA (one RGBA32F texel per line: x shift, source row, extra noise, lost colour:
  jitter, wave, top hook, tears, roll, head switching, tracking band, scramble) -> CODIFICA (r = light, g = colour modulated on a
  carrier of 4 samples per cycle, half a cycle later each line and field) -> AIRE (ghost, snow, herringbone, sparks, dropouts, tape
  streaks; b = colour burst left, so static is grey) -> DECODIFICA (gaussian FIRs that never separate light and colour completely: dot
  crawl, rainbows, colour bleed and delay, edges, ringing, stained colour noise) -> QUEDA (afterglow) -> HALO -> TUBO (beam lines,
  phosphor mask as band-limited cosines, glow, power-off collapse, soft shoulder). Detail = Film runs the same chain at up to 1080
  lines, so film looks keep detail and a fine grain (grain size stays in 480-line units). A line shifted less than 0.13 mirrors the edge
  (no black border); only lines that lost their sync show the black between them. All noise comes from the timeline (Noise/s steps,
  Seed): renders repeat exactly and 4K looks like the preview. Damage scales the keys in `DANOS`; Zap / Bursts (`_rafaga`, one per slot,
  hashed) add snow, tears, roll and colour loss. `LOOKS` over `PATRON` with the `_CINTA` / `_CINE` / `_MONO` bases, loaded at the next cook
  like Video Synth's. On-screen text (5x7 letters, `_F`) enters the signal before the noise, so it is worn like the rest. In GLSL
  never write `step(0, d)*exp(-d/l)`: for d far below 0 it is 0 x inf = NaN (black lines); clamp d first.
- **Glitch** (`fx.glitch`, `nodes/fx/glitch.py`): the owner: "glitches for my videos, with a pulse, or let me decide it, constant or now and
  then, and changing; very good ones, with detail"; then "like the other filters: several kinds of glitch, and I choose beat, per second...". So
  Look = the glitch (19 single ones, then 8 "Mix:" ones that bring another kind on every hit) and Pulse, next to it, = when. Two halves. (1) The
  director (CPU): `_golpe` = (hit number, strength, age) from Pulse (constant, Rate per second, beat, kick, now and then, by hand; Hit works in all
  of them) and Envelope / Chance / Between; `_elenco` = which kinds play in that hit (weights in the Mix page, a shuffled bag, Layers at once);
  Auto Looks (`_reparte`) deals the single looks every N hits through `q()`, without touching the knobs, like Video Synth's. (2)
  Twelve kinds, one shader each, chained in the order of `CLASES`, always made of the video's own pixels: mosh (MOV_SRC = block motion by
  three-step search on a small luma, 16 px blocks; MOSH_SRC = the codec's arithmetic, warp the broken picture + quantized residual, started from
  an older frame; moving blocks drag their neighbours and lost vectors melt still areas; bloom = the first motion held), codec (misread blocks,
  intra prediction without data, DCT patterns, wrong chroma), jpeg (block shifts and DC drift that accumulate in reading order), orden (a real
  pixel sort: stretches numbered by a running sum, key = 2 x number + light, bitonic sort of 1024-sample lines in 55 passes), estira, corte (four
  scales), tiempo and rastro (six older frames, one every 0.13 s, `_gl_ant*`), cuadros (quadtree on mipmaps), memoria (wrong stride + channel
  order), planos (11-tap spectrum), bits (xor with x^y, ordered dither, shifts). Where / Focus: `uMapa.b` says where glitches bite (movement,
  lights, darks, detail), so they belong to the picture. Between hits the video passes untouched and nothing but the frame history runs. Sizes
  are in 1080p pixels, everything is hashed from the hit number, Seed and the timeline: renders repeat. `LOOKS` never touch the pulse.
  The pixel sort is the heavy one (about 70 passes at 1024x720, only while it plays; 1080 lines offline).
- **The pulse** (`nodes/fx/_pulso.py`, `PulsoMixin`): WHEN an effect hits, shared by Glitch and RGB Corrupt (Pulse, Beats, Rate, Every, Length,
  Hit, Envelope, Chance, Between, Audio page, Auto Looks, `q()`, `aplica_look()`). A new effect with a pulse uses it: see its docstring.
- **RGB Corrupt** (`fx.rgb_corrupto`, `nodes/fx/rgb_corrupto.py`): the owner, after a Lain edit of his: "a filter that corrupts the RGB like that
  video, that goes negative, glitchcore colours, broken; I'll mix it with Glitch and Old TV". So it touches colour, not shapes. Measured on the
  clip: the light survives while the colour jumps to another state every 1-4 frames (one channel nearly dies, or channels mix), with clean frames
  in between; bands of red / green / black gathered in one zone; combed edges; burnt whites. `canon()` = a lost gun as a burnt gradient (darks
  sink, middles take the gun's colour, lights spill to white): plain channel gains looked flat and digital. `rompe()` = one state of the damage
  picked by an id (crossed, hue slip, solarize, lost gun, negative; the negative is whole or nothing, half of it is grey). Bands = a noise that
  only depends on the line walks through the palette's five states (`PALETAS`), over the tape's smeared colour (`BAJA_SRC`), plus a few hard ones;
  hard bands alone looked like a barcode. Speed = steps per second, Hold = how often a step keeps the last state (`_estado`). Default pulse =
  Constant. Its flashing is strong: keep the warning in HELP.
- **God Rays** (`top.rayos`, `tops/rayos.py`): screen-space volumetric light scattering. Bright pass at half res
  (Threshold/Softness; Colored Only weights by saturation so gray highlights don't cast rays), two radial passes
  towards Light Position (32 steps over Length with Decay, then 32 over Length/16 to fill the gaps, random start
  per pixel: no bands), added on the full-res input. The Particle Sheet demo puts it right after render1.
- `P(..., kind "file", save=True)`: the "..." button opens a Save dialog (files to write).
- **Number sliders** (`parametros.deslizador`): drag changes the value; a click without dragging opens the
  field to type any number (outside the slider range too, nothing clamps it); Enter accepts, Esc cancels.
  State: `App._clic_valor` / `App._escribir_valor`; the text mode is opened with `set_keyboard_focus_here()`.
- **ShaderTOP cache** (`_base.ShaderTOP._clave_cache`): a ShaderTOP draws only when its uniforms, size,
  format, sampler or input versions change (`_version` goes up each time it draws). It always draws if its
  SRC uses `uTDTime` or if any input is not a ShaderTOP (videos, feedback, render, Null/Switch...). So
  still Ramps and their Reorders cost nothing per frame. A ShaderTOP whose image depends on anything else
  (a texture bound by hand, a global) must use uTDTime or override `_clave_cache`.
- **Master FX** (Ableton-like effect chain). An effect with many knobs sets `PAGINAS_RACK = True` (see Sand). Effects live in `graph.fx` (a list, NOT in
  `graph.nodes`, so they never show in the canvas). The chain is inserted after `graph.fuente_fx()`:
  the node whose id is `graph.fx_fuente` (saved, undoable; None or a deleted node = screen 1's Out).
  `graph.cook()` runs `cook_fx()` right after cooking that node. **Read other nodes' images through
  `graph.tex_de(node)`**, never `node.output_tex()` (Node.input_tex already does): it returns the rack's
  output for the source node. FXBase.input_tex reads the source's own image. ShaderTOP's cache treats a
  source with active FX as always changing (`graph.con_fx`).
  API: `graph.add_fx(type_id, index=None)`, `remove_fx(fx)`, `move_fx(fx, delta)`; saved under `"fx"` in
  the project and in undo snapshots (`_cargar_fx` keeps the same objects when ids match). Use
  `App.en_proyecto(node)` (network node or fx) instead of `node in graph.nodes.values()`.
  **Adding an effect = one file** in `sulfur/nodes/fx/` with an `@register` class based on `FXBase`
  (`CAT = "FX"`, ORDER ≥ 600). FXBase adds On (`activo`) and Dry/Wet (`mezcla`, its own mix pass), is never
  cached (it always draws, so time-based glitches move), and passes the input through when off. One pass of
  SRC by default; effects with several passes or their own buffers override `procesar()` (see Portal). With
  Output Resolution = Use Input an effect never processes more pixels than the project (same aspect): a
  13 MP photo on a 1080p project is processed at ~1080p. Every
  float/int parameter becomes a knob, in the order of the class's `KNOBS` list (param keys); menus and
  bools go to the controls on the right, in as many columns as needed to fit the device's height. Effects also show in the right panel when their device is
  selected (`seleccionar_fx`; it sets `_seleccionar = []` to clear the canvas selection).
  Knobs (`rack.perilla`): drag up/down (Shift = fine), click without dragging = type any value, double-click
  = default, mouse wheel = step; the arc is bipolar when the range crosses 0, yellow when an expression or
  animation drives it (then dragging does nothing). imgui-bundle: `path_stroke(col, flags, thickness)` takes
  flags 2nd, so always pass `thickness=` by keyword.
- **Which Out** goes to the screen: `graph.out_vivo` (an Out's id; saved, undoable, recorded in takes; None = the lowest
  Order, internal key `pantalla`). Read it with `graph.out_pantalla()` / `graph.out_tex()` (projector, viewer with nothing
  selected). `App.poner_en_pantalla(n)` changes it, live and without reopening the projector window: Output menu, status bar
  (two or more Outs), the little screen icon on the node, its right-click menu and its panel (`panel_out`, also Full screen /
  Export / Take). The rack's automatic source stays on the first Out on purpose: switching screens must not move the effects.
  `Exportacion(nodo=...)` takes an Out or a Movie File Out (`fuente()`, by id every frame); a take with no node films what
  is on the screen, switches included.
- **Takes** (play live, then render the same performance in 4K; the owner: "exportar en 4K pero moviendo cosas y jugando
  con el sistema"). Export > Perform a take, TAKE in the status bar, F9 (start / stop), or Movie File Out's "Perform a take"
  (`graph.pedido_toma`). `engine/toma.py`: `Grabadora` (= `graph.toma` while recording) rebuilds the live graph from its own
  dict (so both runs start fresh, same `graph.semilla_toma`), then once per frame, after `advance()` and before cooking,
  diffs every node's vals / exprs / anims against a shadow copy, plus keys, buttons, tempo, and a whole snapshot when the
  structure changes (wires, nodes, rack). Undo history and autosave wait until it ends (a take = one undo step). The count-in
  is recorded too and cooked but not written: timeline time is negative there when starting at second 0, and feedbacks and
  particles are already grown at frame 0. `Reproductor` (`repite = True`) performs it on a SECOND `Graph` at the export's
  size and exact fps, so the open project is never touched; `Exportacion(toma=...)` drives it. `_Pista` turns the live frame
  rate's jumps back into lines and softens them (Smooth moves) but keeps lone changes (> 0.15 s apart) as cuts. Checked: at
  equal size, fps and particle counts the re-performed frames equal the live ones (0.00000 mean difference).
  Rules for nodes: press buttons through `graph.pulsar(node, name)`; anything read from outside (controller, camera, a
  future MIDI/OSC/mic) must go through `graph.toma.dato(self, value)` / `cuadro()` like `gamepad.py` and `camara.py`, and a
  seed taken from the clock must use `graph.semilla_toma` first. Known limits: the Feedback node works per frame, so its
  trails change if the live fps was far from the export's; `random()` in expressions is not repeated.
  Takes are saved in Videos/SULFUR/takes (.take = zip with the project, the moves and the webcam's JPEGs).
  Exports write to ffmpeg from a thread (3 frames of queue); "fastest on this PC" (`formato_rapido`) tries NVENC, Quick Sync
  and AMF with a real 4K frame, else x264 veryfast.
- **Neural models** (`engine/neuronal.py`, shared): onnxruntime (`requirements.txt`: onnxruntime-directml on
  Windows = DirectML on the GPU, plain onnxruntime elsewhere). A node file calls `neuronal.registrar(key, file,
  name, url, sha256, correr)` (correr(session, rgb uint8 top-first) -> float32 map) and owns a `Motor` (one
  worker thread per node family): live `pedir()`/`tomar()` (the last result is used meanwhile), offline
  `sincrono()` (exports are exact). Models download once (urllib, sha256 checked) to `%APPDATA%/SULFUR/modelos`
  (or `~/.sulfur/modelos`; `SULFUR_MODELOS` overrides it for tests); failures go to `Motor.fallo` and the node
  falls back (the node's error text says why: `Motor.motivo`). The networks run in a separate worker process PER MOTOR (the person mask never waits behind the
  depth model: that queue was the effects' latency)
  (`engine/trabajador.py`, started by path with python.exe and no window, length-prefixed pickles over stdin/stdout;
  preparing/finishing the arrays stays in SULFUR: `registrar(..., preparar, terminar)`), because DirectML crashed
  inside the NVIDIA D3D driver (nvwgf2umx.dll access violation) on the owner's hybrid laptop and took SULFUR down.
  If the worker dies on the GPU it is restarted on the CPU, `%APPDATA%/SULFUR/neuronal.json` remembers
  {"gpu": false} and the node shows a notice for 10 s (`neuronal.aviso()`); `SULFUR_NEURONAL_CPU=1` forces the
  CPU; `SULFUR_PRUEBA_CAIDA=1` makes the GPU worker crash (tests). The worker logs to `trabajador.log`. If
  onnxruntime is missing (INSTALL.bat not run after updating), `asegurar_onnxruntime` pip-installs it once into
  SULFUR's own Python (no window). SULFUR itself never imports onnxruntime. Download/loading progress shows as the node's error text. Shared GLSL: `COPIA_SRC` (model-size
  8-bit copy to read back with `leer_rgb`), `JBU_SRC` (joint bilateral upsampling, `uNitidez`),
  `TEMPORAL_SRC` (eases flicker, takes big changes at once), `DESENFOQUE_SRC`; `subir_mapa` uploads a map.
- **Remove Background** (`top.quitar_fondo`, `tops/quitar_fondo.py`): person segmentation, Fast = PP-HumanSeg
  2023 (OpenCV Zoo, Apache-2.0, 6 MB, 192x192, a few ms) live, Quality = U²-Net human seg (rembg build,
  Apache-2.0, 176 MB, 320x320, ~1 s) when exporting. The low-res mask -> JBU at full res (uNitidez 60) ->
  temporal -> Choke / Edge Softness -> Transparent (premultiplied alpha) / Color / Blur (quarter-res blurred
  input behind) / Mask Only, Invert. All of it is `Recortador`, reused by the Webcam (`top.camara`): its
  Remove Background toggle runs it on the fitted image into `_sin_fondo` and `output_tex()` returns that.
  `huella.py` skips this node (model download, timing-dependent worker).
- **Particle Image** (`top.particulas_img`, `tops/particulas_imagen.py`; the Master FX `fx.particulas` reuses
  `ParticulasImagenMixin`): one particle per cell of a jittered grid (Particles live, Export Particles offline;
  Point Size is in grid cells, so any count gives the same coverage). Home = the pixel at (uv, nearness x Depth)
  from `Profundidad.mapa` at half res; the person mask (`Recortador`, fondo="mascara") only when Background is
  not Keep (then the depth model runs on the person's box only, `Recortador.caja` -> `mapa(caja=...)`, so a face
  gets all the model's pixels; outside the box nearness is 0); both packed in a half-res field (r = nearness, g = mask). Sim: RGBA32F pos/vel ping-pong, one MRT
  pass through `gpu.run` (3 inputs: pos, vel, field): implicit spring-damper to home, curl (cross of two noise
  gradients), Dissolve frees particles by a fixed random rank (eased freedom in vel.w; free grains rise and
  swirl), Scatter outward, background Disperse. Draw: standalone program, `gl_VertexID` -> texel, color from the
  input at the home uv every frame, perspective size (1 px min, alpha by area), soft sprites additive (energy
  ~ 1/coverage, clamped 0.5-1.6) or Solid (depth-tested discs, own depth renderbuffer); Motion Blur = GL_LINES
  along the velocity; camera orbits the picture (Orbit/Tilt/Sway/Zoom; zoom 1 fills the frame); Bloom (key `bloom`, was
  `glow`; default 0, crisp like the owner's reference) = quarter-res blur added. The field also carries luma (b) and luma high-pass (a). Color: White (default; the owner's Kinect
  reference: white grains lit by normals from depth + luma detail) / Video / Depth (deep blue far -> cyan near) /
  Tint. White = bright plaster: the picture's own luminance, auto-exposed by the subject's mean (mask-weighted, averaged by the
  mipmaps of a 64x32 texture, no read back), x a key light on normals from the depth (compressed gradient, so
  silhouettes don't emboss) x the luma detail (eyes, brows, lips stay readable). Relief = luma detail pushed into depth (a face is not a smooth "balloon/bag"); Edge Spray = grains on depth
  jumps scatter in depth (noisy depth-camera silhouette); Background = Hide (person mask: a crisp Kinect-like
  silhouette; default Keep); Shape adds (depth - its wide blur) x 2 x Shape (FORMA_SRC, blur at 1/8 res), so the
  subject's own relief survives the frame-wide depth normalization; Far Cut fades what is far by nearness; Jitter 0 = scan rows; Edge Cut drops grains on depth jumps; point sizes vary
  0.7-1.3 per grain. Look (key `estilo`, default Depth Camera, so older projects get it too; the owner's Kinect
  reference): stratified grid, one size, every grain drawn exactly at this frame's home (no spring lag; the sim pass
  is skipped while nothing is freed and restarts from the homes when Dissolve/Scatter/Disperse come back), no Edge
  Spray, Edge Cut at least 0.6 (no stretched sheets between near and far), and soft additive splats of at least
  2.6 px whose energy follows the real coverage (several grains per pixel: no salt-and-pepper noise); a soft
  shoulder above 0.8 rolls piled-up grains into white. Free = the older organic springy look.
  Paused = frozen; a jump back or a new count restarts. `huella.py` runs both
  with Depth Off.
- **Vision** (`fx.vision`, `nodes/fx/vision.py`): monocular depth through `engine/profundidad.py`
  (`Profundidad`, its `MOTOR` "Depth"): Fast = MiDaS v2.1 small 256 (MIT, 66 MB,
  blurry, misses small people), Quality = Depth Anything V2 Small dynamic ONNX by fabio-sim (Apache-2.0, 99 MB,
  sharp). Auto = always Quality (Fast made faces smooth "bags"): 364 px tall when exporting, live 196 px, or 154 / 126 if
  Quality measures over 260 / 480 ms. The
  input gets a 14 px mirrored margin (the models invent a bright band at the frame's edges). Live: the last
  result is used while the next frame runs; offline (`graph.offline`): synchronous, so exports are exact.
  Disparity -> nearness by 2/98 percentiles eased over time, NOT clipped at 1 (a clipped flat band at the
  bottom read as upright). GPU: model-size copy (8-bit, read back) -> joint bilateral upsampling to half res
  guided by the full-res colors -> temporal blend that takes big changes at once (no ghost trails) -> signal
  pass (heat/light/density, nearness, subject mask = near AND upright: depth that does not change along the
  height, so the ground is excluded) -> quarter-res glow -> output. Thermal heat = light + skin (YCbCr) +
  Depth x (subject mask, or nearer than the blurred depth), MSX-style edges, palettes, HUD with a 3x5 bitmap
  font (spot temperature, range 16-40 °C). Night vision: tube gain x ABC (mean of the small copy, eased),
  the output reads the input at FULL resolution (the half-res signal only gives depth and glow; reading it made faces
  blurry), red-heavy IR response (skin bright and smooth), IR lamp = falloff by nearness (background sinks into
  murk), 4-key phosphor ramp (green-black -> deep green -> vivid P43 green -> pale green-white, or a cool gray for White;
  the owner asked for a livelier green) instead of a flat neon tint, depth fog, scintillation; halos/mist only with
  Bloom (key `bloom`, default 0: the owner wanted every effect crisp; the old key `brillo` is ignored on load), tube contrast around 0.42 and a 1-exp(-1.6 L) shoulder (no flat blown green), ABC aims at 0.3, phosphor;
  no honeycomb (its sin pattern aliased into diagonal stripes); Tube defaults to None (soft vignette; the owner found the circle ugly). X-ray: thickness =
  blurred subject mask, depth-edge rim. Invert (all modes) is a negative that keeps the effect: night vision
  inverts the intensity inside the phosphor color, thermal swaps the palette (HUD bar too), X-ray and the depth
  map flip. Skin Glow (night vision / X-ray) paints skin white over the effect: YCbCr skin on a 4-tap blurred
  sample, gated by the blurred subject mask (beige walls and wood are skin-colored too). The rack shows only the current mode's knobs and menus
  (`perillas()` / `controles()` overrides). Without onnxruntime/model/internet it falls back to a rough depth
  (`FALSA_SRC`). `huella.py` sets its Depth Model to Off (the worker's timing is not deterministic).
- **Neural models are opt-in** (the owner: "not every project needs them"): every effect and node that can use a
  depth model or the person mask defaults to Off/Keep (Modular FM Shape From = Brightness and Background = Keep;
  Vision and Particle Image/Particles Depth Model = Off, which uses the rough depth from the picture; Particle
  Image Background = Keep). No worker process starts and nothing is downloaded until the user picks a model.
  Saved projects keep their own values.
- Undo snapshots are taken automatically when no widget is active and no mouse button is down
  (`App.registrar_historial`). Anything stored in `node.vals`, `exprs`, `inputs` or `pos` is
  undoable.
