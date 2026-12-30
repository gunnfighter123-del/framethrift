# framethrift

**Path trace only the pixels that changed.** For Blender/Cycles animations, from the command line or from a panel in Blender.

A GPU renderer spends most of an animation recomputing light it already computed one frame earlier.
framethrift renders a few key frames, moves their pixels to the frames in between using the scene's real geometry,
checks its own work, and path traces only the parts that failed the check.

![Left: every pixel path traced. Right: framethrift.](docs/compare.gif)

```
blender -b scene.blend -P framethrift.py -- --out frames/
```

There is nothing to install besides Blender. If you prefer buttons, use the [add-on](addon/README.md) ([download](https://github.com/gunnfighter123-del/framethrift/raw/main/download/framethrift-1.4.0.zip)). It has been tried on Linux only so far, not on Windows or macOS. The output is PNG frames (or [EXR](#options)) plus `report.json`, which lists how much of each frame was really rendered and estimates the speedup, so you do not need a second render to see whether it pays off.

## Results

### On a GPU

RTX 3060, OptiX, Windows, Blender 4.5.10, 25 frames at 1920x1080. One run each, measured with version 1.0. A later version, 1.3.1, was timed on this card in one heavy film shot (24 frames, 1.5 million triangles): it reused nothing and was slower than plain Cycles (0.74x). 1.4.0 removes the likely reason, but has not been timed on a GPU yet. Both sides denoise on the GPU. Times include everything the tool does.

| Scene | Samples | Full render | framethrift | Speed | Path traced | PSNR vs full render | Two full renders |
|---|---|---|---|---|---|---|---|
| Camera walks through a still room | 128 | 201 s | 81 s | **2.5x** | 15% | 51.4 dB (worst 50.2) | 53.1 dB |
| Twisting character, mirror, swinging lamp | 128 | 201 s | 111 s | **1.8x** | 24% | 44.9 dB (worst 42.2) | 55.1 dB |
| Camera walks through a still room | 32 | 84 s | 52 s | **1.6x** | 16% | 51.2 dB (worst 50.0) | 51.6 dB |

The cheaper the frame, the smaller the gain, because finding the reusable pixels takes about half a second per frame at this size whatever the sample count.

**Check your denoiser.** With no GPU chosen in *Edit > Preferences > System*, Blender denoises on the CPU even when `--cycles-device` puts the path tracing on the GPU. Here that made a plain render take 375 s instead of 201 s. framethrift moves denoising to the GPU by itself, for its own process only.

### On a CPU

25 frames, 640x360, 64 samples with denoising, 4 CPU cores, Blender 5.2.6. One run each, measured with version 1.0. An independent run of the first scene on another computer gave 3.3x. Times include everything the tool does.

| Scene | Full render | framethrift | Speed | Path traced | PSNR vs full render | Two full renders | Optical flow |
|---|---|---|---|---|---|---|---|
| Camera walks through a still room | 296 s | 89 s | **3.4x** | 19% | 48.5 dB (worst 46.3) | 47.8 dB | 39.0 dB (worst 36.1) |
| Twisting character, mirror, swinging lamp | 267 s | 126 s | **2.1x** | 32% | 44.7 dB (worst 41.4) | 51.0 dB | 42.9 dB (worst 39.5) |
| Worst case: nine spinning objects, glass, lightning | 352 s | 310 s | **1.1x** | 79% | 48.1 dB (worst 46.8) | 39.1 dB | 29.8 dB (worst 17.0) |

- *Two full renders* compares two complete renders that differ only in their noise seed. It shows how much ordinary render noise alone changes the picture. The second scene stays below it: the light keeps moving there, and reused areas lag a little in brightness. Lower `--threshold` if that matters to you.
- *Optical flow* is the usual shortcut (frames guessed from the images alone, here OpenCV DIS), given as many key frames as framethrift's path tracing budget would buy. RIFE was not tested.
- Quality is measured only on frames that are not key frames. framethrift and the full render use the same noise seed, here and in the GPU table, so repaired pixels are compared with nearly the same samples. That flatters the PSNR, while *two full renders* have different noise. Read the two columns as a rough guide, not as a contest.
- Six more scenes at 480x270, 64 samples, 25 frames, on another computer, each a room with a moving camera and one difficult thing in it: nothing difficult 3.3x, a television showing static 3.1x, glass 2.3x (2.4x with 1.1), hair 2.1x, a flickering lamp and a torch 1.1x, a cloud of 160 glowing and dusty particles 1.0x, which became 2.6x with 1.3 (see step 6 below).

We also use it on a short film of our own: vertical 720x1280, 12 samples, characters, depth of field, three shots of 13 frames on the same CPU. Those took 1.6x, 1.9x and 2.9x less time. Another shot, a hard cut followed by a running figure, gained nothing (1.0x, measured at 360x640 with a slightly older version).

**Would fewer samples not do the same?** Often, yes. Try that first. We compared framethrift with a full render whose sample count was cut until it took the same time, and judged both against an independent render with many more samples and another noise seed.

| 480x270, 64 samples, denoised, CPU | framethrift | Fewer samples, same time | All 64 samples |
|---|---|---|---|
| Television showing static | **50.0 dB** | 47.1 dB | 50.9 dB |
| 160 floating sparks and dust motes | **44.1 dB** | 39.7 dB | 42.6 dB |
| Still room | **46.6 dB** | 46.0 dB | 47.9 dB |
| Mirror | 43.8 dB | 43.6 dB | 44.9 dB |
| Glass | 43.6 dB | 43.5 dB | 44.7 dB |
| Hair | 46.4 dB | 46.8 dB | 48.5 dB |
| Flickering lamp and a torch | 47.8 dB | **48.6 dB** | 48.8 dB |

One run and six frames per scene; differences below about 0.4 dB mean nothing here. So: clearly better in three scenes, a tie in three, worse under flickering light. Measured with 1.1, the still room with 1.2, the particles with 1.3. In the mirror scene framethrift left far fewer visible blotches (0.09% of 8x8 blocks against 0.63%). In the tie scenes the picture with fewer samples flickered slightly less from frame to frame. The program was tuned on the still room, glass, hair and particles; the other three were only measured. For hair, `--threshold 0.035` brought the result level (47.0 against 47.0 dB) at 2.0x instead of 2.2x. Dithering was off on both sides.

The particle result depends on the scene. Another tester built two more. Sparks spraying from a grinder: 2.4x, and 37.8 dB against 34.8 dB for fewer samples in the same time and 36.1 dB for all 64 samples. 400 reflecting snowflakes in a night street, with a fast camera and depth of field: only 1.2x to 1.3x, and about as good as fewer samples in the same time (40.2 against 40.5 dB; our own run gave 40.3 dB for both), with a worse worst spot.

With few samples the balance is better. Three shots of our own film, 720x1280, 12 samples, one run each, four frames per shot, measured with 1.0.1 against an independent 128-sample render:

| Shot | Speed | framethrift 1.0.1 | Fewer samples, same time | All 12 samples |
|---|---|---|---|---|
| Desk | 1.8x | **40.1 dB** | 37.8 dB | 39.9 dB |
| Moving hands | 1.6x | 37.8 dB | 37.4 dB | 39.1 dB |
| Quiet third shot | 2.8x | **42.5 dB** | 39.4 dB | 42.4 dB |

We have not made these comparisons on a GPU.

## How it works

1. **Visibility buffer.** For every pixel: which triangle it shows, and where inside that triangle. That gives the exact surface point behind the pixel, and where the same point was in the key frames, also for deforming meshes. A small C rasteriser does this in about a tenth of a second for 600,000 triangles. Without it, a 1-sample Cycles render does the same job in about two seconds.
2. **Reuse.** The colour is read from the key frame before and the key frame after, and blended.
   - *Outlines.* An edge moves by a fraction of a pixel, so its old pixels do not fit. Edges are drawn again from the geometry with the colours of the surfaces on both sides, but only where the same recipe reproduces the key frames themselves, and not in shots that are mostly out of focus.
   - *Glass.* What one sees through a window moves with the things behind it. Leaves, hair and other cards with a drawn outline do not count as windows. Both possibilities are tried, and the one on which the key frames agree better is taken. Where that would lose a highlight on the glass, the spot is path traced.
   - *Blurred edges.* The soft edge of a thing in front lies on the wall behind it, but does not move with the wall. Such pixels are not reused.
   - *Light.* Where only one key frame saw a surface, the colour also carries the light of that moment. The audit below shows how bright the surface is now, and the mean difference over the same object nearby is made up for.
3. **Self-check.** A cell of 8x8 pixels is rejected when
   - its surface was hidden or outside the picture in both key frames,
   - the two key frames disagree about its detail (reflections, glass, shadow edges),
   - or it does not match the *audit*, a quarter-resolution render of the real frame. This is what catches things neither key frame knows about, such as a lightning flash. A small render also differs from a large one because of noise and denoising. How much is measured on the key frames, where the right answer is known, so that noise is not taken for an error.
4. **Repair.** Rejected cells are usually scattered all over the picture, and one render call per spot would be slow. So framethrift puts a black sheet with holes in front of the lens. A camera ray that hits the sheet ends there and costs next to nothing; the holes are path traced at full quality. One render call, however scattered the holes are. The sheet is invisible to every other ray, and with depth of field it is placed where it is still sharp.
5. **Knowing when to stop.** If more than half of a frame needs path tracing, or if checking and repairing would take longer than rendering, the frame is rendered in full and becomes a new key frame. If that keeps happening, the tool renders plain full frames for a while before it tries again.

6. **Dust, sparks, snow.** Objects that are many, small and moving are recognised before the first frame. They are left out of the picture, but still light it and cast shadows, and are then rendered alone for every frame, cut out by whatever stands in front of them, and laid over. Empty pixels cost next to nothing. These specks are not denoised but get four times the samples, which is why the particle scene above beats a full render. This is not done when the scene contains fog or smoke, or when the specks are made of glass.

## Motion blur

Motion blur works, without any option: switch it on in the scene. The key frames are then rendered sharp, and every output frame is exposed like film. For up to 64 moments while the shutter is open the real geometry says which surface each pixel sees, the key frames say what colour it has, and the moments are averaged. The audit and the repairs are Cycles renders with motion blur, so moving shadows and reflections are still caught.

Same setup as the CPU table above, shutter 0.5. Speed is the tool's own estimate, from the three sharp full frames in the same run.

| Scene | framethrift | Speed | Path traced | PSNR vs full render with motion blur | Two full renders |
|---|---|---|---|---|---|
| Running character, spinning blade, still camera | 118 s | **2.5x** | 18% | 53.5 dB (worst 51.5) | 47.8 dB |
| Fast camera turn | 105 s | **2.9x** | 17% | 48.9 dB (worst 46.7) | 47.7 dB |
| Camera walks through a still room | 94 s | **3.1x** | 15% | 50.9 dB (worst 47.4) | 47.6 dB |
| Twisting character, mirror, swinging lamp | 165 s | **1.7x** | 30% | 48.5 dB (worst 41.4) | 50.3 dB |
| Worst case: nine spinning objects, glass, lightning | 406 s | **1.1x** | 77% | worst 40.6 dB | 39.4 dB |

Quality is measured on every third frame, with the same noise seed for framethrift and the full render. Two cheaper ways, on the first two scenes: Blender's Vector Blur node on a sharp full render reached 48.0 and 46.1 dB (worst 44.8 and 43.1), and full renders with motion blur and so few samples that they take as long as framethrift reached 46.9 and 46.2 dB.

The sharp key frames are extra renders. Where nothing can be reused, every attempt costs two of them before the tool gives up for the next 48 frames, so a hopeless 25-frame shot can take about 10% longer than a plain render.

Limits: needs the compiled library (without it, and with rolling shutter or simulation nodes, every frame is rendered in full). Not available together with a `seek` function. A streak left by something only a pixel or two wide and much brighter than white can come out up to a pixel too narrow. The speed estimate in `report.json` is rougher with motion blur, because the key frames it is based on are sharp. Not measured on a GPU yet.

## When it helps, and when it does not

| Good fit | Poor fit |
|---|---|
| Interiors, slow or medium camera moves | Everything on screen moves or spins |
| Expensive frames (many samples, slow light paths) | Frames that already render in about a second |
| Few moving characters | Large mirrors, glass or water filling the picture |
| | Smoke, clouds and other volumes with structure: their area is always path traced, so a room full of smoke gains nothing |

Not supported, and refused with a message: EEVEE, compositor nodes, the video sequencer, panoramic cameras, stereoscopy, burned-in metadata, and simulations that are not baked (frames are not rendered in order).
Only the final image is written, no render passes. Render regions are ignored.

Hair, even fog and real displacement are not in the visibility buffer; only the self-check protects them. In our tests it caught them, at the price of more path tracing. Simulation nodes are played once from the start before rendering.

**Known limit.** Small, faint changes that appear only between two key frames can be missed, such as the soft shadow of a small object that pops up for a few frames, or the glow at the edge of a spark. `--threshold 0.025` caught both in our tests, at the price of a few percent more path tracing.

## Options

| Option | Default | Meaning |
|---|---|---|
| `--start`, `--end` | scene range | frames to render |
| `--stride` | 12 | longest distance between key frames |
| `--threshold` | 0.05 | error that triggers a repair, lower is stricter |
| `--audit` | 4 | audit at 1/N resolution, 0 turns it off |
| `--split` | 0.5 | share of the frame that needs path tracing at which it is rendered in full instead |
| `--exr` | off | write linear half float EXR instead of PNG. If the mist pass is on in the view layer, it is in the file too and costs no extra render |
| `--resume` | off | continue an interrupted render in the same folder; refuses if the settings changed |
| `--cycles-device` | from the file | passed to Blender, for example `OPTIX` |

## From Python

Scenes that are animated by a script instead of keyframes pass a function that sets the scene up for a frame:

```python
import framethrift
framethrift.main(["--out", "frames", "--start", "1", "--end", "48"], seek=lambda frame: my_scene.pose(frame / 24))
```

## Tests

```
python -m unittest discover tests        # needs pip install bpy; about six minutes
```

`tests/test_core.py` checks the arithmetic, including that the C code and the numpy code agree. `tests/test_render.py` renders 42 small scenes both ways and compares every frame: shadows, a one-frame flash, glass, fog, depth of field, orthographic and shifted cameras, cuts, instances, simulations, resuming. `tests/test_render_motion.py` does the same with motion blur.

## The compiled part

`native/core.c` holds the per-pixel loops, in about 300 lines of C. The folder also holds binaries for Windows and Linux (x64) and macOS (x64, arm64), so you do not need a compiler. `native/build.sh` rebuilds all of them with `pip install ziglang`. If the binary cannot be loaded, or with `FRAMETHRIFT_NATIVE=0`, numpy and Cycles do the same work, only slower. The macOS binaries have never been run.

## Reproduce the numbers

```
pip install bpy opencv-python-headless
# on a GPU, everything in one command:
blender -b -P bench/gpu.py -- out --size 1920 --samples 128 --device OPTIX

# where the time of one frame goes:
blender -b scene.blend -P bench/profile.py -- --cycles-device OPTIX

# step by step:
blender -b -P bench/scenes.py -- scenes/
blender -b scenes/walk.blend -P framethrift.py -- --out out/walk
blender -b scenes/walk.blend -P bench/reference.py -- ref/walk 0
blender -b scenes/walk.blend -P bench/reference.py -- seed/walk 7 6
python bench/compare.py out/walk ref/walk seed/walk --video walk.mp4
```

## Prior work

The ingredients are known. Reusing pixels between frames is described in [Image-Based Bidirectional Scene Reprojection](https://hhoppe.com/bireproj.pdf) (Yang et al.), and learned interpolation for rendered animation in [Neural Frame Interpolation for Rendered Content](https://studios.disneyresearch.com/app/uploads/2021/10/Neural-Frame-Interpolation-for-Rendered-Content.pdf) (Disney Research). framethrift packages the idea for stock Blender and adds the audit and the selective re-render, so that errors are repaired instead of shipped. We do not claim to be first.

## License

GPL-2.0-or-later, like Blender.
