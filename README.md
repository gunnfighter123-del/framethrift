# framethrift

**Path trace only the pixels that changed.** A single-file tool for Blender/Cycles animations.

A GPU renderer spends most of an animation recomputing light it already computed one frame earlier.
framethrift renders a few key frames, moves their pixels to the frames in between using the scene's real geometry,
checks its own work, and path traces only the parts that failed the check.

![Left: every pixel path traced. Right: framethrift.](docs/compare.gif)

```
blender -b scene.blend -P framethrift.py -- --out frames/
```

There is nothing to install besides Blender. The output is PNG frames plus `report.json`, which lists how much of each frame was really rendered and estimates the speedup, so you do not need a second render to see whether it pays off.

## Results

25 frames, 640x360, 64 samples with denoising, 4 CPU cores, Blender 5.2.6. Times include everything the tool does.

| Scene | Full render | framethrift | Speed | Path traced | PSNR vs full render | Two full renders | Optical flow |
|---|---|---|---|---|---|---|---|
| Camera walks through a still room | 296 s | 122 s | **2.4x** | 29% | 51.3 dB (worst 49.6) | 47.8 dB | 42.1 dB (worst 37.0) |
| Twisting character, mirror, swinging lamp | 267 s | 174 s | **1.5x** | 49% | 49.7 dB (worst 45.3) | 51.0 dB | 45.3 dB (worst 43.0) |
| Worst case: nine spinning objects, glass, lightning | 352 s | 359 s | **1.0x** | 100% | rendered in full | 39.1 dB | not compared |

The third scene is there on purpose: almost nothing can be reused. The tool notices, stops trying for a while and renders every frame in full, which costs 2% extra. (The first two rows were measured with the first version; the change since then only affects scenes where reuse keeps failing.)

In the second scene the light keeps moving, and reused areas can be off in brightness between key frames: typically 3 levels out of 255 in the worst spot of a frame, 7 at most. Lower `--threshold` if that matters to you.

- *Two full renders* compares two complete renders that differ only in their noise seed. It is the practical ceiling: scores near it cannot be told apart from ordinary render noise.
- *Optical flow* is the usual shortcut (frames guessed from the images alone, here OpenCV DIS), given as many key frames as framethrift's path tracing budget would buy. RIFE was not tested.
- Quality is measured only on frames that are not key frames.

**Not measured yet: a GPU.** The numbers above are from a CPU. The GPU path has not been run at all yet. On a GPU the fixed cost per render call weighs more, so cheap frames (under a second or so) will probably gain little. If you try it, please open an issue with your `report.json`.

## How it works

1. **Visibility buffer.** One sample per pixel stores a triangle number and the position inside it. That gives the exact surface point behind every pixel, and where the same point was in the key frames, also for deforming meshes.
2. **Reuse.** The colour is read from the key frame before and the key frame after, and blended.
3. **Self-check.** A block of 16x16 pixels is rejected when
   - its surface was hidden or outside the picture in both key frames,
   - the two key frames disagree about its detail (reflections, glass, shadow edges),
   - or it does not match the *audit*, a quarter-resolution render of the real frame. This is what catches things neither key frame knows about, such as a lightning flash.
4. **Repair.** Rejected blocks are grouped into rectangles and path traced at full quality. If that would cost more than 60% of a frame, the frame is rendered in full and becomes a new key frame. If that keeps happening, the tool renders plain full frames for a while before it tries again.

## When it helps, and when it does not

| Good fit | Poor fit |
|---|---|
| Interiors, slow or medium camera moves | Everything on screen moves or spins |
| Expensive frames (many samples, slow light paths) | Frames that already render in about a second |
| Few moving characters | Large mirrors, glass or water filling the picture |

Not supported: EEVEE, motion blur, compositor nodes, render passes (only the final image is written), render regions.
Hair, particles drawn as curves, and volumes are not in the visibility buffer; only the self-check protects them. Look at the result before you trust it with those.

## Options

| Option | Default | Meaning |
|---|---|---|
| `--start`, `--end` | scene range | frames to render |
| `--stride` | 12 | longest distance between key frames |
| `--threshold` | 0.05 | error that triggers a repair, lower is stricter |
| `--audit` | 4 | audit at 1/N resolution, 0 turns it off |
| `--split` | 0.6 | repair cost at which a frame is rendered in full instead |
| `--resume` | off | continue an interrupted render in the same folder; refuses if the settings changed |
| `--cycles-device` | from the file | passed to Blender, for example `OPTIX` |

## Reproduce the numbers

```
pip install bpy opencv-python-headless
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
