# framethrift

**Path trace only the pixels that changed.** For Blender/Cycles animations, from the command line or from a panel in Blender.

A GPU renderer spends most of an animation recomputing light it already computed one frame earlier.
framethrift renders a few key frames, moves their pixels to the frames in between using the scene's real geometry,
checks its own work, and path traces only the parts that failed the check.

![Left: every pixel path traced. Right: framethrift.](docs/compare.gif)

```
blender -b scene.blend -P framethrift.py -- --out frames/
```

There is nothing to install besides Blender. If you prefer buttons, use the [add-on](addon/README.md). The output is PNG frames plus `report.json`, which lists how much of each frame was really rendered and estimates the speedup, so you do not need a second render to see whether it pays off.

## Results

@@RESULTS@@

## How it works

1. **Visibility buffer.** For every pixel: which triangle it shows, and where inside that triangle. That gives the exact surface point behind the pixel, and where the same point was in the key frames, also for deforming meshes. A small C rasteriser does this in about a tenth of a second for 600,000 triangles. Without it, a 1-sample Cycles render does the same job in about two seconds.
2. **Reuse.** The colour is read from the key frame before and the key frame after, and blended.
3. **Self-check.** A cell of 8x8 pixels is rejected when
   - its surface was hidden or outside the picture in both key frames,
   - the two key frames disagree about its detail (reflections, glass, shadow edges),
   - or it does not match the *audit*, a quarter-resolution render of the real frame. This is what catches things neither key frame knows about, such as a lightning flash. A small render also differs from a large one because of noise and denoising. How much is measured on the key frames, where the right answer is known, so that noise is not taken for an error.
4. **Repair.** Rejected cells are usually scattered all over the picture, and one render call per spot would be slow. So framethrift puts a black sheet with holes in front of the lens. A camera ray that hits the sheet ends there and costs next to nothing; the holes are path traced at full quality. One render call, however scattered the holes are. The sheet is invisible to every other ray, and with depth of field it is placed where it is still sharp.
5. **Knowing when to stop.** If more than half of a frame needs path tracing, or if checking and repairing would take longer than rendering, the frame is rendered in full and becomes a new key frame. If that keeps happening, the tool renders plain full frames for a while before it tries again.

## When it helps, and when it does not

| Good fit | Poor fit |
|---|---|
| Interiors, slow or medium camera moves | Everything on screen moves or spins |
| Expensive frames (many samples, slow light paths) | Frames that already render in about a second |
| Few moving characters | Large mirrors, glass or water filling the picture |

Not supported, and refused with a message: EEVEE, motion blur, compositor nodes, the video sequencer, panoramic cameras, stereoscopy, burned-in metadata, and simulations that are not baked (frames are not rendered in order).
Only the final image is written, no render passes. Render regions are ignored.

Hair, volumes and real displacement are not in the visibility buffer; only the self-check protects them. In our tests it caught them, at the price of more path tracing. Simulation nodes are not checked: bake them yourself.

## Options

| Option | Default | Meaning |
|---|---|---|
| `--start`, `--end` | scene range | frames to render |
| `--stride` | 12 | longest distance between key frames |
| `--threshold` | 0.05 | error that triggers a repair, lower is stricter |
| `--audit` | 4 | audit at 1/N resolution, 0 turns it off |
| `--split` | 0.5 | share of the frame that needs path tracing at which it is rendered in full instead |
| `--resume` | off | continue an interrupted render in the same folder; refuses if the settings changed |
| `--cycles-device` | from the file | passed to Blender, for example `OPTIX` |

## From Python

Scenes that are animated by a script instead of keyframes pass a function that sets the scene up for a frame:

```python
import framethrift
framethrift.main(["--out", "frames", "--start", "1", "--end", "48"], seek=lambda frame: my_scene.pose(frame / 24))
```

## The compiled part

`native/core.c` holds the per-pixel loops, in about 100 lines of C. The folder also holds binaries for Windows and Linux (x64) and macOS (x64, arm64), so you do not need a compiler. `native/build.sh` rebuilds all of them with `pip install ziglang`. If the binary cannot be loaded, or with `FRAMETHRIFT_NATIVE=0`, numpy and Cycles do the same work, only slower. The macOS binaries have never been run.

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
