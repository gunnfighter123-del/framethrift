# framethrift for Blender

Renders the animation of the open scene with framethrift, from a panel. No command line.

![The panel while rendering, when finished, and with settings it cannot handle](docs/panel.png)

## Install

Needs Blender 4.5 or newer.

1. Download [framethrift-1.2.1.zip](https://github.com/gunnfighter123-del/framethrift/raw/main/download/framethrift-1.2.1.zip). Do not unpack it.
2. In Blender: *Edit > Preferences > Add-ons*, the small arrow at the top right, *Install from Disk...*, pick the zip.
   Dragging the zip into the Blender window works as well.
3. The panel is in the *Render* tab of the properties, and in the sidebar of the 3D view (press **N**), tab *framethrift*.

## Use

- **Render Animation** renders the frame range in a second, invisible Blender. You can keep working.
- **Stop** keeps the finished frames. **Continue** renders the missing ones, also after closing or crashing Blender.
  It uses the scene as it was when you pressed *Render Animation*; later changes need *Start Over*.
- The frames are 8-bit PNG images in a folder next to the .blend file, unless you choose another one.
- At the end the panel shows the time, the estimated speed against a normal render, and says so when nothing was gained.
  The estimate needs three full frames in one go, so short or often interrupted renders show none.

The animation has to be in the .blend file: keyframes, drivers, modifiers, baked caches. A scene that an outside Python script
moves from frame to frame cannot be rendered from the panel.

Closing Blender stops the render. The add-on never overwrites images it did not make.

## What it refuses

The panel explains the problem, and has a button to change the setting where there is one:
other render engines, compositor nodes, video sequencer strips, burned-in metadata, stereoscopy,
panoramic and other special cameras, a missing camera, unbaked physics, physics baked to a disk cache.

It warns, but renders, with: render regions, frame step, Freestyle, output formats other than 8-bit PNG.

## Tested

On Linux: Blender 5.3.1 with mouse clicks in the real window, Blender 5.1.1 and 4.5.3 without a window,
each also with motion blur. CPU only.
Not tested yet: Windows, macOS, rendering on a GPU. The interface is in English and Turkish.

## For developers

`framethrift/core/` holds unmodified copies of `framethrift.py`, `motionblur.py` and `native/`. Update them with `build.sh`, which also builds the zip.

    ./build.sh ../path/to/framethrift /path/to/blender
    python3 tests/test_job.py                                    # no Blender needed
    blender -b scene.blend -P tests/in_blender.py                # Cycles scene with a camera and a mesh, add-on installed
