# framethrift V2 (prototype)

Work in progress on the branch `v2-hybrid`. The stable tool is `framethrift.py` and is not touched by this folder.

Cycles path traces a few sharp views without depth of field. They stay in GPU memory. Every output frame then shoots only
visibility rays, through the lens and over the pixel, and reads the light from the view that saw the same surface point
(`engine.py`, NVIDIA Warp). `render.py` picks the views: first by newly seen surface, then one more wherever two neighbouring
views disagree about the light.

    pip install --target packages --no-deps warp-lang imageio-ffmpeg
    FT2_PACKAGES=packages blender -b scene.blend -P v2/render.py -- --video out.mp4 --cycles-device OPTIX

## Measured so far

On a cloud CPU only, 480x270, frames with depth of field (f/1.4), against a denoised reference with more samples and another
seed (walk 384, mirror 256). Not a speed measurement. PSNR over 6 consecutive frames, one run each.

| Scene | V2 | Full render, 64 samples | Flicker V2 / full |
|---|---|---|---|
| walk, 4 of 25 frames path traced | 42.6 dB | 47.6 dB | 0.81 / 0.67 |
| mirror, 4 of 6 frames path traced | 43.3 dB | 50.5 dB | 0.80 / 0.56 |

About 92% of the squared error sits around edges. 8, 16 and 32 first lens rays gave 43.3, 43.6 and 43.7 dB; views at 1.5 times
the size gave 43.6 dB. walk was measured before subdivision levels were matched to the render, so it should be measured again.
On the lightning scene (chaos) all 8 of 8 frames became views, so nothing is gained there. Its quality is not measured.

## Not handled

Motion blur, hair, volumes, displacement, transparency, objects that appear or change their number of faces, a material that
changes on an object that stays the same. There is no audit of the finished frame: something that happens only between two
views and that they agree about is missed.

## Next

1. `v2/bench/rtx.py` with `v2/bench/tour1.json`: what a frame costs on the RTX 3060 before the first useful sample, and V2 frame times.
2. Same scenes on the card at 1080p: V2, framethrift 1.0 and full renders against 1024 samples, at least 49 frames.
3. ColorVideoVDP (needs PyTorch), motion blur, an audit.
