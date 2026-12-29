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

## First tour on the RTX 3060

1920x1080, Blender 4.5.10, OptiX, 15 values per line unless noted, medians in seconds. At commit 761f138, before subdivision levels were matched.

| | walk | mirror |
|---|---|---|
| start, sync, BVH (64x36, 1 sample) | 0.005 | 0.017 |
| 1 sample, no denoising | 0.106 | 0.115 |
| 1 sample, denoised | 0.353 | 0.364 |
| the same, EXR written | 0.414 | 0.421 |
| EXR read | 0.026 | 0.024 |
| PNG | 0.128 | 0.124 |
| 32 samples, denoised | 2.882 | 2.817 |
| framethrift 1.0: audit | 0.528 | 0.547 |
| framethrift 1.0: repair with nothing to repair | 0.743 | 0.852 |

The 1.8 s of fixed cost extrapolated from 32 and 128 samples is not there: samples are not equally expensive. Adaptive sampling is
the likely reason, not checked. The scenes have 1,316 and 1,328 triangles, so sync and BVH say nothing about large scenes.

V2 on walk with f/1.4, one run: 25 frames in 25.8 s from start to end, 3 views of 128 samples (23.0 s in Cycles), 59 ms per output frame (worst 61),
3.2 GB of VRAM in use on the whole card. Raw frames were written, no video encoded. Quality at this size is not measured.
A first start compiles the kernels, about 45 s once. Highest temperature 83 degrees, during the cost run on mirror. chaos was not run.

## Not handled

Motion blur, hair, volumes, displacement, transparency, objects that appear or change their number of faces, a material that
changes on an object that stays the same. There is no audit of the finished frame: something that happens only between two
views and that they agree about is missed.

## Next

1. Finish `v2/bench/tour1.json` (only cost-chaos is left; finished jobs are skipped).
2. Same scenes on the card at 1080p: V2, framethrift 1.0 and full renders against 1024 samples, at least 49 frames.
3. ColorVideoVDP (needs PyTorch), motion blur, an audit.
