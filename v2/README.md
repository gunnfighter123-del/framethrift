# framethrift V2 (prototype)

Work in progress on the branch `v2-hybrid`. The stable tool is `framethrift.py` and is not touched by this folder.

Cycles path traces a few sharp views without depth of field. They stay in GPU memory. Every output frame then shoots only
visibility rays, through the lens and over the pixel, and reads the light from the view that saw the same surface point
(`engine.py`, NVIDIA Warp). `render.py` picks the views: first by newly seen surface, then one more wherever two neighbouring
views disagree about the light.

    pip install --target packages --no-deps warp-lang imageio-ffmpeg
    FT2_PACKAGES=packages blender -b scene.blend -P v2/render.py -- --video out.mp4 --cycles-device OPTIX

Lamps that only change power or colour can be split off with `--plan` (`L = L_off + ratio * (L_on - L_off)`, one more render per
group). Motion blur is taken from the scene. Animation driven by a script: `render.main(argv, seek)`.

## Measured so far

On a cloud CPU only, small pictures, against a denoised reference with more samples and another seed (walk 384, others 256).
Not a speed measurement. One run each.

| Scene | V2 | Full render, 64 samples | Flicker V2 / full |
|---|---|---|---|
| walk, f/1.4, 480x270, 4 of 25 frames path traced | 44.4 dB | 47.6 dB | 0.76 / 0.67 |
| mirror, f/1.4, 4 of 6 | 45.1 dB | 50.5 dB | 0.74 / 0.56 |
| mirror, motion blur, faster head, 3 of 4 | 45.5 dB | 50.4 dB | 0.74 / 0.57 |
| chaos, 8 of 8, so no gain (32 samples: 36.5 dB) | 36.4 dB | | 1.76 / 1.80 at 32 |

Plain Cycles with few samples is the comparison that counts. walk: 1, 2, 4, 8, 12, 16 samples gave 38.0, 40.0, 42.0, 43.4,
44.1, 45.0 dB. V2 took as long on the RTX 3060 as roughly 9 samples would (calculated, 25 frames), so on a one second clip it is
less than 1 dB ahead. On mirror 32 samples a frame, fewer than V2 spent on its views, gave 49.4 dB (V2 45.1), and 49.3 dB with motion blur (V2 45.5):
where most frames need a view, plain Cycles is better. The gain has to come from long shots, where a view serves many frames.

A film scene with 637,000 triangles (not in this repository), 360x640, 10 frames, 3 frames against 256 samples:

| | PSNR | Flicker |
|---|---|---|
| V2, 3 of 10 frames path traced, 8 then 32 rays above .004 | 39.1 dB | 1.70 |
| V2, 16 then 32 rays above .002 (now the default) | 39.8 dB | 1.55 |
| V2, 64 rays everywhere | 40.1 dB | 1.46 |
| Cycles, 12 samples | 36.5 dB | 2.58 |
| Cycles, 24 samples, about the time V2 takes on this CPU | 38.5 dB | 2.20 |
| Cycles, 64 samples | 41.1 dB | 1.75 |

A lamp that flickers at random, walk, 25 frames: 4 views in two lamp groups, 8 renders, gave 45.3 dB against 49.2 dB for 64 samples.
Plain Cycles with 24 samples takes about as long and reaches 47.4 dB, with the same flicker: V2 loses there.
The other tables were made with 8 first rays. The new default has not been timed on a graphics card.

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

Hair, volumes, displacement, transparency, objects that appear or change their number of faces, exposure that
changes during a shot. A plan (`--plan`) splits the shot where a material changes or an object appears. There is no audit of the finished frame: something that happens only between two
views and that they agree about is missed.

## Next

0. Decide per shot: few views per frame, V2; otherwise plain Cycles with the samples that fit the time.
1. Finish `v2/bench/tour1.json` (only cost-chaos is left; finished jobs are skipped).
2. Same scenes on the card at 1080p: V2, framethrift 1.0 and full renders against 1024 samples, at least 49 frames.
3. ColorVideoVDP (needs PyTorch), an audit, shiny surfaces that move.
