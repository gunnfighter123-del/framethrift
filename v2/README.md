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

## Second stage: partial views and a method per shot

Cloud CPU, 270 pixels on the short side, 37 frames for walk, mirror and chaos, 49 for the others, one seed, PSNR on 6 to 8 frames against 256
samples. Settings of 64 samples a frame. No SSIM, LPIPS or ghosting measured. The hospital scenes are not in this repository.

`--partial` renders only the changed parts of the views between the first ones. It is an experiment that did not pay (total seconds / dB):

| Scene | Whole views | Partial views |
|---|---|---|
| walk | 39.1 / 43.96 | 67.4 / 44.51 |
| ses | 39.1 / 41.58 | 45.7 / 41.19 |
| masa | 194.7 / 38.47 | 214.3 / 37.80 |
| eller | 271.7 / 37.49 | 361.4 / 37.35 |
| mirror | 118.7 / 44.81 | 89.6 / 40.46 |
| chaos | 200.8 / 34.81 | 233.0 / 34.80 |

`--method auto` (default) looks at small renders first and works out what V2 would cost, in samples per frame of plain Cycles. Above
`--turn` it renders the shot with plain Cycles instead.

| Scene | Price | V2 | Plain Cycles | Samples | Better |
|---|---|---|---|---|---|
| walk | 4 | 43.96 dB | 43.56 dB | 11 | V2 |
| ses | 4 | 41.58 dB | 36.78 dB | 5 | V2 |
| not (unseen) | 8 | 37.09 dB | 35.26 dB | 8 | V2 |
| masa | 10 | 38.47 dB | 35.00 dB | 11 | V2 |
| eller | 10 | 37.49 dB | 36.19 dB | 15 | V2 |
| iki (unseen) | 13 | 36.86 dB | 35.10 dB | 14 | V2 |
| mirror | 15 | 44.81 dB | 48.46 dB | 24 | Cycles |
| kart (unseen) | 23 | 38.02 dB | 39.10 dB | 22 | Cycles |
| chaos | 37 | 34.81 dB | 37.98 dB | 52 | Cycles |

Samples follow from the number of views and stand for equal time on the RTX 3060; that is a calculation, not a timing. On this CPU,
where the lens rays weigh more, equal time is 20 samples on masa (36.52 dB) and 36 on eller (38.35 dB, so Cycles wins there).
The threshold was 12, set on the six known scenes. On the three unseen ones it was right twice and wrong on iki. It is 14 now, which fits
all nine because it was moved after seeing them. That is not a test: it needs new shots.

Also changed: the scene is read in one pass (637,000 triangles, 10 frames: 6.05 s before, 2.77 s now; kart still needs 2.8 s a frame),
views kept with `--views` carry a fingerprint of the scene (12 frames of walk: 39.0 s cold, 12.0 s warm, same pictures; a changed roughness
renders again), and 8 instead of 16 candidates (mirror: .17 s against .66 s, as many views, no more left unseen).

## Film scenes on the RTX 3060

1080x1920, 49 consecutive frames a shot, settings of 64 samples, 6 reference frames of 512 samples, no LPIPS, nobody looked at the pictures yet. not, iki and masa:
means of three seeds; kart and eller: one run. Total times of the two methods differ by 3.5% at most. The scenes are not in this repository.

| Scene | Seconds a frame | V2 | Plain Cycles, same time | Flicker V2 / Cycles |
|---|---|---|---|---|
| not | 1.17 | 43.80 dB | 38.55 dB, 6 samples | 0.86 / 1.76 |
| iki | 2.15 | 38.81 dB | 36.58 dB, 12 to 13 | 1.83 / 2.58 |
| masa | 2.16 | 41.49 dB | 39.72 dB, 11 | 1.51 / 2.00 |
| kart | 3.93 | 44.47 dB | 45.08 dB, 26 | 0.76 / 0.89 |
| eller | 3.01 | 39.33 dB | 40.70 dB, 18 | 1.50 / 1.78 |

Of 2.5 s a frame on average, views take 1.66 (9 s each), stepping and reading the scene script .40, lens rays .37 (59 ms on walk, 562 ms on masa).
Even with free views a frame would take .8 s. The price in the table above missed eller, because it left the lens rays out. `--method auto` now
times the lens rays and a sample of plain Cycles in the shot itself; `--turn` was then 15, chosen after these results.

### Second and third tour, 1080x1920

| Scene | Seconds a frame | V2 | Plain Cycles, same time | Flicker V2 / Cycles |
|---|---|---|---|---|
| ses | 0.79 | 44.83 dB | 39.69 dB, 3 samples | 0.88 / 1.67 |
| binis | 1.87 | 41.07 dB | 36.08 dB, 8 | 1.43 / 2.49 |
| uc | 2.95 | 41.22 dB | 42.25 dB, 18 | 1.21 / 1.52 |

One run each. With these V2 is better in five of eight shots at the same time, in a sixth (kart) it is .6 dB behind; it flickers less in all eight.
donus did not finish with V2 in 900 s. The search tree was built while objects that appear later were shrunk to a point; built with them unfolded it takes 427 s:
38.59 dB against 39.53 dB for plain Cycles in the same time (68 samples), and here V2 flickers more, 2.10 / 1.89.

Looking at the pictures showed black patches in the corners of uc and eller, where no view had seen the surface. They are now rendered by plain Cycles in
small boxes: gone on the card, uc 42.53 dB, eller 39.60 dB, but uc takes 173 s instead of 144 and eller 205 instead of 147 s, so neither beats plain Cycles
at equal time. A pale ghost around the chin and the fingers of eller is still there.

Fewer samples in the views (`--samples 24 --first 8 --most 16 --limit .004`) are 1.5 to 1.7 times as fast, but cost 1.7 to 2.8 dB on five of six shots. That is not a speedup
at the same quality.

`--method auto` against its own other branch (`--method cycles`, which has also paid for reading and planning): uc 42.53 V2 / 40.95 Cycles (173 s / 133 s),
eller 39.60 / 39.08 (205 s / 143 s), kart 44.58 / 43.83 (196 s / 197 s, and auto chose Cycles). That branch read all
frames before it decided. It now reads a third, gets 1.25 times the samples (what V2 really took), and `--turn` is 10, which fits the nine shots it was set on.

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

## Hair, knitwear, blur: the ferry deck (cloud CPU, 480x270, 25 frames, one run)

A film scene that is not the hospital: 1920x1080, two characters with 43,000 + 26,000 strands of hair, a knitted scarf, tea glasses, steam.
Fog is added after rendering, so there is no volume. V2 could not do this scene before; what was missing and what it changed:

| Change | Clip 9 | Clip 4 |
|---|---|---|
| Hair as ribbons facing the camera; the scarf, whose bevel makes another number of faces every frame, tied to its base mesh | 35.12 dB | |
| Steam stays painted on what is behind it; pixels far out of focus share lens rays | 36.64 | 34.78 dB |
| Views a little wider than the frame, for the lamp just outside whose blur reaches in | 36.78 | 36.38 |
| Hair with 16 points a strand instead of 7, and half as many again of them | 37.58 | 36.56 |
| Plain Cycles, samples from V2's own cost estimate (26 and 25) | **37.54** | **37.40** |
| Flicker, V2 / Cycles | 1.18 / 2.15 | 1.14 / 2.22 |

So V2 is level on clip 9 and .8 dB behind on clip 4, and flickers about half as much. This is no speed result: on a CPU the ray part is slow and the price is an estimate.

On the card, at full size, it is worse than level (RTX 3060, clip 9, 1920x1080, 49 frames, reference 256 samples, one run):

| | V2 | Plain Cycles, 25 samples |
|---|---|---|
| PSNR, dB | 39.08 | **41.41** |
| Worst frame, dB | 38.54 | 41.21 |
| Flicker | 1.13 | 1.31 |
| Seconds | 341.5 | 299.1 |

So V2 loses here by 2.3 dB and 14 % more time. The small cloud test did not foresee this. Left to itself V2 would have drawn this shot with plain Cycles
(its price is 17.9 samples a frame, the limit is 10). 153 of the 341 s are lens rays: 94 % of the pixels are out of focus.
Memory was nearly used up (26 MB free), which may have cost time; frames now wait on disk (cloud, 25 frames: peak 3.8 to 2.7 GB, same picture to the last digit).

On the card this film takes 8.75 s a frame as it is (framethrift 1.3.1: 11.8 s, it found nothing to keep). `bench/tour11.json` measures V2 there.
Meshes that a script bends and modifiers subdivide are read in every third frame. In between, the fine mesh follows the one underneath,
and what is left over is mixed from the two frames read; every shot checks this on itself and falls back to reading (expected error here at most .08 pixels
at 480x270, a quarter of what was measured over twice the distance). Reading 49 frames of clip 9: 91 s before the hair box, search tree and formula were made faster, 69 s after; about
.67 s a frame of what is left is the film's own script. Same picture to .001 dB.
Objects no frame shows are left out (1.94 to 1.02 million triangles), and the scene is read in 46 s instead of 62 s, same picture to the last digit.
The hospital shots did not change by more than .15 dB (ses 38.79, uc 34.50, masa 36.31).

What the 2.3 dB are (cloud, 1920x1080, one frame half way between two views, against two independent references of 64 samples, their noise taken out):

| | dB | Seconds for `frame` (one CPU thread) |
|---|---|---|
| V2 as measured on the card | 42.26 | 74 |
| Ribbons follow the smooth curve Cycles draws, 24 points where the strands bend | 42.35 | 61-72 |
| The same, lens rays looked up in the frame's own sharp picture (`--many 64`, now the default) | 42.14 | 21.5 |
| Hair in a picture of its own (`--apart`), 40 points, 60000 strands, no lookup | 42.56 | 60 |
| Plain Cycles, 25 samples | 44.25 | |

Most of what is left: steam, which V2 stores as if painted on what is behind it; thin bright railings far out of focus; the rim of the hair.
`--apart` takes a third more path tracing for .2 dB and stays off.
`--exr DIR` writes linear frames with Blender's mist pass.

Curves (railings, the rim of the wheel) used to come twice, once as an instance of themselves; the two surfaces fought and left holes. Without the
second: shot 38 of the third part 31.6 to 34.8 dB, and 6 views instead of 25.

Five shots of the third part V2 had never seen (cloud, 480x270, 25 frames, reference 128 samples; Cycles gets 1.25 times V2's own price estimate, so this is
an estimate of equal time, not a measurement):

| Shot | V2, dB | Cycles, dB | Flicker V2 / Cycles | Price, samples a frame |
|---|---|---|---|---|
| 53, photograph on a wall | **41.27** | 38.89 | 1.00 / 1.39 | 3.0 |
| 35, watch in a hand | **38.66** | 37.43 | 1.48 / 2.14 | 14.2 |
| 41, ferry out of the fog | **37.18** | 36.19 | 1.77 / 1.99 | 2.4 |
| 52, watch in a hand | **38.63** | 37.84 | .90 / 1.15 | 7.7 |
| 38, wheel turning by itself | 34.76 | **37.30** | 2.03 / 1.68 | 17.6 |

A glossy thing that turns is what V2 cannot do: it keeps the highlight on the wood instead of in the room. The price rule (above 10 samples: plain Cycles)
picks the better one in four of the five.

`near` no longer borrows a colour from more than 12 pixels away in space (lips for the inside of a mouth), and of answers that only know an edge those close in time
count more. Clip 9 at 480x270 with all of it: 37.28 dB (plain Cycles, 26 samples: 37.54), clip 4: 36.99 (37.40).

Moving surfaces take their light from the views in which they faced the same way (`alike`), not just from those next in time: ferry clip 9 +.10, clip 4 +.07, ses +.19,
masa +.22, uc -.25 dB (cloud, small). With views far apart in time it matters more: 35.67 to 38.29 dB on one frame at 1920x1080. A point is no longer read from what stands
in front of it in the same plane (the lip before the inside of an open mouth): 30.94 to 35.55 dB on one talking frame.

`--share`: every view averages its own raw samples with those the other views have of the same surface, and is denoised after that. Shot 52, 480x270, 25 frames, cloud, one run each:

| Samples in a view | Views | dB | Seconds in all |
|---|---|---|---|
| All | 7 | 38.61 | 202 |
| Half | 7 | 37.51 | 137 |
| Half, shared | 4 | 38.15 | 113 |
| Half, shared | 7 | 38.38 | 148 |
| Half, shared | 16 | 39.08 | 229 |

Off by default until the card has measured it.

Tried without gain: 4 to 8 lens rays first and 16 only where neighbours cannot help (1920x1080, a sixteenth of the picture, against 192 rays).
24 to 37 % fewer rays, but 49.5 to 51.2 dB instead of 56.5. The first tries were 43 dB: pixels whose few rays missed a lamp got no more of them and pulled the mean down.

Tried without gain: every frame with 2 samples, gathered over up to 49 frames along the surfaces, then the lens (shot masa, 216x384):

| | dB | Flicker |
|---|---|---|
| Gathered raw, then denoised | 30.96 | 3.80 |
| Denoised, then gathered | 31.02 | 2.21 |
| Gathered with albedo and normal, then denoised | 32.41 | 3.16 |
| Plain Cycles, 7 samples (about the same time by the card's line .53 + .135 s a sample, estimate) | 32.91 | 3.81 |

## Frames that lend their samples: `--method gather`

Cycles renders some frames as the file asks for them, lens and all, with few samples and no denoiser. Every frame of the film is put together from the raw samples of the rendered frames up to `--reach` away, found by triangle and place on it, and denoised once. No views, no lens rays. Which frames are rendered, and with how many samples, follows from how far the surfaces in the picture turn. `--samples` is what a frame has in the end, most of it lent. Lamps that only move with somebody are fine; where a light or a material changes in another way, or where more than two thirds of the frames would have to be rendered, nothing is lent and every frame gets the file's own samples.

A frame is also rendered where some small part of it, an eyelid, has turned away from every frame that could lend (`--blink`). Edges, and surfaces the lens blurs together, lend only while the two surfaces have not moved against each other: without this a post beside a walking camera left copies of its outline on the sea (shot 41: 30.4 dB in the worst frame, 35.5 with it).

Something blurred in front takes its blur along: beside its outline the samples are also looked for where that thing was. Without this, fingers in front of the focus got a knife edge (shot 52 on the card: 40.96 dB, 43.29 with it, same time).

Measured on an RTX 3060, 1920x1080, one run each, six frames per shot against a reference with many samples. Seconds are for the whole range, scene reading and start included for gather and V2, rendering only for Cycles. "Film" is the setting the film is made with. "Cycles" has as many samples as fit in the time of gather. Gather is `--samples` at three times the film's setting, `--every 4`. The scenes are not in this repository, and the scene was read with a faster reader that is not part of this branch (it is on `v2-bench-fast`).

| Shot | Film s / dB | Gather s / dB | Cycles s / dB | V2 s / dB | Frames gather renders |
|---|---|---|---|---|---|
| clip 9, two people on deck | 399 / 42.44 | 189 / 41.79 | 197 / 40.58 | 129 / 40.11 | 28 of 49 |
| 35, watch in a hand, coat | 244 / 43.55 | 134 / **43.97** | 134 / 41.60 | 64 / 41.78 | 20 of 36 |
| 52, watch in a hand | 234 / 44.45 | 93 / 43.29 | 95 / 41.58 | 91 / 42.26 | 14 of 42 |
| 53, a photograph on a wall | 158 / 48.86 | 77 / 45.83 | 77 / **46.43** | 34 / 44.73 | 23 of 49 |
| 38, a turning wheel, smoke | 62 / 43.40 | 91 / 41.86 | 92 / **44.60** | 111 / 38.70 | 32 of 32 |
| 41, a ship at sea | 152 / 39.72 | 267 / 37.85 | 270 / **41.24** | 171 / 36.15 | 49 of 49 |

So: gather for people and things in the hand, where a frame costs much before its first sample and not everything changes. It is 1.2 to 2.4 dB better than plain Cycles in the same time there. Clip 9 with six times the film's samples took 267 s for 42.42 dB, the quality of the film in two thirds of its time. V2 for short budgets on still things (53: 34 s, Cycles 39.14 dB in that time). Plain Cycles for water, smoke and turning things. Flicker, gather / Cycles in the same time: 1.08 / 1.41, 1.01 / 1.49, .70 / 1.23, .87 / .95.

In 38 and 41 every frame had to be rendered. Since then nothing is lent in that case and the frames are plain ones: 43.02 and 39.53 dB, 22 and 60 s longer than the film's own render, for reading the scene and planning. That loss is why it is better not to ask for `gather` there. These rows are older than the finer colour table, which took away .1 to .3 dB of error at 43 dB from everything V2 makes.

`--every 8 --reach 24` renders fewer frames for less quality (cloud CPU, 480x270): 53 with 2.9 samples 40.08 dB, 52 with 3.5 samples 39.14, 35 with 4.2 samples 37.42.

## Not handled

Volumes, displacement, smoke that drifts (gather lends across it), things that are half see-through and move over a background (their background is painted on them; steam the other way round). A plan (`--plan`) splits the shot where a material changes or an object appears. There is no audit of the finished frame: something that happens only between two
views and that they agree about is missed.

## Next

0. Check the choice between V2 and plain Cycles on shots it has not seen, timed on the card.
1. `v2/bench/tour8.json` (shots V2 has not seen) on the card, and gather on the hospital shots.
2. The nine hospital shots again with wider views and shared lens rays: their lamps are blurred as well.
3. ColorVideoVDP (needs PyTorch), an audit, shiny surfaces that move.
