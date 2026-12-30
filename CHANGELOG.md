# Changelog

## 1.4.0 (2026-12-30)

- Finding out what is visible costs much less. The triangles are drawn by all threads, once instead of twice, and large ones no longer test every pixel of their box. In a film shot with 1.5 million triangles at 1920x1080 this step went from 2.6 s to 0.09 s per frame. It runs on the CPU, so it matters most next to a fast GPU. On an RTX 3060, 1.3.1 rendered every frame of another shot of that film in full and lost time (0.74x); this step is the likely reason. 1.4.0 has not been timed on a GPU yet.
- Repairs are cut out more tightly, with a smaller margin, and the neighbours of a wrong spot are checked more strictly instead, down to specks of 4x4 pixels. Four of our test scenes (still room, glass, hair, mirror) take 8 to 15 % less time than with 1.3.1. The hair scene gained 0.5 dB, the still room and the mirror 0.1 dB, the glass scene lost 0.1 dB (one run each, CPU).
- The shot that 1.3.1 had made slower got back about half of it: 118 s, after 128 s with 1.3.1 and 110 s with 1.3.0.
- Fixed: a long wall or floor that passes close to the camera was located in single precision, and some of its pixels were looked up many pixels away from where they belong. Now every pixel is right to a fraction of a pixel.
- New: `--exr` writes linear half float EXR files. If the mist pass is on, it is in the file too, for fog added afterwards.
- The blurred outer rim of a thing in front comes out ragged less often while the focus is being pulled. In our test two of four such frames are clean now, two still show it.
- The scene is set up less often. That helps when a script builds every frame.
- Not every shot got faster: one shot of our own film took as long as with 1.3.1 (233 s and 231 s), but is 1.1 dB closer to a full render.
- With few samples framethrift gains little on a CPU: a 1920x1080 shot with 16 samples ran at 1.3x, because denoising and checking cost the same however few pixels are traced.
- Known: a repair that ends on a strongly blurred edge can leave a faint step in single frames, as before.
- Four more tests.

## 1.3.1 (2026-12-29)

- Fixed: a thing that came near the camera quickly could leave a faint frame of its own edge on the wall behind it, above all while the focus was being pulled.
- Fixed: faint blocks and lines on even areas that only one of the two key frames shows. Their brightness was guessed from the surroundings; now it is measured with the small render that checks the frame anyway.
- In two shots of our own film the number of visibly wrong 8x8 blocks per frame fell from 93 to 57 and from 37 to 20, with 44 % of the pixels path traced instead of 43 % and 36 % instead of 40 %. Our still room, glass and television scenes stayed the same; the mirror scene lost 0.1 dB.
- The price: in one other shot of the film 38 % of the pixels are path traced instead of 28 %, and a frame takes 16.4 s instead of 14.6 s without looking better. Two more shots took as long as before. Hair and mirror scenes lost 0.1 to 0.2 dB, a scene with a pulled focus gained 0.2 dB (one run each, CPU).
- Known, also in 1.3.0: the blurred outer rim of a thing in front can come out ragged for a few frames while the focus is being pulled.
- Scripts that replace `Renderer.seek` get the exposure of the scene too. Without it the error check of a brightened dark scene was too lax.
- Three more tests.

## 1.3.0 (2026-12-29)

- Dust, sparks and snow get four times the samples of the scene, because they were noisier than in a normal render. In a room with 160 sparks the picture is 2.4 dB closer to the truth and takes 4 s longer (94 s). In a snow scene that 1.2 lost by 2 dB, framethrift is now about level with a full render of the same time.

## 1.2.1 (2026-12-29)

- Fixed: 1.1.0 and 1.2.0 took cards with an alpha texture (hair, lashes, leaves) for windows, which could cut notches into the edge of dark hair. Such cards move as they did in 1.0.1 again.
- Outlines are left alone in shots where most of them are out of focus. On our own film they gained nothing there and cost up to a second per frame.

## 1.2.0 (2026-12-29)

- Many small moving things, such as dust, sparks or snow, are rendered on their own and laid over the picture. In a test room with 160 of them nothing could be reused before; now it takes 90 s instead of 262 s (CPU, 480x270, 64 samples, 25 frames), and is 2.2 dB closer to the truth than a full render with fewer samples in the same time. Not with fog, smoke or specks made of glass.
- The PNG files are dithered as the scene asks for. Before, dark gradients could show bands that a normal render does not have.
- Five more tests.

## 1.1.0 (2026-12-29)

- Outlines are drawn again from the geometry instead of being moved with the picture. In a still room the error against the truth fell by 0.7 dB at nearly the same speed.
- What lies behind clear glass moves with its own position instead of the glass's. A test scene with a window pane and glass balls went from 2.2x to 2.4x, and from 43.0 to 43.6 dB.
- Compared with a full render whose samples were cut to take the same time, framethrift is now better in two of six test scenes, level in three and worse in one (flickering light). With 1.0 it was worse in three.
- Finding the reusable pixels takes about 0.1 s longer per frame at 480x270 on a CPU. Not timed on a GPU.

## 1.0.1 (2026-12-29)

- Smoke, clouds and other volumes with structure are never reused. 1.0.0 smeared their fine detail: in a test scene its frames were further from the truth than a full render with an eighth of the samples. Such areas are now path traced in every frame, so smoke that fills the picture gains nothing.

## 1.0.0 (2026-12-29)

- Motion blur is supported. Moving edges are exposed from the real geometry, not blurred afterwards.
- A Blender add-on: start, stop and continue from the Render properties.
- The reuse arithmetic is written in C, with ready builds for Linux, Windows and macOS. Without them numpy does the same work, only slower.
- Repairs are path traced through a mask in front of the lens, so small scattered areas no longer cost as much as large rectangles.
- The self-check measures how noisy a scene is and does not take that noise for an error.
- When reuse does not pay off on your machine, the tool goes back to full renders. It decides by measured time.
- Denoising runs on the GPU when the path tracing does. The first version could be slower than a plain render on a GPU (0.66x in one test at 640x360); at 1920x1080 this one was 1.6x to 2.5x as fast.
- Fixed: exposure settings, orthographic and scaled cameras, simulation nodes, objects hidden in the viewport, compositor detection in Blender 5.
- 34 small test scenes, rendered both ways and compared frame by frame, then once more with motion blur together with 3 fast ones. 23 unit tests.

Known limits: at 64 samples with denoising, a plain render with fewer samples and the same render time was as good or better in four of six test scenes (see the README). small, faint changes that appear only between two key frames can be missed at the default threshold. The add-on has been tried on Linux only. Motion blur has not been tried on a GPU. The macOS builds have not been run on a Mac.

## Before 1.0

- First version, then backing off when reuse keeps failing, `--resume` and the speedup estimate.
