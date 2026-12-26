# 4D splats: research

How to turn a few synchronized movies of one event into a splat that moves. The first experiments used a prototype outside of Gossamer.
What Gossamer itself does now is under [From movies alone](#from-movies-alone). Last checked on 2026-12-26.

Numbers are the authors' own, on NVIDIA GPUs, unless it says that we measured them. Papers use different scenes, cameras and
splits, so compare numbers only within one paper.

## Plan

1. **Many cameras first.** Done: it trains, writes a `.trigsbin`, and plays smoothly. See [below](#what-we-measured).
2. **Then remove cameras.** Done: 12 are nearly as good as 22, and below 8 it depends on [where the cameras stand](#arc-or-ring).
3. **Then add ideas from the papers**, one at a time, with arcs of 6 and 4. The order is [below](#what-to-try-in-order).

## Few cameras

| | Cameras | Splats | What it adds | Needs | Code |
|---|---|---|---|---|---|
| [4C4D](https://arxiv.org/abs/2604.04063) (CVPR 2026) | 4 | 4D Gaussians | A small network that fades opacity during training, so that the splats' shape has to do more of the work | Cameras; MASt3R for starting points. No depth loss | [MIT](https://github.com/yangzf-1023/4C4D), but it includes the original 3DGS code under its own license |
| [D²-4DGS](https://arxiv.org/abs/2608.01588) | 2, 3, 4 | 4D Gaussians | Depth from one view, corrected by depth from several, used to add, remove and train splats | Cameras, Depth Anything V2, COLMAP stereo | None found |
| [Spatiotemporal priors and generative assistance](https://arxiv.org/abs/2610.04606) (SIGGRAPH Asia 2026 workshop; abstract reports first place in the challenge's sparse-view track) | 6 | Position, moment, lifetime and velocity, **as ours** | Dense matches to start from, performers and background treated apart, background depth, optical flow, in-between frames, and views invented by a diffusion model | Cameras and 7 networks: YOLO11, SAM 2, Depth Anything V2, RoMa, RIFE, VideoFlow, ArtiFixer | None found |

All three papers were read in full, but not the supplement of D²-4DGS. All three assume known cameras. None gives its training time.

### 4C4D: fade the opacity

With few cameras, splats can match every photo with the right colors in the wrong places. 4C4D multiplies the opacity of visible splats
by a factor below 1 that a network picks, and that of the others by 0.999. It starts after 500 iterations.

| Its ablation, one set of Neural3DV data | PSNR |
|---|---|
| No learned fading | 22.60 |
| The same factor everywhere, 0.9 | 24.31 |
| Learned network | 24.68 |

**A constant gets 1.7 of the 2.1 dB,** so we skipped the network. The published code differs from the paper: its network picks factors
between 0.996 and 0.998, not near 0.9, it leaves unseen splats alone, and it changes the stored opacity at every step. We follow the code.
[It helps](#fading).

Over all of Neural3DV with 4 cameras it reaches 22.29 dB, against 20.82 for the best other method. On Mobile-Stage, whose 4 cameras
overlap a lot, it gains only 0.2 dB.

### D²-4DGS: check the depth before trusting it

Depth from a single view is complete, but has no scale and can be wrong. Depth from stereo is right where it exists, but has holes.
The paper fits the first to the second in every view, and trusts what agrees.

| Its ablation, 1 scene, 4 cameras | PSNR |
|---|---|
| No depth | 25.40 |
| Single-view depth only | 25.92 |
| Stereo depth only | 25.62 |
| Both, but not checked against each other | 26.12 |
| Everything | 27.23 |
| Everything, without adding splats from depth | 26.04 |
| Everything, without the depth loss | 26.45 |
| Everything, without removing splats that contradict depth | 26.52 |

**Adding splats where depth says something is missing matters most.** The loss alone is not enough. Average over Neural3DV: 24.95 dB with
4 cameras, 22.76 with 3, 21.47 with 2. The weights and thresholds are in the supplement.

### Spatiotemporal priors: closest to our trainer

It uses the same kind of splat as our experiment, so its parts carry over most directly.

| Its ablation, 6 cameras, 8 held out | Full frame | Performers |
|---|---|---|
| Base method, at its better full-frame setting | 28.08 | 26.63 |
| All but the invented views | 28.63 | 27.90 |
| Without background depth | 26.52 | 27.48 |
| Without optical flow | 28.46 | 27.64 |
| Without in-between frames | 28.49 | 27.68 |
| Without starting performers from masks | 28.64 | 27.68 |
| With invented views | 29.75 | 27.96 |

- **Depth on the background is worth 2.1 dB**, by far the most.
- Flow and in-between frames bring 0.1 to 0.3 dB each. That is little for two more networks.
- Invented views add 1.1 dB to the full frame but 0.06 dB to the performers, and SSIM falls slightly.
- Performers start at every frame with a lifetime of 0.01 s, the background every 10 frames with 1 s.
- Its validation scores appear to come from a single scene.

## What we measured

apt-dance-01 from Open4DGS at 1920×1080 and 30 frames a second, on an M1 Max. 22 cameras to learn from and 5 held out, with cameras
solved from all 27. This is the best case, not the goal. One run each.

Each moving splat has a velocity, a moment and a lifetime. The rest is InstantGS as in Gossamer. Performers start from the space that
the cameras' silhouettes have in common, and the background from COLMAP's points.

| 2 s, 60 frames | Training | Held out, full frame | Held out, performers |
|---|---|---|---|
| 1,000 iterations | 24 s | 25.07 | 27.31 |
| 1,000 iterations, velocity off | 23 s | 24.82 | 27.37 |
| 3,000 iterations | 69 s | 25.70 | 29.03 |
| 3,000 iterations, velocity off | 69 s | 25.90 | 29.08 |
| Only the scored frame, 1,000 iterations | 22 s | 26.26 | 31.07 |

Performers are scored at one moment, halfway between two starting moments. Full frame is the mean of 10 moments, except in the last row.

- **It works from end to end.** For a 1 s clip, Splat Loader's own reader and motion shader give the same picture: its scores are
  within 0.02 dB of ours.
- **Motion hardly matters here.** Splats learned to blink instead of moving: their median lifetime shrank from 0.13 s to 0.05 s, about
  1.5 frames. The clip still plays smoothly.
- A clip is still 2 dB behind a splat of one frame. 

### Fewer cameras

The same 2 s and 3,000 iterations, about 67 s each. The cameras left are spread as far apart as possible, at mixed heights,
which leaves little overlap and is not how anyone would film. Performers are now scored at 20
moments per held-out camera, inside masks that SAM 2 tracked, so these numbers are lower than those above and can't be compared with
them. Camera 33's mask misses part of the performers in every run.

**This is still a best case:** poses always come from all 27 cameras, and starting points from the 22, except in the last two rows.

| Cameras | Photos it learned from | Held out, full frame | Performers | Performers, velocity off | Change between frames |
|---|---|---|---|---|---|
| 22 | 33.6 | 25.3 | 27.0, 27.0 | 26.7, 27.3 | 26.1 |
| 12 | 34.7 | 23.5 | 26.4 | 26.5 | 25.8 |
| 8 | 36.0 | 21.7 | 24.4 | 23.8 | 24.7 |
| 6 | 35.3 | 17.9 | 22.2, 21.7 | 22.1, 19.7 | 23.6 |
| 4 | 37.8 | 15.0 | 17.4 | 17.3 | 22.7 |
| 6, from their own starting points | 36.2 | 15.2 | 20.5 | 19.3 | 23.2 |
| 4, from their own starting points | 37.7 | 13.1 | 14.3 | 13.6 | 22.5 |

All in dB. Two numbers are two seeds. The last column compares how the performers change from one frame to the next with how they change
in the video; a frozen picture would get 23.0.

- **12 cameras lose 0.6 dB on the performers. With this layout it collapses between 8 and 4.** With 4, movement is no better than a frozen picture.
- **It learns the photos better while the truth gets worse:** 33.6 to 37.8 dB on photos it learned from, 27.0 to 17.4 on the others. The
  splats match each photo from the wrong places, which is the problem 4C4D describes.
- **Starting points matter:** 6 and 4 cameras lose another 1.7 and 3.0 dB when they have to find their own.
- **At 6 cameras two seeds differ by up to 2.4 dB,** because one held-out camera is sometimes lost altogether. A change needs at least 3
  seeds before we believe it.

Motion, tested by learning from every other frame and scoring the frames in between, one seed:

| Cameras | Velocity on | Velocity off |
|---|---|---|
| 22 | 25.7 | 24.7 |
| 6 | 20.3 | 18.7, or level without the one lost camera |

Velocity helps with 22 cameras: 1 dB in unseen frames, and 0.5 dB in the change between frames with both seeds. It does not rescue few
cameras.

### Arc or ring

Cameras at a similar height, either in an arc with the back open or evenly all the way around. Each layout starts only from points that its
own cameras found; poses still come from all 27. Means of 3 seeds, with the lowest and highest, for the performers in dB.

| Layout | Gaps | Room points | Between the arc's cameras (18, 33) | Behind (28) | Low, looking up (14, 20) |
|---|---|---|---|---|---|
| Arc of 6 | 20–59°, back open | 2,768 | **26.3** (25.4–26.9) | 16.2 (16.2–16.2) | 20.4 (20.2–20.6) |
| Ring of 6 | 50–69° | 816 | 23.2 (21.6–25.7) | **18.5** (17.9–18.8) | 21.0 (20.9–21.1) |
| Arc of 4 | 40–59°, back open | 814 | **21.2** (19.8–22.0) | 14.4 (13.8–15.2) | 19.4 (19.0–19.8) |
| Ring of 4 | 83–101° | 173 | 19.4 (19.0–19.7) | **15.6** (15.6–15.7) | 19.6 (19.2–20.0) |

Cameras 18 and 33 alone give 28.0 and 27.5 with all 22 cameras (two seeds), and 26.9 with 12 (one seed), starting from the 22 cameras' points.

- **An arc of 6 works between its cameras:** within 1.7 dB of 22 cameras. For the full frame there it beats the ring by 5.4 dB, 21.4 to 16.1.
- **No layout of 6 works from behind.** The ring wins there, but at 18.5 dB. Six cameras are not enough to walk all the way around.
- **4 cameras fail in both layouts.** Camera 33 has the same neighbours in both arcs, yet scores 17.4 with 4 and 24.6 with 6. We did not try
  4 cameras closer together.

### Fading

From iteration 150 of 3,000, a splat's opacity is multiplied by 0.997 each time a view sees it. Same clip, layouts and means as above;
4 runs with and 5 without fading for the arc of 4, 3 and 3 for the arc of 6.

| Layout | Fading | Performers, between the cameras | Full frame, between | Performers, behind | Performers, low | Splats |
|---|---|---|---|---|---|---|
| Arc of 4 | off | 21.6 (19.8–22.3) | 15.2 | 14.3 | 19.4 | 235,000 |
| Arc of 4 | on | **24.1** (24.0–24.3) | **16.6** | 15.3 | 19.3 | 94,000 |
| Arc of 6 | off | 26.3 (25.4–26.9) | 21.4 | 16.2 | 20.4 | not recorded |
| Arc of 6 | on | 26.4 (26.3–26.5) | **22.9** | 16.5 | 19.2 | 110,000 |

- **It helps where cameras are few:** 2.5 dB on the performers with 4, nothing with 6, and about 1.4 dB on the full frame with both.
- **It costs 1.2 dB from low down with 6 cameras,** a side that no camera films.
- **Runs agree much better,** within 0.4 dB instead of 2.5. The same seed does not give the same result twice.
- One run each with 4 cameras: 0.999 gave 22.3, 0.997 gave 24.0 and 0.99 gave 23.5, with only 15,000 splats. We chose 0.997 on these views;
  the three later runs agree, at 24.1. Not tried with 22 cameras.

### Starting points from depth

FlashDepth-S on each camera's picture of the empty room. Each depth map gets one scale and one shift, fitted to the room points that the 4
cameras found themselves. Every 8th pixel then becomes a starting point. Arc of 4, fading on, 3 runs (4 without depth), in dB.

| Room starts from | Points added | Full frame, between the cameras | Performers, between | Full frame, behind | Splats |
|---|---|---|---|---|---|
| Its own 814 points | 0 | 16.6 (16.2–17.2) | 24.1 (24.0–24.3) | 12.8 | 94,000 |
| Also depth where two cameras agree within 5% | 30,000 | 19.3 (18.6–20.0) | **24.7** (24.7–24.7) | 12.4 | 121,000 |
| Also all depth | 122,000 | **19.7** (19.5–19.8) | 24.5 (24.2–24.6) | 12.0 | 148,000 |

- **About 3 dB on the full frame,** half of the way to an arc of 6 (22.9), and about 0.5 dB on the performers.
- **Wrong depth is good enough to start from.** Against room points the 4 cameras never found, the typical error is 3 to 9% by camera, and two
  cameras typically put the same spot 12% apart, partly because one sees past what blocks the other. We have not tried depth as a loss.
- **Agreement is not worth requiring.** It drops most of the empty areas, and the two versions are too close to call.
- **Behind the performers the full frame gets slightly worse,** by 0.3 to 0.7 dB.
- The empty room needs no shot of its own: it is the median of 40 frames across the 32 s performance. That needs fixed cameras, and performers who
  don't stay in one place. On a frame with performers, one camera's depth error rises from 9 to 17%.
- ZipDepth is about as accurate, but its points cover less of the room. We only trained with FlashDepth.

### Cameras from the 4 videos alone

All results above use cameras solved from 27 videos. Here the arc of 4 finds its own, and everything training starts from is rebuilt from
them: room points, performers' silhouettes and depth. Fading and all depth on, 3 runs each, between the arc's cameras, in dB.

| Cameras | Rotation error between two cameras | Median distance from the line where a detail should be, by pair | Performers | Full frame |
|---|---|---|---|---|
| Solved from 27 videos | reference | reference | 24.5 (24.2–24.6) | 19.7 (19.5–19.8) |
| VGGT-μ's guess, refined | 0.2–0.8° | 0.5–2.5 px | **24.0** (24.0–24.1) | 19.5 (19.4–19.6) |
| VGGT-μ's guess | 0.6–1.2° | 1–17 px | 22.4 (22.2–22.7) | 19.8 (19.6–20.0) |

- **4 videos are enough:** refined cameras cost 0.4 dB on the performers and next to nothing on the full frame. Rough ones cost 2 dB.
- **Gossamer gives up on these 4 photos,** for want of 50 good points, though VGGT-μ's guess is fine. It places 5 of the 6 cameras of the
  larger arc. We refined with a script: affine SIFT on the empty room, matches that agree with the guess, and a robust solve of the cameras
  and their focal lengths without points.
- **Details on moving performers made the cameras worse.** With cameras 40 to 60° apart most of those matches are wrong.
- Settings changed the error by a few pixels at most, except the strictest matching, which left too few matches and was up to 16 px off.
- Still given: lens distortion, from the 27-video calibration, and the videos' sync. Held-out cameras were placed among the estimated ones
  with reference points, which leaves them 1 to 3 px off (2 to 5 px where the arc was not refined) and lowers their scores a little.

### Cameras found by Gossamer

`gossamer moving` does all of this in Swift and Metal, from 4 movie files and nothing else: sync by sound, empty rooms, cameras, focal
lengths and lens distortion. About 30 s for 4 movies of 32 s.

| Arc of 4, 3 runs, between its cameras | Worst pair | Performers | Full frame |
|---|---|---|---|
| Solved from 27 videos | reference | 24.5 (24.2–24.6) | 19.7 (19.5–19.8) |
| The script above, given lens and sync | 2.5 px | 24.0 (24.0–24.1) | 19.5 (19.4–19.6) |
| Gossamer, given nothing | **1.8 px** | **24.2** (24.1–24.3) | **19.9** (19.7–20.0) |

Silhouettes and depth for the starting points still came from the prototype here, made with Gossamer's cameras.

**Other cameras of the same dance are harder.** Median distance from the line where a detail should be, for the typical and the worst pair:

| Cameras | Typical | Worst | In doubt, says Gossamer |
|---|---|---|---|
| 37 17 05 02 (the arc) | 0.9 px | 1.8 px | |
| 06 23 37 18 | 0.5 px | 0.6 px | |
| 38 37 18 15 | 0.5 px | 0.8 px | |
| 01 09 38 37 | 1.1 px | 3.7 px | |
| 16 20 37 18 | 4.1 px | 12 px | all four |
| 01 04 23 37 | 6.2 px | 13 px | all four |
| 21 24 09 38 | 3.3 px | 11 px | 21 |
| 20 37 18 15 | 37 px | 152 px | 20 |
| 33 35 24 16 | 15 px | 49 px | 16 |

- **A warning tells them apart:** every camera that is to blame for a pair more than 4 px off has fewer than 1,300 matches, all others
  more than 1,500. The limit of 1,400 was chosen on these same 9 sets, so it needs another take to be trusted.
- The arc was used to choose the settings, and three other sets (06, 38 and 16 first) to compare lens settings. Expect less elsewhere.
- **The floor misleads.** 80 to 96% of the right matches lie on it, and with one plane a wrong lens can be made up for by a wrong position. What
  helped: using that the floor is flat, matching performers at 16 moments where a third camera agrees, and starting from 9 guesses.
- More moments (40 instead of 16) took twice as long and were no better overall.
- Sony's timecode in these files agrees with the sound to the frame, but macOS doesn't give access to it. Standard timecode tracks are used, untested
  for lack of a file that has one.

### From movies alone

`gossamer moving` and the app now do everything themselves: 4 movie files in, a `.trigsbin` out. The arc of 4, 2 s, held-out cameras 18 and
33 between them:

| | Runs | Performers | Full frame |
|---|---|---|---|
| Goal | | 23.7 | 19.2 |
| Prototype's starting points, Gossamer's cameras | 3 | 24.2 | 19.9 |
| Everything by Gossamer | 3 | 24.6 | 19.1 |
| Colors of the starting points from well inside the silhouettes | 2 | 24.7 | 19.1 |
| People found by [Vision](#telling-people-from-the-room) | 3 | 25.6 | 21.6 |
| **People found by [RTMDet and EfficientTAM](#telling-people-from-the-room) (now used)** | 3 | **25.3** | **21.8** |

### Telling people from the room

Until then, whoever moves was where a frame differs from the empty room, and the empty room was the middle of 40 frames. In the dance the
performers hardly leave their places, so **they became part of the empty room, and only 18% of them was found.** Now networks
find people, and what they cover doesn't count towards the empty room. RTMDet (MPS-RTMPose) gives a box per person, and EfficientTAM
(MPS-EfficientTAM) the pixels that belong to them. Measured against SAM 2, on 19 frames of the dance and 11 of spidermen-01:

| | Dance: found | Overlap (IoU) | spidermen-01: found | Overlap (IoU) |
|---|---|---|---|---|
| Differs from the empty room | 18% | 0.17 | 95% | 0.81 |
| Vision, one mask of everybody | 95% | 0.89 | 86% | 0.84 |
| Vision, a mask of each | 91% | 0.88 | 96% | 0.95 |
| Both of Vision's together (used first) | 97% | 0.89 | 100% | 0.97 |
| MediaPipe selfie segmentation of the whole picture | 43% | 0.32 | 87% | 0.83 |
| MediaPipe pose, heavy | 54% | 0.51 | 19% | 0.19 |
| RTMDet on the whole picture, EfficientTAM | 31% | 0.29 | 97% | 0.95 |
| **RTMDet on three squares, EfficientTAM (now used)** | **92%** | **0.87** | **97%** | **0.95** |

- **17 ms per frame instead of Vision's 45.** The empty rooms of 4 movies take 8 instead of 13 to 16 s, mostly to read the movies.
- Performers score 0.3 dB lower than with Vision, and the full frame 0.2 higher.
- RTMDet misses most dancers when it sees a whole 16:9 picture. MediaPipe's pose detector finds one person at most.
- The thresholds were chosen on these 30 frames, so expect somewhat less elsewhere.
- With Vision, the empty rooms got twice as many matched points, 3,121 instead of 1,420.
- Using only the faster of Vision's two for the empty rooms saved 5 s, and lost up to 1.5 dB.
- Where nobody is found in most frames, such as with animals or machines, it still goes by the difference from the empty room.

Scores of the dance need the held-out cameras placed anew whenever Gossamer's cameras change. Without that they came out up to 10 dB too low.

These were tried before, with the difference from the empty room:

| Tried, one run each unless noted | Performers | Full frame | Total time | GPU memory |
|---|---|---|---|---|
| Colors not matched (2 runs) | 24.3 | 19.0 | | |
| 1600 instead of 1920 pixels, the app's default | 24.5 | 19.1 | 89 s | 3.0 GB |
| 5 s, scored on the first 2 | 24.6 | 19.2 | 125 s | 8.2 GB |
| 5 s, trained twice as long | 24.7 | 19.0 | 190 s | 8.2 GB |

- **5 s are as good as 2 s** where we can compare them, so memory is what limits the length.
- 2 s took about 105 s on an M1 Max, and take about 130 s now: 41 for the cameras, 10 for the frames, 77 for training.
- Beyond the arc it falls apart, as before: 15.6 to 21.1 dB for performers at cameras 14, 20 and 28.
- FlashDepth in Swift matches MPS-FlashDepth: on a photo of Truck they differ by at most 0.05, where values go from 0 to 39.

### Another recording

spidermen-01 played no part in any choice above. Cameras 27, 22, 42 and 01 are 37 to 48° apart. We picked them, held-out cameras 12 and 10
between them, and the 2 s from 15 s on before the first run. The held-out movies helped to find the cameras, but not in training.

| Held out | Performers: room (1 run) | Vision (3 runs) | Now (3 runs) | Full frame: room (4 runs) | Vision (3 runs) | Now (3 runs) |
|---|---|---|---|---|---|---|
| Camera 12 | 18.8 | 20.8 | 18.2 | 17.7 | 18.4 | 17.5 |
| Camera 10 | 15.9 | 17.8 | 19.0 | 17.0 | 17.3 | 17.9 |

**That is far worse than the dance,** and these are not comparable to the last dB: performers are judged by Gossamer's own silhouettes here. Those changed as well, so the
columns can only be compared strictly for the full frame.

- **Silhouettes were not the main reason.** SAM 2 says that performers really fill 24% of the picture, and most of that was found before.
  What limits this recording is still open.
- **Cameras are not the main reason with 6 movies:** 0.6 to 2.5% of their distance off, against the reference solved from 37 cameras (before people were found by networks).
- **With only the 4 movies, cameras are up to 4.4° off, and Gossamer doesn't warn.** Its warning counts matches, and there were enough of them.
- 6 movies take 102 s to find the cameras, because each is compared with each other one.

## What to try, in order

| | Idea | From | Why |
|---|---|---|---|
| Done | Constant opacity fading | 4C4D | [2.5 dB with 4 cameras](#fading) |
| Done | Silhouettes that don't rely on an empty room | our numbers | [2.5 dB on the full frame, 0.9 on performers](#telling-people-from-the-room) |
| 1 | Find out what limits spidermen-01 | [our worst result](#another-recording) | Silhouettes and, with 6 movies, cameras are ruled out as the main reason |
| Done | Background starting points from depth | all but 4C4D | [About 3 dB on the full frame with 4 cameras](#starting-points-from-depth) |
| 2 | Depth from all cameras together, with [Depth Anything 3](#better-depth) instead of FlashDepth | our numbers | Our depth is 3 to 9% off, and two cameras put the same spot 12% apart. 3 and 4 need better |
| 3 | A loss from depth | all but 4C4D | The largest gain in the 6-camera paper |
| 4 | New splats where checked depth finds a hole | D²-4DGS | The largest single part of its gain |
| 5 | Make splats move: starting velocities from tracked points, and lifetimes that can't shrink | our numbers | For slow motion and frames in between. Not what breaks few cameras |
| 6 | Invented views | the 6-camera paper | Last: a large network, and it hardly helps performers |

### Better depth

FlashDepth sees one picture at a time, so its depths don't agree between cameras. Numbers and licenses are the authors'. Read on 2026-12-26:
both READMEs, and MDA's abstract and method. Nothing run yet.

| | What it does | What it could do for Gossamer | Catch |
|---|---|---|---|
| [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3) ([paper](https://arxiv.org/abs/2511.10647)) | Depth that agrees across any number of pictures, and takes known cameras as input. Also predicts cameras. | Room and performers' depth from all cameras at once, using the cameras Gossamer found. | Small (0.08B parameters, 137 MB) and Base (0.12B, 542 MB) are Apache-2.0. Large (0.35B) and Giant (1.15B) are CC BY-NC 4.0. No masks of people, only of the sky |
| [MDA](https://github.com/biansy000/MDA) ([paper](https://arxiv.org/abs/2606.02552), ICLR 2027) | Several possible depths per pixel, of which it picks one instead of the average. That removes most points floating between a person and the wall behind. | Cleaner edges around performers, and fewer stray starting points. | Only for DA3 Giant and VGGT-1B: 5.4 and 4.6 GB, perhaps 2.3 to 2.5 GB as 16-bit floats. Weights are marked Apache-2.0, but the DA3 one is fine-tuned from Giant, which is noncommercial |

1. **DA3 Base first,** with Gossamer's cameras as input, on the empty rooms. Compare with FlashDepth on how far two cameras disagree (12% now), the
   error against known room points (3 to 9%), and the full frame in dB. Try Large if Base isn't enough.
2. **Then on performers,** at the moments that have starting points. That is where the space all cameras see somebody in is too coarse.
3. **MDA if edges turn out to matter.** It only changes the last layers, so the backbone's port carries over. A small version would have to be
   trained: the authors used 10,000 steps on 4 RTX Pro 6000.
4. **Depth for telling people from the room.** Neither network says who is a person. But whatever stands in front of the empty room's depth isn't the
   room, animals and props included. RTMDet and EfficientTAM stay until that is shown to be better.

### Which networks we use

Networks we ship ourselves, on MPSGraph, rather than the ones macOS has, such as Vision. Decided on 2026-12-26: we can see inside, adjust them and
switch quickly, and they stay the same when macOS changes. A few hundred MB more in the app is a fair price. Speed is not the reason: finding people
is 17 instead of 45 ms per frame, but a whole run takes about as long.

## To read next

- [Yang et al.](https://arxiv.org/abs/2604.09473), the method that the 6-camera paper builds on. Not read.
- [FreeTimeGS](https://arxiv.org/abs/2506.05348), where position, moment, lifetime and velocity come from. Parts read. It reports that
  starting without its 4D points costs 1.4 dB, and 3.7 dB in the fastest frames.
- [InstantGS](https://arxiv.org/abs/2612.29510) reports updating a splat from frame to frame in 24 ms, with about 20 cameras. Seen only in
  a summary, so check the table.
