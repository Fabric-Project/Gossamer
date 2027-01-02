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

### Fade only the room

Fading everything makes people see-through, with any number of cameras. It pulls harder the more opaque a splat is, so that no step of
the optimizer makes up for it: no splat stays above 0.9. Four times as many steps don't help. **Now only still splats fade.** Three views
kept out of training, 0.5 s, the app's own number of steps. Performers' PSNR and full-frame PSNR in dB, and the share of performers'
pixels where the moving splats together are less than 90% opaque. Each cell is fading everything → only the room.

| Recording | Cameras | Runs | Performers | Full frame | See-through | Splats |
|---|---|---|---|---|---|---|
| apt-dance-01 | 4 | 3 | 22.7 → 21.4 | 16.2 → 16.2 | 36% → 19% | 302,000 → 380,000 |
| apt-dance-01 | 8 | 3 | 25.8 → 25.8 | 20.6 → 21.0 | 27% → 14% | 349,000 → 448,000 |
| apt-dance-01 | 14 | 2 | 28.1 → 28.2 | 23.5 → 23.6 | 32% → 15% | 315,000 → 446,000 |
| apt-dance-01 | 24 | 1 | 27.8 → 28.7 | 23.8 → 24.0 | 19% → 12% | 311,000 → 531,000 |
| spidermen-01 | 4 | 3 | 18.2 → 18.0 | 17.6 → 17.6 | 16% → 9% | 245,000 → 346,000 |
| spidermen-01 | 8 | 3 | 21.5 → 21.3 | 19.9 → 19.9 | 16% → 7% | 358,000 → 568,000 |
| spidermen-01 | 14 | 2 | 22.3 → 21.9 | 21.0 → 20.6 | 12% → 6% | 453,000 → 758,000 |
| spidermen-01 | 22 | 1 | 22.6 → 22.4 | 21.8 → 21.5 | 13% → 6% | 426,000 → 788,000 |

- **It costs some PSNR on spidermen-01,** and 1.3 dB with 4 cameras of the dance, nearly all of it in one view from the side. We chose it by
  eye: people look solid, and the room stays about as clean.
- **No fading at all** makes people about as solid, but the room gets streaks, and there are up to 1.7 times as many splats as this way.
- **Fading people a third as much** keeps the PSNR, but almost no splat gets above 0.9, and 8–27% of performers' pixels stay see-through.
- **Also tried:** fading only early on and then pushing splats to opaque or gone, not fading splats while photos ask for more, and fading
  that gets weaker toward opaque. All were less solid, lost more PSNR, or both.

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
  cameras typically put the same spot 12% apart, partly because one sees past what blocks the other.
  [Depth from all cameras together](#depth-from-all-cameras-together) replaced it since.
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

### Depth from all cameras together

FlashDepth sees one picture at a time, so its depth does not agree between cameras. Depth Anything 3 Base sees all of them, and takes the
cameras that Gossamer found as input. It runs on MPSGraph, in the package MPS-DepthAnything3, and matches the authors' PyTorch version at 113
to 125 dB. Median distance between where two cameras put the same spot of the empty room, for the same rooms and cameras:

| | Dance | spidermen-01 |
|---|---|---|
| FlashDepth-S | 3.4% | 18% |
| Depth Anything 3 Base, 504 pixels | | 3.3% |
| **756 pixels (now used)** | **1.1%** | **2.3%** |
| 924 pixels | | 2.1% |
| One camera at a time | 1.7% | 12% |

All cameras share a single scale, fitted to the matched points. A scale for each camera destroys the agreement.

**This network is what makes reading frames slow:** 19 of 23 s for 1 s of Studio Take 4, or 1.8 s for each of ten moments with six lenses. Decoding
and undistorting take less than 1 s. Of the network's time, nearly 60% goes to the four layers in which all patches of all cameras look at each
other. Matrix products in Float16 instead of Float32 change depth by 0.03% (median), far less than the cameras disagree. We use that since
January 2027: held-out cameras of Studio Take 4 score the same (19.55 and 14.32 dB, 3 runs each), and training starts after 43.3 instead of 46.9 s.

What it does for training, 3 runs each, at the held-out cameras 18 / 33 of the dance and 12 / 10 of spidermen-01, in dB:

| | Dance: performers | Full frame | spidermen-01: performers | Full frame |
|---|---|---|---|---|
| Starting points from FlashDepth | 27.3 / 23.0 | 21.4 / 21.3 | 18.2 / 19.0 | 17.5 / 18.0 |
| From Depth Anything 3 | 27.5 / 23.3 | 24.0 / 21.3 | 18.2 / 19.0 | 17.6 / 18.5 |
| **And a loss from its depth (now used)** | **28.4 / 24.2** | **24.4 / 20.9** | **18.4 / 19.0** | **18.0 / 18.5** |

- **The dance gains 1.1 dB on performers and 1.2 dB on the full frame.** The first comes from the loss, the second from the starting points, and
  almost only at camera 18.
- **spidermen-01 gains 0.1 and 0.5 dB.** Depth was not what limits it.
- Two seconds of the dance take 131 s from movies to splat, 66 of them training. spidermen-01 takes 213 s with its 6 movies, 83 of them training.
- The app grows by 660 MB, 133 of which are the Small network that Gossamer doesn't use.

The loss asks each splat for the right depth at the 21 moments of 2 s that also have silhouettes. Each step also renders one depth map. One run each, average of
the two held-out cameras, in dB:

| Loss | Dance: performers | Full frame | spidermen-01: performers | Full frame |
|---|---|---|---|---|
| None | 25.3 | 22.5 | 18.6 | 18.2 |
| Splats must cover everything, weight 0.5, any size | 26.7 | 22.9 | 17.8 | 14.5 |
| Same, but limited in size, as all others here | 26.4 | 22.3 | 18.4 | 17.6 |
| Room may stay empty where it is dark, 0.5 | 25.8 | 22.8 | 18.4 | 18.1 |
| Same, but people must be covered, 0.1 | 26.0 | 22.5 | 18.6 | 18.2 |
| 0.2 | 26.3 | 22.4 | 18.6 | 18.1 |
| 0.5 | 26.4 | 22.8 | 18.5 | 18.1 |
| **0.5, without depth that another camera contradicts (now used)** | 26.4 | 22.4 | 18.7 | 18.1 |

- **Asking for depth everywhere fails in a dark room.** Black needs no splats, so the loss filled it with dark sheets. They covered 28% of
  what a held-out camera saw.
- Splats may not grow longer than the cameras' distance from their center. One had become 240 units wide.
- Weights and variants were chosen on these held-out cameras, so expect somewhat less elsewhere. Differences of 0.5 dB in the full frame are noise.
- Points for performers from depth instead of silhouettes gained nothing on the dance and lost 1.2 dB on camera 10.

### Five cameras in front

How the next sections measure. A person picked the cameras by looking at their pictures: those that see faces, as anyone would place them who
has only five. 1 s of each recording, and two cameras that training never sees:

| Recording | Trained on | Held out | Steps |
|---|---|---|---|
| apt-dance-01, from 16.985 s | 01, 13, 28, 38, 41 | 09, 10 | 1,900 |
| spidermen-01, from 15 s | 01, 10, 12, 24, 35 | 42, 44 | 1,900 |
| Joika, Take 5, from 3 s: our own, five phones | four phones, nine lenses | the fifth phone, both lenses | 2,050 |
| apt-dance-01 with 16 cameras, 0.5 s | 01, 02, 05, 07, 13, 14, 16, 18, 21, 23, 28, 29, 33, 37, 38, 41 | 09, 10 | 3,000 |

Held-out cameras were found together with the others, and are off by a few pixels too. That error would hide what training gains. So each is
**aligned** first: moved by up to 300 steps to where the finished splat fits its pictures best, and its colors fitted by one line for each of
red, green and blue. Each cell is performers / full frame in dB, and means of 3 runs unless it says otherwise. These lines were fitted to each
picture by itself. Since January 2027, all pictures of a lens share one, and `gossamer moving` prints three scores: as found, camera aligned, and
colors matched as well. Colors matched to the full frame can make performers look worse: on Studio Take 4, 18.0 instead of 19.6 dB.

### Correct the cameras while training

Each camera gets a small turn and shift, learned along with the splats (`CameraPoses`).

| | As found | **Corrected (now used)** | SSIM |
|---|---|---|---|
| Dance, 5 cameras | 23.0 / 21.5 | 22.9 / 21.3 | 0.782 → 0.783 |
| spidermen-01, 5 cameras | 25.5 / 21.2 | **26.0 / 21.5** | 0.748 → 0.770 |
| Joika, Take 5 | 15.2 / 16.0 | **15.5 / 16.5** | 0.732 → 0.739 |
| Dance, 16 cameras, 2 runs | 26.2 / 24.0 | **26.4 / 24.2** | 0.826 → 0.829 |

- **A few tenths of a dB on three of four, and nothing on the dance with 5.** In the test, a camera 8.6 px off ends up 1.4 px off.
- **Without aligning, the 16 cameras seem to lose 0.4 dB on performers.** Training moves the scene together with its cameras, away from those held out.
- **Photos gain next to nothing:** 0 dB on Truck, 0.07 on Stump and 0.09 on Bonsai, 2 runs each. COLMAP's cameras are good already. It stays off for photos.
- **It takes no extra time:** 28 s for 1,000 steps of spidermen-01 with and without. Looking at all splats instead of a quarter each step took 35 s, for the
  same quality.

### Drop splats at random

With few cameras, training pictures get better and better while views in between fall apart: splats learn to cover for each other from just those
few places. So each view does without some splats, chosen at random each time, as in [DropGaussian](https://arxiv.org/abs/2504.00773) (CVPR
2025). The share grows from 0 to its full size by the end. Cameras corrected in all rows, 3 runs (16 cameras: 2), performers / full frame:

| Left out | Dance, 5 cameras | spidermen-01, 5 cameras | Joika, Take 5 | Dance, 16 cameras |
|---|---|---|---|---|
| None | 22.9 / 21.3 | 26.0 / 21.5 | 15.5 / 16.5 | 26.4 / 24.2 |
| 20% | 22.7 / 21.0 | 26.5 / 22.4 | 16.2 / 17.4 | 26.4 / 24.3 |
| **30% (now used)** | 23.1 / 21.2 | **26.5 / 22.6** | **16.3 / 17.6** | 26.3 / 24.3 |
| SSIM, none → 30% | 0.783 → 0.785 | 0.770 → 0.787 | 0.739 → 0.768 | 0.829 → 0.833 |

Photos, every nth of the training photos, 2 runs, PSNR:

| | Truck | | | Stump | | | Bonsai | | |
|---|---|---|---|---|---|---|---|---|---|
| Photos | 219 | 55 | 22 | 109 | 28 | 11 | 255 | 64 | 26 |
| None left out | 25.4 | 23.4 | 20.3 | 27.1 | 22.1 | 18.0 | 30.7 | 29.7 | 25.2 |
| 20% | 25.2 | 23.7 | 20.7 | 27.1 | 22.8 | 18.7 | 30.2 | 29.6 | 25.7 |
| 30% | | 23.7 | **20.7** | | **23.0** | **18.9** | | 29.5 | **25.7** |

- **0.4 to 0.9 dB for all three scenes with 28 photos or fewer,** at no cost in time.
- **With hundreds it costs up to 0.4 dB.** So it is only on with fewer than 50 cameras. All frames of a movie count as one camera. The thinned scenes still
  start from points that COLMAP found in all photos, the same for every row.

### Both together

What Gossamer did before and does now, without any settings. 3 runs each, performers / full frame, SSIM:

| | Before | Now |
|---|---|---|
| Dance, 5 cameras | 23.0 / 21.5, 0.782 | 22.9 / 21.1, 0.787 |
| spidermen-01, 5 cameras | 25.5 / 21.2, 0.748 | **26.5 / 22.6, 0.787** |
| Joika, Take 5 | 15.2 / 16.0, 0.732 | **16.3 / 17.6, 0.767** |

- **Over 1 dB on two of three.** Streaks in the air and on walls mostly go away, and poles and edges get cleaner.
- **The dance loses 0.1 to 0.3 dB,** about as much as its runs differ, though its walls look cleaner too.
- What stays: blurred fur and limbs where phones are far apart, and smears where only one camera looks. Those need more cameras.

### Each camera by itself

One phone in someone's hand used to make the whole take count as handheld. Now each camera is judged alone, and by its pictures: 7 of them
are compared, and most of what a camera on a stand sees stays in place. Of 59 movies of phones, those in hands had at most 1% of it in place,
and those on stands at least 35%. Going by the phone's turn alone, two that drifted by less than 6° had counted as standing.

In a mixed take, a camera that stood still is placed by 4 frames instead of every second one, keeps one place, and shows what differs from
its empty room. Against `main` before this, one camera held out, 1 s, 1,000 steps, one run each, full frame, not aligned:

| | Cameras found in | Held-out view |
|---|---|---|
| Studio Take 4, 1 of 4 phones in a hand | 21 → 13 s | 14.16 → 14.26 dB |
| Studio Take 2, 1 of 4 phones in a hand | 21 → 13 s | 13.68 → 13.82 dB |
| Bed, all 4 in hands | 26 → 26 s | 21.04 → 20.82 dB |

So it is quicker, and about as good. Differences this small are within what two runs of the same differ by.

- **Recorded focal lengths** now also start cameras that moved. That changed little: +0.1 and +0.4 dB.
- **A phone's two lenses** aren't tied to each other when it moves. They were found within 0.4° of what the phone says anyway.
- **Clocks:** training learns how far they are off, unless all movies are from one take of Gossamer Capture. Spidermen won 0.2 to 0.3 dB and
  apt-dance-01 nothing. Movies that are badly lined up it only partly corrects: of a shift of one frame (33 ms) that we made on purpose, it found
  12 ms in 3,000 steps. Depth now moves along with the clocks, which changed neither that nor the scores.
- **Not tested:** phones of Gossamer Capture together with other cameras. We have no such take.

**Held-out views of takes with moving cameras used to score too well.** The cameras held out still took part in measuring depth, and in dropping
depth that others contradict. They don't anymore, so scores from before, the table above included, can't be compared with newer ones. Camera
positions are still found with all movies. Same settings as above, mean of 3 seeds, performers / full frame:

| Held out | With the leak | Without |
|---|---|---|
| Studio Take 4, movie 4 | 19.71 / 14.35 dB | 19.54 / 14.36 dB |
| Take 5, movie 1 | 15.83 / 16.70 dB | 11.91 / 13.90 dB |
| Take 5, movie 2 | 16.08 / 12.39 dB | 14.85 / 12.20 dB |

"Without" also has the change to clocks and depth. With clocks off, one run each, Take 5's movie 1 still lost 2.2 / 2.0 dB. Without the held-out
camera, fewer wrong depths are dropped there: training starts from 496,000 points of depth instead of 346,000. Trainings that hold out none are
not affected.

### Tried without gain

- **What moves between moments, for takes where all cameras stand.** People alone are looked for there once most cameras see some, so animals
  are missed. Comparing moments as in mixed takes won 0.3 to 0.7 dB on spidermen, but lost 1 dB on one camera of apt-dance-01, with both of two
  seeds.

Same test, cameras corrected, 2 runs unless it says otherwise. Performers / full frame in dB. The code is not in Gossamer.

| | Dance, 5 cameras | spidermen-01, 5 cameras | Joika, Take 5 |
|---|---|---|---|
| To compare with (3 runs) | 22.9 / 21.3 | 26.0 / 21.5 | 15.5 / 16.5 |
| Twice the steps | 23.8 / 21.5 | 26.0 / 21.5 | **13.8 / 14.8** (3 runs) |
| Twice the steps, 20% of splats left out | 24.0 / 21.4 | 26.5 / 22.5 | 15.1 / 15.7 |
| New splats where depth shows a hole | 23.4 / 21.3 | 26.1 / 21.8 | 15.3 / 16.2 |
| Frames in which much changes, more often | 23.3 / 21.5 | 26.0 / 21.4 | 15.4 / 16.3 |

- **More steps are no cure for views in between.** They match the training pictures better, by 0.3 to 1.1 dB, yet our own take loses 1.7 dB between its
  phones. Only the dance gains. So the limit of 10,000 steps stays. Dropping splats makes up for most of the loss, not for all.
- **Nor with 19 cameras,** in one run per length on 1 s of spidermen-01, cameras 12 and 10 held out. From 1,000 to 4,000 steps, training frames go from
  33.1 to 35.9 dB, but performers from 26.6 / 24.2 to 26.1 / 23.7 dB. That looks like overfitting. 12,000 steps were not finished.
- **Depth finds few holes:** 1,000 to 5,000, next to 230,000 to 300,000 splats. Starting points from depth have filled them already.
- **Looking more at fast frames** gains 0.4 dB on the dance's performers and nothing elsewhere.
- **Skipping splats that don't show at a moment** before working out where they are saves no time: 35 s before, 35 to 41 s with it.
- **The full opacity gradient under dropout.** What stays gets more opaque to make up for what is left out, by 1.43 at 30%. The gradient leaves that
  factor out, like InstantGS does with its filter. With it, performers of spidermen-01 get 26.3 instead of 26.2 dB and the full frame 22.3 as
  before; Truck with 30 photos stays at 22.1 dB. 3 runs each. Adam evens out constant factors.
- **Letting the GPU start the second half of a step by itself,** instead of waiting for the CPU to read how many splats show. The GPU is idle there for
  0.6 to 0.75 ms per step: 1.9% of training on Studio Take 4, 4.5% on Truck with 30 photos.

**Depth Anything 3 for photos,** for scenes without LiDAR: a loss from its depth, weight 0.1, and up to 100,000 more points to start from. PSNR, 2 runs, before
splats were dropped:

| | Truck | | | Stump | | | Bonsai | | |
|---|---|---|---|---|---|---|---|---|---|
| Photos | 219 | 55 | 22 | 109 | 28 | 11 | 255 | 64 | 26 |
| Without | 25.4 | 23.4 | 20.3 | 27.1 | 22.1 | 18.0 | 30.7 | 29.8 | 25.2 |
| Loss | 25.3 | 23.6 | 20.4 | 27.1 | 22.2 | 18.2 | 30.6 | 29.6 | 25.1 |
| Loss and points | 25.3 | 23.3 | 20.0 | 27.0 | 22.3 | 18.4 | 30.5 | 29.2 | 24.0 |

- **The loss gains at most 0.2 dB, and only with few photos.** Dropping splats gains more, for free. The points cost Bonsai over 1 dB.

### Go by what phones say about their lenses

For cameras on stands. Gossamer Capture records the focal length of each lens, and where the second one sits next to the first.

- **The focal length replaces the network's guess.** Our solve had that of one phone 13% too long in Studio Take 4, and 14% too short in Take 2. Finding
  the cameras of each frame, which goes by far more points, agrees with the phones to about 1.5% for main lenses, and 3% for one ultra wide.
  In Take 2, main lenses end up 0.6 to 2.2% of the span from where that puts them, instead of 1.2 to 5.0%. In Take 4 the two ways of finding cameras
  disagree by far more, with or without this, so it can't tell which is right.
- **Second lenses are placed, and trained on.** They were left out before. They start where the phone says, and are corrected by details that the first
  lenses agree on. In Take 2 they end up about 1% of the span off.

Full frame of a phone held out, 1 s, 1,500 steps, one run each, not aligned:

| | Without, dB | **With both, dB** | SSIM |
|---|---|---|---|
| Take 2, iPhone X 93B9 | 13.7 | 13.7 | 0.672 → 0.704 |
| Take 2, iPhone X 15CA | 14.0 | **15.4** | 0.610 → 0.658 |
| Take 4, iPhone X 93B9 | 12.5 | **13.0** | 0.625 → 0.648 |
| Take 4, iPhone X 15CA | 11.2 | 11.4 | 0.556 → 0.590 |

- **The performers' score can't be used in these takes.** It went down on one phone held out (17.2 → 14.7, and 15.8 → 0.0) and up on the other (10.7 → 12.7,
  8.8 → 11.3). It goes by silhouettes, which cover 0% of some views, and most runs found no starting points on whoever moves. Cause not looked into.
- The focal length alone, without second lenses, changed the full frame by -0.1 and -0.3 dB on the first phone.

**Next, not started: decide per phone, not per scene.** One phone that moved makes all of them count as moving, so those on stands lose the empty room and
their one fixed place. Take 5 is such a case: two of five moved. Phones on stands should get one camera, others a path, all solved together. The solve for
each frame is the place for it. The import already knows which phones turned.

**Also missing: a test on real takes.** No automated test uses them. Focal lengths against those recorded, and how the two lenses of a phone sit, need no
training and would have shown the wrong focal lengths above.

### All of it together

Everything of pull requests 43 and 44 against `main` before them, on 2027-01-01: camera correction, dropout, the faster solve, faster matching, the zoom fix, and lens hints. M1 Max,
one run each, movies 1 s long, not aligned. Full frame for movies.

| | Before, dB | **Together, dB** | SSIM | Finding cameras | Training |
|---|---|---|---|---|---|
| Bonsai, photos | 32.96 | 32.95 | 0.954 → 0.954 | 26.4 → **20.7 s** | 27.7 → 27.0 s |
| Truck, photos | 27.12 | 27.13 | 0.906 → 0.906 | 12.1 → **10.6 s** | 14.2 → 14.1 s |
| Bed in hands, phone 2 held out | 16.8 | **19.2** | 0.656 → 0.785 | 17.9 → 15.8 s | 67 → 79 s |
| Bed in hands, phone 4, first lens | 16.1 | 16.5 | 0.571 → 0.628 | 19.0 → 16.5 s | 68 → 78 s |
| Bed in hands, phone 4, second lens | 12.8 | 13.4 | 0.445 → 0.529 | | |
| Studio Take 2 on stands, one phone | 12.7 | **13.9** | 0.609 → 0.700 | 19.6 → 23.0 s | 64 → 88 s |

- **Moving splats train slower:** 14 to 17% in hands, 36% on stands, where there are two more lenses to train on. In hands, that is
  [the price of dropout](#why-dropout-takes-longer), and worth it. Stands were not looked into.

### Why dropout takes longer

Looked into on 2027-01-01 with the bed in hands, 1 s, 3,000 steps, phones 2 and 3 held out in turn. Other work shared the GPU, so this goes by
how much there was to draw, not by seconds. Compared with neither dropout nor camera correction, 1 run each:

| | Splats in the end | Pairs of tile and splat |
|---|---|---|
| Camera correction | -1 to +1% | less than +1% |
| Dropout | +17 to 18% | **+21 to 25%** |
| Both | +14 to 15% | +21 to 24% |

Camera correction's own gradients take another 4% of the GPU's time. Dropout brings nearly all of the quality, so both stay.

**Tried, and not kept:**

- **Fading that makes up for dropout.** A splat left out of a view doesn't fade with it, so more of them stay. Fading the others by more brings
  the number down to +2 to 6%, but pairs only to +18 to 20%, and costs 0.8 to 1.1 dB (full frame, aligned, 1 run per phone).
- **A cutoff for faint edges that grows with dropout.** Splats that stay are drawn up to 1 / 0.7 times as opaque, so their edges reach farther out
  than in finished splats. 4 to 5% fewer pairs, but the full frame was no better in any of 4 comparisons, and 0.7 dB worse on average.
  Runs with the same settings differ by up to 1.6 dB, so this is not certain.
- **Finding the cameras' gradients in `adamStep`,** which needs the same gradients of splats. Slower: 8.9 s for the merged step, 8.0 s for the two
  apart. Probably too much for the GPU's registers.
- **Smaller savings, 1% of the time at best, not worth the change:** no camera gradients in the first tenth of training, where nothing uses them, and none
  for splats without a gradient (not measured). Deciding on dropout before working out where a splat has moved saved nothing we could measure.

## Starting motion

Points on whoever moves start at rest. Depth of neighboring moments could tell how they move, but first we looked at what that could gain at most: each
point started with the velocity that splats around it had at the end of a training with 4 times the steps. 1,000 steps, 2 runs each, mean in dB.

| | Performers, at rest | With known motion | Full frame, at rest | With known motion |
|---|---|---|---|---|
| spidermen-01, 5 cameras | 26.30 | 26.49 | 22.58 | 22.59 |
| apt-dance-01, 5 cameras | 21.83 | 21.69 | 20.93 | 20.90 |
| Studio Take 4, 3 phones | 19.53 | 19.59 | 14.31 | 14.35 |

- **Not worth it.** Training finds the motion by itself, and motion from depth would be less exact than this. Nothing of it was built.
- Scored at the moments of frames. Frames in between, for slow motion, weren't looked at.

## What to try, in order

| | Idea | From | Why |
|---|---|---|---|
| Done | Constant opacity fading | 4C4D | [2.5 dB with 4 cameras](#fading) |
| Done | Silhouettes that don't rely on an empty room | our numbers | [2.5 dB on the full frame, 0.9 on performers](#telling-people-from-the-room) |
| 1 | Find out what limits spidermen-01 | [our worst result](#another-recording) | Silhouettes and, with 6 movies, cameras are ruled out as the main reason |
| Done | Correct the cameras while training | our numbers | [0.2 to 0.5 dB on three of four](#correct-the-cameras-while-training) |
| Done | Drop splats at random | DropGaussian | [Up to 1.1 dB with 5 cameras](#drop-splats-at-random) |
| Done | Background starting points from depth | all but 4C4D | [About 3 dB on the full frame with 4 cameras](#starting-points-from-depth) |
| Done | Depth from all cameras together, and a loss from it | all but 4C4D | [Results](#depth-from-all-cameras-together) |
| Dropped | New splats where checked depth finds a hole | D²-4DGS | [Few holes, no gain](#tried-without-gain) |
| 3 | Lifetimes that can't shrink | our numbers | For slow motion and frames in between. [Starting velocities gain nothing](#starting-motion) |
| 4 | Drop splats whose lifetime contains no frame | [Flash4DGS](#flash4dgs) | Cheap. They can only show between frames |
| 5 | Color that depends on the view, only for splats where several cameras agree that it helps | [Flash4DGS](#flash4dgs) | Less to go wrong with 4 cameras than for all splats, and smaller files |
| 6 | Invented views | the 6-camera paper | Last: a large network, and it hardly helps performers |

Apart from quality:

- **Review what runs on the CPU.** Finding cameras, silhouettes and starting points are the places to profile first.
- **Compare our rasterizer with [Flash4DGS's](#flash4dgs)**, for speed and for precision in 16 bits. Both come from InstantGS.

### Two more to know about

Papers we passed on are under [Not for now](RESEARCH.md#not-for-now).

Skimmed on 2026-12-26, and Flash4DGS again on 2026-12-31: the READMEs, and part of each paper. Nothing run. Numbers are the authors', on an RTX 4090.

| | What it is | Use for Gossamer |
|---|---|---|
| [Flash4DGS](https://github.com/BinCVER/Flash4DGS) ([paper](https://arxiv.org/abs/2612.30011), ICLR 2027, code released) | Trained per scene, from many known cameras. Splats start with one color each. Every 80 steps it tests on 8 views which of them would gain from color that varies with view and time, and keeps that only if other views improve as well. Neural3DV, since its update: 32.37 dB in 83 s and 67 MB | The test, and ideas from its rasterizer, see [below](#flash4dgs). It uses no depth, and leaves few cameras to future work |
| [GTR](https://github.com/Intellindust-AI-Lab/GTR) ([paper](https://arxiv.org/abs/2609.26590), ICLR 2027, code under MIT, no license found for the weights) | A fast backbone for one picture at a time: boxes, masks, poses, depth. 1.2 to 2.1 ms for finding objects | Low. It knows nothing of several cameras or of video, so it can't replace Depth Anything 3. It could one day replace RTMDet and EfficientTAM with one network, but its main layer would need a Metal version |

### Flash4DGS

New rasterizer and training code came out on 2026-12-26, and a revised paper on 2026-12-28. The code is now under Apache-2.0.

| Neural 3D Video, 6 scenes | First release | Now |
|---|---|---|
| Training | 6.4 minutes | 83 s, without loading data |
| Held-out camera | 32.34 dB | 32.37 dB |
| Size | 71 MB | 67 MB |

**Its test for color.** In the first release, giving all splats color that varies made it 31.48 dB and 342 MB. The last check, on views that had
no part in the choice, matters: without it 31.93 instead of 32.28 dB, and training takes 47% longer.

**Its rasterizer** is written in CUDA around InstantGS's sorting and 16-bit blending, as ours is in Metal. To compare with ours:

- It draws up to 4 cameras at different moments in one pass, and skips splats that hardly show at any of those moments.
- It works out where a moving splat is once, and shares that between the cameras.
- For long thin splats, it stores the flattened shape as a Cholesky factor, which keeps gradients exact in 16 bits.
- It stops blending before too little light is left for 16 bits, and sums colors behind a splat from the back.
- Its [notes](https://github.com/BinCVER/Flash4DGS/blob/main/rasterizer/README.md) give the error of each part against 64-bit math. A test of the
  same kind would tell whether ours has these problems at all.

**With few cameras** nothing is shown. The authors leave that to future work, and their test takes shapes and motion as given, which is what is
weakest with 4 phones. So look at it for speed first. That needs no new footage.

### Better depth

[MDA](https://github.com/biansy000/MDA) ([paper](https://arxiv.org/abs/2606.02552), ICLR 2027) predicts several possible depths per pixel and picks one instead of the
average. That removes most points floating between a person and the wall behind. It exists only for DA3 Giant and VGGT-1B, 5.4 and 4.6 GB. Weights are
marked Apache-2.0, but the DA3 one is fine-tuned from Giant, which is noncommercial. It only changes the last layers, so a small version could build on our port, but would
have to be trained: the authors used 10,000 steps on 4 RTX Pro 6000. For later, if edges turn out to matter.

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
