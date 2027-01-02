# Research docket

Papers and code to look at later, and what came of those we tried. Numbers are the authors' own, on NVIDIA GPUs, unless it says that
we measured them. How Gossamer works today is in [Development](DEVELOPMENT.md). Splats that move have
[their own page](4DGS.md). Last checked on 2026-12-25, after 0.1, ZIPP on 2026-12-29,
hz604, GAIN-GS, PCAsplat, G4Splat and FAGS on 2026-12-31, and FlashSfM and InstantSfM on 2027-01-01. What we looked at and passed on is under [Not for now](#not-for-now).

## Goal

1. **VGGT-μ for the cameras.** Done, [in 0.1](#vggt-μ).
2. **SprintGS in the trainer.** Tried, nothing kept, see [below](#sprintgs-and-the-longest-list). Timing it led to a bigger gain of our own.
3. **ZIPP or LoMa for photos that SIFT can't place.** Next. SIFT itself stays: finding all cameras now takes 10 to 31 s, and [ZIPP would
   be slower](#zipp). Compare photos kept and held-out PSNR on few photos and on little texture. ZIPP first: its weights are now MIT, it runs
   once per photo rather than per pair, and Depth Anything 3, which we already have, can give it depth.
4. **Anything else below** that could still add speed or quality. Say which rows to drop, and why.

## Finding cameras

| | What it does | What it could do for Gossamer | Catch | Status |
|---|---|---|---|---|
| [VGGT-μ](https://github.com/davnords/VGGT-Mu) ([paper](https://arxiv.org/abs/2611.36151), code MIT, its DINOv3 encoder under Meta's DINOv3 License) | Predicts only cameras, for hundreds of photos in one pass, from images 256 pixels wide. 120M parameters instead of VGGT-1B's 1,257M. Also says how sure it is of each pair. | Finds the rough cameras. It replaced VGGT-1B. | No depth. It was trained to imitate VGGT-Ω, whose license bars commercial use of its outputs, so ask before selling anything with it. | **In 0.1**, see [below](#vggt-μ) |
| [Keystone](https://arxiv.org/abs/2611.39121) | Rough cameras from any network, then rounds of matching, triangulation and bundle adjustment. Finds that good refinement matters more than good starting cameras. | Close to what we do. VGGT-μ's own version uses LoMa and gets a pose AUC at 1° of about 83 on ETH3D in 5 s per scene. It only links matches that agree with the cameras in 3D, and tightens the limit from 16 to 4 pixels. | Nothing to port, only choices to compare with ours. | Abstract read |
| [LoMa](https://github.com/davnords/LoMa) ([paper](https://arxiv.org/abs/2604.04931), code MIT and Apache-2.0) | Learned details and matcher, trained on far more data than LightGlue. | Replace SIFT where photos overlap little or a texture repeats: +18.6 points over ALIKED+LightGlue on the authors' hard pairs. [Weights trained only on commercially licensed data](https://github.com/davnords/storage/releases/tag/loma) exist. | A network per pair of photos, and we compare thousands of pairs. Its speed on a Mac is unknown. | After ZIPP. README and parts of the paper read |
| [UltraMatch](https://arxiv.org/abs/2609.36980) | Matches without details to find first, and without comparing everything with everything. | 1.67 times as fast as SuperPoint+LightGlue in 0.44 GB, if LoMa is too slow. | Accuracy is "competitive", not better. License not checked. | Abstract read |
| [GLUEMAP](https://github.com/colmap/gluemap) ([paper](https://arxiv.org/abs/2605.26103), CVPR 2026) | Many small network reconstructions, averaged into one, then bundle adjustment with SIFT and the network's own tracks. | Its extra tracks hold photos that SIFT can't. | Several stages, some of which VGGT-μ makes unnecessary. | Abstract read |
| [MVDG](https://arxiv.org/abs/2610.01098) | Tells look-alike sides of a thing apart from VGGT's features, for all photos at once. | Truck's two sides looked alike to us too. | Needs features of VGGT-1B, which we no longer have. Our own checks now place all of Truck. | Abstract read |
| [ZIPP](https://github.com/xth430/zipp) ([paper](https://arxiv.org/abs/2612.33552), code MIT, [ZIPP-Commercial weights](https://huggingface.co/tianhanxu/zipp-commercial) MIT, original weights CC BY-NC 4.0) | Refines a network's cameras to pixel precision. A small CNN runs once per photo, sampled points are aligned around where they should appear, then bundle adjustment. | Place photos that SIFT leaves out. ETH3D, pose AUC at 1°: 23.3 to 87.1 from VGGT-Ω with the original weights, 5.6 to 77.3 from VGGT-1B-Commercial with the MIT ones. | Needs a rough depth for every photo, or a COLMAP model with points. VGGT-μ gives only cameras. Written for CUDA, so it has to be ported. | **Next to try**, see [below](#zipp). Paper and code read, not run |
| [DMap](https://github.com/cvg/dmap) ([paper](https://arxiv.org/abs/2612.35478), code Apache-2.0, weights noncommercial) | Matches every pixel to 8 to 16 other photos, then solves for cameras and depth together. | Better cameras where there is little texture, and dense points to start training from. | Its matchers are trained on VGGT-Ω, Pi4 or LoopMap, not VGGT-μ. Several networks to port. | README and paper summary read |
| [dmap-mlx](https://github.com/vanch007/dmap-mlx) (code Apache-2.0, [weights](https://huggingface.co/vanch007/DMap-Pi4-MLX) CC BY-NC 4.0) | DMap on Apple silicon, with MLX and Metal and no PyTorch, starting from Pi4. | Shows what DMap costs on a Mac, and is a reference to check a port of our own against. Its Metal kernels for matching could be a start. | On an M3 Max, 24 photos take 43 to 56 s and 32 take 92 to 94 s, mostly in Pi4 and the matcher's last step, in 3.7 GB. We place all 251 of Truck in 34 s on an M1 Max. Written in Python, with one focal length per camera and no lens distortion. | README and file list read, not run |
| [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3), [MDA](https://github.com/biansy000/MDA) | Cameras and depth from any number of pictures. MDA adds clean edges. | Depth for [splats that move](4DGS.md#better-depth), where they come first. Also the depth that [ZIPP](#zipp) needs. | See there. | Depth Anything 3 is in use for splats that move, through MPS-DepthAnything3. MDA: README read |
| [VGGT-Ω](https://github.com/facebookresearch/vggt-omega) (noncommercial research license) | Successor of VGGT-1B, with depth. | What ZIPP and DMap start from. | VGGT-μ's authors report better cameras than its, for far less work. Its license rules out commercial use, and its weights need an access request. | License read |
| [hz604](https://github.com/giogio444/heuristic-learning/tree/main/camera), from Heuristic Learning ([paper](https://arxiv.org/abs/2612.48653), code MIT) | Finds how one camera moved through a room where people move too. SIFT, bundle adjustment and optical flow in 758 lines, no network. | Better cameras for handheld movies: three parts of its solver are missing from ours. | Gains on 7 of 17 clips, level with WildPose on the other 10. No test of what each part adds. | **Waiting for more footage**, see [below](#cameras-among-moving-people). Code and parts of the paper read, not run |
| [FlashSfM](https://github.com/harryzhangzhx/FlashSfM) ([paper](https://arxiv.org/abs/2612.45186), code Apache-2.0) | Finds all cameras at once from SIFT alone, without a network, then trains with InstantGS. 0.42 s on average for Mip-NeRF 360 on an RTX 4090, with a pose AUC at 1° of 88.8, or 90.9 in 0.63 s. GLOMAP: 94.4 in 331 s. | Two parts: its [first solves use few points](#flashsfm), and it compares more photos where a scene barely holds together. | Weak with few photos that overlap little. No fisheye, rolling shutter or moving people. Dense starting points from matched patches gain it only 0.1 to 0.2 dB. | **First part tried**, see [below](#flashsfm). Paper and code read, not run |
| [InstantSfM](https://github.com/cre185/InstantSfM) ([paper](https://arxiv.org/abs/2510.13310), code CC BY-NC 4.0) | Finds all cameras at once from COLMAP's or learned details, in PyTorch with CUDA. Can take depth and masks as well. | One idea for [handheld movies](#cameras-among-moving-people): a masked thing is only left out if its matches disagree with the still room, so whoever sits still keeps helping. | Nothing in its solver that ours needs. FlashSfM's authors measured 292 s for Mip-NeRF 360, with a lower pose AUC than GLOMAP's. Made for CUDA's sparse solvers. | For when handheld footage is there. README and its filter for moving things read, not run |

### VGGT-μ

Measured on 2026-12-25, when it replaced VGGT-1B, with every 8th photo held out. For today's numbers, see
[Benchmarks](DEVELOPMENT.md#benchmarks).

| | Finding cameras, VGGT-1B | With VGGT-μ | PSNR before | PSNR with VGGT-μ |
|---|---|---|---|---|
| Truck, 251 photos | 46 s | 31 s | 25.33 | 25.34 |
| Stump, 125 photos | 38 s | 19 s | 27.71 | 27.67 |
| Bonsai, 292 photos | 90 s | 74 s | 31.52 | 31.60 |

- It guesses at most 100 cameras. All 292 of Bonsai took 28 s longer and gave the same result. PSNR was measured with all of them.
- The first two blocks of its encoder need 32-bit attention; scores reach 5 million there.
- Its confidence per pair must not decide which photos are matched: on Stump that lost 109 of 125. Its encoder's descriptions do well.

### ZIPP

Looked at again on 2026-12-29, after its author [told us](https://github.com/Fabric-Project/Gossamer/issues/35) of ZIPP-Commercial, weights
under the MIT license. They were trained on BlendedMVS, Hypersim and TartanAir V2 and do about as well as the original ones: 77.3 against
77.4 on ETH3D (AUC at 1°), and 66.6 against 68.4 on Texture-Poor SfM (AUC at 3°), both from VGGT-1B-Commercial.

**Not in place of SIFT.** On an M1 Max, a network of the same shape as ZIPP's CNN, with random weights in 16-bit floats, takes about 37 ms per
photo at the default 624 x 416, and about 150 ms more for the high-resolution setting. Depth Anything 3 Base adds about 35 ms per photo at
504 x 280. For Truck that makes about 18 s before anything is aligned, by calculation, where we now find all cameras in 14 s:

| Seconds, one run each | Network | Matching, and waiting for details | First solve, placing | Last solve | All |
|---|---|---|---|---|---|
| Truck, 251 photos | 4.4 | 2.5 | 2.2 | 4.4 | 14.0 |
| Stump, 125 photos | 4.6 | 2.4 | 1.2 | 1.0 | 9.7 |
| Bonsai, 292 photos | 6.2 | 10.4 | 4.1 | 9.1 | 30.9 |

**Not after our last solve either.** Starting from COLMAP's cameras and points, ZIPP reaches 84.6 on ETH3D, and COLMAP's own bundle adjustment
with all intrinsics free 84.7. Ours frees focal lengths, distortion and centers already. Only with depth from MoGe-2 did ZIPP get further, to 86.7.

**For photos that SIFT leaves out.** There VGGT-μ's guesses are good, but too few details match to confirm them:

| Photos of Truck | Guessed cameras, rotation error | Placed today |
|---|---|---|
| 20 | 0.72° median, 1.24° at most | 10 |
| 30 | 0.51° median, 1.21° at most | 21 |
| 40 | 0.47° median, 1.18° at most | 40 |

ZIPP needs no distinct details, only a start that is about right: in the paper, turning every camera by 8° costs it 1.5 points on ETH3D (84.1
to 82.6), though 13 where there is little texture (68.8 to 55.4). For 20 photos, the CNN and depth would take about 1.5 s.

To try, in this order:

1. Depth from Depth Anything 3 Base, given VGGT-μ's cameras, so both have one scale. We know of no test of ZIPP with this pair. The paper used
   Large and Giant, with their own cameras. MoGe-2's weights are noncommercial, says ZIPP's author.
2. Port the CNN (44 MB, half of that in 16-bit floats) to MPSGraph and the alignment to a Metal kernel. Check both against the authors' code.
3. Hand each sampled pixel and where it was found to `BundleAdjuster` as a track. It weighs all observations alike; ZIPP gives each its own
   uncertainty, which may have to be added.
4. Run it only if photos are left out. Keep it if more of Truck's 20 and 30 photos are placed, as exactly as the others, and Truck, Stump and
   Bonsai in full stay as they are. A wrongly placed photo is worse than one left out, so our checks for look-alike sides have to hold.

**Later:** takes of Gossamer Capture come with poses and LiDAR depth, which is all that ZIPP starts from, without Depth Anything 3.

The other license to settle before selling anything is still [VGGT-μ's](#finding-cameras), not ZIPP's.

### FlashSfM

Looked at on 2027-01-01. No step is new by itself; the speed comes from leaving out work and from a GPU that takes big batches. All its times
are from an RTX 4090 after a warm-up run, so they can't be compared with ours.

**Two parts to take from it:**

1. **First solves with few points.** Its early rounds use only the points that are among the 100 longest tracks of any photo, and the last ones all. Ours
   use nearly all points in every round. Solving and placing takes about 7 of Truck's 14 s, and 13 of Bonsai's 31 s.
2. **Comparing again where a scene barely holds together.** We choose once which photos to compare. It looks for pairs whose photos have few
   partners in common, and compares the photos around them, round after round. On Tanks and Temples that raises the mean pose AUC at 1° from
   83.4 to 85.1, all of it from two large buildings (Courthouse 56 to 75, Palace 32 to 49). Try it on the CRT's close-ups, of which we place 34 of 54.

**The first part, tried on 2027-01-01** (now in `main`): all solves but the very last go by 200 points per photo, and at least 10 per two
photos that share any. That is 3,000 instead of 162,000 points on Bonsai. Two or three runs each on an M1 Max, without training running beside it:

| | Cameras, before | After | Held-out PSNR, before (2 runs) | After |
|---|---|---|---|---|
| Truck | 11.6–12.0 s | 11.3–11.8 s | 27.12, 27.09 | 27.12, 27.15 |
| Stump | 8.8–9.0 s | 8.8–8.9 s | 28.09, 28.10 | 28.09, 28.06 |
| Bonsai | 25.2–26.2 s | 23.6–23.8 s | 32.90, 32.98 | 32.93, 32.94 |

- **Same cameras, but only many photos get faster.** Our solver was not slow: it took 2.7 s of Truck's 12 s and 5 s of Bonsai's 25 s. The last
  solve needs all points, and takes 1.5 s of those on Bonsai.
- **Fewer than 50 photos keep all points.** With 24 of Bonsai's, one camera ended up 2.7% of the scene's radius off instead of 0.6%.
- **Together with fading by cameras, camera correction and dropout,** against `main` before them, 2 runs each. Bonsai, all 292 photos: 54.1 to 51.0 s from photos to splat,
  at 32.95 dB both times. With 30 photos, 26 of them trained on: 20.8 to 21.4 dB, from dropout.
- **Matching was the bigger target, and is now nearly twice as fast** (now in `main`, on top of the faster solve). The first comparison of two
  details goes by 32 numbers instead of 48 to 56, and the four best are still compared exactly. Bonsai 8.7 to 4.9 s, Truck 2.6 to 1.4 s, Stump 2.7 to
  1.8 s, with the same cameras. 24 numbers lose 3.5% of Bonsai's good matches, and 16 lose 16%.
- **All layers together, Bonsai:** 54.1 s before, 51.0 s with the faster solve, 47.0 s with faster matching too, at 32.95 dB.
- **Not tried: skipping pairs of photos that share nothing.** Many pairs end with no usable match. Comparing only the largest details first could find
  them early, but may lose good matches. Count both before building it.
- **Found on the way, and fixed:** 474 of Bonsai's 2,871 pairs with over 300 matches kept none of them. The check of a pair also corrects its zoom, but
  measured errors with the focal length from before, so zooming in made every error look smaller. The more matches, the harder they pulled. Now 473 of
  the 474 keep theirs. Cameras of Bonsai, Truck and Stump hardly change, for other pairs made up for it. Movies of cameras that moved use the same code.
- **The faster solve and movies.** In a take of 4 phones in hands, it finds cameras in 31 instead of 34 s, but the lenses come out differently: 6 lenses
  share about 1,100 points. On two phones held out, scores are mixed. Keeping 2,000 points per lens brought the lenses back, but no better picture on the
  one phone that was scored, so it is not in.

**Done since, in another way:** starting points from matched patches, which gain 0.1 to 0.2 dB there. See [RapidGS](#rapidgs).

### Sides that share too little

With 15 to 32 photos around a thing, its sides see too little of each other for SIFT. Each side is solved well, but all except the largest were thrown
away. Since January 2027, a side stays where VGGT-μ saw it, if VGGT-μ was within 2° (median) inside both sets and some matches link them.
Every 4th photo held out, 1,000 steps, 3 runs each:

| | Photos placed | Held-out photos that were placed before | Held-out photos that were missing |
|---|---|---|---|
| Truck, 20 photos | 10 → 16 | 16.7 → 17.1 dB | 11.6 dB |
| Truck, 25 photos | 12 → 21 | 18.4 → 18.5 dB | 14 to 17 dB |
| Stump, 32 photos | 14 → 21 | 22.0 → 22.0 dB | 15 to 18 dB |

Photos placed are counted without holding any out. Cameras were up to 1.5% of the scene's radius off on Truck and 4.5% on Stump, against 0.3 and 0.5% of the fewer ones before.
Stump with 20 photos still keeps only 7, and with 12 finds no cameras at all.

Tried first, without gain: matching weak pairs again along the lines on which their cameras put details (one more photo of Truck's 20, none elsewhere), and
details that allow for slanted surfaces (6 more of Truck's 22, but 10 fewer of its 30). So no matching of SIFT details bridges these gaps.

### Better points for the rough solve

With many photos, the first solves go by about 1,000 points, those seen in the most photos. Focal lengths are then 0.1 to 0.8% off until the last solve, which
uses all points. Points near the borders or seen from wide angles might hold them better. To see what that could give at most, all solves used all points:

| | Rotation, median and largest | Position, median and largest | Focal length against COLMAP's | Cameras found after |
|---|---|---|---|---|
| Stump, 125 photos | 0.12°, 0.36° → 0.11°, 0.36° | 0.08%, 1.04% → 0.08%, 1.05% | same | 13.4 → 13.2 s |
| Truck, 251 photos | 0.18°, 0.60° → 0.18°, 0.57° | 0.05%, 0.15% → same | same | 15.6 → 15.6 s |
| Bonsai, 292 photos | 0.42°, 0.58° → same | 0.10%, 0.30% → same | same | 24.6 → 29.3 s |

- **Nothing to gain.** The last solve ends at the same cameras no matter where the rough one left off. One run each, while the GPU was busy with something else, so
  the times are only rough.

### Half of the details first

Tried in January 2027: compare half of each photo's details, which takes a quarter of the time, and all of them only for photos that fewer than
5 others share 200 matches with. Every photo was placed, with cameras as close to COLMAP's as before. 3 runs each, held out every 8th photo:

| | All details | | Half first | |
|---|---|---|---|---|
| Bonsai, 292 photos | 32.93 dB | 47.0 s | 32.90 dB | 41.0 s |
| Truck, 251 photos | 27.15 dB | 24.0 s | **26.98 dB** | 23.1 s |
| Stump, 125 photos | 28.07 dB | 32.3 s | 28.07 dB | 33.0 s |
| Truck, 30 photos | 20.69 dB | 14.0 s | 20.68 dB | 14.1 s |

Truck lost about the same in each run, maybe because training starts from 78,000 instead of 91,000 points. Not worth 1 s, so it is parked on the local
branch `two-step-matching`. Half for all photos placed only 20 of Truck's 30, and lost 1.8 dB.

### The center of each photo

Our own finding, on 2026-12-25. Gossamer assumed that every photo is centered on the lens, as COLMAP does by default. iPhones shift
their crop from photo to photo, and close up, where they use the ultra-wide lens, by up to 10% of the width. Photos from it were
placed 1.35 pixels off. Now the last solve finds each photo's center, held near the average for its lens.

| Held-out PSNR | Centers assumed | Centers found |
|---|---|---|
| 139 photos of a CRT, from two lenses | 22.1 dB, 129 placed | 24.3 dB, 136 placed |
| Truck | 25.36 dB | 25.81 dB |
| Stump | 27.69 dB | 27.82 dB |

- Finding each photo's zoom as well brought nothing on the CRT, and neither did forcing pixels to be square.
- Holding the centers more tightly cost quality on the CRT: 24.3 dB at 1% of the photo's longer side, 23.1 at 0.4%, 22.1 at 0.2%.
- **Still open:** the CRT's 54 close-ups alone place only 34.

### Cameras among moving people

Looked at on 2026-12-31. hz604 is the camera solver of Heuristic Learning; the rest of that repository is about robots and tracking.

| Mean error of the camera's position | hz604, 2 CPU cores | WildPose, NVIDIA A10 |
|---|---|---|
| Bonn, 4 clips | 14.37 mm | 24.04 mm |
| Bonn, 1 more clip | 9.76 mm | 21.32 mm |
| TUM, 2 clips | 6.25 mm | 11.33 mm |
| Wild-SLAM MoCap, 10 clips | 3.84 mm | 3.95 mm |
| **All 17** | **6.95 mm** | **10.56 mm** |
| Seconds per clip | 72 | 464 |

One of the 17 clips was also used to find faults while the solver was written. All show rooms, at about 512 x 384, with a known lens.

What it does and we don't:

- **Trust per point.** A point that keeps disagreeing with the still room loses influence in all photos at once. `BundleAdjuster` weighs each
  observation on its own.
- **Rolling shutter.** It solves for one delay between the top and bottom rows of a frame. We don't model it at all.
- **Checking stretches against each other.** It solves overlapping stretches of the movie. If the turn between two of them changes along
  their overlap, it places one again from the other.

Our own gap: `CameraFinder.findPaths` places the frames of handheld movies without knowing where people are. Their masks are only made
afterwards, in `MoviePreparation.comparePaths`. So matches on people can pull the cameras off. How much that costs is not measured.

**First, more footage.** We have one handheld take of several phones, and changes picked on it would only fit that take. Useful would be:

- several rooms and people, with little and with much movement
- people who fill much of the picture, and some who sit still and then get up
- slow and fast camera movement, and older phones too, whose shutters may roll more slowly
- 4 or more phones each time, so that one can be held out
- some takes set aside, and only looked at once a change is chosen

**Then, one change at a time:**

1. Leave out details on people, with the masks we already make. Our own idea, and the smallest change. InstantSfM does much the same, but
   keeps people whose matches agree with the room. Compare both.
2. Trust per point.
3. Rolling shutter. Phones differ, so one delay per lens rather than one for all.
4. Checking stretches against each other, only if cameras are seen to drift.

Keep a change if held-out phones look better on most takes, including those set aside, and Truck, Stump and Bonsai get no worse. Its limits in
pixels were chosen for small pictures, so they shouldn't be copied as they are.

## Training

InstantGS is already newer and faster than nearly everything here, so only parts are of interest.

| | What it does | What it could do for Gossamer | Catch | Status |
|---|---|---|---|---|
| [SprintGS](https://arxiv.org/abs/2611.33796) | Computes loss and gradient in one pass, gives splats a smaller footprint early on, and removes finished, nearly clear splats. | Three separate changes to try. Each shortened training in the paper, and the loss barely affects quality. 2.15 times as fast as FastGS in total. | Measured on FastGS, and InstantGS already does some of this. The gain for us is unknown. | Tried 2026-12-25, dropped |
| [SHrank](https://arxiv.org/abs/2611.38391) | An optimizer that keeps far less state for view-dependent color. | 1.7 times less peak memory at equal quality, for full-size photos on small Macs. | We just cut training memory by more than half, so it is not urgent. | Abstract read |
| [EDGS](https://arxiv.org/abs/2504.13204) (CVPR 2026) | Starts from dense matched points, so no splats have to be added later. | Sharper fine detail. | Its matching alone took about 76 s on an A100. A [later study](https://arxiv.org/abs/2603.20714) finds that dense starts bring no consistent gain in looks when splats are added well, as InstantGS does, though shapes get more accurate. | Parts read |
| [3DGS²-TR](https://arxiv.org/abs/2602.00395), [sampled second-order](https://arxiv.org/abs/2611.33698) | Better steps than Adam's, so fewer are needed. | Half the iterations in the first paper. | Neither adds splats while training. The first reports nothing below 7,000 steps, the second sees 64 views per step. | Tried 2026-12-30, dropped |

### RapidGS

[RapidGS](https://github.com/midooqaq/rapidgs) builds on InstantGS. README, benchmark and [camera handoff](https://github.com/midooqaq/rapidgs/blob/main/pipeline/rapid/handoff.py)
reviewed on 2027-01-01, not run. **Try starting training during the last camera solve.** First measure how much time is left once we know
which photos stay. On [Bonsai](#flashsfm) the last solve took 1.5 s. Starting there could save at most that much, even if the two jobs
never slow each other down. An earlier preview might still be worth it.

RapidGS searches along rays for depths that nearby photos agree on. It starts training splats there with provisional cameras, then moves
the splats when it installs the final cameras. The handoff expects the same photos in the same order. The authors report 3.99 ms for
initialization and 568.63 ms to finish training across 13 scenes on a warm RTX 5090, excluding PLY export. Their [released run](https://github.com/midooqaq/rapidgs/blob/main/benchmark/README.md)
averaged 578.02 ms and 27.119 dB. Evaluation photos helped find cameras but were excluded from training and color correction.
The gap to FlashSfM measures the whole pipeline. It tells us little about either change alone on a Mac.

1. **Measure overlap with our own points.** For still photos without LiDAR, save cameras and matched points just before the last solve.
   Replay both solutions offline first. Start from the early points in `SplatJob.makeTrainer`, pause before the first split or prune,
   align the two sets of camera centers by rotation, translation and scale, and apply that transform to splat centers, orientations and sizes.
   Switch to the final cameras and check reprojection error by photo. A single transform cannot correct individual camera shifts.
   Restart from final points if the photo set changes or alignment is poor. Compare with waiting for final cameras before trying concurrent runs.
2. **Test ray search separately with fixed final cameras.** Keep `initialSplats(matched)` as the control. In Metal, sample only gaps in
   projected track coverage, bound depths by nearby tracks and check patches in overlapping training photos. Reject ambiguous matches and
   keep the same starting count by replacing redundant points in crowded areas. Leave camera solving and LiDAR alone. Extra depth points
   [hurt Bonsai before](#flashsfm), so check thin edges and floaters as well as coverage. This could help sparse starts even if overlap saves little.

Use Truck, Stump, full Bonsai and 30-photo Bonsai with the same held-out photos and seeds. Record time from loading to first preview,
time to the baseline held-out PSNR, final PSNR at equal steps, peak memory and restarts. For concurrent runs also time the camera solve
itself to catch contention. Keep either change only if it improves time or picture quality consistently. Combine them last.
The upstream build needs CUDA and assumes equal image sizes and fixed focal length. Start with that subset and verify reuse terms before
copying any source. I couldn't confirm a top-level license.

### Second-order steps

Tried on 2026-12-30 with 500 steps instead of 1,000, on Truck. The diagonal of J^T J came from a backward pass over random images of -1 and 1, squared, which needs no forward derivatives and agreed with finite differences. Steps were the mean gradient divided by it, with a limit. Not the papers' code, and L1 and SSIM only entered as a constant.

| Optimizer | Held-out photos |
|---|---|
| Adam, 1,000 steps | 25.43 dB |
| Adam, 500 steps | 24.73 dB |
| Adam, 500 steps, 1.4 and 2 times the rates | 24.63 and 24.26 dB |
| Second-order for everything, best of 6 settings | 24.29 dB |
| Second-order for one kind of parameter, best and worst | 24.69 and 24.53 dB |
| Positions limited by each splat's own size, best of 6 settings | 24.75 dB |

Runs differ by about 0.02 dB. On Stump, second-order positions, scales and rotations were no better than Adam either: 26.65 dB at best, against 26.69. The extra backward pass was run at every step, which took a third longer.

### 16 bits, and what else was tried for speed

16-bit colors and harmonics, and boxes around every 32 splats, are in. These brought nothing on 2026-12-30:

- Padding projected splats from 28 to 32 bytes: 1 to 2% slower. Aligning harmonics to 16 bytes, 96 instead of 92 each: no faster.
- Running the optimizer over a list of only the splats that were seen: no faster.

### SprintGS, and the longest list

Tried on 2026-12-25 with COLMAP cameras and every 8th photo held out. The savings are from before the change further down.

| Change | Truck | Verdict |
|---|---|---|
| Loss and gradient in one pass | The loss takes 0.5 of 30 s | Nothing to gain |
| Backward pass that hands on 2 values instead of 9 | Ours already keeps only these two per pixel | Nothing to gain |
| Remove faint, settled splats sooner | 1 to 2 s, for 0.04 dB | Dropped |
| Smaller footprints early on | 2 to 4 s for 0.10 to 0.14 dB as in the paper; 1.9 s for nothing if only until iteration 400 | Dropped: saves nothing on Truck after the change below, and Stump took 2 s longer |

At 1/4 size, drawing took 0.47 µs times the longest list of splats in any one tile, whatever the total: one tile had 9,951 splats, the
median 415. The rest of the GPU waited. Lists above 512 are now cut into slices that are blended side by side and then joined. Tile
memory would not have helped, since the pixels being blended already stay in registers; the wait is for the chain of splats.

| Training, one run each unless noted | Before | After | PSNR before | PSNR after |
|---|---|---|---|---|
| Truck | 29.6 s (2 runs) | 19.2 s (3 runs) | 25.38 | 25.39 |
| Stump | 34.7 s | 31.7 s | 27.16 | 27.15 |
| Bonsai | 33.8 s | 29.1 s | 31.11 | 31.11 |

### RapidGS

[Code](https://github.com/midooqaq/rapidgs), read on 2027-01-01. No license was found, so ours is written from the idea alone. RapidGS starts all its splats from depth at which
nearby photos show the same. We use that only to fill places where matching found nothing. Every 6th pixel tries 192 depths against the 4 photos that see
most of the same from elsewhere, on the GPU. What stays must look alike in two of them, be clearer than any other depth, and be found by two
neighbors within 2%.

Every 8th photo held out, 1,000 steps, 3 runs each:

| | Without, dB | **With, dB** | SSIM | Points | Took |
|---|---|---|---|---|---|
| Truck, 30 photos | 20.60 | **20.81** | 0.744 → 0.752 | 10,000 + 15,000 | 0.3 s |
| Truck, 251 photos | 27.14 | **27.30** | 0.906 → 0.908 | 91,000 + 36,000 | 2.5 s |
| Stump, 125 photos | 28.07 | **28.16** | 0.824 → 0.827 | 56,000 + 14,000 | 1.9 s |
| Bonsai, 292 photos | 32.80 | **32.91** | 0.953 → 0.954 | 256,000 + 21,000 | 3.1 s |

- **Better in every run.** It ends with 3 to 5% more splats, but as many splats without these points don't help: Truck stays at 27.14 dB.
- **Points taken from a finished splat gain 0.35 dB on Truck** and 0.2 dB on Bonsai. What is missing are mostly places without texture, where photos can't be compared.
- Looser limits or more points made no difference, so these settings aren't fitted to our scenes.
- Off with LiDAR, and when photos don't fit into memory. Not tried for moving splats.
- **Not tried: starting to train before the last camera solve ends,** and moving the splats along when it does. Saves time only.

### GLINT

[Paper](https://arxiv.org/abs/2603.26181), [code](https://github.com/youngju-na/GLINT) (MIT), for scenes with glass. Read on 2027-01-01. Its separate splats for what shines through are a
different architecture, so not now. Its losses on depth and normals could be used alone. We tried one on depth, where nearby photos agree on it as
above, which needs no network. One run each:

| | Truck, 251 photos | Depth off by | Truck, 30 photos | Depth off by |
|---|---|---|---|---|
| Without | 27.29 dB | 1.65% | 20.86 dB | 2.55% |
| Weight 0.1 | 27.25 dB | 1.57% | 20.82 dB | 2.51% |
| Weight 0.5, first half of training | 27.30 dB | 1.49% | 20.85 dB | 2.38% |

- **Depth gets up to 10% more exact, pictures don't get better,** so it is not in. Worth another look for [surfaces](#surfaces). Depth was compared in held-out photos,
  where they agree with others.
- The paper shows gains only for glass, and only within its whole model. Normals, and less weight where colors change with the view, were not tried.

### What the backward pass wastes

The backward pass is the largest stage, so on 2026-12-30 temporary counters looked for work it could skip, at 7 steps from 50 to 900, one run each.

| | Truck | Stump | Bonsai | Worth a change from |
|---|---|---|---|---|
| Splats visited in a tile that change none of its pixels | 12 to 22% | 1 to 9% | 6 to 10% | 30% |
| Share of all atomic adds that go to the 1% of splats in the most tiles | 9 to 24% | 9 to 16% | 9 to 22% | 30% |

So neither a list of useful pairs from the forward pass nor separate sums for large splats is likely to pay for itself. Where a splat does change
a tile, it only reaches 6 to 19 of the 32 columns of 4 pixels, but smaller groups would need more atomic adds.

Other tile shapes were tried on 2026-12-30 on an M1 Max, each with one SIMD group per tile. Seconds to train, one run each; differences of
0.2 s are noise. PSNR stayed within 0.1 dB.

| Tile | Truck | Stump | Bonsai | Backward pass on Truck |
|---|---|---|---|---|
| **16 x 8** | 14.9 | 16.6 | 14.9 | 5.2 s |
| 8 x 16 | 14.9 | 16.6 | 14.8 | 5.3 s |
| 8 x 8 | 15.7 | 17.0 | 20.8 | 5.7 s |
| 16 x 16 | 16.1 | 18.8 | 16.2 | 6.3 s |
| 32 x 4 | 15.8 | 17.2 | 16.4 | |

So 16 x 8 stays. Smaller tiles waste fewer pixels but list each splat more often. No shape wins by more than 2% in any phase of
training either, so choosing one by image size is not worth it.

## Difficult photos

| | What it does | What it could do for Gossamer | Catch | Status |
|---|---|---|---|---|
| [InstantSplat](https://instantsplat.github.io) ([paper](https://arxiv.org/abs/2403.20309), code Apache-2.0, but it starts from DUSt3R, CC BY-NC-SA 4.0) | Splats from as few as 3 photos. A network (MASt3R) gives cameras and dense points, points seen twice are dropped, then cameras and splats are trained together. | Cameras that keep improving while splats train: for takes where few details match. Also dropping points that several frames saw, for LiDAR's. | Meant for few photos. It adds no splats later, and its times are for a handful of views. | Project page and abstract read |
| [4K4World](https://github.com/weiyixue999/4K4World) ([paper](https://arxiv.org/abs/2612.01299), code CC BY-NC 4.0) | A network that turns 3 to 9 photos of a still scene into splats in about 2 s, without training per scene. DL3DV at 2K, 5 photos: 24.5 dB, against 23.1 for the best per-scene training they tested. | A quick mode for a handful of photos. | Cameras must span less than 70° in all, so not for our [4 movies](4DGS.md). Still scenes only. About 20 GB of GPU memory, and sparse 3D convolutions that we would have to write. Not compared with InstantGS. | README and main results read on 2026-12-30. Not now. First see how Gossamer does on the same 5 photos |
| [InstantHDR](https://arxiv.org/abs/2603.11298) | Learns how each exposure maps to light. | Better than our one gain per color where exposures differ a lot. | A network trained on rendered scenes. | Abstract read |
| [LightFuse](https://arxiv.org/abs/2608.29269) | Joins scans taken under different light. | Mixing two shoots of one thing. Less pressing now: much of what we lost there came from the [centers](#the-center-of-each-photo), not the light. | Splits material from light with ray tracing: a research project of its own. | Abstract read |
| [CoherentGS](https://arxiv.org/abs/2512.10369) | Repairs few and blurry photos with generative networks. | Shaky movies. | Invents detail, and needs two large networks. | Abstract read |
| [S2D](https://arxiv.org/abs/2603.10893) | One-step diffusion that cleans up renders from few photos. | Sets of 20 to 30 photos. | Invents detail. | Abstract read |

## Meshes and surfaces

| | What it does | What it could do for Gossamer | Catch | Status |
|---|---|---|---|---|
| [SuGaR](https://github.com/Anttwo/SuGaR) ([paper](https://arxiv.org/abs/2311.12775), CVPR 2024, noncommercial license) | Pulls splats onto the surfaces of the scene while training, makes a mesh from them (Poisson reconstruction), then can tie splats to the mesh and train both together. | Export a mesh, or splats that can be posed, animated and edited through one. | Starts from 7,000 steps of ordinary training, where we take 1,000. Its README says a mesh takes 30 minutes on average on one GPU, before tying splats to it. | README read |
| [NeuMatEx](https://nvlabs.github.io/neumatex/) ([paper](https://arxiv.org/abs/2606.26715), ICLR 2027, no code linked) | Finds what a thing is made of from photos of it, given its mesh. A network predicts base color and a 6-number code per surface point, which covers clearcoat, dust, haze and fuzz, then path tracing refines them against the photos. | Relight a scanned object. Relit PSNR on 40 rendered objects: 33.1 dB, against 27.5 for ordinary (PBR) materials refined alike. | Works on a mesh, not splats, so a mesh export comes first. Needs the light around the object as a known HDR panorama. Single objects only, 15 minutes each on an A100 after a 1.3B-parameter network. On real photos its lead is small, and shiny parts can turn red. | Project page and parts of the paper read |
| [PCAsplat](https://arxiv.org/abs/2610.11011) (no official code yet) | Pulls each splat and its nearest neighbors onto a common plane while training, also those that no photo shows. | Fewer floaters inside and behind things, and splat centers that can be used as a point cloud or for a Poisson mesh. | New views get 0.3 to 0.5 dB worse. Meshes made the usual way, from rendered depth, hardly gain. | **For later, with mesh export**, see [below](#pcasplat). Paper read, not run |

### PCAsplat

Looked at on 2026-12-31. It adds to the loss how thick each splat's neighborhood is, from the covariance of the centers in it (PCA), and a
little for neighborhoods that are longer than wide. A second part turns splats to lie flat in that plane, which added almost nothing.

| | RaDe-GS, which it builds on | PCAsplat |
|---|---|---|
| Splat centers, distance to the scanned surface, DTU | 0.662 mm | 0.519 mm |
| Splat centers, F1 on Truck (higher is better) | 0.191 | 0.518 |
| Mesh from rendered depth, distance on DTU | 0.485 mm | 0.471 mm |
| New views, Mip-NeRF 360, indoor and outdoor | 30.74 and 25.17 dB | 30.46 and 24.70 dB |

The paper doesn't say how many neighbors it uses, nor the weights of the second part.

**Code to learn from:** [spirula-studio](https://github.com/harry7557558/spirula-studio/blob/main/docs/notes/pca-reg.md) has its own version for
CUDA and Vulkan, with thorough notes. It is under GPL-3.0, so read it, but write ours from the paper. Its notes on speed, on an RTX 5070:

- Neighbors from a window along a Morton curve made a training of 90 s 4 to 10% longer. An exact search at every step made it 79% longer.
- Even the better window finds only 66% of the true nearest neighbors. What that does to quality is not said.

What it would take here:

- Finding neighbors on the GPU. `KDTree` runs on the CPU and only for the first splats. `mortonOrder` does too, but shows the way.
- `adamStep` skips splats without a gradient from a photo, and those are the ones this is for.
- Weights of our own: they start it after 7,000 of 20,000 to 30,000 steps, and we take about 1,000. Its loss also depends on the scene's scale.
- For moving splats, neighbors at the same moment. The paper has none.

Our fading already removes many splats that no photo asks for, so expect less than in the paper. It doesn't change opacity, so it won't make
see-through people solid. spirula-studio has an experimental penalty for surfaces that let light through, which might, but shows no results.

**To try:** as an option for clean surfaces, on Truck, Stump and Bonsai. Keep it if floaters clearly drop, and held-out photos lose less than
about 0.1 dB.

## Objects

| | What it does | What it could do for Gossamer | Catch | Status |
|---|---|---|---|---|
| [GAIN-GS](https://github.com/SaintExup3ry/GAIN-GS) ([paper](https://arxiv.org/abs/2612.33904), AAAI 2027, noncommercial license) | Gives every splat the number of the object it belongs to, from masks of each photo that needn't agree with each other. | Click a person or thing, then extract or delete all of it, hidden splats included. | Needs masks of any object. Only tried on still scenes. | **Parked** on 2026-12-31, see [below](#gain-gs). README and parts of the paper and code read, not run |

### GAIN-GS

How it works: the median depth of a pixel picks the 7 splats around the surface there, which get that pixel's vote. Votes add up over all
photos. Splats with a clear result then teach a small network, made for each scene, to number the rest from their position and color.

- **The last step is the point of it.** On Replica, it raises the share of correct splats from 0.72 to 0.96. Rendered masks hardly change,
  at most 0.02 mIoU, so they can't be used to judge it.
- **Masks:** 0.85 mIoU on Mip-NeRF 360, against 0.82 for SemanticFoam and 0.81 for SAGA.
- **Time:** 29 to 46 minutes per scene on an A6000. Much of that is training the splats, and it can start from finished ones instead. Theirs
  are trained to follow surfaces, though, which ours are not.
- **Weak spots, by the authors:** things that most masks miss, things that are thin, clear or shiny, and things that touch. See-through
  people in our moving splats may suffer from the second.

**If we come back to it,** we need masks of any object (SAM 3 is not ported), a pass for median depth, the voting, and the small network.
`People` already finds people, so extracting only them could come first.

## Our own ideas

Not from papers. They build on what [Gossamer Capture](CAPTURE.md) records.

| | What it would do | Why it could work | What to find out first |
|---|---|---|---|
| Sharpen frames with the phone's motion | Tell from the accelerometer and gyroscope, together with a dense optical flow pass, how each pixel of each camera moved while the shutter was open. Then undo that blur frame by frame (deconvolution) before training. | The movie has every frame's exposure time and motion at 100 Hz or so. Turning alone moves all pixels in a known way; how far moving smears one depends on its depth, which LiDAR and flow tell. Blurry frames are dropped or left out today. | How much of the blur in real takes is camera motion, and whether undoing it beats picking sharper frames. Deconvolution can ring and add noise, which training may learn. The other way is to blur the splat's picture alike while training. Smearing the render instead, by turning alone, [brought nothing](CAPTURE.md#tried-without-gain). |

### Where the time goes

Cameras are now [placed while filming](CAPTURE.md#poses-recorded-while-filming), by our own tracker. These are the times from before that, on which the idea was based.

A 36 s take on an M1 Max, one run each. Most of the time goes to finding cameras, not to training.

| Seconds | All 436 frames | 80 frames, the phone's settings | With a pose for every frame |
|---|---|---|---|
| Read the movie, pick frames | 8 | 9 | Not needed, if sharpness is recorded too |
| Read frames, network | 11 | 2 | Not needed |
| Find details | 12 | 2 | Stays |
| Match them | 14 | 2 | Fewer pairs, as poses tell which frames see the same |
| First solve, place the rest | 18 | 1 | Not needed |
| Last solve | 40 | 1 | Stays, but starts closer |
| Train, with preparing | 52 | 20 | Stays |
| **Total** | **155** | **36** | About 37 s and 12 s less, before faster matching and solving |

On an iPhone 14 Pro with 80 frames, finding cameras takes 53 of 148 s, and training most of the rest. So poses save the most on a Mac with many
frames, and a third at most on the phone.

## Files

| | What it does | What it could do for Gossamer | Catch | Status |
|---|---|---|---|---|
| [KISS-GS](https://arxiv.org/abs/2608.26948) | Packs a finished splat into ordinary image files (SOG-XT). | A small export, separate from training: 6.6 times smaller before any pruning. | Fabric would need to read it. SPZ is the simpler first step: it is being added to glTF. | Abstract read |

## Not for now

Looked at, and not planned, for still and moving splats alike. Each says what would make us look again, so nobody has to read it twice for
nothing. Papers with a use in sight stay in the sections above.

| | What it does | Why not now | Look again if | Looked at |
|---|---|---|---|---|
| [G4Splat](https://github.com/DaLi-Jack/G4Splat) ([paper](https://arxiv.org/abs/2510.12099), ICLR 2026, code Apache-2.0) | Rebuilds rooms from about 5 photos. Finds walls, floors and tables, takes depth from those planes, and lets a video diffusion model invent what no photo shows. | Only still scenes. With 5 photos of Replica, planes alone take the surface error from 10.60 to 8.73 cm, but new views from 17.85 to 17.63 dB. The gain to 23.90 dB needs the diffusion model too, and 73 minutes on an A100. | Dark or blank walls keep getting bad depth, or we export meshes. Then try only the depth from planes, on top of Depth Anything 3. | 2026-12-31, most of the paper and the README |
| [FAGS](https://iclr.cc/virtual/2026/poster/10009212) ([paper](https://proceedings.iclr.cc/paper_files/paper/2026/file/bd57866e2a07b38651611d185cbf50a1-Paper-Conference.pdf), ICLR 2026, [repository](https://github.com/MiaoQiaowei/FAGS) still empty) | Sharper fast motion. Splats get harder or softer edges, and a network moves them. | Our splats carry their own velocity and lifetime instead of a network. Other edges are no longer Gaussians, so our files and players would show them wrong. 32.18 dB on 5 scenes of Neural 3D Video, where [Flash4DGS](4DGS.md#flash4dgs) lists about 33.0, though setups may differ. | Code comes out, or fast motion stays soft with enough cameras. Its loss on image frequencies is the one part that would fit: 0.26 dB, on rendered scenes with one camera. | 2026-12-31, the paper without its appendix |
| [GAIN-GS](https://github.com/SaintExup3ry/GAIN-GS) | Gives every splat the number of its object. | Parked. Needs masks of any object. | SAM 3 is ported, or selecting people and things in a splat becomes a goal. | 2026-12-31, see [its notes](#gain-gs) |
