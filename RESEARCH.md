# Research docket

Papers and code to look at later. Nothing here is planned work yet. Numbers are the authors' own, on NVIDIA GPUs, unless it
says that we measured them.

## Goal

1. **Integrate VGGT-μ.** Done and merged.
2. **SprintGS in the trainer.** Tried, nothing kept, see [below](#sprintgs-and-the-longest-list). Timing it led to a bigger gain of our own.
3. **LoMa or ZIPP in place of SIFT.** Matching and features take 7 to 49 s. Compare time, photos kept and held-out PSNR.
4. **Anything else below** that could still add speed or quality. Say which rows to drop, and why.

## Finding cameras

| | What it does | What it could do for Gossamer | Catch | Status |
|---|---|---|---|---|
| [VGGT-μ](https://github.com/davnords/VGGT-Mu) ([paper](https://arxiv.org/abs/2611.36151), code MIT, its DINOv3 encoder under Meta's DINOv3 License) | Predicts only cameras, for hundreds of photos in one pass, from images 256 pixels wide. 120M parameters instead of VGGT-1B's 1,257M. Also says how sure it is of each pair. | Replace VGGT-1B and the step that places photos one after another, which is where the CRT photos got lost and camera paths can bend. 500 photos: 1.4 s and 5.3 GB, against 130 s and 48.5 GB for VGGT-1B. Smaller app. | Rougher than VGGT-1B at 3° on one of three benchmarks, better on the other two. No depth. Still needs matching and bundle adjustment after it. The speed is on a GH200. | Weights in `Data/vggt-mu` (484 MB, 242 at 16 bits), ported on branch `vggt-mu`, see below |
| [Keystone](https://arxiv.org/abs/2611.39121) | Rough cameras from any network, then rounds of matching, triangulation and bundle adjustment. Finds that good refinement matters more than good starting cameras. | Close to what we do, so it supports the plan above. VGGT-μ's own version uses LoMa and gets a pose AUC at 1° of about 83 on ETH3D in 5 s per scene. It only links matches that agree with the cameras in 3D, and tightens the limit from 16 to 4 pixels. | Nothing to port, only choices to compare with ours. | Abstract read |
| [LoMa](https://github.com/davnords/LoMa) ([paper](https://arxiv.org/abs/2604.04931), code MIT and Apache-2.0) | Learned details and matcher, trained on far more data than LightGlue. | Replace SIFT where photos overlap little or a texture repeats: +18.6 points over ALIKED+LightGlue on the authors' hard pairs. Weights trained only on commercially licensed data exist. | A network per pair of photos, and we compare thousands of pairs. Its speed on a Mac is unknown. | README and parts of the paper read |
| [UltraMatch](https://arxiv.org/abs/2609.36980) | Matches without details to find first, and without comparing everything with everything. | 1.67 times as fast as SuperPoint+LightGlue in 0.44 GB, if LoMa is too slow. | Accuracy is "competitive", not better. License not checked. | Abstract read |
| [GLUEMAP](https://github.com/colmap/gluemap) ([paper](https://arxiv.org/abs/2605.26103), CVPR 2026) | Many small network reconstructions, averaged into one, then bundle adjustment with SIFT and the network's own tracks. | Its extra tracks hold photos that SIFT can't. | Several stages, some of which VGGT-μ makes unnecessary. | Abstract read |
| [MVDG](https://arxiv.org/abs/2610.01098) | Tells look-alike sides of a thing apart from VGGT's features, for all photos at once. | Truck's two sides looked alike to us too. | Needs VGGT-1B, and only matters if VGGT-μ still confuses them. | Abstract read |
| [GPA-VGGT](https://arxiv.org/abs/2610.37000) | Makes VGGT-1B faster without retraining, and keeps 99% of its accuracy at 3°. | Plan B if VGGT-μ disappoints. | Saves most with hundreds of photos. We run 40. | Abstract read |
| [ZIPP](https://github.com/xth430/zipp) ([paper](https://arxiv.org/abs/2612.33552), code MIT) | Refines a network's cameras to pixel precision. A small CNN runs once per photo, sampled points are aligned around where they should appear, then bundle adjustment. Also starts from VGGT-1B, which we use. | Replace finding and matching details. ETH3D, pose AUC at 1°: 23.3 to 87.1 from VGGT-Ω. | Needs a rough camera for every photo. We run VGGT on 40 and place the rest by matching. Weights' license not checked. | README read |
| [DMap](https://github.com/cvg/dmap) ([paper](https://arxiv.org/abs/2612.35478), code Apache-2.0, weights noncommercial) | Matches every pixel to 8 to 16 other photos, then solves for cameras and depth together. | Better cameras where there is little texture, and dense points to start training from. | Its matchers are trained on VGGT-Ω, Pi4 or LoopMap, not VGGT-1B. Several networks to port. | README and paper summary read |
| [VGGT-Ω](https://github.com/facebookresearch/vggt-omega) | Successor of VGGT-1B. | Better starting cameras. Both of the above work with it. | Weights need an access request. | Known |

### Porting VGGT-μ

- **As it is:** transformer block, exact GELU, normalization, weights as graph inputs, attention between photos in slices, photo
  preparation, and the 9 numbers that describe a camera.
- **To change:** patches of 16 pixels, layer sizes, position rotation (centered and scaled by the longer side, also in the
  encoder, which has no position table), keys without bias, and 16 register tokens.
- **New:** gates that depend on the loop step (12 rounds through the same two blocks), a head for every pair of photos, and
  averaging those pairs into cameras on the CPU. The part for known cameras adds zero without any, so it can wait.
- **Converting:** the weights are a PyTorch file and need turning into safetensors once.
- **Work, by counting operations:** 67 photos 7 trillion against 71 for VGGT-1B as we run it, 251 photos 65 against 123. All
  photos get a camera instead of 40, but attention grows with the square, so far beyond 300 photos it stops being cheaper.

**Result** (2026-12-25, branch `vggt-mu`, every 8th photo held out):

| | Finding cameras, VGGT-1B | With VGGT-μ | PSNR before | PSNR with VGGT-μ |
|---|---|---|---|---|
| Truck, 251 photos | 46 s | 31 s | 25.33 | 25.34 |
| Stump, 125 photos | 38 s | 19 s | 27.71 | 27.67 |
| Bonsai, 292 photos | 90 s | 74 s | 31.52 | 31.60 |

- It guesses at most 100 cameras. All 292 of Bonsai took 28 s longer and gave the same result. PSNR was measured with all of them.
- The first two blocks of its encoder need 32-bit attention; scores reach 5 million there.
- Its confidence per pair must not decide which photos are matched: on Stump that lost 109 of 125. Its encoder's descriptions do well.

## Training

InstantGS is already newer and faster than nearly everything here, so only parts are of interest.

| | What it does | What it could do for Gossamer | Catch | Status |
|---|---|---|---|---|
| [SprintGS](https://arxiv.org/abs/2611.33796) | Computes loss and gradient in one pass, gives splats a smaller footprint early on, and removes finished, nearly clear splats. | Three separate changes to try. Each shortened training in the paper, and the loss barely affects quality. 2.15 times as fast as FastGS in total. | Measured on FastGS, and InstantGS already does some of this. The gain for us is unknown. | Tried 2026-12-25, dropped |
| [SHrank](https://arxiv.org/abs/2611.38391) | An optimizer that keeps far less state for view-dependent color. | 1.7 times less peak memory at equal quality, for full-size photos on small Macs. | We just cut training memory by more than half, so it is not urgent. | Abstract read |
| [EDGS](https://arxiv.org/abs/2504.13204) (CVPR 2026) | Starts from dense matched points, so no splats have to be added later. | Sharper fine detail. | Its matching alone took about 76 s on an A100. A [later study](https://arxiv.org/abs/2603.20714) finds that dense starts bring no consistent gain in looks when splats are added well, as InstantGS does, though shapes get more accurate. | Parts read |
| [3DGS²-TR](https://arxiv.org/abs/2602.00395), [sampled second-order](https://arxiv.org/abs/2611.33698) | Better steps than Adam's, so fewer are needed. | Half the iterations in the first paper. | Compared with thousands of Adam steps. We take 1,000. | Abstracts read |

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

## Difficult photos

| | What it does | What it could do for Gossamer | Catch | Status |
|---|---|---|---|---|
| [InstantHDR](https://arxiv.org/abs/2603.11298) | Learns how each exposure maps to light. | Better than our one gain per color where exposures differ a lot. | A network trained on rendered scenes. | Abstract read |
| [LightFuse](https://arxiv.org/abs/2608.29269) | Joins scans taken under different light. | Mixing two shoots of one thing, which costs us quality now. | Splits material from light with ray tracing: a research project of its own. | Abstract read |
| [CoherentGS](https://arxiv.org/abs/2512.10369) | Repairs few and blurry photos with generative networks. | Shaky movies. | Invents detail, and needs two large networks. | Abstract read |
| [S2D](https://arxiv.org/abs/2603.10893) | One-step diffusion that cleans up renders from few photos. | Sets of 20 to 30 photos. | Invents detail. | Abstract read |

## Files

| | What it does | What it could do for Gossamer | Catch | Status |
|---|---|---|---|---|
| [KISS-GS](https://arxiv.org/abs/2608.26948) | Packs a finished splat into ordinary image files (SOG-XT). | A small export, separate from training: 6.6 times smaller before any pruning. | Fabric would need to read it. SPZ is the simpler first step: it is being added to glTF. | Abstract read |
