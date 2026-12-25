# Research docket

Papers and code to look at later. Nothing here is planned work yet. Numbers are the authors' own, on NVIDIA GPUs, unless it
says that we measured them.

| | What it does | What it could do for Gossamer | Catch | Status |
|---|---|---|---|---|
| [ZIPP](https://github.com/xth430/zipp) ([paper](https://arxiv.org/abs/2612.33552), code MIT) | Refines a network's cameras to pixel precision. A small CNN runs once per photo, sampled points are aligned around where they should appear, then bundle adjustment. Also starts from VGGT-1B, which we use. | Replace finding and matching details. ETH3D, pose AUC at 1°: 23.3 to 87.1 from VGGT-Ω. | Needs a rough camera for every photo. We run VGGT on 40 and place the rest by matching. Weights' license not checked. | README read |
| [DMap](https://github.com/cvg/dmap) ([paper](https://arxiv.org/abs/2612.35478), code Apache-2.0, weights noncommercial) | Matches every pixel to 8 to 16 other photos, then solves for cameras and depth together. | Better cameras where there is little texture, and dense points to start training from. | Its matchers are trained on VGGT-Ω, Pi4 or LoopMap, not VGGT-1B. Several networks to port. | README and paper summary read |
| [VGGT-Ω](https://github.com/facebookresearch/vggt-omega) | Successor of VGGT-1B. | Better starting cameras. Both of the above work with it. | Weights need an access request. | Known |

**First question to answer:** does ZIPP's CNN, started from our VGGT-1B cameras, beat our own matching on Truck and Stump in
time and held-out quality?
