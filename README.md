# Gossamer

A native macOS Gaussian splat trainer in Swift and Metal, implementing the algorithm of
[InstantGS](https://arxiv.org/abs/2612.29510) (Kim and Won, 2026). The schedule, thresholds and density rules follow the
[InstantGS source](https://github.com/jonggul2/InstantGS); the Metal kernels are new.

**Status:** Gossamer.app turns a folder of photos into a splat, with nothing else to install. A folder of 251 photos takes
about 70 seconds on an M1 Max.

## The app

1. Drop a folder of photos, or a movie, or open several. JPEG, HEIC and everything else macOS reads works, in any mix of sizes
   and lenses.
2. Choose the settings, or leave them:
   - Image Size: train on photos of up to 1000 pixels (Fast), 1600 (Balanced) or their full size.
   - Pose Match Count: compare up to 8,192 (Fast), 12,288 (Balanced) or 16,384 (High) details per photo to find the cameras.
     Fast placed as many photos as Balanced, or more, on all scenes tried.
   - Pose Retry: how often to try again with photos that could not be tied to the rest. It takes no time if there are none.
   - Match Color: even out exposure and white balance.
3. Make Splat. It finds the cameras, places the photos and trains, with the time left. The splat can be turned while it trains.
4. Export a .ply.

Use 50 or more photos that overlap a lot. Photos that share too little with the others are left out. The photo list
shows which, and why.

Of a movie, Gossamer takes 60 to 250 sharp frames, evenly spaced along the camera's way rather than in time, so pauses add
nothing. In a folder with photos, movies are ignored, because every Live Photo comes with one.

The window shows the scene above and the photos below. Cameras appear in the scene while they are being found. Click a photo or
a camera to look through it; photos that were left out, or may harm the splat, say why.

Exposure and white balance are evened out between photos, judging by the details they share. "Match Color" turns that off.

The result shows how close the splat comes to the photos it learned from, in dB. That is higher than for the held-out photos
below, and only compares splats of the same photos.

Known issue: photos can settle into slightly bent camera paths that still fit well. Of eight versions of one test movie, one, at
8 Mbit/s, still ends up with cameras 17% of the scene's radius off.

## Quality

Every 8th photo is held out of training and compared with a render from the same camera. One run each, on an M1 Max.

| Scene | Gossamer PSNR | InstantGS PSNR | Gossamer SSIM | InstantGS SSIM | Splats | Training |
|---|---|---|---|---|---|---|
| Stump (1/4 size) | 27.10 | 27.14 | 0.798 | 0.800 | 2.00M | 24 s |
| Bonsai (1/2 size) | 30.70 | 30.72 | 0.935 | 0.937 | 0.83M | 24 s |
| Truck | 25.45 | 25.36 | 0.890 | 0.889 | 0.99M | 29 s |

These numbers use COLMAP's cameras. LPIPS is not measured. The scenes are from Mip-NeRF 360 and Tanks and Temples, with the options InstantGS uses for each:

```bash
swift run -c release gossamer-train ../../Data/mipnerf360/stump --images images_4 --dssim 0.65 --coverage 0.25
```

```bash
swift run -c release gossamer-train ../../Data/mipnerf360/bonsai --images images_2 --dssim 0.65 --coverage 0.25
```

```bash
swift run -c release gossamer-train ../../Data/tandt_db/tandt/truck
```

`--output splats.ply` saves the result, `--renders folder` the held-out views, and `--profile 1` times each GPU stage.

## From photos alone

`gossamer` runs what the app runs, and can compare the result with COLMAP and with photos left out of training:

```bash
swift run -c release gossamer ../../Data/tandt_db/tandt/truck/images --model ../Model/vggt-mu-half.safetensors --hold-out 8 --colmap ../../Data/tandt_db/tandt/truck --output truck.ply
```

One run each on an M1 Max, with Pose Match Count at Fast, with every 8th photo held out. Rotation errors are against COLMAP's cameras:

| Scene | Photos placed | Largest rotation error | Cameras | Training | PSNR | SSIM |
|---|---|---|---|---|---|---|
| Truck | 251 of 251 | 0.04° | 31 s | 28 s | 25.34 | 0.887 |
| Stump | 125 of 125 | 0.04° | 19 s | 37 s | 27.67 | 0.816 |
| Bonsai | 292 of 292 | 0.18° | 74 s | 35 s | 31.60 | 0.949 |

Training and quality were measured with cameras that the network guessed for all photos instead of 100, which are equally exact.
Training used up to 6.2 GB of GPU memory (Stump).

How it works:

1. Photos are decoded by ImageIO. Turning them upright, resizing, color conversion to sRGB and lens correction run on Metal.
2. [VGGT-μ](https://github.com/davnords/VGGT-Mu) predicts approximate cameras for 100 evenly spaced photos, on
   MPSGraph. Its image encoder also gives every photo an embedding.
3. Each photo is compared with the 24 whose embeddings are most similar: the same details are found in both (SIFT) and
   matched on the GPU. An exact solve of the first 100 cameras then places the other photos, strongest matches first.
   The details are spread over the whole photo, or a busy texture would take them all.
4. A last solve finds the cameras, points, and each lens's focal lengths and distortion (bundle adjustment). Photos that are
   not firmly tied to the largest set are taken back, and placed again from what is left.
5. The photos are straightened where a lens bends by more than half a pixel, and training starts.

Held-out photos take part in finding the cameras, as they do with COLMAP, but not in training.

VGGT-μ sees photos 256 pixels long, and its cameras are 0.5 to 1.3° off (median). The solve corrects them.

Opposite sides of a thing can look alike: Truck's two sides did. So a photo goes where the most distinct details agree, it
may not contradict VGGT-μ's rough cameras, and every photo is checked again once all are placed. Where photos are sparse,
details seen in only two of them hold the scene together, so the solver uses those there.

Measured before details were spread over the photo:

| Photos of Truck | Placed | Largest rotation error |
|---|---|---|
| 20 | 10 | 0.44° |
| 30 | 15 | 0.25° |
| 40 | 36 | 0.13° |
| 60 | 60 | 0.15° |
| 125 | 125 | 0.14° |

## The model

The app contains VGGT-μ's weights as 16-bit floats (241 MB), read with Metal IO. They are in `Model/`, in Git LFS; the encoder's
are under Meta's DINOv3 License. If the build says that they are not downloaded, with [Git LFS](https://git-lfs.com) installed:

```bash
git lfs install && git lfs pull
```

That file was made from the released `vggtmu.pt` (484 MB), with numpy:

```bash
python3 -I GossamerCore/Scripts/convert-vggt-mu.py ../Data/vggt-mu/vggtmu.pt Model/vggt-mu-half.safetensors
```

`GossamerCore/Scripts/check-vggt-mu.py` compares the network with its authors' version, rewritten in numpy.

## Viewing the result

The .ply has the standard 3DGS layout. Gossamer trains with an antialiasing filter that widens each splat by 0.1 square
pixels and dims it to match, so turn on antialiasing in viewers that offer it. In Fabric that is the `Antialiased` input.

## Speed

On Truck, rendering and its backward pass take most of the time, and most of that is spent in the first 400 iterations at
1/4 size: so few tiles cover the image that the ones with the longest splat lists hold up the rest. Working on the views
of a batch at the same time, or splitting long tiles, should help.

## Layout

- `GossamerCore/`: Swift package with the trainer, VGGT-μ, camera refinement, `gossamer`, `gossamer-train`, tests and benchmark
- `Gossamer/`, `Gossamer.xcodeproj`: Gossamer.app
- `Model/`: VGGT-μ's weights, in Git LFS

## Commands

```bash
cd GossamerCore && swift test
```

The camera tests take far more than 10 minutes in this unoptimized build, and about a minute optimized:

```bash
cd GossamerCore && swift test -c release -Xswiftc -enable-testing --filter "Refine|Placement|Photo|Movie|SplatJob|VGGT|PoseAveraging"
```

The loss, detail and optimizer tests crash when optimized, for a reason not found yet; they pass unoptimized. This runs
everything but the camera tests, in seconds:

```bash
cd GossamerCore && swift test --skip "Refine|Placement|Photo|Movie|SplatJob|VGGT|PoseAveraging"
```

Tests that need the benchmark scenes look in `../../Data`, or in `GOSSAMER_DATA`, and are skipped without them.

```bash
cd GossamerCore && swift run -c release gossamer-bench
```

```bash
xcodebuild -project Gossamer.xcodeproj -scheme Gossamer -configuration Release -derivedDataPath build build
```

Requires Apple silicon and macOS 15.
