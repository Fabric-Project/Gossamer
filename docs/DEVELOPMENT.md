# Development

How Gossamer works inside, and how to measure and test it. The [README](../README.md) has the overview. Run the commands from the
repository's root. Those with benchmark scenes expect them in `../Data`.

## Layout

- `GossamerCore/`: Swift package with the trainer, VGGT-μ, camera refinement, `gossamer`, `gossamer-train`, `gossamer-bench` and
  tests
- `Gossamer/`, `Gossamer.xcodeproj`: Gossamer.app
- `Model/`: the weights of VGGT-μ and FlashDepth-S, in Git LFS
- `docs/`: this file, and [Research](RESEARCH.md): what we tried, and what to try next. For splats that move: [design](4DGS-DESIGN.md) and
  [research](4DGS.md)

## Build the app

```bash
xcodebuild -project Gossamer.xcodeproj -scheme Gossamer -configuration Release -derivedDataPath build build
```

## Benchmarks

One run each, on an M1 Max. Every 8th photo is held out of training and compared with a render from the same camera. LPIPS is not
measured. The scenes are Stump at 1/4 size, Bonsai at 1/2 size and Truck.

### From photos alone

`gossamer` runs what the app runs, and can compare the result with COLMAP and with photos left out of training:

```bash
cd GossamerCore && swift run -c release gossamer ../../Data/tandt_db/tandt/truck/images --model ../Model/vggt-mu-half.safetensors --matches fast --hold-out 8 --colmap ../../Data/tandt_db/tandt/truck --output truck.ply
```

With Pose Match Count at Fast. Rotation errors are against COLMAP's cameras:

| Scene | Photos placed | Largest rotation error | Cameras | Training | PSNR | SSIM |
|---|---|---|---|---|---|---|
| Truck | 251 of 251 | 0.57° | 37 s | 19 s | 25.80 | 0.902 |
| Stump | 125 of 125 | 0.37° | 20 s | 34 s | 27.81 | 0.822 |
| Bonsai | 292 of 292 | 0.58° | 81 s | 28 s | 31.76 | 0.952 |

Training used up to 6.2 GB of GPU memory (Stump).

COLMAP assumes that every photo is centered on the lens; Gossamer finds the center of each photo. Shifting the center looks almost
like turning the camera, so the two differ in rotation. When Gossamer assumed it too, the largest errors were 0.04° (Truck),
0.04° (Stump) and 0.18° (Bonsai), but held-out photos came out worse: 25.36, 27.69 and 31.58 dB.

Held-out photos take part in finding the cameras, as they do with COLMAP, but not in training.

Measured before details were spread over the photo, and with centers assumed in the middle:

| Photos of Truck | Placed | Largest rotation error |
|---|---|---|
| 20 | 10 | 0.44° |
| 30 | 15 | 0.25° |
| 40 | 36 | 0.13° |
| 60 | 60 | 0.15° |
| 125 | 125 | 0.14° |

### Training from COLMAP's cameras

| Scene | Gossamer PSNR | InstantGS PSNR | Gossamer SSIM | InstantGS SSIM | Splats | Training |
|---|---|---|---|---|---|---|
| Stump (1/4 size) | 27.10 | 27.14 | 0.798 | 0.800 | 2.01M | 25 s |
| Bonsai (1/2 size) | 30.67 | 30.72 | 0.935 | 0.937 | 0.83M | 22 s |
| Truck | 25.47 | 25.36 | 0.890 | 0.889 | 0.99M | 21 s |

With the options InstantGS uses for each scene:

```bash
cd GossamerCore && swift run -c release gossamer-train ../../Data/mipnerf360/stump --images images_4 --dssim 0.65 --coverage 0.25
```

```bash
cd GossamerCore && swift run -c release gossamer-train ../../Data/mipnerf360/bonsai --images images_2 --dssim 0.65 --coverage 0.25
```

```bash
cd GossamerCore && swift run -c release gossamer-train ../../Data/tandt_db/tandt/truck
```

`--output splats.ply` saves the result, `--renders folder` the held-out views, and `--profile 1` times each GPU stage.

## Finding the cameras

1. Photos are decoded by ImageIO. Turning them upright, resizing, color conversion to sRGB and lens correction run on Metal.
2. [VGGT-μ](https://github.com/davnords/VGGT-Mu) predicts approximate cameras for 100 evenly spaced photos, on
   MPSGraph. Its image encoder also gives every photo an embedding.
3. Each photo is compared with the 24 whose embeddings are most similar: the same details are found in both (SIFT) and
   matched on the GPU. An exact solve of the first 100 cameras then places the other photos, strongest matches first.
   The details are spread over the whole photo, or a busy texture would take them all.
4. A last solve finds the cameras, points, each lens's focal lengths and distortion, and where each photo is centered, because phones
   shift their crop (bundle adjustment). Photos that are not firmly tied to the largest set are taken back, and placed again from
   what is left.
5. The photos are straightened where a lens bends by more than half a pixel, and training starts.

VGGT-μ sees photos 256 pixels long, and its cameras are 0.5 to 1.3° off (median). The solve corrects them.

Opposite sides of a thing can look alike: Truck's two sides did. So a photo goes where the most distinct details agree, it
may not contradict VGGT-μ's rough cameras, and every photo is checked again once all are placed. Where photos are sparse,
details seen in only two of them hold the scene together, so the solver uses those there.

Of a movie, Gossamer takes frames evenly spaced along the camera's way rather than in time, so pauses add nothing. In a folder with
photos, movies are ignored, because every Live Photo comes with one.

**Known issue:** photos can settle into slightly bent camera paths that still fit well. Of eight versions of one test movie, one, at
8 Mbit/s, still ends up with cameras 17% of the scene's radius off. That was measured before photo centers were solved for.

## Splats that move

`gossamer moving` runs what the app runs when 3 or more movies are dropped in:

```bash
cd GossamerCore && swift run -c release gossamer moving one.mp4 two.mp4 three.mp4 four.mp4 --model ../Model/vggt-mu-half.safetensors --depth-model ../Model/flashdepth-s-half.safetensors --start 15 --length 2 --output moving.trigsbin
```

`--hold-out 5,6` leaves the 5th and 6th movie out of training and compares them with renders. They still help to find the cameras. How it
works is in the [design](4DGS-DESIGN.md), and what it reaches in the [research](4DGS.md#from-movies-alone).

## Settings

- **Image Size:** train on photos of up to 1000 pixels (Fast), 1600 (Balanced) or their full size.
- **Pose Match Count:** compare up to 8,192 (Fast), 12,288 (Balanced) or 16,384 (High) details per photo to find the cameras. Fast
  placed as many photos as Balanced, or more, on all scenes tried.
- **Pose Retry:** how often to try again with photos that could not be tied to the rest. It takes no time if there are none.
- **Match Color:** even out exposure and white balance, judging by the details that photos share.

**Photo match** in the result is how close the splat comes to the photos it learned from, in dB. That is higher than for held-out
photos, and only compares splats of the same photos.

## The model

The app contains VGGT-μ's weights as 16-bit floats (241 MB), read with Metal IO. They are in `Model/`, in Git LFS; the encoder's
are under Meta's [DINOv3 License](../Model/DINOv3-LICENSE.md), the rest under MIT. If the build says that they are not
downloaded, with [Git LFS](https://git-lfs.com) installed:

```bash
git lfs install && git lfs pull
```

That file was made from the released `vggtmu.pt` (484 MB), with numpy:

```bash
python3 -I GossamerCore/Scripts/convert-vggt-mu.py ../Data/vggt-mu/vggtmu.pt Model/vggt-mu-half.safetensors
```

FlashDepth-S's file (51 MB) was made in the same way, from the weights in MPS-FlashDepth, with `convert-flashdepth.py`.

`GossamerCore/Scripts/check-vggt-mu.py` compares the network with its authors' version, rewritten in numpy.

## The exported file

The .ply has the standard 3DGS layout. Gossamer trains with an antialiasing filter that widens each splat by 0.1 square
pixels and dims it to match, so turn on antialiasing in viewers that offer it. In Fabric that is the `Antialiased` input.

## Where training time goes

On Truck, rendering and its backward pass take most of the time, and most of that is spent in the first 400 iterations at
1/4 size: so few tiles cover the image that the ones with the longest splat lists held up the rest. Lists of more than 512
splats are therefore cut into slices, which blend in parallel and are then joined. That took Truck's training from 30 to 19 s.

## Tests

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
