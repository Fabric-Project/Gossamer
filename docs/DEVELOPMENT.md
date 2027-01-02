# Development

How Gossamer works inside, and how to measure and test it. The [README](../README.md) has the overview. Run the commands from the
repository's root. Those with benchmark scenes expect them in `../Data`.

## Layout

- `GossamerCore/`: Swift package with the trainer, VGGT-μ, camera refinement, `gossamer`, `gossamer-train`, `gossamer-bench` and
  tests
- `Gossamer/`, `Gossamer.xcodeproj`: Gossamer.app
- `GossamerCapture/`: the iPhone app, whose [design](CAPTURE.md) says what is where
- `Model/`: the weights of VGGT-μ, in Git LFS. Those of Depth Anything 3 are in MPS-DepthAnything3
- `docs/`: this file, and [Research](RESEARCH.md): what we tried, and what to try next. For splats that move: [design](4DGS-DESIGN.md) and
  [research](4DGS.md)

## Code style

- Allman braces for types, functions and control flow. Closures keep Swift's usual style, with the brace on the same line.
- camelCase, and names that say what a thing is: `candidateCount`, not `n`. Formulas may use the letters of the math.
- Short functions that do one thing, without functions inside others and with little nesting
- One class, struct, enum or protocol per file, named after it. Extensions go into `Type+Purpose.swift`.

`swift-format` can't write Allman braces, so don't run it over these files.

## Build the app

```bash
xcodebuild -project Gossamer.xcodeproj -scheme Gossamer -configuration Release -derivedDataPath build build
```

## Benchmarks

One run each with Gossamer 0.3 on an M1 Max, but two for Truck from photos alone. Every 8th photo is held out of training and compared with a render from the same camera. LPIPS is not
measured. The scenes are Stump at 1/4 size, Bonsai at 1/2 size and Truck.

### From photos alone

`gossamer` runs what the app runs, and can compare the result with COLMAP and with photos left out of training:

```bash
cd GossamerCore && swift run -c release gossamer ../../Data/tandt_db/tandt/truck/images --model ../Model/vggt-mu-half.safetensors --matches fast --hold-out 8 --colmap ../../Data/tandt_db/tandt/truck --output truck.ply
```

With Pose Match Count at Fast. Rotation errors are against COLMAP's cameras:

| Scene | Photos placed | Largest rotation error | Cameras | Training | PSNR | SSIM |
|---|---|---|---|---|---|---|
| Truck | 251 of 251 | 0.57° | 14 s | 16 s | 27.12 | 0.906 |
| Stump | 125 of 125 | 0.37° | 10 s | 31 s | 28.09 | 0.825 |
| Bonsai | 292 of 292 | 0.58° | 30 s | 30 s | 32.97 | 0.954 |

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
| Stump (1/4 size) | 27.09 | 27.14 | 0.797 | 0.800 | 2.02M | 19 s |
| Bonsai (1/2 size) | 30.68 | 30.72 | 0.935 | 0.937 | 0.83M | 17 s |
| Truck | 25.45 | 25.36 | 0.890 | 0.889 | 0.99M | 16 s |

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
   what is left. From 50 photos on, all solves but the very last go by about 200 points per photo, those that the most photos
   see, and at least 10 per two photos that share any.
5. The photos are straightened where a lens bends by more than half a pixel, and training starts.

VGGT-μ sees photos 256 pixels long, and its cameras are 0.5 to 1.3° off (median). The solve corrects them.

Opposite sides of a thing can look alike: Truck's two sides did. So a photo goes where the most distinct details agree, it
may not contradict VGGT-μ's rough cameras, and every photo is checked again once all are placed. Where photos are sparse,
details seen in only two of them hold the scene together, so the solver uses those there.

Of a movie, Gossamer takes frames evenly spaced along the camera's way rather than in time, so pauses add nothing. Movement is measured
across a quarter of a second, for from one frame to the next a slow camera moves by less than can be seen. In a folder with photos,
movies are ignored, because every Live Photo comes with one.

**360° pictures** (equirectangular, twice as wide as high) are recognized by their label, or else by how their edges fit together. Each becomes the six sides of a cube, which
count as six photos. Their lens is known exactly, and the solver moves them as one, so sides without any detail, such as the sky, are placed too.
VGGT-μ only places the fronts. Of a movie, only frames that can be read by themselves are looked at, about one per second, and at most about 100 are used.
From a 4 minute 8K drone movie, 92 frames (552 sides) were all placed, with a median error of 0.5 px, and took 2:40 minutes to a splat on an M1 Max.
Held-out sides that face the horizon reach 24.4 dB. Things close to the camera's way are blurry where it moved fast.

**Fisheye photos** become up to five flat pictures, like the sides of a cube, that leave out what the lens didn't see. The solver sees the whole photo
instead, where a detail's distance from the center tells its angle (COLMAP's `RADIAL_FISHEYE` model). It finds focal length, center and bend. Training
then cuts the pictures again with the solved lens, and ignores pixels without a picture. Vignetting is learned on the whole photo.
Circles on black, and lenses with "fisheye" in their name, are recognized. Others, such as those of action cameras, need **Lens: Fisheye** (`--lens fisheye`).
Tested with 60 photos cut from the drone movie as if by a known lens: a 190° circle, and one of 2560 x 1440 pixels that sees 150° across its diagonal.

| Lens | Focal length, solved | k1, solved | Views placed | Held-out views |
| --- | --- | --- | --- | --- |
| Circle | 860, 859.8 | -0.040, -0.040 | 300 of 300 | 25.9 dB |
| Full frame | 1204, 1204.6 | -0.040, -0.040 | 180 of 180 | 23.9 dB |

As a normal lens, held-out photos of the second reach 17.5 dB. No photos of a real fisheye lens were tried yet.

**What files say** (`Projection.swift`): Google's Spherical Video tags, versions 1 and 2, which macOS ignores; its Photo Sphere tags in photos; and Apple's projection
and stereo tags. Cube maps, half panoramas (VR180) and pictures for two eyes are turned down. Of movies, camera, lens and focal length are read too.
Raw files of 360° cameras (`.insv`, `.360`) are not supported yet.

**Known issue:** photos can settle into slightly bent camera paths that still fit well. Of eight versions of one test movie, one, at
8 Mbit/s, still ends up with cameras 17% of the scene's radius off. That was measured before photo centers were solved for.

## Splats that move

`gossamer moving` runs what the app runs when 3 or more movies are dropped in:

```bash
cd GossamerCore && swift run -c release gossamer moving one.mp4 two.mp4 three.mp4 four.mp4 --model ../Model/vggt-mu-half.safetensors --start 15 --length 2 --output moving.trigsbin
```

`--hold-out 5,6` leaves the 5th and 6th movie out of training and compares them with renders. They still help to find the cameras. How it
works is in the [design](4DGS-DESIGN.md), and what it reaches in the [research](4DGS.md#from-movies-alone).

## Settings

- **Preset:** sets image size, matches, retries and steps together. Full takes 12 steps per photo instead of 4.
- **Movie Frames:** how many frames to take from a movie. Auto decides by how much the camera moves.
- **Image Size:** train on photos of up to 1000 pixels (Fast), 1600 (Balanced) or their full size.
- **Lens:** what took the photos, if Gossamer doesn't see it itself.
- **Pose Match Count:** compare up to 8,192 (Fast), 12,288 (Balanced) or 16,384 (High) details per photo to find the cameras. Fast
  placed as many photos as Balanced, or more, on all scenes tried.
- **Pose Retry:** how often to try again with photos that could not be tied to the rest. It takes no time if there are none.
- **Training Steps:** usually 4 per photo, and at least 1,000 in all. Up to 14 per photo and 10,000 in all, or with 100 photos or more,
  up to 50 per photo and 50,000 in all, which [pays off](RESEARCH.md#longer-training). Moving splats use 12.5 per frame, and up to
  20,000 in all at 60 frames per second, in proportion to the frame rate above 30. With few cameras, more steps can make views in between
  [worse](4DGS.md#tried-without-gain).
- **Color Detail:** how much colors may change with the direction one looks from (spherical harmonics of degree 0 to 3). Files get
  73%, 58% and 34% smaller at 0, 1 and 2.
- **Splat Density:** from a quarter to four times the splats that the scene asks for.
- **Hold Out:** keeps every 8th photo out of training, with all sides of a 360° one, and compares the splat with them, as in the benchmarks above.

**Photo match** in the result is how close the splat comes to the photos it learned from, in dB. That is higher than for held-out
photos, and only compares splats of the same photos.

## What cameras do to light

Exposure and white balance change between photos, lenses darken the corners, and cameras apply a tone curve. Left alone, the splats try to
explain all that. [PPISP](https://arxiv.org/abs/2601.18336) learns it together with them instead, from the same photos:

- **Per photo:** exposure and color.
- **Per lens:** vignetting and tone curve.
- **Controller:** a small network per lens that predicts exposure and color for views without a photo. Only used to compare with
  held-out photos.

The splat then shows the scene evenly lit, without dark corners. The .ply can't hold a tone curve, so that goes into the splats' colors.

Different from the authors' version: training is 30 times shorter, so the learning rate is 5 times higher. The controller sees 90 x 90
pixels, and learns after the splats rather than during the last fifth of training. Where values are cut off, gradients still pass if they lead back.

Training sees each photo only a few times, too few to find a large difference in exposure. So exposure and white balance start from what the
details that photos share say about them, measured while finding the cameras.

PSNR of held-out photos in dB after 1,000 steps, one run each. In the last two columns, each render's colors are fitted to the photo first, which leaves
vignetting and detail:

| Scene | Off | PPISP | Off, fitted | PPISP, fitted |
|---|---|---|---|---|
| Truck | 25.78 | **27.15** | 26.00 | **27.23** |
| Bonsai | 31.87 | **32.89** | 32.56 | **33.34** |
| iPhone movie | 22.70 | 22.85 | 22.95 | 23.08 |
| Truck, training photos made up to 1 stop brighter or darker | 23.61 | 23.37 | 24.47 | **26.87** |

The iPhone already corrects its lens, so little is left to learn. In the last row, the controller can't predict random exposures.
Evening out the photos before training instead, as Gossamer did before, came out no better than Off, fitted: 26.00 on Truck, 32.56 on Bonsai and
23.02 on the movie.

It adds 0.3 s to Truck's 19.4 s of training, and 1.4 s to Bonsai's 28.4 s. The controller takes another 11 s, which the app only
needs with Hold Out on.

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

`GossamerCore/Scripts/check-vggt-mu.py` compares the network with its authors' version, rewritten in numpy.

## The exported file

The .ply has the standard 3DGS layout. Gossamer trains with an antialiasing filter that widens each splat by 0.1 square
pixels and dims it to match, so turn on antialiasing in viewers that offer it. In Fabric that is the `Antialiased` input.

## Where training time goes

On Truck, rendering and its backward pass take most of the time, and most of that is spent in the first 400 iterations at
1/4 size: so few tiles cover the image that the ones with the longest splat lists held up the rest. Lists of more than 512
splats are therefore cut into slices, which blend in parallel and are then joined. That took Truck's training from 30 to 19 s.

All views of a step are drawn side by side, and so are their backward passes, or the GPU would wait for the last tiles of each view.
That took Truck from 20.8 to 18.5 s and Stump from 24.9 to 22.6 s, for up to 0.3 GB more memory. Slices of 128 splats are no faster.

The GPU waits while the CPU splits and prunes splats. Most of that time went into new memory, which the system provides page by page, so Macs
use the old buffers again (`SpareBuffers`), for up to about 1 GB more memory. iPhones don't. What a restructure resets is no longer copied
first, and the memory for detail is given back after the last one.

## Where the time for cameras goes

On Macs with 16 GB or more, photo details are found while the network runs, and photos without a camera are matched while the first cameras are
solved for (`StageOverlap`, `BackgroundJob`). The idea is from [Plinth](https://github.com/lanxinger/plinth-splat). The cameras come out the same
to the last bit. If a job in the background fails, its work is done again on its own. Little is gained while other programs keep the GPU busy.

## Tests

The camera tests take far more than 10 minutes unoptimized, so run them all optimized, which takes a few minutes:

```bash
cd GossamerCore && swift test -c release -Xswiftc -enable-testing
```

Unoptimized, this runs everything but the camera tests, in seconds:

```bash
cd GossamerCore && swift test --skip "Refine|Placement|Photo|Movie|SplatJob|VGGT|PoseAveraging|TakeOfTruck"
```

Tests that need the benchmark scenes look in `../../Data`, or in `GOSSAMER_DATA`, and are skipped without them.

```bash
cd GossamerCore && swift run -c release gossamer-bench
```
