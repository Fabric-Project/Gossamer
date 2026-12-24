# Kata

A native macOS Gaussian splat trainer in Swift and Metal, implementing the algorithm of
[InstantGS](https://arxiv.org/abs/2612.29510) (Kim and Won, 2026). The schedule, thresholds and density rules follow the
[InstantGS source](https://github.com/jonggul2/InstantGS); the Metal kernels are new.

**Status:** trains real scenes at the quality InstantGS reports, given camera poses from COLMAP. Next: camera poses from
photos alone, then the app.

## Quality

Every 8th photo is held out of training and compared with a render from the same camera. One run each, on an M1 Max.

| Scene | Kata PSNR | InstantGS PSNR | Kata SSIM | InstantGS SSIM | Splats | Training |
|---|---|---|---|---|---|---|
| Stump (1/4 size) | 27.10 | 27.14 | 0.798 | 0.800 | 2.00M | 24 s |
| Bonsai (1/2 size) | 30.70 | 30.72 | 0.935 | 0.937 | 0.83M | 24 s |
| Truck | 25.45 | 25.36 | 0.890 | 0.889 | 0.99M | 29 s |

LPIPS is not measured. The scenes are from Mip-NeRF 360 and Tanks and Temples, with the options InstantGS uses for each:

```bash
swift run -c release kata-train ../../Data/mipnerf360/stump --images images_4 --dssim 0.65 --coverage 0.25
```

```bash
swift run -c release kata-train ../../Data/mipnerf360/bonsai --images images_2 --dssim 0.65 --coverage 0.25
```

```bash
swift run -c release kata-train ../../Data/tandt_db/tandt/truck
```

`--output splats.ply` saves the result, `--renders folder` the held-out views, and `--profile 1` times each GPU stage.

## Viewing the result

The .ply has the standard 3DGS layout. Kata trains with an antialiasing filter that widens each splat by 0.1 square
pixels and dims it to match, so turn on antialiasing in viewers that offer it. In Fabric that is the `Antialiased` input.

## Speed

On Truck, rendering and its backward pass take most of the time, and most of that is spent in the first 400 iterations at
1/4 size: so few tiles cover the image that the ones with the longest splat lists hold up the rest. Working on the views
of a batch at the same time, or splitting long tiles, should help.

## Layout

- `KataCore/`: Swift package with the trainer, `kata-train`, tests and benchmark
- `Kata/`, `Kata.xcodeproj`: Kata.app, for now a preview of a generated scene

## Commands

```bash
cd KataCore && swift test
```

Tests that need the benchmark scenes look in `../../Data`, or in `KATA_DATA`, and are skipped without them.

```bash
cd KataCore && swift run -c release kata-bench
```

```bash
xcodebuild -project Kata.xcodeproj -scheme Kata -configuration Release -derivedDataPath build build
```

Requires Apple silicon and macOS 15.
