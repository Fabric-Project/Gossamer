# Gossamer

**State-of-the-art Gaussian splat training, optimized for Apple silicon.**

Drop in photos or a movie and get a 3D Gaussian splat, trained on your Mac, at warp speed. 

Gossamer is a native app written in Swift and Metal.

<img width="1556" height="1233" alt="image" src="https://github.com/user-attachments/assets/fea29cb2-3de1-4b91-9d31-9f1a57f811fc" />

<img width="1556" height="1233" alt="image" src="https://github.com/user-attachments/assets/10950353-9a6e-402a-84d8-7a98a108c422" />

## Features

- **Photos or a movie.** JPEG, HEIC and everything else macOS reads, in any mix of sizes and lenses. From a movie, Gossamer picks
  60 to 250 sharp frames.
- **Automatic cameras.** Finds where each photo was taken, and corrects lens distortion.
- **Color matching.** Evens out exposure and white balance between photos.
- **Live preview.** Watch the cameras appear and the splat form, and turn it while it trains.
- **Clear diagnostics.** See which photos were used, which were left out, and why.
- **Speed or quality.** Choose the image size, how many details to match, and how often to retry photos that don't fit.
- **Standard export.** A 3DGS `.ply` that opens in Fabric and other splat viewers.

## Performance

Gossamer is built on state-of-the-art research.

From a folder of photos to a finished splat, on an M1 Max:

| Scene | Photos | Finding cameras | Training | Total | PSNR | SSIM |
|---|---|---|---|---|---|---|
| Stump | 125 | 20 s | 34 s | **54 s** | 27.81 dB | 0.822 |
| Truck | 251 | 37 s | 19 s | **56 s** | 25.80 dB | 0.902 |
| Bonsai | 292 | 81 s | 28 s | **109 s** | 31.76 dB | 0.952 |

Training used at most 6.2 GB of GPU memory (Stump).

## Accuracy

**Cameras.** Every photo was placed, within a fraction of a degree of COLMAP:

| Scene | Photos placed | Largest rotation error |
|---|---|---|
| Stump | 125 of 125 | 0.37° |
| Truck | 251 of 251 | 0.57° |
| Bonsai | 292 of 292 | 0.58° |

Part of that is by design: Gossamer finds where each photo is centered, while COLMAP assumes the middle.

**Training.** Starting from the same COLMAP cameras, quality is on par with the original InstantGS:

| Scene | Gossamer PSNR | InstantGS PSNR | Gossamer SSIM | InstantGS SSIM |
|---|---|---|---|---|
| Stump | 27.10 dB | 27.14 dB | 0.798 | 0.800 |
| Truck | 25.47 dB | 25.36 dB | 0.890 | 0.889 |
| Bonsai | 30.67 dB | 30.72 dB | 0.935 | 0.937 |

PSNR and SSIM compare renders with every 8th photo, which training never saw. One run each.
[How we measure](docs/DEVELOPMENT.md#benchmarks) has the settings and commands.


## Getting started

### Download

Coming soon: a code-signed release of Gossamer on GitHub.

### Developers

You need a Mac with Apple silicon, macOS 15, Xcode and [Git LFS](https://git-lfs.com).

```bash
git lfs install && git clone https://github.com/Fabric-Project/Gossamer.git
```

Open `Gossamer.xcodeproj` and run it. 

### Workflow

1. Drop in a folder of photos, or a movie.
2. Click **Make Splat**.
3. Click **Export…** to save the `.ply`. If your viewer has an antialiasing option, turn it on (`Antialiased` in Fabric).

**For good results,** take 50 or more photos from all around, each overlapping a lot with the next. With fewer, some may be left
out.

**Known issue:** cameras can settle into a slightly bent path that still fits the photos well. We saw it in one of eight versions
of a test movie.

## How it works

1. **Rough cameras.** VGGT-μ guesses the cameras of up to 100 photos, and tells which photos look alike.
2. **Exact cameras.** Details matched between similar photos (SIFT) place the rest. Bundle adjustment then solves for all cameras,
   lenses and points together.
3. **Training.** InstantGS's schedule turns the points into a splat in 1,000 steps.

Images, matching, the network and training all run on the GPU, through Metal and MPSGraph.
[Development](docs/DEVELOPMENT.md) has the details, command-line tools and tests.

## Credits

Gossamer builds on the work of these researchers.

**Core methods**

- **[InstantGS](https://arxiv.org/abs/2612.29510)**: Redesigning 3D Gaussian Splatting for Subsecond Training. Kim and Won, 2026.
  Gossamer's training algorithm; the schedule, thresholds and density rules follow the
  [authors' code](https://github.com/jonggul2/InstantGS), and the Metal kernels are new.
- **[VGGT-μ](https://arxiv.org/abs/2611.36151)**: Lightweight Relative Pose Regression at Scale. Dillén, Nordström et al., 2026.
  The rough cameras, with the [authors' weights](https://github.com/davnords/VGGT-Mu).
- **[3D Gaussian Splatting](https://arxiv.org/abs/2308.04079)** for Real-Time Radiance Field Rendering. Kerbl, Kopanas, Leimkühler
  and Drettakis, 2023. The representation it all rests on.

**Finding cameras**

- **[DINOv3](https://arxiv.org/abs/2508.10104)**. Siméoni et al., 2025. VGGT-μ's image encoder.
- **[SIFT](https://doi.org/10.1023/B:VISI.0000029664.99615.94)**: Distinctive Image Features from Scale-Invariant Keypoints. Lowe,
  2004.
- **[RootSIFT](https://doi.org/10.1109/CVPR.2012.6248018)**: Three things everyone should know to improve object retrieval.
  Arandjelović and Zisserman, 2012.
- **Certifiably Optimal Anisotropic Rotation Averaging**. Olsson, Lochman, Malmport and Zach, ICCV 2025.
- **[Three-point pose](https://doi.org/10.1007/BF02028352)**: Review and Analysis of Solutions. Haralick, Lee, Ottenberg and Nölle,
  1994.
- **[Absolute orientation](https://doi.org/10.1364/JOSAA.4.000629)** using unit quaternions. Horn, 1987.

**Benchmarks**

- **[Mip-NeRF 360](https://arxiv.org/abs/2111.12077)** (Barron et al., 2022): Stump and Bonsai.
- **[Tanks and Temples](https://doi.org/10.1145/3072959.3073599)** (Knapitsch et al., 2017): Truck.
- **[COLMAP](https://doi.org/10.1109/CVPR.2016.445)**: Structure-from-Motion Revisited (Schönberger and Frahm, 2016): the reference
  cameras.

Ideas we may try next are in [RESEARCH.md](RESEARCH.md).

## License

Gossamer's code is under the [Apache License 2.0](LICENSE). The model it uses is not: VGGT-μ's weights are under the MIT License, and
its image encoder's under Meta's [DINOv3 License](Model/DINOv3-LICENSE.md). [NOTICE](NOTICE) has the details.
