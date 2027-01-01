# Gossamer

**State-of-the-art Gaussian splat training, optimized for Apple silicon.**

Drop in photos or a movie and get a 3D Gaussian splat.

Drop in multiple movies and get 4D gaussian splat.

Trained locally on your Mac, at warp speed. Gossamer is a native app written in Swift and Metal.

<img width="1797" height="1292" alt="image" src="https://github.com/user-attachments/assets/700cb5a1-5346-4379-ae2a-dd0078a7b3c0" />

## Features

- **Photos or a movie.** JPEG, HEIC and everything else macOS reads, in any mix of sizes and lenses. From a movie, Gossamer picks
  60 to 250 sharp frames.
- **Splats that move, or 4DGS (experimental).** From 3 or more movies of the same moment, filmed by cameras on stands or in hands. Gossamer lines
  them up by their sound, timecode or first frames, and plays the result.
- **iPhone capture (experimental).** [Gossamer Capture](#gossamer-capture) films with up to two cameras and LiDAR at once and makes 3D splats on the phone.
  The experimental Wi-Fi transport is designed for one lead and up to 31 followers. Large rigs still need hardware validation.
- **Projects.** Save a splat with its cameras and settings, then export it again or train it further later.
- **Your own cameras.** Use cameras from COLMAP or from an earlier take, and save Gossamer's in COLMAP's format.
- **Automatic cameras.** Finds where each photo was taken, and corrects lens distortion.
- **360° photos and movies.** Drop in the stitched (equirectangular) picture; no need to cut it up first.
- **Fisheye and super wide lenses.** Gossamer solves for the lens, up to 200° and more, and uses everything it saw.
- **Color correction.** Learns exposure, white balance, dark corners and tone curve of each camera, and keeps them out of the splat.
- **Live preview.** Watch the cameras appear and the splat form, and turn it while it trains or is paused.
- **Clear diagnostics.** See which photos were used, which were left out, and why.
- **Speed or quality.** Pick Fast, Balanced or Full, or choose the image size, how long to train, how many details to match, and how often to retry photos that don't fit.
- **Standard export.** A 3DGS `.ply` that opens in Fabric and other splat viewers. Splats that move become a `.trigsbin`, for Fabric.

## Performance

Gossamer is built on state-of-the-art research.

From a folder of photos to a finished splat, with Gossamer 0.3 on an M1 Max:

| Scene | Photos | Finding cameras | Training | Total | PSNR | SSIM |
|---|---|---|---|---|---|---|
| Stump | 125 | 10 s | 31 s | **44 s** | 28.09 dB | 0.825 |
| Truck | 251 | 14 s | 16 s | **31 s** | 27.12 dB | 0.906 |
| Bonsai | 292 | 30 s | 30 s | **62 s** | 32.97 dB | 0.954 |

The total includes the short steps in between. PSNR and SSIM are of photos left out of training, with what the camera did to their light learned from the others.

Training used at most 6.2 GB of GPU memory (Stump).

## Getting started

### Download

[Download the latest code-signed release of Gossamer](https://github.com/Fabric-Project/Gossamer/releases).

It needs a Mac with Apple silicon and macOS 15 or later.

[Join the Fabric Discord for Gossamer feedback, support and ideas](https://discord.gg/CrG92BG7xp)

### Developers

You need a Mac with Apple silicon, macOS 15, Xcode and [Git LFS](https://git-lfs.com).

```bash
git lfs install && git clone https://github.com/Fabric-Project/Gossamer.git
```

Gossamer also needs three of our packages, in a folder `Fabric` two levels above the clone, such as `Code/Fabric` for `Code/Gossamer/Gossamer`:
[MPS-RTMPose](https://github.com/Fabric-Project/MPS-RTMPose), [MPS-EfficientTAM](https://github.com/Fabric-Project/MPS-EfficientTAM) and
[MPS-DepthAnything3](https://github.com/Fabric-Project/MPS-DepthAnything3).

Open `Gossamer.xcodeproj` and run it.

### Workflow

1. Drop in a folder of photos, or a movie.
2. Click **Make Splat** in the toolbar. You can pause at any time, and look around meanwhile.
3. Click **Export…** to save the `.ply`. If your viewer has an antialiasing option, turn it on (`Antialiased` in Fabric).

**For good results,** take 50 or more photos from all around, each overlapping a lot with the next. With fewer, some may be left
out.

### Splats that move

1. Film the same moment with 3 or more cameras, in an arc, about 45° from one to the next. They may stand still or be held, but if they
   move, they must see much of the same things. Leave their sound on, or start them all together.
2. Drop in all the movies. Gossamer shows what it can make of them: choose **4D Gaussian**, and set **Synchronization** to **None** if
   there is no sound or timecode.
3. Click a movie to nudge it by single frames if it is early or late. A phone that filmed with two
   lenses has a row for each, and both are used. Then choose the start and the length. 2 seconds are a good first try, and take about
   2 minutes.
4. **Cameras Moved** turns on by itself if the movies show that someone held a camera. Those on stands still count as standing then.
5. Click **Make Splat** in the toolbar, then play it with the space bar.

It looks best from between the cameras. Views from beyond them, or from sides that no camera filmed, fall apart.

### Projects

Choose **File > Save Project…** to keep the splat, its cameras and all settings in one file. Open it later to export again, or to go on with
**Splat > Train More**. It remembers where the photos and movies are, or holds copies of them if you ask for that. Projects of moving splats
can be opened and exported, but not trained further yet.

### Cameras from before, or from COLMAP

- **COLMAP:** drop its folder along with the photos, or choose Add… > COLMAP Cameras… later. The sidebar lists it under Media. Gossamer then skips finding the cameras, and saves the splat where COLMAP had it.
- **Next take, same cameras:** drop the project, or a folder from **File > Save Cameras…**, along with the next movies.
- **Other tools:** the folder from **File > Save Cameras…** has COLMAP's format.

Lenses with strong tangential distortion can't be used yet, nor can fisheye or 360° cameras. More in
[docs/saved-cameras.md](docs/saved-cameras.md).

### Comparing settings

Turn on **Hold Out**: 1 in 8 photos then stays out of training, and Gossamer shows how well the splat matches those. The match with photos
it learned from is always higher, and says little about new views.

### Gossamer Capture

An app for iPhones, best with LiDAR. Making splats on it needs iOS 18. From iOS 16.4 on, it records, alone or together with others, for
Gossamer on a Mac.

**To install it,** run the scheme **Gossamer Capture** from Xcode on your iPhone, with your own developer account. A free TestFlight version is
coming: [join our Discord](https://discord.gg/CrG92BG7xp) for access.

- **One iPhone:** walk around the scene. Then open the Camera Roll at the bottom left and tap the capture to make a splat on the phone, or drop the
  movie into Gossamer on a Mac.
- **Several iPhones, up to 8:** open the app on all. On one, start a session with the button at the bottom right, and tap **Join** on the others.
  Recording on the first then records on all, as `Test-Scene-vPhone-Take-1.mov` and so on. Drop all movies of a take into Gossamer. For a scene that
  moves, put 3 or more iPhones on tripods.

Gossamer uses LiDAR's depth and the recorded camera positions by itself. [Its design](docs/CAPTURE.md) tells what is in the movies.

## How it works

1. **Rough cameras.** VGGT-μ guesses the cameras of up to 100 photos, and tells which photos look alike.
2. **Exact cameras.** Details matched between similar photos (SIFT) place the rest. Bundle adjustment then solves for all cameras,
   lenses and points together.
3. **Training.** InstantGS's schedule turns the points into a splat. The number of steps fits the number of photos: 4 for each,
   and at least 1,000.

Images, matching, the network and training all run on the GPU, through Metal and MPSGraph.
[Development](docs/DEVELOPMENT.md) has the details, command-line tools and tests.

## Credits

Gossamer builds on the work of these researchers.

**Core methods**

- **[InstantGS](https://arxiv.org/abs/2612.29510)**: Redesigning 3D Gaussian Splatting for Subsecond Training. Kim and Won, 2026.
  Gossamer's training algorithm; the schedule, thresholds and density rules follow the
  [authors' code](https://github.com/jonggul2/InstantGS), and the Metal kernels are new.
- **[PPISP](https://arxiv.org/abs/2601.18336)**: Physically-Plausible Compensation and Control of Photometric Variations in Radiance Field
  Reconstruction. Deutsch et al., 2026. The color correction, after the [authors' code](https://github.com/nv-tlabs/ppisp).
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

**Splats that move**

- **[Depth Anything 3](https://arxiv.org/abs/2511.10647)**: Recovering the Visual Space from Any Views. Depth that agrees between
  cameras, from the authors' Base network.
- **[FreeTimeGS](https://arxiv.org/abs/2506.05348)**: Splats with a moment, a lifetime and a velocity.
- **[4C4D](https://arxiv.org/abs/2604.04063)**: Fading opacity, so that few cameras are enough.
- **[Open4DGS](https://open4dgs.asunemlabs.com)**: Learning how far each camera's clock is off while training. Tehrani, Mitchell, Yezbick and
  de la Peña, Arizona State University. The implementation is our own. Their recordings are also what Gossamer is tested on.

**Benchmarks**

- **[Mip-NeRF 360](https://arxiv.org/abs/2111.12077)** (Barron et al., 2022): Stump and Bonsai.
- **[Tanks and Temples](https://doi.org/10.1145/3072959.3073599)** (Knapitsch et al., 2017): Truck.
- **[COLMAP](https://doi.org/10.1109/CVPR.2016.445)**: Structure-from-Motion Revisited (Schönberger and Frahm, 2016): the reference
  cameras.

Ideas we may try next are in [docs/RESEARCH.md](docs/RESEARCH.md).

## License

Gossamer's code is under the [Apache License 2.0](LICENSE). Not all models it uses are: VGGT-μ's weights are under the MIT License, and
its image encoder's under Meta's [DINOv3 License](Model/DINOv3-LICENSE.md). Depth Anything 3's Base weights are under the Apache License. [NOTICE](NOTICE) has the details.
