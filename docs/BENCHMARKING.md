# Comparing splat apps

Each scene (`truck`, `stump`, `bonsai`) has two folders. Both hold `images/` and COLMAP's cameras in `sparse/0/`.

- `all-photos`: what a user would drop in. Use it for **time**, memory and pictures.
- `training-photos`: every 8th photo is left out. Use it for **quality**.

## On each Mac

1. Copy the scene folders over. Quit everything else that uses the GPU.
2. Train on `all-photos` with the app's default settings. Time it from the start click to the finished splat.
3. Train on `training-photos` with the same settings, and export an uncompressed `.ply`, named after the app and scene.
4. If the app found its own cameras instead of using those in `sparse/0`, export them too, in COLMAP's binary format.
5. Write down the Mac, memory, macOS version, app version, settings, image size and times.

Do not copy photos from `all-photos` into `training-photos`: a splat that saw the held-out photos scores too high.

## Scoring

Copy the `.ply` files back to one Mac. Then, in `GossamerCore`:

```bash
swift run -c release gossamer-score ../../Benchmarks/truck "App A=a.ply" "App B=b.ply" --renders renders --csv truck.csv
```

Add `--cameras "App B=folder"` for an app that found its own cameras. The folder holds its `cameras.bin` and `images.bin`.

- **Drawn:** files do not say how their splats should be drawn, so each is scored both ways. `antialiased` suits Gossamer; `classic`
  is how the original 3DGS draws. Use each app's better row, and say so.
- **Color-matched PSNR** forgives a different exposure or white balance.
- **Own cameras cost some quality here,** because they never line up perfectly with COLMAP's. Compare such apps with each other.
- A splat that does not line up with the photos gets no score. Turned or flipped axes are found automatically; a moved or
  resized scene needs `--cameras`.

For Gossamer with COLMAP's cameras, which leaves out every 8th photo by itself:

```bash
swift run -c release gossamer-train ../../Benchmarks/truck/all-photos --output gossamer-truck.ply
```

With its own cameras, as in the app:

```bash
swift run -c release gossamer ../../Benchmarks/truck/training-photos/images --model ../Model/vggt-mu-half.safetensors --cameras gossamer-cameras --output gossamer-truck.ply
```

## Making a set

```bash
swift run -c release gossamer-score prepare ../../Data/mipnerf360/stump ../../Benchmarks/stump --images images_4
```
