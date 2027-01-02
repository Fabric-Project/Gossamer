# 4D splats in Gossamer: design

**Goal:** drop in 3 or more movies of the same moment, filmed by fixed cameras, and get a `.trigsbin` that plays. All in Swift and Metal, with
no dependencies but our own MPS-RTMPose and MPS-EfficientTAM, and swift-timecode to show SMPTE timecode. What we measured, and why these parts, is in [4DGS.md](4DGS.md).

Not in this version: moving cameras, views from sides that no camera films, and long takes. 4 cameras and 2 s at 1080p take about 2.6 GB of
photos in memory, so a take of more than about 10 s needs to be trained in parts.

## How it works

1. **Line up the movies.** Each movie by its timecode if it has one, otherwise by sound. Phones of one take trust their shared clock, other
   cameras' timecode only as far as sound agrees with it, each for itself.
2. **Find the empty room.** Each camera's median over the whole take, without the people that RTMDet and EfficientTAM find.
3. **Find the cameras.** VGGT-μ guesses them from the empty rooms and from 8 moments. Matching details makes each guess exact: of the room, of its
   flat floor, and of whoever moves at 16 moments. The guess that lets the most details agree wins.
4. **Make starting points.** For the room: matched details, and depth from each empty room. For whoever moves: the space where all cameras see
   people. If there are none, where they see something that differs from the empty room.
5. **Train,** with splats that move, and opacity fading.
6. **Write a `.trigsbin`,** which Splat Loader already reads.

Each movie is read once, front to back, into a queue of decoded frames that refills when it is half empty. At most 8 movies decode at once, and
the GPU reads the decoder's memory without a copy. Every step per pixel or cell runs on the GPU; the CPU solves the cameras.

## What changes in the code

| Part | Before | Change |
|---|---|---|
| Splats, rasterizer, optimizer | Still | Each splat can have a velocity, a moment and a lifetime. Port of the prototype, about 230 changed lines. A scene that stands still must train as before |
| `Schedule`, `TrainingOptions` | 1,000 iterations | Longer training and fading, both off for photos |
| `Movie` | Picks frames along a moving camera's way | New `MovieSet`: lining up, frames at given times, the empty room |
| `CameraRefiner` | Gives up on 4 cameras 40–60° apart, below 50 shared points | For a few fixed cameras: match only where the guess allows, then solve. Also finds the lens, which the prototype was given |
| Starting points | Matched details only | New: silhouettes on Metal, and depth from all cameras together, by Depth Anything 3 Base from `MPS-DepthAnything3` (527 MB, in Git LFS there). It replaced FlashDepth-S on 2026-12-26 |
| `SplatFile` | PLY | New `TrigsbinFile` |
| `SplatJob`, `gossamer`, the app | Photos in, PLY out | A second job for movies of one moment, `gossamer moving`, then a time slider in the app |

One or two movies still make a still splat. Three or more make a 4D splat, unless you say that they are of different moments.

## Order, and when each step is done

Scores are for the arc of 4 (cameras 37, 17, 05, 02) of apt-dance-01, 2 s, between its cameras, over 3 runs: performers / full frame.

1. **Moving splats and `.trigsbin`. Done:** 23.9 / 19.5 over 5 runs, the prototype 24.0 / 19.6. Still photos: Truck 25.43 dB in 19–20 s, Stump 27.11 in
   23 s, Bonsai 30.66 in 20 s, all as before. The goal was: trained from the prototype's cameras and points: within 0.3 dB of its 24.0 / 19.5. Truck, Stump and
   Bonsai score and take as long as before.
2. **Cameras from movies. Done for the arc, not in general:** the worst pair is 1.8 px off, with lens and sync found by Gossamer itself, in about
   30 s. Training from them gives 24.2 / 19.9. The goal was at most 2.5 px. But of 8 other sets of 4 cameras of the same dance only 2 reach
   that. Five have a camera that is far off, and Gossamer says so. [Details](4DGS.md#cameras-found-by-gossamer).
3. **Starting points. Done:** 25.3 / 21.8 from 4 movie files and nothing else, in about 130 s. The goal
   was at least 23.7 / 19.2. [Details](4DGS.md#from-movies-alone).
4. **Another take. Done, and much worse:** 18.6 / 17.7 on spidermen-01, which was not used for any choice above. There was no target.
   [Details](4DGS.md#another-recording).
5. **The app. Done:** drop the movies in, watch it train, play it, export it.

Everything stays on the `4DGS` branch until it works on more than one recording.

## Risks

- **Camera matching.** Works for some layouts only, see step 2. Cameras far from all others, and pairs that see little of the same floor, are what fails.
- **The empty room.** Where somebody covers it in more than 9 of 10 frames, it still shows them. Animals and machines still become part of it if
  they stay in one place.
- **One clip.** Every choice so far was made on the same 2 s, and step 4 shows that they don't carry over to every recording.
