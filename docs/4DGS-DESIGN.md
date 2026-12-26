# 4D splats in Gossamer: design

**Goal:** drop in 4 or more movies of the same moment, filmed by fixed cameras, and get a `.trigsbin` that plays. All in Swift and Metal, with
no new dependency. What we measured, and why these parts, is in [4DGS.md](4DGS.md).

Not in this version: moving cameras, views from sides that no camera films, and long takes. 4 cameras and 2 s at 1080p take about 2.6 GB of
photos in memory, so a take of more than about 10 s needs to be trained in parts.

## How it works

1. **Line up the movies.** By timecode if they have it, otherwise by sound.
2. **Find the empty room.** Each camera's median over the whole take.
3. **Find the cameras.** VGGT-μ guesses them from the empty rooms and from 8 moments. Matching details makes each guess exact: of the room, of its
   flat floor, and of whoever moves at 16 moments. The guess that lets the most details agree wins.
4. **Make starting points.** For the room: matched details, and depth from each empty room. For whoever moves: the space where all cameras see
   something that differs from the empty room.
5. **Train,** with splats that move, and opacity fading.
6. **Write a `.trigsbin`,** which Splat Loader already reads.

## What changes in the code

| Part | Today | Change |
|---|---|---|
| Splats, rasterizer, optimizer | Still | Each splat can have a velocity, a moment and a lifetime. Port of the prototype, about 230 changed lines. A scene that stands still must train as before |
| `Schedule`, `TrainingOptions` | 1,000 iterations | Longer training and fading, both off for photos |
| `Movie` | Picks frames along a moving camera's way | New `MovieSet`: lining up, frames at given times, the empty room |
| `CameraRefiner` | Gives up on 4 cameras 40–60° apart, below 50 shared points | For a few fixed cameras: match only where the guess allows, then solve. Also finds the lens, which the prototype was given |
| Starting points | Matched details only | New: silhouettes on Metal, and FlashDepth-S ported from `MPS-FlashDepth`. Its weights are 96 MB, about half as 16-bit floats, in Git LFS |
| `SplatFile` | PLY | New `TrigsbinFile` |
| `SplatJob`, `gossamer`, the app | Photos in, PLY out | A second job for movies of one moment, a `--moving` option, then a time slider in the app |

One movie still makes a still splat, as today. Several movies make a 4D splat only if you say so.

## Order, and when each step is done

Scores are for the arc of 4 (cameras 37, 17, 05, 02) of apt-dance-01, 2 s, between its cameras, over 3 runs: performers / full frame.

1. **Moving splats and `.trigsbin`. Done:** 23.9 / 19.5 over 5 runs, the prototype 24.0 / 19.6. Still photos: Truck 25.43 dB in 19–20 s, Stump 27.11 in
   23 s, Bonsai 30.66 in 20 s, all as before. `gossamer-clip` trains on the prototype's clip until step 3. The goal was: trained from the prototype's cameras and points: within 0.3 dB of its 24.0 / 19.5. Truck, Stump and
   Bonsai score and take as long as before.
2. **Cameras from movies. Done for the arc, not in general:** the worst pair is 1.8 px off, with lens and sync found by Gossamer itself, in about
   30 s. Training from them gives 24.2 / 19.9. The goal was at most 2.5 px. But of 8 other sets of 4 cameras of the same dance only 2 reach
   that. Five have a camera that is far off, and Gossamer says so. [Details](4DGS.md#cameras-found-by-gossamer).
3. **Starting points.** All together at least 23.7 / 19.2, from 4 movie files and nothing else.
4. **Another take,** not used for any choice above. No target; we report what we get.
5. **The app.** Drop the movies in, watch it train, play it.

Steps 1 to 3 are the command line only. Everything stays on the `4DGS` branch until step 3 is done and still photos are unchanged.

## Risks

- **Camera matching.** Works for some layouts only, see step 2. Cameras far from all others, and pairs that see little of the same floor, are what fails.
- **The empty room.** A performer who stays in one place becomes part of it, and dark clothes in a dark room barely differ from it. Then silhouettes
  have holes. SAM 2 would fix that, at the price of another network.
- **One clip.** Every choice so far was made on the same 2 s. Step 4 is there to find out.
