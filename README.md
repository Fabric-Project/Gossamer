# Kata

A native macOS Gaussian splat trainer in Swift and Metal, implementing the algorithm of
[InstantGS](https://arxiv.org/abs/2612.29510) (Kim and Won, 2026). The kernels are written from the math, not
translated from the CUDA source.

**Status: step 1 of 4.** One view renders and differentiates correctly. Nothing trains yet.

| Step | Scope | State |
|---|---|---|
| 1 | Forward and backward pass for one view, checked against finite differences | done |
| 2 | COLMAP input, full spherical harmonics, loss, Adam; overfit one scene with a fixed splat count | next |
| 3 | Densification, probe points, pruning; quality comparable to the paper | |
| 4 | Multi-view batches, heavy-tile splitting, half precision, compressed optimizer state, no CPU sync | |

## Layout

- `KataCore/`: Swift package with the rasterizer, tests and benchmark
- `Kata/`, `Kata.xcodeproj`: Kata.app, for now a preview of a generated scene

## Commands

```bash
cd KataCore && swift test
```

```bash
cd KataCore && swift run -c release kata-bench
```

```bash
xcodebuild -project Kata.xcodeproj -scheme Kata -configuration Release -derivedDataPath build build
```

Requires Apple silicon and macOS 15.

## Gradient accumulation

Every (tile, splat) pair adds 9 sums to its splat. Two methods were measured on an M1 Max at 1237x822 with synthetic
scenes. Total GPU milliseconds for one view, forward and backward:

| Splats | Pairs | Float atomics | One record per pair, then sum |
|---|---|---|---|
| 1.5M | 4.0M | 20 | 25 |
| 1.5M | 9.5M | 19 | 29 |
| 0.7M | 15.9M | 18 | 33 |

Atomics win. The record path stays for now as a cross-check, until this is repeated on real scenes.
