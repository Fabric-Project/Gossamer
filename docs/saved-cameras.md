# Saved cameras: bring your own, keep what is done

A design for issue 24, with a working mock-up. It came out of a look at other tools, then three reviews that each
tried to break the draft: one for simplicity, one for professional work, one for correctness.

## The rule

Someone who drops photos and nothing else sees no new control before the first splat. Everything below shows up only when a file, a menu or
an earlier result asks for it.

## What the mock-up does

1. **Reuse.** *Change Settings and Redo* no longer finds the cameras again if nothing changed that they depend on. The sidebar says so, with
   *Find Again* next to it.
2. **Import.** Drop a COLMAP folder (binary or text) with the photos, or later. The import screen shows how many photos it knows, and offers
   *From COLMAP* or *Find Again*.
3. **Check.** Imported cameras are compared with the pictures. A camera that was bumped is marked, and mixed-up names stop the job.
4. **Save.** *File > Save Cameras…* writes a plain folder: COLMAP's files, and `gossamer.json` with what COLMAP has no place for.
5. **Go on.** Drop that folder alone, and the photos, settings, line-up and cameras are back. Drop it with the next take of the same rig, and
   its cameras are used again, going by the part of the names that stays (`take12_cam07`, `take13_cam07`).
6. **Train More.** *Splat > Train More* goes on with the finished splat. Stopping keeps what it learned until then.
7. **Command line.** `--use-cameras folder` and `--cameras folder`, for photos and for `gossamer moving`. `--refine steps` for photos.

Splats are saved in the space that the imported cameras came from, turned harmonics included, so they line up with everything else from
that tool.

## Projects

The first version of this design had no document format, as only the cameras were worth keeping. Editing and training on change that: a project,
`Truck.gossamer`, is the same folder with the finished splat in it, and Finder shows it as one file.

- `gossamer.json`, `cameras.bin`, `images.bin`, `points3D.bin`: as in a folder with saved cameras. Other tools can read them.
- `splats.bin`: the splats as they were in memory, 256 bytes each. A .ply won't do, as it has the cameras' look mixed into its colors.
  That look is in `gossamer.json` instead.
- `Media/`: only with *Copy photos and movies into the project*. Otherwise there are references, both relative and absolute.

It stays out of the way: there is no project to begin with, and nothing asks to save a splat that was exported. Opening one shows the finished
splat at once, without reading its photos in full. If they are gone, the import screen names them, and takes the folder that has them.

Training goes on with fresh optimizer state. On 24 photos of Truck, 300 more steps gave 38.9 dB after reopening, and 38.8 dB without
closing. So that state is only needed to pause in the middle of training, which comes next.

## Measured

Truck, 251 photos of 979 × 546, 32 of them held out, one run each:

| Cameras | Until they are ready | Held-out match | After 1,000 more steps |
|---|---|---|---|
| Gossamer's own | 24.2 s | 27.13 dB | 27.40 dB |
| COLMAP's, as they are | 1.3 s | 26.56 dB | 26.76 dB |

COLMAP's cameras with 2,000 steps from the start reach 26.92 dB. So imported cameras save time, but Gossamer's own fit better here. The
held-out photos do take part in finding the cameras. The next step is to start from imported cameras and refine them.

Four made-up movies of a rig: 12.7 s to find the cameras, 2.9 s to use saved ones for the next take.

## Limits

- **Lenses.** Training knows k1 and k2 only. Stronger tangential or higher terms are refused, not dropped, if they move anything by more than
  half a pixel. For calibrated rigs this comes first: p1, p2 and k3 in `Distortion` and its shader.
- **Not yet:** 360° and fisheye cameras, `transforms.json`, Metashape and RealityScan files, and a sheet to pair names by hand.
- **The check** looks along lines between two cameras. A camera that turned exactly along them goes unnoticed. The check of a rig has only
  been tried with made-up movies.
- **Frames of movies** are saved by name and time only, so other tools can't open the pictures.
- **Train More** needs the same photos as before. After reopening, it can't go on with moving splats, whose frames take long to prepare.
- **360° and fisheye pictures** can't be saved in projects yet, for their cameras can't be.

## Order from here

1. p1, p2 and k3.
2. Refine from imported cameras, and find a single bumped camera again from the others.
3. `transforms.json`, then Metashape.
4. Pause in the middle of training, close, and resume.
5. Editing: crop, delete, straighten. Training must then leave alone what was deleted.
