# Gossamer Capture: design

**Goal:** an iPhone app that films a scene with two rear cameras and LiDAR, and either makes a splat of it on the phone (3D), or records one
view of a moving scene together with other iPhones (4D), for Gossamer on a Mac to train.

## Decisions

| Question | Choice | Why |
|---|---|---|
| Which cameras | The LiDAR depth camera, which includes the wide one, plus telephoto or ultra wide | The wide camera can't run next to it: it is the same camera. What a phone allows is asked of it (`supportedMultiCamDeviceSets`), with fallbacks |
| Depth in the file | Its own movie track of raw 16-bit floats, in meters | Lossless, about 5 MB/s. In a test, Apple's depth HEVC was off by 5 to 90 cm |
| Clock | Cristian's algorithm against the main phone, over Multipeer Connectivity | Bluetooth and Wi-Fi, with or without a network. The answer with the shortest way back is the best one, and its error is known |
| Start | "Record at this time", 1.5 s ahead | However long the message takes, all start at the same moment. Second 0 of every movie is that moment |
| Sound | Uncompressed, one channel | For lining up movies by sound, codecs would add their own delay |
| LiDAR in training | Starting points, and a depth loss | See below |

Not in this version: matching shutters between phones (they stay up to half a frame apart, and the file says by how much), camera poses
recorded while filming, copying takes from phone to phone, the second camera in splats that move (Gossamer takes only the wide one).

## Parts

| Part | Where | What it does |
|---|---|---|
| `CaptureFile` | `GossamerCore/Capture` | The file format, and reading it. Everything else in Gossamer sees only this |
| `SharedClock`, `Rig` | `GossamerCapture` in the package | Time and takes between phones. Knows nothing of cameras or of Multipeer Connectivity, so tests run on a Mac |
| `MultipeerLink` | same | Finds phones and carries messages |
| `CaptureWriter` | same | Writes a take. Runs on a Mac too |
| `CameraRig`, `MotionSource` | same, iOS only | Cameras, microphone, motion |
| Gossamer Capture.app | `GossamerCapture/` | The window |

## The file

One `.mov` per phone and take. Other apps see an ordinary movie, for only the first track is enabled.

1. Wide video, HEVC. No frame reordering, a key frame every second, SDR.
2. Telephoto or ultra wide video, the same.
3. LiDAR depth, `hdep`, unfiltered: unknown is NaN or 0.
4. Sound.
5. Timecode: the time of day by the main phone's clock, in 1/240 s, once a second. Gossamer lines movies up by it.
6. Motion, 100 times a second: turning, acceleration, gravity and attitude.
7. Lenses: focal length, center, exposure, ISO and focus of both, whenever they change.
8. Clock: how far this phone's clock was off from the main one, and how sure that is, twice a second.

What doesn't change is in the movie's metadata as JSON: phone, take, cameras, and where they sit on the phone.

`AVAssetWriter` fails with -17771 if one sample of a track lasts many seconds, or comes seconds after the others have moved on. So no
track may stay silent: `CaptureWriter` ends samples of quiet tracks itself.

## Motion in finding cameras

`Sensed` reads how the phone was turned at each frame, and `TurnGuide` compares that with the cameras. Its gyroscope drifts, so it is only asked
about frames close in time.

1. The network's guesses are off by 2 to 7 degrees, or altogether wrong. The phone turns them right.
2. A place that would turn a frame more than 15 degrees otherwise than the phone did is a mix-up of things that look alike, and is not used.
3. Where matches are too few to find a camera from nothing, the known turn leaves only its position to find.
4. Gravity says what is down, also for phones that stand still in 4D.

`--motion off` turns this off in the command-line tool. On three takes from an iPhone 14 Pro, with the phone's settings, 80 frames and one run
each, every 8th held out:

| Take | Frames placed, without and with | Held-out, without and with |
|---|---|---|
| 08:31, easy | 77 and 80 of 80 | 26.72 and 26.22 dB |
| 08:33, 17 s, much blur | 58 and 62 of 82 | 23.22 and 24.76 dB |
| 08:44, 36 s | 67 and 68 of 82 | 23.94 and 23.77 dB |

More frames placed also means more, and harder, frames held out, so the dB only compare roughly. What is still left out is nearly all from the
telephoto camera, and blurred. From all frames of the 17 s take, 255 instead of 236 of 399 were placed.

LiDAR was tried for placing frames too, as the depth of details that only one placed frame shows. It placed no more, so it is not used for that.

## LiDAR in training

1. `Lidar` reads the depth of each wide frame, corrects it for the lens, and drops edges and what is over 5 m away. It only goes with the
   wide pictures: iOS gives it the same field of view and lens distortion as those.
2. Photos alone don't tell how large a scene is. The matched points do: the depth of all frames is multiplied by the one factor that fits
   them best.
3. Parts that most matched points nearby are in front of are dropped, for LiDAR is [wrong up close](#how-far-to-trust-lidar). Frames that still contradict
   the points by over 10% are left out.
4. Still splats start from LiDAR's points too, at most a third as many as there will be splats, and a depth loss holds splats to what it saw.
5. In splats that move, it grounds Depth Anything 3, which knows shapes well but distances less: each pixel moves by as much as the network was off
   nearby, at about the same depth. So it keeps the network's edges, and also corrects what LiDAR missed. Neither Depth Anything 3 nor ZipDepth can
   take depth as an input.

`--lidar off` turns it off in the command-line tool. A test makes a take out of Truck's photos, with depth from a splat of 100 of them, 1%
noise and an unknown scale. Training from 20 frames, over 3 seeds:

| | Held-out frames | Depth off by (median) |
|---|---|---|
| Without LiDAR | 20.94 to 21.02 dB | 4.4 to 5.2% |
| With LiDAR | 21.43 to 21.49 dB | 1.6 to 1.7% |

That depth is better than a phone's, and knows of photos that training didn't see. So it shows that the way from file to splat works, not
what real LiDAR gains.

Three takes from an iPhone 14 Pro do. Of 160 frames, about 64 train and every 5th is held out, always the same ones. Means of the held-out frames, two runs each with LiDAR and one without:

| Take | Wide, without and with | Telephoto, without and with |
|---|---|---|
| 08:33, 17 s, much blur | 26.9 and 28.1 dB | 22.5 and 22.9 dB |
| 08:44, 36 s | 24.5 and 25.1 dB | 27.2 and 27.5 dB |
| 08:31, easy | 29.4 and 29.4 dB | 25.4 and 25.9 dB |

Runs differ by up to 0.1 dB on wide frames, and 0.5 dB on telephoto ones.

For step 5, a quarter of what LiDAR saw was hidden, and compared with what came out there. How far off depth was, for half of the pixels:

| Take | Depth Anything 3 | Times one factor | Grounded |
|---|---|---|---|
| 08:33 | 4.4% | 2.6% | 1.1% |
| 08:44 | 2.4% | 2.1% | 0.7% |
| 08:31 | 2.5% | 2.7% | 0.9% |

What that does for splats that move is not known: there is no real take of several phones yet.

### How far to trust LiDAR

Compared with points matched in the pictures alone, in the three takes:

| Distance | LiDAR says |
|---|---|
| 0.7 to 1.5 m | The same, to 1% or so |
| 1.5 to 2.5 m | 0 to 3% more |
| 0.6 to 0.7 m | 3 to 19% more |
| 0.5 to 0.6 m | 1.3 to 2.1 times as much |
| 0.3 to 0.5 m | 2.1 to 2.5 times as much, sometimes 4.5 |

It never says less than 0.700 m, and doesn't mark what is wrong. We found no source that mentions this, and don't know whether the sensor, iOS or the depth format is
why. **To check with a tape measure:** something at 30, 50 and 100 cm, with each depth format.

LiDAR and network depth line up to about 1 of LiDAR's 320 pixels, but fit best with LiDAR's picture 2% smaller. So takes now save what iOS says
about the lens (`bend`), and whether it calls the depth absolute. Neither is used yet: Gossamer finds the distortion itself.

### Tried without gain

One or two runs each on the three takes:

- **LiDAR in finding cameras**, as distances in the solver and for new points: the same quality, and 1 to 3 frames fewer placed. That was before wrong parts were dropped.
- **A stronger or weaker depth loss**, 0.3 to 10 times: the same or worse.
- **Smearing what splats show as the gyroscope says the frame was**, as the shutter is open for 8 ms: within 0.2 dB. The smear is real on the wide camera, 3 to
  10 pixels, but the telephoto shows less of it than the gyroscope tells. Stabilizing the lens may be why.

## Which frames

Three wide ones for each of the telephoto camera. That sees little of the scene, and parts that few frames show turn into fog. With the same cameras
and held-out frames, and 64 frames to train from:

| Take | Wide, half and 3/4 of frames wide | Telephoto, half and 3/4 of frames wide |
|---|---|---|
| 08:33 | 25.9 and 28.4 dB | 24.1 and 22.5 dB |
| 08:44 | 22.0 and 24.4 dB | 26.1 and 25.3 dB |
| 08:31 | 29.2 and 30.2 dB | 27.0 and 25.2 dB |

All telephoto frames on top of all wide ones made wide views 0.3 to 1.8 dB worse than none did: they take half of the training steps.

## From lens to disk

- Video is never copied or converted. The camera fills IOSurfaces from its own pool, and the HEVC encoder reads the same surfaces. They are
  in the format that both prefer: 4:2:0 with Apple's lossless compression, or without it if the phone doesn't offer that.
- All outputs arrive on one queue, which only hands them on. Nothing else runs there, or the camera's pool would run dry.
- Depth is copied once, 150 KB a frame. It isn't encoded, so the writer keeps what it gets until it writes a chunk. When those were LiDAR's
  own buffers, it ran out of them twice a second, and a tenth of its frames never came.
- The first movie an app writes makes iOS load the encoder. With Xcode's debugger attached, that stopped the whole app for 11 s, and the take
  failed. So the app writes a tiny movie and throws it away before it starts the cameras: 0.1 s, or 8 s with a debugger. The cameras
  themselves then take 0.4 s, or 12 s.
- A phone that is late starts its movie later, and says so in `CaptureInfo`.
- `AVCaptureDataOutputSynchronizer` pairs depth with the wide frame of the same moment. The other camera has its own shutter, so waiting for it
  would only hold on to buffers.
- Times are the camera's own. The session's clock may be the microphone's, so what comes from elsewhere is converted to it.
- Formats must fit `hardwareCost`. If they don't, the next smaller ones are tried. An iPhone 14 Pro runs both cameras at 1920 x 1440 and
  30 frames a second with LiDAR at a cost of 0.5, and a pressure of 0.22. `systemPressureCost` may go up to 2: takes are short, and
  at 1, a phone that can't film forever would drop to small pictures. How long that lasts has yet to be measured on a phone.
- Stabilization is off, for it bends the picture. Focus, exposure and white balance are locked while recording.
- If the encoder falls behind, frames are dropped and counted. The camera is never blocked.

## Sessions

One phone leads, others join it. Messages say how things are, not what to do: "the take is this one, from then until then". The main phone
repeats that every second, so a lost message or a phone that was away for a moment does no harm. A phone that loses the main one goes on
recording until someone stops it.
