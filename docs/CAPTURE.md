# Gossamer Capture: design

**Goal:** an iPhone app that films a scene with two rear cameras and LiDAR, alone or together with other iPhones. The movies are the same either way:
one makes a splat on the phone, and those of a session become a still or a moving splat in Gossamer on a Mac.

## Decisions

| Question | Choice | Why |
|---|---|---|
| Which cameras | The LiDAR depth camera, which includes the wide one, plus ultra wide or telephoto | The wide camera can't run next to it: it is the same camera. What a phone allows is asked of it (`supportedMultiCamDeviceSets`), with fallbacks |
| Depth in the file | Its own movie track of raw 16-bit floats, in meters | Lossless, about 5 MB/s. In a test, Apple's depth HEVC was off by 5 to 90 cm |
| Clock | Cristian's algorithm against the main phone, over Network.framework | Followers stagger their probes over Wi-Fi. The answer with the shortest way back is the best one, and its error is known |
| Start | "Record at this time", 1.5 s ahead | However long the message takes, all start at the same moment. Second 0 of every movie is that moment |
| Sound | Uncompressed, one channel | For lining up movies by sound, codecs would add their own delay |
| LiDAR in training | Starting points, and a depth loss | See below |

Not in this version: matching shutters between phones (they stay up to half a frame apart, and the file says by how much),
copying takes from phone to phone, the second camera in splats that move (Gossamer takes only the wide one).

## Parts

| Part | Where | What it does |
|---|---|---|
| `CaptureFile` | `GossamerCore/Capture` | The file format, and reading it. Everything else in Gossamer sees only this |
| `PoseTracker` | `GossamerTracking` in the package | Where the phone is, frame by frame. A module of its own, so that debug builds can optimize it: without that, an iPhone follows only every fourth frame |
| `PoseFollower` | `GossamerCore/Capture` | Runs the tracker while filming |
| `SharedClock`, `Rig` | `GossamerCapture` in the package | Time and takes between phones. Knows nothing of cameras or of the transport, so tests run on a Mac |
| `NetworkRigLink`, `RigChannel` | same | Bonjour discovery and encrypted TCP from up to 31 followers to one lead |
| `CaptureWriter` | same | Writes a take. Runs on a Mac too |
| `CameraRig`, `MotionSource` | same, iOS only | Cameras, microphone, motion |
| Gossamer Capture.app | `GossamerCapture/` | The window |

## The file

One `.mov` per phone and take. Other apps see an ordinary movie, for only the first track is enabled.

1. Wide video, HEVC. No frame reordering, a key frame every second, SDR, 0.8 bits per pixel: 66 Mbit/s at 1920 x 1440 and 30.
2. Ultra wide or telephoto video, the same.
3. LiDAR depth, `hdep`, unfiltered: unknown is NaN or 0.
4. Sound. What never came is silent, so that the rest stays where it belongs.
5. Timecode: the time of day by the main phone's clock, in 1/240 s, once a second. Gossamer lines movies up by it.
6. Motion, 100 times a second: turning, acceleration, gravity and attitude.
7. Lenses: focal length, center, exposure, ISO and focus of both, whenever they change.
8. Clock: how far this phone's clock was off from the main one, and how sure that is, twice a second.
9. Poses: where the phone was and how it was turned at each wide frame, and how many of the tracker's units make a meter.

What doesn't change is in the movie's metadata as JSON: phone, take, cameras, and where they sit on the phone.

`AVAssetWriter` fails with -17771 if one sample of a track lasts many seconds, or comes seconds after the others have moved on. So no
track may stay silent: `CaptureWriter` ends samples of quiet tracks itself.

## Poses recorded while filming

Takes record where the phone was at every wide frame. Gossamer starts from those cameras and goes straight to matching details and
refining. The network isn't run, unless fewer than 3/4 of the frames can be placed that way. Then the better result of the two is used.

1. `PoseTracker` follows corners of a small gray picture from frame to frame. The gyroscope tells how the phone turned, so the corners mostly
   have to tell how it moved. In half a minute, the gyroscope drifts by 1 degree. Corners alone drifted by up to 28.
2. LiDAR tells how large a unit is. Its depth is matched to the frame of the same moment, even if it comes some frames later.
   The unit changes along the way, up to 5 times in one take, so on reading, each step gets the size LiDAR saw then (`PoseSample.even`).
3. A take whose track misses 5% of the time, or has no scale though there is depth, is followed again when it is opened. So are older takes.
4. Until its own cameras are refined, Gossamer shows the recorded ones, with what LiDAR saw as colored points. The points then move along to
   the refined cameras.
5. Few frames can fall into parts that see too little of each other. They used to be dropped, all but the largest. Now each stays where the solver
   has it, and one that shares fewer than 10 points with the largest goes to where the phone says.
6. Several phones, or a phone that lost its way, count from different places. `TakeAlignment` matches details between up to 16 frames of each,
   and LiDAR tells where those are. All know what is up, so only a turn to the side, a shift and a bit of scale are left to find. Without LiDAR, or if too
   little matches, the network is asked as before.

How far the recorded cameras are from the refined ones, after moving all onto them at once (median, 60 frames per phone, or 80 of one):

| Take | Before | Held by the gyroscope | And steps sized by LiDAR |
|---|---|---|---|
| 19:23, two phones | 33.6 cm, 9.1 degrees | 28.5 cm, 1.1 degrees | 2.8 cm, 0.5 degrees |
| 17:52, at night | 8.5 cm, 2.7 degrees | 3.6 cm, 0.6 degrees | 1.8 cm, 0.6 degrees |
| 15:11, ultra wide | 2.1 cm, 1.8 degrees | 0.9 cm, 0.4 degrees | 0.6 cm, 0.4 degrees |

The two time spans in this, 1.5 s each, were chosen on these takes. An earlier two-phone take, not used for that, is at 1.2 cm and 1.2 degrees.

Solving each phone's cameras alone, and then moving them onto the others, comes out 2 mm from solving all together, so all are solved together. All 124
frames of both two-phone takes are placed.

`--poses off` turns this off in the command-line tool. 80 frames, the phone's settings, held-out wide frames:

| Take | Placed, without and with | Held-out, without and with |
|---|---|---|
| 08:31 | 74 and 74 of 75 | 28.86 and 28.87 dB |
| 08:33 | 71 and 75 of 81 | 25.50 and 25.52 dB |
| 08:44 | 76 and 81 of 82 | 24.08 and 23.98 dB |
| 15:11, ultra wide | 82 and 82 of 82 | 22.14 and 22.23 dB |

So it is the same quality, with a few more frames. A fifth take, at night with the ultra wide camera, gains the most:

| Frames asked for | Placed without | Placed with | Off from the cameras of all 270 frames (median) |
|---|---|---|---|
| Auto | 170 of 270 | 269 of 270 | |
| 80 | 24 of 82 | 76 of 82 | 0.5% of the distance, 0.25 degrees |
| 60 | 13 of 62 | 55 of 62 | 0.9%, 0.5 degrees |
| 40 | 11 of 42 | 26 of 42 | 2.6%, 0.7 degrees |

As the cameras are nearly right, the first solve takes 5 rounds instead of 30, with the same error: with all frames, 17 instead of 29 s for 08:33, and
37 instead of 39 s for 08:44. Half as many pairs to match lost 3 to 6 photos.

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

It never says less than 0.700 m, and doesn't mark what is wrong. We found no source that mentions this.

An iPhone 17 Pro does better, with the same app and file format. In one take of a laptop from 0.15 to 0.46 m away, its distances were in proportion to those the
camera's own movement tells: within 2% up to 0.37 m, and 5% off beyond. An iPhone 14 Pro that filmed the same said 0.7 m and more. So the 14 Pro's LiDAR, or what iOS makes of
it, is at fault. Gossamer trusts near depth in pictures that have some below 0.6 m, and otherwise only from 0.72 m on. That no reading is off by the same factor
everywhere **is still to check with a tape measure**.

LiDAR and network depth line up to about 1 of LiDAR's 320 pixels, but fit best with LiDAR's picture 2% smaller. So takes now save what iOS says
about the lens (`bend`), and whether it calls the depth absolute. Neither is used yet: Gossamer finds the distortion itself.

### Tried without gain

One or two runs each on the three takes:

- **LiDAR in finding cameras**, as distances in the solver and for new points: the same quality, and 1 to 3 frames fewer placed. That was before wrong parts were dropped.
- **A stronger or weaker depth loss**, 0.3 to 10 times: the same or worse.
- **Smearing what splats show as the gyroscope says the frame was**, as the shutter is open for 8 ms: within 0.2 dB. The smear is real on the wide camera, 3 to
  10 pixels, but the telephoto shows less of it than the gyroscope tells. Stabilizing the lens may be why.

## Which frames

Half and half with the ultra wide camera. Three wide ones for each of the telephoto camera: that sees little of the scene, and parts that few frames show turn into fog. With the same cameras
and held-out frames, and 64 frames to train from:

| Take | Wide, half and 3/4 of frames wide | Telephoto, half and 3/4 of frames wide |
|---|---|---|
| 08:33 | 25.9 and 28.4 dB | 24.1 and 22.5 dB |
| 08:44 | 22.0 and 24.4 dB | 26.1 and 25.3 dB |
| 08:31 | 29.2 and 30.2 dB | 27.0 and 25.2 dB |

All telephoto frames on top of all wide ones made wide views 0.3 to 1.8 dB worse than none did: they take half of the training steps.

The ultra wide camera costs wide views next to nothing, and adds views of its own. So it is the usual second camera. One take, always the same
cameras and held-out frames:

| Wide and ultra wide frames to train from | Wide views | Ultra wide views |
|---|---|---|
| 64 and 0 | 23.5 dB | 13.7 dB |
| 48 and 16 | 23.5 dB | 22.6 dB |
| 32 and 32 | 23.1 dB | 23.6 dB |
| 16 and 48 | 22.9 dB | 24.9 dB |
| 64 and 64 | 23.7 dB | 24.6 dB |

There is no take of one scene with both the ultra wide and the telephoto camera yet. At night the ultra wide picture was a fifth darker at the same
exposure, which matching coped with.

Only sharp frames, spread along the way, are used rather than all. At 30 frames a second, neighbors show the same, so more of them cost time and bring little.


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
- The camera settings have a resolution for each camera. `RigSettings` carries the wish to all phones; each takes the nearest size it has, and
  `SizePlan` says what to try if that is too much: the camera with the larger pictures gives way, the second one before the main one. A wish
  is only limited by `hardwareCost`, not by `systemPressureCost`. Automatic never goes above 1920 x 1440.
- A camera on its own runs in an ordinary `AVCaptureSession`, for one with several cameras offers fewer sizes.
- An iPhone 14 Pro with LiDAR, 15 s each, without a lost video frame: wide and ultra wide both at 3840 x 2160 and 30 frames a second (cost 0.5,
  pressure 0.73, 196 Mbit/s), wide alone at 4032 x 3024 and 30 (146 Mbit/s), and wide alone at 3840 x 2160 and 60. Above 1920 x 1440, one to
  three LiDAR frames a second are missing. Two cameras at 60 don't go above 1920 x 1440. 3840 x 2160 is 16:9: a little wider than the whole
  sensor's 4:3, but less high. How long the phone stays cool enough is not measured.
- To measure another phone, start a debug build with `GOSSAMER_FORMATS=1`: `FormatProbe` prints every size and what each pair costs.
  `GOSSAMER_CAMERAS="3840x2160 3840x2160 30" GOSSAMER_RECORD=15` records with those sizes.
- Stabilization is off, for it bends the picture. Focus, exposure and white balance are locked while recording.
- A tap on the main picture focuses and exposes there once, and both stay until "Auto" is pressed. The second camera aims in the same direction. In a
  session, only the phone that leads can do that, and the others aim at the middle of their own pictures: distances differ from phone to phone, and
  `lensPosition` is no distance. The slider then makes all pictures up to 3 stops brighter or darker than each phone would.
- A take waits up to 4 s until all phones have settled. If a camera that follows the scene still searches when a take is announced, it may go on until just
  before the movie starts, and is locked then. It used to be locked at once.
- The longest exposure can be 1/24 to 1/500 s, but never longer than a frame lasts.
- Depth that comes before the writer is ready waits, instead of being dropped. A take from before that lacked 14% of its depth, one from after 2%.
- Video has 0.8 bits per pixel, without a limit: 66 Mbit/s for a camera at 1920 x 1440 and 30, 199 at 3840 x 2160 and 30. It was 0.4 before, and
  every take used all of it. Encoded on a Mac, stills with some noise kept 92% of their fine detail at 0.4, 96% at 0.8 and 98% at 1.6;
  with much noise, 84 to 87%, 88% and 96%. No phone has recorded at 0.8 yet: the figures above for an iPhone 14 Pro are from 0.4.
- If the encoder falls behind, frames are dropped and counted. The camera is never blocked.

## The window

- **Camera:** the panel at the top left has the main camera, the session, its take, and every other phone with what is wrong with it, if anything.
  The other camera and LiDAR have pictures of their own. A tap on LiDAR's lays it over the main picture too.
- **Camera Roll:** covers everything, and the cameras rest meanwhile. Others in the session see the phone as getting ready, and a take that starts
  then is missed. After a take, the camera stays open.
- **Splats** open from their `.ply`, which `SplatFileReader` reads. It only takes files as Gossamer writes them. Where to look from is saved next to the
  picture of a splat. Without that, `Orbit(around:)` finds a place outside.

## Older iPhones

The app runs from iOS 16.4 on, for phones such as the iPhone X. Before iOS 18 it only records: `CaptureModel.makesSplats` is false, and `SplatJob` refuses to start.
Leading, following and the shared clock are the same everywhere.

- Phones that can't run several cameras at once film with the wide one alone.
- iOS 16 doesn't tell how to turn pictures upright, so `GravityWatch` finds out from gravity.
- `Locked` stands in for Swift's `Mutex`, which needs iOS 18, in code that all phones run.

## Sessions

One phone leads, others join it. Messages say how things are, not what to do: "the take is this one, from then until then". The main phone
repeats that every second, so a lost message or a phone that was away for a moment does no harm. A phone that loses the main one goes on
recording until someone stops it.

What to focus on is an `Aim` in the same message: another `id` means to focus again, another `bias` only changes exposure. Each phone's status has the
aim it settled on, so a green check next to its name means that it is ready for a take, and a spinner that it isn't yet. Phones with an older app don't tell, and nobody waits for them.
Followers only listen to the main phone, so it passes on to all how each of them is doing.

Phones on their own look for sessions too, so that they can ask to join. The main phone makes known its name, the session's, and a number for each. A phone
asks once per session, and never while it records. After a break it joins again by itself, also if the main phone or the session has another name now.

Take numbers belong to the session ID. New sessions start at 1 even when the name was used before. `TakeFileName` names the movies, such as
`Test-Scene-vPhone-Take-1.mov`. Phones with the same name get part of their number added, and no take ever replaces another. The movie's `CaptureInfo` has
the session and the take too.

iOS only tells apps "iPhone" as the phone's name, unless Apple grants `com.apple.developer.device-information.user-assigned-device-name`. Until then, a phone
is called by its model and a number, such as "iPhone X 3F2A", until someone types a name.

The first take of two phones, an iPhone 14 Pro and an iPhone 17 Pro, 11 s: both have all 345 frames of both cameras, without gaps. By their sound, compared at
48 kHz, their clocks agreed to 0.2 ms, though the second phone only vouched for 2 to 3 ms. Frames were 0.2 ms apart at the start and 0.9 ms at the end, which was luck:
shutters aren't matched.

An iPhone 14 Pro and an iPhone X filmed a screen with running timecode at 60 frames a second, 13.5 s, on 2026-12-31. How far each picture was between two
frames of the timecode tells the time to about 2 ms, for the screen itself takes a while to change, and rolling shutters aren't corrected:

- By the shared clock, the phones agreed to 1 ms on average, though the iPhone X only vouched for 2 ms.
- By the first snap of fingers, their sound agreed to 1.1 ms.
- No phone lost a color frame, and frames came within 0.05 ms of when they should. But the 14 Pro made 59.994 a second and the X 60.009, so their shutters
  drift apart by 14 ms a minute. Each frame's time in the file accounts for that.
- The iPhone X lost 52 ms of sound, and in other takes up to 166 ms. The writer closes such gaps, so later sound came too early. One older take was lined up
  5 frames wrong by that. Gaps are now filled with silence, sound waits if the writer has no room, and the log says how much is missing. Gossamer trusts
  the shared clock for phones of one take, whatever their sound says.

## Send Shoot to Mac

1. Open **File → Receive Shoot** in Gossamer on the Mac. Choose the destination folder and leave the receiver window open. By default each start creates a fresh pairing code and shows the QR code immediately. **Reveal in Finder** selects the destination folder even before a transfer. Only show it to trusted people. Anyone who can read it can send files while this receiver is running.
2. Capture shows an in-app notice when a receiver appears. Point the lead iPhone’s normal Gossamer camera at the QR code while idle and tap **Pair**. If several Macs are available, choose one in **Camera Roll** and tap **Scan with Camera**. You can also enter or paste the code in Camera Roll. “Paired” means the receiver proved it has the same key. The phone reconnects for the actual transfer. Start a session before recording, even for one phone. The pairing outlasts sleep and lost networks: Capture looks for the Mac again. A one-time pairing ends with **Unpair**, when Capture quits, or when the receiver restarts.
3. On each follower, enable **Allow sending takes to the lead’s Mac** in the invitation, or enable **Session → Let the lead send my takes** after joining. Pairing with a Mac does not grant this permission. Enable it only for a trusted lead. This switch applies to the current session. The lead chooses the destination for all participating phones.
4. After the last take finishes saving, open **Camera Roll** on the lead. Check the Mac and the sharing status next to each connected follower. Tap **Send Shoot to Mac** once.
5. Keep Capture open on every phone. Check each phone's result on the lead and the verified counts on the Mac before ending the session. Four phones with five takes each should show five recordings from each of four cameras. A phone that missed a take or disconnected can have fewer. A disconnected phone does not receive commands.

### Changing sessions and managing local storage

- **Session → New Session** on the lead keeps camera settings and starts a fresh shoot. Trusted followers join when ready.
  Other phones can accept the invitation for this shoot only. No fixed camera list is required.
- For a break, leave Capture open. After a relaunch, the original lead can use **Session → Resume Session** to restore
  the shoot ID, camera settings, next take number and saved takes. Followers rejoin using their usual trust settings.
  A follower that explicitly left can choose the session under **Sessions Nearby**.
- **Camera Roll → Sessions** groups this phone’s movies by shoot. Expand a session for individual takes, total storage
  and transfer status. To send an earlier shoot from one phone, leave follower mode, pair with a Mac, expand the
  shoot and choose **Send This iPhone’s Takes to Mac**. To collect from everyone, resume the shoot on the lead.
  **On This iPhone** contains standalone movies and older files without a saved session index. Splats stay separate.
- **Delete Verified Takes from iPhone** appears after a Mac has acknowledged all remaining local takes in that shoot.
  Confirm that the Mac copy still exists. Capture checks the local contents against the acknowledged digests before
  deleting. This affects only the selected shoot on this phone. An active session keeps its next take number.
  Cleaning up a closed session also removes its local resume entry.

### Clear verified follower recordings

Allow **Let the lead delete verified takes** in Session or opt in when joining. This is off by default, including for
previously trusted leads. For your own phones, save the choice under **Trusted Leads**. Sending permission alone never
allows deletion. A lead with deletion permission can clear verified takes without a second prompt on the follower.

After checking the Mac copies, open **Camera Roll → Follower Storage** on the lead. Check each eligible phone and
confirm **Clear Verified Takes on Followers**. This affects only this session on the connected, eligible followers.
Leave Capture open on the phones. Each follower checks its permissions and hashes its files locally before deletion.
Busy phones and phones with unverified takes are skipped. A disconnected phone gets no deferred deletion request.
Check the per-phone results before packing up. The lead’s own recordings use the separate local cleanup button.

### Transfer performance

A compatible receiver advertises support for a SHA-256 trailer. Capture computes each digest as it uploads the movie,
including any resumed prefix in the hash. The Mac reads the saved file back and checks it before acknowledging the take.
Older receivers continue to use checksums in the initial manifest. Each phone reads one chunk ahead and waits for the
previous send to complete before submitting another. When a slot opens the next queued phone wakes immediately.

The MB/s figure is average movie payload throughput for the current take, excluding bytes skipped on resume. The Mac’s
figure measures received bytes. The sender’s figure measures bytes accepted by the network stack. To compare full shoots,
also time from Send to the final verification, including queue waits and disk checks.

The rig sends the receiver name and temporary upload key over its encrypted connection to opted-in followers. Each phone independently resolves the Mac's Bonjour service and sends its own files over a TLS connection with the upload key. Allow local network access on all devices. The transport allows peer-to-peer Wi-Fi. A shared Wi-Fi network is the simplest setup. This workflow does not use AirDrop.

The Mac names each new shoot folder after the lead’s session at first transfer (for example, **Timecode Test**). A different shoot with the same name gets a numeric suffix. Keep the hidden UUID marker so later transfers find the same folder. Existing **Shoot UUID** folders remain in use. Inside each folder the Mac writes a JSON manifest per phone and one folder per take number and UUID. Each movie is named by phone UUID so identical camera names do not collide. The manifests describe the expected files, including their sizes and SHA-256 digests. Only verified recordings receive a .mov extension. Files keep all original tracks and metadata.

**Retrying.** If a transfer stops, choose the same folder and send again from the active or saved session. Use the new code if the receiver restarted. The Mac resumes hidden partial files, verifies completed files and refuses to overwrite a conflicting recording. A checksum failure discards only the damaged partial. Send again to start that file from the beginning. Stop Receiving or close the receiver window to stop accepting connections.

## Rig connections

Use the same version of Capture on every phone. The lead advertises a session and a Curve25519 public key over Bonjour.
Followers trust the discovery record when selecting a session and keep that key across reconnects. Discovery does not verify
ownership of a phone, so use a trusted network. Each connection uses a fresh follower key and lead challenge, with separate
AES-GCM keys and ordered frames in each direction. Followers learn about one another through the lead's roster.

Recording needs no Mac. When sending a shoot, the Mac admits two movie uploads at once from queue-aware phones.
Queued phones receive a negative resume offset until a slot opens. Older senders retain immediate admission.

### Remembering a rig

- On each follower, enable **Remember these choices for this lead** when joining, or choose **Trust and Auto-Join** after connecting. Capture remembers the
  lead’s device ID and public key. A changed name is fine. A replacement key requires manual approval. When idle, a phone
  joins a trusted session with recording permission only by default. Under **Session → Trusted Leads**, turn on
  **Allow sending in future sessions** for a lead to grant sending now and on subsequent joins. The lead chooses the
  destination Mac. The current-session switch can override that choice for one shoot. Turning off the saved permission
  also revokes it in the active session with that lead. **Leave Session** skips that session across launches until you explicitly rejoin.
  **Forget** removes both saved permissions. It leaves the current connection intact.
- On the Mac, enable **Allow remembered leads** before choosing the folder. Scan the reusable code with the lead and select
  **Camera Roll → Remember This Mac**. For subsequent leads, use **Pair Another Lead**. Only one Mac is saved per lead.
  The next time the Mac opens Receive Shoot and chooses a folder, Capture reconnects automatically, even after a rename.
  Sending still requires **Send Shoot to Mac**. The reusable credential stays in the two devices’ Keychains.
- **Forget Saved Mac** removes automatic pairing on that phone. **Unpair** also ends its current pairing. To revoke every
  copy of the reusable code, stop receiving and select **Reset Pairing Code** on the Mac. Disabling remembered leads
  temporarily uses a one-time code and leaves the saved key intact.
