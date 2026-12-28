# v4: what changed and why

Goal: a viewer pausing on any frame should believe it was filmed. The story and the order of the shots are the
same as v3 up to the cutting; the tunnel at the end is gone. 1823 frames, 76 s, 24 fps. Everything is still built by code (`python -m film.build`); all textures are CC0 (Poly Haven).

## Train
- `nose.py`, `skin.py`, `fittings.py`, `cab.py`, `train.py`: the CR450AF end car is rebuilt from photo measurements
  (photo cameras solved together, creases triangulated, livery stored as distance fields so edges stay sharp at any
  zoom). Real lamp units, wiper, door gaps, glass with an interior behind it.

## Landscape
- `karst.py`: limestone peaks with sheer walls, ledges, talus and tree cover (integrated from a cliff field).
  The walls are broken into uneven beds and tilted blocks; smooth flutes read as a curtain behind the train in S8.
- `land.py`: farmland as geometry. Irregular plots cut from a warped plane, each on its own level with a raised bank;
  gaps become dirt tracks and ditches; beds, stubble, cane, orchards are instances near the cameras.
- `flora.py`: plants grown from branch skeletons with modelled leaves (no alpha cards), three to four variants each,
  a light version for the distance.
- `valley.py`: puts it together (hamlets, gardens, tree lines, river bamboo, hill wood, cutting planting).
- `slope.py`: the cutting. The concrete lattice on bare soil is gone; the sides are fine meshes of weathered limestone beds,
  spurs and gullies, overgrown with turf, ferns, shrubs and small trees.
- `river.py`: the new ending. A river about 200 m wide with banks, bamboo, a raft and two hamlets, a haunched main bridge
  (span 100 m) and 95 distant peaks. The line crosses it and curves away to the right behind the peaks.

## Shots
- S1: side light instead of back light, so the cliffs and the train catch the sun.
- S4: new camera. Helicopter ahead of the train looking back, 330 to 165 mm: the full-nose shot the film did not have.
  Its sky gets the same haze as the ground near the horizon and the plain goes on to the last peaks (hard green / violet
  line and a floating peak in the first full render; S4 is rendered a second time for this).
- S8: new camera. 800 mm from 380 m, locked on the nose. The noise barrier was moved out of S4 and S8.
- S5: camera hood (no window reflections), a little light in the cab.
- S7: a soft light behind the camera that only the train receives (a film crew's bounce); its near side was dull brown.
- S9: a drone leaves the cutting beside the train and the river opens up. SX: the train crosses into the low sun while the
  camera sinks to the water. The tunnel, its mouth and its lights are deleted.
- Leaves in the slipstream are folded leaves 4-9 cm long (v3: 12-28 cm discs).

## Render
- `cull.py` drops plants the current frame cannot see, once per frame (stable ids keep the plant colours fixed).
- Fog no longer counts as a light source. Reflected and scattered rays use their own length for the
  fog, so the haze is right in the water. Together: about 13 GB -> about 11 GB at 1080p with twice the plants.
- Final render (1080p, 48 spp, 20 free runners, 10 h): run 52172791238 (scene 62104c1), S4 again in 52197427946 (sky fix,
  43f51c5), the last 24 frames of slow runners in 52246298555 and 52247817112; the main run was then stopped by hand.
  130 s (SX) to 923 s (S7) per frame, peak memory 10.5 of 16 GB, no swap.
- Result: `output/cr450_v4_final.mp4` (1823 frames, 75.96 s, -23 LUFS), the Instagram copy, and a 4K upscale for YouTube
  (402 MB, artifact film-final of run 52247817112, kept 30 days). Checked: no missing, frozen or popping frames.
- finish-film with `stills` saves chosen frames of a running render to `output/v4_check`.
- Still visibly CG: the first village (clean houses, nobody about), very smooth paint in the S7 close-up, plain dark cab in S5.
