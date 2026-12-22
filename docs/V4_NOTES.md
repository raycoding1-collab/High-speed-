# v4: what changed and why

Goal: a viewer pausing on any frame should believe it was filmed. Story, shot order and length are the same as v3
(1720 frames, 71.7 s, 24 fps). Everything is still built by code (`python -m film.build`); all textures are CC0 (Poly Haven).

## Train
- `nose.py`, `skin.py`, `fittings.py`, `cab.py`, `train.py`: the CR450AF end car is rebuilt from photo measurements
  (photo cameras solved together, creases triangulated, livery stored as distance fields so edges stay sharp at any
  zoom). Real lamp units, wiper, door gaps, glass with an interior behind it.

## Landscape
- `karst.py`: limestone peaks with sheer walls, ledges, talus and tree cover (integrated from a cliff field).
- `land.py`: farmland as geometry. Irregular plots cut from a warped plane, each on its own level with a raised bank;
  gaps become dirt tracks and ditches; beds, stubble, cane, orchards are instances near the cameras.
- `flora.py`: plants grown from branch skeletons with modelled leaves (no alpha cards), three to four variants each,
  a light version for the distance.
- `valley.py`: puts it together (hamlets, gardens, tree lines, river bamboo, hill wood, cutting and portal planting).

## Shots
- S1: side light instead of back light, so the cliffs and the train catch the sun.
- S4: new camera. Helicopter ahead of the train looking back, 330 to 165 mm: the full-nose shot the film did not have.
- S8: new camera. 800 mm from 380 m, locked on the nose. The noise barrier was moved out of S4 and S8.
- S5: camera hood (no window reflections), a little light in the cab.
- S9/SX: wing walls and backfill close the hole beside the tunnel mouth; planted slopes; no brown dust.
- Leaves in the slipstream are folded leaves 4-9 cm long (v3: 12-28 cm discs).

## Render
- `cull.py` drops plants the current frame cannot see, once per frame (stable ids keep the plant colours fixed).
- Fog no longer counts as a light source. Together: about 13 GB -> about 11 GB at 1080p with twice the plants.
