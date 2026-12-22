# The looter-shooter

A looter-shooter for cabinet 3 of [Larson's Arcade](https://github.com/Larleeloo/Larsons-Multiplayer-Game),
in haunted graveyards and tombs. Here are four target pictures, the style guide
and size limits every later model follows, the scripts that build it all, and
the one that turns rooms and monsters into the game's own files. The tomb and
the graveyard are in the arcade since version 0.17.0, as test rooms to walk
round; the game itself is still being made.

| | |
|---|---|
| ![A vaulted tomb with candles, moonlight through a hole in the roof, a hovering gun and a mummy](pictures/tomb.jpg) | ![A graveyard at night: a muddy path, zombies, a ghost, a lit chapel under the moon](pictures/graveyard.jpg) |
| **A tomb**, an indoor room | **A graveyard**, an outdoor room with the next ones on the hills |
| ![A mummy with green eyes reaching for the player](pictures/monster.jpg) | ![A shotgun in the player's hands, with health, ammo, items and the numbers of a gun on the ground](pictures/gun_in_hand_screen.jpg) |
| **A monster up close** | **A gun in hand**, with everything the screen shows ([without it](pictures/gun_in_hand.jpg)) |

The pictures are Blender renders, not the game. They are held to what the
arcade's own engine can draw: soft light that bounces twice (worked out once
for each room), lamps with shadows, fog that takes the light of the lamps,
bloom, and the exposure and colour curve the arcade already uses. This is the
game itself at High, from the same two places (mummies stand in for the
zombies there until those are ready):

| | |
|---|---|
| ![The tomb in the game: nearly the same picture, the flames more orange](pictures/tomb_in_game.jpg) | ![The graveyard in the game: nearly the same picture, with mummies on the path](pictures/graveyard_in_game.jpg) |

## Style guide

Every room and model follows these, so pieces made months apart still belong
together.

* **Light.** Each room has one cold light, the moon or a gap in the roof, and
  warm fires you can see burning. Fog takes on the light of the lamp next to
  it. Dark corners keep some blue, so nothing is ever plain black.
* **Colour.** Rooms are gray, brown and dark green. Strong colour is kept for
  what matters in a fight: eyes, guns, loot, fire and ice.
* **Stone and wood.** Big, simple shapes with worn and chipped edges, moss on
  top, damp and dirt near the ground. No two blocks have the same shade.
* **Monsters.** You can tell each kind by its outline from 30 m away. Eyes glow
  in one colour for each family: green for mummies, amber for zombies, pale
  blue for ghosts. What glows is the weak spot.
* **No gore.** Monsters fall apart into dust, rags, bone and light.
* **Guns.** A tomb-maker's machines in black iron, brass and walnut, with glass
  tubes full of light in the gun's own colour. Each of the seven types has its
  own outline.
* **Found guns.** They hover at waist height, turn slowly, and light the floor
  under them.
* **Players.** The arcade's own characters in their own clothes. In your own
  hands you see your own sleeves.
* **Far away.** Outdoor rooms go on past their walls to hills, trees, lit
  windows and the next graveyard.

## Size limits

Counted in triangles from close by; further away the game swaps in simpler
versions. `kit.LIMITS` holds the same numbers, and `graves.py` prints each of
its pieces against them.

| Model | Most triangles | Largest so far |
|---|---:|---:|
| Wall or vault, 4 m of it | 3,000 | 2,192 |
| Column | 3,500 | 3,008 |
| Small prop, such as a skull or an urn | 1,500 | 1,400 |
| Larger prop, such as a headstone or a brazier | 3,000 | 2,946 |
| Showpiece, such as the sarcophagus | 8,000 | 6,874 |
| Tree | 24,000 | 22,610 |
| Monster | 25,000 | 114,324 |
| Boss | 60,000 | none yet |
| Gun in your hands | 20,000 | 18,966 |
| Gun on the ground, or in someone else's hands | 4,000 | 18,966 |
| Your arms | 17,000 | 16,770 |
| Another player | 25,000 | 19,858 |
| Building far away | 1,000 | 692 |

* The mummy is a detailed original. The game will get a copy of it at 25,000,
  with the fine detail kept in its texture, and later monsters are made the
  same way. In the test rooms it still stands at 73,000, which the game thins
  out with distance. Guns on the ground get simpler copies too.
* **On screen at once:** about 500,000 triangles indoors and 1,200,000
  outdoors. The graveyard picture has 1.63 million, so in the game its grass
  thins out with distance.
* **Texture detail:** 512 pixels for each metre of wall or prop and 256 for
  each metre of ground. Monsters, guns and showpieces each get pictures 2,048
  pixels wide.

These are estimates for 60 frames a second on a graphics card like the GTX
1060. The speed test beside the arcade's test rooms (Settings, Display)
measures them; they stand until it has run on such a card.

## Running it

The scripts need Blender 5.2 as a Python module, with a few packages beside it:

```
python -m venv blender
blender/bin/pip install bpy==5.2.5 numpy scipy Pillow OpenEXR
cd looter_shooter
../blender/bin/python surfaces.py                      # the textures: about two minutes, 217 MB, not kept in git
../blender/bin/python graveyard.py                     # 1920 x 1080: fifteen minutes on four cores, the others up to forty
export LOOTER_BEYOND=$PWD/work/graveyard.jpg           # what shows through the tomb's far door
../blender/bin/python tomb.py
../blender/bin/python monster.py
../blender/bin/python gun_in_hand.py                   # with and without the screen's own figures
```

Each picture script takes `[out.jpg] [width] [samples]`, so
`tomb.py work/try.jpg 960 24` is a quick look. They write to `work/`, which git
skips; the finished pictures are copied to `pictures/` by hand.
`graveyard.py work/graveyard.jpg finish` redoes only the fog and the exposure.
`screen.py` needs the Inter font.

For the game (its `assets/shooter/`):

```
../blender/bin/python to_game.py tomb work/game           # tomb.shapes, tomb.json and the pictures on its cards, for rooms/
../blender/bin/python to_game.py graveyard work/game
../blender/bin/python to_game.py mummy work/things        # and shotgun, ghost, for things/
../blender/bin/python to_game.py surfaces work/surfaces   # each texture as colour, bumps and roughness
```

and then `./gradlew roomLight` in the game's repository, which works out how
light spreads through each room and keeps it beside the room.

## The files

| File | What it makes |
|---|---|
| `kit.py` | what everything is put together from: blocks, turned and carved shapes, arches, materials, lamps, the night sky, fog, and the finish the game gives a frame |
| `surfaces.py` | eighteen textures that repeat without a seam: stone, floor, mud, iron, wood, bone, linen and so on, made from arithmetic, so there is no licence to keep track of |
| `graves.py` | the pieces of tombs and graveyards: columns, vaults, burial niches, sarcophagus, coffins, skulls, headstones, crosses, railings, trees |
| `guns.py` | the shotgun, and a gun hovering where it was dropped |
| `bodies.py` | the arcade's v2 characters posed by numbers, and hands that close round whatever they hold |
| `monsters.py` | the mummy, the zombies and the ghost |
| `screen.py` | the screen layout: health, shield, ammo, guns, items, the party, what a found gun is like |
| `tomb.py`, `graveyard.py`, `monster.py`, `gun_in_hand.py` | the four pictures |
| `to_game.py` | the rooms, the things that stand in them and the textures as the game reads them: shapes packed small, and beside them the lamps, flames, fog and sky, what each surface is made of, where one can walk |

The rules and the numbers behind them (guns, monsters, loot, rooms) are tuned in
a simulation in the game's repository:
[`tools/shooter/Balance.java`](https://github.com/Larleeloo/Larsons-Multiplayer-Game/blob/main/tools/shooter/Balance.java).
