# The looter-shooter

A looter-shooter for cabinet 3 of [Larson's Arcade](https://github.com/Larleeloo/Larsons-Multiplayer-Game),
in haunted graveyards and tombs. Here are four target pictures, the style guide
and size limits every model follows, and the scripts that build it all for the
game. Since version 0.20.0 of the arcade one slice of it is finished: a tomb, a
graveyard, the zombie and the ghost, with the doors, the shrine and the boxes of
ammo between them. Since 0.21.0 so is all the loot: seven types of gun out of 86
parts, eight powerups, five grenades and the shop. And since 0.22.0 so are the
rooms: seven kinds of places, which the game puts together anew each time out of
the 461 pieces made here. The rest of the monsters are still to come.

| | |
|---|---|
| ![A vaulted tomb with candles, moonlight through a hole in the roof, a hovering gun and a mummy](pictures/tomb.jpg) | ![A graveyard at night: a muddy path, zombies, a ghost, a lit chapel under the moon](pictures/graveyard.jpg) |
| **A tomb**, an indoor room | **A graveyard**, an outdoor room with the next ones on the hills |
| ![A mummy with green eyes reaching for the player](pictures/monster.jpg) | ![A shotgun in the player's hands, with health, ammo, items and the numbers of a gun on the ground](pictures/gun_in_hand_screen.jpg) |
| **A monster up close** | **A gun in hand**, with everything the screen shows ([without it](pictures/gun_in_hand.jpg)) |

These four are Blender renders, not the game: they were made first, to know what
to aim for. They are held to what the arcade's own engine can draw: soft light
that bounces twice (worked out once for each room), lamps with shadows, fog that
takes the light of the lamps, bloom, and the exposure and colour curve the arcade
already uses. This is the game itself, as it is played:

| | |
|---|---|
| ![The tomb in the game: vaulted halls in firelight round a grave in the moonlight, a ghost before it, zombies coming between the pillars, a glowing pistol in the player's hand](pictures/tomb_in_game.jpg) | ![The graveyard in the game: a zombie at arm's length, more on the wet path, statues that hold candles, a chapel with lit windows under the moon, a shotgun in the player's hands](pictures/graveyard_in_game.jpg) |
| **The tomb** | **The graveyard** |
| ![The zombie beside a stone grave: thin and leathery, amber eyes, ribs showing in its side, moonlight on its shoulders and candlelight from below](pictures/zombie_in_game.jpg) | ![The ghost before the same grave: a skeleton in a torn, glowing shroud, a cold light in its chest](pictures/ghost_in_game.jpg) |
| **The zombie** | **The ghost** |

And these are six of the rooms the game puts together by itself, out of the
pieces made here (see [Rooms out of pieces](#rooms-out-of-pieces)):

![Six rooms: a crypt, its long nave in torchlight with moonlight falling through the broken vault; a catacomb, a tunnel between a wall of stacked bones and shelves for the dead; a chapel's aisle with stained glass and a black and white marble floor; a flooded tomb, a boat in the dark water before brick arches; a ruined abbey beside a moonlit path; and a swamp in fog, a hut on stilts behind a tree on its roots](pictures/rooms_in_game.jpg)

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

Counted in triangles from close by; farther away the game swaps in simpler
versions, which it works out by itself. `kit.LIMITS` holds the same numbers, and
`graves.py` prints each of its pieces against them.

| Model | Most triangles | Largest so far |
|---|---:|---:|
| Wall or vault, 4 m of it | 3,000 | 2,192 |
| Column | 3,500 | 3,008 |
| Small prop, such as a skull, an urn or a powerup | 1,500 | 1,480 |
| Larger prop, such as a headstone or a brazier | 3,000 | 2,946 |
| Showpiece, such as the sarcophagus, the shrine or the shop | 8,000 | 7,980 |
| Tree | 24,000 | 22,610 |
| Monster | 25,000 | 24,970 |
| Boss | 60,000 | none yet |
| Gun in your hands, of the heaviest parts | 20,000 | 19,990 |
| Gun on the ground, or in someone else's hands | 4,000 | the same guns, in the game's simpler versions |
| Your arms | 17,000 | 16,770 |
| Another player | 25,000 | 19,858 |
| Building far away | 1,000 | 692 |

* The mummy of the pictures is a detailed original of 114,324. The zombie and the
  ghost are made for the game from the start: sculpted finely, then cut down to
  what the game draws, with the fine detail measured off the sculpture into their
  textures. The other monsters will be made the same way.
* **On screen at once:** about 500,000 triangles indoors and 1,200,000
  outdoors, of the 1.5 million each of the two rooms has. Grass is not among
  them: the rooms only say how thick it grows, and the game sows it.
* **Texture detail:** 512 pixels for each metre of wall or prop and 256 for
  each metre of ground. Monsters, guns and showpieces each get pictures 2,048
  pixels wide.

These are estimates for 60 frames a second on a graphics card like the GTX
1060. The looter-shooter's speed test in the arcade measures them; they stand
until it has run on such a card.

## Running it

The scripts need Blender 5.2 as a Python module, with a few packages beside it:

```
python -m venv blender
blender/bin/pip install bpy==5.2.5 numpy scipy Pillow OpenEXR
cd looter_shooter
../blender/bin/python surfaces.py                      # the textures: about three minutes, 297 MB, not kept in git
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
../blender/bin/python to_game.py tomb work/rooms          # tomb.shapes, tomb.json and the pictures on its cards, for rooms/; tomb.ground
../blender/bin/python to_game.py graveyard work/rooms
../blender/bin/python to_game.py guns work/things         # the parts of all seven types, for things/; with a type's name after it, only that one
../blender/bin/python to_game.py items work/things        # and shop, box, shrine, signs, ledger, leaf, wing
../blender/bin/python to_game.py surfaces work/surfaces   # each texture as colour, bumps and roughness
../blender/bin/python risen.py work/risen                 # the zombie: risen.glb, for monsters/; ten minutes (draft: half that)
../blender/bin/python wraith.py work/wraith               # the ghost: wraith.glb
```

The two `.ground` files (what one walks on, runs into and shoots at) go to the
game's `src/main/resources/shooter/`, the rest to `assets/shooter/`. Then
`./gradlew roomLight` in the game's repository works out how light spreads
through each room and keeps it beside the room.

The pieces that all other rooms are put together from:

```
../blender/bin/python to_game.py pieces work/kit           # every family, about a minute; with names after it, only those: pieces work/kit crypt things
../blender/bin/python to_game.py glazing work/surfaces     # the stained glass of the chapels' windows
```

A family is `<name>.shapes` and `<name>.json` (what it looks like, for the game's
`assets/shooter/kit/`) and `<name>.ground` (what it is to walk on and run into, for
`src/main/resources/shooter/kit/`). After that `./gradlew roomLight -Proom=<name>`
works out how open each corner of its pieces lies; the game does not take a
family that has changed since.

## Rooms out of pieces

`masonry.py` holds what all the pieces share. Indoors everything stands on lines
4.2 m apart: a wall, a pier, an arch or a vault always fits the one beside it, and
one style can take another's place name for name. A style is 51 pieces: columns
and piers for every way walls can meet, vaults over one, two and four squares,
arches, plain walls and walls with niches, tombs and windows, doors, the gate, and
floors, each with some that are broken. The flooded tombs have five more, for
where the floor ends and the water begins. Outdoors there is no grid: a piece is
as wide as it is, and the game's planner leaves room for it.

A piece is a function that fills a `Made`: `a["stone"]` is the model in that
material, `a.hull` the plain shapes one walks on and runs into, and `a.flames`,
`a.candles`, `a.moon` and `a.lamps` say where light comes from. No piece has a
gap one could see the sky through, and none has a hollow a player could stand in
and not get out of: the game's tests and tools look for both.

## The files

| File | What it makes |
|---|---|
| `kit.py` | what everything is put together from: blocks, turned and carved shapes, arches, materials, lamps, the night sky, fog, and the finish the game gives a frame |
| `surfaces.py` | twenty-five textures that repeat without a seam: stone, brick, plaster, floor, mud, iron, wood, bone, linen and so on, made from arithmetic, so there is no licence to keep track of |
| `graves.py` | the pieces of tombs and graveyards: columns, vaults, burial niches, sarcophagus, coffins, skulls, headstones, crosses, railings, trees |
| `gunsmith.py` | what guns are made with: barrels, rings, windows with light behind them, tubes of light, grips, beasts and skulls |
| `guns_small.py`, `guns_long.py`, `guns_heavy.py` | the parts of the seven types: two or three frames, barrels, stocks, magazines and sights each, and what moves on them |
| `guns.py` | puts a gun together from its parts, says where hands hold it, and hangs one where it was dropped; `guns.py out.jpg SMG` lays out a type |
| `items.py` | the eight powerups and the five grenades |
| `shop.py` | the cabinet in the gatehouse that sells guns and ammo |
| `bodies.py` | the arcade's v2 characters posed by numbers, and hands that close round whatever they hold |
| `monsters.py` | the mummy, the zombies and the ghost |
| `screen.py` | the screen layout: health, shield, ammo, guns, items, the party, what a found gun is like |
| `tomb.py`, `graveyard.py`, `monster.py`, `gun_in_hand.py` | the four pictures |
| `tomb_hall.py`, `churchyard.py` | the tomb and the graveyard that are the same every time, built whole |
| `masonry.py` | what the pieces of all other rooms share: the grid, the materials, where lamps go, how a piece is kept |
| `kit_crypt.py`, `kit_catacomb.py`, `kit_chapel.py`, `kit_cistern.py` | the four styles with a roof: a crypt of cut stone, tunnels hewn into the rock with their shelves of bones, a plastered chapel with a timber ceiling and stained glass, and brick vaults that stand in water |
| `kit_yard.py`, `kit_ruins.py`, `kit_swamp.py` | graveyards, ruined abbeys, castles and temples, and swamps: walls, gates, tombs, headstones, trees, towers, planks and huts |
| `kit_gate.py` | the castle yard a run begins in, with the way over its walls |
| `kit_things.py` | what stands about in all of them: coffins, urns, benches, candles, rubble, tools, boats |
| `hull.py` | the plain shapes of a room that the rules know of: what one stands on, runs into and shoots at |
| `relics.py` | what stands about for the players: a box of ammo, the shrine, the signs over the doors |
| `flesh.py` | what monsters are sculpted with: shapes as distances on a grid, cut into triangles, thinned, their finest detail painted into textures |
| `drape.py` | clothes and shrouds: cut to shape, torn, and let fall on a body as cloth |
| `risen.py`, `wraith.py` | the zombie and the ghost of the game |
| `moves.py`, `motion/` | how they move: recordings of people, put onto the monsters' bones and bent into what a dead man makes of them |
| `glb.py` | writes a character, its bones, pictures and movements as the game reads them, and sees to it that every corner faces some way |
| `to_game.py` | the rooms, the things that stand in them, the guns and the textures as the game reads them: shapes packed small, and beside them the lamps, flames, fog and sky, what each surface is made of, how thick the grass grows |

The recordings in `motion/` are a few seconds each of the Carnegie Mellon
University Motion Capture Database (mocap.cs.cmu.edu), which is free to use; it
was created with funding from NSF EIA-0196217. They were read from DeepMind's fit
of them to one body (dm_control, Apache 2.0); `motion/pick.py` says which ones and
how.

The rules and the numbers behind them (guns, monsters, loot, rooms) are tuned in
a simulation in the game's repository:
[`tools/shooter/Balance.java`](https://github.com/Larleeloo/Larsons-Multiplayer-Game/blob/main/tools/shooter/Balance.java).
