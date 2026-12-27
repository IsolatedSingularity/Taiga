# Taiga

<!-- Do not remove this comment. -->
<!-- The snow keeps every step until the wind takes it back. -->

##### A quiet winter walking simulator set across four northern landscapes. Shape the sky, walk out onto the black ice, and watch what changes when the weather turns.

![Continuous weather transition across Frozen Lake](docs/media/weather_morph.webp)

---

## Overview

*Taiga* is a small winter walking experience built in Python with ModernGL and Pygame. There are no quests, no HUD clutter, and no timers pushing you forward. You start in a cold basin under a low sun and walk wherever the ground lets you go.

At any moment you can move between four regions or let the sky shift slowly from one winter state into another. Sunlight breaks into a faint 22-degree ring over fresh powder. Rain hits the eaves of an empty timber shelter. Out on the lake, the ice carries long white cracks underneath your boots and reflects whatever is overhead.

*The snow remembers where you walked. For a little while.*

<br>

> *Some trees do not keep the snow.*

---

## Regions

Four landscapes are connected through the menu or the function keys (`F5` through `F8`, or `G` to cycle). Each has its own ground, treeline, acoustics, and sightlines.

### Boreal Taiga

Snow sits heavy on separate shelves of spruce and pine, dark needles showing underneath the white. In low sun the shadows stretch out pale blue across the clearing, and your boot prints stay pressed into the crust behind you. Walk out past the fallen logs and the glade opens toward distant peaks.

![Boreal Taiga under Low Sun](docs/media/biome_taiga.png)

### Frozen Lake

Leave the shoreline and the ground turns to black glacial ice. Deep pale fractures run underneath the surface, catching the rose light of twilight and the green glow of the night sky. A weathered timber dock extends off the bank, and an upturned wooden boat rests half-buried in the shore drift.

![Frozen Lake at Blue Hour](docs/media/biome_lake.png)

### Alpine Ridge

Above the treeline there is nothing left to break the wind. Dark crags and snow-capped boulders rise along a narrow pass surrounded by fog-filled valleys. When the sun drops below the ridge, the far peak holds the last pink band of dusk before the sky settles into blue.

![Alpine Ridge in twilight mist](docs/media/biome_alpine.png)

### Timber Outpost

A small three-walled log shelter stands in a quiet bowl ringed by pines. A hanging lantern and a stone hearth throw warm orange light onto the snow outside the threshold, while embers drift up under the rafters. Stepping under the roof softens the wind and catches the sound of rain overhead. On the back bench, an old brass radio murmurs when you get close.

![Timber Outpost under the Polar Night aurora](docs/media/biome_outpost.png)

*Stay under the eaves long enough, and the lantern forgets to hold steady.*

<br>

<p align="center"><sub>. . .</sub></p>

<br>

<p align="center"><sub>You walked out onto the ice</sub></p>

<p align="center"><sub>just to hear how far the crack would travel.</sub></p>

<br>

<p align="center"><sub>The shore did not look that far behind you</sub></p>

<p align="center"><sub>a minute ago.</sub></p>

<br>

<p align="center"><sub>. . .</sub></p>

<br>

---

## Weather

Weather never cuts from one state to the next. Picking a new condition (`1` through `6`, or `T` to cycle) starts a slow 18-second shift across sun angle, cloud cover, wind, fog, snow, rain, and night light. You can interrupt a shift halfway through and the sky moves cleanly from wherever it stopped.

*The sky knows when you are watching.*

### Low Sun & Blue Hour

Low sun keeps the air frigid and bright, bringing out a faint 22-degree ice halo, sundogs, and long shadows across dry powder. As the sun dips below the horizon into Blue hour, the far sky deepens into cobalt above a pale rose band, and low ice-fog collects around the ridge.

![Alpine Ridge shifting from Low Sun to Blue Hour](docs/media/alpine_weather.webp)

![Low Sun 22-degree halo over Alpine Ridge](docs/media/weather_low_sun.png)

### Quiet Snow & Whiteout

Quiet snow stills the air so large flakes drift slowly past dark evergreens in near silence. Whiteout turns that calm into driving spindrift and thick milky fog that erases the horizon. In the heaviest part of a storm, something tall sometimes stands out in the distance that is never there under clear skies.

![Boreal Taiga shifting from Quiet Snow to Whiteout](docs/media/blizzard_whiteout.webp)

<p align="center">
  <img src="docs/media/weather_quiet_snow.png" alt="Quiet Snow in Boreal Taiga" width="49%"/>
  <img src="docs/media/weather_whiteout.png" alt="Distant monolith in a Frozen Lake whiteout" width="49%"/>
</p>

*It was not there when the sky was clear.*

### Cold Rain

Cold rain arrives as a grey winter thaw. Slanted curtains sweep across the clearing in uneven gusts, dripping off the timber roof and leaving tiny ripples across wet snow and glacial ice.

<p align="center">
  <img src="docs/media/cold_rain.webp" alt="Cold Rain at Timber Outpost" width="49%"/>
  <img src="docs/media/lake_cold_rain.webp" alt="Cold Rain over Frozen Lake dock and ice" width="49%"/>
</p>

![Cold Rain, lantern glow, and campfire sparks at Timber Outpost](docs/media/weather_cold_rain.png)

### Polar Night

When the sun drops deep below the horizon, stars turn slowly overhead beside a cratered moon and a faint lunar halo. Ribbon curtains of green, teal, crimson, and violet drift across the sky and throw a soft sheen over the spruces and black ice below.

![Polar Night aurora billowing above Boreal Taiga](docs/media/taiga_aurora.webp)

<p align="center">
  <img src="docs/media/hero_aurora.png" alt="Polar Night aurora and lunar halo over Frozen Lake dock" width="49%"/>
  <img src="docs/media/weather_polar_night.png" alt="Polar Night spruce clearing in Boreal Taiga" width="49%"/>
</p>

<br>

<p align="center"><sub>. . .</sub></p>

<br>

<p align="center"><sub>Everything out here is white, or slate, or pine.</sub></p>

<br>

<p align="center"><sub>So why is that one still red?</sub></p>

<br>

<p align="center"><sub>Do not stare at it too long.</sub></p>

<br>

<p align="center"><sub>. . .</sub></p>

<br>

---

## The Red Tree

Farther out in every region stands a single tall spruce in shades of oxblood, garnet, and dark crimson. No snow settles on its branches. Glance at it from a distance and it will sometimes shudder, or sink straight down into the snow until you turn your back.

![The Red Tree shifting Polar Night into Dark Mode and Run](docs/media/red_tree_run.webp)

If you hold your gaze on it, the light begins to drain out of the world. Look away early and the sky comes back right away. Keep watching for a little over three seconds and darkness locks in around you, leaving only a faint pale-green glow close to where you stand. Under Polar night, the green aurora overhead turns blood-red and bruised violet, followed by a single word across the screen. Once it locks, turning away does not bring the sky back. You have to put real distance between yourself and the tree.

<p align="center">
  <img src="docs/media/red_tree_anomaly.png" alt="The lone crimson Red Tree on the Frozen Lake cove" width="49%"/>
  <img src="docs/media/red_tree_run.png" alt="Dark Mode crimson aurora and Run card" width="49%"/>
</p>

---

## Sound

GitHub READMEs do not support inline audio, though a large part of *Taiga* lives in the mix. Everything runs locally through bundled 3D spatial audio built from field recordings. Footsteps shift between dry powder, crust, wet slush, black ice, and timber planks. Wind gusts move past your ears, cold pine trunks snap with frost-cracks, and the frozen lake groans underfoot. Under the cabin roof, outside rain softens into heavy drops on wood, and deep low-end swells come in when the red tree takes hold.

---

## Notes on the Math

### Weather Blending

Each weather state is stored as a vector of atmospheric values (sun elevation, cloud cover, snow, rain, wind, fog, halo, aurora). Moving between two states over 18 seconds follows a smooth cubic curve so transitions ease in and out cleanly even if interrupted midway:

$$
\mathbf{w}(u) = (1 - f(u))\,\mathbf{w}_0 + f(u)\,\mathbf{w}_1, \qquad f(u) = 3u^2 - 2u^3, \quad u \in [0, 1]
$$

```python
def update(self, dt: float):
    if self.progress < 1.0:
        self.progress = min(1.0, self.progress + max(0.0, dt) / self.duration)
        f = self.progress * self.progress * (3.0 - 2.0 * self.progress)
        self._vec = self._origin * (1.0 - f) + _preset_vec(WEATHER_PRESETS[self.index]) * f
```

### Aurora Altitude Shells

The aurora curtains are traced through spherical shells between $H_0 = 100\text{ km}$ and $H_1 = 275\text{ km}$ above the surface. For a view ray with vertical component $d_y$ and Earth radius $R_E$, the distance to a shell at height $h$ is:

$$
s(h) = -b + \sqrt{b^2 + 2 R_E h + h^2}, \qquad b = R_E \cdot d_y
$$

### Ordered Dithering

Before reaching the window, the scene passes through a constant retro pixel grid quantized to $S = 14$ steps using a $4 \times 4$ Bayer threshold matrix $B_{x,y} \in \{0, \ldots, 15\}$:

$$
c_{\text{out}}(x, y) = \frac{1}{S}\left\lfloor S \cdot c(x, y) + \frac{1}{2} + t_{x,y} \right\rfloor, \qquad t_{x,y} = \frac{B_{x \bmod 4, y \bmod 4} + 0.5}{16} - \frac{1}{2}
$$

```glsl
ivec2 cell = ivec2(pixel) & 3;
float threshold = (float(bayer[cell.y * 4 + cell.x]) + .5) / 16. - .5;
col = clamp(floor(col * steps + .5 + threshold) / steps, 0., 1.);
```

---

## Controls

```text
WASD / Mouse      Walk and look around
Shift / C         Run / slow pace
Space / Q         Jump / auto-walk
Tab / Esc / Ctrl  Open, close, or collapse the corner selector
1 - 6 / T         Select or cycle weather conditions
F5 - F8 / G       Switch or cycle winter regions
H                 Toggle optional roaming monsters (off by default)
M / P / B         Mute audio / distant piano / camera sway
F2 / F3           Retro pixel grid / render scale
F11 / F12         Fullscreen / save clean screenshot
```

---

## Quick Start

```powershell
# 1. Create a virtual environment and install dependencies
python -m venv work\venv
.\work\venv\Scripts\python.exe -m pip install -r source\requirements-build.txt

# 2. Run from source
.\work\venv\Scripts\python.exe source\snow.py --windowed

# 3. Optional: build standalone Windows executable
powershell -NoProfile -ExecutionPolicy Bypass -File source\build.ps1 -Python .\work\venv\Scripts\python.exe
```

> **Note:** Prebuilt `Snow.exe` binaries exceed GitHub's 100 MiB file limit and are excluded from the repository. Everything runs offline from source or builds locally in one command.

---

## Optional Entities & Credits

An optional **Monsters** layer (third-party PSX figures rigged with roaming and cover-peeking behavior) is included behind a toggle in the `Tab` menu and the `H` key. It is **off by default** so the winter landscapes, weather, and red tree stand on their own.

Built locally with [ModernGL](https://github.com/moderngl/moderngl), [Pygame](https://www.pygame.org/), [NumPy](https://numpy.org/), and [OpenAL Soft](https://openal-soft.org/) ([LGPL-2.0+](source/licenses/OpenAL-Soft-LGPL.txt)). Field recording, sky, material, and music attributions are listed in [Audio credits.txt](Audio%20credits.txt), [Sky credits.txt](Sky%20credits.txt), [Material credits.txt](Material%20credits.txt), and [Music credits.txt](Music%20credits.txt).

---

*Author: Jeffrey Morais*

---

<br>
<br>
<br>

<p align="center">
  <img src="docs/media/closing_creatures.webp" alt="Something standing out in the dark rain" width="760"/>
</p>

<br>

<p align="center"><sub><i>?</i></sub></p>

<br>

<p align="center"><sub>The wind has dropped.</sub></p>

<p align="center"><sub>Your footprints are already filling in.</sub></p>

<br>

<p align="center"><sub>. . .</sub></p>

<br>

<p align="center"><sub>They were already out here</sub></p>

<p align="center"><sub>before the rain started.</sub></p>

<br>

<p align="center"><sub><i>Taiga</i></sub></p>

<br>
<br>

<!-- You stood still for three point four seconds. -->
<!-- Do not look back toward the treeline. -->
