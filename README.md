# Taiga

<!-- Artistic showcase document: preserve its prose cadence, visual gallery rhythm, and closing passage. -->
<!-- The snow keeps every step until the wind erases it. -->

##### A native Windows OpenGL 3.3 winter walking experience & slow-burn atmospheric study. Traverse four northern landscapes, morph seamlessly across six polar skies, and listen to the cold settle.

![Polar Night Aurora over the Frozen Lake](docs/media/hero_aurora.png)

---

## Overview

*Taiga* is a **native winter atmosphere simulator** built from the ground up in Python with ModernGL, Pygame, NumPy, and a bundled OpenAL Soft 3D spatial audio engine. Rather than relying on a heavyweight commercial engine, every tree, snowdrift, ice fracture, rain curtain, aurora veil, and directional shadow is driven by custom GLSL 330 shaders and shared CPU/GPU terrain math, locked to a crisp **2×2 integer pixel grid** with constant **4×4 ordered Bayer dithering**.

![Minimalist Smoked-Obsidian Glass HUD](docs/media/hud_interface.png)

There are no objectives, no quest markers, and no scripted cutscenes. You arrive at the edge of a quiet winter basin under a low polar sun, with only a collapsed smoked-obsidian corner pill waiting at the margin of the screen. Press `Tab` to open the translucent glass selector, shift between four distinct northern regions, or initiate an 18-second continuous atmospheric transformation from golden sub-zero glare to cobalt twilight, freezing rain, blinding whiteout, or an aurora-lit polar night.

*The snow remembers where you walked—until the wind decides otherwise.*

**Goal:** Capture the physical stillness, optical phenomena, and quiet acoustic unease of deep northern winter—where sunlight breaks into 22° ice halos, glacial lakes groan beneath black ice, timber eaves shelter against slanted rain, and a single tree in the distance refuses to hold snow.

<br>

> *Some trees do not keep the snow.*

---

<br>

<p align="center"><sub>. . .</sub></p>

<br>

<p align="center"><sub>You walked out onto the ice</sub></p>

<p align="center"><sub>just to hear how far the crack would travel.</sub></p>

<br>

<p align="center"><sub>The shoreline did not seem that far behind you</sub></p>

<p align="center"><sub>a minute ago.</sub></p>

<br>

<p align="center"><sub>. . .</sub></p>

<br>

---

## Four Northern Regions

Press `F5`–`F8` (or `G` to cycle) to step directly between four deterministic winter landscapes, each governed by shared CPU/GPU heightfields, procedural instanced scenery, and surface-aware acoustics.

| Key | Region | Landscape & Acoustics |
|-----|--------|-----------------------|
| **`F5`** | **Boreal Taiga** | Dense snow-laden spruce & pine groves, fallen logs, sunlit glades, sap frost-cracks, and bough snow-sloughs |
| **`F6`** | **Frozen Lake** | 215 m black glacial ice sheet with internal depth cracks, weathered timber dock, upturned rowboat, and thermal ice booms |
| **`F7`** | **Alpine Ridge** | High wind-scoured mountain spine, volcanic-dark crags, erratics, katabatic gusts, and valley ice-fog |
| **`F8`** | **Timber Outpost** | Walkable sheltered log cabin with warm amber lantern, glowing campfire embers, roof rain acoustics, and brass field radio |

### Boreal Taiga

A wide rolling basin of snow-heavy spruce crowns, tall pines, pale birch snags, and fallen timber encircling an open clearing. Under a low sun, long blue shadows stretch across untouched drifts while fresh boot prints press into the snow behind you—and occasionally, unexplained prints appear farther ahead, angling quietly back into the trees.

![Boreal Taiga under Low Sun with footprint trail and 22-degree solar halo](docs/media/biome_taiga.png)

### Frozen Lake

Stepping off the snowy shoreline onto black glacial ice changes the ground beneath your boots and the physics of the air around you. Mirror-smooth ice reflects the twilight rose arch and overhead aurora across branching internal fractures, while a weathered wooden dock and an upturned Nordic rowboat anchor the cove against a 360° ring of distant alpine peaks.

![Frozen Lake at Blue Hour with dock and black glacial ice reflections](docs/media/biome_lake.png)

### Alpine Ridge

Above the treeline, shelter disappears. Wind-scoured granite crags and snow-draped erratics rise along a narrow high-altitude spine surrounded by deep fog-filled valleys. Gusts sweep openly across the pass, and during twilight the far ridge catches the last pale rose of the Belt of Venus.

![Alpine Ridge crags and valley ice-fog under cobalt twilight](docs/media/biome_alpine.png)

### Timber Outpost

A small, three-walled log shelter set in a forest bowl with an open front facing the pines. Inside, a hanging amber lantern and a low stone campfire hearth push warm orange light out across the threshold, casting rising embers into the cold air while the timber roof physically shields you from wind, spindrift, and driving rain. On the back bench sits an old brass field radio that murmurs faintly when you step close.

![Timber Outpost glowing with warm amber lantern and campfire embers under Polar Night aurora](docs/media/biome_outpost.png)

*Stay inside long enough, and the lantern forgets to hold steady.*

---

## Six Continuous Atmospheres

![Continuous Atmosphere Morph — Low Sun to Blue Hour to Polar Night](docs/media/weather_morph.webp)

*The sky never cuts. It remembers where it came from.*

Weather in *Taiga* never snaps between presets. Selecting any condition (`1`–`6`, or `T` to cycle) initiates an **18-second continuous cubic-Hermite morph** across 14 coupled physical parameters—sun elevation, azimuth, overcast density, snowfall, wind intensity, spindrift, rain, valley ice-fog, 22° halo optics, aurora strength, whiteout haze, snow temperature, and crystal size—and can be smoothly interrupted mid-transition without ever popping.

| Key | Condition | Sun Elev. | Visual & Acoustic Signature |
|-----|-----------|-----------|-----------------------------|
| **`1`** | **Low sun** | `+6.5°` | Crisp sub-zero powder, 22° circular solar halo, iridescent sundogs, sun pillar & squeaky cold snow |
| **`2`** | **Blue hour** | `-3.6°` | Deep cobalt twilight, indigo Earth's Shadow, rose-pink Belt of Venus arch & dense valley ice-fog |
| **`3`** | **Quiet snow** | `+13.0°` | Cryogenically hushed overcast sky with large, slow-drifting dendritic snow crystals |
| **`4`** | **Whiteout** | `+11.0°` | Blinding daytime blizzard, howling wind-driven spindrift curtains & emerging distant anomalies |
| **`5`** | **Cold rain** | `+7.5°` | Grey winter thaw, 4-layer sweeping rain sheets, wind-slanted rain needles, eave drips & puddle ripples |
| **`6`** | **Polar night** | `-18.0°` | Rotating starfield, cratered moon with 22° lunar halo, crisp moon shadows & 3D volumetric aurora |

### Low Sun & Ice-Crystal Optics

At `6.5°` above the horizon, suspended hexagonal ice plates and columns in frigid air bend direct sunlight into a delicate **22° halo**, flanking **parhelia (sundogs)** tinted warm-amber on the inner edge and cool-blue outside, and a soft vertical **sun pillar**. Drifting cloud layers cast synchronized moving shadows across the snowfield below.

![Low Sun over Alpine Ridge showing 22-degree solar halo and drifting clouds](docs/media/weather_low_sun.png)

### Quiet Snow & Whiteout

![Transition from Quiet Snow to Whiteout Blizzard in Boreal Taiga](docs/media/blizzard_whiteout.webp)

Quiet Snow stills the wind and enlarges each falling crystal so delicate dendritic flakes drift slowly past dark evergreen boughs in near-total silence. Whiteout tears that stillness apart—raising wind-driven surface spindrift, collapsing visibility into milky storm curtains, and occasionally revealing something monumental that stays completely invisible under clear skies.

![Quiet Snow drifting softly through Boreal Taiga spruces](docs/media/weather_quiet_snow.png)

*It was not there when the sky was clear.*

![Towering brutalist monolith emerging faintly through a Frozen Lake whiteout](docs/media/weather_whiteout.png)

### Cold Rain & Winter Thaw

![Cold Rain sweeping across the warm Timber Outpost shelter](docs/media/cold_rain.webp)

Cold Rain shifts the winter world into a heavy grey thaw. Four concentric wind-sheared rain-sheet cylinders sweep across the terrain in uneven squall pockets, layered with individual wind-slanted rain needles, dripping Timber Outpost eave streams, and slope-aligned puddle and ice ripples—rendered before the retro presentation pass so every drop shares the exact 2×2 pixel grid and Bayer dithering.

![Cold Rain curtains, slanted streaks, campfire sparks, and ground splashes at Timber Outpost](docs/media/weather_cold_rain.png)

### Polar Night & Aurora Borealis

When the sun drops `18°` beneath the horizon, a rotating starfield opens overhead alongside a cratered moon ringed by a faint 22° lunar halo. Four continuous folded geomagnetic silk curtains ripple across the upper atmosphere from emerald-green (`557.7 nm` atomic oxygen) through teal, crimson-rose (`630 nm`), and upper violet, casting subtle green-violet sky bounce onto fresh snow and mirror-black lake ice.

![Polar Night aurora borealis and 22-degree lunar halo above Boreal Taiga](docs/media/weather_polar_night.png)

---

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

![The Red Tree — Polar Night Aurora shifting into Crimson Dark Mode and Run](docs/media/red_tree_run.webp)

Hidden farther out in every region—half-obscured in spruce groves, tucked onto a distant lake cove, perched behind an alpine shoulder, or standing deep behind the cabin—waits a single, 11.6-meter spruce colored in layered oxblood, garnet, and blood-crimson needles. No snow settles on its boughs. Occasionally, if you glance at it from mid-distance, it shudders violently—or sinks silently straight into the snow, only to stand upright again the moment you turn your back.

![The lone crimson Red Tree standing snowless on the Frozen Lake cove under Polar Night aurora](docs/media/red_tree_anomaly.png)

Looking directly at it initiates a **two-stage stare anomaly**:

1. **Creeping Dread (`0.35 s – 3.4 s`):** Ambient daylight and moonlight drain away, fog closes tightly around you, and deep sub-bass begins to swell. Look away before lock-in, and the sky immediately restores itself as if nothing happened.
2. **Obsidian Lock-In (`≥ 3.4 s`):** The world plunges into pitch darkness illuminated only by a ghostly pale-green aura radiating around your body. Under **Polar Night**, the emerald aurora overhead twists into a bruised obsidian-violet dome streaked with ember-scarlet, blood-crimson, and wine-plum curtains—followed by a deep sub-bass drop and a stark fullscreen **"Run"** card. Once locked, darkness persists even when you turn away, lifting only after you put more than 180 meters between yourself and the tree.

![Dark Mode crimson aurora, pale-green player aura, and stark Run wordmark](docs/media/red_tree_run.png)

---

## Spatial Soundscape

*(GitHub READMEs strip inline `<audio>` players, so the soundscape can only be experienced locally—but half of Taiga's atmosphere lives in the mix.)*

Every acoustic layer runs locally through bundled **OpenAL Soft 1.25.2** (clean 3D stereo / HRTF spatialization with zero network calls), built around real field recordings and cinematic low-end weight:

- **Directional Weather & Shelter Acoustics:** Upwind/downwind air beds, snowstorm powder hiss, sweeping 3D wind-gust fronts, howling whiteout storm beds, whistling cabin window drafts, and physically modeled shelter attenuation when stepping beneath the Timber Outpost roof.
- **Material-Accurate Foley:** 24 dry/soft/dense snow crust footsteps with sub-zero squeak layers, hollow glacial ice footsteps, weathered timber deck steps, 3D water droplets anchored to roof eaves and nearby pine crowns, tree-trunk sap frost-cracks, snow sloughs, and subterranean Frozen Lake thermal booms.
- **Dynamic Mix Carving:** Vocal-safe sidechain ducking automatically carves headroom in the wind, rain, and sub-bass beds whenever footsteps, hearth crackles, field radio murmurs, or Red Tree dread cues land—preserving deep `26–85 Hz` weight with zero clipping.

---

## The Mathematics of Winter

### Shared CPU/GPU Procedural Terrain

Every biome's macro-elevation $h_b(x, z)$ is mirrored identically between NumPy (`source/biomes.py`) and GLSL (`source/shaders/biome_terrain.glsl`), keeping CPU collision, shelter probes, footprint stamping, and GPU clipmap vertex displacement aligned within `< 0.08 m` across all four worlds. Each basin is encircled by a smooth radial mountain ring:

$$
M(x, z) = \operatorname{smoothstep}(r_{\text{in}}, r_{\text{out}}, r) \cdot H_{\text{peak}} \cdot \left(0.32\,R_{\text{ang}}(\theta) + 0.48\,N_{\text{fBm}}(x, z)\right)^{1.45}
$$

where $r = \sqrt{x^2 + z^2}$ and $\theta = \operatorname{atan2}(z, x)$. On **Frozen Lake**, shoreline elevation blends smoothly across an undulating radial contour $r_{\text{shore}}(\theta)$ down to a flat glacial ice sheet at $y_{\text{ice}} = -1.6\text{ m}$.

### Continuous 18-Second Atmosphere Morphing

Each weather preset is represented as a 14-component physical state vector $\mathbf{w}_i \in \mathbb{R}^{14}$. Transitioning from current state $\mathbf{w}_{\text{orig}}$ to target preset $\mathbf{w}_{\text{tgt}}$ over duration $T = 18\text{ s}$ uses cubic Hermite easing so interrupted transitions always remain $C^1$-continuous:

$$
\mathbf{w}(u) = (1 - f(u))\,\mathbf{w}_{\text{orig}} + f(u)\,\mathbf{w}_{\text{tgt}}, \qquad f(u) = 3u^2 - 2u^3, \quad u \in [0, 1]
$$

```python
def update(self, dt: float):
    if self.progress < 1.0:
        self.progress = min(1.0, self.progress + max(0.0, dt) / self.duration)
        f = self.progress * self.progress * (3.0 - 2.0 * self.progress)
        target = _preset_vec(WEATHER_PRESETS[self.index])
        self._vec = self._origin * (1.0 - f) + target * f
```

### Analytical 3D Geomagnetic Aurora Integration

Instead of jittered raymarching—which introduces diagonal stripe artifacts and horizontal slice banding—*Taiga* integrates four folded geomagnetic silk ribbons across spherical-Earth atmospheric altitude shells from $H_0 = 100\text{ km}$ to $H_1 = 275\text{ km}$. For a view ray $\hat{\mathbf{d}}$ with $b = R_\oplus d_y$, each altitude shell $h_k$ is intersected analytically at slant distance:

$$
s(h) = -b + \sqrt{b^2 + 2 R_\oplus h + h^2}
$$

Across each segment $[s_0, s_1]$ where the signed perpendicular distance to a folded ribbon varies linearly from $d_0$ to $d_1$, the average Gaussian curtain density is evaluated in closed form via error-function quadrature:

$$
\overline{G}(d_0, d_1; w) = \frac{1}{d_1 - d_0} \int_{d_0}^{d_1} e^{-(x/w)^2}\,\mathrm{d}x = \frac{\sqrt{\pi}\,w}{2\,(d_1 - d_0)}\Big[\operatorname{erf}\!\left(\tfrac{d_1}{w}\right) - \operatorname{erf}\!\left(\tfrac{d_0}{w}\right)\Big]
$$

```glsl
float _segGauss(float d0, float d1, float w){
    float dd = d1 - d0;
    if(abs(dd) < 0.0025){
        float q = 0.5 * (d0 + d1) / w;
        return exp(-q * q);
    }
    float e0 = _erfApprox(d0 / w);
    float e1 = _erfApprox(d1 / w);
    return clamp((0.8862269 * w) * (e1 - e0) / dd, 0.0, 1.0);
}
```

### Ice-Crystal Halo Optics & 4×4 Ordered Bayer Dithering

Both the **22° solar/lunar halo** and **parhelia (sundogs)** evaluate angular deviation from the light vector around $\theta_0 = 0.384\text{ rad} \approx 22^\circ$—the minimum refraction angle through hexagonal ice prisms—while **Blue Hour** adds an anti-solar indigo Earth's Shadow directly beneath a Gaussian rose-pink Belt of Venus arch.

Finally, the internal HDR-to-LDR target is presented onto the native viewport through a constant 2×2 integer pixel grid quantized to $S = 14$ color levels with a classic 4×4 Bayer threshold matrix $B_{x,y} \in \{0,\ldots,15\}$:

$$
\mathbf{c}_{\text{out}}(x, y) = \operatorname{clamp}\!\left(\frac{1}{S}\left\lfloor S\,\mathbf{c}(x, y) + \frac{1}{2} + \left(\frac{B_{x \bmod 4,\; y \bmod 4} + 0.5}{16} - \frac{1}{2}\right)\right\rfloor,\; 0,\; 1\right)
$$

```glsl
ivec2 cell = ivec2(pixel) & 3;
float threshold = (float(bayer[cell.y * 4 + cell.x]) + .5) / 16. - .5;
col = clamp(floor(col * steps + .5 + threshold) / steps, 0., 1.);
```

---

## Optional Horror Entities (Monsters Toggle)

*Taiga* also includes an experimental **Monsters** layer (four 15-bone GPU-skinned third-party PSX horror figures per biome with slow-burn cover-peeking stalker AI, Dark Mode convergence, and creature audio). Because those character models are third-party assets and separate in visual craft from the custom winter engine, **Monsters are turned OFF by default**.

You can toggle them cleanly on or off at any time via the **Monsters** switch at the bottom of the expanded `Tab` HUD panel or by pressing `H` (persisted in `Settings.json`). Leaving Monsters **OFF** removes all roaming 3D creatures, peripheral silhouettes, creature audio, and monster-triggered voice lines while preserving 100% of the landscapes, weather transitions, audio design, distant whiteout monolith, and the full **Red Tree / Dark Mode / "Run"** experience.

---

## Controls

| Input | Action |
|-------|--------|
| **`Tab` / `Esc`** | Expand / collapse translucent glass HUD & toggle mouse capture |
| **`Ctrl`** | Toggle compact corner pill / expanded HUD panel |
| **`WASD`** | Walk |
| **`Shift` / `C`** | Run / slow pace |
| **`Space`** | Jump |
| **`Mouse` / `Arrows`** | Look (360° relative mouse mode) |
| **`Q`** | Auto-walk toggle |
| **`1` – `6` / `T`** | Select or cycle weather conditions (18 s continuous morph) |
| **`F5` – `F8` / `G`** | Switch or cycle winter regions |
| **`H`** | Toggle optional roaming horror monsters on / off *(default: off)* |
| **`M` / `P`** | Mute all audio / toggle distant piano |
| **`B`** | Camera sway on / off |
| **`F2` / `F3`** | Retro pixel grid (`2×2` / `1×1` / `3×3`) / internal render scale |
| **`F11` / `F12`** | Fullscreen / save UI-free photograph to `Screenshots/` |

---

## Quick Start

> **Note:** Prebuilt `Snow.exe` binaries exceed GitHub's 100 MiB file limit and are excluded from version control, but the project runs directly from Python 3.12+ and builds a verified one-file executable locally with zero network dependencies.

```powershell
# 1. Create a virtual environment and install dependencies
python -m venv work\venv
.\work\venv\Scripts\python.exe -m pip install -r source\requirements-build.txt

# 2. Launch directly from source
.\work\venv\Scripts\python.exe source\snow.py --windowed

# 3. Run the automated test suite (terrain parity, acoustics, UI & weather invariants)
.\work\venv\Scripts\python.exe -m pytest source\tests -v

# 4. Build & cryptographically verify the standalone Windows executable
powershell -NoProfile -ExecutionPolicy Bypass -File source\build.ps1 -Python .\work\venv\Scripts\python.exe
.\work\venv\Scripts\python.exe source\tests\package_qa.py work\build\dist\Snow.exe work\temp\package_qa.json
```

---

## Acknowledgments & Provenance

This project is built entirely locally with open libraries and attributed public-domain / Creative Commons recordings:

- **Core Graphics & Spatial Audio:** [ModernGL](https://github.com/moderngl/moderngl), [Pygame](https://www.pygame.org/), [NumPy](https://numpy.org/), and [OpenAL Soft 1.25.2](https://openal-soft.org/) (`LGPL-2.0+`, see [source/licenses/OpenAL-Soft-LGPL.txt](source/licenses/OpenAL-Soft-LGPL.txt))
- **Field Recordings & Soundscape Sources:** Full Freesound CC0 / CC-BY attributions, sky/material/music provenance, and remastering credits are documented in [Audio credits.txt](Audio%20credits.txt), [Sky credits.txt](Sky%20credits.txt), [Material credits.txt](Material%20credits.txt), and [Music credits.txt](Music%20credits.txt)
- **Optional Third-Party Character Models:** Archived PSX horror meshes and character rigs remain separated behind the opt-in Monsters toggle (see [Archive/characters/README.txt](Archive/characters/README.txt))
- **Archived Brutalist Architecture:** The earlier v8 monumental concrete complex and shaders remain preserved in [Archive/monuments-v8/](Archive/monuments-v8/)

---

*Author: Jeffrey Morais*

---

<br>
<br>
<br>

<p align="center"><sub>The wind has dropped.</sub></p>

<p align="center"><sub>Your footprints are already filling in.</sub></p>

<br>

<p align="center"><sub>. . .</sub></p>

<br>

<p align="center"><sub>Look back toward the treeline once more.</sub></p>

<p align="center"><sub>Only once.</sub></p>

<br>

<p align="center"><sub><i>Taiga</i></sub></p>

<br>
<br>

<!-- You stood still for three point four seconds. -->
<!-- The snow remembers. -->
