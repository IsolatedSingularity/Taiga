---
name: Snow
description: The native weather selector for a monumental winter walking experience.
colors:
  ground: "#101212"
  surface: "#1d2020"
  selected: "#333737"
  ink: "#f0f2f2"
  muted: "#b1b7b7"
---

# Snow weather selector

The established flat charcoal weather rows, monochrome line icons, Instrument
Sans and frost text are retained. The world is the experience. The previous
heading, tabs, settings, key guide, footer buttons, notices and contextual HUD
have been removed at the owner's request.

The single persistent surface is 272x272 px at x=24 (16 below 800 px wide),
24 px above the bottom of the native window. Four rows use local rectangles
(8, 8+64*i, 256, 60), with 18 px names and 14 px explanatory text. Selection
uses the original selected fill and a small dot; hover and keyboard focus are
independent. One layout drives drawing, pointer targets and keyboard focus.

Low sun is always the launch selection. Cold rain, Night and Blizzard follow.
The selector stays visible while walking. Tab/Esc releases pointer capture;
arrows/Tab and Enter/Space operate the rows. Esc or clicking the landscape
returns capture. Number keys and T select during walking. A one-pixel progress
line appears only during a 24-second weather transformation.

The minimum window is 640x480. All four rows fit without scrolling. Native
raster controls have tested visual contrast and keyboard operation, but no
operating-system accessibility tree or screen-reader integration is claimed.
F12 photographs exclude all UI. See source/sky_control.py, test_v8.py and
validation/v8 for rendered evidence.

# Soundscape & Heavy Bass Rule

Audio in Snow / Taiga leans into **visceral, cinematic low-end weight and intricate sub-bass design**—inspired by Hans Zimmer scores and slow-burn horror soundscapes like *Little Nightmares* and *Dungeon of the Demon King*:

- **Heavy Bass First (Not Treble-Only Scares)**: For dread reveals, Red Tree escalation, stalker eye-contact locks, howling winter storms, and Dark Mode moments, embrace deep 808-style sub-drops, bowed sub-harmonics, and chest-felt 35–90 Hz weight paired with warm 90–180 Hz harmonics so the bass translates physically on both headphones and speakers.
- **Intricacy Over Mud**: Preserve low-end weight in real storm/horror recordings rather than indiscriminately high-passing them away (only remove unwanted mic rumble/hum, and keep a clean ~26–28 Hz driver-protection HPF on synthesized sub-drops). Use dynamic bed ducking and frequency carving when dialogue, stalker footsteps, or sub-drops hit so the heavy bass lands with clarity and zero clipping.
- **Real Recordings Over Synthetic Foley**: Prefer real field recordings for rain beds, roof patter, water droplets, wind howls, cabin window drafts, and snow footsteps; reserve synthesis for controlled cinema sub-bass drops and low-end dread swells.

