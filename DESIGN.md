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
