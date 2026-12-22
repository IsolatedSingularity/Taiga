Source field recordings used by source/tools/process_audio.py to generate runtime audio in source/assets/audio/:

  breath/
    492147__albertcoetser__190135_slow-breathing-outside.wav
      -> Real human outdoor inhales & exhales + WSOLA fast panicked breath
         (source/assets/audio/foley/breath_*.wav)

  creatures/
    514495__metrostock99__incoherent-silly-mumbling.wav
      -> Wandering creature forward mumbling & dark-mode/stalker backward mumbling
         (source/assets/audio/horror/creature_mumble0..5.wav, creature_mumble_rev0..5.wav)
    134930__ztrees1__eerie-ambient-bed-2.wav
      -> Sub-heavy eerie ambient bed for Red / Dark Mode on Frozen Lake (horror/lake_red_bed.wav)
    134931__ztrees1__monster-growl.wav
      -> Probabilistic Red Mode trigger monster growl (horror/redmode_growl.wav; never played on Run card!)
    134932__ztrees1__monster-breathing.wav
      -> 4 seamless 3D mono raspy creature breathing loops (horror/monster_breath_loop0..3.wav)
    140889__jgeralyn__scissors1-shears_home_jan2012.aiff
      -> 5 3D mono metallic Scissor Creature blade-snap clips (horror/scissor_shear0..4.wav)
    46284__dobroide__20080103teethchatter02faster.wav
      -> Always-on Scissor teeth-chatter loop (horror/teeth_chatter_loop.wav) + 5 bursts (teeth_chatter0..4.wav)

  footsteps/
    883836__krapenitskiy__snow-steps.wav
      -> 3D mono stalker snow footsteps (foley/roamer_step00..11.wav) & grounded packed-snow steps (foley/dense00..15.wav)

  rain/
    609035__szegvari__winter-fantasy-witch-dark-forest-river-coyote-rain-snow-wind-birds-dogs-nature-atmosphere-ambient-surround.wav
      -> Full-range, unmodified ITU-R BS.775 5.1->stereo rain & dark-forest horror bed (ambience/rain_horror.wav)
    413854__jaegrover__ambience-freezing-rain-falling-on-snow-covered-leaves.wav
      -> Close outdoor Cold Rain bed (ambience/rain.wav) + icy foliage droplet transients (foley/droplet00..03.wav)
    114521__juskiddink__rainfall-on-hat-2.wav
      -> Intimate outdoors rain-on-hood bed (ambience/rain_hood.wav) + close water droplets (foley/droplet04..08.wav)
    810692__designerschoice__rainwood-samsung-galaxy-smartphone-cu_heavy_nicholas-judy_tdc.wav
      -> Timber Outpost roof & dock rain (ambience/rain_roof.wav) + woody eave droplets (foley/droplet09..11.wav)

  wind/
    505999__dblover__howling-winter-storm-ambient-sounds.wav
      -> Heavy-bass howling blizzard/alpine winter storm stereo loop (ambience/storm_howl.wav)
    69512__audible-edge__winter-wind-whistling-through-window.mp3
      -> Timber Outpost cabin window/eave whistling draft & eerie ridge whistle (ambience/window_wind.wav)

  voices/
    fearful-woman-warns-run-voice-line-alesiadavina.mp3 -> horror/run_voice.wav
    Sarah-*.mp3 (10 Fish Audio lines) -> voices/sarah_*.wav

To regenerate runtime audio from these sources (run from Taiga root):
  .\work\venv\Scripts\python.exe .\source\tools\process_audio.py

To optionally replace footstep banks with new CC0 recordings, create a folder for that category
(snow/, squeak/, ice/, or wood/), drop WAV/OGG files inside, and run:
  .\work\venv\Scripts\python.exe .\source\tools\import_foley.py
