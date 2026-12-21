Source field recordings used by source/tools/process_audio.py to generate runtime audio in source/assets/audio/:

  breath/
    492147__albertcoetser__190135_slow-breathing-outside.wav
      -> Real human outdoor inhales & exhales (source/assets/audio/foley/breath_in0..2.wav, breath_out0..2.wav)

  creatures/
    514495__metrostock99__incoherent-silly-mumbling.wav
      -> Wandering creature forward mumbling & dark-mode backward mumbling
         (source/assets/audio/horror/creature_mumble0..5.wav, creature_mumble_rev0..5.wav)

  rain/
    609035__szegvari__winter-fantasy-witch-dark-forest-river-coyote-rain-snow-wind-birds-dogs-nature-atmosphere-ambient-surround.wav
      -> Full-range, unmodified ITU-R BS.775 5.1->stereo rain & dark-forest horror bed
         (source/assets/audio/ambience/rain_horror.wav)

To regenerate runtime audio from these sources (run from Taiga root):
  .\work\venv\Scripts\python.exe .\source\tools\process_audio.py

To optionally replace footstep banks with new CC0 recordings, create a folder for that category
(snow/, squeak/, ice/, or wood/), drop WAV/OGG files inside, and run:
  .\work\venv\Scripts\python.exe .\source\tools\import_foley.py
