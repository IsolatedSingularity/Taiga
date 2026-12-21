"""Exercise real mixer decode, playback progress and independent piano controls."""
import json
from pathlib import Path
import pygame
from snow import Audio

pygame.mixer.pre_init(44100,-16,2,1024)
pygame.init()
audio=Audio()
assert audio.enabled
audio.update(7.,.2,0.,0.,True,7.)
pygame.time.wait(160)
assert audio.piano_starts==1 and pygame.mixer.music.get_busy()
position=pygame.mixer.music.get_pos()
assert position>50
audio.piano_enabled=False
audio.update(7.2,.2,0.,0.,True,.2)
assert pygame.mixer.music.get_volume()==0
assert pygame.mixer.Channel(0).get_busy()
audio.piano_enabled=True
audio.update(7.3,.2,0.,0.,True,.1)
assert pygame.mixer.music.get_volume()>0
audio.muted=True
audio.update(7.4,.2,0.,0.,True,.1)
assert pygame.mixer.music.get_volume()==0
audio.muted=False
audio.update(7.5,.2,0.,0.,False,.1)
assert pygame.mixer.music.get_volume()==0
result={'device':pygame.mixer.get_init(),'piano_decode_and_progress_ms':position,'piano_toggle_leaves_wind_running':True,'mute_and_inactive_silence_music':True}
folder=Path(__file__).parent.parent/'weather-v3-qa'
folder.mkdir(exist_ok=True)
(folder/'audio.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result))
pygame.quit()
