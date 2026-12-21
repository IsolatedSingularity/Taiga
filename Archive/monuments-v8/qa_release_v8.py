"""Frozen-code verification, real SDL handlers and installed launcher checks."""
from pathlib import Path
import hashlib,json,os,subprocess,time,shutil,sys
from preferences import DEFAULTS
import numpy as np
from PIL import Image
from package_qa import verify
S=Path(__file__).parent;P=S.parent;OUT=S/'validation/v8';STAGE=P/'work/build-v8/dist/Snow.exe'
prior_package=json.loads((OUT/'package.json').read_text()) if (OUT/'package.json').exists() else {}
report={'package':verify(STAGE),'physical_input_playthrough':False,'subjective_headphone_listening':False}
(OUT/'package.json').write_text(json.dumps(report['package'],indent=2))
def run(exe,name,seconds=4,extra=()):
 if '--resume-stage' in sys.argv and name.startswith('staged-') and (OUT/(name+'.json')).exists():
  assert prior_package.get('staged_sha256')==report['package']['staged_sha256'],'Cannot reuse a different frozen runtime'
  report.setdefault('resumed_staged_checks',[]).append(name)
  return json.loads((OUT/(name+'.json')).read_text())
 (OUT/(name+'-settings.json')).write_text(json.dumps(DEFAULTS))
 args=[str(exe),'--hidden','--silent','--smoke',str(seconds),'--settings',str(OUT/(name+'-settings.json')),'--report',str(OUT/(name+'.json')),'--capture',str(OUT/(name+'.png')),*map(str,extra)]
 result=subprocess.run(args,cwd=str(P),capture_output=True,text=True,timeout=seconds+50)
 (OUT/(name+'-console.txt')).write_text(result.stdout+result.stderr)
 assert result.returncode==0,(name,result.returncode,result.stderr)
 return json.loads((OUT/(name+'.json')).read_text())
events=[{'at':.1,'focus':True},{'at':.8,'key':'e'},{'at':4.2,'key':'e','up':True},{'at':7.5,'key':'q'},
 {'at':8.2,'key':'escape'},{'at':8.3,'key':'down'},{'at':8.4,'key':'return'},{'at':8.5,'key':'f12'},
 {'at':8.8,'click':[150,666]},{'at':9.1,'key':'escape'},{'at':9.4,'key':'t'},
 {'at':10,'key':'2'},{'at':11,'key':'m'},{'at':12,'key':'m'},{'at':14,'key':'3'},{'at':18,'key':'4'},
 {'at':19,'focus':False},{'at':20,'focus':True},{'at':22,'key':'1'},
 {'at':23,'key':'p'},{'at':23.8,'key':'p'},{'at':28,'key':'f11'},{'at':29,'key':'f11'},
 {'at':30,'key':'f3'},{'at':31,'key':'f3'},{'at':32,'key':'f2'},{'at':32.3,'key':'f2'},{'at':32.6,'key':'f2'}]
(OUT/'controls-events.json').write_text(json.dumps(events,indent=2))
print('Frozen modules and assets match. Running packaged native-handler checks.',flush=True)
if '--resume-controls' in sys.argv:
 assert prior_package.get('staged_sha256')==report['package']['staged_sha256'],'Cannot resume controls from a different runtime'
 control=json.loads((OUT/'staged-controls.json').read_text());report['resumed_completed_control_run']=True
else:
 control=run(STAGE,'staged-controls',49,['--event-script',OUT/'controls-events.json','--start-xz',-46,-273,'--yaw',0,'--pitch',0,'--photo-dir',OUT/'photos'])
assert control['sky_state']=='Low sun' and control['landmark_visibility']==1 and control['landmark_swaps']>=1,control
assert not control['autowalk'] and not control['muted'] and not control['menu_open']
assert control['structure_responses']==1 and control['listening_seconds']>=2.8,control
assert control['pixel_size']==2 and not control['piano_enabled']
assert (OUT/'staged-controls-settings.json').exists()
actions=[a['value'] for a in control['ui_actions'] if a['action']=='state'];assert all(i in actions for i in range(4)),actions
photo=np.asarray(Image.open(control['photographs'][0]).convert('RGB'));ui=np.asarray(Image.open(OUT/'staged-controls.png').convert('RGB'))
photo_ui=float(np.mean(np.all(photo==[16,18,18],axis=2)));visible_ui=float(np.mean(np.all(ui==[16,18,18],axis=2)))
assert photo_ui<.001 and visible_ui>.01,(photo_ui,visible_ui)
report['native_handler_checks']={'events':len(events),'states':actions,'interrupted_morph_completed':True,'listening_seconds':control['listening_seconds'],'structure_responses':control['structure_responses'],'reflections':control['spatial_echoes'],'mute_focus_restart_input':True,'photograph_ui_fraction':photo_ui,'selector_ui_fraction':visible_ui}
# The collision-control run intentionally produced no footsteps. Exercise returns
# in a separate actual walking run, retaining the nonzero reflection requirement.
walk_events=[{'at':.1,'focus':True},{'at':.3,'key':'q'},{'at':4.8,'key':'w'},{'at':4.9,'key':'w','up':True}]
(OUT/'walk-events.json').write_text(json.dumps(walk_events,indent=2))
walk=run(STAGE,'staged-walk',7,['--event-script',OUT/'walk-events.json','--start-xz',-46,-285,'--yaw',0,'--pitch',0])
assert walk['footsteps_played']>3 and walk['spatial_echoes']>0 and not walk['autowalk'],walk
report['walking_returns']={'footfalls':walk['footsteps_played'],'reflections':walk['spatial_echoes'],'manual_key_stops_autowalk':True}
print('Native handler checks passed. Checking cold rain and storm performance.',flush=True)
rain=run(STAGE,'staged-rain',4,['--state',1]);assert rain['rain']==1 and rain['sky_state']=='Cold rain'
perf=run(STAGE,'staged-performance',20,['--state',3,'--tour','--size','1920x1200'])
assert perf['median_fps']>=55 and perf['p95_frame_ms']<35,perf
report['performance']={k:perf[k] for k in ('renderer','seconds','display','internal_resolution','median_fps','p95_frame_ms','median_gpu_ms')}
old=hashlib.sha256((P/'Snow.exe').read_bytes()).hexdigest();assert old in ('8b76ef27e7d2ebaed37945db4eebd0f07002b4b8e6444fb1aee66ad66967cd2a',report['package']['staged_sha256']),'Root EXE changed outside this task'
assert hashlib.sha256((P/'Previous/Snow-v7.exe').read_bytes()).hexdigest()=='8b76ef27e7d2ebaed37945db4eebd0f07002b4b8e6444fb1aee66ad66967cd2a'
shutil.copy2(STAGE,P/'Snow.exe');report['installed_sha256']=hashlib.sha256((P/'Snow.exe').read_bytes()).hexdigest();assert report['installed_sha256']==report['package']['staged_sha256']
print('Staged checks passed. Root EXE updated; testing the BAT from Downloads.',flush=True)
launcher_report=OUT/'installed-launcher.json'
command='""'+str(P/'Start Snow.bat')+'" --hidden --silent --smoke 4 --state 1 --report "'+str(launcher_report)+'" --capture "'+str(OUT/'installed-launcher.png')+'""'
launch=subprocess.run('cmd.exe /d /s /c '+command,cwd=str(P.parent),capture_output=True,text=True,timeout=20)
(OUT/'launcher-console.txt').write_text(launch.stdout+launch.stderr);assert launch.returncode==0,(launch.returncode,launch.stdout,launch.stderr)
deadline=time.monotonic()+35
while not launcher_report.exists() and time.monotonic()<deadline:time.sleep(.25)
assert launcher_report.exists(),'Launcher produced no report'
installed=json.loads(launcher_report.read_text());assert installed['sky_state']=='Cold rain' and installed['rain']==1
restart=run(P/'Snow.exe','installed-restart',4);assert restart['sky_state']=='Low sun' and restart['rain']==0 and restart['landmark_index']==0
missing=P/'work/v8/missing-launcher';missing.mkdir(exist_ok=True);shutil.copy2(P/'Start Snow.bat',missing/'Start Snow.bat')
command='""'+str(missing/'Start Snow.bat')+'""'
absent=subprocess.run('cmd.exe /d /s /c '+command,cwd=str(P.parent),capture_output=True,text=True,timeout=10)
assert absent.returncode==1 and 'Snow.exe is missing' in absent.stdout,(absent.returncode,absent.stdout)
report['launcher']={'different_working_directory':str(P.parent),'cold_rain_launch':True,'default_restart':'Low sun','missing_exe_exit_status':absent.returncode}
report['root_package']=verify(P/'Snow.exe')
(OUT/'release.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:report[k] for k in ('installed_sha256','native_handler_checks','performance','launcher')},indent=2),flush=True)
