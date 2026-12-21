from pathlib import Path
import json,hashlib,shutil,subprocess,time
from io import BytesIO
from zipfile import ZipFile
from PyInstaller.archive.readers import CArchiveReader
from package_qa import verify
S=Path(__file__).parent;P=S.parent;O=S/'validation/v8';stage=P/'work/build-v8/dist/Snow.exe';root=P/'Snow.exe'
previous=json.loads((O/'release.json').read_text());(O/'release-preportable.json').write_text(json.dumps(previous,indent=2))
a=CArchiveReader(str(root));b=CArchiveReader(str(stage));assert set(a.toc)==set(b.toc)
changed=[];aggregate=hashlib.sha256()
for key in sorted(a.toc):
 old=a.extract(key);new=b.extract(key)
 if key=='base_library.zip':
  with ZipFile(BytesIO(old)) as x,ZipFile(BytesIO(new)) as y:
   assert set(x.namelist())==set(y.namelist())
   stdlib_count=len(x.namelist())
   for name in sorted(x.namelist()):
    assert x.read(name)==y.read(name),name
    aggregate.update(name.encode());aggregate.update(y.read(name))
 else:
  if old!=new:changed.append(key)
  aggregate.update(key.encode());aggregate.update(new)
assert not changed,changed
options_a=list(a.options);options_b=list(b.options)
assert not any('runtime-tmpdir' in o for o in options_b)
assert [o for o in options_a if 'runtime-tmpdir' not in o]==options_b,(options_a,options_b)
package=verify(stage);shutil.copy2(stage,root);assert verify(root)==package
previous['package']=package;previous['root_package']=package;previous['installed_sha256']=package['staged_sha256']
previous['portable_repackage']={'runtime_entries_identical_except_stdlib_zip_order':len(a.toc),'stdlib_members_byte_identical':stdlib_count,'runtime_payload_sha256':aggregate.hexdigest(),'old_options':options_a,'new_options':options_b,'only_change':'Removed fixed absolute unpacking directory. All game/library/asset payloads match byte-for-byte; the standard-library ZIP member order differs.'}
print('Portable package has byte-identical runtime payloads. Rechecking installed performance and startup.',flush=True)
def run(name,seconds,extra=()):
 path=O/(name+'.json');capture=O/(name+'.png')
 result=subprocess.run([str(root),'--hidden','--silent','--smoke',str(seconds),'--report',str(path),'--capture',str(capture),*map(str,extra)],cwd=str(P),capture_output=True,text=True,timeout=seconds+40)
 (O/(name+'-console.txt')).write_text(result.stdout+result.stderr);assert result.returncode==0,(result.returncode,result.stderr)
 return json.loads(path.read_text())
perf=run('installed-performance',20,('--tour','--state',3,'--size','1920x1200'))
assert perf['median_fps']>=55 and perf['p95_frame_ms']<35,perf
previous['performance']={k:perf[k] for k in ('renderer','seconds','display','internal_resolution','median_fps','p95_frame_ms','median_gpu_ms')}
restart=run('installed-restart',4);assert restart['sky_state']=='Low sun' and restart['rain']==0
out=O/'installed-launcher.json'
if out.exists():out.unlink()
command='cmd.exe /d /s /c ""'+str(P/'Start Snow.bat')+'" --hidden --silent --smoke 4 --state 1 --report "'+str(out)+'" --capture "'+str(O/'installed-launcher.png')+'""'
result=subprocess.run(command,cwd=str(P.parent),capture_output=True,text=True,timeout=15);assert result.returncode==0,(result.returncode,result.stderr)
deadline=time.monotonic()+35
while not out.exists() and time.monotonic()<deadline:time.sleep(.25)
assert out.exists();rain=json.loads(out.read_text());assert rain['sky_state']=='Cold rain' and rain['rain']==1
previous['launcher']['portable_repackage_rechecked']=True
(O/'package.json').write_text(json.dumps(package,indent=2));(O/'release.json').write_text(json.dumps(previous,indent=2))
print(json.dumps({'installed_sha256':previous['installed_sha256'],'runtime_entries_identical':len(a.toc),'modules_verified':len(package['code_objects_match_source']),'assets_verified':package['embedded_source_assets_exact'],'performance':previous['performance'],'launcher':previous['launcher']},indent=2),flush=True)
