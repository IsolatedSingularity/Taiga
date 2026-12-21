"""Verify the frozen release contains the exact local runtime, shaders and assets."""
import hashlib
import json
import marshal
import sys
import types
from pathlib import Path
from PyInstaller.archive.readers import CArchiveReader

ROOT = Path(__file__).resolve().parent.parent


def normalized(code):
    return code.replace(
        co_filename='<source>',
        co_consts=tuple(normalized(c) if isinstance(c, types.CodeType) else c for c in code.co_consts),
    )


def verify(exe):
    archive = CArchiveReader(str(exe))
    pyz = archive.open_embedded_archive('PYZ.pyz')
    modules = [
        'audio_mix', 'biomes', 'char_anim', 'gpu_snow', 'interaction', 'meshes',
        'paths', 'preferences', 'roamers', 'sky_control', 'snow', 'soundscape',
        'spatial_audio', 'unease', 'weather', 'winter_air', 'world',
    ]
    for name in modules:
        actual = marshal.loads(archive.extract(name)) if name == 'snow' else pyz.extract(name)
        expected = compile((ROOT / f'{name}.py').read_bytes(), str(ROOT / f'{name}.py'), 'exec', dont_inherit=True)
        assert normalized(actual) == normalized(expected), f'Runtime differs: {name}'

    keys = {k.replace('\\', '/'): k for k in archive.toc}
    paths = (
        list((ROOT / 'assets').rglob('*'))
        + list((ROOT / 'shaders').rglob('*'))
        + [ROOT / 'OpenAL32.dll']
    )
    hashes = {}
    for path in paths:
        if not path.is_file():
            continue
        relative = path.relative_to(ROOT).as_posix()
        payload = path.read_bytes()
        assert relative in keys, f'Missing asset/shader in frozen exe: {relative}'
        assert archive.extract(keys[relative]) == payload, f'Asset differs: {relative}'
        hashes[relative] = hashlib.sha256(payload).hexdigest()
    return {
        'staged_sha256': hashlib.sha256(exe.read_bytes()).hexdigest(),
        'bytes': exe.stat().st_size,
        'code_objects_match_source': modules,
        'embedded_source_assets_exact': len(hashes),
        'asset_hashes': hashes,
    }


if __name__ == '__main__':
    result = verify(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(result, indent=2))
    print(
        f"Verified {len(result['code_objects_match_source'])} runtime modules and "
        f"{result['embedded_source_assets_exact']} assets/shaders; SHA256 {result['staged_sha256']}"
    )
