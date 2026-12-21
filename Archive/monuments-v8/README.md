# Archived v8 Monumental Concrete Architecture ("Buildings")

Preserved from Snow v8 before migrating the main application to multi-biome natural winter settings (Taiga / Frozen Lake / Alpine Ridge / Timber Outpost). Nothing was deleted.

## What is archived here
- **Full v8 binary:** `Previous/Snow-v8.exe` (exact verified v8 executable)
- **CSG geometry & morphing:** `landmarks.py` (CPU SDF, `PROFILES` for `Abutment`, `Cistern`, `Crown`, `Organ`, 24s continuous morph, collision & shelter), `landmarks.glsl` (GPU SDF mirror)
- **Full v8 shaders & runtime snapshot:** `snow.py`, `scene.frag`, `scene.vert`, `terrain.glsl`, `present.frag`, `flakes.vert`, `flakes.frag`, `rain.vert`, `rain.frag`, `snow_step.vert`, `world.py`, `winter_air.py`, `gpu_snow.py`, `sky_control.py`, `preferences.py`, `interaction.py`, `acoustics.py`, `soundscape.py`, `audio_mix.py`
- **Concrete PBR maps (`assets/`):** `concrete-albedo.jpg`, `concrete-normal.jpg`, `concrete-roughness.jpg`, `concrete-provenance.json` (Poly Haven CC0 concrete by Rob Tuytel, 4m world scale)
- **Structural audio (`assets/` & builders):** `resonance0..3.wav`, `structure0..3.wav`, `contact0..3.wav`, `answer0..3.wav`, `v8-audio-provenance.json`, `build_v8_audio.py`, `build_contact.py`

## How to revisit or restore
1. To run the archived v8 build directly: launch `Previous/Snow-v8.exe`.
2. To add the monumental complex back as an optional 5th biome/setting in the new hybrid rasterized engine:
   - Either convert the analytical boxes/cylinders in `landmarks.py` (`PROFILES`) into instanced box/cylinder meshes (zero raymarch cost, crisp shadow maps), or invoke `landmarks.glsl` as an optional SDF overlay pass when that biome is active.
   - Re-enable the concrete maps and structural audio beds from `assets/`.
