# Playbook: Three.js 3D scene (build, frame, ground, verify)

## When to use
Any Three.js / HTML 3D scene or character: new build, camera framing fix, floating or sunk objects, blank or hung page.

## Steps
1. **Start from the offline kit.** Copy `C:\Users\<ASUS_USER>\Oracle_Core\threejs_kit\STARTER_SCENE.html` into your
   project folder. Import `'three'` via the importmap (`/threejs_kit/three.module.js`). Never use CDN links.
   Back up an existing scene file before editing (`.bak_YYYYMMDD_HHMMSS`).
2. **Build in small pieces.** Ground plane first, then the main subject, then lights, then details.
   Keep every animation loop finite per frame: `requestAnimationFrame` once per frame, no `while` loops.
3. **Grounding (zero gap).** For each object that should stand on the ground: compute its world bounding box
   `new THREE.Box3().setFromObject(obj)`. Put it so `box.min.y == groundY` (usually 0). Feet floating = positive gap,
   sunk = negative. Fix by moving `obj.position.y -= (box.min.y - groundY)`.
4. **Camera framing math.** Let the subject box have center C and size S (largest of x,y,z).
   Distance to fit: `d = (S / 2) / tan(fov/2 in radians) * margin` with margin about 1.2-1.4, fov usually 50-60 deg.
   Put the camera at `C + direction * d` (direction e.g. (0, 0.25, 1) normalized) and `camera.lookAt(C)`.
   Whole subject in frame, not cut off, not tiny.
5. **Render and look.** Run the previewer (muted headless Edge, software WebGL, no internet):
   `python C:\Users\<ASUS_USER>\qwen4_abliterated_home\scene_preview.py <scene.html> --no-aux_mm`
   (or the `preview_web_scene` tool). Read `status`, `js_errors`, `page_hung`, `pixels`.
   Fix order: hung page (endless loop) -> js_errors -> blank (camera, lights, render call) -> looks.
6. **See it with your own eyes.** Use `see_image` on the screenshot path the previewer returns. Look for:
   floating gaps, clipping, subject cut off or too small, missing parts, wrong colors.
7. Repeat 3-6 until the checks pass. Save findings to your history file if the job is long.

## Traps
- `THREE.WebGLShadowMap: PCFSoftShadowMap has been removed` is only a warning.
- A page that "never finished a frame" is a hung main thread: look for loops without exit.
- Preview uses SwiftShader and takes no VRAM, but still do not start another llama-server.

## Proof Checklist (Must Verify Before Saying Done)
- [ ] ANTI-HALLUCINATION: nothing in the answer is made up; every claim, path, number and result was checked against real tool output (quote or cite it). Anything not verified is labeled unverified.
- [ ] Preview `status` is `clean` (no js_errors, not blank, not hung).
- [ ] `audio_muted` is true (headless Edge ran muted).
- [ ] Every grounded object: `box.min.y - groundY` is within 0.01 (print the numbers from a small script or console log).
- [ ] `see_image` on the final screenshot: whole subject in frame, standing on the ground, looks like what the owner asked for.
- [ ] Scene imports only local `/threejs_kit/` files (no CDN).
- [ ] Backup of the previous version exists if you edited a file.
- [ ] Final answer lists the screenshot path and each checklist line as PASS or FAIL.
