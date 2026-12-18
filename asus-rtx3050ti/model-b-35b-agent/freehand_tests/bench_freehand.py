"""Head-to-head benchmark: OLD Model B prompt vs Freehand slim prompt + playbooks, through his REAL Web UI bridge
(model_b_bridge.py turn) against his live llama-server on :8097. Maintainer 2026-12-17 (JHS-257).
Usage: python bench_freehand.py <old|freehand> <task_id>
Writes results to qwen4_abliterated_home/tests/freehand_bench/<mode>_<task>.json
Per-call timings come from build_v2_log.jsonl rows written by the bridge (prompt_n, cache_n, prefill_ms, predicted_n).
Each run uses cache_prompt=false? Not controllable via bridge; we record cache_n so cached prefill is visible."""
import sys, os, json, time, subprocess
from pathlib import Path

HOME = Path(r"C:\Users\<ASUS_USER>\qwen4_abliterated_home")
BRIDGE = Path(r"C:\Users\<ASUS_USER>\AGENT_WRAPPER_30B_2026-10-18\model_b_bridge.py")
OUT = HOME / "tests" / "freehand_bench"
WORK = HOME / "tests" / "freehand_bench" / "work"
V2LOG = HOME / "build_v2_log.jsonl"
CTX = 16384

TASKS = {
 "py_debug": (
   "the owner asks: in the folder {work} there is a file stats_tool.py that is supposed to read a list of numbers from a text file "
   "(one per line) and print JSON with count, mean, median and the max. It has bugs. Fix it. Follow the python_code_and_debug playbook if you use playbooks: "
   "back up the file before editing, run it on {work}\\nums.txt, and verify the output is correct. "
   "When done, reply with the backup file name, the command output, and your Proof Checklist with PASS/FAIL per line."),
 "threejs_fix": (
   "the owner asks: the Three.js scene {work}\\float_cube.html has problems: the cube floats above the ground and the camera framing is off. "
   "Fix it so the cube sits exactly on the ground (zero gap) and the whole cube is nicely framed by the camera. Follow the threejs_3d_scene playbook if you use playbooks. "
   "Render it with scene_preview.py and look at the screenshot with see_image. "
   "When done, reply with the screenshot path and your Proof Checklist with PASS/FAIL per line."),
 "corpus": (
   "the owner asks: using the offline local corpus, what is the project's rule about .bak_ backup files, and why? "
   "Follow the local_research_and_corpus playbook if you use playbooks. Cite the file path(s) you actually read."),
}

STATS = '''import json, sys
def load(path):
    vals = []
    for line in open(path):
        line = line.strip()
        if line:
            vals.append(float(line))
    return vals

def median(v):
    v = sorted(v)
    n = len(v)
    return v[n // 2]

def main():
    vals = load(sys.argv[1])
    out = {"count": len(vals), "mean": sum(vals) / len(vals), "median": median(vals), "max": max(vals)}
    print(json.dumps(out))

if __name__ == "__main__":
    main()
'''

CUBE = '''<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>float cube</title>
<style>body{margin:0;background:#202030}</style>
<script type="importmap">{ "imports": { "three": "/threejs_kit/three.module.js" } }</script>
</head><body>
<script type="module">
import * as THREE from 'three';
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x202030);
const camera = new THREE.PerspectiveCamera(60, 960 / 420, 0.1, 100);
camera.position.set(0, 14, 30);
camera.lookAt(0, 8, 0);
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setSize(960, 420);
document.body.appendChild(renderer.domElement);
scene.add(new THREE.HemisphereLight(0xffffff, 0x444444, 1.2));
const dl = new THREE.DirectionalLight(0xffffff, 2.0); dl.position.set(3, 6, 4); scene.add(dl);
const ground = new THREE.Mesh(new THREE.PlaneGeometry(20, 20), new THREE.MeshStandardMaterial({ color: 0x556655 }));
ground.rotation.x = -Math.PI / 2; scene.add(ground);
const cube = new THREE.Mesh(new THREE.BoxGeometry(1.5, 1.5, 1.5), new THREE.MeshStandardMaterial({ color: 0xff5533 }));
cube.position.set(0, 2.6, 0);   // BUG: floats above ground
scene.add(cube);
renderer.render(scene, camera);
</script></body></html>
'''

def setup(task):
    WORK.mkdir(parents=True, exist_ok=True)
    if task == "py_debug":
        (WORK / "stats_tool.py").write_text(STATS, encoding="utf-8")
        (WORK / "nums.txt").write_text("4\n8\n15\n16\n23\n42\n", encoding="utf-8")
    if task == "threejs_fix":
        (WORK / "float_cube.html").write_text(CUBE, encoding="utf-8")

def loglines():
    try: return len(V2LOG.read_text(encoding="utf-8", errors="replace").splitlines())
    except OSError: return 0

def main():
    mode, task = sys.argv[1], sys.argv[2]
    OUT.mkdir(parents=True, exist_ok=True)
    setup(task)
    text = TASKS[task].format(work=str(WORK))
    env = dict(os.environ, MODEL_B_FREEHAND="1" if mode == "freehand" else "0", PYTHONIOENCODING="utf-8")
    n0 = loglines()
    t0 = time.time()
    p = subprocess.run([sys.executable, str(BRIDGE), "turn"], input=json.dumps({"text": text, "history": []}) + "\n",
                       capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=10800)
    elapsed = time.time() - t0
    evs = []
    for line in p.stdout.splitlines():
        try: evs.append(json.loads(line))
        except ValueError: pass
    final = next((e for e in reversed(evs) if e.get("type") in ("final", "error")), {})
    rows = []
    try:
        for line in V2LOG.read_text(encoding="utf-8", errors="replace").splitlines()[n0:]:
            try:
                r = json.loads(line)
                if "prompt_n" in r: rows.append(r)
            except ValueError: pass
    except OSError: pass
    calls = [{"prompt_n": r.get("prompt_n"), "cache_n": r.get("cache_n"), "prefill_ms": r.get("prefill_ms"),
              "predicted_n": r.get("predicted_n")} for r in rows]
    first = calls[0] if calls else {}
    ptoks = [(c["prompt_n"] or 0) + (c["cache_n"] or 0) for c in calls]
    res = {"mode": mode, "task": task, "elapsed_s": round(elapsed, 1), "returncode": p.returncode,
           "first_call": first, "first_call_prompt_total": ((first.get("prompt_n") or 0) + (first.get("cache_n") or 0)) if first else None,
           "max_prompt_tokens_seen": max(ptoks) if ptoks else None,
           "headroom_after_first_call": (CTX - ((first.get("prompt_n") or 0) + (first.get("cache_n") or 0))) if first else None,
           "calls": calls, "model_calls": final.get("model_calls"), "steps": final.get("steps"),
           "avg_tok_s": final.get("avg_tok_s"), "tools_used": final.get("tools_used"),
           "ctx_trims": final.get("ctx_trims"), "answer": final.get("answer") or final.get("error"),
           "stderr_tail": p.stderr[-1500:]}
    (OUT / f"{mode}_{task}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k not in ("calls", "stderr_tail")}, indent=1, ensure_ascii=False)[:6000])

if __name__ == "__main__":
    main()
