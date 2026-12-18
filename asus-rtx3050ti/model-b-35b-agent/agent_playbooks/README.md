# Agent Playbooks (offline, shared by Model B and Model A)

One file per job. Read ONLY the playbook for the job in front of you, do the work, then walk its
**Proof Checklist** before you say done. If something misses, fix the playbook file once instead of
re-explaining it in chat, and every agent gets the fix.

Folder-first layout: this folder + `C:\Users\<ASUS_USER>\agent_toolbox\TOOLBOX.md` (the signed-off scripts).

## Index
| Playbook | Use it when |
|---|---|
| [threejs_3d_scene.md](threejs_3d_scene.md) | Building or fixing a Three.js / HTML 3D scene, camera framing, grounding / floating objects |
| [python_code_and_debug.md](python_code_and_debug.md) | Writing, editing or debugging a Python script or tool |
| [local_research_and_corpus.md](local_research_and_corpus.md) | Answering from the project's past work, facts, numbers, dates, standing rules |
| [system_and_service_ops.md](system_and_service_ops.md) | GPU / model switching, ports, message mesh, cron jobs, RAM and heat checks |

## Rules for every playbook
- Back up before you edit an existing file: `Copy-Item file file.bak_YYYYMMDD_HHMMSS`. Never delete a `.bak_*` file.
- Never say done without running the Proof Checklist and reporting each line as PASS or FAIL with the evidence.
- ANTI-HALLUCINATION (the owner, strict): never make anything up; verify every claim, path, and number against real tool output before reporting.
- Tools named in playbooks are indexed in `agent_toolbox\TOOLBOX.md`. Reuse them; do not rewrite them.

## Adding a playbook
Keep it short (under ~120 lines). Sections: When to use, Steps, Traps, and always end with
`## Proof Checklist (Must Verify Before Saying Done)`. Add a row to the index above.

Credits: folder-first staged layout idea from Jake Van Clief; one-agent + playbook + toolbox + proof-checklist
pattern from Thomas Smith; lean bash + editable history harness idea from Microsoft Freehand. See CREDITS.md.
