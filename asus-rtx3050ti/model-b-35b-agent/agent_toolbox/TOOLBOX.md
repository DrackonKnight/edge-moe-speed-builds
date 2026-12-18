# Agent Toolbox (signed-off scripts on the ASUS)

Reuse these. Do not rewrite them from scratch. All run offline with the system `python`.

| Tool | Path | One-line usage rule |
|---|---|---|
| scene_preview | `C:\Users\<ASUS_USER>\qwen4_abliterated_home\scene_preview.py` | `python scene_preview.py <scene.html> --no-aux_mm` renders a local Three.js/HTML page in MUTED headless Edge; read status, js_errors, page_hung, screenshot path. One preview at a time. |
| Three.js kit | `C:\Users\<ASUS_USER>\Oracle_Core\threejs_kit\` | Copy `STARTER_SCENE.html`; import `/threejs_kit/three.module.js`; never CDN. See `README_THREEJS_KIT.md`. |
| see_image | harness tool `see_image {"path": "<png/jpg>"}` | Model B's own resident eyes. Use it on preview screenshots to judge framing, grounding, looks. |
| preview_web_scene | harness tool (lazy group aux_mm) | Same previewer as a tool; in Freehand mode call the CLI above through run_shell instead. |
| corpus_search | `C:\Users\<ASUS_USER>\local_master_corpus\corpus_search.py` (wrapper: `qwen4_abliterated_home\corpus_search.py`) | `python corpus_search.py "<query>" --limit 5`, `--categories`, `--read <rel_path>`. Offline FTS5+BM25 over 1 year of project work. Search before answering from memory. |
| switch_cli | `C:\Users\<ASUS_USER>\AGENT_WRAPPER_30B_2026-10-18\switch_cli.py` | `--status` / `--check` are read-only. `--switch model_a\|model_b` hands the GPU over: ONLY when the owner/ops asks and no job is running. |
| gpu_model_switch | `C:\Users\<ASUS_USER>\AGENT_WRAPPER_30B_2026-10-18\gpu_model_switch.py` | The guarded one-model-at-a-time GPU switcher used by the Web UI and switch_cli. Do not call it directly; use switch_cli. |
| agent_mesh | `C:\Users\<ASUS_USER>\agent_mesh\agent_mesh.py` | `status`, `read`, `threads` are read-only. `post`/`ask` send real messages to other agents: only when the owner asks. |
| agent_cron | `C:\Users\<ASUS_USER>\agent_cron\agent_cron.py` | `status`, `list`, `logs <name>` are read-only. Add/toggle/delete only when the owner asks. |
| edit_file / verify_file | harness tools (lazy group ide), code in `qwen4_abliterated_home\edit_verify_tools.py` | Surgical edits with backup + syntax/runtime verification. |
| code_map | `C:\Users\<ASUS_USER>\qwen4_abliterated_home\code_map.py` | AST map: find symbols and line numbers without dumping whole files. |
| run_shell | harness tool | Guarded PowerShell. In Freehand mode `timeout_s` is 5-300 s (default 30). Deletes, process kills, git push, `.bak_*` and vault paths are refused. |
| history | `C:\Users\<ASUS_USER>\qwen4_abliterated_home\freehand_sessions\session_history.md` | Freehand mode only: your working log. Prune stale tool output by editing it (see playbook note in the slim prompt). |
| verify_gguf_goblin | `C:\Users\<ASUS_USER>\agent_toolbox\verify_gguf_goblin.py` | Read-only GGUF check, never loads the model: `scan <model.gguf>` (template junk, trailing bytes, structure), `diff <reference.gguf> <candidate.gguf>` (tensor-by-tensor SHA-256 + chat-template diff), `manifest` / `verify`. Split models: pass shard 00001. Exit 0 clean, 1 differences/HIGH flags, 2 unreadable. Run before loading any outside model. Idea credit: Junk GPU Lab. |
| Overflow memory | harness tools `memory_search`, `memory_read`, `memory_write` | Long-term memory. Save lasting findings with memory_write. |
| repair map | `C:\Users\<ASUS_USER>\qwen4_abliterated_home\SYSTEM_AND_UI_REPAIR_MAP.md` | Read first if the Web UI, a brain port or the GPU switch breaks. |

## House rules for every tool
- Headless browser runs must be muted (`--mute-audio` + speechSynthesis suppressed). scene_preview already does this.
- Back up before editing; never delete `.bak_*`.
- One big model on the GPU at a time.
