# Playbook: System, GPU and mesh operations (ASUS)

## When to use
Checking which brain is on the GPU, ports and services, message mesh messages, cron jobs, RAM or heat.

## Hard rules
- **One big model on the GPU at a time:** Model A (8091) or Model B (8097). Never start a second llama-server.
- **Never switch the GPU yourself** while another job or mission is running. GPU handoff only through the local
  switcher, and only when the owner or the ops worker asks: `python C:\Users\<ASUS_USER>\AGENT_WRAPPER_30B_2026-10-18\switch_cli.py --switch model_a|model_b`
- Never kill processes, stop services, delete files, or touch `.bak_*` backups, Model A's or another agent's vaults.
- Ports: 8091 Model A, 8092 Local web UI, 8097 Model B, 8098 Audio Studio (CPU), 11435 Model A shim.

## Steps
1. **See state (read-only):**
   `python C:\Users\<ASUS_USER>\AGENT_WRAPPER_30B_2026-10-18\switch_cli.py --status`
   `nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv`
   `Get-NetTCPConnection -State Listen | ? LocalPort -in 8091,8092,8097,8098,11435`
2. **Message mesh** (messages between agents on different machines):
   `python C:\Users\<ASUS_USER>\agent_mesh\agent_mesh.py status` / `read` / `threads`
   Posting or asking a sibling is a real message to another agent: only when the owner asks.
3. **Cron:** `python C:\Users\<ASUS_USER>\agent_cron\agent_cron.py status` / `list`.
   Adding or changing jobs only when the owner asks. Minimum interval 5 minutes.
4. **Health guards:** watch free RAM and GPU temperature (`nvidia-smi --query-gpu=temperature.gpu --format=csv`).
   Above 75 C, do not start heavy work; report it.
5. **If the Web UI or a brain is broken:** read `SYSTEM_AND_UI_REPAIR_MAP.md` in Model B's home first.
   Repair order: backup -> `switch_cli.py --check` -> restart only the broken service -> `--status` -> roll back if unhealthy.

## Proof Checklist (Must Verify Before Saying Done)
- [ ] ANTI-HALLUCINATION: nothing in the answer is made up; every claim, path, number and result was checked against real tool output (quote or cite it). Anything not verified is labeled unverified.
- [ ] Only read-only checks were run, unless the owner asked for a change.
- [ ] Exactly one big model is on the GPU (or none), confirmed by ports + nvidia-smi.
- [ ] No process was killed and no backup or vault touched.
- [ ] Output of `--status` (or the specific check) is quoted in the answer.
- [ ] Anything left undone or needing the owner is listed plainly.
