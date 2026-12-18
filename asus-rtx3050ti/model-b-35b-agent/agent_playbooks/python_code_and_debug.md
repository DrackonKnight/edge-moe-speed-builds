# Playbook: Python code and debug

## When to use
Writing a new Python script, editing an existing one, or finding why a script fails.

## Steps
1. **Read before you write.** Open the file and the error text first. Find the real line that fails.
2. **Back up before editing** any existing file:
   `Copy-Item path\file.py path\file.py.bak_$(Get-Date -Format yyyyMMdd_HHmmss)`
3. **Make the smallest change** that fixes the cause, not the symptom. Keep old code paths working.
4. **Syntax check:** `python -m py_compile path\file.py`
5. **Runtime check:** run the script or its test with real input. Read stdout AND stderr.
   Give long runs a timeout: `run_shell` accepts `timeout_s` (5-300).
6. **Reproduce the bug first** when debugging: show it failing, then show it passing after the fix.
7. **Separate harness faults from model faults.** A broken tool, parser or prompt is not the model's fault.
8. Use the signed-off helpers in `agent_toolbox\TOOLBOX.md` (edit_file, verify_file, code_map) instead of rewriting them.

## Traps
- PowerShell quoting: use single quotes around Python one-liners, or write a .py file and run it.
- Never delete files; never kill project services; never touch `.bak_*` backups.
- Do not start a model server or switch GPU as part of a code task.

## Proof Checklist (Must Verify Before Saying Done)
- [ ] ANTI-HALLUCINATION: nothing in the answer is made up; every claim, path, number and result was checked against real tool output (quote or cite it). Anything not verified is labeled unverified.
- [ ] Backup `.bak_*` of every edited existing file exists.
- [ ] `python -m py_compile` passes on every changed file.
- [ ] The script ran with real input and produced the expected output (paste the key lines).
- [ ] Red-team sweep 1: bad input, missing file, empty input, wrong type - handled without a crash.
- [ ] Red-team sweep 2: edge cases after the sweep-1 fixes (long input, paths with spaces, repeat runs).
- [ ] Nothing outside the task was changed.
- [ ] Final answer lists changed files, backup names, and each checklist line as PASS or FAIL.
