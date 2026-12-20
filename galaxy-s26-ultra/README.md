# Galaxy S26 Ultra builds

## What this is

Files for running local AI on a Samsung Galaxy S26 Ultra (Snapdragon 8 Elite Gen 5 with a Hexagon NPU, 12 GB RAM). **Mobile chat UI** is the label used here for the phone's web chat interface and assistant.

**The phone was offline when this repository was published.** These files are copies from the MacBook Neo and the build workspace, not pulled from the phone, so they may not be exactly the versions installed on the phone.

## Contents

- `phone_ui/phone_ui.py` — source of the Mobile chat UI web chat interface (port 8092). It is one file with the page embedded. It depends on helper modules on the phone that are not included here.
- `mobi-serve.cpp` — a small bridge that exposes runtime settings of the MobiInfer engine (by OpenBMB / IPADS-SAI) through environment variables.
- `qwen4_s26u_engine/` — a from-scratch C11 engine for Qwen4-35B-A3B on the phone's Hexagon v81 chip, with build, deploy and probe scripts and tests. It does not use llama.cpp.
- `packages/mobile-ui-w48-d4-tuning/` — tuning of expert-cache slots (48) and draft depth (4) for the MobiInfer runtime.
- `packages/hexagon-tinylfu-adreno850-push/` — an in-progress speed effort; no promoted result yet.

Not included: the Android app (APK) project, phone model files, and the MobiInfer runtime binaries.

## How to run

1. Read the package READMEs under `packages/` for the tuning settings.
2. Build the Hexagon engine on the Mac with `qwen4_s26u_engine/tools/build_s26u.sh` (needs the Android NDK and Hexagon SDK; see `tools/toolchain_env.sh`), or build the macOS version with `tools/build_macos.sh`.
3. Run the engine tests: `cd qwen4_s26u_engine && python3 -m unittest discover -s tests -v`. Deploy scripts use `<PHONE_HOST>` as a placeholder for the phone's address.

## What to expect

- Mobile chat UI chat: **4.48 tok/s end to end** on the first cold turn and 5.44 on the warm second turn, measured through the phone web UI, including prompt processing and UI overhead.
- The W48_D4 runtime tuning package reports 11.16–12.97 tok/s for engine decode under its own test (see its README). That is a different measurement from the end-to-end chat speed.

## Power & Battery Safety Notes

- **`phone_ui/phone_ui.py`:** Termux wakelock acquisition is **disabled by default** (`S26_ENABLE_WAKELOCK=0`) to prevent continuous idle battery drain; background browser tabs also pause `/api/health` polling when hidden (`document.hidden`). Only set `S26_ENABLE_WAKELOCK=1` while plugged in if Android Doze interrupts long turns.
- **`qwen4_s26u_engine` (Hexagon DSP):** `qwen4_v81_dsp.c` requests `HAP_DCVS_VCORNER_TURBO_PLUS` and `sleep_disable = 1` while the DSP session is open and releases both (`sleep_disable = 0`, `HAP_DCVS_V2_ADJUST_UP_DOWN`) on clean shutdown. Do not leave the CLI process running idle in the background on battery.
- **Android APK (not in this repo):** See `../KNOWN_BUGS_20261218.md` for the separate APK wakelock/notification-loop battery drain issue fixed outside this repository.
