# reuse-mic

An "Enhanced" virtual mic for any app. It cleans your mic live with NVIDIA Real-time RE-USE on the Mac CPU (no CUDA) and sends the result to BlackHole 2ch.

![ReuseMic in the macOS menu bar: Start/Stop, Enhanced toggle, Quality presets, Microphone](docs/menu.png)

![Spectrogram of the same clip before and after reuse-mic](docs/spectrogram.png)

The raw clip stops at 16 kHz. At 48 kHz the model also fills the band above it.

## Model

- [NVIDIA Real-time RE-USE](https://huggingface.co/nvidia/Real-time_RE-USE) (streaming), model version `12_random_layer_ahead_sep_conv2_1010k`. Not the offline [RE-USE](https://huggingface.co/nvidia/RE-USE).
- 3.7M parameters at the full 12 layers; a setting runs only part of it (2.0M at 4 layers, 2.9M at 8).
- Weights are used unchanged. This repo rewrites the engine that runs them (C, Accelerate, NEON), not the model.

## Speed vs NVIDIA's code (M3 MacBook Air, CPU, 4 threads each)

Time to clean each 20 ms of audio, both at 48 kHz, same clip:

![Bar chart: NVIDIA PyTorch code vs this engine, ms per 20 ms hop, with the 20 ms deadline](docs/speed.png)

| Layers | NVIDIA's PyTorch code | This engine | Speedup | Live as a mic? |
|---|---|---|---|---|
| 4 | 43.0 ms | 8.6 ms (p95 8.8), 1.8 cores | 5x | **Yes**: 60 s soak, 0 glitches |
| 8 | 63.6 ms | 14.1 to 15.8 ms (p95 15 to 28), 3 cores | 4x | **No**: misses the 20 ms deadline in some runs |

Output difference vs PyTorch: 60 dB SNR on a 15 s clip at 48 kHz, up to 110 dB at 12 kHz (inaudible).

NVIDIA's code needs CUDA, so the PyTorch number runs it with the CPU Mamba shim in `shim/` (`native/lab/run_torch.py`). The engine number is `reuse bench` (real-time class, paced every 20 ms). Details: `native/NOTES.md`.

## Setup (fresh clone)

Weights, NVIDIA code and built binaries are not in git. Recreate them:

```bash
uv venv -p 3.12 .venv && uv pip install -p .venv torch numpy soundfile sounddevice einops pyyaml safetensors huggingface_hub torchaudio
scripts/fetch_vendor.sh                                    # NVIDIA repos -> vendor/
cd native && ../.venv/bin/python export_weights.py reuse_rt.bin && ./build.sh   # native weights + binary
app/build_app.sh                                           # ReuseMic.app (optional)
```

Install [BlackHole 2ch](https://github.com/ExistentialAudio/BlackHole) for the virtual mic.

## Run

```bash
.venv/bin/python live_mic.py            # Enter = toggle Enhanced/Raw, Ctrl+C = stop
```

Then pick **BlackHole 2ch** as the microphone in Brave, MacParakeet, or OBS. Set that app's Mic Mode to Standard.

Flags: `--rate 8000|12000|16000`, `--layers 3..12`, `--lookahead 0..2`, `--input "MacBook Air Microphone"`.
On an M3 Air, 12 kHz with 4 layers runs in real time: about 15 ms per 20 ms hop, about 1.1 CPU cores. 16 kHz with 4 layers fits (about 18 ms, 1.5 cores) with little headroom. 6+ layers at 12 to 16 kHz miss the 20 ms budget.

## Native (no Python, recommended)

`native/reuse` is a 91 KB binary: the same model in C (Accelerate + NEON), about 4 times less CPU than the Python path, same output (60 to 110 dB SNR vs PyTorch, inaudible).

```bash
cd native
./reuse devices                                            # list mics and outputs
./reuse live --input "MacBook Air Microphone"              # 16 kHz, 4 layers: about 0.4 of one core
./reuse live --input "MacBook Air Microphone" --rate 48000           # full band (up to 24 kHz): 4 threads, about 1.8 cores
./reuse live --input "MacBook Air Microphone" --rate 32000           # wide band: 2 threads, about 0.95 core
./reuse live --input "MacBook Air Microphone" --layers 12 --threads 4   # full model depth, about 1.5 cores
./reuse file in.mp4 out.wav --layers 12 --threads 4        # clean a file (any format CoreAudio reads)
./reuse bench --rate 48000 --layers 4                      # time per 20 ms hop and CPU (paced like live)
```

Pick **BlackHole 2ch** as the mic in the meeting app, as above. Enter toggles Enhanced/Raw.

Menu bar app: `native/app/ReuseMic.app` (Start/Stop, Enhanced toggle, Quality incl. Wide band 32 kHz and Full band 48 kHz, Microphone). First start asks for mic access. Rebuild with `native/app/build_app.sh`.

`--threads` defaults by rate: 1 up to 16 kHz, 2 up to 32 kHz, 4 above. Higher rates keep the top of the voice
(consonants, "air"): 16 kHz output stops at 8 kHz, 48 kHz output reaches about 20 kHz.

![Time per hop and CPU cores for each native setting](docs/settings.png)

| Setting | Time per 20 ms hop (M3 Air) | Whole-process CPU | Soak (60 to 90 s) |
|---|---|---|---|
| 48 kHz, 4 layers, 4 threads (**full band**) | 8.7 ms | 1.8 cores | 0 glitches |
| 32 kHz, 4 layers, 2 threads (**wide band**) | 9.2 ms | 0.95 core | 0 glitches |
| 16 kHz, 4 layers, 1 thread (**daily**) | 7.6 ms | 0.4 core | 0 glitches (also with `--cushion 2`) |
| 16 kHz, 8 layers, 2 threads (**high**) | 8.7 ms | about 0.9 core | 0 glitches |
| 16 kHz, 12 layers, 4 threads | 7.5 ms | 1.5 cores | bench only |
| Python `live_mic.py`, 16 kHz, 4 layers | 15+ ms | 1.5 cores | 500 late hops |

The worker runs in the macOS real-time class and all model memory is pinned (mlock), so a busy or swapping Mac does not stall it. Latency is about 100 ms (`--cushion 3`, default) or about 80 ms (`--cushion 2`).

Rebuild: `./build.sh`. Kernel tools and A/B helpers: `native/lab/` (scan microbenchmark, spectrograms, SNR). Re-export weights: `../.venv/bin/python export_weights.py reuse_rt.bin`. Checks: `parity.py`, `parity_live.py`. Details: `NOTES.md`.

## Check

`.venv/bin/python check.py` compares this port with NVIDIA's CUDA reference outputs and measures speed per hop.

## Where

- `reuse_core.py`: model loading, offline enhancement, and the live frame-by-frame enhancer.
- `shim/mamba_ssm/`: pure-PyTorch Mamba with a C scan kernel (vectorized Accelerate `vvexpf`, 3 coarse GCD jobs; `REUSE_SCAN_WORKERS` overrides). Replaces the CUDA-only package. The old per-channel kernel is kept as `scan_gcd_orig.c.bak`.
- `vendor/Realtime_REUSE/`: NVIDIA checkpoint and code, unchanged. Not committed; `scripts/fetch_vendor.sh` downloads it.
- `opt/`: PyTorch-path optimisation log (`PLAN.md`), bench harness, rejected scan-kernel variants.
- `tools/make_ab.py`: in-place A/B/C comparison video (one clip, audio switches between models).
- `docs/`: README images. Charts: `uv run --with matplotlib --with soundfile docs/make_figures.py RAW.wav CLEAN.wav`.

License: the code in this repo is MIT (see `LICENSE`). The model weights are NVIDIA One-Way Noncommercial (NSCLv1) and are not included; use them for personal demos only.

## Windows

```
sh native/build_win.sh                                   # llvm-mingw clang, OpenBLAS, miniaudio (WASAPI)
native\reuse.exe devices                                 # list mics and outputs
native\reuse.exe live --output "CABLE Input"             # mic -> RE-USE -> VB-Audio Virtual Cable (pick "CABLE Output" as the mic in your app)
native\reuse.exe live --input-file in.wav --seconds 15   # feed a file instead of a mic
```

Needs the [VB-Audio Virtual Cable](https://vb-audio.com/Cable/) driver for the virtual mic. Same flags as macOS.
