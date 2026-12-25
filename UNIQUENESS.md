# UNIQUENESS — Marrow

Date: 2026-12-25

> **Important honesty note:** No equivalent found among the sources searched below. This document records evidence from targeted searches and does **not** claim absolute proof that no similar private or obscure tool exists anywhere.

---

## 1. Raw Brainstorm (34 Ideas Across 5 Starting Angles)

### Angle A — A hidden thing the Mac already knows
1. **Thermal Throat**: Live acoustic/visual timeline correlating fan/thermal state with your running apps.
2. **Swap Fossil**: Forensic map of what drove virtual-memory page-outs and SSD wear over the past week.
3. **Aperture**: Real-time macOS window-server compositor inspector showing backing store sizes and GPU overdraw.
4. **Marrow**: Zero-copy `mmap` + Metal 4 X-ray inside local `.gguf` / `.safetensors` / MLX model weights, outlier channels, Apple Silicon unified memory floorplan, and quantization diffing.
5. **Wakeprint**: Visual diary of every `pmset` dark wake, assertion, and battery drain culprit while your Mac slept.
6. **Machport**: Live graph of XPC services and Mach ports woken by a single keystroke or menu click.
7. **Font Autopsy**: OpenType table & glyph-coverage X-ray revealing fallback chains across apps.

### Angle B — A sense the computer ignores
8. **Detent**: Physical-modeling modal-synthesis UI sound & haptic foundry (aluminum, glass, ceramic) with `.caf`/`.wav`/`.ahap`/Swift export.
9. **Roomtone**: Ambient microphone acoustic-fingerprint visualizer that maps desk reverberation and fan harmonics into a calm equalizer sculpture.
10. **Cadence**: Keystroke-rhythm oscilloscope (never logging content) measuring typing flow and wrist fatigue spikes.
11. **Tiltline**: Trackpad force-pressure calligraphy tester showing micro-gram actuation curves across your palm.
12. **Flicker**: Display PWM & ProMotion refresh-rate strobe analyzer using camera or Metal frame-pacing markers.
13. **Spatial Echo**: Binaural audio radar placing active background processes around your head by CPU/network load.

### Angle C — A feeling
14. **Friction**: Quiet retrospective visualizing which app switches broke flow most today.
15. **Drafting Table**: Infinite zoomable syntax-highlighted map of an entire local codebase overlaid with git churn heat.
16. **Darkroom**: Blind A/B pairwise Elo tournament light table with synchronized pixel loupe for AI image outputs.
17. **Quiet Hours**: Screen luminance & color-temperature chronicle plotted against circadian daylight.
18. **Tidepool**: Local Markdown/PDF folder rendered as a semantic topographic contour map using on-device embeddings.
19. **Pendulum**: SwiftUI spring physics & phase-space studio tuned at 120Hz with interruptible gesture retargeting.
20. **Dustbin Atlas**: Disk-space archaeology showing forgotten `node_modules`, DerivedData, and Hugging Face shards by last-touched age.

### Angle D — A physical object
21. **Token Oscilloscope**: Hardware-style CRT phosphor oscilloscope plotting live LLM streaming TTFT, inter-token jitter, and logprob entropy.
22. **Railroad**: Interactive NFA/DFA finite-state machine & ReDoS backtracking heatmap debugger for Swift `RegexBuilder`.
23. **Vernier**: Screen-space optical caliper & pixel-subpixel loupe with spring-loaded physical detents.
24. **Oscillator**: Metal shader drafting bench with live waveform scopes for signed-distance fields.
25. **Planisphere**: Live 3D star-chart of Bonjour/mDNS services pulsing across your local LAN.
26. **Punchcard**: Interactive visualizer converting shell history or JSON schemas into physical Hollerith-style strips.
27. **Microtome**: Slice binary executables (`Mach-O`, `MetalLib`, `PDF`) into physical cross-section layers with interactive scrubbing.

### Angle E — A strange use of a sensor or Mac subsystem
28. **Lid Angle Instrument**: Musical drone/theremin driven by the MacBook hinge angle sensor.
29. **Colorimetry**: Live Display P3 vs sRGB gamut-slice explorer built from your actual display ICC profile.
30. **Clipboard Diff Lens**: Wait — excluded (clipboard manager adjacency). Skipped.
31. **Keychron Scope**: USB HID polling-rate & debounce jitter oscilloscope for mechanical keyboards.
32. **Metal Memory Map**: Interactive 2D floorplan of unified memory pages across active GPU heaps.
33. **Symlink Loom**: Interactive topological tangle-resolver for Homebrew, Python, and Conda environments on macOS.
34. **Packet Seismograph**: Live low-overhead seismic drum scrolling latency spikes to local LAN & inference servers (`localhost`, Tailscale).

---

## 2. Shortlist of 8 & Verification Searches (64 Searches Total)

Each shortlisted idea was tested with **8 differently worded searches** spanning the web, Mac App Store, GitHub, Product Hunt, Hacker News, Reddit, and Setapp.

### 1. Codebase Zoomable Map + Git Churn (`Drafting Table`) — **DROPPED**
- **Searches run (8)**: `macOS app visualize entire codebase as map zoomable syntax highlighted GitHub`; `native Mac app codebase treemap git churn heatmap Metal`; `"codebase visualization" macOS app Product Hunt OR "Hacker News"`; `Mac App Store app visualize git repository code map files`; `reddit macapps OR programming visualize entire codebase map zoomable`; `Setapp codebase visualization git history map`; `GPU rendered zoomable source code map viewer macOS`; `CodeSee OR Gource OR CodeCity native macOS alternative`.
- **Closest existing products**:
  - [CodeCharta](https://codecharta.com/) (macOS desktop app mapping directory structures & git churn as 2D/3D treemap cities)
  - [Repowise](https://www.reddit.com/r/foss/comments/) (open-source local zoomable map from modules down to call graphs)
  - [Nodeway](https://nodeway.app/) (macOS Apple Silicon local codebase map)
  - [Gource](https://gource.io/) (animated git history tree)
- **Verdict**: Core experience already exists across desktop & open-source tools. Dropped.

### 2. LLM Token Stream Oscilloscope (`Token Oscilloscope`) — **DROPPED**
- **Searches run (8)**: `LLM token stream oscilloscope latency logprobs visualizer macOS app GitHub`; `Mac App Store LLM latency benchmark oscilloscope token stream visualizer`; `"token" "oscilloscope" OR "waveform" LLM latency logprobs Product Hunt OR "Hacker News"`; `reddit LocalLLaMA OR MachineLearning visualize LLM token latency jitter logprobs real time`; `native macOS app compare LLM endpoints streaming TTFT inter-token latency logprobs`; `Setapp LLM latency monitor token stream profiler`; `realtime logprob entropy perplexity visualizer streaming LLM desktop app`; `Metal GPU oscilloscope LLM API streaming telemetry Mac app`.
- **Closest existing products**:
  - [Anubis OSS / Pro](https://github.com/...) (native SwiftUI macOS Apple Silicon LLM benchmark app with live TTFT, tok/s, `IOReport` GPU telemetry)
  - [pioborgelt/llm-oscilloscope](https://github.com/pioborgelt/llm-oscilloscope) (explicit oscilloscope waveform for LLM token signals)
  - [Xombie2000/lm-speed-monitor](https://www.reddit.com/r/LocalLLaMA/) (native SwiftUI macOS live tok/s stream monitor)
  - [Blubern/llm-logprob-demo](https://github.com/Blubern/llm-logprob-demo) (token logprob confidence visualizer)
- **Verdict**: Too close to existing native SwiftUI benchmarking & token-stream telemetry apps (`Anubis OSS`, `lm-speed-monitor`). Dropped.

### 3. Blind A/B Elo Image Light Table (`Darkroom`) — **DROPPED**
- **Searches run (8)**: `native macOS app blind A/B Elo ranking image comparison light table GitHub`; `Mac App Store blind A/B image Elo ranking photo comparison loupe`; `"blind A/B" OR "Elo" image comparison desktop app macOS Product Hunt OR "Hacker News"`; `reddit StableDiffusion OR macapps local image Elo ranking blind comparison tool Mac`; `synchronized loupe pixel diff AI image metadata ComfyUI macOS native app`; `Setapp image comparison loupe blind ranking darkroom light table`; `local desktop app Elo tournament rank AI generated images photos macOS`; `ImageMagick OR PhotoSweeper OR Eagle alternative blind A/B Elo pairwise image ranking Mac`.
- **Closest existing products**:
  - [Kura](https://github.com/onlaj/Kura) (open-source macOS/Windows blind A/B Elo image & video ranker hiding filenames)
  - [QuentinWach/image-ranker](https://github.com/QuentinWach/image-ranker) (local blind A/B TrueSkill/Elo ranker for AI images)
  - [Image MetaHub](https://imagemetahub.com/) (ComfyUI metadata + side-by-side image comparison)
- **Verdict**: `Kura` already delivers the blind A/B Elo desktop experience on macOS. Dropped.

### 4. Local Semantic Folder Map (`Tidepool`) — **DROPPED**
- **Searches run (8)**: `native macOS app semantic map local folder files embeddings UMAP topographic GitHub`; `Mac App Store semantic file map visualizer local documents embeddings cluster`; `"topographic map" OR "terrain map" local files documents embeddings macOS app`; `Nomic Atlas local native macOS desktop alternative offline folder documents`; `reddit macapps OR LocalLLaMA visualize local documents folder as semantic map embeddings Mac`; `Product Hunt OR "Hacker News" semantic map local files folder macOS app`; `Setapp semantic document map embeddings visualizer local files`; `Metal GPU force directed semantic cluster map local files NLEmbedding macOS`.
- **Closest existing products**:
  - [omni-macos (`hanxiao/omni-macos`)](https://github.com/hanxiao/omni-macos) (native macOS offline MLX app with `File > Visualize` UMAP semantic folder map)
  - [Apple Embedding Atlas](https://github.com/apple/embedding-atlas) (WebGPU density-contour topographic embedding cluster map)
  - [Digger Solo](https://www.reddit.com/r/macapps/) (macOS local semantic data maps for files)
- **Verdict**: Exact core idea already exists natively in `omni-macos` and Apple's `Embedding Atlas`. Dropped.

### 5. SwiftUI Spring Physics & Phase Space Lab (`Pendulum`) — **DROPPED**
- **Searches run (8)**: `native macOS app SwiftUI spring animation physics playground designer phase space GitHub`; `Mac App Store SwiftUI spring animation curve editor physics playground`; `"spring" animation physics lab OR studio macOS app Product Hunt OR "Hacker News"`; `reddit iOSProgramming OR SwiftUI macOS app test design spring animations export Swift code`; `interactive interruptible spring animation tool macOS SwiftUI code generator`; `Setapp spring animation designer SwiftUI easing curve tool`; `Judo OR Framer OR Rive OR Kite Compositor alternative native SwiftUI spring physics macOS`; `macOS app compare spring animation parameters mass stiffness damping bounce 120Hz`.
- **Closest existing products**:
  - [SpringUI](https://sketch2react.io/) (native Mac App Store app for SwiftUI spring physics tweaking & code export)
  - [Dev Motion Lab](https://apps.apple.com/) (Mac App Store SwiftUI animation playground)
  - [SwiftAnimPlayground](https://github.com/josejacas/SwiftAnimPlayground) (open-source macOS SwiftUI spring comparison playground)
  - [Filip.design Spring Visualizer](https://filip.design/)
- **Verdict**: Crowded niche with multiple Mac App Store apps already covering SwiftUI spring editing. Dropped.

### 6. Regex NFA/DFA & Backtracking Heatmap Debugger (`Railroad`) — **DROPPED**
- **Searches run (8)**: `native macOS app regex finite state machine NFA DFA visualizer backtracking GitHub`; `Mac App Store regex debugger visualizer Swift RegexBuilder`; `"regex" visualizer backtracking heatmap macOS native app Product Hunt OR "Hacker News"`; `reddit macapps OR programming native macOS regex tester visualizer state machine`; `Setapp regex debugger tester visualizer Mac`; `Regex101 native macOS desktop alternative Swift RegexBuilder`; `interactive NFA DFA state machine regex stepper macOS app`; `ReDoS catastrophic backtracking visual profiler macOS app`.
- **Closest existing products**:
  - [RegexPilot](https://regexpilot.com/) (native macOS visual AST railroad diagram editor with real language runtimes)
  - [Regex101 Desktop App](https://regex101.com/) (offline desktop app with railroad diagrams & step debugger)
  - [Expressions on Setapp](https://setapp.com/apps/expressions)
  - [RegExp by Loshadki](https://apps.apple.com/) (Mac App Store with Swift Regex support)
- **Verdict**: Crowded market; better styling or a heatmap does not make a regex tester fundamentally new. Dropped.

### 7. Physical-Modeling UI Sound & Haptic Foundry (`Detent`) — **SURVIVOR B**
- **Searches run (8)**: `native macOS app design UI sound effects physical modeling Core Haptics AHAP GitHub`; `Mac App Store UI sound effect designer micro interaction audio haptic AHAP`; `"AHAP" Core Haptics editor designer macOS app Product Hunt OR "Hacker News"`; `reddit iOSProgramming OR SwiftUI macOS app design UI sounds haptics AHAP export`; `Setapp UI sound effects generator physical modeling synthesizer Mac`; `modal synthesis UI sound design app macOS glass aluminum click chime`; `sfxr OR jsfxr alternative for modern Apple UI sounds macOS native app`; `macOS app synchronize sound effects with haptic feedback test on UI controls`.
- **Closest existing products**:
  - [Haptrix](https://haptrix.com/) / [Haptic Forge](https://hobbysoft.pro/) / [Haptiq](https://github.com/thisIsTheFoxe/Haptiq) — timeline `.ahap` editors (no modal physical-modeling synthesis for UI clicks)
  - [MJSFX](https://mjsfx.app/) — modern procedural SFX studio (no Core Haptics / SwiftUI micro-interaction testbench)
  - [Matter](https://incompetech.com/) — browser/AU modal synthesis plugin (music plugin, not UI sound + haptic foundry)
- **Verdict**: **No equivalent found** combining modal synthesis + synchronized haptic/SwiftUI testbench + `.ahap`/Swift export in one native macOS app. Kept as Survivor B.

### 8. Zero-Copy Metal X-Ray for Local AI Models (`Marrow`) — **SURVIVOR A (WINNER)**
- **Searches run (8)**: `native macOS app inspect GGUF safetensors model weights architecture GitHub`; `Mac App Store GGUF viewer OR safetensors inspector OR MLX model inspector`; `"GGUF" inspector OR visualizer macOS app Product Hunt OR "Hacker News"`; `Apple Silicon unified memory LLM KV cache calculator visualizer macOS app`; `reddit LocalLLaMA macOS app inspect GGUF model layers weights memory`; `Netron alternative for GGUF safetensors LLM weights macOS`; `GUI app inspect Hugging Face cache MLX models quantization macOS`; `Setapp LLM model inspector GGUF memory calculator`.
- **Closest existing products**:
  - [VRAMFit](https://apps.apple.com/) — Mac App Store memory/KV calculator only (does **not** open `.gguf`/`.safetensors` files or render weight matrices)
  - [safetensors_explorer](https://github.com/EricLBuehler/safetensors_explorer) — Rust CLI text tree of tensor names/shapes (no Metal visualization, no dequantization, no memory floorplan, no quant diff)
  - [gguf-inspect](https://github.com/ggml-org/gguf-inspect) — CLI metadata dumper
  - [Yellorn](https://yellorn.com/) / [Meetrix](https://meetrix.io/) / [gekro](https://gekro.com/) — browser header-only JSON/table readers (never dequantize actual weights, never render matrices on GPU, no quantization diffing)
  - [LLM Radar](https://www.reddit.com/r/LocalLLaMA/) — menu-bar monitor of already-loaded runtimes (not a static model-file X-ray)
  - [gguf-visualizer](https://github.com/) — experimental Three.js web point-cloud demo (not a native macOS tool, no real block dequantization, no unified memory floorplan, no quant diff)
- **How Marrow differs fundamentally**:
  1. **Real zero-copy `mmap` + Metal 4 GPU dequantization**: Actually decodes real quantized blocks (`Q4_K`, `Q6_K`, `Q8_0`, `Q4_0`, `F16`, `BF16`, `F32`, MLX packed 4-bit/8-bit) into interactive 120Hz weight-matrix heatmaps and outlier-channel seismographs without loading multi-GB files into RAM.
  2. **Unified Memory Floorplan for *your exact Mac***: Combines exact parsed tensor sizes with `sysctl hw.memsize` and `MTLDevice.recommendedMaxWorkingSetSize` to render a live proportional Apple Silicon RAM slab (weights + KV cache + scratch + OS headroom) and MoE-aware bandwidth tok/s estimate.
  3. **Side-by-side Quantization Diff**: Aligns matching tensors between two quantizations (e.g. `Q4_K_M` vs `F16`) to compute real `SQNR (dB)`, `cosine similarity`, `max abs error`, overlaid histograms, and a Metal `|W_A - W_B|` delta heatmap.
- **Verdict**: **No equivalent found** combining real block-level Metal weight X-ray + outlier channel seismograph + Apple Silicon Unified Memory floorplan + quantization diffing in one native macOS app.

---

## 3. Prototype Comparison & Final Selection

| Criterion | Prototype A: **Marrow** | Prototype B: **Detent** |
|---|---|---|
| Prototype result | 0.16 ms zero-copy `mmap` + GGUF v3 parse + `Q8_0` dequant; 5.10 ms cold Metal compute on Apple M4 Pro; 64 GiB RAM / 51 GiB working set readback; crisp heatmap PNG verified visually | 5,760 samples @ 48 kHz synthesized in <10 ms; peak 0.8852; valid `.wav` + `.ahap` JSON written |
| "Wait, how does this not exist?" | **Very high** — every Mac+AI user downloads 4–40 GB GGUF/MLX files and treats them as opaque black boxes | Medium-high — appeals primarily to indie Apple UI designers |
| Mac-exclusive advantage | **Exceptional** — Apple Silicon Unified Memory (`mmap` + `.storageModeShared` Metal 4), exact `recommendedMaxWorkingSetSize`, local MLX/GGUF culture | Good — audio + Force Touch trackpad, though Core Haptics `.ahap` itself targets iPhone |
| Next-week utility | **High** — open before downloading/loading a model to check fit, KV cache cliff, outlier layers, and quant loss | Niche — opened only when tuning a new app's sound palette |
| Unattended verifiability | **100%** — every visual, numeric, and shader claim is directly inspectable via screenshots and unit tests | Partial — cannot hear speaker fidelity or feel Force Touch haptics unattended |

**Winner: `Marrow`.**
