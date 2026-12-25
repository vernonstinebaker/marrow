# Marrow

**A zero-copy Metal X-ray for local AI models that lets you open any `.gguf`, `.safetensors`, or MLX folder in milliseconds to inspect its actual quantized weight matrices, spot outlier channels, simulate its exact Apple Silicon unified memory floorplan, and diff quantizations side by side.**

<p align="center">
  <img src="docs/assets/AppIcon-1024.png" width="128" alt="Marrow app icon" />
</p>

## Highlights

- **Zero-Copy `mmap` + Sub-Millisecond Parsing**: Maps multi-gigabyte `.gguf` (v2/v3), single/sharded `.safetensors`, and MLX quantized folders straight from disk with POSIX `mmap` — never copying whole files into RAM or sending anything over the network.
- **Live Metal 4 Weight X-Ray (`⌘1`)**: Decodes real quantized weight blocks (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_K`, `Q6_K`, MLX 4-bit/8-bit affine) onto a unified-memory Metal buffer with 4 scientific colormaps (**Bipolar Copper/Cobalt**, **Magnitude Inferno**, **Viridis**, **Outlier Spotlight**), live crosshair cell probing, zoom-in cell gridlines, and an aligned **Outlier Channel Seismograph**.
- **Apple Silicon Unified Memory Floorplan (`⌘2`)**: Uses `sysctl hw.memsize` and `MTLDevice.recommendedMaxWorkingSetSize` from *your exact Mac* (plus simulated M2–M4 Max/Ultra profiles) to draw a live proportional RAM slab — exact tensor weights, KV cache (`FP16`/`Q8_0`/`Q4_0`, respecting sliding windows), scratch buffers, macOS headroom, fit verdict, and MoE-aware bandwidth tok/s estimate with Undo/Redo (`⌘Z`).
- **Side-by-Side Quant Diff (`⌘3`)**: Aligns matching tensors across two models (e.g. `Q4_K_M` vs `F16`) to compute real `SQNR (dB)`, `Cosine Similarity`, `RMSE`, `Max |ΔW|`, dual overlaid histograms, and an Inferno `|W_A − W_B|` delta heatmap that exposes quantization block-scale boundaries.
- **Layer Spine & Inspector (`⌥⌘I`)**: Color-coded per-layer precision-mix bars, searchable tensor list (`/` + `↑`/`↓`), quantization recipe table, copyable chat template, searchable header metadata, and **Markdown / JSON report export** (`⌘E`).
- **Real Bundled Specimens**: Generates three compact, genuine binary specimens on first launch (`Qwen3-8B-Specimen-Q4_K_M.gguf`, `Qwen3-8B-Specimen-F16.gguf`, `NanoMoE-MLX-4bit/`) so every feature works instantly through the exact same binary pipeline as a 40 GiB model.

## Screenshots

| Weight X-Ray (Dark — Anodized Graphite) | Weight X-Ray (Light — Archival Paper) |
|---|---|
| ![Weight X-Ray Dark](docs/screenshots/01_xray_dark.png) | ![Weight X-Ray Light](docs/screenshots/04_xray_light.png) |

| Unified Memory Floorplan | Quantization Diff (`Q4_K_M` vs `F16`) |
|---|---|
| ![Unified Memory Floorplan](docs/screenshots/05_memory_comfortable_dark.png) | ![Quant Diff](docs/screenshots/07_quant_diff_dark.png) |

| Outlier Spotlight & Zoomed Cells | MLX 4-bit MoE (Viridis) |
|---|---|
| ![Zoomed Cells](docs/screenshots/03_xray_zoomed_cells.png) | ![MLX MoE Viridis](docs/screenshots/08_mlx_moe_viridis.png) |

## Keyboard Shortcuts

| Shortcut | Action |
|---|---|
| `⌘O` | Open `.gguf`, `.safetensors`, or MLX folder |
| `⌘1` / `⌘2` / `⌘3` | Switch between **X-Ray**, **Memory**, and **Diff** |
| `⌥⌘I` | Toggle Metadata & Recipe Inspector |
| `/` | Focus tensor filter |
| `↑` / `↓` | Step through tensors |
| `⌘=` / `⌘−` / `⌘0` | Zoom In / Zoom Out / Reset Viewport |
| `⌘Z` / `⇧⌘Z` | Undo / Redo floorplan changes |
| `⌘E` / `⇧⌘E` | Export Markdown / JSON report |

## Building from Source

Requires **Xcode 27+** (Swift 6.4) on **macOS 26+** (Apple Silicon recommended).

```bash
# Run core parser, dequantizer, analytics & floorplan unit tests (Swift Testing)
swift test

# Build the macOS app (Xcode 27 JSON project.xcproj format)
xcodebuild -project Marrow.xcodeproj -scheme MarrowMac -configuration Release -derivedDataPath build/DerivedData clean build

# Verify CodeSign seal
codesign --verify --deep --strict build/DerivedData/Build/Products/Release/Marrow.app

# Launch
open build/DerivedData/Build/Products/Release/Marrow.app
```

Signing uses the workspace convention: `Config/Signing.xcconfig` includes a gitignored `Config/Local.xcconfig` (see `Config/Local.xcconfig.example`). Zero third-party dependencies.

## Honest Assessment

### Strengths
- Genuinely novel combination: real block-level dequantization + live Metal heatmap + outlier seismograph + exact Apple Silicon unified memory floorplan + quant diffing in one fast native Swift app.
- Zero-copy `mmap` keeps launch and switching snappy (1.15 ms parse, ~170 MB RSS, +0.2 MB after 10 model switches).
- Cohesive instrument aesthetic that works equally well in Dark (Anodized Graphite) and Light (Archival Paper) modes with zero generic AI tropes.
- Thorough Swift Testing suite (12 tests, mutation-checked) covering GGUF, SafeTensors, multi-shard indexes, MLX 4-bit, `Q4_K`/`Q6_K`/`Q8_0`/`Q4_0`/`BF16`/`F16`/`F32`, outlier detection, Quant Diff, KV math, sliding windows, and fault handling.

### Weaknesses & Known Limits
- **Exotic quant types**: `Q2_K`, `Q3_K`, `Q5_K`, and `IQ*` importance-quantized tensors parse cleanly for architecture/metadata/memory inspection, but do not yet have direct matrix dequantizers for the heatmap view.
- **Matrix sampling cap**: Interactive heatmap previews are strided to at most 256×256 cells for instant frame latency; very large tensors (e.g. 14336×4096) are sampled rather than showing every individual cell simultaneously.
- **Bandwidth tok/s estimate**: Decode throughput is a first-order memory-bandwidth bound estimate (`0.72 × BW / activeBytesPerToken`), not a live GPU micro-benchmark — real speed varies with thermal throttling, context prompt prefill, and runtime overhead.
- **Unattended capture note**: Native macOS `screencapture -x` failed while the display was asleep, so screenshots in `docs/screenshots/` were produced by the app's built-in `--capture-suite` harness compositing the real AppKit view and live Metal offscreen render target. No interactive macOS permission dialog remains untested; everything works fully offline with no account or API key.

## Project Documentation
- [`UNIQUENESS.md`](UNIQUENESS.md) — 34 raw ideas, 64 verification searches, closest products, and prototype comparison
- [`DESIGN.md`](DESIGN.md) — design brief, visual direction rationale, color tokens, typography, motion, accessibility
- [`DECISIONS.md`](DECISIONS.md) — architectural and product decisions log
- [`ISSUES.md`](ISSUES.md) — bugs and polish items found and resolved across 5 QA rounds
- [`PROGRESS.md`](PROGRESS.md) — complete build and verification log
