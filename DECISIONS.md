# DECISIONS — Marrow

Architectural, product, and design decisions recorded as they are made.

## 2026-12-25 — Commit to `Marrow` over `Detent`
- **Decision**: Build `Marrow` — a native macOS zero-copy `mmap` + Metal 4 X-ray for local AI models (`.gguf`, `.safetensors`, MLX directories).
- **Rationale**: Both survivors passed uniqueness verification (no equivalent found) and technical prototyping. `Marrow` wins decisively on visual impact within 10 seconds, next-week utility for Mac+AI developers, deep reliance on Apple Silicon Unified Memory + Metal 4, and complete unattended verifiability (real visuals, real binary math, zero audio/trackpad blindspots).

## 2026-12-25 — Zero Third-Party Dependencies & No `FoundationModels`
- **Decision**: Use strictly Apple frameworks (`SwiftUI`, `AppKit`, `Metal`, `MetalKit`, `Accelerate`, `UniformTypeIdentifiers`, `CoreGraphics`, `ImageIO`, `Darwin`) with Swift 6.4 strict concurrency.
- **Rationale**: Matches `~/Programming/Swift/AGENTS.md` convention (`Hanzi`), keeps builds fast and reproducible, and avoids relying on `FoundationModels` which preflight reported as `unavailable(deviceNotEligible)` on this machine.

## 2026-12-25 — Real Compact Specimens Generated on First Launch
- **Decision**: On first launch, `SpecimenGenerator` writes three genuine, compact binary model specimens to `~/Library/Application Support/Marrow/Specimens/`:
  1. `Qwen3-Demo-Q4_K_M.gguf` (real GGUF v3, 8 layers, GQA 32Q/8KV, mixed `Q4_K` / `Q8_0` / `F16`, deliberate outlier channels in Layer 4 `ffn_down` and Layer 7 `attn_v`).
  2. `Qwen3-Demo-F16.gguf` (matching F16 reference so Quant Diff computes real `SQNR`, cosine similarity, and delta heatmaps out of the box).
  3. `NanoMoE-MLX-4bit/` (real SafeTensors + `config.json` with 8 experts / 2 active + MLX 4-bit packed weights + scales/biases).
- **Rationale**: Zero fake data posing as real — every byte rendered in the first-launch experience flows through the exact same POSIX `mmap`, parser, dequantizer, Accelerate analytics, and Metal shader pipeline as a 40 GB user model. A subtle, dismissible specimen banner explicitly labels it as a bundled specimen.

## 2026-12-25 — In-App Capture Harness for Unattended Verification
- **Decision**: Because `screencapture -x` fails with `could not create image from display` when the display is asleep/locked, add a lightweight debug/test harness (`--capture-suite <dir>`) that renders the live AppKit window (and explicitly composites the live Metal drawable / offscreen render target) into high-res PNGs.
- **Rationale**: Ensures every visual round captures the true running app cleanly, without blank Metal views or reliance on an awake display.

## 2026-12-25 — Xcode 27 JSON `project.xcproj` Format
- **Decision**: Use `project.xcproj` (not `project.pbxproj`, no XcodeGen), local SwiftPM package `MarrowCore`, `Config/Signing.xcconfig` with gitignored `Config/Local.xcconfig` symlink, and a conditional `Inject Git Version` script phase.
- **Rationale**: Matches fleet conventions in `~/Programming/Swift/AGENTS.md` and `~/Programming/Swift/hanzi/AGENTS.md`.
