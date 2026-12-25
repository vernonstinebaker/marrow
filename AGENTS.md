# AGENTS.md — Marrow

Guidance for AI coding agents working on `Marrow` (`git@orangepi:vds/marrow.git`).

A native macOS app built with Swift 6.4, SwiftUI, AppKit, Accelerate, and Metal 4 that maps local AI model files (`.gguf`, `.safetensors`, and MLX directories) zero-copy via POSIX `mmap` to render live quantized weight-matrix X-rays, outlier-channel seismographs, Apple Silicon unified memory floorplans, and side-by-side quantization diffs. Inherits shared workspace rules from `../AGENTS.md`.

## Repository Layout

- `Package.swift` — Local SwiftPM package exposing library target `MarrowCore` and Swift Testing target `MarrowCoreTests` (zero third-party dependencies).
- `Sources/MarrowCore/` — Platform-clean core engine:
  - `BinaryMappedFile.swift` — Safe read-only POSIX `mmap` wrapper with bounds-checked readers and typed `MarrowError`.
  - `ModelTypes.swift` — Shared value types (`ModelDocument`, `TensorDescriptor`, `TensorDType`, `ModelArchitecture`, `LayerSummary`, `QuantRecipeRow`, `ByteFormat`).
  - `GGUFParser.swift` — GGUF v2/v3 header, metadata, and tensor table parser.
  - `SafeTensorsParser.swift` — Single-file, multi-shard (`model.safetensors.index.json`), and MLX (`config.json` quantization metadata) parser + unified `ModelLoader`.
  - `TensorDequantizer.swift` — Direct zero-copy block decoders for `F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_K`, `Q6_K`, and MLX affine 4-bit/8-bit packed weights.
  - `WeightAnalytics.swift` — `Accelerate`/`vDSP` tensor statistics, median-based outlier channel detection, histograms, and `TensorDiffResult` (`SQNR`, cosine similarity, `RMSE`, `max |ΔW|`).
  - `MemoryFloorplanEngine.swift` — Host Mac `sysctl hw.memsize` + `MTLDevice.recommendedMaxWorkingSetSize` introspection, KV-cache math (with sliding-window support), MoE-aware decode throughput estimate, and Apple Silicon catalog.
  - `ModelDiscovery.swift` — Read-only discovery of local LM Studio, Hugging Face Hub, and Ollama model caches.
  - `SpecimenGenerator.swift` — Generates three compact, genuine binary specimens into `Application Support/Marrow/Specimens/` on first launch.
  - `ReportExporter.swift` — Markdown and JSON report generation.
- `Sources/MarrowMac/` — macOS app target (`Marrow.app`):
  - `WeightHeatmap.metal` / `MetalHeatmapView.swift` — Metal 4 fragment shader with 4 scientific colormaps, optical reticle corners, zoomed cell gridlines, live crosshair probing, and offscreen snapshot readback.
  - `MarrowStore.swift` — `@MainActor @Observable` application state (no `ObservableObject`), Undo/Redo floorplan updates, and preference persistence.
  - `MarrowTheme.swift` — Precision Metrology adaptive color tokens (Dark Anodized Graphite / Light Archival Paper).
  - `MarrowWindowView.swift`, `MarrowSidebarView.swift`, `MarrowInspectorView.swift`, `WeightXRayView.swift`, `MemoryFloorplanView.swift`, `QuantDiffView.swift`.
  - `MarrowApp.swift` — `@main` entry point, native `CommandGroup` menus, keyboard shortcuts, and `--capture-suite <dir>` verification harness.
- `Tests/MarrowCoreTests/` — Swift Testing suite (`@Suite`, `@Test`, `#expect`).
- `Marrow.xcodeproj/project.xcproj` — Xcode 27 JSON project format referencing `.` as a local SwiftPM package.

## Key Conventions

- **Xcode project format**: `project.xcproj` JSON only (never `project.pbxproj`, never XcodeGen). Format with `"$(xcrun --find xcprojformatter)" --update Marrow.xcodeproj` after edits.
- **Signing**: `Config/Signing.xcconfig` contains only `#include? "Local.xcconfig"`; `Config/Local.xcconfig` is a gitignored symlink to `/Users/vds/Config/Local.xcconfig`. Never commit `DEVELOPMENT_TEAM`.
- **Versioning**: Conditional `Inject Git Version` build phase writes `CFBundleShortVersionString` (`YYYY.M.D`), `CFBundleVersion` (`YYYYMMDDNN`), and `GitCommit` (short hash) only when values change so the CodeSign seal stays valid.
- **No `FoundationModels` dependency**: Runs fully offline without accounts or API keys.
- **Testing**: Swift Testing (`@Suite`, `@Test`, `#expect`). Keep behavioral invariants guarded with mutation checks (break the invariant on purpose, verify tests fail, then restore).
- **Source of truth**: Gitea (`git@orangepi:vds/marrow.git`) is the source of truth; GitHub (`vernonstinebaker/marrow`) is a push mirror (`sync_on_commit`). Push day-to-day commits to Gitea (`origin`) only.

## Common Commands

```bash
# Run core tests
swift test

# Clean Release build
xcodebuild -project Marrow.xcodeproj -scheme MarrowMac -configuration Release -derivedDataPath build/DerivedData clean build

# Verify CodeSign seal
codesign --verify --deep --strict build/DerivedData/Build/Products/Release/Marrow.app

# Capture verification screenshots
build/DerivedData/Build/Products/Release/Marrow.app/Contents/MacOS/Marrow --capture-suite /tmp/marrow-shots
```
