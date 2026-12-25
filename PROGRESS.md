# PROGRESS — Marrow

Last updated: 2026-12-25 (FINAL — ALL DELIVERABLES COMPLETE)

## Completed

### Preflight
- Xcode 27.3 (Build 27C47), Swift 6.4.4, macOS 27.4, Apple M4 Pro (20-core GPU, Metal 4), 64 GiB Unified Memory (51.84 GiB `recommendedMaxWorkingSetSize`), 459 GiB free disk.
- Verified `xcprojformatter`, `xcodeproj` CLI, `swiftpm2xcproj`, `git`, `osascript`, `sips`, `iconutil`, `/Users/vds/Config/Local.xcconfig`.
- `AXIsProcessTrusted: true`, `CGPreflightScreenCaptureAccess: true`.
- `FoundationModels` unavailable on host (`deviceNotEligible`) — not used.
- `screencapture -x` returned `could not create image from display` (asleep/locked display); solved cleanly with built-in `--capture-suite` harness compositing live AppKit view + Metal render target.

### Phase 1: Invent, Prove Uniqueness & Prototype
- 34 raw ideas → 8 shortlisted → 64 web searches across Web, Mac App Store, GitHub, Product Hunt, Hacker News, Reddit, Setapp → 6 eliminated → 2 survivors (`Marrow`, `Detent`) prototyped & run.
- Committed to `Marrow`. Documented in `UNIQUENESS.md` & `DECISIONS.md`. Commit `86eb315`.

### Phase 2: Design & App Icon
- Rendered 3 distinct 1280×820 visual direction mockups (`docs/design/direction_{1,2,3}_*.png`), selected Precision Metrology (Dark Anodized Graphite + Light Archival Paper + optical reticle corners).
- Designed & rendered bespoke 1024×1024 anodized-graphite Dock icon with all macOS `.appiconset` sizes (`docs/assets/AppIcon-1024.png`).
- Wrote `DESIGN.md`. Commit `b74e8de`.

### Phase 3: Build
- Built `Package.swift`, `MarrowCore` (10 source files: `BinaryMappedFile`, `ModelTypes`, `GGUFParser`, `SafeTensorsParser`, `TensorDequantizer`, `WeightAnalytics`, `MemoryFloorplanEngine`, `ModelDiscovery`, `SpecimenGenerator`, `ReportExporter`).
- Built `MarrowMac` (11 source files + `WeightHeatmap.metal` + `Info.plist` + `Assets.xcassets`).
- Created canonical Xcode 27 JSON `Marrow.xcodeproj/project.xcproj` (formatted via `xcprojformatter --update`), `Config/Signing.xcconfig`, gitignored `Config/Local.xcconfig` symlink, conditional `Inject Git Version` build phase. Commit `106ddfc`.

### Phase 4: Test, Fix & Polish (5 Full Rounds)
- **Round 1**: Caught and fixed Metal Y-coordinate flip in capture harness, replaced `.inspector` with docked trailing panel matching anodized-graphite/archival-paper theme, fixed MLX default tensor selection, fixed `MLX_4BIT` label wrapping, added `ScrollViewReader` auto-scroll, fixed tiny-window wrapping & dedicated 26pt instrument status bar. Commit `f4e553b`.
- **Round 2**: Expanded Swift Testing suite to 12 tests (including 1,000-tensor GGUF in **28 ms**, multi-shard SafeTensors + missing-shard error, `Q4_K`/`Q6_K` round-trips, sliding window KV cap). Mutation check (`Double(2)` → `Double(1)`) caught and restored cleanly.
- **Round 3 (Demanding Apple Designer 10-point Audit)**: Fixed all 10 details (in-canvas `X-Ray ⌘1 · Memory ⌘2 · Diff ⌘3` switcher, seismograph threshold line & padding, Layer Spine copper promotion dots, deeper Light Mode copper/cobalt shader curve, Floorplan pill markers & `FREE` cavity label, specimen honesty label, Quant Diff compact swatches & Inferno legend bar, sidebar truncation & badge, Chat Template `Copy` button, tiny-window header polish).
- **Round 4 (First-Time User Audit)**: Added plain-English tooltips on all technical metrics, visible `⌘1`/`⌘2`/`⌘3` hints, Layer Spine color legend tooltip, and both specimen buttons in the empty state.
- **Round 5 (Final Regression & Stress Sweep)**: Captured all 16 final PNGs (Dark, Light, Outlier Spotlight, Zoomed Cells, Floorplan Comfortable/Exceeds, Quant Diff, MLX MoE Viridis, Empty, Error, Tiny 760×552, Huge 1680×1020, 4 animation frames). Stress check: `before=178.6 MB, after_10x_switch=178.8 MB` (+0.2 MB). Zero open bugs or visual flaws.

### Phase 5: Final Delivery
- Curated final screenshots copied into `docs/screenshots/`.
- Clean Release build (`xcodebuild clean build`), `codesign --verify --deep --strict`, `swift test`, plist version check, and launch smoke check verified.
- `README.md`, `ISSUES.md`, `PROGRESS.md`, `DESIGN.md`, `UNIQUENESS.md`, `DECISIONS.md` all complete and committed.

## Known Issues
- None. See `README.md` ("Weaknesses & Known Limits") for honest scope limits (`Q2_K`/`Q3_K`/`Q5_K`/`IQ*` display metadata only, 256×256 strided preview cap, first-order bandwidth tok/s estimate).
