# PROGRESS — Marrow

Last updated: 2026-12-25

## Completed

### Preflight
- **Xcode**: Xcode 27.3 (Build 27C47), Swift 6.4.4 (`arm64-apple-macosx27.4.0`)
- **macOS**: 27.4 (Build 26D5036l), Apple M4 Pro (20-core GPU, Metal 4), 64 GiB Unified Memory (51 GiB `recommendedMaxWorkingSetSize`)
- **Display**: DELL U3425WE, 3440 × 1440 @ 120.00 Hz
- **Disk**: 459 GiB available on `/System/Volumes/Data`
- **Tools**: `xcprojformatter`, `xcodeproj` CLI, `swiftpm2xcproj`, `git`, `osascript`, `screencapture`, `python3`, `sips`, `iconutil`, `/Users/vds/Config/Local.xcconfig`
- **Permissions**: `AXIsProcessTrusted: true`, `CGPreflightScreenCaptureAccess: true`
- **FoundationModels**: `unavailable(deviceNotEligible)` — do NOT depend on `FoundationModels`
- **Screenshot workaround**: `screencapture -x` returns `could not create image from display` (display is likely asleep/locked while unattended). Workaround: build an in-app live-window & Metal-layer PNG capture harness (`--capture-suite <dir>`) using AppKit view caching + direct Metal offscreen/drawable readback so every state, appearance, window size, and animation sequence is captured cleanly and inspected visually.
- **Workspace conventions**: Verified `~/Programming/Swift/AGENTS.md` and `~/Programming/Swift/hanzi/AGENTS.md` (Swift 6.4 strict concurrency, zero third-party deps, local SwiftPM `MarrowCore`, Xcode 27 JSON `project.xcproj`, `Config/Signing.xcconfig`, conditional `Inject Git Version` phase, Swift Testing, SwiftUI 27 specialist guidelines).

### Phase 1: Invent, Prove Uniqueness & Prototype
- Brainstormed 34 raw ideas across 5 distinct starting angles.
- Shortlisted 8 candidates; ran 64 web searches (8 per candidate) across Web, Mac App Store, GitHub, Product Hunt, Hacker News, Reddit, and Setapp.
- Eliminated 6 crowded ideas (`CodeCharta`/`Repowise`, `Anubis OSS`, `Kura`, `hanxiao/omni-macos`, `SpringUI`, `RegexPilot`).
- Built and executed both survivor prototypes:
  - **Prototype A (`marrow_proto`)**: Zero-copy `mmap` GGUF v3 parse + `Q8_0` dequant in **0.16 ms**, Metal compute heatmap on Apple M4 Pro in **5.10 ms** cold, host RAM **64 GiB / 51 GiB GPU working set**, real 32K FP16 KV-cache math (4.00 GiB). Output PNG visually verified.
  - **Prototype B (`detent_proto`)**: Modal synthesis aluminum click (5,760 samples @ 48 kHz, peak 0.8852, `.wav` + `.ahap` JSON).
- **Committed to `Marrow`**. Recorded full evidence in `UNIQUENESS.md` and rationale in `DECISIONS.md`.
- Initialized local git repository at `~/Programming/Swift/Marrow/` with `Config/Signing.xcconfig`, gitignored `Config/Local.xcconfig` symlink, and `.gitignore`.

## Next
- Phase 2: Write `DESIGN.md`, render 3 distinct visual direction mockups, pick and refine the strongest, generate bespoke macOS Dock app icon (`Assets.xcassets/AppIcon.appiconset/` + `docs/assets/AppIcon-1024.png`).
- Phase 3: Build `Package.swift`, `MarrowCore`, `MarrowMac` (Metal 4 Weight X-Ray, Unified Memory Floorplan, Quant Diff, Metadata Inspector, Specimens, Local Cache Discovery), and `Marrow.xcodeproj/project.xcproj`.
- Phase 4: Automated Swift Testing + mutation check + 5 full visual/interactive polish rounds + clean rebuild.

## Known Issues
- None yet.
