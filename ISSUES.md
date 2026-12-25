# ISSUES — Marrow

Tracks every bug, visual flaw, and UX weakness discovered during Phase 4 polish rounds, with status and verification round.

## Round 1 — Initial Live App Capture Sweep

| ID | Severity | Area | Description | Status |
|---|---|---|---|---|
| R1-01 | High | CaptureHarness | Metal heatmap Y-coordinate inverted during `CGContext.draw` composite onto `content.cacheDisplay` bitmap (`content.isFlipped` mismatch), shifting the heatmap upward over the header/seismograph. | Fixed & verified (Round 1b) |
| R1-02 | High | Window / Inspector | SwiftUI `.inspector(isPresented:)` renders as a blank white 274px strip in `cacheDisplay` and breaks anodized-graphite surface continuity. Replace with an explicit docked trailing panel inside the detail `HStack` with 1px hairline divider. | Fixed & verified (Round 1b) |
| R1-03 | Medium | MLX Default Tensor | Opening `NanoMoE-MLX-4bit` picked `model.layers.0.mlp.down_proj.biases` (`[64 × 2]`) instead of a real weight matrix (`model.layers.3.mlp.down_proj.weight` `[64 × 128]`). | Fixed & verified (Round 1b) |
| R1-04 | Medium | Layer Spine | `MLX_4BIT` label wraps onto 2 lines (`MLX_4B` / `IT`) inside the 34pt trailing column. Add `TensorDType.shortLabel` (`MLX4`, `MLX8`) and enforce `.lineLimit(1)`. | Fixed & verified (Round 1b) |
| R1-05 | Medium | Sidebar UX | Active tensor (`blk.4.ffn_down.weight`) isn't auto-scrolled into view inside the sidebar tensor list on model load or arrow-key navigation. Wrap in `ScrollViewReader`. | Fixed & verified (Round 1b) |
| R1-06 | Medium | Weight X-Ray Footer & Tiny Window | `COMFORTABLE` wraps awkwardly (`COMFORTA`/`BLE`), `MetricReadout` labels wrap vertically at 760px width, and `specimenBanner` contains literal raw markdown backticks and wraps onto 2 lines. Move hover readout & legend into a crisp dedicated 26pt instrument status bar under the Metal frame, add `ViewThatFits`, and enforce `.lineLimit(1)`. | Fixed & verified (Round 1b) |
| R1-07 | Low | `MarrowCoreTests.swift` | Compiler warning: `var bfBytes` was never mutated. Changed to `let bfBytes`. | Fixed & verified (Round 1b) |
