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

## Round 2 — Stress, Edge Cases, Performance & Mutation Check

| ID | Severity | Area | Description | Status |
|---|---|---|---|---|
| R2-01 | Low | `MarrowCoreTests.swift` | `#expect(outQ6.allSatisfy(\.isFinite))` failed macro expansion (`rethrows` keypath). Changed to closure `{ $0.isFinite }`. | Fixed & verified (12/12 pass) |
| R2-02 | Info | Performance | 1,000-tensor GGUF v3 parsed in 28 ms (budget: <50 ms). Multi-shard SafeTensors + missing shard error + Q6_K/Q4_K round-trips + sliding window all green. | Verified |
| R2-03 | Info | Mutation Check | Mutated `MemoryFloorplanEngine` KV-cache factor `Double(2)` → `Double(1)`: `swift test` immediately caught and failed the test; restored cleanly. | Verified |

## Round 3 — Fresh-Eyes Review #1 (Demanding Apple Designer Audit)

| ID | Severity | Area | Description | Status |
|---|---|---|---|---|
| R3-01 | High | Navigation | Add crisp in-canvas instrument mode switcher (`X-Ray ⌘1 · Memory ⌘2 · Diff ⌘3`) so switching is immediately visible & effortless alongside toolbar/menu shortcuts. | Fixed & verified (Round 5) |
| R3-02 | Medium | Seismograph | Red outlier bars touch top edge; add breathing margin + subtle dashed threshold line. | Fixed & verified (Round 5) |
| R3-03 | Medium | Layer Spine | Show precision-mix tooltip + subtle copper dot marking layers with elevated Q8_0 promotion vs baseline. | Fixed & verified (Round 5) |
| R3-04 | Medium | Light Mode Metal | Deepen bipolar copper/cobalt saturation & gamma curve (`0.52`) in Light Mode so Archival Paper heatmaps have strong visual depth. | Fixed & verified (Round 5) |
| R3-05 | Medium | Floorplan Markers | Give `METAL BUDGET` and `RAM LIMIT` marker labels clean opaque backdrop pills and show `FREE` capacity readout inside empty RAM cavity. | Fixed & verified (Round 5) |
| R3-06 | Low | Floorplan Honesty | Label specimen weights explicitly with `(compact specimen)` when `model.isSpecimen == true`. | Fixed & verified (Round 5) |
| R3-07 | Medium | Quant Diff | Replace verbose histogram caption with crisp colored swatches (`■ A  ■ B`) and add a dedicated 26pt Inferno scale legend bar below the Metal diff canvas. | Fixed & verified (Round 5) |
| R3-08 | Low | Sidebar Picker | Adjust model name to `11pt` monospaced tail-truncation + source badge (`SPECIMEN` / `LOCAL`). | Fixed & verified (Round 5) |
| R3-09 | Low | Inspector | Add `Copy` button on Chat Template and extra breathing room below Header Metadata search field. | Fixed & verified (Round 5) |
| R3-10 | Low | Tiny Window | Keep `OUTLIER SEISMOGRAPH` title & tensor subline clean on 760px widths without awkward wrapping or cascading ellipses. | Fixed & verified (Round 5) |

## Round 4 — Fresh-Eyes Review #2 (First-Time User Audit)

| ID | Severity | Area | Description | Status |
|---|---|---|---|---|
| R4-01 | Low | Tooltips | Add concise plain-English tooltips on `SQNR`, `COSINE`, `RMSE`, `MAX |ΔW|`, `RMS`, `SPARSITY`, `OUTLIERS`, `MMAP`, and `bpw`. | Fixed & verified (Round 5) |
| R4-02 | Low | Discoverability | Display `⌘1`, `⌘2`, `⌘3` hints directly on the mode tabs. | Fixed & verified (Round 5) |
| R4-03 | Low | Legend Clarity | Add Layer Spine color-legend tooltip (`Blue = Q4, Copper = Q8, Teal = FP`). | Fixed & verified (Round 5) |
| R4-04 | Low | Empty State | Offer both **Qwen3 Q4_K_M** and **NanoMoE MLX 4-bit** specimen buttons in the empty state. | Fixed & verified (Round 5) |

## Round 5 — Final Clean Regression Sweep

- Verified all 12 core states + tiny (`760×552`) + huge (`1680×1020`) + 4-frame Floorplan animation sequence.
- Stress check: `STRESS_RSS: before=178.6 MB, after_10x_switch=178.8 MB` (+0.2 MB over 10 model switches — zero leak).
- **Zero open functional bugs and zero visual flaws found.**
