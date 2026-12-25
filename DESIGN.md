# DESIGN — Marrow

## One-Sentence Idea
**Marrow** is a zero-copy Metal X-ray for local AI models that lets you open any `.gguf`, `.safetensors`, or MLX folder in milliseconds to see inside its actual quantized weight matrices, spot outlier channels, simulate its exact Apple Silicon unified memory floorplan, and diff quantizations side by side.

---

## Feeling & Identity
Marrow should feel like an **optical metrology instrument machined from anodized aluminum** — calm, exact, honest, and tactile. Not a futuristic cyberpunk dashboard, and explicitly **none** of the generic AI tropes:
- No purple-blue gradients.
- No glowing orbs or pulsing halos.
- No sparkle icons or rounded-card soup.
- Every color, rule, and tick mark earns its place by carrying real data.

### Why this look belongs to Marrow
A neural network weight file is a dense physical artifact measured in bits, bytes, standard deviations, and memory pages. Borrowing from scientific instruments (oscilloscopes, wafer inspection microscopes, drafting monographs) makes the software instantly legible to Mac engineers and researchers who care about precision.

---

## Visual Directions Explored (`docs/design/`)

1. **`direction_1_metrology.png` — Precision Metrology (Selected Base)**
   - Anodized graphite dark canvas (`#131417`), crisp 1px hairline rules, left Layer Spine with color-coded quant-mix bars, Outlier Channel Seismograph directly aligned above the live Metal heatmap, tabular monospace telemetry footer, and compact Unified RAM slab bar.
   - **Why chosen:** Communicates the entire mental model within 10 seconds with zero explanatory copy.
2. **`direction_2_lithography.png` — Silicon Lithography**
   - Full-bleed darkroom wafer die cross-section with amber/teal palette and crisp optical reticle corner brackets.
   - **What we kept:** Subtle optical reticle corner brackets and hairline hover crosshair inside the Metal X-ray viewport.
3. **`direction_3_monograph.png` — Editorial Technical Monograph**
   - Warm archival paper (`#F5F3EE`), crisp carbon ink, vermilion (`#C83E2B`) outlier accents, generous negative space.
   - **What we kept:** The entire **Light Appearance** palette and high-contrast editorial discipline, ensuring Marrow looks equally museum-grade in Light and Dark mode.

---

## Signature Moment
The first moment a user opens or drops a model — **even a multi-gigabyte file** — Marrow maps it zero-copy via POSIX `mmap`, parses the header in sub-millisecond time, populates the **Transformer Layer Spine** showing every layer's quantization recipe, and snaps a live **Metal 4 weight-matrix X-ray** into view alongside its **Outlier Channel Seismograph** and **exact Apple Silicon Unified Memory slab** for the user's Mac (`hw.memsize` + `recommendedMaxWorkingSetSize`). Panning and zooming into individual quantized weight blocks feels silky at 120Hz.

---

## Color Tokens

| Token | Dark (Anodized Graphite) | Light (Archival Paper) | Role |
|---|---|---|---|
| `canvas` | `#121316` | `#F5F3EE` | Primary workspace canvas |
| `surface` | `#191B20` | `#ECEAE3` | Sidebar, inspector, elevated strips |
| `surfaceRaised` | `#21242B` | `#FFFFFF` | Active controls, hover callouts |
| `hairline` | `white @ 9%` | `black @ 11%` | 1px structural dividers & plot frames |
| `inkPrimary` | `#F2F1EC` | `#141518` | Titles, primary tabular values |
| `inkSecondary` | `#9CA0AA` | `#5B5F66` | Labels, metadata keys |
| `copper` | `#E38A3D` | `#C76A1F` | Positive weights, `Q8_0`, primary accent |
| `cobalt` | `#4E97EA` | `#2B6CB0` | Negative weights, `Q4_K` / KV cache |
| `teal` | `#3FB8AB` | `#1F857A` | `F16` / `BF16` / comfortable fit |
| `vermilion` | `#F54531` | `#C83E2B` | Outlier channels (>6σ), swapping/exceeds alert |

### Metal Scientific Colormaps
1. **Copper / Cobalt (Bipolar)** — Default scientific diverging map anchored at neutral graphite/paper for zero weights.
2. **Magnitude (Inferno)** — Perceptually bright sweep for `|w|` and quantization error heatmaps (`|W_A - W_B|`).
3. **Viridis** — Colorblind-safe sequential sweep.
4. **Outlier Spotlight** — Mutes normal weights (`<4σ`) to cool slate and lights up `>4σ` amber and `>6σ` vermilion so quantization-breaking channels jump off the screen instantly.

---

## Typography
- **UI Chrome & Headings:** System SF Pro (clean geometric hierarchy; compact uppercase tracked micro-labels `10 pt` `.semibold` `tracking: 1.3`).
- **Tensors, Shapes, Metrics & Addresses:** SF Mono with `.monospacedDigit()` / tabular numerals so numbers never jitter when scrubbing sliders or hovering across matrix cells.

---

## Motion & Tactile Feedback
- **Physical & interruptible:** Mode switches, inspector reveal, and memory floorplan segments animate with `.spring(duration: 0.30, bounce: 0.08)` — taut and instrument-like, never rubbery.
- **Zero-lag scrubbing:** Context length, KV quant, and zoom/pan respond immediately with zero artificial easing lag on the Metal matrix.
- **Reduce Motion:** Checks `@Environment(\.accessibilityReduceMotion)` and switches animated transitions to instant/cross-dissolve when enabled.
- **Subtle haptics:** Optional light `NSHapticFeedbackManager` alignment pulse when crossing memory fit thresholds (e.g. Comfortable → Tight → Swapping).

---

## Main Interaction & Keyboard Map
- `⌘O` Open `.gguf`, `.safetensors`, or MLX folder
- `⌘1` Weight X-Ray (signature view)
- `⌘2` Unified Memory Floorplan
- `⌘3` Quant Diff
- `⌥⌘I` Toggle Metadata & Recipe Inspector
- `/` Focus tensor search
- `↑` / `↓` Step through tensors in Layer Spine
- `⌘=` / `⌘−` / `⌘0` Zoom In / Out / Reset X-Ray viewport
- `⌘Z` / `⇧⌘Z` Undo / Redo floorplan parameter changes
- `⌘E` Export diagnostic report (JSON / Markdown)

---

## Accessibility
- Every interactive control, layer bar, RAM segment, and mode switcher carries a descriptive VoiceOver label and value.
- All text meets WCAG AA contrast on both dark anodized graphite and light archival paper.
- Full keyboard navigation across sidebar, modes, inspector, and viewport zoom.
