import SwiftUI
import MarrowCore

/// Signature View (`⌘1`): Outlier Channel Seismograph + Metal 4 Weight-Matrix X-Ray
/// + live hover crosshair readout + distribution histogram + mini Unified RAM slab.
struct WeightXRayView: View {
    @Bindable var store: MarrowStore
    @Environment(\.colorScheme) private var colorScheme
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        VStack(spacing: 0) {
            tensorHeader
            if let error = store.tensorDecodeError {
                decodeErrorView(error)
            } else if let matrix = store.activeMatrix, let stats = store.activeStats {
                VStack(alignment: .leading, spacing: 12) {
                    seismographStrip(stats: stats)
                    heatmapViewport(matrix: matrix, stats: stats)
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                    telemetryFooter(matrix: matrix, stats: stats)
                }
                .padding(.horizontal, 20)
                .padding(.top, 14)
                .padding(.bottom, 16)
            } else {
                Spacer()
                ProgressView("Decoding tensor…")
                    .font(.system(size: 12, design: .monospaced))
                    .foregroundStyle(MarrowTheme.inkSecondary)
                Spacer()
            }
        }
        .background(MarrowTheme.canvas)
    }

    private var tensorHeader: some View {
        HStack(alignment: .center, spacing: 12) {
            if let t = store.selectedTensor {
                VStack(alignment: .leading, spacing: 3) {
                    HStack(spacing: 8) {
                        Text(t.name)
                            .font(.system(size: 14.5, weight: .semibold, design: .monospaced))
                            .foregroundStyle(MarrowTheme.inkPrimary)
                            .lineLimit(1)
                            .truncationMode(.middle)
                        QuantBadge(label: t.rawDTypeName, family: t.dtype.family)
                    }
                    ViewThatFits(in: .horizontal) {
                        HStack(spacing: 8) {
                            Text(t.shapeDescription)
                            Text("·")
                            Text(ByteFormat.string(t.byteSize))
                            Text("·")
                            Text(t.role)
                            if let stats = store.activeStats, stats.outlierChannelCount > 0 {
                                Text("·")
                                Text("\(stats.outlierChannelCount) outlier ch")
                                    .foregroundStyle(MarrowTheme.vermilion)
                            }
                        }
                        HStack(spacing: 6) {
                            Text(t.shapeDescription)
                            Text("·")
                            Text(ByteFormat.string(t.byteSize))
                        }
                    }
                    .font(.system(size: 10.5, design: .monospaced))
                    .foregroundStyle(MarrowTheme.inkSecondary)
                    .lineLimit(1)
                }
            } else {
                Text("Select a tensor")
                    .font(.system(size: 14, weight: .medium))
                    .foregroundStyle(MarrowTheme.inkSecondary)
            }

            Spacer(minLength: 8)

            ViewThatFits(in: .horizontal) {
                HStack(spacing: 10) {
                    colormapSegmented
                    zoomControls
                }
                HStack(spacing: 8) {
                    colormapMenu
                    zoomControls
                }
            }
        }
        .padding(.horizontal, 20)
        .padding(.vertical, 11)
        .background(MarrowTheme.surface.opacity(0.55))
        .overlay(Rectangle().frame(height: 1).foregroundStyle(MarrowTheme.hairline), alignment: .bottom)
    }

    private var colormapBinding: Binding<HeatmapColormap> {
        Binding(
            get: { store.colormap },
            set: { val in
                if reduceMotion { store.colormap = val }
                else { withAnimation(.spring(duration: 0.25, bounce: 0.06)) { store.colormap = val } }
                store.savePreferences()
            }
        )
    }

    private var colormapSegmented: some View {
        Picker("Colormap", selection: colormapBinding) {
            ForEach(HeatmapColormap.allCases) { cmap in
                Text(cmap.label).tag(cmap)
            }
        }
        .pickerStyle(.segmented)
        .labelsHidden()
        .frame(width: 268)
        .accessibilityLabel("Weight heatmap colormap")
    }

    private var colormapMenu: some View {
        Picker("Colormap", selection: colormapBinding) {
            ForEach(HeatmapColormap.allCases) { cmap in
                Text(cmap.label).tag(cmap)
            }
        }
        .pickerStyle(.menu)
        .labelsHidden()
        .frame(width: 112)
        .accessibilityLabel("Weight heatmap colormap")
    }

    private var zoomControls: some View {
        HStack(spacing: 2) {
            Button {
                store.zoom = max(0.8, store.zoom / 1.35)
            } label: {
                Image(systemName: "minus.magnifyingglass")
            }
            .help("Zoom Out (⌘−)")
            .accessibilityLabel("Zoom out")

            Text(String(format: "%.1f×", store.zoom))
                .font(.system(size: 11, weight: .medium, design: .monospaced))
                .monospacedDigit()
                .foregroundStyle(MarrowTheme.inkSecondary)
                .frame(width: 36, alignment: .center)

            Button {
                store.zoom = min(16.0, store.zoom * 1.35)
            } label: {
                Image(systemName: "plus.magnifyingglass")
            }
            .help("Zoom In (⌘=)")
            .accessibilityLabel("Zoom in")

            Button {
                store.zoom = 1.0
                store.pan = .zero
            } label: {
                Image(systemName: "arrow.counterclockwise")
            }
            .disabled(abs(store.zoom - 1.0) < 0.02 && store.pan == .zero)
            .help("Reset Viewport (⌘0)")
            .accessibilityLabel("Reset zoom and pan")
        }
        .buttonStyle(.borderless)
        .font(.system(size: 12))
        .padding(.horizontal, 6)
        .padding(.vertical, 4)
        .overlay(RoundedRectangle(cornerRadius: 5).stroke(MarrowTheme.hairline, lineWidth: 1))
        .fixedSize()
    }

    private func seismographStrip(stats: WeightStatistics) -> some View {
        VStack(alignment: .leading, spacing: 5) {
            HStack {
                ViewThatFits(in: .horizontal) {
                    Text("OUTLIER CHANNEL SEISMOGRAPH  ·  MAX |W| PER COLUMN")
                    Text("OUTLIER SEISMOGRAPH")
                }
                .font(.system(size: 9.5, weight: .semibold))
                .tracking(1.25)
                .foregroundStyle(MarrowTheme.inkSecondary)
                .lineLimit(1)
                Spacer(minLength: 8)
                if !stats.outlierColIndices.isEmpty || !stats.outlierRowIndices.isEmpty {
                    Text("ROWS \(stats.outlierRowIndices.count) · COLS \(stats.outlierColIndices.count) > THRESHOLD")
                        .font(.system(size: 9.5, weight: .semibold, design: .monospaced))
                        .foregroundStyle(MarrowTheme.vermilion)
                        .lineLimit(1)
                        .help("Channels whose peak weight magnitude exceeds 4.5σ / 2.2× median — these drive quantization error.")
                } else {
                    Text("UNIFORM SPECTRUM")
                        .font(.system(size: 9.5, weight: .medium, design: .monospaced))
                        .foregroundStyle(MarrowTheme.teal)
                        .lineLimit(1)
                }
            }
            OutlierSeismographChart(
                values: stats.colMaxAbs,
                outlierIndices: Set(stats.outlierColIndices),
                maxAbs: stats.maxAbs,
                threshold: stats.outlierThreshold6Sigma
            )
            .frame(height: 40)
            .accessibilityElement(children: .ignore)
            .accessibilityLabel("Outlier channel seismograph")
            .accessibilityValue("\(stats.outlierChannelCount) outlier channels detected")
        }
    }

    private func heatmapViewport(matrix: WeightMatrix, stats: WeightStatistics) -> some View {
        VStack(spacing: 0) {
            MetalHeatmapView(
                values: matrix.values,
                width: matrix.cols,
                height: matrix.rows,
                colormap: store.colormap,
                isDark: colorScheme == .dark,
                maxAbs: stats.maxAbs,
                outlierSigma: stats.outlierThreshold6Sigma,
                zoom: $store.zoom,
                pan: $store.pan,
                onHoverSample: { uv in
                    store.hoveredUV = uv
                },
                captureID: "xray"
            )
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .accessibilityElement(children: .ignore)
            .accessibilityLabel("Weight matrix heatmap for \(store.selectedTensorName ?? "tensor")")
            .accessibilityValue("\(matrix.sourceRows) by \(matrix.sourceCols), range \(String(format: "%.2f", stats.min)) to \(String(format: "%.2f", stats.max))")

            // Dedicated 26pt instrument status bar directly beneath the Metal frame (never occludes cells)
            HStack(spacing: 12) {
                if let sample = store.hoveredSample {
                    HStack(spacing: 10) {
                        Text("CELL [\(sample.sourceRow), \(sample.sourceCol)]")
                            .foregroundStyle(MarrowTheme.inkSecondary)
                        Text(String(format: "%+.5f", sample.value))
                            .fontWeight(.semibold)
                            .foregroundStyle(sample.value >= 0 ? MarrowTheme.copper : MarrowTheme.cobalt)
                        Text(String(format: "%.1fσ", sample.sigmaScore))
                            .foregroundStyle(sample.sigmaScore >= 4.5 ? MarrowTheme.vermilion : MarrowTheme.inkSecondary)
                    }
                    .font(.system(size: 10, design: .monospaced))
                    .monospacedDigit()
                } else {
                    Text("Hover matrix to probe cell · Scroll to zoom · Drag to pan · Double-click to reset")
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundStyle(MarrowTheme.inkSecondary.opacity(0.8))
                        .lineLimit(1)
                }

                Spacer(minLength: 8)

                HStack(spacing: 6) {
                    Text(String(format: "%.2f", store.colormap == .copperCobalt ? -stats.maxAbs : 0))
                        .font(.system(size: 9.5, design: .monospaced))
                        .foregroundStyle(MarrowTheme.inkSecondary)
                    ColormapLegendBar(colormap: store.colormap, isDark: colorScheme == .dark)
                        .frame(width: 86, height: 6)
                    Text(String(format: "+%.2f", stats.maxAbs))
                        .font(.system(size: 9.5, design: .monospaced))
                        .foregroundStyle(MarrowTheme.inkSecondary)
                }
                .fixedSize()
            }
            .padding(.horizontal, 10)
            .frame(height: 26)
            .background(MarrowTheme.surface.opacity(0.75))
            .overlay(Rectangle().frame(height: 1).foregroundStyle(MarrowTheme.hairline), alignment: .top)
        }
        .overlay(Rectangle().stroke(MarrowTheme.hairline, lineWidth: 1))
    }

    private func telemetryFooter(matrix: WeightMatrix, stats: WeightStatistics) -> some View {
        ViewThatFits(in: .horizontal) {
            HStack(alignment: .center, spacing: 20) {
                MetricReadout(label: "MIN / MAX", value: String(format: "%+.2f / %+.2f", stats.min, stats.max))
                MetricReadout(label: "RMS", value: String(format: "%.4f", stats.rms))
                    .help("Root-mean-square magnitude of weights in this tensor.")
                MetricReadout(label: "SPARSITY", value: String(format: "%.2f%%", stats.sparsityPercent))
                    .help("Percentage of weights with |w| < 1e-4.")
                MetricReadout(
                    label: "OUTLIERS",
                    value: "\(stats.outlierChannelCount) ch",
                    valueColor: stats.outlierChannelCount > 0 ? MarrowTheme.vermilion : MarrowTheme.teal
                )
                .help("Rows & columns whose peak magnitude stands sharply above the matrix median.")
                distributionMini(stats: stats)
                Spacer(minLength: 8)
                miniRAMButton
            }
            HStack(alignment: .center, spacing: 14) {
                MetricReadout(label: "RANGE", value: String(format: "%+.2f / %+.2f", stats.min, stats.max))
                MetricReadout(label: "RMS", value: String(format: "%.3f", stats.rms))
                MetricReadout(
                    label: "OUTLIERS",
                    value: "\(stats.outlierChannelCount) ch",
                    valueColor: stats.outlierChannelCount > 0 ? MarrowTheme.vermilion : MarrowTheme.teal
                )
                Spacer(minLength: 6)
                miniRAMButton
            }
        }
        .padding(.top, 2)
    }

    private func distributionMini(stats: WeightStatistics) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            Text("DISTRIBUTION")
                .font(.system(size: 8.5, weight: .semibold))
                .tracking(1.1)
                .foregroundStyle(MarrowTheme.inkSecondary)
                .lineLimit(1)
            WeightHistogramView(
                counts: stats.histogramCounts,
                minVal: stats.histogramMin,
                maxVal: stats.histogramMax,
                secondaryCounts: nil
            )
            .frame(width: 118, height: 22)
        }
        .fixedSize()
    }

    @ViewBuilder
    private var miniRAMButton: some View {
        if let fp = store.floorplanResult {
            Button {
                if reduceMotion { store.mode = .memory }
                else { withAnimation(.spring(duration: 0.30, bounce: 0.08)) { store.mode = .memory } }
            } label: {
                VStack(alignment: .trailing, spacing: 4) {
                    HStack(spacing: 6) {
                        Text("UNIFIED RAM")
                            .font(.system(size: 8.5, weight: .semibold))
                            .tracking(1.1)
                            .foregroundStyle(MarrowTheme.inkSecondary)
                        Text(fp.fitStatus.rawValue.uppercased())
                            .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                            .foregroundStyle(MarrowTheme.color(for: fp.fitStatus))
                    }
                    .lineLimit(1)
                    .fixedSize()
                    MiniRAMSlab(result: fp)
                        .frame(width: 148, height: 8)
                }
            }
            .buttonStyle(.plain)
            .fixedSize()
            .help("Open Unified Memory Floorplan (⌘2)")
            .accessibilityLabel("Open unified memory floorplan, status \(fp.fitStatus.rawValue)")
        }
    }

    private func decodeErrorView(_ message: String) -> some View {
        VStack(spacing: 12) {
            Image(systemName: "square.slash")
                .font(.system(size: 28, weight: .light))
                .foregroundStyle(MarrowTheme.inkSecondary)
            Text("Cannot decode tensor preview")
                .font(.system(size: 14, weight: .semibold))
                .foregroundStyle(MarrowTheme.inkPrimary)
            Text(message)
                .font(.system(size: 12, design: .monospaced))
                .foregroundStyle(MarrowTheme.inkSecondary)
                .multilineTextAlignment(.center)
                .frame(maxWidth: 420)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }
}

struct MetricReadout: View {
    let label: String
    let value: String
    var valueColor: Color = MarrowTheme.inkPrimary

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(label)
                .font(.system(size: 8.5, weight: .semibold))
                .tracking(1.1)
                .foregroundStyle(MarrowTheme.inkSecondary)
                .lineLimit(1)
            Text(value)
                .font(.system(size: 12.5, weight: .semibold, design: .monospaced))
                .monospacedDigit()
                .foregroundStyle(valueColor)
                .lineLimit(1)
        }
        .fixedSize(horizontal: true, vertical: false)
    }
}

struct QuantBadge: View {
    let label: String
    let family: QuantFamily

    var body: some View {
        let color = MarrowTheme.color(for: family)
        Text(label)
            .font(.system(size: 9.5, weight: .bold, design: .monospaced))
            .padding(.horizontal, 6)
            .padding(.vertical, 2)
            .background(color.opacity(0.16))
            .foregroundStyle(color)
            .overlay(RoundedRectangle(cornerRadius: 3).stroke(color.opacity(0.35), lineWidth: 0.75))
            .clipShape(RoundedRectangle(cornerRadius: 3))
    }
}

struct OutlierSeismographChart: View {
    let values: [Float]
    let outlierIndices: Set<Int>
    let maxAbs: Float
    var threshold: Float = 0

    var body: some View {
        Canvas { ctx, size in
            let bg = Path(CGRect(origin: .zero, size: size))
            ctx.fill(bg, with: .color(MarrowTheme.surface.opacity(0.5)))

            guard !values.isEmpty else { return }
            let barCount = min(values.count, 128)
            let stride = max(1.0, Double(values.count) / Double(barCount))
            let stepW = size.width / CGFloat(barCount)
            let denom = max(1e-5, maxAbs)
            let usableH = max(4.0, size.height - 8.0)

            // Subtle midline baseline
            var baseline = Path()
            baseline.move(to: CGPoint(x: 0, y: size.height - 1))
            baseline.addLine(to: CGPoint(x: size.width, y: size.height - 1))
            ctx.stroke(baseline, with: .color(MarrowTheme.hairline), lineWidth: 1)

            // Subtle dashed outlier threshold line
            if threshold > 0 && threshold < maxAbs {
                let ty = size.height - CGFloat(threshold / denom) * usableH - 1
                var threshPath = Path()
                threshPath.move(to: CGPoint(x: 0, y: ty))
                threshPath.addLine(to: CGPoint(x: size.width, y: ty))
                ctx.stroke(
                    threshPath,
                    with: .color(MarrowTheme.vermilion.opacity(0.38)),
                    style: StrokeStyle(lineWidth: 1, dash: [4, 3])
                )
            }

            for i in 0..<barCount {
                let s = Int(Double(i) * stride)
                let e = min(values.count, max(s + 1, Int(Double(i + 1) * stride)))
                var peak: Float = 0
                var hasOutlier = false
                for idx in s..<e {
                    if values[idx] > peak { peak = values[idx] }
                    if outlierIndices.contains(idx) { hasOutlier = true }
                }
                let h = max(2.0, CGFloat(peak / denom) * usableH)
                let rect = CGRect(
                    x: CGFloat(i) * stepW + 0.5,
                    y: size.height - h - 1,
                    width: max(1.5, stepW - 1.2),
                    height: h
                )
                ctx.fill(Path(rect), with: .color(hasOutlier ? MarrowTheme.vermilion : MarrowTheme.cobalt.opacity(0.68)))
            }
        }
        .overlay(Rectangle().stroke(MarrowTheme.hairline, lineWidth: 1))
    }
}

struct WeightHistogramView: View {
    let counts: [Int]
    let minVal: Float
    let maxVal: Float
    let secondaryCounts: [Int]?

    var body: some View {
        Canvas { ctx, size in
            let maxPrimary = counts.max() ?? 1
            let maxSecondary = secondaryCounts?.max() ?? 0
            let denom = CGFloat(max(1, max(maxPrimary, maxSecondary)))
            let n = counts.count
            guard n > 0 else { return }
            let bw = size.width / CGFloat(n)

            if let sec = secondaryCounts, sec.count == n {
                for i in 0..<n {
                    let h = CGFloat(sec[i]) / denom * size.height
                    let rect = CGRect(x: CGFloat(i) * bw, y: size.height - h, width: max(1, bw - 0.5), height: h)
                    ctx.fill(Path(rect), with: .color(MarrowTheme.teal.opacity(0.45)))
                }
            }

            let span = max(1e-5, maxVal - minVal)
            for i in 0..<n {
                let binCenter = minVal + (Float(i) + 0.5) / Float(n) * span
                let color = binCenter >= 0 ? MarrowTheme.copper.opacity(0.88) : MarrowTheme.cobalt.opacity(0.88)
                let h = CGFloat(counts[i]) / denom * size.height
                let rect = CGRect(x: CGFloat(i) * bw, y: size.height - h, width: max(1, bw - 0.5), height: h)
                ctx.fill(Path(rect), with: .color(color))
            }
        }
    }
}

struct ColormapLegendBar: View {
    let colormap: HeatmapColormap
    let isDark: Bool

    var body: some View {
        let colors: [Color] = {
            switch colormap {
            case .copperCobalt:
                return [
                    isDark ? Color(red: 0.26, green: 0.57, blue: 0.92) : Color(red: 0.16, green: 0.42, blue: 0.71),
                    isDark ? Color(red: 0.105, green: 0.110, blue: 0.128) : Color(red: 0.935, green: 0.924, blue: 0.896),
                    isDark ? Color(red: 0.91, green: 0.54, blue: 0.22) : Color(red: 0.79, green: 0.39, blue: 0.10),
                ]
            case .inferno:
                return [Color(red: 0.04, green: 0.04, blue: 0.08), Color(red: 0.76, green: 0.28, blue: 0.16), Color(red: 0.99, green: 0.94, blue: 0.62)]
            case .viridis:
                return [Color(red: 0.10, green: 0.09, blue: 0.24), Color(red: 0.13, green: 0.56, blue: 0.53), Color(red: 0.97, green: 0.89, blue: 0.22)]
            case .outlierSpotlight:
                return [MarrowTheme.inkSecondary.opacity(0.3), MarrowTheme.copper, MarrowTheme.vermilion]
            }
        }()
        LinearGradient(colors: colors, startPoint: .leading, endPoint: .trailing)
    }
}

struct MiniRAMSlab: View {
    let result: MemoryFloorplanResult

    var body: some View {
        GeometryReader { geo in
            let total = max(1.0, Double(result.hardware.totalMemoryBytes))
            let wW = geo.size.width * min(1.0, Double(result.weightsBytes) / total)
            let wKV = geo.size.width * min(1.0, Double(result.kvCacheBytes) / total)
            let wAct = geo.size.width * min(1.0, Double(result.activationsBytes) / total)
            let wOS = geo.size.width * min(1.0, Double(result.osHeadroomBytes) / total)
            HStack(spacing: 1) {
                if wW > 0.5 { Rectangle().fill(MarrowTheme.copper).frame(width: max(2, wW)) }
                if wKV > 0.5 { Rectangle().fill(MarrowTheme.cobalt).frame(width: max(2, wKV)) }
                if wAct > 0.5 { Rectangle().fill(MarrowTheme.teal.opacity(0.8)).frame(width: max(2, wAct)) }
                if wOS > 0.5 { Rectangle().fill(MarrowTheme.inkSecondary.opacity(0.35)).frame(width: max(2, wOS)) }
                Spacer(minLength: 0)
            }
            .background(MarrowTheme.inkSecondary.opacity(0.12))
            .overlay(Rectangle().stroke(MarrowTheme.hairline, lineWidth: 0.75))
        }
    }
}
