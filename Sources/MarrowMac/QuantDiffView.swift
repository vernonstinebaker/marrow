import SwiftUI
import MarrowCore

/// Side-by-side Quantization Diff (`⌘3`): real element-wise `|W_A - W_B|` Metal error heatmap,
/// SQNR (dB), Cosine Similarity, RMSE, Max Abs Error, and overlaid dual weight histograms.
struct QuantDiffView: View {
    @Bindable var store: MarrowStore
    @Environment(\.colorScheme) private var colorScheme
    @State private var diffZoom: Float = 1.0
    @State private var diffPan: CGPoint = .zero

    var body: some View {
        VStack(spacing: 0) {
            controlsBar
            if let error = store.diffError {
                VStack(spacing: 12) {
                    Image(systemName: "square.split.2x1")
                        .font(.system(size: 28, weight: .light))
                        .foregroundStyle(MarrowTheme.inkSecondary)
                    Text("Quantization Diff Unavailable")
                        .font(.system(size: 14, weight: .semibold))
                        .foregroundStyle(MarrowTheme.inkPrimary)
                    Text(error)
                        .font(.system(size: 12, design: .monospaced))
                        .foregroundStyle(MarrowTheme.inkSecondary)
                        .multilineTextAlignment(.center)
                        .frame(maxWidth: 420)
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else if let diff = store.activeDiff {
                VStack(alignment: .leading, spacing: 14) {
                    HStack(spacing: 28) {
                        MetricReadout(
                            label: "SQNR",
                            value: String(format: "%.2f dB", diff.sqnrDB),
                            valueColor: diff.sqnrDB >= 25 ? MarrowTheme.teal : (diff.sqnrDB >= 15 ? MarrowTheme.copper : MarrowTheme.vermilion)
                        )
                        .help("Signal-to-Quantization-Noise Ratio in decibels. Higher is closer to the reference (>30 dB is near-lossless).")
                        MetricReadout(
                            label: "COSINE SIMILARITY",
                            value: String(format: "%.5f", diff.cosineSimilarity),
                            valueColor: diff.cosineSimilarity >= 0.99 ? MarrowTheme.teal : MarrowTheme.copper
                        )
                        .help("Directional alignment between weight matrices (1.00000 = identical direction).")
                        MetricReadout(label: "RMSE", value: String(format: "%.5f", diff.rmse))
                            .help("Root-mean-square element-wise quantization error |W_A − W_B|.")
                        MetricReadout(label: "MAX |ΔW|", value: String(format: "%.5f", diff.maxAbsError), valueColor: MarrowTheme.vermilion)
                            .help("Largest single-weight discrepancy between candidate and reference.")
                        Spacer()
                        VStack(alignment: .trailing, spacing: 3) {
                            HStack(spacing: 8) {
                                HStack(spacing: 3) {
                                    Rectangle().fill(MarrowTheme.copper).frame(width: 6, height: 6)
                                    Text("A")
                                }
                                HStack(spacing: 3) {
                                    Rectangle().fill(MarrowTheme.teal).frame(width: 6, height: 6)
                                    Text("B")
                                }
                                Text("DISTRIBUTIONS")
                            }
                            .font(.system(size: 8.5, weight: .semibold))
                            .tracking(1.0)
                            .foregroundStyle(MarrowTheme.inkSecondary)
                            WeightHistogramView(
                                counts: diff.statsA.histogramCounts,
                                minVal: diff.statsA.histogramMin,
                                maxVal: diff.statsA.histogramMax,
                                secondaryCounts: diff.statsB.histogramCounts
                            )
                            .frame(width: 190, height: 28)
                        }
                    }

                    VStack(alignment: .leading, spacing: 5) {
                        Text("ABSOLUTE QUANTIZATION ERROR  ·  |W_A − W_B|  (INFERNO)")
                            .font(.system(size: 9.5, weight: .semibold))
                            .tracking(1.25)
                            .foregroundStyle(MarrowTheme.inkSecondary)

                        VStack(spacing: 0) {
                            MetalHeatmapView(
                                values: diff.absErrorValues,
                                width: diff.cols,
                                height: diff.rows,
                                colormap: .inferno,
                                isDark: colorScheme == .dark,
                                maxAbs: max(1e-5, diff.maxAbsError),
                                outlierSigma: max(1e-5, diff.rmse * 4.5),
                                zoom: $diffZoom,
                                pan: $diffPan,
                                captureID: "diff"
                            )
                            .frame(maxWidth: .infinity, maxHeight: .infinity)
                            .accessibilityLabel("Quantization error delta heatmap")

                            HStack(spacing: 10) {
                                Text("Bright bands reveal quantization block-scale boundaries around outlier channels.")
                                    .font(.system(size: 10, design: .monospaced))
                                    .foregroundStyle(MarrowTheme.inkSecondary.opacity(0.85))
                                    .lineLimit(1)
                                Spacer()
                                HStack(spacing: 6) {
                                    Text("0.000")
                                        .font(.system(size: 9.5, design: .monospaced))
                                        .foregroundStyle(MarrowTheme.inkSecondary)
                                    ColormapLegendBar(colormap: .inferno, isDark: colorScheme == .dark)
                                        .frame(width: 86, height: 6)
                                    Text(String(format: "%.4f", diff.maxAbsError))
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
                }
                .padding(20)
            }
        }
        .background(MarrowTheme.canvas)
    }

    private var controlsBar: some View {
        HStack(spacing: 16) {
            VStack(alignment: .leading, spacing: 2) {
                Text("MODEL A (CANDIDATE)")
                    .font(.system(size: 8.5, weight: .semibold))
                    .tracking(1.1)
                    .foregroundStyle(MarrowTheme.inkSecondary)
                Text(store.activeModel?.displayName ?? "—")
                    .font(.system(size: 12, weight: .semibold, design: .monospaced))
                    .foregroundStyle(MarrowTheme.copper)
                    .lineLimit(1)
            }

            Image(systemName: "arrow.left.arrow.right")
                .font(.system(size: 11))
                .foregroundStyle(MarrowTheme.inkSecondary)

            VStack(alignment: .leading, spacing: 2) {
                Text("MODEL B (REFERENCE)")
                    .font(.system(size: 8.5, weight: .semibold))
                    .tracking(1.1)
                    .foregroundStyle(MarrowTheme.inkSecondary)
                Picker("Reference Model", selection: Binding(
                    get: { store.comparisonModel?.url },
                    set: { url in if let u = url { store.selectComparisonModel(url: u) } }
                )) {
                    ForEach(store.discoveredModels.filter { $0.url != store.activeModel?.url }) { item in
                        Text("\(item.name) (\(item.formatHint.rawValue))").tag(Optional(item.url))
                    }
                }
                .labelsHidden()
                .frame(maxWidth: 260)
            }

            Spacer()

            VStack(alignment: .trailing, spacing: 2) {
                Text("SHARED TENSOR")
                    .font(.system(size: 8.5, weight: .semibold))
                    .tracking(1.1)
                    .foregroundStyle(MarrowTheme.inkSecondary)
                Picker("Shared Tensor", selection: Binding(
                    get: { store.selectedDiffTensorName ?? store.sharedDiffTensorNames.first ?? "" },
                    set: { name in
                        store.selectedDiffTensorName = name
                        store.recomputeDiff()
                    }
                )) {
                    ForEach(store.sharedDiffTensorNames, id: \.self) { name in
                        Text(name).tag(name)
                    }
                }
                .labelsHidden()
                .frame(maxWidth: 240)
            }
        }
        .padding(.horizontal, 20)
        .padding(.vertical, 12)
        .background(MarrowTheme.surface.opacity(0.55))
        .overlay(Rectangle().frame(height: 1).foregroundStyle(MarrowTheme.hairline), alignment: .bottom)
    }
}
