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
                        MetricReadout(
                            label: "COSINE SIMILARITY",
                            value: String(format: "%.5f", diff.cosineSimilarity),
                            valueColor: diff.cosineSimilarity >= 0.99 ? MarrowTheme.teal : MarrowTheme.copper
                        )
                        MetricReadout(label: "RMSE", value: String(format: "%.5f", diff.rmse))
                        MetricReadout(label: "MAX |ΔW|", value: String(format: "%.5f", diff.maxAbsError), valueColor: MarrowTheme.vermilion)
                        Spacer()
                        VStack(alignment: .trailing, spacing: 3) {
                            Text("OVERLAID DISTRIBUTIONS (A: COPPER/COBALT · B: TEAL)")
                                .font(.system(size: 8.5, weight: .semibold))
                                .tracking(1.0)
                                .foregroundStyle(MarrowTheme.inkSecondary)
                            WeightHistogramView(
                                counts: diff.statsA.histogramCounts,
                                minVal: diff.statsA.histogramMin,
                                maxVal: diff.statsA.histogramMax,
                                secondaryCounts: diff.statsB.histogramCounts
                            )
                            .frame(width: 210, height: 28)
                        }
                    }

                    VStack(alignment: .leading, spacing: 5) {
                        Text("ABSOLUTE QUANTIZATION ERROR  ·  |W_A − W_B|  (INFERNO)")
                            .font(.system(size: 9.5, weight: .semibold))
                            .tracking(1.25)
                            .foregroundStyle(MarrowTheme.inkSecondary)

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
                        .overlay(Rectangle().stroke(MarrowTheme.hairline, lineWidth: 1))
                        .accessibilityLabel("Quantization error delta heatmap")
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
