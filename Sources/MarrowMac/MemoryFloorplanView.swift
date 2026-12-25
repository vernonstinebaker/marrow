import SwiftUI
import MarrowCore

/// Interactive Apple Silicon Unified Memory Floorplan (`⌘2`) with live KV-cache math,
/// hardware simulator, Undo/Redo, Fit Verdict pill, and bandwidth-bound tok/s estimate.
struct MemoryFloorplanView: View {
    @Bindable var store: MarrowStore
    @Environment(\.undoManager) private var undoManager
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    private let contextSteps: [Int] = [2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144]

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 24) {
                if let model = store.activeModel, let res = store.floorplanResult {
                    header(model: model, result: res)
                    slabVisualizer(result: res)
                    controlsGrid(result: res)
                    breakdownTable(model: model, result: res)
                }
            }
            .padding(28)
        }
        .background(MarrowTheme.canvas)
    }

    private func header(model: ModelDocument, result: MemoryFloorplanResult) -> some View {
        HStack(alignment: .top, spacing: 20) {
            VStack(alignment: .leading, spacing: 5) {
                Text("APPLE SILICON UNIFIED MEMORY FLOORPLAN")
                    .font(.system(size: 10, weight: .semibold))
                    .tracking(1.6)
                    .foregroundStyle(MarrowTheme.inkSecondary)
                Text(result.hardware.name)
                    .font(.system(size: 24, weight: .semibold))
                    .foregroundStyle(MarrowTheme.inkPrimary)
                Text("\(result.hardware.chipLabel) · \(String(format: "%.0f", result.hardware.memoryBandwidthGBs)) GB/s bandwidth · \(ByteFormat.string(result.hardware.gpuBudgetBytes)) Metal working set")
                    .font(.system(size: 11.5, design: .monospaced))
                    .foregroundStyle(MarrowTheme.inkSecondary)
            }
            Spacer()
            VStack(alignment: .trailing, spacing: 8) {
                let color = MarrowTheme.color(for: result.fitStatus)
                Text(result.fitStatus.rawValue.uppercased())
                    .font(.system(size: 11, weight: .bold, design: .monospaced))
                    .tracking(1.2)
                    .padding(.horizontal, 12)
                    .padding(.vertical, 5)
                    .background(color.opacity(0.16))
                    .foregroundStyle(color)
                    .overlay(Rectangle().stroke(color.opacity(0.5), lineWidth: 1))
                Text(String(format: "≈ %.1f tok/s decode", result.estimatedDecodeTokensPerSec))
                    .font(.system(size: 16, weight: .semibold, design: .monospaced))
                    .monospacedDigit()
                    .foregroundStyle(MarrowTheme.inkPrimary)
                if model.architecture.isMoE, let total = model.architecture.expertCount, let active = model.architecture.activeExperts {
                    Text("MoE active: \(active) / \(total) experts")
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundStyle(MarrowTheme.teal)
                }
            }
        }
    }

    private func slabVisualizer(result: MemoryFloorplanResult) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            let cap = max(Double(result.hardware.totalMemoryBytes), Double(result.totalRequiredBytes))
            let gpuLimitFrac = Double(result.hardware.gpuBudgetBytes) / cap
            let totalRAMFrac = Double(result.hardware.totalMemoryBytes) / cap

            GeometryReader { geo in
                let w = geo.size.width
                let wWeights = max(result.weightsBytes > 0 ? 4 : 0, w * Double(result.weightsBytes) / cap)
                let wKV = max(result.kvCacheBytes > 0 ? 4 : 0, w * Double(result.kvCacheBytes) / cap)
                let wAct = max(result.activationsBytes > 0 ? 4 : 0, w * Double(result.activationsBytes) / cap)
                let wOS = max(result.osHeadroomBytes > 0 ? 4 : 0, w * Double(result.osHeadroomBytes) / cap)
                let anim: Animation? = reduceMotion ? nil : .spring(duration: 0.30, bounce: 0.08)

                ZStack(alignment: .leading) {
                    // Empty RAM cavity
                    Rectangle()
                        .fill(MarrowTheme.surface)
                        .overlay(Rectangle().stroke(MarrowTheme.hairline, lineWidth: 1))

                    HStack(spacing: 2) {
                        segment(color: MarrowTheme.copper, width: wWeights, label: "WEIGHTS")
                        segment(color: MarrowTheme.cobalt, width: wKV, label: "KV CACHE")
                        segment(color: MarrowTheme.teal, width: wAct, label: "SCRATCH")
                        segment(color: MarrowTheme.inkSecondary.opacity(0.42), width: wOS, label: "macOS")
                        if result.freeBytes > 512 * 1024 * 1024 {
                            Spacer(minLength: 8)
                            Text("FREE \(ByteFormat.string(result.freeBytes))")
                                .font(.system(size: 9.5, weight: .medium, design: .monospaced))
                                .foregroundStyle(MarrowTheme.inkSecondary.opacity(0.65))
                                .padding(.trailing, 12)
                        } else {
                            Spacer(minLength: 0)
                        }
                    }
                    .padding(3)
                    .animation(anim, value: result.totalRequiredBytes)

                    // Metal GPU recommendedMaxWorkingSetSize marker
                    let gpuX = w * gpuLimitFrac
                    VStack(spacing: 0) {
                        Text("METAL BUDGET \(ByteFormat.string(result.hardware.gpuBudgetBytes))")
                            .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                            .foregroundStyle(MarrowTheme.copper)
                            .padding(.horizontal, 5)
                            .padding(.vertical, 1.5)
                            .background(MarrowTheme.canvas.opacity(0.92))
                            .overlay(Rectangle().stroke(MarrowTheme.copper.opacity(0.45), lineWidth: 0.75))
                            .padding(.bottom, 2)
                        Rectangle()
                            .fill(MarrowTheme.copper)
                            .frame(width: 1.5, height: 80)
                    }
                    .position(x: min(max(78, gpuX), w - 78), y: 38)

                    // Total Physical RAM marker if overflowing
                    if result.totalRequiredBytes > result.hardware.totalMemoryBytes {
                        let ramX = w * totalRAMFrac
                        VStack(spacing: 0) {
                            Text("RAM LIMIT")
                                .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                                .foregroundStyle(MarrowTheme.vermilion)
                                .padding(.horizontal, 5)
                                .padding(.vertical, 1.5)
                                .background(MarrowTheme.canvas.opacity(0.92))
                                .overlay(Rectangle().stroke(MarrowTheme.vermilion.opacity(0.5), lineWidth: 0.75))
                                .padding(.bottom, 2)
                            Rectangle()
                                .fill(MarrowTheme.vermilion)
                                .frame(width: 2, height: 80)
                        }
                        .position(x: min(max(45, ramX), w - 45), y: 38)
                    }
                }
            }
            .frame(height: 82)
            .accessibilityElement(children: .ignore)
            .accessibilityLabel("Unified memory allocation bar")
            .accessibilityValue("Required \(ByteFormat.string(result.totalRequiredBytes)) of \(ByteFormat.string(result.hardware.totalMemoryBytes)), status \(result.fitStatus.rawValue)")

            // Ruler ticks
            HStack {
                Text("0 GiB")
                Spacer()
                Text(ByteFormat.string(result.hardware.totalMemoryBytes / 4))
                Spacer()
                Text(ByteFormat.string(result.hardware.totalMemoryBytes / 2))
                Spacer()
                Text(ByteFormat.string((result.hardware.totalMemoryBytes * 3) / 4))
                Spacer()
                Text(ByteFormat.string(result.hardware.totalMemoryBytes))
            }
            .font(.system(size: 9.5, design: .monospaced))
            .foregroundStyle(MarrowTheme.inkSecondary)

            if result.usedSlidingWindow {
                Text("Sliding-window attention caps KV cache growth at \(result.effectiveContextLength.formatted()) tokens.")
                    .font(.system(size: 11, design: .monospaced))
                    .foregroundStyle(MarrowTheme.teal)
            }
        }
    }

    private func segment(color: Color, width: CGFloat, label: String) -> some View {
        ZStack(alignment: .leading) {
            Rectangle().fill(color)
            if width >= 72 {
                Text(label)
                    .font(.system(size: 9, weight: .bold, design: .monospaced))
                    .tracking(0.8)
                    .foregroundStyle(.white.opacity(0.95))
                    .padding(.horizontal, 8)
                    .lineLimit(1)
            }
        }
        .frame(width: width, height: 74)
    }

    private func controlsGrid(result: MemoryFloorplanResult) -> some View {
        VStack(alignment: .leading, spacing: 18) {
            Text("SIMULATION CONTROLS")
                .font(.system(size: 10, weight: .semibold))
                .tracking(1.4)
                .foregroundStyle(MarrowTheme.inkSecondary)

            HStack(spacing: 24) {
                // Hardware Picker
                VStack(alignment: .leading, spacing: 6) {
                    Text("TARGET MAC")
                        .font(.system(size: 9.5, weight: .semibold))
                        .foregroundStyle(MarrowTheme.inkSecondary)
                    Picker("Target Mac", selection: Binding(
                        get: { store.floorplanParams.hardwareID },
                        set: { id in store.updateFloorplan(undoManager: undoManager) { $0.hardwareID = id } }
                    )) {
                        ForEach(MacHardwareProfile.catalog) { hw in
                            Text(hw.name).tag(hw.id)
                        }
                    }
                    .labelsHidden()
                    .frame(maxWidth: 260)
                }

                // KV Cache Quant
                VStack(alignment: .leading, spacing: 6) {
                    Text("KV CACHE QUANTIZATION")
                        .font(.system(size: 9.5, weight: .semibold))
                        .foregroundStyle(MarrowTheme.inkSecondary)
                    Picker("KV Precision", selection: Binding(
                        get: { store.floorplanParams.kvPrecision },
                        set: { p in store.updateFloorplan(undoManager: undoManager) { $0.kvPrecision = p } }
                    )) {
                        ForEach(KVCachePrecision.allCases) { p in
                            Text(p.rawValue).tag(p)
                        }
                    }
                    .pickerStyle(.segmented)
                    .labelsHidden()
                    .frame(width: 220)
                }

                // Batch Size
                VStack(alignment: .leading, spacing: 6) {
                    Text("CONCURRENT STREAMS")
                        .font(.system(size: 9.5, weight: .semibold))
                        .foregroundStyle(MarrowTheme.inkSecondary)
                    Stepper(value: Binding(
                        get: { store.floorplanParams.batchSize },
                        set: { b in store.updateFloorplan(undoManager: undoManager) { $0.batchSize = b } }
                    ), in: 1...8) {
                        Text("\(store.floorplanParams.batchSize)×")
                            .font(.system(size: 13, weight: .semibold, design: .monospaced))
                            .monospacedDigit()
                    }
                    .frame(width: 110)
                }

                Spacer()
            }

            // Context Length slider across powers of 2
            VStack(alignment: .leading, spacing: 6) {
                HStack {
                    Text("CONTEXT LENGTH")
                        .font(.system(size: 9.5, weight: .semibold))
                        .foregroundStyle(MarrowTheme.inkSecondary)
                    Spacer()
                    Text("\(store.floorplanParams.contextLength.formatted()) tokens")
                        .font(.system(size: 13, weight: .semibold, design: .monospaced))
                        .monospacedDigit()
                        .foregroundStyle(MarrowTheme.inkPrimary)
                }
                Slider(
                    value: Binding(
                        get: {
                            let idx = contextSteps.firstIndex(where: { $0 >= store.floorplanParams.contextLength }) ?? (contextSteps.count - 1)
                            return Double(idx)
                        },
                        set: { val in
                            let idx = max(0, min(contextSteps.count - 1, Int(val.rounded())))
                            store.updateFloorplan(undoManager: undoManager) { $0.contextLength = contextSteps[idx] }
                        }
                    ),
                    in: 0...Double(contextSteps.count - 1),
                    step: 1
                )
                .tint(MarrowTheme.cobalt)
                HStack {
                    ForEach(contextSteps, id: \.self) { step in
                        Text(step >= 1024 ? "\(step / 1024)K" : "\(step)")
                            .font(.system(size: 9, design: .monospaced))
                            .foregroundStyle(step == store.floorplanParams.contextLength ? MarrowTheme.inkPrimary : MarrowTheme.inkSecondary)
                        if step != contextSteps.last { Spacer() }
                    }
                }
            }
        }
        .padding(18)
        .background(MarrowTheme.surface.opacity(0.6))
        .overlay(Rectangle().stroke(MarrowTheme.hairline, lineWidth: 1))
    }

    private func breakdownTable(model: ModelDocument, result: MemoryFloorplanResult) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("EXACT MEMORY LEDGER")
                .font(.system(size: 10, weight: .semibold))
                .tracking(1.4)
                .foregroundStyle(MarrowTheme.inkSecondary)

            VStack(spacing: 0) {
                ledgerRow(
                    "Model Weights (\(model.primaryQuantLabel))",
                    ByteFormat.string(result.weightsBytes),
                    color: MarrowTheme.copper,
                    note: model.isSpecimen ? "\(ByteFormat.parameters(model.totalParameters)) params (compact specimen)" : "\(ByteFormat.parameters(model.totalParameters)) params on disk"
                )
                Divider().overlay(MarrowTheme.hairline)
                ledgerRow("KV Cache (\(store.floorplanParams.kvPrecision.rawValue))", ByteFormat.string(result.kvCacheBytes), color: MarrowTheme.cobalt, note: "2 × \(model.architecture.blockCount)L × \(model.architecture.kvHeadCount)KV × \(model.architecture.headDim)d × \(result.effectiveContextLength / 1024)K")
                Divider().overlay(MarrowTheme.hairline)
                ledgerRow("Metal Compute & Activations", ByteFormat.string(result.activationsBytes), color: MarrowTheme.teal, note: "Transient scratch buffers")
                Divider().overlay(MarrowTheme.hairline)
                ledgerRow("macOS & WindowServer Headroom", ByteFormat.string(result.osHeadroomBytes), color: MarrowTheme.inkSecondary, note: "Kept free to avoid swap")
                Divider().overlay(MarrowTheme.hairline)
                ledgerRow("Total Required", ByteFormat.string(result.totalRequiredBytes), color: MarrowTheme.inkPrimary, note: String(format: "%.1f%% of %@", result.totalUtilizationRatio * 100, ByteFormat.string(result.hardware.totalMemoryBytes)), bold: true)
            }
            .background(MarrowTheme.surface.opacity(0.45))
            .overlay(Rectangle().stroke(MarrowTheme.hairline, lineWidth: 1))
        }
    }

    private func ledgerRow(_ label: String, _ bytes: String, color: Color, note: String, bold: Bool = false) -> some View {
        HStack(spacing: 12) {
            Rectangle().fill(color).frame(width: 8, height: 8)
            Text(label)
                .font(.system(size: 12, weight: bold ? .semibold : .regular))
                .foregroundStyle(MarrowTheme.inkPrimary)
            Spacer()
            Text(note)
                .font(.system(size: 10.5, design: .monospaced))
                .foregroundStyle(MarrowTheme.inkSecondary)
            Text(bytes)
                .font(.system(size: 12.5, weight: .semibold, design: .monospaced))
                .monospacedDigit()
                .foregroundStyle(MarrowTheme.inkPrimary)
                .frame(width: 96, alignment: .trailing)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
    }
}
