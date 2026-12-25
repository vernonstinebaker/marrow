import SwiftUI
import MarrowCore

/// Right-hand Metadata & Quantization Recipe Inspector (`⌥⌘I`).
struct MarrowInspectorView: View {
    @Bindable var store: MarrowStore
    @State private var metadataQuery: String = ""

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                if let model = store.activeModel {
                    architectureSection(model: model)
                    Divider().overlay(MarrowTheme.hairline)
                    recipeSection(model: model)
                    Divider().overlay(MarrowTheme.hairline)
                    if let template = model.architecture.chatTemplate, !template.isEmpty {
                        chatTemplateSection(template)
                        Divider().overlay(MarrowTheme.hairline)
                    }
                    metadataSection(model: model)
                    Divider().overlay(MarrowTheme.hairline)
                    exportSection
                } else {
                    Text("No model loaded.")
                        .font(.system(size: 12))
                        .foregroundStyle(MarrowTheme.inkSecondary)
                        .padding(.top, 24)
                }
            }
            .padding(16)
        }
        .background(MarrowTheme.surface)
    }

    private func architectureSection(model: ModelDocument) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("ARCHITECTURE")
                .font(.system(size: 9, weight: .semibold))
                .tracking(1.4)
                .foregroundStyle(MarrowTheme.inkSecondary)

            kvRow("Format", model.format.rawValue)
            kvRow("Family", model.architecture.name)
            kvRow("Parameters", ByteFormat.parameters(model.totalParameters))
            kvRow("Weight Bytes", ByteFormat.string(model.totalWeightBytes))
            kvRow("Avg Precision", String(format: "%.2f bpw", model.averageBitsPerWeight))
                .help("Average bits per weight across all tensors (lower = smaller file, higher = closer to FP16).")
            kvRow("Attention", model.architecture.attentionDescription)
            kvRow("Layers", "\(model.architecture.blockCount)")
            kvRow("Max Context", "\(model.architecture.contextLength.formatted()) tok")
            if model.architecture.isMoE, let e = model.architecture.expertCount, let a = model.architecture.activeExperts {
                kvRow("MoE Routing", "\(a) / \(e) experts")
            }
            kvRow("mmap Parse", String(format: "%.2f ms", model.parseDurationMs), valueColor: MarrowTheme.teal)
        }
    }

    private func recipeSection(model: ModelDocument) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("QUANTIZATION RECIPE")
                .font(.system(size: 9, weight: .semibold))
                .tracking(1.4)
                .foregroundStyle(MarrowTheme.inkSecondary)

            ForEach(model.quantRecipe) { row in
                VStack(alignment: .leading, spacing: 3) {
                    HStack {
                        QuantBadge(label: row.dtype.rawValue, family: row.dtype.family)
                        Spacer()
                        Text("\(row.tensorCount)t · \(String(format: "%.1f%%", row.fractionOfBytes * 100))")
                            .font(.system(size: 10, design: .monospaced))
                            .monospacedDigit()
                            .foregroundStyle(MarrowTheme.inkSecondary)
                    }
                    GeometryReader { geo in
                        ZStack(alignment: .leading) {
                            Rectangle().fill(MarrowTheme.inkSecondary.opacity(0.12))
                            Rectangle()
                                .fill(MarrowTheme.color(for: row.dtype.family))
                                .frame(width: max(2, geo.size.width * row.fractionOfBytes))
                        }
                    }
                    .frame(height: 4)
                }
            }
        }
    }

    private func chatTemplateSection(_ template: String) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("CHAT TEMPLATE")
                    .font(.system(size: 9, weight: .semibold))
                    .tracking(1.4)
                    .foregroundStyle(MarrowTheme.inkSecondary)
                Spacer()
                Button("Copy") {
                    NSPasteboard.general.clearContents()
                    NSPasteboard.general.setString(template, forType: .string)
                    store.flashToast("Copied chat template")
                }
                .font(.system(size: 9.5, weight: .medium))
                .buttonStyle(.borderless)
                .foregroundStyle(MarrowTheme.copper)
            }
            Text(template)
                .font(.system(size: 9, design: .monospaced))
                .foregroundStyle(MarrowTheme.inkPrimary.opacity(0.85))
                .textSelection(.enabled)
                .padding(9)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(MarrowTheme.surfaceRaised.opacity(0.6))
                .overlay(Rectangle().stroke(MarrowTheme.hairline, lineWidth: 1))
                .lineLimit(6)
        }
    }

    private func metadataSection(model: ModelDocument) -> some View {
        let filtered = model.metadata.filter {
            metadataQuery.isEmpty || $0.key.lowercased().contains(metadataQuery.lowercased()) || $0.value.displayString.lowercased().contains(metadataQuery.lowercased())
        }
        return VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("HEADER METADATA")
                    .font(.system(size: 9, weight: .semibold))
                    .tracking(1.4)
                    .foregroundStyle(MarrowTheme.inkSecondary)
                Spacer()
                Text("\(filtered.count)")
                    .font(.system(size: 9, design: .monospaced))
                    .foregroundStyle(MarrowTheme.inkSecondary)
            }
            TextField("Filter keys…", text: $metadataQuery)
                .textFieldStyle(.plain)
                .font(.system(size: 10.5, design: .monospaced))
                .padding(.horizontal, 7)
                .padding(.vertical, 4)
                .background(MarrowTheme.surfaceRaised.opacity(0.6))
                .overlay(Rectangle().stroke(MarrowTheme.hairline, lineWidth: 1))

            LazyVStack(alignment: .leading, spacing: 6) {
                ForEach(filtered.prefix(60)) { entry in
                    VStack(alignment: .leading, spacing: 1) {
                        Text(entry.key)
                            .font(.system(size: 9.5, design: .monospaced))
                            .foregroundStyle(MarrowTheme.inkSecondary)
                            .lineLimit(1)
                            .truncationMode(.middle)
                        Text(entry.value.displayString)
                            .font(.system(size: 10.5, design: .monospaced))
                            .foregroundStyle(MarrowTheme.inkPrimary)
                            .textSelection(.enabled)
                            .lineLimit(2)
                    }
                }
            }
            .padding(.top, 4)
        }
    }

    private var exportSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("EXPORT REPORT")
                .font(.system(size: 9, weight: .semibold))
                .tracking(1.4)
                .foregroundStyle(MarrowTheme.inkSecondary)
            HStack(spacing: 8) {
                Button("Markdown…") { store.exportReport(format: .markdown) }
                Button("JSON…") { store.exportReport(format: .json) }
            }
            .buttonStyle(.bordered)
            .controlSize(.small)
        }
    }

    private func kvRow(_ key: String, _ value: String, valueColor: Color = MarrowTheme.inkPrimary) -> some View {
        HStack {
            Text(key)
                .font(.system(size: 10.5))
                .foregroundStyle(MarrowTheme.inkSecondary)
            Spacer()
            Text(value)
                .font(.system(size: 10.5, weight: .semibold, design: .monospaced))
                .monospacedDigit()
                .foregroundStyle(valueColor)
        }
    }
}
