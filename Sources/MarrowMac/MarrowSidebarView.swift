import SwiftUI
import MarrowCore

/// Sidebar containing Model Library (Specimens + Local Cache discovery),
/// Transformer Layer Spine (quant-mix bar chart), and searchable Tensor list.
struct MarrowSidebarView: View {
    @Bindable var store: MarrowStore
    @FocusState.Binding var isSearchFocused: Bool
    let onOpenPanel: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            brandHeader
            Divider().overlay(MarrowTheme.hairline)

            modelPickerSection
            Divider().overlay(MarrowTheme.hairline)

            if let model = store.activeModel {
                if !model.layers.isEmpty {
                    layerSpineSection(model: model)
                    Divider().overlay(MarrowTheme.hairline)
                }
                tensorListSection
            } else {
                Spacer()
                Text("Drop a .gguf, .safetensors,\nor MLX folder to inspect.")
                    .font(.system(size: 11.5))
                    .foregroundStyle(MarrowTheme.inkSecondary)
                    .multilineTextAlignment(.center)
                    .frame(maxWidth: .infinity)
                    .padding()
                Spacer()
            }

            Divider().overlay(MarrowTheme.hairline)
            hostFooter
        }
        .background(MarrowTheme.surface)
    }

    private var brandHeader: some View {
        HStack(spacing: 8) {
            Text("MARROW")
                .font(.system(size: 11, weight: .bold))
                .tracking(2.2)
                .foregroundStyle(MarrowTheme.inkPrimary)
            Spacer()
            Text("MMAP")
                .font(.system(size: 8.5, weight: .bold, design: .monospaced))
                .padding(.horizontal, 5)
                .padding(.vertical, 2)
                .background(MarrowTheme.copper.opacity(0.16))
                .foregroundStyle(MarrowTheme.copper)
                .clipShape(RoundedRectangle(cornerRadius: 3))
                .help("Zero-copy POSIX mmap: model weights are mapped directly from disk without copying gigabytes into RAM.")
            Button(action: onOpenPanel) {
                Image(systemName: "folder.badge.plus")
                    .font(.system(size: 12))
            }
            .buttonStyle(.borderless)
            .help("Open Model… (⌘O)")
            .accessibilityLabel("Open model file or folder")
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 11)
    }

    private var modelPickerSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("MODELS")
                    .font(.system(size: 9, weight: .semibold))
                    .tracking(1.4)
                    .foregroundStyle(MarrowTheme.inkSecondary)
                Spacer()
                if let m = store.activeModel {
                    Text(m.isSpecimen ? "SPECIMEN" : "LOCAL")
                        .font(.system(size: 8, weight: .bold, design: .monospaced))
                        .foregroundStyle(m.isSpecimen ? MarrowTheme.copper : MarrowTheme.teal)
                }
            }

            Menu {
                ForEach(store.discoveredModels) { item in
                    Button {
                        store.openModel(url: item.url, isSpecimen: item.source == .specimen)
                    } label: {
                        Text("\(item.name)  ·  \(item.formatHint.rawValue) · \(ByteFormat.string(item.sizeBytes))")
                    }
                }
                Divider()
                Button("Open File or MLX Folder…", action: onOpenPanel)
            } label: {
                HStack(spacing: 8) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text(store.activeModel?.displayName ?? "No model loaded")
                            .font(.system(size: 11, weight: .semibold, design: .monospaced))
                            .foregroundStyle(MarrowTheme.inkPrimary)
                            .lineLimit(1)
                            .truncationMode(.tail)
                        if let m = store.activeModel {
                            Text("\(m.format.rawValue) · \(m.architecture.attentionDescription) · \(String(format: "%.2f", m.averageBitsPerWeight)) bpw")
                                .font(.system(size: 9.5, design: .monospaced))
                                .foregroundStyle(MarrowTheme.inkSecondary)
                        } else {
                            Text("Choose specimen or local model")
                                .font(.system(size: 9.5))
                                .foregroundStyle(MarrowTheme.inkSecondary)
                        }
                    }
                    Spacer()
                    Image(systemName: "chevron.up.chevron.down")
                        .font(.system(size: 10))
                        .foregroundStyle(MarrowTheme.inkSecondary)
                }
                .padding(.horizontal, 9)
                .padding(.vertical, 7)
                .background(MarrowTheme.surfaceRaised.opacity(0.65))
                .overlay(Rectangle().stroke(MarrowTheme.hairline, lineWidth: 1))
            }
            .buttonStyle(.plain)
            .accessibilityLabel("Active model selector")
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
    }

    private func layerSpineSection(model: ModelDocument) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("LAYER SPINE")
                    .font(.system(size: 9, weight: .semibold))
                    .tracking(1.4)
                    .foregroundStyle(MarrowTheme.inkSecondary)
                    .help("Per-layer quantization mix: Cobalt = Q4, Copper = Q8, Teal = FP16/BF16.")
                Spacer()
                if store.selectedLayerFilter != nil {
                    Button("All") {
                        store.selectedLayerFilter = nil
                    }
                    .font(.system(size: 9.5, weight: .medium))
                    .buttonStyle(.borderless)
                    .foregroundStyle(MarrowTheme.copper)
                } else {
                    Text("\(model.layers.count) layers")
                        .font(.system(size: 9, design: .monospaced))
                        .foregroundStyle(MarrowTheme.inkSecondary)
                }
            }
            .padding(.horizontal, 14)

            ScrollView {
                LazyVStack(spacing: 2) {
                    ForEach(model.layers) { layer in
                        LayerSpineRow(
                            layer: layer,
                            isSelected: store.selectedLayerFilter == layer.index,
                            isActiveTensorLayer: store.selectedTensor?.layerIndex == layer.index
                        ) {
                            if store.selectedLayerFilter == layer.index {
                                store.selectedLayerFilter = nil
                            } else {
                                store.selectedLayerFilter = layer.index
                                if let first = model.tensors.first(where: { $0.layerIndex == layer.index && $0.isMatrixCandidate }) {
                                    store.selectTensor(first.name)
                                }
                            }
                        }
                    }
                }
                .padding(.horizontal, 10)
            }
            .frame(maxHeight: 196)
        }
        .padding(.vertical, 10)
    }

    private var tensorListSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 6) {
                Image(systemName: "magnifyingglass")
                    .font(.system(size: 10))
                    .foregroundStyle(MarrowTheme.inkSecondary)
                TextField("Filter tensors (/)", text: $store.searchQuery)
                    .textFieldStyle(.plain)
                    .font(.system(size: 11, design: .monospaced))
                    .focused($isSearchFocused)
                if !store.searchQuery.isEmpty {
                    Button {
                        store.searchQuery = ""
                    } label: {
                        Image(systemName: "xmark.circle.fill")
                            .font(.system(size: 10))
                            .foregroundStyle(MarrowTheme.inkSecondary)
                    }
                    .buttonStyle(.borderless)
                }
            }
            .padding(.horizontal, 8)
            .padding(.vertical, 5)
            .background(MarrowTheme.surfaceRaised.opacity(0.6))
            .overlay(Rectangle().stroke(MarrowTheme.hairline, lineWidth: 1))
            .padding(.horizontal, 14)

            ScrollViewReader { proxy in
                ScrollView {
                    LazyVStack(spacing: 1) {
                        ForEach(store.filteredTensors) { tensor in
                            TensorListRow(
                                tensor: tensor,
                                isSelected: store.selectedTensorName == tensor.name
                            ) {
                                store.selectTensor(tensor.name)
                            }
                            .id(tensor.name)
                        }
                    }
                    .padding(.horizontal, 10)
                    .padding(.bottom, 8)
                }
                .onAppear {
                    if let name = store.selectedTensorName {
                        proxy.scrollTo(name, anchor: .center)
                    }
                }
                .onChange(of: store.selectedTensorName) { _, next in
                    if let name = next {
                        withAnimation(.easeOut(duration: 0.16)) {
                            proxy.scrollTo(name, anchor: .center)
                        }
                    }
                }
            }
        }
        .padding(.top, 10)
    }

    private var hostFooter: some View {
        let host = MacHardwareProfile.detectHostMac()
        return HStack(spacing: 6) {
            Circle()
                .fill(MarrowTheme.teal)
                .frame(width: 6, height: 6)
            Text("THIS MAC · \(host.chipLabel.uppercased()) · \(ByteFormat.string(host.totalMemoryBytes))")
                .font(.system(size: 8.5, weight: .medium, design: .monospaced))
                .foregroundStyle(MarrowTheme.inkSecondary)
                .lineLimit(1)
            Spacer()
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 9)
    }
}

struct LayerSpineRow: View {
    let layer: LayerSummary
    let isSelected: Bool
    let isActiveTensorLayer: Bool
    let action: () -> Void

    private let families: [QuantFamily] = [.q4, .q6, .q8, .fp, .q23, .other]

    var body: some View {
        Button(action: action) {
            HStack(spacing: 8) {
                Text(String(format: "L%02d", layer.index))
                    .font(.system(size: 9.5, weight: isActiveTensorLayer ? .bold : .regular, design: .monospaced))
                    .foregroundStyle(isActiveTensorLayer ? MarrowTheme.copper : MarrowTheme.inkSecondary)
                    .frame(width: 24, alignment: .leading)

                Circle()
                    .fill(layer.fraction(for: .q8) > 0.25 ? MarrowTheme.copper : Color.clear)
                    .frame(width: 4, height: 4)

                GeometryReader { geo in
                    HStack(spacing: 1) {
                        ForEach(families, id: \.self) { fam in
                            let frac = layer.fraction(for: fam)
                            if frac > 0.01 {
                                Rectangle()
                                    .fill(MarrowTheme.color(for: fam))
                                    .frame(width: max(2, (geo.size.width - 4) * frac))
                            }
                        }
                    }
                }
                .frame(height: 7)

                Text(layer.dominantDType.shortLabel)
                    .font(.system(size: 8.5, design: .monospaced))
                    .foregroundStyle(MarrowTheme.inkSecondary)
                    .lineLimit(1)
                    .frame(width: 38, alignment: .trailing)
            }
            .padding(.horizontal, 6)
            .padding(.vertical, 3.5)
            .background(isSelected ? MarrowTheme.copper.opacity(0.16) : (isActiveTensorLayer ? MarrowTheme.inkPrimary.opacity(0.05) : Color.clear))
        }
        .buttonStyle(.plain)
        .accessibilityLabel("Layer \(layer.index), dominant quantization \(layer.dominantDType.rawValue)")
    }
}

struct TensorListRow: View {
    let tensor: TensorDescriptor
    let isSelected: Bool
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            HStack(spacing: 6) {
                Rectangle()
                    .fill(MarrowTheme.color(for: tensor.dtype.family))
                    .frame(width: 3, height: 22)
                VStack(alignment: .leading, spacing: 1) {
                    Text(tensor.name)
                        .font(.system(size: 10.5, weight: isSelected ? .semibold : .regular, design: .monospaced))
                        .foregroundStyle(isSelected ? MarrowTheme.inkPrimary : MarrowTheme.inkPrimary.opacity(0.84))
                        .lineLimit(1)
                        .truncationMode(.middle)
                    Text("\(tensor.shapeDescription) · \(tensor.rawDTypeName)")
                        .font(.system(size: 9, design: .monospaced))
                        .foregroundStyle(MarrowTheme.inkSecondary)
                        .lineLimit(1)
                }
                Spacer(minLength: 0)
            }
            .padding(.horizontal, 4)
            .padding(.vertical, 3)
            .background(isSelected ? MarrowTheme.copper.opacity(0.14) : Color.clear)
        }
        .buttonStyle(.plain)
        .accessibilityLabel("\(tensor.name), \(tensor.rawDTypeName), shape \(tensor.shapeDescription)")
    }
}
