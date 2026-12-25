import SwiftUI
import AppKit
import UniformTypeIdentifiers
import MarrowCore

/// Main application window shell with NavigationSplitView, mode toolbar, specimen banner,
/// drag-and-drop model loading, empty/error states, and collapsible Inspector.
struct MarrowWindowView: View {
    @Bindable var store: MarrowStore
    @FocusState private var isSearchFocused: Bool
    @State private var isDropTargeted: Bool = false
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        NavigationSplitView {
            MarrowSidebarView(
                store: store,
                isSearchFocused: $isSearchFocused,
                onOpenPanel: openFilePanel
            )
            .navigationSplitViewColumnWidth(min: 220, ideal: 254, max: 320)
        } detail: {
            ZStack(alignment: .bottom) {
                HStack(spacing: 0) {
                    VStack(spacing: 0) {
                        if store.showSpecimenBanner, let model = store.activeModel, model.isSpecimen {
                            specimenBanner
                        }

                        if store.activeModel != nil {
                            modeTabStrip
                        }

                        if store.isLoading {
                            loadingView
                        } else if let err = store.loadError {
                            errorView(message: err, url: store.loadErrorURL)
                        } else if store.activeModel == nil {
                            emptyStateView
                        } else {
                            activeModeContent
                        }
                    }
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .background(MarrowTheme.canvas)

                    if store.isInspectorPresented && store.activeModel != nil {
                        Rectangle()
                            .fill(MarrowTheme.hairline)
                            .frame(width: 1)
                        MarrowInspectorView(store: store)
                            .frame(width: 274)
                            .transition(reduceMotion ? .identity : .move(edge: .trailing).combined(with: .opacity))
                    }
                }

                if let toast = store.toastMessage {
                    Text(toast)
                        .font(.system(size: 11.5, weight: .medium, design: .monospaced))
                        .foregroundStyle(MarrowTheme.inkPrimary)
                        .padding(.horizontal, 14)
                        .padding(.vertical, 8)
                        .background(MarrowTheme.surfaceRaised)
                        .overlay(Rectangle().stroke(MarrowTheme.copper.opacity(0.6), lineWidth: 1))
                        .shadow(color: .black.opacity(0.25), radius: 12, y: 4)
                        .padding(.bottom, 18)
                }

                if isDropTargeted {
                    dropOverlay
                }
            }
        }
        .toolbar {
            ToolbarItem(placement: .principal) {
                Picker("Workspace Mode", selection: Binding(
                    get: { store.mode },
                    set: { m in
                        if reduceMotion { store.mode = m }
                        else { withAnimation(.spring(duration: 0.28, bounce: 0.08)) { store.mode = m } }
                    }
                )) {
                    ForEach(WorkspaceMode.allCases) { m in
                        Label(m.rawValue, systemImage: m.symbol).tag(m)
                    }
                }
                .pickerStyle(.segmented)
                .frame(width: 260)
                .accessibilityLabel("Workspace mode")
            }

            ToolbarItemGroup(placement: .primaryAction) {
                Menu {
                    Picker("Appearance", selection: Binding(
                        get: { store.forcedAppearance },
                        set: { pref in
                            store.forcedAppearance = pref
                            store.savePreferences()
                        }
                    )) {
                        ForEach(MarrowStore.AppearancePreference.allCases) { pref in
                            Text(pref.rawValue).tag(pref)
                        }
                    }
                } label: {
                    Image(systemName: store.forcedAppearance == .light ? "sun.max" : (store.forcedAppearance == .dark ? "moon" : "circle.lefthalf.filled"))
                }
                .help("Appearance")
                .accessibilityLabel("Appearance mode")

                Button {
                    if reduceMotion { store.isInspectorPresented.toggle() }
                    else { withAnimation(.spring(duration: 0.26, bounce: 0.06)) { store.isInspectorPresented.toggle() } }
                    store.savePreferences()
                } label: {
                    Image(systemName: "sidebar.right")
                }
                .help("Toggle Inspector (⌥⌘I)")
                .accessibilityLabel("Toggle metadata inspector")
            }
        }
        .navigationTitle(store.activeModel?.displayName ?? "Marrow")
        .navigationSubtitle(store.activeModel.map { "\($0.primaryQuantLabel) · \(ByteFormat.string($0.totalWeightBytes))" } ?? "")
        .onDrop(of: [.fileURL], isTargeted: $isDropTargeted) { providers in
            handleDrop(providers: providers)
        }
        .onKeyPress(characters: CharacterSet(charactersIn: "/")) { _ in
            isSearchFocused = true
            return .handled
        }
        .onKeyPress(.upArrow) {
            store.stepTensor(delta: -1)
            return .handled
        }
        .onKeyPress(.downArrow) {
            store.stepTensor(delta: 1)
            return .handled
        }
        .preferredColorScheme(store.effectiveColorScheme)
    }

    @ViewBuilder
    private var activeModeContent: some View {
        switch store.mode {
        case .xray:
            WeightXRayView(store: store)
        case .memory:
            MemoryFloorplanView(store: store)
        case .diff:
            QuantDiffView(store: store)
        }
    }

    private var modeTabStrip: some View {
        HStack(spacing: 4) {
            ForEach(Array(WorkspaceMode.allCases.enumerated()), id: \.element.id) { idx, m in
                let isActive = store.mode == m
                Button {
                    if reduceMotion { store.mode = m }
                    else { withAnimation(.spring(duration: 0.26, bounce: 0.08)) { store.mode = m } }
                } label: {
                    HStack(spacing: 6) {
                        Image(systemName: m.symbol)
                            .font(.system(size: 10.5))
                        Text(m.rawValue)
                            .font(.system(size: 11.5, weight: isActive ? .semibold : .medium))
                        Text("⌘\(idx + 1)")
                            .font(.system(size: 9, design: .monospaced))
                            .foregroundStyle(isActive ? MarrowTheme.copper : MarrowTheme.inkSecondary.opacity(0.65))
                    }
                    .foregroundStyle(isActive ? MarrowTheme.inkPrimary : MarrowTheme.inkSecondary)
                    .padding(.horizontal, 11)
                    .padding(.vertical, 5)
                    .background(isActive ? MarrowTheme.surfaceRaised.opacity(0.95) : Color.clear)
                    .overlay(
                        Rectangle()
                            .frame(height: isActive ? 2 : 0)
                            .foregroundStyle(MarrowTheme.copper),
                        alignment: .bottom
                    )
                }
                .buttonStyle(.plain)
                .accessibilityLabel("\(m.rawValue) view, Command \(idx + 1)")
            }
            Spacer()
            Button {
                if reduceMotion { store.isInspectorPresented.toggle() }
                else { withAnimation(.spring(duration: 0.24, bounce: 0.06)) { store.isInspectorPresented.toggle() } }
                store.savePreferences()
            } label: {
                HStack(spacing: 4) {
                    Image(systemName: "sidebar.right")
                    Text("Inspector")
                }
                .font(.system(size: 10.5, weight: .medium))
                .foregroundStyle(store.isInspectorPresented ? MarrowTheme.inkPrimary : MarrowTheme.inkSecondary)
                .padding(.horizontal, 8)
                .padding(.vertical, 4)
            }
            .buttonStyle(.plain)
            .help("Toggle Inspector (⌥⌘I)")
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 4)
        .background(MarrowTheme.surface.opacity(0.88))
        .overlay(Rectangle().frame(height: 1).foregroundStyle(MarrowTheme.hairline), alignment: .bottom)
    }

    private var specimenBanner: some View {
        HStack(spacing: 10) {
            Image(systemName: "shippingbox")
                .font(.system(size: 10.5))
                .foregroundStyle(MarrowTheme.copper)
            Text("Bundled real-binary specimen — drop any .gguf, .safetensors, or MLX folder to inspect your own model.")
                .font(.system(size: 11))
                .foregroundStyle(MarrowTheme.inkPrimary.opacity(0.88))
                .lineLimit(1)
                .truncationMode(.tail)
            Spacer(minLength: 8)
            Button("Open Model…") { openFilePanel() }
                .font(.system(size: 10.5, weight: .semibold))
                .buttonStyle(.borderless)
                .foregroundStyle(MarrowTheme.copper)
                .fixedSize()
            Button {
                store.showSpecimenBanner = false
            } label: {
                Image(systemName: "xmark")
                    .font(.system(size: 10))
                    .foregroundStyle(MarrowTheme.inkSecondary)
            }
            .buttonStyle(.borderless)
            .accessibilityLabel("Dismiss specimen banner")
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 7)
        .background(MarrowTheme.copper.opacity(0.10))
        .overlay(Rectangle().frame(height: 1).foregroundStyle(MarrowTheme.copper.opacity(0.28)), alignment: .bottom)
    }

    private var loadingView: some View {
        VStack(spacing: 12) {
            ProgressView()
                .controlSize(.large)
            Text("Mapping model via POSIX mmap…")
                .font(.system(size: 12, design: .monospaced))
                .foregroundStyle(MarrowTheme.inkSecondary)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    private func errorView(message: String, url: URL?) -> some View {
        VStack(spacing: 16) {
            Image(systemName: "exclamationmark.triangle")
                .font(.system(size: 36, weight: .light))
                .foregroundStyle(MarrowTheme.vermilion)
            Text("Could not inspect model")
                .font(.system(size: 18, weight: .semibold))
                .foregroundStyle(MarrowTheme.inkPrimary)
            Text(message)
                .font(.system(size: 12, design: .monospaced))
                .foregroundStyle(MarrowTheme.inkSecondary)
                .multilineTextAlignment(.center)
                .frame(maxWidth: 460)
            if let u = url {
                Text(u.path)
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(MarrowTheme.inkSecondary.opacity(0.75))
                    .lineLimit(1)
                    .truncationMode(.middle)
                    .frame(maxWidth: 460)
            }
            HStack(spacing: 12) {
                Button("Open Another Model…") { openFilePanel() }
                    .buttonStyle(.borderedProminent)
                    .tint(MarrowTheme.copper)
                Button("Load Specimen") {
                    if let first = store.discoveredModels.first(where: { $0.source == .specimen }) {
                        store.openModel(url: first.url, isSpecimen: true)
                    }
                }
                .buttonStyle(.bordered)
            }
        }
        .padding(32)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(MarrowTheme.canvas)
    }

    private var emptyStateView: some View {
        VStack(spacing: 18) {
            ZStack {
                RoundedRectangle(cornerRadius: 12)
                    .strokeBorder(style: StrokeStyle(lineWidth: 1.5, dash: [6, 5]))
                    .foregroundStyle(MarrowTheme.hairline)
                    .frame(width: 148, height: 104)
                HStack(spacing: 5) {
                    ForEach(0..<5) { i in
                        RoundedRectangle(cornerRadius: 2)
                            .fill(i == 3 ? MarrowTheme.vermilion : (i % 2 == 0 ? MarrowTheme.copper : MarrowTheme.cobalt))
                            .frame(width: 14, height: i == 3 ? 52 : CGFloat(24 + i * 6))
                    }
                }
            }
            Text("Inspect inside any local AI model")
                .font(.system(size: 20, weight: .semibold))
                .foregroundStyle(MarrowTheme.inkPrimary)
            Text("Drop a .gguf, .safetensors, or MLX folder here.\nMarrow maps it zero-copy in milliseconds — nothing is loaded into RAM or sent anywhere.")
                .font(.system(size: 13))
                .foregroundStyle(MarrowTheme.inkSecondary)
                .multilineTextAlignment(.center)
                .frame(maxWidth: 420)
            HStack(spacing: 12) {
                Button("Open Model…") { openFilePanel() }
                    .buttonStyle(.borderedProminent)
                    .tint(MarrowTheme.copper)
                if let spec = store.discoveredModels.first(where: { $0.name.contains("Q4_K_M") }) {
                    Button("Qwen3 Q4_K_M") {
                        store.openModel(url: spec.url, isSpecimen: true)
                    }
                    .buttonStyle(.bordered)
                }
                if let moe = store.discoveredModels.first(where: { $0.name.contains("NanoMoE") }) {
                    Button("NanoMoE MLX 4-bit") {
                        store.openModel(url: moe.url, isSpecimen: true)
                    }
                    .buttonStyle(.bordered)
                }
            }
        }
        .padding(36)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(MarrowTheme.canvas)
    }

    private var dropOverlay: some View {
        ZStack {
            MarrowTheme.canvas.opacity(0.86)
            RoundedRectangle(cornerRadius: 10)
                .strokeBorder(MarrowTheme.copper, style: StrokeStyle(lineWidth: 2, dash: [8, 6]))
                .padding(24)
            VStack(spacing: 8) {
                Image(systemName: "arrow.down.doc")
                    .font(.system(size: 32, weight: .light))
                    .foregroundStyle(MarrowTheme.copper)
                Text("Drop to X-ray with zero-copy mmap")
                    .font(.system(size: 15, weight: .semibold))
                    .foregroundStyle(MarrowTheme.inkPrimary)
            }
        }
        .allowsHitTesting(false)
    }

    func openFilePanel() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        panel.message = "Select a .gguf file, .safetensors file, or MLX model directory."
        if panel.runModal() == .OK, let url = panel.url {
            store.openModel(url: url)
        }
    }

    private func handleDrop(providers: [NSItemProvider]) -> Bool {
        guard let provider = providers.first(where: { $0.hasItemConformingToTypeIdentifier(UTType.fileURL.identifier) }) else {
            return false
        }
        provider.loadItem(forTypeIdentifier: UTType.fileURL.identifier, options: nil) { item, _ in
            guard let data = item as? Data,
                  let url = URL(dataRepresentation: data, relativeTo: nil) else { return }
            Task { @MainActor in
                store.openModel(url: url)
            }
        }
        return true
    }
}
