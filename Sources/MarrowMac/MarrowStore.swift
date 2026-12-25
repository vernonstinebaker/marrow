import SwiftUI
import AppKit
import MarrowCore

/// Observable application state store (`@Observable`, `@MainActor`, zero `ObservableObject`).
@MainActor
@Observable
final class MarrowStore {
    var discoveredModels: [DiscoveredModel] = []
    var openedModels: [ModelDocument] = []
    var activeModel: ModelDocument?
    var comparisonModel: ModelDocument?

    var selectedTensorName: String?
    var selectedDiffTensorName: String?
    var searchQuery: String = ""
    var selectedLayerFilter: Int?

    var mode: WorkspaceMode = .xray
    var colormap: HeatmapColormap = .copperCobalt
    var isInspectorPresented: Bool = true
    var showSpecimenBanner: Bool = true
    var forcedAppearance: AppearancePreference = .system

    var zoom: Float = 1.0
    var pan: CGPoint = .zero
    var hoveredUV: CGPoint?

    // Decoded state for active tensor
    var activeMatrix: WeightMatrix?
    var activeStats: WeightStatistics?
    var tensorDecodeError: String?

    // Diff state
    var activeDiff: TensorDiffResult?
    var diffError: String?

    // Floorplan parameters (Undo/Redo supported)
    var floorplanParams: MemoryFloorplanParameters = MemoryFloorplanParameters()
    var lastFitStatus: MemoryFitStatus?

    // Loading & error states
    var isLoading: Bool = false
    var loadError: String?
    var loadErrorURL: URL?

    // Toast feedback
    var toastMessage: String?

    enum AppearancePreference: String, CaseIterable, Identifiable {
        case system = "System"
        case light = "Light"
        case dark = "Dark"
        var id: String { rawValue }
    }

    init() {
        restorePreferences()
    }

    func bootstrap() {
        // Generate & register built-in real binary specimens + read-only cache scan
        var list: [DiscoveredModel] = []
        do {
            let specimens = try SpecimenGenerator.ensureSpecimens()
            list.append(contentsOf: specimens.discoveredModels)
            // Auto-load the default specimen so the signature moment is immediate on launch
            if activeModel == nil {
                openModel(url: specimens.qwenQ4URL, isSpecimen: true, autoPair: specimens.qwenF16URL)
            }
        } catch {
            loadError = error.localizedDescription
        }
        let cached = ModelDiscovery.scanStandardCaches()
        list.append(contentsOf: cached)
        discoveredModels = list
    }

    func openModel(url: URL, isSpecimen: Bool = false, autoPair: URL? = nil) {
        isLoading = true
        loadError = nil
        loadErrorURL = nil

        do {
            let doc = try ModelLoader.load(url: url, isSpecimen: isSpecimen)
            activeModel = doc
            if !openedModels.contains(where: { $0.url == doc.url }) {
                openedModels.append(doc)
            }
            if !discoveredModels.contains(where: { $0.url == doc.url }) {
                discoveredModels.insert(
                    DiscoveredModel(
                        id: doc.url,
                        url: doc.url,
                        name: doc.displayName,
                        source: isSpecimen ? .specimen : .userOpened,
                        sizeBytes: Int64(doc.totalFileBytes),
                        formatHint: doc.format
                    ),
                    at: 0
                )
            }

            // Pick a dramatic default weight matrix (exclude tiny scales/biases tensors)
            let defaultTensor = doc.tensorsByName["blk.4.ffn_down.weight"]
                ?? doc.tensorsByName["model.layers.3.mlp.down_proj.weight"]
                ?? doc.tensors.first(where: {
                    $0.role != "Quant Scales" && $0.role != "Quant Biases"
                    && ($0.name.contains("ffn_down") || $0.name.contains("down_proj"))
                    && $0.isMatrixCandidate && $0.dtype.isDequantizable
                })
                ?? doc.tensors.first(where: {
                    $0.role != "Quant Scales" && $0.role != "Quant Biases"
                    && $0.logicalShape.count >= 2 && $0.logicalShape[0] >= 16 && $0.logicalShape[1] >= 16
                    && $0.dtype.isDequantizable
                })
                ?? doc.tensors.first(where: { $0.isMatrixCandidate && $0.dtype.isDequantizable })
                ?? doc.tensors.first
            selectedLayerFilter = nil
            searchQuery = ""
            selectedTensorName = defaultTensor?.name
            selectedDiffTensorName = defaultTensor?.name
            zoom = 1.0
            pan = .zero
            hoveredUV = nil

            // Auto-clamp floorplan context to model's context length
            floorplanParams.contextLength = min(max(2048, floorplanParams.contextLength), max(2048, doc.architecture.contextLength))

            // Pair comparison model for Quant Diff
            if let pairURL = autoPair, let pairDoc = try? ModelLoader.load(url: pairURL, isSpecimen: isSpecimen) {
                comparisonModel = pairDoc
                if !openedModels.contains(where: { $0.url == pairDoc.url }) {
                    openedModels.append(pairDoc)
                }
            } else if comparisonModel == nil || comparisonModel?.url == doc.url {
                if let alt = discoveredModels.first(where: { $0.url != doc.url && $0.formatHint == doc.format }),
                   let altDoc = try? ModelLoader.load(url: alt.url, isSpecimen: alt.source == .specimen) {
                    comparisonModel = altDoc
                }
            }

            decodeSelectedTensor()
            recomputeDiff()
            showSpecimenBanner = doc.isSpecimen
            isLoading = false
        } catch {
            loadError = error.localizedDescription
            loadErrorURL = url
            activeModel = nil
            activeMatrix = nil
            activeStats = nil
            isLoading = false
        }
    }

    func closeActiveModel() {
        activeModel = nil
        activeMatrix = nil
        activeStats = nil
        selectedTensorName = nil
        loadError = nil
        loadErrorURL = nil
    }

    func selectTensor(_ name: String) {
        selectedTensorName = name
        selectedDiffTensorName = name
        zoom = 1.0
        pan = .zero
        hoveredUV = nil
        decodeSelectedTensor()
        recomputeDiff()
    }

    func stepTensor(delta: Int) {
        let list = filteredTensors
        guard !list.isEmpty else { return }
        guard let current = selectedTensorName,
              let idx = list.firstIndex(where: { $0.name == current }) else {
            selectTensor(list[0].name)
            return
        }
        let next = max(0, min(list.count - 1, idx + delta))
        selectTensor(list[next].name)
    }

    var filteredTensors: [TensorDescriptor] {
        guard let model = activeModel else { return [] }
        let q = searchQuery.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return model.tensors.filter { t in
            if let layer = selectedLayerFilter, t.layerIndex != layer { return false }
            if !q.isEmpty && !t.name.lowercased().contains(q) && !t.role.lowercased().contains(q) && !t.rawDTypeName.lowercased().contains(q) {
                return false
            }
            return true
        }
    }

    var selectedTensor: TensorDescriptor? {
        guard let model = activeModel, let name = selectedTensorName else { return nil }
        return model.tensorsByName[name]
    }

    var hoveredSample: HeatmapHoverSample? {
        guard let uv = hoveredUV, let m = activeMatrix, let s = activeStats else { return nil }
        let cx = (Double(uv.x) - 0.5) / Double(max(0.25, zoom)) + 0.5 + Double(pan.x)
        let cy = (Double(uv.y) - 0.5) / Double(max(0.25, zoom)) + 0.5 + Double(pan.y)
        guard cx >= 0, cx < 1, cy >= 0, cy < 1 else { return nil }
        let col = min(m.cols - 1, max(0, Int(cx * Double(m.cols))))
        let row = min(m.rows - 1, max(0, Int(cy * Double(m.rows))))
        let v = m.value(row: row, col: col)
        let sigma = s.stdDev > 1e-6 ? abs(v - s.mean) / s.stdDev : 0
        return HeatmapHoverSample(
            row: row, col: col,
            sourceRow: row * m.rowStride,
            sourceCol: col * m.colStride,
            value: v,
            sigmaScore: sigma
        )
    }

    func decodeSelectedTensor() {
        tensorDecodeError = nil
        guard let model = activeModel, let tensor = selectedTensor else {
            activeMatrix = nil
            activeStats = nil
            return
        }
        do {
            let matrix = try TensorDequantizer.dequantize(tensor: tensor, in: model, maxDimension: 256)
            activeMatrix = matrix
            activeStats = WeightAnalytics.analyze(matrix: matrix)
        } catch {
            activeMatrix = nil
            activeStats = nil
            tensorDecodeError = error.localizedDescription
        }
    }

    var sharedDiffTensorNames: [String] {
        guard let a = activeModel, let b = comparisonModel else { return [] }
        let setB = Set(b.tensors.filter(\.dtype.isDequantizable).map(\.name))
        return a.tensors
            .filter { $0.dtype.isDequantizable && setB.contains($0.name) }
            .map(\.name)
    }

    func selectComparisonModel(url: URL) {
        if let existing = openedModels.first(where: { $0.url == url }) {
            comparisonModel = existing
        } else if let loaded = try? ModelLoader.load(url: url, isSpecimen: discoveredModels.first(where: { $0.url == url })?.source == .specimen) {
            comparisonModel = loaded
            openedModels.append(loaded)
        }
        if let first = sharedDiffTensorNames.first, selectedDiffTensorName == nil || !sharedDiffTensorNames.contains(selectedDiffTensorName!) {
            selectedDiffTensorName = first
        }
        recomputeDiff()
    }

    func recomputeDiff() {
        diffError = nil
        activeDiff = nil
        guard let a = activeModel, let b = comparisonModel else {
            diffError = "Select a comparison model to diff quantized weights."
            return
        }
        let targetName = selectedDiffTensorName ?? sharedDiffTensorNames.first
        guard let name = targetName,
              let tA = a.tensorsByName[name],
              let tB = b.tensorsByName[name] else {
            diffError = "No matching tensor found between “\(a.displayName)” and “\(b.displayName)”."
            return
        }
        do {
            let mA = try TensorDequantizer.dequantize(tensor: tA, in: a, maxDimension: 256)
            let mB = try TensorDequantizer.dequantize(tensor: tB, in: b, maxDimension: 256)
            activeDiff = try WeightAnalytics.diff(a: mA, b: mB)
        } catch {
            diffError = error.localizedDescription
        }
    }

    var selectedHardware: MacHardwareProfile {
        MacHardwareProfile.catalog.first(where: { $0.id == floorplanParams.hardwareID })
            ?? MacHardwareProfile.detectHostMac()
    }

    var floorplanResult: MemoryFloorplanResult? {
        guard let model = activeModel else { return nil }
        return MemoryFloorplanEngine.compute(
            architecture: model.architecture,
            weightBytes: model.totalWeightBytes,
            parameters: floorplanParams,
            hardware: selectedHardware
        )
    }

    func updateFloorplan(undoManager: UndoManager?, _ mutate: (inout MemoryFloorplanParameters) -> Void) {
        let old = floorplanParams
        var next = old
        mutate(&next)
        guard next != old else { return }
        floorplanParams = next
        if let fit = floorplanResult?.fitStatus {
            if let prev = lastFitStatus, prev != fit {
                NSHapticFeedbackManager.defaultPerformer.perform(.alignment, performanceTime: .now)
            }
            lastFitStatus = fit
        }
        undoManager?.registerUndo(withTarget: self) { target in
            Task { @MainActor in
                target.updateFloorplan(undoManager: undoManager) { $0 = old }
            }
        }
        undoManager?.setActionName("Adjust Memory Floorplan")
    }

    func exportReport(format: ReportFormat) {
        guard let model = activeModel else { return }
        let panel = NSSavePanel()
        panel.nameFieldStringValue = "\(model.displayName)-marrow-report.\(format == .markdown ? "md" : "json")"
        guard panel.runModal() == .OK, let dest = panel.url else { return }
        do {
            if format == .markdown {
                let text = ReportExporter.markdown(model: model, selectedTensor: selectedTensor, stats: activeStats, floorplan: floorplanResult)
                try text.write(to: dest, atomically: true, encoding: .utf8)
            } else {
                let data = try ReportExporter.json(model: model, selectedTensor: selectedTensor, stats: activeStats, floorplan: floorplanResult)
                try data.write(to: dest)
            }
            flashToast("Exported \(dest.lastPathComponent)")
        } catch {
            flashToast("Export failed: \(error.localizedDescription)")
        }
    }

    enum ReportFormat {
        case markdown, json
    }

    func flashToast(_ message: String) {
        toastMessage = message
        Task {
            try? await Task.sleep(for: .seconds(2.2))
            if self.toastMessage == message {
                self.toastMessage = nil
            }
        }
    }

    func savePreferences() {
        let defaults = UserDefaults.standard
        defaults.set(isInspectorPresented, forKey: "marrow.inspector")
        defaults.set(forcedAppearance.rawValue, forKey: "marrow.appearance")
        defaults.set(colormap.rawValue, forKey: "marrow.colormap")
    }

    private func restorePreferences() {
        let defaults = UserDefaults.standard
        if defaults.object(forKey: "marrow.inspector") != nil {
            isInspectorPresented = defaults.bool(forKey: "marrow.inspector")
        }
        if let raw = defaults.string(forKey: "marrow.appearance"), let pref = AppearancePreference(rawValue: raw) {
            forcedAppearance = pref
        }
        if defaults.object(forKey: "marrow.colormap") != nil,
           let cmap = HeatmapColormap(rawValue: defaults.integer(forKey: "marrow.colormap")) {
            colormap = cmap
        }
    }

    var effectiveColorScheme: ColorScheme? {
        switch forcedAppearance {
        case .system: nil
        case .light: .light
        case .dark: .dark
        }
    }

    static var versionLabel: String {
        let info = Bundle.main.infoDictionary
        let short = info?["CFBundleShortVersionString"] as? String ?? "dev"
        let build = info?["CFBundleVersion"] as? String ?? "0"
        let commit = info?["GitCommit"] as? String ?? "local"
        return "\(short) (\(build), \(commit))"
    }
}
