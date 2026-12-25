import SwiftUI
import AppKit
import ImageIO
import UniformTypeIdentifiers
import MarrowCore

@main
struct MarrowApp: App {
    @State private var store = MarrowStore()
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var appDelegate

    var body: some Scene {
        WindowGroup {
            MarrowWindowView(store: store)
                .frame(minWidth: 740, minHeight: 500)
                .onAppear {
                    store.bootstrap()
                    appDelegate.store = store
                    if let idx = CommandLine.arguments.firstIndex(of: "--capture-suite"),
                       idx + 1 < CommandLine.arguments.count {
                        let outDir = URL(fileURLWithPath: CommandLine.arguments[idx + 1])
                        Task { @MainActor in
                            await CaptureHarness.run(store: store, outputDirectory: outDir)
                        }
                    }
                }
        }
        .defaultSize(width: 1320, height: 840)
        .commands {
            CommandGroup(replacing: .newItem) {
                Button("Open Model…") {
                    let panel = NSOpenPanel()
                    panel.canChooseFiles = true
                    panel.canChooseDirectories = true
                    if panel.runModal() == .OK, let url = panel.url {
                        store.openModel(url: url)
                    }
                }
                .keyboardShortcut("o", modifiers: .command)

                Button("Close Model") {
                    store.closeActiveModel()
                }
                .keyboardShortcut("w", modifiers: [.command, .shift])
                .disabled(store.activeModel == nil)

                Divider()

                Menu("Export Report") {
                    Button("Markdown…") { store.exportReport(format: .markdown) }
                        .keyboardShortcut("e", modifiers: .command)
                    Button("JSON…") { store.exportReport(format: .json) }
                        .keyboardShortcut("e", modifiers: [.command, .shift])
                }
                .disabled(store.activeModel == nil)
            }

            CommandGroup(after: .toolbar) {
                Picker("Workspace Mode", selection: Binding(
                    get: { store.mode },
                    set: { store.mode = $0 }
                )) {
                    Text("Weight X-Ray").tag(WorkspaceMode.xray)
                    Text("Memory Floorplan").tag(WorkspaceMode.memory)
                    Text("Quant Diff").tag(WorkspaceMode.diff)
                }

                Divider()

                Button("Weight X-Ray") { store.mode = .xray }.keyboardShortcut("1", modifiers: .command)
                Button("Unified Memory Floorplan") { store.mode = .memory }.keyboardShortcut("2", modifiers: .command)
                Button("Quant Diff") { store.mode = .diff }.keyboardShortcut("3", modifiers: .command)

                Divider()

                Button("Toggle Inspector") {
                    store.isInspectorPresented.toggle()
                    store.savePreferences()
                }
                .keyboardShortcut("i", modifiers: [.command, .option])

                Button("Zoom In") { store.zoom = min(16.0, store.zoom * 1.35) }
                    .keyboardShortcut("=", modifiers: .command)
                Button("Zoom Out") { store.zoom = max(0.8, store.zoom / 1.35) }
                    .keyboardShortcut("-", modifiers: .command)
                Button("Reset Viewport") { store.zoom = 1.0; store.pan = .zero }
                    .keyboardShortcut("0", modifiers: .command)
            }

            CommandGroup(replacing: .appInfo) {
                Button("About Marrow") {
                    NSApp.orderFrontStandardAboutPanel(options: [
                        .applicationName: "Marrow",
                        .applicationVersion: MarrowStore.versionLabel,
                        .credits: NSAttributedString(string: "Zero-copy Metal X-ray for local AI models.\nBuilt with Swift, SwiftUI, AppKit, Accelerate & Metal 4.")
                    ])
                }
            }
        }
    }
}

final class AppDelegate: NSObject, NSApplicationDelegate {
    var store: MarrowStore?

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        true
    }
}

/// Deterministic in-app capture harness used during unattended visual QA rounds.
/// Captures the real AppKit window AND composites the live offscreen Metal render target
/// directly into the Metal viewport rect so screenshots accurately depict every shader frame.
@MainActor
enum CaptureHarness {
    static func run(store: MarrowStore, outputDirectory: URL) async {
        let fm = FileManager.default
        try? fm.createDirectory(at: outputDirectory, withIntermediateDirectories: true)

        func waitFrames(_ ms: UInt64 = 350) async {
            try? await Task.sleep(nanoseconds: ms * 1_000_000)
        }

        await waitFrames(700)
        guard let window = NSApp.windows.first(where: { $0.isVisible }) ?? NSApp.windows.first else {
            fputs("CAPTURE ERROR: no window\n", stderr)
            NSApp.terminate(nil)
            return
        }

        // Capture helper: caches window content view + composites any active MTKView's live Metal render
        func snap(_ name: String, metalID: String?) async {
            window.contentView?.needsLayout = true
            window.contentView?.layoutSubtreeIfNeeded()
            await waitFrames(280)
            guard let content = window.contentView else { return }
            let bounds = content.bounds
            guard let rep = content.bitmapImageRepForCachingDisplay(in: bounds) else { return }
            content.cacheDisplay(in: bounds, to: rep)

            guard let baseCG = rep.cgImage else { return }
            let w = baseCG.width
            let h = baseCG.height
            let scaleX = CGFloat(w) / max(1, bounds.width)
            let scaleY = CGFloat(h) / max(1, bounds.height)

            let cs = CGColorSpaceCreateDeviceRGB()
            guard let ctx = CGContext(
                data: nil, width: w, height: h,
                bitsPerComponent: 8, bytesPerRow: w * 4, space: cs,
                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
            ) else { return }
            ctx.draw(baseCG, in: CGRect(x: 0, y: 0, width: w, height: h))

            // Composite live Metal shader output directly over the MTKView frame (handling AppKit flipped coords)
            if let mid = metalID,
               let renderer = MetalHeatmapView.registry[mid],
               let mtkView = renderer.attachedView,
               mtkView.window === window,
               mtkView.bounds.width > 10,
               mtkView.bounds.height > 10 {
                let rectInContent = mtkView.convert(mtkView.bounds, to: content)
                let snapSize = CGSize(width: rectInContent.width * scaleX, height: rectInContent.height * scaleY)
                if let metalCG = renderer.renderSnapshot(size: snapSize) {
                    let cgY = content.isFlipped ? (bounds.height - rectInContent.maxY) : rectInContent.origin.y
                    let drawRect = CGRect(
                        x: rectInContent.origin.x * scaleX,
                        y: cgY * scaleY,
                        width: rectInContent.width * scaleX,
                        height: rectInContent.height * scaleY
                    )
                    ctx.draw(metalCG, in: drawRect)
                }
            }

            if let finalCG = ctx.makeImage() {
                let destURL = outputDirectory.appendingPathComponent("\(name).png")
                if let dest = CGImageDestinationCreateWithURL(destURL as CFURL, UTType.png.identifier as CFString, 1, nil) {
                    CGImageDestinationAddImage(dest, finalCG, nil)
                    CGImageDestinationFinalize(dest)
                    print("CAPTURED \(name).png (\(finalCG.width)x\(finalCG.height))")
                }
            }
        }

        // Standard window size
        window.setContentSize(NSSize(width: 1320, height: 840))
        store.forcedAppearance = .dark
        store.isInspectorPresented = true
        store.mode = .xray
        store.colormap = .copperCobalt
        store.zoom = 1.0
        store.pan = .zero
        store.hoveredUV = CGPoint(x: 0.32, y: 0.23)
        await snap("01_xray_dark", metalID: "xray")

        // Outlier Spotlight colormap
        store.colormap = .outlierSpotlight
        store.hoveredUV = nil
        await snap("02_xray_outlier_spotlight", metalID: "xray")

        // Zoomed-in cell inspection showing crisp gridlines
        store.colormap = .copperCobalt
        store.zoom = 4.2
        store.pan = CGPoint(x: -0.18, y: -0.22)
        await snap("03_xray_zoomed_cells", metalID: "xray")

        // Light appearance (Archival Paper)
        store.zoom = 1.0
        store.pan = .zero
        store.forcedAppearance = .light
        await snap("04_xray_light", metalID: "xray")

        // Unified Memory Floorplan — Comfortable (This Mac 64 GiB) & Swapping (M2 Air 8 GiB)
        store.forcedAppearance = .dark
        store.mode = .memory
        store.floorplanParams.hardwareID = "host"
        store.floorplanParams.contextLength = 32768
        store.floorplanParams.kvPrecision = .fp16
        await snap("05_memory_comfortable_dark", metalID: nil)

        store.floorplanParams.hardwareID = "m2-8"
        store.floorplanParams.contextLength = 131072
        store.floorplanParams.batchSize = 2
        await snap("06_memory_exceeds_light_or_dark", metalID: nil)

        // Quant Diff (Q4_K_M vs F16)
        store.mode = .diff
        store.selectedDiffTensorName = "blk.4.ffn_down.weight"
        store.recomputeDiff()
        await snap("07_quant_diff_dark", metalID: "diff")

        // MLX MoE specimen
        if let moe = store.discoveredModels.first(where: { $0.name.contains("NanoMoE") }) {
            store.openModel(url: moe.url, isSpecimen: true)
            store.mode = .xray
            store.colormap = .viridis
            await snap("08_mlx_moe_viridis", metalID: "xray")
        }

        // Empty state
        store.closeActiveModel()
        store.isInspectorPresented = false
        await snap("09_empty_state", metalID: nil)

        // Error state (corrupt GGUF)
        let badURL = outputDirectory.appendingPathComponent("corrupt.gguf")
        try? Data("BAD!000011112222".utf8).write(to: badURL)
        store.openModel(url: badURL)
        await snap("10_error_state", metalID: nil)

        // Restore specimen and test tiny & huge windows
        if let spec = store.discoveredModels.first(where: { $0.name.contains("Q4_K_M") }) {
            store.openModel(url: spec.url, isSpecimen: true)
        }
        store.mode = .xray
        store.colormap = .copperCobalt
        window.setContentSize(NSSize(width: 760, height: 520))
        await snap("11_tiny_window", metalID: "xray")

        store.isInspectorPresented = true
        window.setContentSize(NSSize(width: 1680, height: 1020))
        await snap("12_huge_window", metalID: "xray")

        // Stress test: 10x rapid model switches and compare RSS
        func currentRSSMB() -> Double {
            var info = mach_task_basic_info()
            var count = mach_msg_type_number_t(MemoryLayout<mach_task_basic_info>.size) / 4
            let kerr = withUnsafeMutablePointer(to: &info) {
                $0.withMemoryRebound(to: integer_t.self, capacity: 1) {
                    task_info(mach_task_self_, task_flavor_t(MACH_TASK_BASIC_INFO), $0, &count)
                }
            }
            return kerr == KERN_SUCCESS ? Double(info.resident_size) / 1_048_576.0 : 0
        }
        let rssBefore = currentRSSMB()
        let specimens = store.discoveredModels.filter { $0.source == .specimen }
        if !specimens.isEmpty {
            for i in 0..<10 {
                let target = specimens[i % specimens.count]
                store.openModel(url: target.url, isSpecimen: true)
            }
        }
        let rssAfter = currentRSSMB()
        print("STRESS_RSS: before=\(String(format: "%.1f", rssBefore)) MB, after_10x_switch=\(String(format: "%.1f", rssAfter)) MB")

        // Animation frame sequence: switching context length on floorplan
        window.setContentSize(NSSize(width: 1320, height: 840))
        if let spec = store.discoveredModels.first(where: { $0.name.contains("Q4_K_M") }) {
            store.openModel(url: spec.url, isSpecimen: true)
        }
        store.mode = .memory
        let ctxSeq = [4096, 16384, 65536, 131072]
        for (idx, ctx) in ctxSeq.enumerated() {
            store.floorplanParams.contextLength = ctx
            try? await Task.sleep(nanoseconds: 80_000_000)
            await snap("anim_ctx_\(idx)", metalID: nil)
        }

        print("RSS_MB: \(String(format: "%.1f", currentRSSMB()))")
        print("CAPTURE SUITE DONE")
        NSApp.terminate(nil)
    }
}
