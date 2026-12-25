import SwiftUI
import AppKit
import Metal
import MetalKit
import MarrowCore

struct HeatmapHoverSample: Equatable {
    let row: Int
    let col: Int
    let sourceRow: Int
    let sourceCol: Int
    let value: Float
    let sigmaScore: Float
}

/// Shared Metal renderer supporting live 120Hz MTKView rendering AND deterministic offscreen
/// CGImage snapshots so the capture harness never sees a blank Metal surface.
@MainActor
final class MetalHeatmapRenderer: NSObject, MTKViewDelegate {
    let device: MTLDevice?
    private let commandQueue: MTLCommandQueue?
    private var pipelineState: MTLRenderPipelineState?
    private var weightBuffer: MTLBuffer?

    struct Uniforms {
        var width: UInt32
        var height: UInt32
        var colormap: UInt32
        var isDark: UInt32
        var maxAbs: Float
        var outlierSigma: Float
        var zoom: Float
        var pad: Float
        var panX: Float
        var panY: Float
        var hoverX: Float
        var hoverY: Float
        var viewW: Float
        var viewH: Float
    }

    var matrixWidth: Int = 1
    var matrixHeight: Int = 1
    var colormap: HeatmapColormap = .copperCobalt
    var isDark: Bool = true
    var maxAbs: Float = 1.0
    var outlierSigma: Float = 1.0
    var zoom: Float = 1.0
    var pan: CGPoint = .zero
    var hoverUV: CGPoint = CGPoint(x: -1, y: -1)

    weak var attachedView: MTKView?
    private var lastValuesHash: Int = 0

    override init() {
        self.device = MTLCreateSystemDefaultDevice()
        self.commandQueue = device?.makeCommandQueue()
        super.init()
        buildPipeline()
    }

    private func buildPipeline() {
        guard let device else { return }
        let library: MTLLibrary?
        if let defaultLib = device.makeDefaultLibrary(),
           defaultLib.makeFunction(name: "marrow_quad_vertex") != nil {
            library = defaultLib
        } else {
            // Fallback: load WeightHeatmap.metal from app bundle resource if needed
            library = nil
        }
        guard let lib = library,
              let vFn = lib.makeFunction(name: "marrow_quad_vertex"),
              let fFn = lib.makeFunction(name: "marrow_quad_fragment") else {
            return
        }
        let desc = MTLRenderPipelineDescriptor()
        desc.vertexFunction = vFn
        desc.fragmentFunction = fFn
        desc.colorAttachments[0].pixelFormat = .bgra8Unorm
        pipelineState = try? device.makeRenderPipelineState(descriptor: desc)
    }

    func updateWeights(_ values: [Float], width: Int, height: Int, maxAbs: Float, outlierSigma: Float) {
        self.matrixWidth = max(1, width)
        self.matrixHeight = max(1, height)
        self.maxAbs = max(1e-5, maxAbs)
        self.outlierSigma = max(1e-5, outlierSigma)

        // Simple fingerprint to avoid re-uploading identical buffers every SwiftUI redraw
        var hasher = Hasher()
        hasher.combine(values.count)
        hasher.combine(width)
        hasher.combine(height)
        if let first = values.first { hasher.combine(first.bitPattern) }
        if let mid = values.dropFirst(values.count / 2).first { hasher.combine(mid.bitPattern) }
        if let last = values.last { hasher.combine(last.bitPattern) }
        let h = hasher.finalize()
        if h != lastValuesHash || weightBuffer == nil {
            lastValuesHash = h
            guard let device, !values.isEmpty else { return }
            let byteCount = values.count * MemoryLayout<Float>.stride
            weightBuffer = device.makeBuffer(bytes: values, length: byteCount, options: .storageModeShared)
        }
    }

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

    func draw(in view: MTKView) {
        guard let pipelineState,
              let commandQueue,
              let pass = view.currentRenderPassDescriptor,
              let drawable = view.currentDrawable,
              let wBuf = weightBuffer,
              let cmd = commandQueue.makeCommandBuffer(),
              let enc = cmd.makeRenderCommandEncoder(descriptor: pass) else {
            return
        }

        let size = view.bounds.size
        var uniforms = makeUniforms(viewSize: size)
        enc.setRenderPipelineState(pipelineState)
        enc.setFragmentBuffer(wBuf, offset: 0, index: 0)
        enc.setFragmentBytes(&uniforms, length: MemoryLayout<Uniforms>.stride, index: 1)
        enc.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4)
        enc.endEncoding()
        cmd.present(drawable)
        cmd.commit()
    }

    private func makeUniforms(viewSize: CGSize) -> Uniforms {
        Uniforms(
            width: UInt32(matrixWidth),
            height: UInt32(matrixHeight),
            colormap: UInt32(colormap.rawValue),
            isDark: isDark ? 1 : 0,
            maxAbs: maxAbs,
            outlierSigma: outlierSigma,
            zoom: zoom,
            pad: 0,
            panX: Float(pan.x),
            panY: Float(pan.y),
            hoverX: Float(hoverUV.x),
            hoverY: Float(hoverUV.y),
            viewW: Float(max(1, viewSize.width)),
            viewH: Float(max(1, viewSize.height))
        )
    }

    /// Offscreen Metal render readback for crisp screenshots & export.
    func renderSnapshot(size: CGSize) -> CGImage? {
        guard let device,
              let commandQueue,
              let pipelineState,
              let wBuf = weightBuffer else { return nil }
        let w = max(2, Int(size.width))
        let h = max(2, Int(size.height))

        let texDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: w, height: h, mipmapped: false)
        texDesc.usage = [.renderTarget, .shaderRead]
        texDesc.storageMode = .shared
        guard let texture = device.makeTexture(descriptor: texDesc) else { return nil }

        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = texture
        pass.colorAttachments[0].loadAction = .clear
        pass.colorAttachments[0].storeAction = .store
        pass.colorAttachments[0].clearColor = MTLClearColor(red: 0.07, green: 0.075, blue: 0.086, alpha: 1.0)

        guard let cmd = commandQueue.makeCommandBuffer(),
              let enc = cmd.makeRenderCommandEncoder(descriptor: pass) else { return nil }

        var uniforms = makeUniforms(viewSize: size)
        enc.setRenderPipelineState(pipelineState)
        enc.setFragmentBuffer(wBuf, offset: 0, index: 0)
        enc.setFragmentBytes(&uniforms, length: MemoryLayout<Uniforms>.stride, index: 1)
        enc.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4)
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()

        let bytesPerRow = w * 4
        var bytes = [UInt8](repeating: 0, count: bytesPerRow * h)
        texture.getBytes(&bytes, bytesPerRow: bytesPerRow, from: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0)

        // Convert BGRA to RGBA for CGImage
        for i in stride(from: 0, to: bytes.count, by: 4) {
            let b = bytes[i]
            let r = bytes[i + 2]
            bytes[i] = r
            bytes[i + 2] = b
            bytes[i + 3] = 255
        }

        let cs = CGColorSpaceCreateDeviceRGB()
        guard let ctx = CGContext(
            data: &bytes,
            width: w, height: h,
            bitsPerComponent: 8, bytesPerRow: bytesPerRow,
            space: cs,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ) else { return nil }
        return ctx.makeImage()
    }
}

/// Interactive AppKit MTKView hosting pan, zoom, and live hover inspection.
final class InteractiveMTKView: MTKView {
    weak var renderer: MetalHeatmapRenderer?
    var onZoomChange: ((Float) -> Void)?
    var onPanChange: ((CGPoint) -> Void)?
    var onHoverUV: ((CGPoint?) -> Void)?

    private var trackingAreaRef: NSTrackingArea?
    private var lastDragPoint: CGPoint?

    override var acceptsFirstResponder: Bool { true }

    override func updateTrackingAreas() {
        super.updateTrackingAreas()
        if let existing = trackingAreaRef { removeTrackingArea(existing) }
        let area = NSTrackingArea(
            rect: bounds,
            options: [.mouseMoved, .mouseEnteredAndExited, .activeInKeyWindow, .inVisibleRect],
            owner: self, userInfo: nil
        )
        addTrackingArea(area)
        trackingAreaRef = area
    }

    override func mouseMoved(with event: NSEvent) {
        let p = convert(event.locationInWindow, from: nil)
        guard bounds.width > 0, bounds.height > 0 else { return }
        let uv = CGPoint(x: p.x / bounds.width, y: 1.0 - (p.y / bounds.height))
        onHoverUV?(uv)
    }

    override func mouseExited(with event: NSEvent) {
        onHoverUV?(nil)
    }

    override func mouseDown(with event: NSEvent) {
        if event.clickCount == 2 {
            onZoomChange?(1.0)
            onPanChange?(.zero)
            return
        }
        lastDragPoint = convert(event.locationInWindow, from: nil)
    }

    override func mouseDragged(with event: NSEvent) {
        guard let last = lastDragPoint, let r = renderer, bounds.width > 0, bounds.height > 0 else { return }
        let p = convert(event.locationInWindow, from: nil)
        let dx = (p.x - last.x) / (bounds.width * CGFloat(max(0.25, r.zoom)))
        let dy = (p.y - last.y) / (bounds.height * CGFloat(max(0.25, r.zoom)))
        lastDragPoint = p
        let newPan = CGPoint(
            x: max(-0.48, min(0.48, r.pan.x - dx)),
            y: max(-0.48, min(0.48, r.pan.y + dy))
        )
        onPanChange?(newPan)
    }

    override func mouseUp(with event: NSEvent) {
        lastDragPoint = nil
    }

    override func scrollWheel(with event: NSEvent) {
        guard let r = renderer else { return }
        if event.modifierFlags.contains(.option) || event.modifierFlags.contains(.command) || abs(event.scrollingDeltaY) > 0.1 {
            let factor = Float(1.0 + event.scrollingDeltaY * 0.03)
            let next = max(0.8, min(16.0, r.zoom * max(0.85, min(1.18, factor))))
            onZoomChange?(next)
        }
    }

    override func magnify(with event: NSEvent) {
        guard let r = renderer else { return }
        let next = max(0.8, min(16.0, r.zoom * Float(1.0 + event.magnification)))
        onZoomChange?(next)
    }
}

/// SwiftUI wrapper exposing our Metal X-Ray viewport with clean registry for offscreen captures.
struct MetalHeatmapView: NSViewRepresentable {
    let values: [Float]
    let width: Int
    let height: Int
    let colormap: HeatmapColormap
    let isDark: Bool
    let maxAbs: Float
    let outlierSigma: Float
    @Binding var zoom: Float
    @Binding var pan: CGPoint
    var onHoverSample: ((CGPoint?) -> Void)?
    var captureID: String = "primary"

    @MainActor
    static var registry: [String: MetalHeatmapRenderer] = [:]

    func makeCoordinator() -> MetalHeatmapRenderer {
        let r = MetalHeatmapRenderer()
        MetalHeatmapView.registry[captureID] = r
        return r
    }

    func makeNSView(context: Context) -> InteractiveMTKView {
        let view = InteractiveMTKView(frame: .zero, device: context.coordinator.device)
        view.colorPixelFormat = .bgra8Unorm
        view.preferredFramesPerSecond = 120
        view.isPaused = false
        view.enableSetNeedsDisplay = false
        view.delegate = context.coordinator
        view.renderer = context.coordinator
        context.coordinator.attachedView = view

        view.onZoomChange = { z in
            DispatchQueue.main.async { self.zoom = z }
        }
        view.onPanChange = { p in
            DispatchQueue.main.async { self.pan = p }
        }
        view.onHoverUV = { uv in
            DispatchQueue.main.async {
                context.coordinator.hoverUV = uv ?? CGPoint(x: -1, y: -1)
                self.onHoverSample?(uv)
            }
        }
        return view
    }

    func updateNSView(_ nsView: InteractiveMTKView, context: Context) {
        let r = context.coordinator
        r.colormap = colormap
        r.isDark = isDark
        r.zoom = zoom
        r.pan = pan
        r.updateWeights(values, width: width, height: height, maxAbs: maxAbs, outlierSigma: outlierSigma)
        MetalHeatmapView.registry[captureID] = r
    }
}
