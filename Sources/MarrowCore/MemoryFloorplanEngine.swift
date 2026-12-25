import Foundation
import Metal
import Darwin

/// KV-cache precision presets for Unified Memory modeling.
public enum KVCachePrecision: String, CaseIterable, Identifiable, Sendable {
    case fp16 = "FP16"
    case q8_0 = "Q8_0"
    case q4_0 = "Q4_0"

    public var id: String { rawValue }

    public var bytesPerElement: Double {
        switch self {
        case .fp16: 2.0
        case .q8_0: 1.0625   // 34 bytes / 32 elements
        case .q4_0: 0.5625   // 18 bytes / 32 elements
        }
    }
}

/// Hardware target for Unified Memory Floorplan simulation.
public struct MacHardwareProfile: Identifiable, Sendable, Equatable {
    public let id: String
    public let name: String
    public let chipLabel: String
    public let totalMemoryBytes: Int64
    public let gpuBudgetBytes: Int64
    public let memoryBandwidthGBs: Double
    public let gpuCores: Int
    public let isHostMac: Bool

    public init(
        id: String,
        name: String,
        chipLabel: String,
        totalMemoryBytes: Int64,
        gpuBudgetBytes: Int64,
        memoryBandwidthGBs: Double,
        gpuCores: Int,
        isHostMac: Bool = false
    ) {
        self.id = id
        self.name = name
        self.chipLabel = chipLabel
        self.totalMemoryBytes = totalMemoryBytes
        self.gpuBudgetBytes = gpuBudgetBytes
        self.memoryBandwidthGBs = memoryBandwidthGBs
        self.gpuCores = gpuCores
        self.isHostMac = isHostMac
    }

    public static func detectHostMac() -> MacHardwareProfile {
        var memBytes: UInt64 = 0
        var sz = MemoryLayout<UInt64>.size
        sysctlbyname("hw.memsize", &memBytes, &sz, nil, 0)
        let total = Int64(memBytes > 0 ? memBytes : 16 * 1_073_741_824)

        let device = MTLCreateSystemDefaultDevice()
        let gpuName = device?.name ?? "Apple Silicon"
        let budget = Int64(device?.recommendedMaxWorkingSetSize ?? UInt64(Double(total) * 0.75))

        // Estimate memory bandwidth from chip family name
        let upper = gpuName.uppercased()
        let bw: Double
        if upper.contains("ULTRA") { bw = upper.contains("M4") ? 819 : 800 }
        else if upper.contains("MAX") { bw = upper.contains("M4") ? 546 : 400 }
        else if upper.contains("PRO") { bw = upper.contains("M4") ? 273 : (upper.contains("M3") ? 150 : 200) }
        else { bw = upper.contains("M4") ? 120 : 100 }

        var cpuBrandBuf = [CChar](repeating: 0, count: 128)
        var cpuSz = cpuBrandBuf.count
        let chip: String
        if sysctlbyname("machdep.cpu.brand_string", &cpuBrandBuf, &cpuSz, nil, 0) == 0 {
            let end = cpuBrandBuf.firstIndex(of: 0) ?? cpuBrandBuf.endIndex
            chip = String(decoding: cpuBrandBuf[..<end].map { UInt8(bitPattern: $0) }, as: UTF8.self)
        } else {
            chip = gpuName
        }

        return MacHardwareProfile(
            id: "host",
            name: "This Mac (\(chip))",
            chipLabel: gpuName,
            totalMemoryBytes: total,
            gpuBudgetBytes: budget,
            memoryBandwidthGBs: bw,
            gpuCores: ProcessInfo.processInfo.activeProcessorCount,
            isHostMac: true
        )
    }

    public static let catalog: [MacHardwareProfile] = {
        let gib: Int64 = 1_073_741_824
        return [
            detectHostMac(),
            MacHardwareProfile(id: "m4-16", name: "M4 · 16 GiB", chipLabel: "Apple M4", totalMemoryBytes: 16 * gib, gpuBudgetBytes: 12 * gib, memoryBandwidthGBs: 120, gpuCores: 10),
            MacHardwareProfile(id: "m4pro-24", name: "M4 Pro · 24 GiB", chipLabel: "Apple M4 Pro", totalMemoryBytes: 24 * gib, gpuBudgetBytes: 18 * gib, memoryBandwidthGBs: 273, gpuCores: 16),
            MacHardwareProfile(id: "m4pro-48", name: "M4 Pro · 48 GiB", chipLabel: "Apple M4 Pro", totalMemoryBytes: 48 * gib, gpuBudgetBytes: 36 * gib, memoryBandwidthGBs: 273, gpuCores: 20),
            MacHardwareProfile(id: "m4max-128", name: "M4 Max · 128 GiB", chipLabel: "Apple M4 Max", totalMemoryBytes: 128 * gib, gpuBudgetBytes: 96 * gib, memoryBandwidthGBs: 546, gpuCores: 40),
            MacHardwareProfile(id: "m3ultra-192", name: "M3 Ultra · 192 GiB", chipLabel: "Apple M3 Ultra", totalMemoryBytes: 192 * gib, gpuBudgetBytes: 144 * gib, memoryBandwidthGBs: 800, gpuCores: 60),
            MacHardwareProfile(id: "m2-8", name: "M2 Air · 8 GiB", chipLabel: "Apple M2", totalMemoryBytes: 8 * gib, gpuBudgetBytes: 5 * gib, memoryBandwidthGBs: 100, gpuCores: 8),
        ]
    }()
}

public enum MemoryFitStatus: String, Sendable, Equatable {
    case comfortable = "Comfortable"
    case tight = "Tight"
    case swapping = "Swapping"
    case exceedsMemory = "Exceeds RAM"
}

public struct MemoryFloorplanParameters: Equatable, Sendable {
    public var contextLength: Int
    public var kvPrecision: KVCachePrecision
    public var batchSize: Int
    public var hardwareID: String

    public init(
        contextLength: Int = 32768,
        kvPrecision: KVCachePrecision = .fp16,
        batchSize: Int = 1,
        hardwareID: String = "host"
    ) {
        self.contextLength = contextLength
        self.kvPrecision = kvPrecision
        self.batchSize = batchSize
        self.hardwareID = hardwareID
    }
}

public struct MemoryFloorplanResult: Sendable, Equatable {
    public let hardware: MacHardwareProfile
    public let weightsBytes: Int64
    public let kvCacheBytes: Int64
    public let activationsBytes: Int64
    public let osHeadroomBytes: Int64
    public let totalRequiredBytes: Int64
    public let activeModelBytes: Int64
    public let fitStatus: MemoryFitStatus
    public let gpuUtilizationRatio: Double
    public let totalUtilizationRatio: Double
    public let estimatedDecodeTokensPerSec: Double
    public let effectiveContextLength: Int
    public let usedSlidingWindow: Bool

    public var freeBytes: Int64 {
        max(0, hardware.totalMemoryBytes - totalRequiredBytes)
    }

    public var freeGPUBudgetBytes: Int64 {
        max(0, hardware.gpuBudgetBytes - activeModelBytes)
    }
}

public enum MemoryFloorplanEngine {
    public static func compute(
        architecture: ModelArchitecture,
        weightBytes: Int,
        parameters: MemoryFloorplanParameters,
        hardware: MacHardwareProfile
    ) -> MemoryFloorplanResult {
        let wBytes = Int64(max(0, weightBytes))

        let effectiveCtx: Int
        let usedSliding: Bool
        if let sw = architecture.slidingWindow, sw > 0, sw < parameters.contextLength {
            effectiveCtx = sw
            usedSliding = true
        } else {
            effectiveCtx = max(1, parameters.contextLength)
            usedSliding = false
        }

        // Exact KV Cache formula: 2 (K+V) * layers * kvHeads * headDim * effectiveCtx * bytesPerElem * batchSize
        let kvElems = Double(2)
            * Double(max(1, architecture.blockCount))
            * Double(max(1, architecture.kvHeadCount))
            * Double(max(1, architecture.headDim))
            * Double(effectiveCtx)
            * Double(max(1, parameters.batchSize))
        let kvBytes = Int64((kvElems * parameters.kvPrecision.bytesPerElement).rounded())

        // Compute buffers / Metal scratch space (~4% of weights, minimum 256 MiB, plus small ctx term)
        let baseScratch = max(Int64(268_435_456), Int64(Double(wBytes) * 0.04))
        let ctxScratch = Int64(Double(max(1, effectiveCtx)) * Double(max(1, architecture.hiddenSize)) * 2.0)
        let actBytes = baseScratch + min(ctxScratch, Int64(2_147_483_648))

        // Reserve macOS WindowServer & background apps headroom (~3.0 GiB minimum or 18% of RAM capped at 8 GiB)
        let osHeadroom = min(Int64(8_589_934_592), max(Int64(3_221_225_472), Int64(Double(hardware.totalMemoryBytes) * 0.14)))

        let activeBytes = wBytes + kvBytes + actBytes
        let totalReq = activeBytes + osHeadroom

        let gpuRatio = Double(activeBytes) / Double(max(1, hardware.gpuBudgetBytes))
        let totalRatio = Double(totalReq) / Double(max(1, hardware.totalMemoryBytes))

        let status: MemoryFitStatus
        if activeBytes <= Int64(Double(hardware.gpuBudgetBytes) * 0.80) && totalReq <= hardware.totalMemoryBytes {
            status = .comfortable
        } else if activeBytes <= hardware.gpuBudgetBytes && totalReq <= hardware.totalMemoryBytes {
            status = .tight
        } else if totalReq <= Int64(Double(hardware.totalMemoryBytes) * 1.15) {
            status = .swapping
        } else {
            status = .exceedsMemory
        }

        // Memory-bandwidth bound decode throughput estimate (accounting for MoE active expert ratio)
        let activeWeightFraction: Double
        if let experts = architecture.expertCount, let active = architecture.activeExperts, experts > 1, active > 0 {
            // Shared attention/embeddings (~20%) + active/total fraction of routed experts (~80%)
            activeWeightFraction = min(1.0, 0.20 + 0.80 * (Double(active) / Double(experts)))
        } else {
            activeWeightFraction = 1.0
        }
        let bytesReadPerToken = max(1_048_576.0, Double(wBytes) * activeWeightFraction + Double(kvBytes) * 0.35)
        let effectiveBW = hardware.memoryBandwidthGBs * 1_000_000_000.0 * 0.72 // ~72% real Metal GEMV utilization
        let rawTokPerSec = effectiveBW / bytesReadPerToken
        let tokPerSec = min(999.0, status == .swapping ? rawTokPerSec * 0.18 : (status == .exceedsMemory ? rawTokPerSec * 0.05 : rawTokPerSec))

        return MemoryFloorplanResult(
            hardware: hardware,
            weightsBytes: wBytes,
            kvCacheBytes: kvBytes,
            activationsBytes: actBytes,
            osHeadroomBytes: osHeadroom,
            totalRequiredBytes: totalReq,
            activeModelBytes: activeBytes,
            fitStatus: status,
            gpuUtilizationRatio: gpuRatio,
            totalUtilizationRatio: totalRatio,
            estimatedDecodeTokensPerSec: tokPerSec,
            effectiveContextLength: effectiveCtx,
            usedSlidingWindow: usedSliding
        )
    }
}
