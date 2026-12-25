import Foundation

/// High-level format of an inspected local model.
public enum ModelFormat: String, Sendable, Equatable {
    case gguf = "GGUF"
    case safetensors = "SafeTensors"
    case mlx = "MLX"
}

/// Precision / quantization encoding family for grouping and color coding.
public enum QuantFamily: String, Sendable, Equatable, CaseIterable {
    case fp = "FP16/BF16/F32"
    case q8 = "Q8 / 8-bit"
    case q6 = "Q6 / 6-bit"
    case q5 = "Q5 / 5-bit"
    case q4 = "Q4 / 4-bit"
    case q23 = "Q2–Q3 / ultra"
    case other = "Other"

    public var shortLabel: String {
        switch self {
        case .fp: "FP"
        case .q8: "Q8"
        case .q6: "Q6"
        case .q5: "Q5"
        case .q4: "Q4"
        case .q23: "Q2-3"
        case .other: "MISC"
        }
    }
}

/// Complete tensor data-type identifier across GGML/GGUF, SafeTensors, and MLX.
public enum TensorDType: String, Sendable, Equatable, Hashable {
    case f32 = "F32"
    case f16 = "F16"
    case bf16 = "BF16"
    case f64 = "F64"
    case i8 = "I8"
    case i16 = "I16"
    case i32 = "I32"
    case i64 = "I64"
    case u8 = "U8"
    case u32 = "U32"
    case q4_0 = "Q4_0"
    case q4_1 = "Q4_1"
    case q5_0 = "Q5_0"
    case q5_1 = "Q5_1"
    case q8_0 = "Q8_0"
    case q8_1 = "Q8_1"
    case q2_K = "Q2_K"
    case q3_K = "Q3_K"
    case q4_K = "Q4_K"
    case q5_K = "Q5_K"
    case q6_K = "Q6_K"
    case q8_K = "Q8_K"
    case iq4_nl = "IQ4_NL"
    case mlxQ4 = "MLX_4BIT"
    case mlxQ8 = "MLX_8BIT"
    case unknown = "UNKNOWN"

    public var family: QuantFamily {
        switch self {
        case .f32, .f16, .bf16, .f64: .fp
        case .q8_0, .q8_1, .q8_K, .mlxQ8: .q8
        case .q6_K: .q6
        case .q5_0, .q5_1, .q5_K: .q5
        case .q4_0, .q4_1, .q4_K, .iq4_nl, .mlxQ4: .q4
        case .q2_K, .q3_K: .q23
        case .i8, .i16, .i32, .i64, .u8, .u32, .unknown: .other
        }
    }

    public var blockInfo: (blockElements: Int, blockBytes: Int)? {
        switch self {
        case .f32: (1, 4)
        case .f16, .bf16: (1, 2)
        case .f64: (1, 8)
        case .i8, .u8: (1, 1)
        case .i16: (1, 2)
        case .i32, .u32: (1, 4)
        case .i64: (1, 8)
        case .q4_0: (32, 18)        // 2-byte f16 d + 16 bytes qs
        case .q4_1: (32, 20)        // 2+2 bytes f16 d,m + 16 bytes qs
        case .q5_0: (32, 22)        // 2 + 4 + 16
        case .q5_1: (32, 24)        // 2+2 + 4 + 16
        case .q8_0: (32, 34)        // 2-byte f16 d + 32 bytes int8
        case .q8_1: (32, 36)        // 2+2 + 32
        case .q2_K: (256, 84)
        case .q3_K: (256, 110)
        case .q4_K: (256, 144)      // 2+2 + 12 + 128
        case .q5_K: (256, 176)      // 2+2 + 12 + 32 + 128
        case .q6_K: (256, 210)      // 128 + 64 + 16 + 2
        case .q8_K: (256, 292)
        case .iq4_nl: (32, 18)
        case .mlxQ4: (8, 4)         // 8 4-bit weights packed per uint32
        case .mlxQ8: (4, 4)         // 4 8-bit weights packed per uint32
        case .unknown: nil
        }
    }

    public var bitsPerWeight: Double {
        guard let info = blockInfo, info.blockElements > 0 else { return 0 }
        return Double(info.blockBytes * 8) / Double(info.blockElements)
    }

    public var isDequantizable: Bool {
        switch self {
        case .f32, .f16, .bf16, .q8_0, .q4_0, .q4_K, .q6_K, .mlxQ4, .mlxQ8: true
        default: false
        }
    }

    public var shortLabel: String {
        switch self {
        case .mlxQ4: "MLX4"
        case .mlxQ8: "MLX8"
        default: rawValue
        }
    }

    public static func fromGGML(rawID: UInt32) -> TensorDType {
        switch rawID {
        case 0: .f32
        case 1: .f16
        case 2: .q4_0
        case 3: .q4_1
        case 6: .q5_0
        case 7: .q5_1
        case 8: .q8_0
        case 9: .q8_1
        case 10: .q2_K
        case 11: .q3_K
        case 12: .q4_K
        case 13: .q5_K
        case 14: .q6_K
        case 15: .q8_K
        case 20: .iq4_nl
        case 24: .i8
        case 25: .i16
        case 26: .i32
        case 27: .i64
        case 28: .f64
        case 30: .bf16
        default: .unknown
        }
    }

    public static func fromSafeTensors(_ str: String) -> TensorDType {
        switch str.uppercased() {
        case "F32": .f32
        case "F16": .f16
        case "BF16": .bf16
        case "F64": .f64
        case "I8": .i8
        case "I16": .i16
        case "I32": .i32
        case "I64": .i64
        case "U8": .u8
        case "U32": .u32
        default: .unknown
        }
    }
}

/// Metadata value decoded from GGUF or JSON config.
public enum MetadataValue: Sendable, Equatable {
    case string(String)
    case int(Int64)
    case uint(UInt64)
    case float(Double)
    case bool(Bool)
    case arraySummary(count: Int, elementType: String, preview: String)

    public var displayString: String {
        switch self {
        case .string(let s):
            if s.count > 120 { return String(s.prefix(117)) + "…" }
            return s
        case .int(let v): return String(v)
        case .uint(let v): return String(v)
        case .float(let v): return String(format: "%.6g", v)
        case .bool(let b): return b ? "true" : "false"
        case .arraySummary(let count, let type, let preview):
            return preview.isEmpty ? "[\(count) × \(type)]" : "[\(count) × \(type)] \(preview)"
        }
    }

    public var fullString: String {
        switch self {
        case .string(let s): return s
        default: return displayString
        }
    }

    public var asInt: Int? {
        switch self {
        case .int(let v): return Int(exactly: v)
        case .uint(let v): return Int(exactly: v)
        case .float(let v): return Int(v)
        default: return nil
        }
    }

    public var asDouble: Double? {
        switch self {
        case .float(let v): return v
        case .int(let v): return Double(v)
        case .uint(let v): return Double(v)
        default: return nil
        }
    }
}

/// Single metadata key-value entry with stable identity.
public struct MetadataEntry: Identifiable, Sendable, Equatable {
    public let id: String
    public let key: String
    public let value: MetadataValue

    public init(key: String, value: MetadataValue) {
        self.id = key
        self.key = key
        self.value = value
    }
}

/// Descriptor for a single tensor inside a model file or shard.
public struct TensorDescriptor: Identifiable, Sendable, Equatable {
    public let id: String
    public let name: String
    public let dims: [Int]              // Logical row-major [rows, cols] for 2D (innermost col last)
    public let dtype: TensorDType
    public let rawDTypeName: String
    public let byteOffset: Int          // Absolute byte offset inside shard file
    public let byteSize: Int
    public let shardURL: URL
    public let layerIndex: Int?
    public let role: String
    public let mlxGroupSize: Int?
    public let mlxBits: Int?
    public let scalesTensorName: String?
    public let biasesTensorName: String?

    public init(
        name: String,
        dims: [Int],
        dtype: TensorDType,
        rawDTypeName: String,
        byteOffset: Int,
        byteSize: Int,
        shardURL: URL,
        layerIndex: Int? = nil,
        role: String = "Tensor",
        mlxGroupSize: Int? = nil,
        mlxBits: Int? = nil,
        scalesTensorName: String? = nil,
        biasesTensorName: String? = nil
    ) {
        self.id = name
        self.name = name
        self.dims = dims
        self.dtype = dtype
        self.rawDTypeName = rawDTypeName
        self.byteOffset = byteOffset
        self.byteSize = byteSize
        self.shardURL = shardURL
        self.layerIndex = layerIndex
        self.role = role
        self.mlxGroupSize = mlxGroupSize
        self.mlxBits = mlxBits
        self.scalesTensorName = scalesTensorName
        self.biasesTensorName = biasesTensorName
    }

    public var elementCount: Int {
        if let bits = mlxBits, dims.count >= 2 {
            // MLX stores packed uint32 along last axis
            let packFactor = 32 / max(1, bits)
            let last = dims[dims.count - 1] * packFactor
            return dims.dropLast().reduce(1, *) * last
        }
        return dims.reduce(1) { partial, dim in
            let (prod, overflow) = partial.multipliedReportingOverflow(by: max(0, dim))
            return overflow ? Int.max : prod
        }
    }

    public var logicalShape: [Int] {
        if let bits = mlxBits, dims.count >= 1 {
            let packFactor = 32 / max(1, bits)
            var s = dims
            s[s.count - 1] = s[s.count - 1] * packFactor
            return s
        }
        return dims
    }

    public var shapeDescription: String {
        "[\(logicalShape.map(String.init).joined(separator: " × "))]"
    }

    public var isMatrixCandidate: Bool {
        logicalShape.count >= 2 && logicalShape[0] >= 2 && logicalShape[1] >= 2
    }

    public var bitsPerWeight: Double {
        let count = elementCount
        guard count > 0 else { return dtype.bitsPerWeight }
        return Double(byteSize * 8) / Double(count)
    }

    public static func inferLayerAndRole(for name: String) -> (layer: Int?, role: String) {
        let lower = name.lowercased()
        // GGUF style: blk.4.ffn_down.weight
        let tokens = lower.split(separator: ".")
        var layer: Int?
        for (idx, tok) in tokens.enumerated() {
            if (tok == "blk" || tok == "layers" || tok == "layer" || tok == "h" || tok == "blocks"),
               idx + 1 < tokens.count,
               let n = Int(tokens[idx + 1]) {
                layer = n
                break
            }
        }
        let role: String
        if lower.contains("embed") || lower.contains("token_embd") { role = "Embedding" }
        else if lower.contains("lm_head") || lower.contains("output.weight") { role = "LM Head" }
        else if lower.contains("norm") { role = "Norm" }
        else if lower.contains("attn_q") || lower.contains("q_proj") { role = "Attn Q" }
        else if lower.contains("attn_k") || lower.contains("k_proj") { role = "Attn K" }
        else if lower.contains("attn_v") || lower.contains("v_proj") { role = "Attn V" }
        else if lower.contains("attn_output") || lower.contains("o_proj") { role = "Attn O" }
        else if lower.contains("ffn_gate") || lower.contains("gate_proj") { role = "MLP Gate" }
        else if lower.contains("ffn_up") || lower.contains("up_proj") { role = "MLP Up" }
        else if lower.contains("ffn_down") || lower.contains("down_proj") { role = "MLP Down" }
        else if lower.contains("router") || lower.contains("ffn_gate_inp") { role = "MoE Router" }
        else if lower.contains("scales") { role = "Quant Scales" }
        else if lower.contains("biases") { role = "Quant Biases" }
        else { role = "Tensor" }
        return (layer, role)
    }
}

/// Extracted architecture parameters used for Unified Memory & KV-cache modeling.
public struct ModelArchitecture: Sendable, Equatable {
    public var name: String
    public var blockCount: Int
    public var hiddenSize: Int
    public var headCount: Int
    public var kvHeadCount: Int
    public var headDim: Int
    public var contextLength: Int
    public var feedForwardSize: Int
    public var vocabSize: Int
    public var expertCount: Int?
    public var activeExperts: Int?
    public var slidingWindow: Int?
    public var chatTemplate: String?
    public var quantizationLabel: String?

    public init(
        name: String = "transformer",
        blockCount: Int = 32,
        hiddenSize: Int = 4096,
        headCount: Int = 32,
        kvHeadCount: Int = 8,
        headDim: Int = 128,
        contextLength: Int = 32768,
        feedForwardSize: Int = 11008,
        vocabSize: Int = 32000,
        expertCount: Int? = nil,
        activeExperts: Int? = nil,
        slidingWindow: Int? = nil,
        chatTemplate: String? = nil,
        quantizationLabel: String? = nil
    ) {
        self.name = name
        self.blockCount = blockCount
        self.hiddenSize = hiddenSize
        self.headCount = headCount
        self.kvHeadCount = kvHeadCount
        self.headDim = headDim
        self.contextLength = contextLength
        self.feedForwardSize = feedForwardSize
        self.vocabSize = vocabSize
        self.expertCount = expertCount
        self.activeExperts = activeExperts
        self.slidingWindow = slidingWindow
        self.chatTemplate = chatTemplate
        self.quantizationLabel = quantizationLabel
    }

    public var isMoE: Bool {
        if let e = expertCount, e > 1 { return true }
        return false
    }

    public var attentionDescription: String {
        if kvHeadCount == headCount { return "MHA \(headCount)" }
        if kvHeadCount == 1 { return "MQA \(headCount)/1" }
        return "GQA \(headCount)/\(kvHeadCount)"
    }
}

/// Summary of a single transformer layer's tensors for the sidebar Layer Spine.
public struct LayerSummary: Identifiable, Sendable, Equatable {
    public let id: Int
    public let index: Int
    public let tensorCount: Int
    public let totalBytes: Int
    public let bytesByFamily: [QuantFamily: Int]
    public let dominantDType: TensorDType

    public func fraction(for family: QuantFamily) -> Double {
        guard totalBytes > 0 else { return 0 }
        return Double(bytesByFamily[family] ?? 0) / Double(totalBytes)
    }
}

/// Breakdown of quantization types across the whole model.
public struct QuantRecipeRow: Identifiable, Sendable, Equatable {
    public var id: String { dtype.rawValue }
    public let dtype: TensorDType
    public let tensorCount: Int
    public let totalBytes: Int
    public let fractionOfBytes: Double
}

/// Parsed representation of a local model (GGUF, SafeTensors, or MLX folder).
public struct ModelDocument: Identifiable, Sendable {
    public let id: URL
    public let url: URL
    public let displayName: String
    public let format: ModelFormat
    public let totalFileBytes: Int
    public let totalWeightBytes: Int
    public let totalParameters: Int
    public let architecture: ModelArchitecture
    public let tensors: [TensorDescriptor]
    public let tensorsByName: [String: TensorDescriptor]
    public let layers: [LayerSummary]
    public let quantRecipe: [QuantRecipeRow]
    public let metadata: [MetadataEntry]
    public let parseDurationMs: Double
    public let isSpecimen: Bool
    public let mappedFiles: [URL: BinaryMappedFile]

    public var averageBitsPerWeight: Double {
        guard totalParameters > 0 else { return 0 }
        return Double(totalWeightBytes * 8) / Double(totalParameters)
    }

    public var primaryQuantLabel: String {
        if let label = architecture.quantizationLabel, !label.isEmpty { return label }
        return quantRecipe.first?.dtype.rawValue ?? "Unknown"
    }

    public static func buildLayers(from tensors: [TensorDescriptor]) -> [LayerSummary] {
        let grouped = Dictionary(grouping: tensors.compactMap { t -> (Int, TensorDescriptor)? in
            guard let l = t.layerIndex else { return nil }
            return (l, t)
        }, by: \.0)
        return grouped.keys.sorted().map { idx in
            let items = grouped[idx]!.map(\.1)
            let weightItems = items.filter { $0.role != "Quant Scales" && $0.role != "Quant Biases" }
            let source = weightItems.isEmpty ? items : weightItems
            var bytesByFamily: [QuantFamily: Int] = [:]
            var bytesByType: [TensorDType: Int] = [:]
            var total = 0
            for t in source {
                bytesByFamily[t.dtype.family, default: 0] += t.byteSize
                bytesByType[t.dtype, default: 0] += t.byteSize
                total += t.byteSize
            }
            let dominant = bytesByType.max(by: { $0.value < $1.value })?.key ?? .unknown
            return LayerSummary(
                id: idx,
                index: idx,
                tensorCount: items.count,
                totalBytes: total,
                bytesByFamily: bytesByFamily,
                dominantDType: dominant
            )
        }
    }

    public static func buildRecipe(from tensors: [TensorDescriptor]) -> [QuantRecipeRow] {
        let total = max(1, tensors.reduce(0) { $0 + $1.byteSize })
        var countMap: [TensorDType: Int] = [:]
        var byteMap: [TensorDType: Int] = [:]
        for t in tensors {
            countMap[t.dtype, default: 0] += 1
            byteMap[t.dtype, default: 0] += t.byteSize
        }
        return byteMap.keys
            .map { dtype in
                let bytes = byteMap[dtype] ?? 0
                return QuantRecipeRow(
                    dtype: dtype,
                    tensorCount: countMap[dtype] ?? 0,
                    totalBytes: bytes,
                    fractionOfBytes: Double(bytes) / Double(total)
                )
            }
            .sorted { $0.totalBytes > $1.totalBytes }
    }
}

/// Compact byte-formatting utilities.
public enum ByteFormat {
    public static func string(_ bytes: Int64) -> String {
        let b = Double(max(0, bytes))
        if b >= 1_073_741_824 { return String(format: "%.2f GiB", b / 1_073_741_824) }
        if b >= 1_048_576 { return String(format: "%.2f MiB", b / 1_048_576) }
        if b >= 1024 { return String(format: "%.1f KiB", b / 1024) }
        return "\(bytes) B"
    }

    public static func string(_ bytes: Int) -> String {
        string(Int64(bytes))
    }

    public static func parameters(_ count: Int) -> String {
        let c = Double(max(0, count))
        if c >= 1_000_000_000 { return String(format: "%.2fB", c / 1_000_000_000) }
        if c >= 1_000_000 { return String(format: "%.2fM", c / 1_000_000) }
        if c >= 1_000 { return String(format: "%.1fK", c / 1_000) }
        return "\(count)"
    }
}
