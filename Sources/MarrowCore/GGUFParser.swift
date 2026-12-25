import Foundation

/// Zero-copy parser for GGUF v2 and v3 binary model files.
public enum GGUFParser {
    private static let defaultAlignment = 32

    public static func parse(url: URL, isSpecimen: Bool = false) throws -> ModelDocument {
        let start = CFAbsoluteTimeGetCurrent()
        let mapped = try BinaryMappedFile(url: url)

        let magic = try mapped.readASCII(at: 0, count: 4, context: "GGUF magic")
        guard magic == "GGUF" else {
            throw MarrowError.invalidMagic(expected: "GGUF", found: magic, offset: 0)
        }

        let version = try mapped.read(UInt32.self, at: 4, context: "GGUF version")
        guard version == 2 || version == 3 else {
            throw MarrowError.unsupportedVersion(version)
        }

        let tensorCountU64 = try mapped.read(UInt64.self, at: 8, context: "GGUF tensor count")
        let kvCountU64 = try mapped.read(UInt64.self, at: 16, context: "GGUF metadata count")
        // Sanity guards against corrupted counts trying to allocate gigabytes
        guard tensorCountU64 <= 1_000_000 else {
            throw MarrowError.unsupportedFormat("Unreasonable tensor count (\(tensorCountU64)).")
        }
        guard kvCountU64 <= 1_000_000 else {
            throw MarrowError.unsupportedFormat("Unreasonable metadata count (\(kvCountU64)).")
        }

        var cursor = 24
        var metadata: [MetadataEntry] = []
        metadata.reserveCapacity(Int(min(kvCountU64, 512)))
        var kvMap: [String: MetadataValue] = [:]

        for _ in 0..<kvCountU64 {
            let key = try readGGUFString(from: mapped, cursor: &cursor, context: "metadata key")
            let typeID = try mapped.read(UInt32.self, at: cursor, context: "metadata type for \(key)")
            cursor += 4
            let value = try readGGUFValue(typeID: typeID, from: mapped, cursor: &cursor, context: key)
            metadata.append(MetadataEntry(key: key, value: value))
            kvMap[key] = value
        }

        let alignment = max(1, kvMap["general.alignment"]?.asInt ?? defaultAlignment)

        struct RawTensorHeader {
            let name: String
            let dims: [Int] // logical [rows, cols]
            let dtype: TensorDType
            let rawTypeID: UInt32
            let relativeOffset: UInt64
        }

        var rawHeaders: [RawTensorHeader] = []
        rawHeaders.reserveCapacity(Int(tensorCountU64))

        for _ in 0..<tensorCountU64 {
            let name = try readGGUFString(from: mapped, cursor: &cursor, context: "tensor name")
            let nDims = try mapped.read(UInt32.self, at: cursor, context: "tensor rank for \(name)")
            cursor += 4
            guard nDims <= 8 else {
                throw MarrowError.unsupportedFormat("Tensor \(name) has unsupported rank \(nDims).")
            }
            var ggmlDims: [Int] = []
            ggmlDims.reserveCapacity(Int(nDims))
            for _ in 0..<nDims {
                let d = try mapped.read(UInt64.self, at: cursor, context: "tensor dim for \(name)")
                cursor += 8
                guard let di = Int(exactly: d), di >= 0 else {
                    throw MarrowError.shapeOverflow(dims: ggmlDims)
                }
                ggmlDims.append(di)
            }
            let typeID = try mapped.read(UInt32.self, at: cursor, context: "tensor dtype for \(name)")
            cursor += 4
            let relOffset = try mapped.read(UInt64.self, at: cursor, context: "tensor offset for \(name)")
            cursor += 8

            // GGML stores dims innermost-first [cols, rows, ...]; reverse to logical row-major [rows, cols]
            let logicalDims = ggmlDims.reversed().map { $0 }
            rawHeaders.append(RawTensorHeader(
                name: name,
                dims: logicalDims,
                dtype: TensorDType.fromGGML(rawID: typeID),
                rawTypeID: typeID,
                relativeOffset: relOffset
            ))
        }

        let rem = cursor % alignment
        let dataBaseOffset = rem == 0 ? cursor : cursor + (alignment - rem)

        var tensors: [TensorDescriptor] = []
        tensors.reserveCapacity(rawHeaders.count)
        var weightBytes = 0
        var totalParams = 0

        for h in rawHeaders {
            var elems = 1
            for d in h.dims {
                let (p, overflow) = elems.multipliedReportingOverflow(by: d)
                if overflow {
                    throw MarrowError.shapeOverflow(dims: h.dims)
                }
                elems = p
            }
            let computedBytes: Int
            if let info = h.dtype.blockInfo {
                let blocks = (elems + info.blockElements - 1) / info.blockElements
                let (prod, ov) = blocks.multipliedReportingOverflow(by: info.blockBytes)
                computedBytes = ov ? 0 : prod
            } else {
                computedBytes = 0
            }
            let absOffset = dataBaseOffset + Int(min(h.relativeOffset, UInt64(Int.max - dataBaseOffset)))
            let (layer, role) = TensorDescriptor.inferLayerAndRole(for: h.name)
            let desc = TensorDescriptor(
                name: h.name,
                dims: h.dims,
                dtype: h.dtype,
                rawDTypeName: h.dtype == .unknown ? "GGML(\(h.rawTypeID))" : h.dtype.rawValue,
                byteOffset: absOffset,
                byteSize: computedBytes,
                shardURL: url,
                layerIndex: layer,
                role: role
            )
            tensors.append(desc)
            weightBytes += computedBytes
            totalParams += elems
        }

        let arch = extractArchitecture(kv: kvMap, tensors: tensors)
        let layers = ModelDocument.buildLayers(from: tensors)
        let recipe = ModelDocument.buildRecipe(from: tensors)
        let byName = Dictionary(tensors.map { ($0.name, $0) }, uniquingKeysWith: { a, _ in a })
        let ms = (CFAbsoluteTimeGetCurrent() - start) * 1000.0

        return ModelDocument(
            id: url,
            url: url,
            displayName: url.deletingPathExtension().lastPathComponent,
            format: .gguf,
            totalFileBytes: mapped.byteCount,
            totalWeightBytes: weightBytes,
            totalParameters: totalParams,
            architecture: arch,
            tensors: tensors,
            tensorsByName: byName,
            layers: layers,
            quantRecipe: recipe,
            metadata: metadata,
            parseDurationMs: ms,
            isSpecimen: isSpecimen,
            mappedFiles: [url: mapped]
        )
    }

    private static func readGGUFString(from mapped: BinaryMappedFile, cursor: inout Int, context: String) throws -> String {
        let lenU64 = try mapped.read(UInt64.self, at: cursor, context: "\(context) length")
        cursor += 8
        guard lenU64 <= 16_777_216 else {
            throw MarrowError.unsupportedFormat("Unreasonable string length (\(lenU64)) in \(context).")
        }
        let len = Int(lenU64)
        let str = try mapped.readUTF8(at: cursor, count: len, context: context)
        cursor += len
        return str
    }

    private static func scalarSize(for typeID: UInt32) -> Int? {
        switch typeID {
        case 0, 1, 7: 1     // uint8, int8, bool
        case 2, 3: 2        // uint16, int16
        case 4, 5, 6: 4     // uint32, int32, float32
        case 10, 11, 12: 8  // uint64, int64, float64
        default: nil
        }
    }

    private static func typeName(for typeID: UInt32) -> String {
        switch typeID {
        case 0: "u8"
        case 1: "i8"
        case 2: "u16"
        case 3: "i16"
        case 4: "u32"
        case 5: "i32"
        case 6: "f32"
        case 7: "bool"
        case 8: "string"
        case 9: "array"
        case 10: "u64"
        case 11: "i64"
        case 12: "f64"
        default: "type(\(typeID))"
        }
    }

    private static func readGGUFValue(typeID: UInt32, from mapped: BinaryMappedFile, cursor: inout Int, context: String) throws -> MetadataValue {
        switch typeID {
        case 0:
            let v = try mapped.read(UInt8.self, at: cursor, context: context); cursor += 1
            return .uint(UInt64(v))
        case 1:
            let v = try mapped.read(Int8.self, at: cursor, context: context); cursor += 1
            return .int(Int64(v))
        case 2:
            let v = try mapped.read(UInt16.self, at: cursor, context: context); cursor += 2
            return .uint(UInt64(v))
        case 3:
            let v = try mapped.read(Int16.self, at: cursor, context: context); cursor += 2
            return .int(Int64(v))
        case 4:
            let v = try mapped.read(UInt32.self, at: cursor, context: context); cursor += 4
            return .uint(UInt64(v))
        case 5:
            let v = try mapped.read(Int32.self, at: cursor, context: context); cursor += 4
            return .int(Int64(v))
        case 6:
            let v = try mapped.readFloat32(at: cursor, context: context); cursor += 4
            return .float(Double(v))
        case 7:
            let v = try mapped.read(UInt8.self, at: cursor, context: context); cursor += 1
            return .bool(v != 0)
        case 8:
            let s = try readGGUFString(from: mapped, cursor: &cursor, context: context)
            return .string(s)
        case 9:
            let elemType = try mapped.read(UInt32.self, at: cursor, context: "\(context) array elem type")
            cursor += 4
            let countU64 = try mapped.read(UInt64.self, at: cursor, context: "\(context) array count")
            cursor += 8
            guard countU64 <= 2_000_000 else {
                throw MarrowError.unsupportedFormat("Unreasonable array length (\(countU64)) in \(context).")
            }
            let count = Int(countU64)
            if let sz = scalarSize(for: elemType) {
                let (bytes, ov) = count.multipliedReportingOverflow(by: sz)
                if ov { throw MarrowError.unsupportedFormat("Array byte overflow in \(context).") }
                try mapped.ensureAvailable(offset: cursor, count: bytes, context: "\(context) array data")
                cursor += bytes
                return .arraySummary(count: count, elementType: typeName(for: elemType), preview: "")
            } else if elemType == 8 {
                var previewItems: [String] = []
                for i in 0..<count {
                    let s = try readGGUFString(from: mapped, cursor: &cursor, context: "\(context)[\(i)]")
                    if i < 3 { previewItems.append(s) }
                }
                let preview = previewItems.joined(separator: ", ") + (count > 3 ? ", …" : "")
                return .arraySummary(count: count, elementType: "string", preview: preview)
            } else {
                for i in 0..<count {
                    _ = try readGGUFValue(typeID: elemType, from: mapped, cursor: &cursor, context: "\(context)[\(i)]")
                }
                return .arraySummary(count: count, elementType: typeName(for: elemType), preview: "")
            }
        case 10:
            let v = try mapped.read(UInt64.self, at: cursor, context: context); cursor += 8
            return .uint(v)
        case 11:
            let v = try mapped.read(Int64.self, at: cursor, context: context); cursor += 8
            return .int(v)
        case 12:
            let v = try mapped.readFloat64(at: cursor, context: context); cursor += 8
            return .float(v)
        default:
            throw MarrowError.invalidMetadataValue(typeID: typeID, offset: cursor - 4)
        }
    }

    private static func extractArchitecture(kv: [String: MetadataValue], tensors: [TensorDescriptor]) -> ModelArchitecture {
        let archName = kv["general.architecture"]?.fullString ?? "transformer"
        let prefix = archName + "."

        let blockCount = kv[prefix + "block_count"]?.asInt
            ?? ((tensors.compactMap(\.layerIndex).max() ?? -1) + 1)
        let hiddenSize = kv[prefix + "embedding_length"]?.asInt ?? 4096
        let headCount = kv[prefix + "attention.head_count"]?.asInt ?? 32
        let kvHeadCount = kv[prefix + "attention.head_count_kv"]?.asInt ?? headCount
        let headDim = kv[prefix + "attention.key_length"]?.asInt
            ?? (headCount > 0 ? max(1, hiddenSize / headCount) : 128)
        let contextLength = kv[prefix + "context_length"]?.asInt ?? 32768
        let ffSize = kv[prefix + "feed_forward_length"]?.asInt ?? (hiddenSize * 4)
        let vocabSize = kv[prefix + "vocab_size"]?.asInt ?? 32000
        let expertCount = kv[prefix + "expert_count"]?.asInt
        let activeExperts = kv[prefix + "expert_used_count"]?.asInt
        let slidingWindow = kv[prefix + "attention.sliding_window"]?.asInt
        let chatTemplate = kv["tokenizer.chat_template"]?.fullString
        let quantLabel: String?
        if let qv = kv["general.quantization_label"]?.fullString {
            quantLabel = qv
        } else if let ft = kv["general.file_type"]?.asInt {
            quantLabel = ggufFileTypeLabel(ft)
        } else {
            quantLabel = nil
        }

        return ModelArchitecture(
            name: archName,
            blockCount: max(1, blockCount),
            hiddenSize: max(1, hiddenSize),
            headCount: max(1, headCount),
            kvHeadCount: max(1, kvHeadCount),
            headDim: max(1, headDim),
            contextLength: max(512, contextLength),
            feedForwardSize: max(1, ffSize),
            vocabSize: max(1, vocabSize),
            expertCount: expertCount,
            activeExperts: activeExperts,
            slidingWindow: slidingWindow,
            chatTemplate: chatTemplate,
            quantizationLabel: quantLabel
        )
    }

    private static func ggufFileTypeLabel(_ id: Int) -> String {
        switch id {
        case 0: "F32"
        case 1: "F16"
        case 2: "Q4_0"
        case 3: "Q4_1"
        case 7: "Q8_0"
        case 10: "Q2_K"
        case 12: "Q3_K_M"
        case 14: "Q4_K_S"
        case 15: "Q4_K_M"
        case 16: "Q5_K_S"
        case 17: "Q5_K_M"
        case 18: "Q6_K"
        default: "FT-\(id)"
        }
    }
}
