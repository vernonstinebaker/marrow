import Foundation

/// Zero-copy parser for single `.safetensors` files and multi-shard / MLX model directories.
public enum SafeTensorsParser {
    public static func parse(url: URL, isSpecimen: Bool = false) throws -> ModelDocument {
        let start = CFAbsoluteTimeGetCurrent()
        var isDir: ObjCBool = false
        guard FileManager.default.fileExists(atPath: url.path, isDirectory: &isDir) else {
            throw MarrowError.fileOpenFailed(path: url.path, errno: ENOENT)
        }

        let shardURLs: [URL]
        let folderURL: URL
        if isDir.boolValue {
            folderURL = url
            shardURLs = try discoverShards(in: url)
        } else {
            folderURL = url.deletingLastPathComponent()
            shardURLs = [url]
        }

        // Optional HuggingFace / MLX config.json
        var configDict: [String: Any] = [:]
        let configURL = folderURL.appendingPathComponent("config.json")
        if let cfgData = try? Data(contentsOf: configURL),
           let obj = try? JSONSerialization.jsonObject(with: cfgData) as? [String: Any] {
            configDict = obj
        }

        let mlxQuant = configDict["quantization"] as? [String: Any]
        let mlxBits = (mlxQuant?["bits"] as? NSNumber)?.intValue
        let mlxGroupSize = (mlxQuant?["group_size"] as? NSNumber)?.intValue
        let isMLX = mlxBits != nil || (configDict["model_type"] as? String)?.lowercased().contains("mlx") == true

        var mappedFiles: [URL: BinaryMappedFile] = [:]
        var tensors: [TensorDescriptor] = []
        var metadata: [MetadataEntry] = []
        var seenMetaKeys = Set<String>()
        var totalFileBytes = 0

        for shardURL in shardURLs {
            let mapped = try BinaryMappedFile(url: shardURL)
            mappedFiles[shardURL] = mapped
            totalFileBytes += mapped.byteCount

            let headerLenU64 = try mapped.read(UInt64.self, at: 0, context: "SafeTensors header length")
            guard headerLenU64 > 0, headerLenU64 <= 128 * 1024 * 1024, Int(headerLenU64) + 8 <= mapped.byteCount else {
                throw MarrowError.truncatedData(
                    context: "SafeTensors JSON header",
                    offset: 8,
                    needed: Int(min(headerLenU64, UInt64(Int.max))),
                    available: max(0, mapped.byteCount - 8)
                )
            }
            let headerData = try mapped.copyData(offset: 8, count: Int(headerLenU64), context: "SafeTensors header JSON")
            guard let json = try JSONSerialization.jsonObject(with: headerData) as? [String: Any] else {
                throw MarrowError.invalidJSON(context: shardURL.lastPathComponent)
            }
            let dataStart = 8 + Int(headerLenU64)

            if let meta = json["__metadata__"] as? [String: Any] {
                for (k, v) in meta.sorted(by: { $0.key < $1.key }) {
                    let key = "__metadata__.\(k)"
                    if seenMetaKeys.insert(key).inserted {
                        metadata.append(MetadataEntry(key: key, value: .string(String(describing: v))))
                    }
                }
            }

            // Collect all tensor keys first so we can link MLX .scales / .biases siblings
            let tensorKeys = Set(json.keys.filter { $0 != "__metadata__" })

            for (name, rawEntry) in json where name != "__metadata__" {
                guard let dict = rawEntry as? [String: Any],
                      let dtypeStr = dict["dtype"] as? String,
                      let shapeArr = dict["shape"] as? [NSNumber],
                      let offsetsArr = dict["data_offsets"] as? [NSNumber],
                      offsetsArr.count == 2 else {
                    continue
                }
                let shape = shapeArr.map(\.intValue)
                let relStart = offsetsArr[0].intValue
                let relEnd = offsetsArr[1].intValue
                let byteSize = max(0, relEnd - relStart)
                let baseDType = TensorDType.fromSafeTensors(dtypeStr)
                let (layer, role) = TensorDescriptor.inferLayerAndRole(for: name)

                var finalDType = baseDType
                var tBits: Int?
                var tGroup: Int?
                var scalesName: String?
                var biasesName: String?

                if baseDType == .u32, name.hasSuffix(".weight"), let bits = mlxBits {
                    let prefix = String(name.dropLast(".weight".count))
                    let candidateScales = "\(prefix).scales"
                    let candidateBiases = "\(prefix).biases"
                    if tensorKeys.contains(candidateScales) {
                        finalDType = bits == 8 ? .mlxQ8 : .mlxQ4
                        tBits = bits
                        tGroup = mlxGroupSize ?? 64
                        scalesName = candidateScales
                        if tensorKeys.contains(candidateBiases) {
                            biasesName = candidateBiases
                        }
                    }
                }

                tensors.append(TensorDescriptor(
                    name: name,
                    dims: shape,
                    dtype: finalDType,
                    rawDTypeName: tBits != nil ? "MLX_\(tBits!)bit" : dtypeStr,
                    byteOffset: dataStart + relStart,
                    byteSize: byteSize,
                    shardURL: shardURL,
                    layerIndex: layer,
                    role: role,
                    mlxGroupSize: tGroup,
                    mlxBits: tBits,
                    scalesTensorName: scalesName,
                    biasesTensorName: biasesName
                ))
            }
        }

        // Flatten key config.json items into metadata list
        for (k, v) in configDict.sorted(by: { $0.key < $1.key }) {
            let key = "config.\(k)"
            if seenMetaKeys.insert(key).inserted {
                if let n = v as? NSNumber {
                    if CFGetTypeID(n) == CFBooleanGetTypeID() {
                        metadata.append(MetadataEntry(key: key, value: .bool(n.boolValue)))
                    } else if String(cString: n.objCType) == "d" || String(cString: n.objCType) == "f" {
                        metadata.append(MetadataEntry(key: key, value: .float(n.doubleValue)))
                    } else {
                        metadata.append(MetadataEntry(key: key, value: .int(n.int64Value)))
                    }
                } else if let s = v as? String {
                    metadata.append(MetadataEntry(key: key, value: .string(s)))
                } else if let d = v as? [String: Any],
                          let data = try? JSONSerialization.data(withJSONObject: d),
                          let str = String(data: data, encoding: .utf8) {
                    metadata.append(MetadataEntry(key: key, value: .string(str)))
                }
            }
        }

        // Keep stable, natural tensor ordering
        tensors.sort {
            switch ($0.layerIndex, $1.layerIndex) {
            case let (a?, b?) where a != b: return a < b
            case (_?, nil): return true
            case (nil, _?): return false
            default: return $0.name < $1.name
            }
        }

        let weightBytes = tensors.reduce(0) { $0 + $1.byteSize }
        let totalParams = tensors
            .filter { $0.role != "Quant Scales" && $0.role != "Quant Biases" }
            .reduce(0) { $0 + $1.elementCount }
        let arch = extractArchitecture(config: configDict, tensors: tensors, isMLX: isMLX, mlxBits: mlxBits)
        let layers = ModelDocument.buildLayers(from: tensors)
        let recipe = ModelDocument.buildRecipe(from: tensors)
        let byName = Dictionary(tensors.map { ($0.name, $0) }, uniquingKeysWith: { a, _ in a })
        let ms = (CFAbsoluteTimeGetCurrent() - start) * 1000.0

        return ModelDocument(
            id: url,
            url: url,
            displayName: isDir.boolValue ? url.lastPathComponent : url.deletingPathExtension().lastPathComponent,
            format: isMLX ? .mlx : .safetensors,
            totalFileBytes: totalFileBytes,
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
            mappedFiles: mappedFiles
        )
    }

    private static func discoverShards(in dir: URL) throws -> [URL] {
        let indexURL = dir.appendingPathComponent("model.safetensors.index.json")
        if let data = try? Data(contentsOf: indexURL),
           let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
           let weightMap = obj["weight_map"] as? [String: String] {
            let uniqueFiles = Array(Set(weightMap.values)).sorted()
            var urls: [URL] = []
            for file in uniqueFiles {
                let candidate = dir.appendingPathComponent(file)
                guard FileManager.default.fileExists(atPath: candidate.path) else {
                    throw MarrowError.missingCompanionFile(file)
                }
                urls.append(candidate)
            }
            if !urls.isEmpty { return urls }
        }
        let entries = try FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil)
        let shards = entries.filter { $0.pathExtension.lowercased() == "safetensors" }.sorted { $0.lastPathComponent < $1.lastPathComponent }
        guard !shards.isEmpty else {
            throw MarrowError.unsupportedFormat("No .safetensors files found in \(dir.lastPathComponent).")
        }
        return shards
    }

    private static func extractArchitecture(config: [String: Any], tensors: [TensorDescriptor], isMLX: Bool, mlxBits: Int?) -> ModelArchitecture {
        let name = (config["model_type"] as? String) ?? (isMLX ? "mlx-transformer" : "safetensors")
        let layers = (config["num_hidden_layers"] as? NSNumber)?.intValue
            ?? ((tensors.compactMap(\.layerIndex).max() ?? -1) + 1)
        let hidden = (config["hidden_size"] as? NSNumber)?.intValue ?? 4096
        let heads = (config["num_attention_heads"] as? NSNumber)?.intValue ?? 32
        let kvHeads = (config["num_key_value_heads"] as? NSNumber)?.intValue ?? heads
        let headDim = (config["head_dim"] as? NSNumber)?.intValue ?? (heads > 0 ? max(1, hidden / heads) : 128)
        let ctx = (config["max_position_embeddings"] as? NSNumber)?.intValue ?? 32768
        let ff = (config["intermediate_size"] as? NSNumber)?.intValue ?? (hidden * 4)
        let vocab = (config["vocab_size"] as? NSNumber)?.intValue ?? 32000
        let experts = (config["num_local_experts"] as? NSNumber)?.intValue
            ?? (config["num_experts"] as? NSNumber)?.intValue
        let activeExperts = (config["num_experts_per_tok"] as? NSNumber)?.intValue
            ?? (config["num_experts_per_token"] as? NSNumber)?.intValue
        let sliding = (config["sliding_window"] as? NSNumber)?.intValue
        let qLabel = mlxBits.map { "MLX \($0)-bit" }

        return ModelArchitecture(
            name: name,
            blockCount: max(1, layers),
            hiddenSize: max(1, hidden),
            headCount: max(1, heads),
            kvHeadCount: max(1, kvHeads),
            headDim: max(1, headDim),
            contextLength: max(512, ctx),
            feedForwardSize: max(1, ff),
            vocabSize: max(1, vocab),
            expertCount: experts,
            activeExperts: activeExperts,
            slidingWindow: sliding,
            chatTemplate: nil,
            quantizationLabel: qLabel
        )
    }
}

/// Unified entry point for loading any supported local model path.
public enum ModelLoader {
    public static func load(url: URL, isSpecimen: Bool = false) throws -> ModelDocument {
        var isDir: ObjCBool = false
        if FileManager.default.fileExists(atPath: url.path, isDirectory: &isDir), isDir.boolValue {
            return try SafeTensorsParser.parse(url: url, isSpecimen: isSpecimen)
        }
        let ext = url.pathExtension.lowercased()
        if ext == "gguf" {
            return try GGUFParser.parse(url: url, isSpecimen: isSpecimen)
        }
        if ext == "safetensors" {
            return try SafeTensorsParser.parse(url: url, isSpecimen: isSpecimen)
        }
        // Magic-sniff unknown files (e.g. Ollama content-addressed blobs!)
        let mapped = try BinaryMappedFile(url: url)
        if mapped.byteCount >= 4 {
            let magic = try mapped.readASCII(at: 0, count: 4, context: "file magic")
            if magic == "GGUF" {
                return try GGUFParser.parse(url: url, isSpecimen: isSpecimen)
            }
        }
        throw MarrowError.unsupportedFormat("“\(url.lastPathComponent)” is not a GGUF, SafeTensors, or MLX model.")
    }
}
