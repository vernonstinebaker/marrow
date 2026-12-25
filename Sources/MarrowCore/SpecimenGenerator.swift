import Foundation

/// Generates genuine, compact binary model specimens (GGUF v3 & MLX SafeTensors) into Application Support
/// so every byte rendered on first launch flows through the exact same mmap, parser, dequantizer,
/// Accelerate analytics, and Metal pipeline as a 40 GiB user model.
public enum SpecimenGenerator {
    public struct SpecimenSet: Sendable {
        public let qwenQ4URL: URL
        public let qwenF16URL: URL
        public let nanoMoEURL: URL
        public let directoryURL: URL

        public var discoveredModels: [DiscoveredModel] {
            let size = { (u: URL) -> Int64 in
                var isDir: ObjCBool = false
                if FileManager.default.fileExists(atPath: u.path, isDirectory: &isDir), isDir.boolValue {
                    let files = (try? FileManager.default.contentsOfDirectory(at: u, includingPropertiesForKeys: [.fileSizeKey])) ?? []
                    return files.reduce(0) { $0 + Int64((try? $1.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0) }
                }
                return Int64((try? u.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0)
            }
            return [
                DiscoveredModel(id: qwenQ4URL, url: qwenQ4URL, name: "Qwen3-8B-Specimen-Q4_K_M", source: .specimen, sizeBytes: size(qwenQ4URL), formatHint: .gguf),
                DiscoveredModel(id: qwenF16URL, url: qwenF16URL, name: "Qwen3-8B-Specimen-F16", source: .specimen, sizeBytes: size(qwenF16URL), formatHint: .gguf),
                DiscoveredModel(id: nanoMoEURL, url: nanoMoEURL, name: "NanoMoE-MLX-4bit", source: .specimen, sizeBytes: size(nanoMoEURL), formatHint: .mlx),
            ]
        }
    }

    public static func defaultDirectory() -> URL {
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? FileManager.default.temporaryDirectory
        return base.appendingPathComponent("Marrow/Specimens", isDirectory: true)
    }

    public static func ensureSpecimens(in directory: URL = defaultDirectory()) throws -> SpecimenSet {
        let fm = FileManager.default
        try fm.createDirectory(at: directory, withIntermediateDirectories: true)

        let q4URL = directory.appendingPathComponent("Qwen3-8B-Specimen-Q4_K_M.gguf")
        let f16URL = directory.appendingPathComponent("Qwen3-8B-Specimen-F16.gguf")
        let moeDir = directory.appendingPathComponent("NanoMoE-MLX-4bit", isDirectory: true)

        // Marker version so updated specimen schemas regenerate cleanly
        let marker = directory.appendingPathComponent(".specimens-v1")
        if !fm.fileExists(atPath: marker.path)
            || !fm.fileExists(atPath: q4URL.path)
            || !fm.fileExists(atPath: f16URL.path)
            || !fm.fileExists(atPath: moeDir.appendingPathComponent("model.safetensors").path) {
            try writeGGUFPair(q4URL: q4URL, f16URL: f16URL)
            try writeMLXMoESpecimen(dir: moeDir)
            try Data("v1".utf8).write(to: marker)
        }

        return SpecimenSet(qwenQ4URL: q4URL, qwenF16URL: f16URL, nanoMoEURL: moeDir, directoryURL: directory)
    }

    // MARK: - Deterministic realistic weight synthesizer

    private static func synthMatrix(rows: Int, cols: Int, layer: Int, roleSeed: Int, outlierRows: [Int], outlierCols: [Int]) -> [Float] {
        var out = [Float](repeating: 0, count: rows * cols)
        let phase = Float(layer) * 0.65 + Float(roleSeed) * 1.13
        for r in 0..<rows {
            let isOR = outlierRows.contains(r)
            let fr = Float(r)
            for c in 0..<cols {
                let isOC = outlierCols.contains(c)
                let fc = Float(c)
                let wave = sin(fr * 0.14 + phase) * cos(fc * 0.11 - phase * 0.6)
                let harmonic = 0.35 * sin(fr * 0.31 - fc * 0.27 + phase * 1.4)
                let diagDist = (fr / Float(max(1, rows)) - fc / Float(max(1, cols)))
                let diag = exp(-diagDist * diagDist * 28.0) * (roleSeed % 2 == 0 ? 0.55 : -0.45)
                // Deterministic pseudo-noise for natural weight texture
                let h = ((r &* 374761393) &+ (c &* 668265263) &+ (layer &* 2147483647) &+ (roleSeed &* 1597334677)) & 0xFFFF
                let noise = (Float(h) / 32767.5 - 1.0) * 0.22

                var w = (wave * 0.42 + harmonic + diag + noise) * 0.42
                if isOR { w = w * 2.1 + (wave >= 0 ? 1.45 : -1.45) }
                if isOC { w = w * 1.9 + (cos(fr * 0.09 + phase) >= 0 ? 1.32 : -1.32) }
                if isOR && isOC { w = w >= 0 ? 4.35 : -4.20 }
                out[r * cols + c] = w
            }
        }
        return out
    }

    // MARK: - Block encoders

    private static func appendLE<T: FixedWidthInteger>(_ data: inout Data, _ v: T) {
        var le = v.littleEndian
        withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
    }

    private static func appendGGUFString(_ data: inout Data, _ s: String) {
        let bytes = Array(s.utf8)
        appendLE(&data, UInt64(bytes.count))
        data.append(contentsOf: bytes)
    }

    private static func encodeF16(_ weights: [Float]) -> Data {
        var d = Data(capacity: weights.count * 2)
        for w in weights {
            appendLE(&d, Float16(w).bitPattern)
        }
        return d
    }

    private static func encodeQ8_0(_ weights: [Float]) -> Data {
        let blockCount = (weights.count + 31) / 32
        var d = Data(capacity: blockCount * 34)
        for b in 0..<blockCount {
            let start = b * 32
            let end = min(weights.count, start + 32)
            var amax: Float = 0
            for i in start..<end { amax = max(amax, abs(weights[i])) }
            let scale = amax > 0 ? amax / 127.0 : 0
            let inv = scale > 0 ? 1.0 / scale : 0
            appendLE(&d, Float16(scale).bitPattern)
            for j in 0..<32 {
                let w = start + j < weights.count ? weights[start + j] : 0
                let q = Int8(max(-127, min(127, Int((w * inv).rounded()))))
                d.append(UInt8(bitPattern: q))
            }
        }
        return d
    }

    private static func encodeQ4_0(_ weights: [Float]) -> Data {
        let blockCount = (weights.count + 31) / 32
        var d = Data(capacity: blockCount * 18)
        for b in 0..<blockCount {
            let start = b * 32
            var amax: Float = 0
            for j in 0..<32 where start + j < weights.count {
                amax = max(amax, abs(weights[start + j]))
            }
            let scale = amax > 0 ? amax / 7.0 : 0
            let inv = scale > 0 ? 1.0 / scale : 0
            appendLE(&d, Float16(scale).bitPattern)
            for j in 0..<16 {
                let w0 = start + j < weights.count ? weights[start + j] : 0
                let w1 = start + j + 16 < weights.count ? weights[start + j + 16] : 0
                let q0 = UInt8(max(0, min(15, Int((w0 * inv).rounded()) + 8)))
                let q1 = UInt8(max(0, min(15, Int((w1 * inv).rounded()) + 8)))
                d.append(q0 | (q1 << 4))
            }
        }
        return d
    }

    /// Encodes 256-element blocks in genuine Q4_K layout matching `TensorDequantizer.decodeSingleBlock`.
    private static func encodeQ4_K(_ weights: [Float]) -> Data {
        let blockCount = (weights.count + 255) / 256
        var out = Data(capacity: blockCount * 144)
        for b in 0..<blockCount {
            let base = b * 256
            // 8 sub-blocks of 32 weights
            var subScales = [Float](repeating: 0, count: 8)
            var subMins = [Float](repeating: 0, count: 8)
            var maxScale: Float = 0
            var maxMin: Float = 0
            for sb in 0..<8 {
                var mn: Float = .greatestFiniteMagnitude
                var mx: Float = -.greatestFiniteMagnitude
                for l in 0..<32 {
                    let v = base + sb * 32 + l < weights.count ? weights[base + sb * 32 + l] : 0
                    mn = min(mn, v)
                    mx = max(mx, v)
                }
                let minPos = max(0, -mn)
                let sc = max(0, (mx + minPos) / 15.0)
                subScales[sb] = sc
                subMins[sb] = minPos
                maxScale = max(maxScale, sc)
                maxMin = max(maxMin, minPos)
            }
            let d = maxScale > 0 ? maxScale / 63.0 : 0
            let dmin = maxMin > 0 ? maxMin / 63.0 : 0
            let dF16 = Float(Float16(d))
            let dminF16 = Float(Float16(dmin))

            var qScales = [UInt8](repeating: 0, count: 8)
            var qMins = [UInt8](repeating: 0, count: 8)
            for sb in 0..<8 {
                qScales[sb] = dF16 > 0 ? UInt8(max(0, min(63, Int((subScales[sb] / dF16).rounded())))) : 0
                qMins[sb] = dminF16 > 0 ? UInt8(max(0, min(63, Int((subMins[sb] / dminF16).rounded())))) : 0
            }

            // Pack 12-byte scales/mins matching `getScaleMinK4`
            var scBytes = [UInt8](repeating: 0, count: 12)
            for j in 0..<4 {
                scBytes[j] = (qScales[j] & 63) | (((qScales[j + 4] >> 4) & 3) << 6)
                scBytes[j + 4] = (qMins[j] & 63) | (((qMins[j + 4] >> 4) & 3) << 6)
                scBytes[j + 8] = (qScales[j + 4] & 0x0F) | ((qMins[j + 4] & 0x0F) << 4)
            }

            appendLE(&out, Float16(dF16).bitPattern)
            appendLE(&out, Float16(dminF16).bitPattern)
            out.append(contentsOf: scBytes)

            for g in 0..<4 {
                let sb0 = g * 2
                let sb1 = sb0 + 1
                let d0 = dF16 * Float(qScales[sb0])
                let m0 = dminF16 * Float(qMins[sb0])
                let d1 = dF16 * Float(qScales[sb1])
                let m1 = dminF16 * Float(qMins[sb1])
                for l in 0..<32 {
                    let v0 = base + sb0 * 32 + l < weights.count ? weights[base + sb0 * 32 + l] : 0
                    let v1 = base + sb1 * 32 + l < weights.count ? weights[base + sb1 * 32 + l] : 0
                    let q0 = d0 > 0 ? UInt8(max(0, min(15, Int(((v0 + m0) / d0).rounded())))) : 0
                    let q1 = d1 > 0 ? UInt8(max(0, min(15, Int(((v1 + m1) / d1).rounded())))) : 0
                    out.append(q0 | (q1 << 4))
                }
            }
        }
        return out
    }

    // MARK: - Build Qwen3 Q4_K_M & F16 GGUF v3 specimen pair

    private struct TensorSpec {
        let name: String
        let rows: Int
        let cols: Int
        let q4TypeID: UInt32   // 1 = F16, 8 = Q8_0, 12 = Q4_K, 2 = Q4_0
        let weights: [Float]
    }

    private static func writeGGUFPair(q4URL: URL, f16URL: URL) throws {
        var specs: [TensorSpec] = []
        let layers = 8
        for l in 0..<layers {
            let attnQ = synthMatrix(rows: 128, cols: 128, layer: l, roleSeed: 1, outlierRows: l == 7 ? [33, 91] : [], outlierCols: l == 7 ? [48] : [])
            let attnK = synthMatrix(rows: 64, cols: 128, layer: l, roleSeed: 2, outlierRows: [], outlierCols: l == 3 ? [19] : [])
            let attnV = synthMatrix(rows: 64, cols: 128, layer: l, roleSeed: 3, outlierRows: l == 7 ? [18, 52] : [], outlierCols: l == 7 ? [77] : [])
            let attnO = synthMatrix(rows: 128, cols: 128, layer: l, roleSeed: 4, outlierRows: [], outlierCols: [])
            let ffnDown = synthMatrix(
                rows: 128, cols: 128, layer: l, roleSeed: 5,
                outlierRows: l == 4 ? [29, 86] : (l == 2 ? [61] : []),
                outlierCols: l == 4 ? [41, 98] : (l == 2 ? [24] : [])
            )
            let ffnGate = synthMatrix(rows: 128, cols: 128, layer: l, roleSeed: 6, outlierRows: [], outlierCols: [])
            let ffnUp = synthMatrix(rows: 128, cols: 128, layer: l, roleSeed: 7, outlierRows: [], outlierCols: [])
            let norm = (0..<128).map { Float(0.85 + 0.3 * sin(Float($0 + l * 7) * 0.25)) }

            specs.append(TensorSpec(name: "blk.\(l).attn_q.weight", rows: 128, cols: 128, q4TypeID: 12, weights: attnQ))
            specs.append(TensorSpec(name: "blk.\(l).attn_k.weight", rows: 64, cols: 128, q4TypeID: 8, weights: attnK))
            specs.append(TensorSpec(name: "blk.\(l).attn_v.weight", rows: 64, cols: 128, q4TypeID: l == 7 ? 8 : 12, weights: attnV))
            specs.append(TensorSpec(name: "blk.\(l).attn_output.weight", rows: 128, cols: 128, q4TypeID: 12, weights: attnO))
            specs.append(TensorSpec(name: "blk.\(l).ffn_gate.weight", rows: 128, cols: 128, q4TypeID: 12, weights: ffnGate))
            specs.append(TensorSpec(name: "blk.\(l).ffn_up.weight", rows: 128, cols: 128, q4TypeID: 12, weights: ffnUp))
            specs.append(TensorSpec(name: "blk.\(l).ffn_down.weight", rows: 128, cols: 128, q4TypeID: l == 4 ? 8 : 12, weights: ffnDown))
            specs.append(TensorSpec(name: "blk.\(l).attn_norm.weight", rows: 128, cols: 1, q4TypeID: 1, weights: norm))
        }

        try writeGGUFFile(to: q4URL, quantLabel: "Q4_K_M", fileType: 15, specs: specs, forceF16: false)
        try writeGGUFFile(to: f16URL, quantLabel: "F16", fileType: 1, specs: specs, forceF16: true)
    }

    private static func writeGGUFFile(
        to url: URL,
        quantLabel: String,
        fileType: UInt32,
        specs: [TensorSpec],
        forceF16: Bool
    ) throws {
        var file = Data()
        file.append(contentsOf: "GGUF".utf8)
        appendLE(&file, UInt32(3))                   // GGUF v3
        appendLE(&file, UInt64(specs.count))

        let kvEntries: [(String, UInt32, Any)] = [
            ("general.architecture", 8, "qwen3"),
            ("general.name", 8, "Qwen3-8B-Specimen (\(quantLabel))"),
            ("general.quantization_label", 8, quantLabel),
            ("general.file_type", 4, fileType),
            ("general.specimen", 7, true),
            ("qwen3.block_count", 4, UInt32(8)),
            ("qwen3.embedding_length", 4, UInt32(4096)),
            ("qwen3.feed_forward_length", 4, UInt32(12288)),
            ("qwen3.context_length", 4, UInt32(131072)),
            ("qwen3.attention.head_count", 4, UInt32(32)),
            ("qwen3.attention.head_count_kv", 4, UInt32(8)),
            ("qwen3.attention.key_length", 4, UInt32(128)),
            ("qwen3.vocab_size", 4, UInt32(151936)),
            ("tokenizer.chat_template", 8, "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}<|im_start|>assistant\n"),
        ]
        appendLE(&file, UInt64(kvEntries.count))

        for (key, tid, val) in kvEntries {
            appendGGUFString(&file, key)
            appendLE(&file, tid)
            switch tid {
            case 4: appendLE(&file, val as! UInt32)
            case 7: file.append((val as! Bool) ? 1 : 0)
            case 8: appendGGUFString(&file, val as! String)
            default: break
            }
        }

        // Encode tensor payloads first so offsets are exact
        var payload = Data()
        var headers: [(TensorSpec, UInt32, Int)] = []
        for spec in specs {
            let tid = forceF16 ? 1 : spec.q4TypeID
            let encoded: Data
            switch tid {
            case 1: encoded = encodeF16(spec.weights)
            case 8: encoded = encodeQ8_0(spec.weights)
            case 2: encoded = encodeQ4_0(spec.weights)
            default: encoded = encodeQ4_K(spec.weights)
            }
            let offset = payload.count
            payload.append(encoded)
            // Align each tensor to 32 bytes inside data section
            let pad = (32 - (payload.count % 32)) % 32
            if pad > 0 { payload.append(Data(repeating: 0, count: pad)) }
            headers.append((spec, tid, offset))
        }

        for (spec, tid, offset) in headers {
            appendGGUFString(&file, spec.name)
            if spec.cols == 1 {
                appendLE(&file, UInt32(1))
                appendLE(&file, UInt64(spec.rows))
            } else {
                appendLE(&file, UInt32(2))
                appendLE(&file, UInt64(spec.cols)) // GGML innermost first
                appendLE(&file, UInt64(spec.rows))
            }
            appendLE(&file, tid)
            appendLE(&file, UInt64(offset))
        }

        let alignPad = (32 - (file.count % 32)) % 32
        if alignPad > 0 { file.append(Data(repeating: 0, count: alignPad)) }
        file.append(payload)
        try file.write(to: url)
    }

    private static func writeMLXMoESpecimen(dir: URL) throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let config: [String: Any] = [
            "model_type": "mixtral-moe",
            "num_hidden_layers": 6,
            "hidden_size": 4096,
            "intermediate_size": 14336,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "max_position_embeddings": 65536,
            "vocab_size": 32768,
            "num_local_experts": 8,
            "num_experts_per_tok": 2,
            "quantization": ["bits": 4, "group_size": 64]
        ]
        let cfgData = try JSONSerialization.data(withJSONObject: config, options: [.prettyPrinted, .sortedKeys])
        try cfgData.write(to: dir.appendingPathComponent("config.json"))

        // Build SafeTensors binary with real MLX 4-bit packed U32 weights + F16 scales/biases
        var header: [String: Any] = [
            "__metadata__": ["format": "mlx", "specimen": "true", "quantization": "4-bit group 64"]
        ]
        var payload = Data()
        let rows = 64
        let cols = 128
        let packFactor = 8
        let packedCols = cols / packFactor
        let groupSize = 64
        let groupsPerRow = cols / groupSize

        for l in 0..<6 {
            let mat = synthMatrix(
                rows: rows, cols: cols, layer: l, roleSeed: 10 + l,
                outlierRows: l == 3 ? [14, 47] : [],
                outlierCols: l == 3 ? [62] : []
            )
            var wData = Data(capacity: rows * packedCols * 4)
            var sData = Data(capacity: rows * groupsPerRow * 2)
            var bData = Data(capacity: rows * groupsPerRow * 2)

            for r in 0..<rows {
                for g in 0..<groupsPerRow {
                    let cStart = g * groupSize
                    var mn: Float = .greatestFiniteMagnitude
                    var mx: Float = -.greatestFiniteMagnitude
                    for c in cStart..<(cStart + groupSize) {
                        let v = mat[r * cols + c]
                        mn = min(mn, v); mx = max(mx, v)
                    }
                    let scale = max(1e-5, (mx - mn) / 15.0)
                    let bias = mn
                    appendLE(&sData, Float16(scale).bitPattern)
                    appendLE(&bData, Float16(bias).bitPattern)

                    for wordIdx in 0..<(groupSize / packFactor) {
                        var word: UInt32 = 0
                        for lane in 0..<packFactor {
                            let c = cStart + wordIdx * packFactor + lane
                            let v = mat[r * cols + c]
                            let q = UInt32(max(0, min(15, Int(((v - bias) / scale).rounded()))))
                            word |= (q << (lane * 4))
                        }
                        appendLE(&wData, word)
                    }
                }
            }

            let wStart = payload.count; payload.append(wData)
            let sStart = payload.count; payload.append(sData)
            let bStart = payload.count; payload.append(bData)
            let base = "model.layers.\(l).mlp.down_proj"
            header["\(base).weight"] = ["dtype": "U32", "shape": [rows, packedCols], "data_offsets": [wStart, wStart + wData.count]]
            header["\(base).scales"] = ["dtype": "F16", "shape": [rows, groupsPerRow], "data_offsets": [sStart, sStart + sData.count]]
            header["\(base).biases"] = ["dtype": "F16", "shape": [rows, groupsPerRow], "data_offsets": [bStart, bStart + bData.count]]
        }

        let headerJSON = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
        var file = Data()
        appendLE(&file, UInt64(headerJSON.count))
        file.append(headerJSON)
        file.append(payload)
        try file.write(to: dir.appendingPathComponent("model.safetensors"))
    }
}
