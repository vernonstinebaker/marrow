import Foundation
import Testing
@testable import MarrowCore

@Suite("MarrowCore")
struct MarrowCoreTests {

    @Test func `Specimen generation and GGUF v3 parsing`() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("marrow-test-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }

        let set = try SpecimenGenerator.ensureSpecimens(in: dir)
        let q4 = try ModelLoader.load(url: set.qwenQ4URL, isSpecimen: true)
        let f16 = try ModelLoader.load(url: set.qwenF16URL, isSpecimen: true)

        #expect(q4.format == .gguf)
        #expect(q4.architecture.name == "qwen3")
        #expect(q4.architecture.blockCount == 8)
        #expect(q4.architecture.headCount == 32)
        #expect(q4.architecture.kvHeadCount == 8)
        #expect(q4.tensors.count == 64)
        #expect(q4.layers.count == 8)
        #expect(q4.totalWeightBytes < f16.totalWeightBytes)
        #expect(q4.primaryQuantLabel == "Q4_K_M")
        #expect(f16.primaryQuantLabel == "F16")
    }

    @Test func `MLX 4-bit SafeTensors parsing and dequantization`() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("marrow-mlx-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }

        let set = try SpecimenGenerator.ensureSpecimens(in: dir)
        let moe = try ModelLoader.load(url: set.nanoMoEURL, isSpecimen: true)

        #expect(moe.format == .mlx)
        #expect(moe.architecture.isMoE == true)
        #expect(moe.architecture.expertCount == 8)
        #expect(moe.architecture.activeExperts == 2)
        #expect(moe.primaryQuantLabel == "MLX 4-bit")

        let weightTensor = try #require(moe.tensorsByName["model.layers.3.mlp.down_proj.weight"])
        #expect(weightTensor.dtype == .mlxQ4)
        #expect(weightTensor.logicalShape == [64, 128])

        let matrix = try TensorDequantizer.dequantize(tensor: weightTensor, in: moe, maxDimension: 256)
        #expect(matrix.rows == 64)
        #expect(matrix.cols == 128)
        let stats = WeightAnalytics.analyze(matrix: matrix)
        #expect(stats.maxAbs > 1.0)
        #expect(stats.outlierChannelCount >= 1)
    }

    @Test func `Exact block dequantization for Q8_0, Q4_0, BF16, F16, F32`() {
        // Q8_0: scale = 0.5, quants = [0, 1, -2, 10, ...]
        var q8Bytes = Data()
        var scaleBits = Float16(0.5).bitPattern.littleEndian
        withUnsafeBytes(of: &scaleBits) { q8Bytes.append(contentsOf: $0) }
        for i in 0..<32 {
            let v: Int8 = (i == 1) ? 1 : (i == 2 ? -2 : (i == 3 ? 10 : 0))
            q8Bytes.append(UInt8(bitPattern: v))
        }
        var outQ8 = [Float](repeating: 0, count: 32)
        q8Bytes.withUnsafeBytes { raw in
            TensorDequantizer.decodeSingleBlock(dtype: .q8_0, raw: raw, blockOffset: 0, into: &outQ8)
        }
        #expect(abs(outQ8[0] - 0.0) < 1e-4)
        #expect(abs(outQ8[1] - 0.5) < 1e-4)
        #expect(abs(outQ8[2] + 1.0) < 1e-4)
        #expect(abs(outQ8[3] - 5.0) < 1e-4)

        // Q4_0: scale = 2.0, byte0 = 0x9A -> lo=10-8=+2 (+4.0), hi=9-8=+1 (+2.0)
        var q4Bytes = Data()
        var q4Scale = Float16(2.0).bitPattern.littleEndian
        withUnsafeBytes(of: &q4Scale) { q4Bytes.append(contentsOf: $0) }
        q4Bytes.append(0x9A)
        q4Bytes.append(contentsOf: repeatElement(UInt8(0x88), count: 15))
        var outQ4 = [Float](repeating: 0, count: 32)
        q4Bytes.withUnsafeBytes { raw in
            TensorDequantizer.decodeSingleBlock(dtype: .q4_0, raw: raw, blockOffset: 0, into: &outQ4)
        }
        #expect(abs(outQ4[0] - 4.0) < 1e-4)
        #expect(abs(outQ4[16] - 2.0) < 1e-4)
        #expect(abs(outQ4[1] - 0.0) < 1e-4)

        // BF16: 0x3FC0 -> 1.5
        let bfBytes = Data([0xC0, 0x3F])
        var outBF = [Float](repeating: 0, count: 1)
        bfBytes.withUnsafeBytes { raw in
            TensorDequantizer.decodeSingleBlock(dtype: .bf16, raw: raw, blockOffset: 0, into: &outBF)
        }
        #expect(abs(outBF[0] - 1.5) < 1e-5)

        // F32: -3.25
        var f32Val: Float = -3.25
        var f32Bytes = Data()
        withUnsafeBytes(of: &f32Val) { f32Bytes.append(contentsOf: $0) }
        var outF32 = [Float](repeating: 0, count: 1)
        f32Bytes.withUnsafeBytes { raw in
            TensorDequantizer.decodeSingleBlock(dtype: .f32, raw: raw, blockOffset: 0, into: &outF32)
        }
        #expect(abs(outF32[0] + 3.25) < 1e-6)
    }

    @Test func `Quant diff computes real SQNR and cosine similarity`() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("marrow-diff-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }

        let set = try SpecimenGenerator.ensureSpecimens(in: dir)
        let q4 = try ModelLoader.load(url: set.qwenQ4URL, isSpecimen: true)
        let f16 = try ModelLoader.load(url: set.qwenF16URL, isSpecimen: true)

        let name = "blk.2.attn_q.weight"
        let tA = try #require(q4.tensorsByName[name])
        let tB = try #require(f16.tensorsByName[name])
        let mA = try TensorDequantizer.dequantize(tensor: tA, in: q4)
        let mB = try TensorDequantizer.dequantize(tensor: tB, in: f16)

        let diff = try WeightAnalytics.diff(a: mA, b: mB)
        #expect(diff.cosineSimilarity > 0.98)
        #expect(diff.sqnrDB > 15.0)
        #expect(diff.maxAbsError > 0.0)
        #expect(diff.rmse > 0.0)

        // Self-diff should be essentially perfect
        let selfDiff = try WeightAnalytics.diff(a: mB, b: mB)
        #expect(selfDiff.sqnrDB >= 99.0)
        #expect(selfDiff.cosineSimilarity > 0.99999)
        #expect(selfDiff.maxAbsError == 0)
    }

    @Test func `Outlier channel detection catches injected Layer 4 spikes`() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("marrow-out-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }

        let set = try SpecimenGenerator.ensureSpecimens(in: dir)
        let q4 = try ModelLoader.load(url: set.qwenQ4URL, isSpecimen: true)
        let t = try #require(q4.tensorsByName["blk.4.ffn_down.weight"])
        let m = try TensorDequantizer.dequantize(tensor: t, in: q4)
        let stats = WeightAnalytics.analyze(matrix: m)

        #expect(stats.outlierRowIndices.contains(29))
        #expect(stats.outlierRowIndices.contains(86))
        #expect(stats.outlierColIndices.contains(41))
        #expect(stats.outlierColIndices.contains(98))
    }

    @Test func `Unified memory floorplan KV cache math and fit verdicts`() {
        let gib: Int64 = 1_073_741_824
        let arch = ModelArchitecture(
            name: "qwen3", blockCount: 32, hiddenSize: 4096,
            headCount: 32, kvHeadCount: 8, headDim: 128, contextLength: 131072
        )
        let air8 = MacHardwareProfile(
            id: "air8", name: "M2 Air · 8 GiB", chipLabel: "M2",
            totalMemoryBytes: 8 * gib, gpuBudgetBytes: 5 * gib, memoryBandwidthGBs: 100, gpuCores: 8
        )
        let max128 = MacHardwareProfile(
            id: "max128", name: "M4 Max · 128 GiB", chipLabel: "M4 Max",
            totalMemoryBytes: 128 * gib, gpuBudgetBytes: 96 * gib, memoryBandwidthGBs: 546, gpuCores: 40
        )

        // Exact KV math: 2 * 32 * 8 * 128 * 32768 * 2 = 4.00 GiB
        let params32k = MemoryFloorplanParameters(contextLength: 32768, kvPrecision: .fp16, batchSize: 1, hardwareID: "max128")
        let resMax = MemoryFloorplanEngine.compute(architecture: arch, weightBytes: Int(18 * gib), parameters: params32k, hardware: max128)
        #expect(resMax.kvCacheBytes == 4 * gib)
        #expect(resMax.fitStatus == .comfortable)
        #expect(resMax.estimatedDecodeTokensPerSec > 10.0)

        let resAir = MemoryFloorplanEngine.compute(architecture: arch, weightBytes: Int(18 * gib), parameters: params32k, hardware: air8)
        #expect(resAir.fitStatus == .exceedsMemory)

        // Q4_0 KV cache is ~3.5x smaller than FP16
        let paramsQ4 = MemoryFloorplanParameters(contextLength: 32768, kvPrecision: .q4_0, batchSize: 1, hardwareID: "max128")
        let resQ4 = MemoryFloorplanEngine.compute(architecture: arch, weightBytes: Int(18 * gib), parameters: paramsQ4, hardware: max128)
        #expect(resQ4.kvCacheBytes < resMax.kvCacheBytes / 3)

        // MoE active experts accelerate decode tok/s vs dense of same total weight size
        let moeArch = ModelArchitecture(
            name: "mixtral", blockCount: 32, hiddenSize: 4096,
            headCount: 32, kvHeadCount: 8, headDim: 128, expertCount: 8, activeExperts: 2
        )
        let resMoE = MemoryFloorplanEngine.compute(architecture: moeArch, weightBytes: Int(18 * gib), parameters: params32k, hardware: max128)
        #expect(resMoE.estimatedDecodeTokensPerSec > resMax.estimatedDecodeTokensPerSec * 1.5)
    }

    @Test func `Corrupt, empty, and truncated files fail gracefully with typed errors`() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("marrow-err-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let empty = dir.appendingPathComponent("empty.gguf")
        try Data().write(to: empty)
        #expect(throws: MarrowError.emptyFile(path: empty.path)) {
            _ = try ModelLoader.load(url: empty)
        }

        let badMagic = dir.appendingPathComponent("bad.gguf")
        try Data("NOPE12345678901234567890".utf8).write(to: badMagic)
        #expect(throws: MarrowError.self) {
            _ = try GGUFParser.parse(url: badMagic)
        }

        let trunc = dir.appendingPathComponent("trunc.gguf")
        try Data("GGUF\u{03}\u{00}\u{00}\u{00}".utf8).write(to: trunc)
        #expect(throws: MarrowError.self) {
            _ = try GGUFParser.parse(url: trunc)
        }

        let badST = dir.appendingPathComponent("bad.safetensors")
        try Data([0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x7B]).write(to: badST)
        #expect(throws: MarrowError.self) {
            _ = try SafeTensorsParser.parse(url: badST)
        }
    }

    @Test func `Report exporter produces valid JSON and Markdown`() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("marrow-exp-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }

        let set = try SpecimenGenerator.ensureSpecimens(in: dir)
        let q4 = try ModelLoader.load(url: set.qwenQ4URL, isSpecimen: true)
        let t = try #require(q4.tensorsByName["blk.4.ffn_down.weight"])
        let m = try TensorDequantizer.dequantize(tensor: t, in: q4)
        let s = WeightAnalytics.analyze(matrix: m)
        let fp = MemoryFloorplanEngine.compute(
            architecture: q4.architecture, weightBytes: q4.totalWeightBytes,
            parameters: MemoryFloorplanParameters(), hardware: MacHardwareProfile.detectHostMac()
        )

        let md = ReportExporter.markdown(model: q4, selectedTensor: t, stats: s, floorplan: fp)
        #expect(md.contains("# Marrow Inspection Report"))
        #expect(md.contains("blk.4.ffn_down.weight"))

        let jsonData = try ReportExporter.json(model: q4, selectedTensor: t, stats: s, floorplan: fp)
        let obj = try JSONSerialization.jsonObject(with: jsonData) as? [String: Any]
        #expect(obj?["format"] as? String == "GGUF")
    }

    @Test func `1000-tensor GGUF parses under 50 ms`() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("marrow-1k-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let url = dir.appendingPathComponent("huge_1k.gguf")
        var data = Data()
        func put<T: FixedWidthInteger>(_ v: T) {
            var le = v.littleEndian
            withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
        }
        func putStr(_ s: String) {
            let b = Array(s.utf8)
            put(UInt64(b.count))
            data.append(contentsOf: b)
        }
        data.append(contentsOf: "GGUF".utf8)
        put(UInt32(3))
        put(UInt64(1000))
        put(UInt64(1))
        putStr("general.architecture"); put(UInt32(8)); putStr("llama")
        for i in 0..<1000 {
            putStr("blk.\(i / 10).tensor_\(i % 10).weight")
            put(UInt32(2))
            put(UInt64(8))
            put(UInt64(8))
            put(UInt32(1)) // F16
            put(UInt64(i * 128))
        }
        let pad = (32 - (data.count % 32)) % 32
        if pad > 0 { data.append(Data(repeating: 0, count: pad)) }
        data.append(Data(repeating: 0, count: 1000 * 128))
        try data.write(to: url)

        let doc = try GGUFParser.parse(url: url)
        #expect(doc.tensors.count == 1000)
        #expect(doc.layers.count == 100)
        #expect(doc.parseDurationMs < 50.0)
    }

    @Test func `Multi-shard SafeTensors index loading and missing shard error`() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("marrow-shards-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        func writeShard(name: String, tensorKey: String) throws {
            let header = try JSONSerialization.data(withJSONObject: [
                tensorKey: ["dtype": "F16", "shape": [4, 4], "data_offsets": [0, 32]]
            ])
            var f = Data()
            var hLen = UInt64(header.count).littleEndian
            withUnsafeBytes(of: &hLen) { f.append(contentsOf: $0) }
            f.append(header)
            f.append(Data(repeating: 0, count: 32))
            try f.write(to: dir.appendingPathComponent(name))
        }

        try writeShard(name: "model-00001-of-00002.safetensors", tensorKey: "model.layers.0.attn_q.weight")
        try writeShard(name: "model-00002-of-00002.safetensors", tensorKey: "model.layers.1.attn_q.weight")
        let indexObj: [String: Any] = [
            "weight_map": [
                "model.layers.0.attn_q.weight": "model-00001-of-00002.safetensors",
                "model.layers.1.attn_q.weight": "model-00002-of-00002.safetensors"
            ]
        ]
        try JSONSerialization.data(withJSONObject: indexObj).write(to: dir.appendingPathComponent("model.safetensors.index.json"))

        let doc = try SafeTensorsParser.parse(url: dir)
        #expect(doc.tensors.count == 2)
        #expect(doc.mappedFiles.count == 2)

        // Delete shard 2 -> must throw typed missingCompanionFile
        try FileManager.default.removeItem(at: dir.appendingPathComponent("model-00002-of-00002.safetensors"))
        #expect(throws: MarrowError.missingCompanionFile("model-00002-of-00002.safetensors")) {
            _ = try SafeTensorsParser.parse(url: dir)
        }
    }

    @Test func `Q6_K and Q4_K block dequantizers produce finite accurate values`() {
        // Q6_K: 210 bytes (ql=128, qh=64, scales=16, d=2 f16)
        var q6 = Data(repeating: 0, count: 210)
        // Set all scales = 1, d = 0.25, ql = 0x00, qh = 0x00 -> q = 0 - 32 = -32 -> value = -8.0
        for i in 192..<208 { q6[i] = 1 }
        var dBits = Float16(0.25).bitPattern.littleEndian
        withUnsafeBytes(of: &dBits) { bytes in
            q6[208] = bytes[0]; q6[209] = bytes[1]
        }
        var outQ6 = [Float](repeating: 0, count: 256)
        q6.withUnsafeBytes { raw in
            TensorDequantizer.decodeSingleBlock(dtype: .q6_K, raw: raw, blockOffset: 0, into: &outQ6)
        }
        #expect(outQ6.allSatisfy { $0.isFinite })
        #expect(abs(outQ6[0] + 8.0) < 1e-4)
        #expect(abs(outQ6[255] + 8.0) < 1e-4)

        // Q4_K: 144 bytes (d=1.0, dmin=0.0, scales[0]=2, qs[0]=0x53 -> lo=3 -> 6.0, hi=5*sc1)
        var q4k = Data(repeating: 0, count: 144)
        var oneBits = Float16(1.0).bitPattern.littleEndian
        withUnsafeBytes(of: &oneBits) { bytes in
            q4k[0] = bytes[0]; q4k[1] = bytes[1]
        }
        q4k[4] = 2 // sub-block 0 scale = 2
        q4k[5] = 3 // sub-block 1 scale = 3
        q4k[16] = 0x53 // lo=3, hi=5
        var outQ4K = [Float](repeating: 0, count: 256)
        q4k.withUnsafeBytes { raw in
            TensorDequantizer.decodeSingleBlock(dtype: .q4_K, raw: raw, blockOffset: 0, into: &outQ4K)
        }
        #expect(outQ4K.allSatisfy { $0.isFinite })
        #expect(abs(outQ4K[0] - 6.0) < 1e-4)
        #expect(abs(outQ4K[32] - 15.0) < 1e-4)
    }

    @Test func `Sliding window caps KV cache growth`() {
        let gib: Int64 = 1_073_741_824
        let arch = ModelArchitecture(
            name: "mistral", blockCount: 32, hiddenSize: 4096,
            headCount: 32, kvHeadCount: 8, headDim: 128, contextLength: 131072, slidingWindow: 4096
        )
        let params = MemoryFloorplanParameters(contextLength: 65536, kvPrecision: .fp16, batchSize: 1, hardwareID: "max")
        let hw = MacHardwareProfile(id: "max", name: "M4 Max", chipLabel: "M4 Max", totalMemoryBytes: 128 * gib, gpuBudgetBytes: 96 * gib, memoryBandwidthGBs: 546, gpuCores: 40)
        let res = MemoryFloorplanEngine.compute(architecture: arch, weightBytes: Int(10 * gib), parameters: params, hardware: hw)
        #expect(res.usedSlidingWindow == true)
        #expect(res.effectiveContextLength == 4096)
        #expect(res.kvCacheBytes == 512 * 1024 * 1024)
    }
}
