import Foundation

/// Decoded 2D float matrix ready for Metal upload and statistical inspection.
public struct WeightMatrix: Sendable {
    public let rows: Int
    public let cols: Int
    public let sourceRows: Int
    public let sourceCols: Int
    public let values: [Float]          // Row-major length == rows * cols
    public let rowStride: Int
    public let colStride: Int
    public let dtype: TensorDType

    public init(
        rows: Int,
        cols: Int,
        sourceRows: Int,
        sourceCols: Int,
        values: [Float],
        rowStride: Int = 1,
        colStride: Int = 1,
        dtype: TensorDType
    ) {
        self.rows = rows
        self.cols = cols
        self.sourceRows = sourceRows
        self.sourceCols = sourceCols
        self.values = values
        self.rowStride = rowStride
        self.colStride = colStride
        self.dtype = dtype
    }

    public func value(row: Int, col: Int) -> Float {
        guard row >= 0, row < rows, col >= 0, col < cols else { return 0 }
        return values[row * cols + col]
    }
}

/// Real zero-copy dequantization directly from POSIX `mmap` pages.
public enum TensorDequantizer {
    /// Dequantize a tensor slice (automatically strided to at most `maxDimension` × `maxDimension`).
    public static func dequantize(
        tensor: TensorDescriptor,
        in model: ModelDocument,
        maxDimension: Int = 256
    ) throws -> WeightMatrix {
        guard let mapped = model.mappedFiles[tensor.shardURL] else {
            throw MarrowError.fileOpenFailed(path: tensor.shardURL.path, errno: ENOENT)
        }
        let shape = tensor.logicalShape
        let sourceRows: Int
        let sourceCols: Int
        if shape.count >= 2 {
            sourceRows = max(1, shape.dropLast().reduce(1, *))
            sourceCols = max(1, shape[shape.count - 1])
        } else if shape.count == 1 {
            // Fold 1D vectors (e.g. norms, biases) into a readable strip
            let total = shape[0]
            let width = min(total, max(1, Int(ceil(sqrt(Double(total))))))
            sourceCols = width
            sourceRows = max(1, (total + width - 1) / width)
        } else {
            sourceRows = 1
            sourceCols = 1
        }

        // For exact full-tensor decoding on reasonable sizes we keep stride = 1.
        let totalElems = sourceRows * sourceCols
        let rowStride = max(1, Int(ceil(Double(sourceRows) / Double(maxDimension))))
        let colStride = max(1, Int(ceil(Double(sourceCols) / Double(maxDimension))))
        let outRows = max(1, (sourceRows + rowStride - 1) / rowStride)
        let outCols = max(1, (sourceCols + colStride - 1) / colStride)

        var outValues = [Float](repeating: 0, count: outRows * outCols)

        // Direct MLX affine quantized handling
        if tensor.dtype == .mlxQ4 || tensor.dtype == .mlxQ8 {
            try dequantizeMLX(
                tensor: tensor,
                model: model,
                mapped: mapped,
                sourceRows: sourceRows,
                sourceCols: sourceCols,
                rowStride: rowStride,
                colStride: colStride,
                outRows: outRows,
                outCols: outCols,
                into: &outValues
            )
            return WeightMatrix(
                rows: outRows, cols: outCols,
                sourceRows: sourceRows, sourceCols: sourceCols,
                values: outValues, rowStride: rowStride, colStride: colStride, dtype: tensor.dtype
            )
        }

        guard let info = tensor.dtype.blockInfo, tensor.dtype.isDequantizable else {
            throw MarrowError.dequantizationUnsupported(dtype: tensor.rawDTypeName)
        }

        let raw = mapped.rawBuffer
        let totalBlocks = (totalElems + info.blockElements - 1) / info.blockElements
        let neededBytes = totalBlocks * info.blockBytes
        try mapped.ensureAvailable(offset: tensor.byteOffset, count: neededBytes, context: tensor.name)

        // Fast exact path: stride == 1
        if rowStride == 1 && colStride == 1 {
            let fullCount = sourceRows * sourceCols
            var full = [Float](repeating: 0, count: totalBlocks * info.blockElements)
            decodeAllBlocks(dtype: tensor.dtype, raw: raw, baseOffset: tensor.byteOffset, blockCount: totalBlocks, into: &full)
            outValues = Array(full.prefix(fullCount))
            if outValues.count < outRows * outCols {
                outValues.append(contentsOf: repeatElement(0, count: outRows * outCols - outValues.count))
            }
        } else {
            // Decode per-row block segments needed for strided sampling (keeps memory tiny on 40GB models)
            let blocksPerElem = info.blockElements
            var tempBlock = [Float](repeating: 0, count: blocksPerElem)
            var cachedBlockIndex = -1
            for or in 0..<outRows {
                let sr = min(sourceRows - 1, or * rowStride)
                let rowBaseElem = sr * sourceCols
                for oc in 0..<outCols {
                    let sc = min(sourceCols - 1, oc * colStride)
                    let elemIndex = rowBaseElem + sc
                    let blockIndex = elemIndex / blocksPerElem
                    let inBlock = elemIndex % blocksPerElem
                    if blockIndex != cachedBlockIndex {
                        decodeSingleBlock(
                            dtype: tensor.dtype,
                            raw: raw,
                            blockOffset: tensor.byteOffset + blockIndex * info.blockBytes,
                            into: &tempBlock
                        )
                        cachedBlockIndex = blockIndex
                    }
                    outValues[or * outCols + oc] = tempBlock[inBlock]
                }
            }
        }

        return WeightMatrix(
            rows: outRows, cols: outCols,
            sourceRows: sourceRows, sourceCols: sourceCols,
            values: outValues, rowStride: rowStride, colStride: colStride, dtype: tensor.dtype
        )
    }

    private static func decodeAllBlocks(dtype: TensorDType, raw: UnsafeRawBufferPointer, baseOffset: Int, blockCount: Int, into out: inout [Float]) {
        guard let info = dtype.blockInfo else { return }
        var temp = [Float](repeating: 0, count: info.blockElements)
        for b in 0..<blockCount {
            decodeSingleBlock(dtype: dtype, raw: raw, blockOffset: baseOffset + b * info.blockBytes, into: &temp)
            let dstStart = b * info.blockElements
            for i in 0..<info.blockElements {
                out[dstStart + i] = temp[i]
            }
        }
    }

    /// Public helper for unit tests to verify exact block math against known vectors.
    public static func decodeSingleBlock(dtype: TensorDType, raw: UnsafeRawBufferPointer, blockOffset: Int, into out: inout [Float]) {
        switch dtype {
        case .f32:
            let bits = raw.loadUnaligned(fromByteOffset: blockOffset, as: UInt32.self).littleEndian
            out[0] = Float(bitPattern: bits)

        case .f16:
            let bits = raw.loadUnaligned(fromByteOffset: blockOffset, as: UInt16.self).littleEndian
            out[0] = Float(Float16(bitPattern: bits))

        case .bf16:
            let bits = UInt32(raw.loadUnaligned(fromByteOffset: blockOffset, as: UInt16.self).littleEndian) << 16
            out[0] = Float(bitPattern: bits)

        case .q8_0:
            // 2-byte FP16 scale d + 32 int8 values
            let d = readF16(raw, at: blockOffset)
            for i in 0..<32 {
                let q = Int8(bitPattern: raw[blockOffset + 2 + i])
                out[i] = Float(q) * d
            }

        case .q4_0:
            // 2-byte FP16 scale d + 16 packed nibble bytes (lo = 0..15, hi = 16..31)
            let d = readF16(raw, at: blockOffset)
            for i in 0..<16 {
                let byte = raw[blockOffset + 2 + i]
                let lo = Int(byte & 0x0F) - 8
                let hi = Int(byte >> 4) - 8
                out[i] = Float(lo) * d
                out[i + 16] = Float(hi) * d
            }

        case .q4_K:
            // 256 elements: d (f16, 2B), dmin (f16, 2B), scales (12B), qs (128B)
            let d = readF16(raw, at: blockOffset)
            let dmin = readF16(raw, at: blockOffset + 2)
            let scalesBase = blockOffset + 4
            let qsBase = blockOffset + 16
            var y = 0
            var isIdx = 0
            for g in 0..<4 {
                let (sc1, m1) = getScaleMinK4(index: isIdx, raw: raw, base: scalesBase)
                let (sc2, m2) = getScaleMinK4(index: isIdx + 1, raw: raw, base: scalesBase)
                let d1 = d * Float(sc1)
                let dm1 = dmin * Float(m1)
                let d2 = d * Float(sc2)
                let dm2 = dmin * Float(m2)
                let qChunk = qsBase + g * 32
                for l in 0..<32 {
                    let b = raw[qChunk + l]
                    out[y + l] = d1 * Float(b & 0x0F) - dm1
                    out[y + 32 + l] = d2 * Float(b >> 4) - dm2
                }
                y += 64
                isIdx += 2
            }

        case .q6_K:
            // 256 elements: ql (128B), qh (64B), scales (16 int8), d (f16, 2B)
            let qlBase = blockOffset
            let qhBase = blockOffset + 128
            let scBase = blockOffset + 192
            let d = readF16(raw, at: blockOffset + 208)
            for n in stride(from: 0, to: 256, by: 128) {
                let qlOff = qlBase + (n / 2)
                let qhOff = qhBase + (n / 4)
                let scOff = scBase + (n / 16)
                for l in 0..<32 {
                    let isSub = l / 16
                    let ql0 = raw[qlOff + l]
                    let ql1 = raw[qlOff + l + 32]
                    let qh = raw[qhOff + l]
                    let q1 = Int((ql0 & 0x0F) | (((qh >> 0) & 3) << 4)) - 32
                    let q2 = Int((ql1 & 0x0F) | (((qh >> 2) & 3) << 4)) - 32
                    let q3 = Int((ql0 >> 4)   | (((qh >> 4) & 3) << 4)) - 32
                    let q4 = Int((ql1 >> 4)   | (((qh >> 6) & 3) << 4)) - 32
                    let s0 = Float(Int8(bitPattern: raw[scOff + isSub + 0]))
                    let s2 = Float(Int8(bitPattern: raw[scOff + isSub + 2]))
                    let s4 = Float(Int8(bitPattern: raw[scOff + isSub + 4]))
                    let s6 = Float(Int8(bitPattern: raw[scOff + isSub + 6]))
                    out[n + l + 0] = d * s0 * Float(q1)
                    out[n + l + 32] = d * s2 * Float(q2)
                    out[n + l + 64] = d * s4 * Float(q3)
                    out[n + l + 96] = d * s6 * Float(q4)
                }
            }

        default:
            for i in 0..<out.count { out[i] = 0 }
        }
    }

    private static func readF16(_ raw: UnsafeRawBufferPointer, at offset: Int) -> Float {
        let bits = raw.loadUnaligned(fromByteOffset: offset, as: UInt16.self).littleEndian
        let v = Float(Float16(bitPattern: bits))
        return v.isFinite ? v : 0
    }

    /// Standard llama.cpp `get_scale_min_k4` helper for 12-byte packed K-quant scales/mins.
    private static func getScaleMinK4(index j: Int, raw: UnsafeRawBufferPointer, base: Int) -> (UInt8, UInt8) {
        if j < 4 {
            let d = raw[base + j] & 63
            let m = raw[base + j + 4] & 63
            return (d, m)
        } else {
            let d = (raw[base + j + 4] & 0x0F) | ((raw[base + j - 4] >> 6) << 4)
            let m = (raw[base + j + 4] >> 4) | ((raw[base + j] >> 6) << 4)
            return (d, m)
        }
    }

    private static func dequantizeMLX(
        tensor: TensorDescriptor,
        model: ModelDocument,
        mapped: BinaryMappedFile,
        sourceRows: Int,
        sourceCols: Int,
        rowStride: Int,
        colStride: Int,
        outRows: Int,
        outCols: Int,
        into outValues: inout [Float]
    ) throws {
        guard let bits = tensor.mlxBits,
              let groupSize = tensor.mlxGroupSize,
              let scalesName = tensor.scalesTensorName,
              let scalesTensor = model.tensorsByName[scalesName],
              let scalesMapped = model.mappedFiles[scalesTensor.shardURL] else {
            throw MarrowError.dequantizationUnsupported(dtype: tensor.rawDTypeName)
        }
        let biasesTensor = tensor.biasesTensorName.flatMap { model.tensorsByName[$0] }
        let biasesMapped = biasesTensor.flatMap { model.mappedFiles[$0.shardURL] }

        let packFactor = 32 / bits
        let mask: UInt32 = (1 << bits) - 1
        let packedCols = max(1, sourceCols / packFactor)
        let groupsPerRow = max(1, sourceCols / groupSize)
        let rawW = mapped.rawBuffer
        let rawS = scalesMapped.rawBuffer
        let rawB = biasesMapped?.rawBuffer

        let scaleElemBytes = (scalesTensor.dtype == .f32) ? 4 : 2
        let biasElemBytes = (biasesTensor?.dtype == .f32) ? 4 : 2

        func readScalar(_ buf: UnsafeRawBufferPointer, dtype: TensorDType, at off: Int) -> Float {
            guard off >= 0, off + (dtype == .f32 ? 4 : 2) <= buf.count else { return 0 }
            switch dtype {
            case .f32:
                return Float(bitPattern: buf.loadUnaligned(fromByteOffset: off, as: UInt32.self).littleEndian)
            case .bf16:
                let b = UInt32(buf.loadUnaligned(fromByteOffset: off, as: UInt16.self).littleEndian) << 16
                return Float(bitPattern: b)
            default:
                let b = buf.loadUnaligned(fromByteOffset: off, as: UInt16.self).littleEndian
                return Float(Float16(bitPattern: b))
            }
        }

        for or in 0..<outRows {
            let sr = min(sourceRows - 1, or * rowStride)
            for oc in 0..<outCols {
                let sc = min(sourceCols - 1, oc * colStride)
                let wordIdx = sr * packedCols + (sc / packFactor)
                let bitShift = (sc % packFactor) * bits
                let wOff = tensor.byteOffset + wordIdx * 4
                guard wOff + 4 <= rawW.count else { continue }
                let packed = rawW.loadUnaligned(fromByteOffset: wOff, as: UInt32.self).littleEndian
                let q = Float((packed >> bitShift) & mask)

                let gIdx = sr * groupsPerRow + (sc / groupSize)
                let s = readScalar(rawS, dtype: scalesTensor.dtype, at: scalesTensor.byteOffset + gIdx * scaleElemBytes)
                let b: Float
                if let rb = rawB, let bt = biasesTensor {
                    b = readScalar(rb, dtype: bt.dtype, at: bt.byteOffset + gIdx * biasElemBytes)
                } else {
                    b = 0
                }
                outValues[or * outCols + oc] = q * s + b
            }
        }
    }
}
