import Foundation
import Accelerate

/// Statistical summary of a decoded weight matrix.
public struct WeightStatistics: Sendable, Equatable {
    public let min: Float
    public let max: Float
    public let mean: Float
    public let stdDev: Float
    public let rms: Float
    public let kurtosis: Float
    public let maxAbs: Float
    public let sparsityPercent: Float
    public let outlierThreshold6Sigma: Float
    public let outlierRowIndices: [Int]
    public let outlierColIndices: [Int]
    public let rowMaxAbs: [Float]
    public let colMaxAbs: [Float]
    public let histogramCounts: [Int]
    public let histogramMin: Float
    public let histogramMax: Float

    public var outlierChannelCount: Int { outlierRowIndices.count + outlierColIndices.count }
}

/// Side-by-side quantization error analysis comparing two matching tensors.
public struct TensorDiffResult: Sendable, Equatable {
    public let rows: Int
    public let cols: Int
    public let absErrorValues: [Float]
    public let maxAbsError: Float
    public let mse: Float
    public let rmse: Float
    public let sqnrDB: Float
    public let cosineSimilarity: Float
    public let statsA: WeightStatistics
    public let statsB: WeightStatistics
}

public enum WeightAnalytics {
    public static func analyze(matrix: WeightMatrix, bins: Int = 56) -> WeightStatistics {
        let vals = matrix.values
        let n = vals.count
        guard n > 0 else {
            return WeightStatistics(
                min: 0, max: 0, mean: 0, stdDev: 0, rms: 0, kurtosis: 0, maxAbs: 0,
                sparsityPercent: 0, outlierThreshold6Sigma: 0, outlierRowIndices: [], outlierColIndices: [],
                rowMaxAbs: [], colMaxAbs: [], histogramCounts: Array(repeating: 0, count: bins),
                histogramMin: -1, histogramMax: 1
            )
        }

        // Vectorized basic stats via Accelerate vDSP
        var minVal: Float = 0
        var maxVal: Float = 0
        var meanVal: Float = 0
        var rmsVal: Float = 0
        vDSP_minv(vals, 1, &minVal, vDSP_Length(n))
        vDSP_maxv(vals, 1, &maxVal, vDSP_Length(n))
        vDSP_meanv(vals, 1, &meanVal, vDSP_Length(n))
        vDSP_rmsqv(vals, 1, &rmsVal, vDSP_Length(n))

        var varianceSum: Double = 0
        var fourthSum: Double = 0
        var zeroCount = 0
        let m = Double(meanVal)
        for v in vals {
            let fv = v.isFinite ? v : 0
            if abs(fv) < 1e-4 { zeroCount += 1 }
            let d = Double(fv) - m
            let d2 = d * d
            varianceSum += d2
            fourthSum += d2 * d2
        }
        let variance = varianceSum / Double(n)
        let stdDev = Float(sqrt(max(0, variance)))
        let kurtosis = variance > 1e-12 ? Float((fourthSum / Double(n)) / (variance * variance)) : 0
        let maxAbs = Swift.max(abs(minVal), abs(maxVal))
        let sparsity = Float(zeroCount) / Float(n) * 100.0

        // Row & column peak absolute magnitudes for the Outlier Channel Seismograph
        var rowMax = [Float](repeating: 0, count: matrix.rows)
        var colMax = [Float](repeating: 0, count: matrix.cols)
        for r in 0..<matrix.rows {
            let base = r * matrix.cols
            var rm: Float = 0
            for c in 0..<matrix.cols {
                let a = abs(vals[base + c].isFinite ? vals[base + c] : 0)
                if a > rm { rm = a }
                if a > colMax[c] { colMax[c] = a }
            }
            rowMax[r] = rm
        }

        // Robust median-based MAD scale for row/col channel spikes (avoids outliers masking themselves)
        let rowMedian = median(of: rowMax)
        let colMedian = median(of: colMax)
        let rowSpikeThresh = Swift.max(rowMedian * 2.2, stdDev * 4.5, 1e-5)
        let colSpikeThresh = Swift.max(colMedian * 2.2, stdDev * 4.5, 1e-5)

        let outRows = rowMax.enumerated().compactMap { $0.element > rowSpikeThresh ? $0.offset : nil }
        let outCols = colMax.enumerated().compactMap { $0.element > colSpikeThresh ? $0.offset : nil }

        // Histogram clamped gently to finite range
        let hMin = minVal.isFinite ? minVal : -1
        let hMax = (maxVal.isFinite && maxVal > hMin) ? maxVal : hMin + 1e-4
        let span = max(1e-6, hMax - hMin)
        var counts = [Int](repeating: 0, count: bins)
        for v in vals {
            let fv = v.isFinite ? v : 0
            let norm = (fv - hMin) / span
            let idx = Swift.max(0, Swift.min(bins - 1, Int(norm * Float(bins))))
            counts[idx] += 1
        }

        return WeightStatistics(
            min: minVal.isFinite ? minVal : 0,
            max: maxVal.isFinite ? maxVal : 0,
            mean: meanVal.isFinite ? meanVal : 0,
            stdDev: stdDev,
            rms: rmsVal.isFinite ? rmsVal : 0,
            kurtosis: kurtosis.isFinite ? kurtosis : 0,
            maxAbs: maxAbs.isFinite ? maxAbs : 0,
            sparsityPercent: sparsity,
            outlierThreshold6Sigma: Swift.max(stdDev * 6.0, rowSpikeThresh),
            outlierRowIndices: outRows,
            outlierColIndices: outCols,
            rowMaxAbs: rowMax,
            colMaxAbs: colMax,
            histogramCounts: counts,
            histogramMin: hMin,
            histogramMax: hMax
        )
    }

    public static func diff(a: WeightMatrix, b: WeightMatrix) throws -> TensorDiffResult {
        guard a.rows == b.rows, a.cols == b.cols else {
            throw MarrowError.shapeMismatch(lhs: [a.rows, a.cols], rhs: [b.rows, b.cols])
        }
        let n = a.values.count
        var absErr = [Float](repeating: 0, count: n)
        var sumErrSq: Double = 0
        var sumSigSq: Double = 0
        var dot: Double = 0
        var normASq: Double = 0
        var normBSq: Double = 0
        var maxErr: Float = 0

        for i in 0..<n {
            let va = a.values[i].isFinite ? a.values[i] : 0
            let vb = b.values[i].isFinite ? b.values[i] : 0
            let e = abs(va - vb)
            absErr[i] = e
            if e > maxErr { maxErr = e }
            let da = Double(va)
            let db = Double(vb)
            let de = da - db
            sumErrSq += de * de
            sumSigSq += db * db
            dot += da * db
            normASq += da * da
            normBSq += db * db
        }

        let mse = Float(sumErrSq / Double(max(1, n)))
        let rmse = sqrt(mse)
        let sqnr: Float
        if sumErrSq < 1e-18 {
            sqnr = 99.9
        } else if sumSigSq < 1e-18 {
            sqnr = 0
        } else {
            sqnr = Float(10.0 * log10(sumSigSq / sumErrSq))
        }
        let denom = sqrt(normASq * normBSq)
        let cosine = denom > 1e-12 ? Float(dot / denom) : 0

        return TensorDiffResult(
            rows: a.rows,
            cols: a.cols,
            absErrorValues: absErr,
            maxAbsError: maxErr,
            mse: mse,
            rmse: rmse,
            sqnrDB: sqnr,
            cosineSimilarity: cosine,
            statsA: analyze(matrix: a),
            statsB: analyze(matrix: b)
        )
    }

    private static func median(of values: [Float]) -> Float {
        guard !values.isEmpty else { return 0 }
        let s = values.sorted()
        let mid = s.count / 2
        if s.count % 2 == 0 {
            return (s[mid - 1] + s[mid]) * 0.5
        }
        return s[mid]
    }
}
