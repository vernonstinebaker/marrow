import Foundation

/// Exports clean Markdown & JSON inspection reports from MarrowCore models.
public enum ReportExporter {
    public static func markdown(
        model: ModelDocument,
        selectedTensor: TensorDescriptor?,
        stats: WeightStatistics?,
        floorplan: MemoryFloorplanResult?
    ) -> String {
        var lines: [String] = [
            "# Marrow Inspection Report — \(model.displayName)",
            "",
            "- **Format:** \(model.format.rawValue)",
            "- **Architecture:** `\(model.architecture.name)` (\(model.architecture.blockCount) layers, \(model.architecture.attentionDescription))",
            "- **Parameters:** \(ByteFormat.parameters(model.totalParameters))",
            "- **Weight Bytes:** \(ByteFormat.string(model.totalWeightBytes)) (\(String(format: "%.2f", model.averageBitsPerWeight)) bpw avg)",
            "- **Tensors:** \(model.tensors.count)",
            "- **Parse Time:** \(String(format: "%.2f", model.parseDurationMs)) ms (zero-copy mmap)",
            ""
        ]
        if !model.quantRecipe.isEmpty {
            lines.append("## Quantization Recipe")
            lines.append("| Type | Tensors | Bytes | Share |")
            lines.append("|---|---:|---:|---:|")
            for row in model.quantRecipe {
                lines.append("| `\(row.dtype.rawValue)` | \(row.tensorCount) | \(ByteFormat.string(row.totalBytes)) | \(String(format: "%.1f%%", row.fractionOfBytes * 100)) |")
            }
            lines.append("")
        }
        if let t = selectedTensor, let s = stats {
            lines.append("## Selected Tensor: `\(t.name)`")
            lines.append("- **Shape:** `\(t.shapeDescription)` · **DType:** `\(t.rawDTypeName)`")
            lines.append("- **Range:** \(String(format: "%.4f", s.min)) → \(String(format: "%.4f", s.max))")
            lines.append("- **RMS:** \(String(format: "%.4f", s.rms)) · **Std Dev:** \(String(format: "%.4f", s.stdDev))")
            lines.append("- **Sparsity:** \(String(format: "%.2f%%", s.sparsityPercent))")
            lines.append("- **Outlier Channels:** \(s.outlierChannelCount) (rows: \(s.outlierRowIndices.count), cols: \(s.outlierColIndices.count))")
            lines.append("")
        }
        if let fp = floorplan {
            lines.append("## Unified Memory Floorplan (\(fp.hardware.name))")
            lines.append("- **Context:** \(fp.effectiveContextLength) tokens · **Fit:** \(fp.fitStatus.rawValue)")
            lines.append("- **Weights:** \(ByteFormat.string(fp.weightsBytes))")
            lines.append("- **KV Cache:** \(ByteFormat.string(fp.kvCacheBytes))")
            lines.append("- **Activations / Scratch:** \(ByteFormat.string(fp.activationsBytes))")
            lines.append("- **macOS Headroom:** \(ByteFormat.string(fp.osHeadroomBytes))")
            lines.append("- **Est. Decode:** \(String(format: "%.1f", fp.estimatedDecodeTokensPerSec)) tok/s")
            lines.append("")
        }
        return lines.joined(separator: "\n")
    }

    public static func json(
        model: ModelDocument,
        selectedTensor: TensorDescriptor?,
        stats: WeightStatistics?,
        floorplan: MemoryFloorplanResult?
    ) throws -> Data {
        var dict: [String: Any] = [
            "name": model.displayName,
            "format": model.format.rawValue,
            "architecture": model.architecture.name,
            "layers": model.architecture.blockCount,
            "attention": model.architecture.attentionDescription,
            "parameters": model.totalParameters,
            "weightBytes": model.totalWeightBytes,
            "avgBitsPerWeight": model.averageBitsPerWeight,
            "parseDurationMs": model.parseDurationMs,
            "quantRecipe": model.quantRecipe.map { [
                "dtype": $0.dtype.rawValue,
                "tensors": $0.tensorCount,
                "bytes": $0.totalBytes,
                "share": $0.fractionOfBytes
            ] }
        ]
        if let t = selectedTensor, let s = stats {
            dict["selectedTensor"] = [
                "name": t.name,
                "shape": t.logicalShape,
                "dtype": t.rawDTypeName,
                "min": s.min,
                "max": s.max,
                "rms": s.rms,
                "stdDev": s.stdDev,
                "sparsityPercent": s.sparsityPercent,
                "outlierRows": s.outlierRowIndices,
                "outlierCols": s.outlierColIndices
            ]
        }
        if let fp = floorplan {
            dict["floorplan"] = [
                "hardware": fp.hardware.name,
                "fitStatus": fp.fitStatus.rawValue,
                "weightsBytes": fp.weightsBytes,
                "kvCacheBytes": fp.kvCacheBytes,
                "activationsBytes": fp.activationsBytes,
                "osHeadroomBytes": fp.osHeadroomBytes,
                "estimatedDecodeTokPerSec": fp.estimatedDecodeTokensPerSec
            ]
        }
        return try JSONSerialization.data(withJSONObject: dict, options: [.prettyPrinted, .sortedKeys])
    }
}
