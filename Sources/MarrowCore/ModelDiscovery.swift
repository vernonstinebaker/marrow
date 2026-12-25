import Foundation

/// A discovered local model entry in standard Mac caches or Marrow's bundled specimens.
public struct DiscoveredModel: Identifiable, Sendable, Equatable {
    public let id: URL
    public let url: URL
    public let name: String
    public let source: Source
    public let sizeBytes: Int64
    public let formatHint: ModelFormat

    public init(id: URL, url: URL, name: String, source: Source, sizeBytes: Int64, formatHint: ModelFormat) {
        self.id = id
        self.url = url
        self.name = name
        self.source = source
        self.sizeBytes = sizeBytes
        self.formatHint = formatHint
    }

    public enum Source: String, Sendable, Equatable {
        case specimen = "Specimen"
        case huggingFace = "Hugging Face"
        case lmStudio = "LM Studio"
        case ollama = "Ollama"
        case userOpened = "Opened"
    }
}

/// Strictly read-only discovery of local model caches on macOS.
public enum ModelDiscovery {
    public static func scanStandardCaches(homeDirectory: URL = FileManager.default.homeDirectoryForCurrentUser, limit: Int = 24) -> [DiscoveredModel] {
        var results: [DiscoveredModel] = []
        let fm = FileManager.default

        // 1. LM Studio (~/.lmstudio/models)
        let lmDir = homeDirectory.appendingPathComponent(".lmstudio/models")
        if fm.fileExists(atPath: lmDir.path),
           let enumerator = fm.enumerator(at: lmDir, includingPropertiesForKeys: [.fileSizeKey, .isRegularFileKey], options: [.skipsHiddenFiles]) {
            for case let fileURL as URL in enumerator {
                guard results.count < limit else { break }
                if fileURL.pathExtension.lowercased() == "gguf",
                   let vals = try? fileURL.resourceValues(forKeys: [.fileSizeKey, .isRegularFileKey]),
                   vals.isRegularFile == true {
                    results.append(DiscoveredModel(
                        id: fileURL,
                        url: fileURL,
                        name: fileURL.deletingPathExtension().lastPathComponent,
                        source: .lmStudio,
                        sizeBytes: Int64(vals.fileSize ?? 0),
                        formatHint: .gguf
                    ))
                }
            }
        }

        // 2. Hugging Face Hub (~/.cache/huggingface/hub/models--*/snapshots/*)
        let hfDir = homeDirectory.appendingPathComponent(".cache/huggingface/hub")
        if let repos = try? fm.contentsOfDirectory(at: hfDir, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles]) {
            for repo in repos.sorted(by: { $0.lastPathComponent < $1.lastPathComponent }) {
                guard results.count < limit, repo.lastPathComponent.hasPrefix("models--") else { continue }
                let snapshots = repo.appendingPathComponent("snapshots")
                guard let revs = try? fm.contentsOfDirectory(at: snapshots, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles]),
                      let latest = revs.first else { continue }
                let files = (try? fm.contentsOfDirectory(at: latest, includingPropertiesForKeys: [.fileSizeKey], options: [.skipsHiddenFiles])) ?? []
                let safetensors = files.filter { $0.pathExtension.lowercased() == "safetensors" }
                if !safetensors.isEmpty {
                    let bytes = safetensors.reduce(Int64(0)) { sum, u in
                        sum + Int64((try? u.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0)
                    }
                    let niceName = repo.lastPathComponent.replacingOccurrences(of: "models--", with: "").replacingOccurrences(of: "--", with: "/")
                    results.append(DiscoveredModel(
                        id: latest,
                        url: latest,
                        name: niceName,
                        source: .huggingFace,
                        sizeBytes: bytes,
                        formatHint: files.contains(where: { $0.lastPathComponent == "config.json" }) ? .mlx : .safetensors
                    ))
                }
            }
        }

        // 3. Ollama blobs (~/.ollama/models/blobs/sha256-*) — magic-sniff GGUF header only
        let ollamaBlobs = homeDirectory.appendingPathComponent(".ollama/models/blobs")
        if let blobs = try? fm.contentsOfDirectory(at: ollamaBlobs, includingPropertiesForKeys: [.fileSizeKey], options: [.skipsHiddenFiles]) {
            for blob in blobs {
                guard results.count < limit else { break }
                let sz = Int64((try? blob.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0)
                guard sz > 1_048_576, isGGUFMagic(url: blob) else { continue }
                let shortHash = blob.lastPathComponent.replacingOccurrences(of: "sha256-", with: "").prefix(10)
                results.append(DiscoveredModel(
                    id: blob,
                    url: blob,
                    name: "ollama-\(shortHash)",
                    source: .ollama,
                    sizeBytes: sz,
                    formatHint: .gguf
                ))
            }
        }

        return results
    }

    private static func isGGUFMagic(url: URL) -> Bool {
        guard let handle = try? FileHandle(forReadingFrom: url) else { return false }
        defer { try? handle.close() }
        guard let header = try? handle.read(upToCount: 4), header.count == 4 else { return false }
        return header == Data("GGUF".utf8)
    }
}
