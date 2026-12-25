import Foundation
import Darwin

/// Typed errors surfaced by MarrowCore with clear, actionable descriptions.
public enum MarrowError: Error, LocalizedError, Equatable, Sendable {
    case fileOpenFailed(path: String, errno: Int32)
    case emptyFile(path: String)
    case mmapFailed(path: String, errno: Int32)
    case invalidMagic(expected: String, found: String, offset: Int)
    case unsupportedVersion(UInt32)
    case truncatedData(context: String, offset: Int, needed: Int, available: Int)
    case invalidJSON(context: String)
    case invalidMetadataValue(typeID: UInt32, offset: Int)
    case unsupportedFormat(String)
    case shapeOverflow(dims: [Int])
    case missingCompanionFile(String)
    case shapeMismatch(lhs: [Int], rhs: [Int])
    case dequantizationUnsupported(dtype: String)

    public var errorDescription: String? {
        switch self {
        case .fileOpenFailed(let path, let code):
            return "Could not open “\(URL(fileURLWithPath: path).lastPathComponent)”: \(String(cString: strerror(code)))."
        case .emptyFile(let path):
            return "“\(URL(fileURLWithPath: path).lastPathComponent)” is empty (0 bytes)."
        case .mmapFailed(let path, let code):
            return "Memory mapping failed for “\(URL(fileURLWithPath: path).lastPathComponent)”: \(String(cString: strerror(code)))."
        case .invalidMagic(let expected, let found, let offset):
            return "Invalid header at byte \(offset): expected “\(expected)”, found “\(found)”."
        case .unsupportedVersion(let version):
            return "Unsupported GGUF format version \(version). Marrow supports versions 2 and 3."
        case .truncatedData(let context, let offset, let needed, let available):
            return "Truncated file while reading \(context) at byte \(offset): needed \(needed) bytes, only \(available) remaining."
        case .invalidJSON(let context):
            return "Malformed JSON metadata in \(context)."
        case .invalidMetadataValue(let typeID, let offset):
            return "Unknown GGUF metadata value type \(typeID) at byte \(offset)."
        case .unsupportedFormat(let desc):
            return "Unsupported model format: \(desc)."
        case .shapeOverflow(let dims):
            return "Tensor dimensions overflow 64-bit bounds: \(dims)."
        case .missingCompanionFile(let name):
            return "Required shard or metadata file is missing: \(name)."
        case .shapeMismatch(let lhs, let rhs):
            return "Cannot diff tensors with different shapes: \(lhs) vs \(rhs)."
        case .dequantizationUnsupported(let dtype):
            return "Direct weight dequantization is not yet implemented for \(dtype)."
        }
    }
}

/// Safe, read-only POSIX `mmap` wrapper for zero-copy inspection of multi-gigabyte model files.
public final class BinaryMappedFile: @unchecked Sendable {
    public let url: URL
    public let byteCount: Int
    private let baseAddress: UnsafeMutableRawPointer
    private let fd: Int32

    public init(url: URL) throws {
        self.url = url
        let fd = Darwin.open(url.path, O_RDONLY)
        guard fd >= 0 else {
            throw MarrowError.fileOpenFailed(path: url.path, errno: errno)
        }
        var st = stat()
        guard fstat(fd, &st) == 0 else {
            let err = errno
            Darwin.close(fd)
            throw MarrowError.fileOpenFailed(path: url.path, errno: err)
        }
        let size = Int(st.st_size)
        guard size > 0 else {
            Darwin.close(fd)
            throw MarrowError.emptyFile(path: url.path)
        }
        guard let mapped = mmap(nil, size, PROT_READ, MAP_PRIVATE, fd, 0), mapped != MAP_FAILED else {
            let err = errno
            Darwin.close(fd)
            throw MarrowError.mmapFailed(path: url.path, errno: err)
        }
        self.fd = fd
        self.byteCount = size
        self.baseAddress = mapped
    }

    deinit {
        munmap(baseAddress, byteCount)
        Darwin.close(fd)
    }

    public var rawBuffer: UnsafeRawBufferPointer {
        UnsafeRawBufferPointer(start: baseAddress, count: byteCount)
    }

    public func ensureAvailable(offset: Int, count: Int, context: String) throws {
        guard offset >= 0, count >= 0, offset <= byteCount, count <= byteCount - offset else {
            throw MarrowError.truncatedData(
                context: context,
                offset: max(0, offset),
                needed: max(0, count),
                available: max(0, byteCount - max(0, offset))
            )
        }
    }

    public func read<T: FixedWidthInteger>(_ type: T.Type, at offset: Int, context: String) throws -> T {
        let size = MemoryLayout<T>.size
        try ensureAvailable(offset: offset, count: size, context: context)
        return rawBuffer.loadUnaligned(fromByteOffset: offset, as: T.self).littleEndian
    }

    public func readFloat32(at offset: Int, context: String) throws -> Float {
        let bits = try read(UInt32.self, at: offset, context: context)
        return Float(bitPattern: bits)
    }

    public func readFloat64(at offset: Int, context: String) throws -> Double {
        let bits = try read(UInt64.self, at: offset, context: context)
        return Double(bitPattern: bits)
    }

    public func readASCII(at offset: Int, count: Int, context: String) throws -> String {
        try ensureAvailable(offset: offset, count: count, context: context)
        let bytes = rawBuffer[offset..<(offset + count)]
        return String(bytes: bytes, encoding: .ascii) ?? bytes.map { String(format: "%02x", $0) }.joined()
    }

    public func readUTF8(at offset: Int, count: Int, context: String) throws -> String {
        try ensureAvailable(offset: offset, count: count, context: context)
        guard count > 0 else { return "" }
        let bytes = rawBuffer[offset..<(offset + count)]
        return String(decoding: bytes, as: UTF8.self)
    }

    public func dataSlice(offset: Int, count: Int, context: String) throws -> UnsafeRawBufferPointer {
        try ensureAvailable(offset: offset, count: count, context: context)
        return UnsafeRawBufferPointer(start: baseAddress.advanced(by: offset), count: count)
    }

    public func copyData(offset: Int, count: Int, context: String) throws -> Data {
        let slice = try dataSlice(offset: offset, count: count, context: context)
        return Data(slice)
    }
}
