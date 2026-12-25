import SwiftUI
import AppKit
import MarrowCore

/// Dynamic Precision Metrology design tokens supporting both Dark (Anodized Graphite)
/// and Light (Archival Paper) appearances with WCAG AA contrast.
enum MarrowTheme {
    static let canvas = adaptive(
        light: NSColor(red: 0.961, green: 0.953, blue: 0.933, alpha: 1.0), // #F5F3EE
        dark: NSColor(red: 0.071, green: 0.075, blue: 0.086, alpha: 1.0)   // #121316
    )

    static let surface = adaptive(
        light: NSColor(red: 0.925, green: 0.918, blue: 0.890, alpha: 1.0), // #ECEAE3
        dark: NSColor(red: 0.098, green: 0.106, blue: 0.125, alpha: 1.0)   // #191B20
    )

    static let surfaceRaised = adaptive(
        light: NSColor(red: 1.0, green: 1.0, blue: 1.0, alpha: 1.0),
        dark: NSColor(red: 0.129, green: 0.141, blue: 0.169, alpha: 1.0)    // #21242B
    )

    static let hairline = adaptive(
        light: NSColor(white: 0.0, alpha: 0.11),
        dark: NSColor(white: 1.0, alpha: 0.09)
    )

    static let inkPrimary = adaptive(
        light: NSColor(red: 0.078, green: 0.082, blue: 0.094, alpha: 1.0), // #141518
        dark: NSColor(red: 0.949, green: 0.945, blue: 0.925, alpha: 1.0)   // #F2F1EC
    )

    static let inkSecondary = adaptive(
        light: NSColor(red: 0.357, green: 0.373, blue: 0.400, alpha: 1.0), // #5B5F66
        dark: NSColor(red: 0.612, green: 0.627, blue: 0.667, alpha: 1.0)   // #9CA0AA
    )

    static let copper = adaptive(
        light: NSColor(red: 0.780, green: 0.416, blue: 0.122, alpha: 1.0), // #C76A1F
        dark: NSColor(red: 0.890, green: 0.541, blue: 0.239, alpha: 1.0)   // #E38A3D
    )

    static let cobalt = adaptive(
        light: NSColor(red: 0.169, green: 0.424, blue: 0.690, alpha: 1.0), // #2B6CB0
        dark: NSColor(red: 0.306, green: 0.592, blue: 0.918, alpha: 1.0)   // #4E97EA
    )

    static let teal = adaptive(
        light: NSColor(red: 0.122, green: 0.522, blue: 0.478, alpha: 1.0), // #1F857A
        dark: NSColor(red: 0.247, green: 0.722, blue: 0.671, alpha: 1.0)   // #3FB8AB
    )

    static let vermilion = adaptive(
        light: NSColor(red: 0.784, green: 0.243, blue: 0.169, alpha: 1.0), // #C83E2B
        dark: NSColor(red: 0.961, green: 0.271, blue: 0.192, alpha: 1.0)   // #F54531
    )

    static func color(for family: QuantFamily) -> Color {
        switch family {
        case .fp: teal
        case .q8: copper
        case .q6: Color(red: 0.76, green: 0.62, blue: 0.25)
        case .q5: Color(red: 0.48, green: 0.62, blue: 0.78)
        case .q4: cobalt
        case .q23: vermilion
        case .other: inkSecondary.opacity(0.6)
        }
    }

    static func color(for fit: MemoryFitStatus) -> Color {
        switch fit {
        case .comfortable: teal
        case .tight: copper
        case .swapping, .exceedsMemory: vermilion
        }
    }

    private static func adaptive(light: NSColor, dark: NSColor) -> Color {
        Color(nsColor: NSColor(name: nil) { appearance in
            switch appearance.bestMatch(from: [.aqua, .darkAqua]) {
            case .darkAqua: return dark
            default: return light
            }
        })
    }
}

enum HeatmapColormap: Int, CaseIterable, Identifiable, Sendable {
    case copperCobalt = 0
    case inferno = 1
    case viridis = 2
    case outlierSpotlight = 3

    var id: Int { rawValue }

    var label: String {
        switch self {
        case .copperCobalt: "Bipolar"
        case .inferno: "Magnitude"
        case .viridis: "Viridis"
        case .outlierSpotlight: "Outliers"
        }
    }
}

enum WorkspaceMode: String, CaseIterable, Identifiable, Sendable {
    case xray = "X-Ray"
    case memory = "Memory"
    case diff = "Diff"

    var id: String { rawValue }

    var symbol: String {
        switch self {
        case .xray: "waveform.path.ecg.rectangle"
        case .memory: "memorychip"
        case .diff: "square.split.2x1"
        }
    }
}
