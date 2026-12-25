// swift-tools-version: 6.4
import PackageDescription

let package = Package(
    name: "Marrow",
    platforms: [
        .macOS(.v26)
    ],
    products: [
        .library(name: "MarrowCore", targets: ["MarrowCore"])
    ],
    targets: [
        .target(
            name: "MarrowCore",
            path: "Sources/MarrowCore"
        ),
        .testTarget(
            name: "MarrowCoreTests",
            dependencies: ["MarrowCore"],
            path: "Tests/MarrowCoreTests"
        )
    ]
)
