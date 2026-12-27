// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "GossamerCore",
    platforms: [.macOS(.v15), .iOS(.v18)],
    products: [.library(name: "GossamerCore", targets: ["GossamerCore"]), .library(name: "GossamerCapture", targets: ["GossamerCapture"])],
    targets: [
        // Shaders ship as source and compile at launch, because `swift build` does not compile .metal files.
        .target(name: "GossamerCore", resources: [.copy("Shaders")]),
        // What the iPhone app is made of. Only its cameras need an iPhone.
        .target(name: "GossamerCapture", dependencies: ["GossamerCore"]),
        .executableTarget(name: "gossamer-bench", dependencies: ["GossamerCore"]),
        .executableTarget(name: "gossamer-train", dependencies: ["GossamerCore"]),
        .executableTarget(name: "gossamer", dependencies: ["GossamerCore"]),
        .testTarget(name: "GossamerCoreTests", dependencies: ["GossamerCore"]),
        .testTarget(name: "GossamerCaptureTests", dependencies: ["GossamerCapture", "GossamerCore"]),
    ]
)
