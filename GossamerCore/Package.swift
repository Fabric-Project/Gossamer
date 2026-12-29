// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "GossamerCore",
    platforms: [.macOS(.v15)],
    products: [.library(name: "GossamerCore", targets: ["GossamerCore"])],
    targets: [
        // Shaders ship as source and compile at launch, because `swift build` does not compile .metal files.
        .target(name: "GossamerCore", resources: [.copy("Shaders")]),
        .executableTarget(name: "gossamer-bench", dependencies: ["GossamerCore"]),
        .executableTarget(name: "gossamer-train", dependencies: ["GossamerCore"]),
        .executableTarget(name: "gossamer", dependencies: ["GossamerCore"]),
        .executableTarget(name: "gossamer-score", dependencies: ["GossamerCore"]),
        .testTarget(name: "GossamerCoreTests", dependencies: ["GossamerCore"]),
    ]
)
