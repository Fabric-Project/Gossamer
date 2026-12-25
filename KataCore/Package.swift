// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "KataCore",
    platforms: [.macOS(.v15)],
    products: [.library(name: "KataCore", targets: ["KataCore"])],
    targets: [
        // Shaders ship as source and compile at launch, because `swift build` does not compile .metal files.
        .target(name: "KataCore", resources: [.copy("Shaders")]),
        .executableTarget(name: "kata-bench", dependencies: ["KataCore"]),
        .executableTarget(name: "kata-train", dependencies: ["KataCore"]),
        .executableTarget(name: "kata", dependencies: ["KataCore"]),
        .testTarget(name: "KataCoreTests", dependencies: ["KataCore"]),
    ]
)
