// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "GossamerCore",
    platforms: [.macOS(.v15)],
    products: [.library(name: "GossamerCore", targets: ["GossamerCore"])],
    // Next to Gossamer's own folder
    dependencies: [.package(path: "../../../Fabric/MPS-RTMPose"), .package(path: "../../../Fabric/MPS-EfficientTAM"),
                   .package(path: "../../../Fabric/MPS-DepthAnything3")],
    targets: [
        // Shaders ship as source and compile at launch, because `swift build` does not compile .metal files.
        .target(name: "GossamerCore", dependencies: [.product(name: "MPSRTMPose", package: "MPS-RTMPose"), .product(name: "MPSEfficientTAM", package: "MPS-EfficientTAM"),
                                              .product(name: "MPSDepthAnything3", package: "MPS-DepthAnything3")],
                resources: [.copy("Shaders")]),
        .executableTarget(name: "gossamer-bench", dependencies: ["GossamerCore"]),
        .executableTarget(name: "gossamer-train", dependencies: ["GossamerCore"]),
        .executableTarget(name: "gossamer", dependencies: ["GossamerCore"]),
        .testTarget(name: "GossamerCoreTests", dependencies: ["GossamerCore"]),
    ]
)
