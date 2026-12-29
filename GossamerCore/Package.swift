// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "GossamerCore",
    platforms: [.macOS(.v15), .iOS(.v16)],
    products: [.library(name: "GossamerCore", targets: ["GossamerCore"]), .library(name: "GossamerCapture", targets: ["GossamerCapture"])],
    // Next to Gossamer's own folder
    dependencies: [
        .package(path: "../../../Fabric/MPS-RTMPose"), .package(path: "../../../Fabric/MPS-EfficientTAM"),
        .package(path: "../../../Fabric/MPS-DepthAnything3"),
        // 3.1.5 needs a newer Swift.
        .package(url: "https://github.com/orchetect/swift-timecode", "3.1.2"..<"3.1.5")
    ],
    targets: [
        // Shaders ship as source and compile at launch, because `swift build` does not compile .metal files.
        // Moving splats are made on Macs only, so iPhones go without these models.
        .target(
            name: "GossamerCore",
            dependencies: [
                "GossamerTracking", .product(name: "MPSRTMPose", package: "MPS-RTMPose", condition: .when(platforms: [.macOS])),
                .product(name: "MPSEfficientTAM", package: "MPS-EfficientTAM", condition: .when(platforms: [.macOS])),
                .product(name: "MPSDepthAnything3", package: "MPS-DepthAnything3", condition: .when(platforms: [.macOS])),
                .product(name: "SwiftTimecodeCore", package: "swift-timecode", condition: .when(platforms: [.macOS]))
            ],
            resources: [.copy("Shaders")]),
        // Where a phone is while it films. Optimized in debug builds too, for without that an iPhone follows only every fourth frame. All of
        // GossamerCore can't be, as its tests crash then.
        .target(
            name: "GossamerTracking", dependencies: ["GossamerLAPACK"], swiftSettings: [.unsafeFlags(["-O"], .when(configuration: .debug))]),
        .target(name: "GossamerLAPACK", cSettings: [.define("ACCELERATE_NEW_LAPACK")], linkerSettings: [.linkedFramework("Accelerate")]),
        // What the iPhone app is made of. Only its cameras need an iPhone.
        .target(name: "GossamerCapture", dependencies: ["GossamerCore"]),
        .executableTarget(name: "gossamer-bench", dependencies: ["GossamerCore"]),
        .executableTarget(name: "gossamer-train", dependencies: ["GossamerCore"]),
        .executableTarget(name: "gossamer", dependencies: ["GossamerCore"]),
        .testTarget(name: "GossamerCoreTests", dependencies: ["GossamerCore"]),
        .testTarget(name: "GossamerCaptureTests", dependencies: ["GossamerCapture", "GossamerCore"])
    ]
)
