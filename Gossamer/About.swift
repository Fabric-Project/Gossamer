import SwiftUI

/// Who and what Gossamer builds on.
struct About: View {
    static let id = "about"
    static let repository = URL(string: "https://github.com/Fabric-Project/Gossamer")!

    private static let work: [(name: String, by: String, link: String)] = [
        ("InstantGS", "How splats are trained. Jongyoon Kim and Jungdam Won.", "https://github.com/jonggul2/InstantGS"),
        ("PPISP", "Color correction. Deutsch et al., NVIDIA.", "https://github.com/nv-tlabs/ppisp"),
        ("VGGT-μ", "The first guess of the cameras. Dillén, Nordström et al.", "https://github.com/davnords/VGGT-Mu"),
        ("DINOv3", "VGGT-μ's image encoder. Siméoni et al., Meta.", "https://github.com/facebookresearch/dinov3"),
        ("3D Gaussian Splatting", "What it all rests on. Kerbl, Kopanas, Leimkühler and Drettakis.", "https://arxiv.org/abs/2308.04079"),
    ]

    var body: some View {
        VStack(spacing: 14) {
            Image(nsImage: NSApp.applicationIconImage).resizable().frame(width: 88, height: 88).accessibilityHidden(true)
            VStack(spacing: 3) {
                Text("Gossamer").font(.title.weight(.semibold))
                Text("Version \(Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? "")").font(.callout).foregroundStyle(.secondary)
            }
            Text("Gaussian splats from photos and movies, on your Mac.")
            Link("Gossamer on GitHub", destination: Self.repository)
            Divider()
            VStack(alignment: .leading, spacing: 9) {
                Text("Built on").font(.headline)
                ForEach(Self.work, id: \.name) { item in
                    VStack(alignment: .leading, spacing: 1) {
                        Link(item.name, destination: URL(string: item.link)!).font(.callout.weight(.medium))
                        Text(item.by).font(.caption).foregroundStyle(.secondary)
                    }
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            Divider()
            VStack(spacing: 3) {
                HStack(spacing: 12) {
                    Link("All papers", destination: Self.repository.appending(path: "blob/main/README.md"))
                    Link("Licenses", destination: Self.repository.appending(path: "blob/main/NOTICE"))
                }
                Text("Copyright © 2026 Fabric. Apache License 2.0.").foregroundStyle(.secondary)
            }
            .font(.caption)
        }
        .padding(24).frame(width: 380).fixedSize()
    }
}

/// Opens the About window from the menu.
struct AboutButton: View {
    @Environment(\.openWindow) private var openWindow

    var body: some View { Button("About Gossamer") { openWindow(id: About.id) } }
}
