import KataCore
import SwiftUI

struct ContentView: View {
    @Bindable var session: Session

    var body: some View {
        Group {
            if session.photos.isEmpty { EmptyScreen(session: session) } else { MainScreen(session: session) }
        }
        .frame(minWidth: 760, minHeight: 520)
        .dropDestination(for: URL.self) { urls, _ in
            guard !session.isWorking else { return false }
            session.add(urls)
            return true
        }
        .alert("The splat could not be exported", isPresented: .init(get: { session.exportError != nil }, set: { if !$0 { session.exportError = nil } })) {} message: {
            Text(session.exportError ?? "")
        }
    }
}

private struct EmptyScreen: View {
    let session: Session

    var body: some View {
        VStack(spacing: 14) {
            Image(systemName: "photo.on.rectangle.angled").font(.system(size: 52)).foregroundStyle(.secondary)
            Text("Drop photos here").font(.title2.weight(.semibold))
            Text("Use 50 or more photos of one place or thing, taken from all around it, that overlap a lot.")
                .foregroundStyle(.secondary).multilineTextAlignment(.center).frame(maxWidth: 380)
            Button("Choose Photos…") { session.choosePhotos() }.controlSize(.large).keyboardShortcut(.defaultAction).disabled(session.isReading)
            if session.isReading { ProgressView().controlSize(.small) }
            if !session.unreadable.isEmpty { Text("None of these files could be read as photos.").foregroundStyle(.red) }
        }
        .padding(40)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }
}

private struct MainScreen: View {
    let session: Session

    var body: some View {
        HStack(spacing: 0) {
            Group {
                if session.hasPreview { PreviewView(viewport: session.viewport) } else { PhotoGrid(photos: session.photos) }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            Divider()
            Sidebar(session: session).frame(width: 270)
        }
    }
}

private struct PhotoGrid: View {
    let photos: [PhotoInfo]

    var body: some View {
        ScrollView {
            LazyVGrid(columns: [GridItem(.adaptive(minimum: 110, maximum: 160), spacing: 8)], spacing: 8) {
                ForEach(photos, id: \.url) { Thumbnail(url: $0.url) }
            }
            .padding(12)
        }
    }
}

private struct Thumbnail: View {
    let url: URL
    @State private var image: CGImage?

    var body: some View {
        Color.secondary.opacity(0.12)
            .aspectRatio(4 / 3, contentMode: .fit)
            .overlay { if let image { Image(decorative: image, scale: 1).resizable().scaledToFill() } }
            .clipShape(RoundedRectangle(cornerRadius: 6))
            .accessibilityLabel(url.lastPathComponent)
            .help(url.lastPathComponent)
            .task {
                image = await Task.detached(priority: .utility) { [url] in
                    CGImageSourceCreateWithURL(url as CFURL, nil).flatMap {
                        CGImageSourceCreateThumbnailAtIndex($0, 0, [kCGImageSourceCreateThumbnailFromImageAlways: true, kCGImageSourceCreateThumbnailWithTransform: true,
                                                                    kCGImageSourceThumbnailMaxPixelSize: 320] as CFDictionary)
                    }
                }.value
            }
    }
}

private struct Sidebar: View {
    @Bindable var session: Session

    var body: some View {
        VStack(alignment: .leading, spacing: 18) {
            switch session.phase {
            case .choosing: choosing
            case .working: working
            case .finished: finished
            case .failed(let message): failed(message)
            }
        }
        .padding(18)
        .frame(maxHeight: .infinity, alignment: .top)
    }

    private var photoCount: String { session.photos.count == 1 ? "1 photo" : "\(session.photos.count) photos" }

    @ViewBuilder private var choosing: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(photoCount).font(.title2.weight(.semibold))
            NameList(title: "can't be read", names: session.unreadable)
        }
        VStack(alignment: .leading, spacing: 8) {
            Text("Training size").font(.headline)
            Picker("Training size", selection: $session.size) { ForEach(TrainingSize.allCases) { Text($0.rawValue).tag($0) } }
                .pickerStyle(.segmented).labelsHidden()
            Text(session.size.note).font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            Text("\(Self.duration(session.estimate(session.size)))").font(.callout).foregroundStyle(.secondary)
        }
        Spacer()
        if session.photos.count < 50 {
            Text("With fewer than 50 photos, some may be left out, and parts may be missing or blurry.").font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        }
        VStack(spacing: 8) {
            wide("Make Splat") { session.start() }.buttonStyle(.borderedProminent).tint(.blue).keyboardShortcut(.defaultAction).disabled(session.photos.count < 3 || session.isReading)
            wide("Add Photos…") { session.choosePhotos() }.disabled(session.isReading)
            wide("Remove All") { session.startOver() }
        }
        .controlSize(.large)
    }

    @ViewBuilder private var working: some View {
        Text("Making your splat").font(.title2.weight(.semibold))
        steps
        if let progress = session.progress { Text("\(Self.duration(progress.remaining)) left").foregroundStyle(.secondary).monospacedDigit() }
        if session.hasPreview { Text("\(session.splatCount.formatted()) splats").foregroundStyle(.secondary).monospacedDigit() }
        leftOut
        Spacer()
        if session.hasPreview { hint }
        wide("Cancel") { session.cancel() }.controlSize(.large).keyboardShortcut(.cancelAction)
    }

    @ViewBuilder private var finished: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Your splat is ready").font(.title2.weight(.semibold))
            Text("\(session.splatCount.formatted()) splats from \(session.photos.count - session.leftOut.count) photos").foregroundStyle(.secondary)
        }
        leftOut
        Spacer()
        hint
        VStack(spacing: 8) {
            wide(session.isExporting ? "Exporting…" : session.isSaved ? "Export Again…" : "Export…") { session.export() }
                .buttonStyle(.borderedProminent).tint(.blue).keyboardShortcut(.defaultAction).disabled(session.isExporting)
            wide("Change Size and Redo") { session.changeSettings() }.disabled(session.isExporting)
            wide("New Splat") { session.startOver() }.disabled(session.isExporting)
        }
        .controlSize(.large)
    }

    @ViewBuilder private func failed(_ message: String) -> some View {
        Label("No splat this time", systemImage: "exclamationmark.triangle").font(.title2.weight(.semibold))
        Text(message).fixedSize(horizontal: false, vertical: true)
        Spacer()
        VStack(spacing: 8) {
            wide("Back to Photos") { session.changeSettings() }.buttonStyle(.borderedProminent).tint(.blue).keyboardShortcut(.defaultAction)
            wide("New Splat") { session.startOver() }
        }
        .controlSize(.large)
    }

    private var steps: some View {
        VStack(alignment: .leading, spacing: 14) {
            ForEach(SplatStep.allCases, id: \.self) { step in
                let current = session.progress?.step.rawValue ?? 0, isCurrent = step.rawValue == current, isDone = step.rawValue < current
                VStack(alignment: .leading, spacing: 5) {
                    Label(step.title, systemImage: isDone ? "checkmark.circle.fill" : isCurrent ? "circle.dotted" : "circle")
                        .fontWeight(isCurrent ? .semibold : .regular).foregroundStyle(isCurrent || isDone ? .primary : .secondary)
                    if isCurrent { ProgressView(value: min(max(session.progress?.fraction ?? 0, 0), 1)).accessibilityLabel(step.title) }
                }
                .accessibilityElement(children: .combine)
                .accessibilityValue(isDone ? "Done" : isCurrent ? "In progress" : "Waiting")
            }
        }
    }

    private var leftOut: some View { NameList(title: "left out, because they share too little with the others", names: session.leftOut) }
    private var hint: some View { Text("Drag to turn, pinch to zoom, scroll with two fingers to move.").font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true) }

    private func wide(_ title: String, _ action: @escaping () -> Void) -> some View { Button(action: action) { Text(title).frame(maxWidth: .infinity) } }

    /// Rounded as much as an estimate deserves.
    private static func duration(_ seconds: Double) -> String {
        if seconds < 10 { return "A few seconds" }
        if seconds < 55 { return "About \(Int((seconds / 5).rounded(.up)) * 5) seconds" }
        let minutes = (seconds / 30).rounded() / 2
        return minutes == 1 ? "About 1 minute" : "About \(minutes.formatted()) minutes"
    }
}

/// "3 photos can't be read", with their names on demand.
private struct NameList: View {
    let title: String
    let names: [String]

    var body: some View {
        if !names.isEmpty {
            DisclosureGroup {
                ScrollView { Text(names.joined(separator: "\n")).font(.callout).textSelection(.enabled).frame(maxWidth: .infinity, alignment: .leading) }.frame(maxHeight: 120)
            } label: {
                Text("\(names.count) \(names.count == 1 ? "photo" : "photos") \(title)").font(.callout).fixedSize(horizontal: false, vertical: true)
            }
            .foregroundStyle(.secondary)
        }
    }
}

private extension SplatStep {
    var title: String { switch self { case .findingCameras: "Finding cameras"; case .placingPhotos: "Placing photos"; case .training: "Training" } }
}
