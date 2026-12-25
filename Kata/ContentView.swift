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
            Text("Drop photos or a movie here").font(.title2.weight(.semibold))
            Text("Use 50 or more photos of one place or thing, taken from all around it, that overlap a lot. Or walk around it slowly with a movie camera.")
                .foregroundStyle(.secondary).multilineTextAlignment(.center).frame(maxWidth: 380)
            if session.isReading {
                ReadingProgress(session: session).frame(width: 260)
            } else {
                Button("Choose Photos or Movie…") { session.choosePhotos() }.controlSize(.large).keyboardShortcut(.defaultAction)
                if !session.unreadable.isEmpty { Text("Kata can't read \(session.unreadable.formatted(.list(type: .and).locale(Locale(identifier: "en")))). The file may be damaged.").foregroundStyle(.red) }
            }
        }
        .padding(40)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }
}

private struct MainScreen: View {
    let session: Session

    var body: some View {
        HStack(spacing: 0) {
            VStack(spacing: 0) {
                if session.hasPreview {
                    Picker("Show", selection: Bindable(session).showsPhotos) {
                        Text("Splat").tag(false)
                        Text("Photos").tag(true)
                    }
                    .pickerStyle(.segmented).labelsHidden().fixedSize().padding(8)
                    Divider()
                }
                Group {
                    if session.hasPreview && !session.showsPhotos { PreviewView(viewport: session.viewport) } else { PhotoGrid(session: session) }
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            }
            Divider()
            Sidebar(session: session).frame(width: 270)
        }
    }
}

/// Looking through a movie for its best frames.
private struct ReadingProgress: View {
    let session: Session

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            if session.readProgress > 0 {
                Text("Picking the sharpest frames…").font(.callout).foregroundStyle(.secondary)
                ProgressView(value: session.readProgress).accessibilityLabel("Picking the sharpest frames")
            } else { ProgressView().controlSize(.small) }
            Button("Stop") { session.stopReading() }.keyboardShortcut(.cancelAction)
        }
    }
}

private extension LeftOut.Reason {
    static let all: [Self] = [.onlyMatchesLeftOut, .noMatches, .unclear, .noDetail]

    var title: String {
        switch self {
        case .onlyMatchesLeftOut: "Cut off from the rest"
        case .noMatches: "No overlap"
        case .unclear: "Place unclear"
        case .noDetail: "Too little detail"
        }
    }

    var advice: String {
        switch self {
        case .onlyMatchesLeftOut: "These overlap with each other, but not enough with the others. Photos taken in between would connect them."
        case .noMatches: "No other photo shows enough of the same things. Take more photos nearby, with small steps in between."
        case .unclear: "These share some details with the others, but not enough to agree on one place. That happens when things look alike, or with too few photos nearby."
        case .noDetail: "Blurry, dark, or of something plain, like a bare wall. Hold the camera steady, or include something with texture."
        }
    }
}

/// All photos. Once they are placed, the ones that were left out come first, by reason.
private struct PhotoGrid: View {
    let session: Session

    var body: some View {
        ScrollView {
            LazyVGrid(columns: [GridItem(.adaptive(minimum: 110, maximum: 160), spacing: 8, alignment: .top)], alignment: .leading, spacing: 8) {
                if let leftOut = session.placement?.leftOut, !leftOut.isEmpty {
                    ForEach(LeftOut.Reason.all, id: \.self) { reason in
                        let own = leftOut.filter { $0.reason == reason }.map { session.photos[$0.photo] }
                        if !own.isEmpty {
                            Section { ForEach(own) { Thumbnail(photo: $0, isLeftOut: true) } } header: {
                                header("Left out: \(reason.title.lowercased())", session.count(own.count), reason.advice, isWarning: true)
                            }
                        }
                    }
                    let missing = Set(leftOut.map(\.photo)), used = session.photos.indices.filter { !missing.contains($0) }.map { session.photos[$0] }
                    Section { ForEach(used) { Thumbnail(photo: $0) } } header: { header("In the splat", session.count(used.count), nil, isWarning: false) }
                } else {
                    ForEach(session.photos) { Thumbnail(photo: $0) }
                }
            }
            .padding(12)
        }
    }

    private func header(_ title: String, _ count: String, _ note: String?, isWarning: Bool) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            HStack(spacing: 6) {
                Image(systemName: isWarning ? "exclamationmark.triangle.fill" : "checkmark.circle.fill").foregroundStyle(isWarning ? .orange : .green)
                Text(title).font(.headline)
                Text(count).foregroundStyle(.secondary)
            }
            if let note { Text(note).font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true) }
        }
        .padding(.top, 8)
        .accessibilityElement(children: .combine)
    }
}

private struct Thumbnail: View {
    let photo: PhotoInfo
    var isLeftOut = false
    @State private var image: CGImage?

    /// Reading blocks, so it stays away from Swift's own threads.
    private static let queue = {
        let queue = OperationQueue()
        (queue.maxConcurrentOperationCount, queue.qualityOfService) = (4, .utility)
        return queue
    }()

    var body: some View {
        Color.secondary.opacity(0.12)
            .aspectRatio(4 / 3, contentMode: .fit)
            .overlay { if let image { Image(decorative: image, scale: 1).resizable().scaledToFill() } }
            .saturation(isLeftOut ? 0.2 : 1)
            .clipShape(RoundedRectangle(cornerRadius: 6))
            .overlay { if isLeftOut { RoundedRectangle(cornerRadius: 6).strokeBorder(.orange, lineWidth: 2) } }
            .accessibilityLabel(isLeftOut ? "\(photo.name), left out" : photo.name)
            .help(photo.name)
            .task {
                image = await withCheckedContinuation { done in
                    Self.queue.addOperation { [photo] in done.resume(returning: photo.thumbnail(longestSide: 320)) }
                }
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


    @ViewBuilder private var choosing: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(session.count(session.photos.count)).font(.title2.weight(.semibold))
            NameList(title: "can't be read", names: session.unreadable)
            if session.isReading { ReadingProgress(session: session).padding(.top, 8) }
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
            Text("With fewer than 50, some may be left out, and parts may be missing or blurry.").font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        }
        VStack(spacing: 8) {
            wide("Make Splat") { session.start() }.buttonStyle(.borderedProminent).tint(.blue).foregroundStyle(.white).keyboardShortcut(.defaultAction).disabled(session.photos.count < 3 || session.isReading)
            wide("Add Photos or Movie…") { session.choosePhotos() }.disabled(session.isReading)
            wide("Remove All") { session.startOver() }.disabled(session.isReading)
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
        if session.hasPreview && !session.showsPhotos { hint }
        wide("Cancel") { session.cancel() }.controlSize(.large).keyboardShortcut(.cancelAction)
    }

    @ViewBuilder private var finished: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Your splat is ready").font(.title2.weight(.semibold))
            Text("\(session.splatCount.formatted()) splats from \(session.count(session.photos.count - (session.placement?.leftOut.count ?? 0)))").foregroundStyle(.secondary)
        }
        leftOut
        details
        Spacer()
        if !session.showsPhotos { hint }
        VStack(spacing: 8) {
            wide(session.isExporting ? "Exporting…" : session.isSaved ? "Export Again…" : "Export…") { session.export() }
                .buttonStyle(.borderedProminent).tint(.blue).foregroundStyle(.white).keyboardShortcut(.defaultAction).disabled(session.isExporting)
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
            wide("Back to Photos") { session.changeSettings() }.buttonStyle(.borderedProminent).tint(.blue).foregroundStyle(.white).keyboardShortcut(.defaultAction)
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

    @ViewBuilder private var leftOut: some View {
        if let placement = session.placement {
            let missing = placement.leftOut.count, total = session.photos.count
            if missing == 0 {
                Label("All \(session.count(total)) used", systemImage: "checkmark.circle.fill").foregroundStyle(.secondary)
            } else {
                VStack(alignment: .leading, spacing: 6) {
                    Label("\(session.count(missing)) of \(total.formatted()) left out", systemImage: "exclamationmark.triangle.fill").foregroundStyle(.orange)
                    if missing * 5 > total {
                        Text("Parts of the scene may be missing. More photos with smaller steps in between would help.").font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                    }
                    if session.hasPreview && !session.showsPhotos { Button("Show Which and Why") { session.showsPhotos = true } }
                }
            }
        }
    }

    @ViewBuilder private var details: some View {
        if let placement = session.placement {
            Grid(alignment: .leadingFirstTextBaseline, horizontalSpacing: 12, verticalSpacing: 5) {
                row("Camera fit", (placement.error < 0.5 ? "Very good" : placement.error < 1 ? "Good" : "Rough") + String(format: ", %.1f px off", placement.error))
                row("Lens correction", placement.correction > 0 ? String(format: "Up to %.1f%% of width", placement.correction * 100) : "Not needed")
                row("Time", Duration.seconds(session.duration).formatted(.units(allowed: [.minutes, .seconds], width: .abbreviated)))
            }
            .font(.callout)
        }
    }

    private func row(_ name: String, _ value: String) -> some View { GridRow { Text(name).foregroundStyle(.secondary); Text(value).monospacedDigit() } }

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

/// "3 files can't be read", with their names on demand.
private struct NameList: View {
    let title: String
    let names: [String]

    var body: some View {
        if !names.isEmpty {
            DisclosureGroup {
                ScrollView { Text(names.joined(separator: "\n")).font(.callout).textSelection(.enabled).frame(maxWidth: .infinity, alignment: .leading) }.frame(maxHeight: 120)
            } label: {
                Text("\(names.count) \(names.count == 1 ? "file" : "files") \(title)").font(.callout).fixedSize(horizontal: false, vertical: true)
            }
            .foregroundStyle(.secondary)
        }
    }
}

private extension SplatStep {
    var title: String { switch self { case .findingCameras: "Finding cameras"; case .placingPhotos: "Placing photos"; case .training: "Training" } }
}
