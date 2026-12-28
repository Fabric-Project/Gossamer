import Charts
import GossamerCore
import SwiftUI

extension MatchCount {
    var title: String { rawValue.capitalized }
    var note: String {
        switch self {
        case .fast: "8,192 details per photo. Enough for most."
        case .balanced: "12,288 details per photo. A little slower."
        case .high: "16,384 details per photo. Slowest."
        }
    }
}

/// Explains a setting in a small window of its own.
struct InfoButton: View {
    let title, text: String
    @State private var isShown = false

    var body: some View {
        Button("About \(title)", systemImage: "info.circle") { isShown = true }
            .labelStyle(.iconOnly).buttonStyle(.borderless).foregroundStyle(.secondary)
            .popover(isPresented: $isShown, arrowEdge: .leading) {
                VStack(alignment: .leading, spacing: 6) {
                    Text(title).font(.headline)
                    Text(text).font(.callout).fixedSize(horizontal: false, vertical: true)
                }
                .padding(14).frame(width: 260, alignment: .leading)
                .presentationCompactAdaptation(.popover) // Not a sheet on an iPhone
            }
    }
}

/// How the splat got closer to its photos.
struct LossGraph: View {
    let losses: [(share: Double, loss: Double)]

    /// The first steps start so high that the rest would look flat.
    private var top: Double { (losses.dropFirst(min(5, losses.count - 1)).map(\.loss).max() ?? 1) * 1.15 }

    var body: some View {
        if losses.count > 1 {
            VStack(alignment: .leading, spacing: 6) {
                HStack {
                    Text("Loss").font(.sectionTitle)
                    Spacer()
                    InfoButton(title: "Loss", text: "How far the splat still is from its photos. Lower is better. It jumps up on the way when training turns to larger pictures, which show more detail to learn, or adds and removes splats.")
                }
                Chart(losses, id: \.share) { LineMark(x: .value("Done", $0.share), y: .value("Loss", $0.loss)).foregroundStyle(.blue) }
                    .chartXScale(domain: 0...1).chartXAxis(.hidden).chartYScale(domain: 0...top).chartPlotStyle { $0.clipped() }
                    .chartYAxis { AxisMarks(values: .automatic(desiredCount: 3)) }
                    .frame(height: 90)
                    .accessibilityLabel("Loss while training")
            }
        }
    }
}

extension Font {
    /// Two sizes smaller than a headline
    static let sectionTitle = Font.subheadline.weight(.semibold)
}

/// How views let people change what a splat is made with.
@MainActor protocol SettingControls {}

extension SettingControls {
    #if os(macOS)
    private static var quiet: LinkButtonStyle { .link }
    #else
    private static var quiet: BorderlessButtonStyle { .borderless }
    #endif

    func densityNote(_ density: Double) -> String {
        let share = TrainingOptions.splatShare(density: density)
        return share == 1 ? "As many splats as the scene asks for." : "About \(share.formatted(.number.precision(.significantDigits(2))))× as many splats as the scene asks for."
    }

    func degreeNote(_ degree: Int) -> String {
        switch degree {
        case 0: "The same color from everywhere. Files are 73% smaller."
        case 1: "Soft changes with direction. Files are 58% smaller."
        case 2: "Clearer changes with direction. Files are 34% smaller."
        default: "The most shine and reflections."
        }
    }

    /// `text` is about the value that is chosen, `about` explains the setting on demand.
    func choice<Value: Hashable>(_ title: String, _ value: Binding<Value>, _ all: [Value], _ text: String, _ about: String, name: @escaping (Value) -> String) -> some View {
        choice(title, Binding<Value?>(get: { value.wrappedValue }, set: { if let new = $0 { value.wrappedValue = new } }), all, text, about, name: name)
    }

    func choice<Value: Hashable>(_ title: String, _ value: Binding<Value?>, _ all: [Value], _ text: String, _ about: String, name: @escaping (Value) -> String) -> some View {
        VStack(alignment: .leading, spacing: 9) {
            HStack {
                Text(title).font(title == "Preset" ? .headline : .sectionTitle)
                Spacer()
                InfoButton(title: title, text: about)
            }
            Picker(title, selection: value) { ForEach(all, id: \.self) { Text(name($0)).tag(Value?.some($0)) } }.pickerStyle(.segmented).labelsHidden().controlSize(.small)
            note(text)
        }
    }

    /// A slider whose steps feel alike: each multiplies what it stands for. It can't move if `range` is nil.
    func amount(_ title: String, _ value: Binding<Double>, _ range: ClosedRange<Double>?, usual: Double, _ text: String, _ about: String) -> some View {
        let isLinear = range?.lowerBound == 0, bounds = range ?? 0...1
        func place(_ x: Double) -> Double { isLinear ? x : log(max(x, 1e-9) / bounds.lowerBound) / log(bounds.upperBound / bounds.lowerBound) }
        let place = Binding<Double>(get: { range == nil ? 0 : min(max(place(value.wrappedValue), 0), 1) }, set: { new in
            let rest = min(max(place(usual), 0), 1)
            value.wrappedValue = abs(new - rest) < 0.02 ? usual : isLinear ? (new * 100).rounded() / 100 : bounds.lowerBound * pow(bounds.upperBound / bounds.lowerBound, new)
        })
        return VStack(alignment: .leading, spacing: 9) {
            HStack {
                Text(title).font(.sectionTitle)
                Spacer()
                if value.wrappedValue == usual { Text("Auto").font(.caption).foregroundStyle(.secondary) } else {
                    Button("Auto") { value.wrappedValue = usual }.buttonStyle(Self.quiet).font(.caption).help("Back to Auto")
                }
                InfoButton(title: title, text: about)
            }
            HStack(spacing: 8) {
                Text("Less").font(.caption2).foregroundStyle(.secondary)
                Slider(value: place, in: 0...1).labelsHidden().accessibilityLabel(title).accessibilityValue(text)
                Text("More").font(.caption2).foregroundStyle(.secondary)
            }
            .controlSize(.small).disabled(range == nil)
            note(text)
        }
    }

    /// Something to turn on or off
    func check(_ title: String, _ isOn: Binding<Bool>, _ text: String, _ about: String) -> some View {
        VStack(alignment: .leading, spacing: 9) {
            HStack {
                Toggle(title, isOn: isOn).font(.sectionTitle)
                Spacer(minLength: 8)
                InfoButton(title: title, text: about)
            }
            note(text)
        }
    }

    func holdOut(_ isOn: Binding<Bool>) -> some View {
        check("Hold Out", isOn, isOn.wrappedValue ? "Keeps 1 in 8 pictures out of training, and compares the splat with them." : "Trains on all pictures.",
              "Shows how good views look that the splat never learned from, in dB next to the match with its own pictures. That is the number to compare settings by. The pictures still help to place the cameras, so it is a little optimistic. Turn it off for the best splat.")
    }

    func note(_ text: String) -> some View { Text(text).font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true) }
}
