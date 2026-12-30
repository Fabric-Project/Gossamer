import Charts
import GossamerCore
import SwiftUI

/// How views let people change what a splat is made with.
@MainActor protocol SettingControls {}

extension SettingControls
{
    #if os(macOS)
        private static var quiet: LinkButtonStyle { .link }
    #else
        private static var quiet: BorderlessButtonStyle { .borderless }
    #endif

    func densityNote(_ density: Double) -> String
    {
        let share = TrainingOptions.splatShare(density: density)
        return share == 1
            ? "As many splats as the scene asks for."
            : "About \(share.formatted(.number.precision(.significantDigits(2))))× as many splats as the scene asks for."
    }

    func degreeNote(_ degree: Int) -> String
    {
        switch degree
        {
        case 0: "The same color from everywhere. Files are 73% smaller."
        case 1: "Soft changes with direction. Files are 58% smaller."
        case 2: "Clearer changes with direction. Files are 34% smaller."
        default: "The most shine and reflections."
        }
    }

    /// `text` is about the value that is chosen, `about` explains the setting on demand.
    func choice<Value: Hashable>(
        _ title: String, _ value: Binding<Value>, _ all: [Value], _ text: String, _ about: String, name: @escaping (Value) -> String
    ) -> some View
    {
        choice(
            title, Binding<Value?>(get: { value.wrappedValue }, set: { if let new = $0 { value.wrappedValue = new } }), all, text, about,
            name: name)
    }

    func choice<Value: Hashable>(
        _ title: String, _ value: Binding<Value?>, _ all: [Value], _ text: String, _ about: String, name: @escaping (Value) -> String
    ) -> some View
    {
        VStack(alignment: .leading, spacing: 9) {
            InfoHeader(title: title, text: about) {
                Text(title).font(title == "Preset" ? .headline : .sectionTitle)
                Spacer()
            }
            Picker(title, selection: value) { ForEach(all, id: \.self) { Text(name($0)).tag(Value?.some($0)) } }.pickerStyle(.segmented)
                .labelsHidden().controlSize(.small)
            note(text)
        }
    }

    /// A slider whose steps feel alike: each multiplies what it stands for. It can't move if `range` is nil.
    func amount(_ title: String, _ value: Binding<Double>, _ range: ClosedRange<Double>?, usual: Double, _ text: String, _ about: String)
        -> some View
    {
        let isLinear = range?.lowerBound == 0
        let bounds = range ?? 0...1
        func place(_ x: Double) -> Double
        {
            isLinear ? x : log(max(x, 1e-9) / bounds.lowerBound) / log(bounds.upperBound / bounds.lowerBound)
        }
        let place = Binding<Double>(
            get: { range == nil ? 0 : min(max(place(value.wrappedValue), 0), 1) },
            set: { new in
                let rest = min(max(place(usual), 0), 1)
                value.wrappedValue =
                    abs(new - rest) < 0.02
                    ? usual : isLinear ? (new * 100).rounded() / 100 : bounds.lowerBound * pow(bounds.upperBound / bounds.lowerBound, new)
            })
        return VStack(alignment: .leading, spacing: 9) {
            InfoHeader(title: title, text: about) {
                Text(title).font(.sectionTitle)
                Spacer()
                if value.wrappedValue == usual
                {
                    Text("Auto").font(.caption).foregroundStyle(.secondary)
                }
                else
                {
                    Button("Auto") { value.wrappedValue = usual }.buttonStyle(Self.quiet).font(.caption).help("Back to Auto")
                }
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

    /// Something to turn on or off. If it can't be, the button that explains it still works.
    func check(_ title: String, _ isOn: Binding<Bool>, _ text: String, _ about: String, isDisabled: Bool = false) -> some View
    {
        VStack(alignment: .leading, spacing: 9) {
            InfoHeader(title: title, text: about) {
                Toggle(title, isOn: isOn).font(.sectionTitle).disabled(isDisabled)
                Spacer(minLength: 8)
            }
            note(text)
        }
    }

    func holdOut(_ isOn: Binding<Bool>) -> some View
    {
        check(
            "Hold Out", isOn,
            isOn.wrappedValue ? "Keeps 1 in 8 pictures out of training, and compares the splat with them." : "Trains on all pictures.",
            "Shows how good views look that the splat never learned from, in dB next to the match with its own pictures. That is the number to compare settings by. The pictures still help to place the cameras, so it is a little optimistic. Turn it off for the best splat."
        )
    }

    func note(_ text: String) -> some View
    {
        Text(text).font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
    }
}
