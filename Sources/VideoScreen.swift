import AVKit
import SwiftUI

struct VideoScreen: View {
    let url: URL

    @State private var info: VideoInfo?
    @State private var model = VideoModel.fast
    @State private var scale = 2
    @State private var start = 0.0
    @State private var end = 0.0
    @State private var tileSeconds: [VideoModel: Double] = [:]
    @State private var player: AVPlayer?
    @State private var job: VideoJob?
    @State private var work: Task<Void, Never>?
    @State private var result: URL?
    @State private var showExporter = false
    @State private var message: String?

    var body: some View {
        VStack(spacing: 14) {
            Group {
                if work != nil, let preview = job?.preview {
                    Image(uiImage: preview).resizable().scaledToFit()
                } else if let player {
                    VideoPlayer(player: player)
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)

            if let message { Text(message).font(.footnote).multilineTextAlignment(.center) }
            if let job, work != nil {
                WorkingView(progress: job.progress) { work?.cancel() }
            } else if result != nil {
                Button { savePhotos() } label: { Text("Save to Photos").frame(maxWidth: .infinity) }
                    .buttonStyle(.glassProminent)
                Button { showExporter = true } label: { Text("Save to Files").frame(maxWidth: .infinity) }
                    .buttonStyle(.glass)
                Button("Upscale Again") {
                    result = nil
                    message = nil
                    player = AVPlayer(url: url)
                }
            } else if let info {
                options(info)
            } else if message == nil {
                ProgressView("Reading the video…")
            }
        }
        .controlSize(.large)
        .padding()
        .navigationTitle("Video")
        .navigationBarTitleDisplayMode(.inline)
        .navigationBarBackButtonHidden(work != nil)
        .task { await prepare() }
        .onDisappear {
            work?.cancel()
            player?.pause()
        }
        .sheet(isPresented: $showExporter) {
            FileExporter(files: result.map { [$0] } ?? []) { saved in
                showExporter = false
                if saved { message = "Saved to Files" }
            }
            .ignoresSafeArea()
        }
    }

    @ViewBuilder private func options(_ info: VideoInfo) -> some View {
        Picker("Model", selection: $model) {
            ForEach(VideoModel.allCases) { Text($0.rawValue).tag($0) }
        }
        .pickerStyle(.segmented)
        .onChange(of: model) { _, new in
            // Diffusion takes minutes a frame, so begin with a very short stretch.
            if new == .diffusion && end - start > 1 { end = min(start + 1, info.duration) }
        }
        Picker("Size", selection: $scale) {
            Text("2×").tag(2)
            Text("4×").tag(4)
        }
        .pickerStyle(.segmented)
        if info.duration > 0.2 {
            slider("From", value: $start, info: info)
            slider("To", value: $end, info: info)
            Button("Use Whole Video") {
                start = 0
                end = info.duration
            }
            .controlSize(.small)
        }
        let frames = range(info).count, size = info.outputSize(scale: scale)
        Text("\(frames) frames  →  \(size.width) × \(size.height)\n\(estimate(info).map { "About \(spoken($0))" } ?? "Timing this phone…")")
            .font(.footnote.monospacedDigit()).multilineTextAlignment(.center)
        if model == .diffusion {
            Text("Experimental: redraws every frame separately, so fine texture can flicker.")
                .font(.caption).foregroundStyle(.secondary).multilineTextAlignment(.center)
        }
        Button { begin(info) } label: { Text("Start").frame(maxWidth: .infinity) }
            .buttonStyle(.glassProminent)
            .disabled(frames == 0)
    }

    private func slider(_ name: String, value: Binding<Double>, info: VideoInfo) -> some View {
        HStack {
            Text(name).font(.caption).frame(width: 36, alignment: .leading)
            Slider(value: value, in: 0...info.duration) { editing in
                if !editing && end < start { swap(&start, &end) }
            }
            Text(String(format: "%d:%04.1f", Int(value.wrappedValue) / 60, value.wrappedValue.truncatingRemainder(dividingBy: 60)))
                .font(.caption.monospacedDigit()).frame(width: 52, alignment: .trailing)
        }
        .onChange(of: value.wrappedValue) { _, new in
            player?.seek(to: CMTime(seconds: new, preferredTimescale: 600), toleranceBefore: .zero, toleranceAfter: .zero)
        }
    }

    private func range(_ info: VideoInfo) -> Range<Int> {
        let first = info.times.firstIndex { $0 >= start - 0.0005 } ?? info.times.count
        let last = info.times.firstIndex { $0 >= end } ?? info.times.count
        return first..<max(first, last)
    }

    private func estimate(_ info: VideoInfo) -> Double? {
        let frames = Double(range(info).count)
        let size = info.outputSize(scale: scale)
        let base = Double(Upscaler.tileCount(width: Int(info.size.width), height: Int(info.size.height)))
        if model == .diffusion {
            return frames * VideoJob.diffusionSecondsPerFrame(width: size.width, height: size.height)
        }
        return tileSeconds[model].map { frames * ($0 * base + 0.1) }
    }

    private func prepare() async {
        guard info == nil else { return }
        player = AVPlayer(url: url)
        do {
            let found = try await VideoInfo.read(url)
            info = found
            end = min(5, found.duration)
            for (kind, network) in [(VideoModel.fast, Upscaler.Model.fast), (.best, .best)] {
                tileSeconds[kind] = try await Task.detached {
                    try Upscaler.secondsPerTile(Upscaler.loadModel(network))
                }.value
            }
        } catch {
            message = error.localizedDescription
        }
    }

    private func begin(_ info: VideoInfo) {
        message = nil
        player?.pause()
        let job = VideoJob(), range = range(info)
        self.job = job
        work = Task {
            do {
                let file = try await job.run(url, info: info, range: range, model: model, scale: scale)
                result = file
                player = AVPlayer(url: file)
            } catch is CancellationError {
            } catch {
                message = error.localizedDescription
            }
            work = nil
        }
    }

    private func savePhotos() {
        guard let result else { return }
        Task {
            do {
                try await Saving.toPhotos(result, video: true)
                message = "Saved to Photos"
            } catch {
                message = error.localizedDescription
            }
        }
    }
}
