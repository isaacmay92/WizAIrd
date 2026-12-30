import SwiftUI
import UniformTypeIdentifiers

struct PhotoScreen: View {
    enum Mode: String, CaseIterable, Identifiable {
        case diffusion = "Diffusion", faithful = "Faithful"
        var id: String { rawValue }
    }

    let url: URL

    @State private var mode = Mode.diffusion
    @State private var scale = 2
    @State private var detail = 0.35
    @State private var size: CGSize = .zero
    @State private var original: UIImage?
    @State private var work: Task<Void, Never>?
    @State private var progress = UpscaleProgress(fraction: 0, text: "")
    @State private var result: CGImage?
    @State private var preview: UIImage?
    @State private var showPreview = false
    @State private var saving = false
    @State private var exported: URL?
    @State private var showExporter = false
    @State private var message: String?

    var body: some View {
        VStack(spacing: 14) {
            Group {
                if let picture = preview ?? original {
                    Image(uiImage: picture).resizable().scaledToFit().clipShape(.rect(cornerRadius: 12))
                } else {
                    ProgressView()
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)

            if let message { Text(message).font(.footnote).multilineTextAlignment(.center) }
            if work != nil {
                WorkingView(progress: progress) { work?.cancel() }
            } else {
                if result != nil {
                    Button { showPreview = true } label: { Text("Compare and Save").frame(maxWidth: .infinity) }
                        .buttonStyle(.glassProminent).controlSize(.large)
                }
                options
            }
        }
        .padding()
        .navigationTitle("Photo")
        .navigationBarTitleDisplayMode(.inline)
        .navigationBarBackButtonHidden(work != nil)
        .task {
            size = Upscaler.pixelSize(of: url) ?? .zero
            if size == .zero { message = "This picture couldn't be read." }
            if size.width * size.height > 6_000_000 { scale = 1 }
            let url = self.url
            let full = await Task.detached { (try? Upscaler.open(url)).map { UIImage(cgImage: $0) } }.value
            if let full { original = await shrunk(full) }
        }
        .onDisappear {
            work?.cancel()
            UIApplication.shared.isIdleTimerDisabled = false
        }
        .fullScreenCover(isPresented: $showPreview) { compare }
    }

    private var plan: DiffusionPlan { DiffusionPlan(source: size, scale: scale) }

    @ViewBuilder private var options: some View {
        Picker("Mode", selection: $mode) {
            ForEach(Mode.allCases) { Text($0.rawValue).tag($0) }
        }
        .pickerStyle(.segmented)
        Picker("Size", selection: $scale) {
            // The faithful model only enlarges.
            if mode == .diffusion { Text("Enhance").tag(1) }
            Text("2×").tag(2)
            Text("4×").tag(4)
        }
        .pickerStyle(.segmented)
        .onChange(of: mode) { _, new in if new == .faithful && scale == 1 { scale = 2 } }

        if mode == .diffusion {
            HStack {
                Text("Faithful").font(.caption)
                Slider(value: $detail, in: 0.15...0.6).accessibilityLabel("Added detail")
                Text("Creative").font(.caption)
            }
            Text(detail > 0.42
                 ? "Invents a lot of texture. Faces and text will change."
                 : "Adds realistic texture. Small faces and text can still change.")
                .font(.caption).foregroundStyle(.secondary)
        }
        if size != .zero {
            Text(summary).font(.footnote.monospacedDigit()).multilineTextAlignment(.center)
        }
        Button { start() } label: {
            Text(result == nil ? "Start" : "Start Again").frame(maxWidth: .infinity)
        }
        .buttonStyle(.glassProminent).controlSize(.large)
        .disabled(size == .zero || tooLarge)
    }

    private var tooLarge: Bool {
        mode == .faithful && Int(size.width) * Int(size.height) * scale * scale > Upscaler.maxOutputPixels
    }

    private var summary: String {
        let now = "\(Int(size.width)) × \(Int(size.height))"
        if mode == .faithful {
            return tooLarge ? "\(scale)× is too large for this phone's memory."
                : "\(now)  →  \(Int(size.width) * scale) × \(Int(size.height) * scale)"
        }
        let plan = self.plan
        return "\(now)  →  \(plan.width) × \(plan.height)\nUp to \(plan.steps) passes, about \(spoken(plan.seconds))"
    }

    private func start() {
        message = nil
        result = nil
        preview = nil
        progress = .init(fraction: 0, text: "Starting…")
        UIApplication.shared.isIdleTimerDisabled = true
        let (url, mode, scale, detail, plan) = (self.url, self.mode, self.scale, self.detail, self.plan)
        work = Task {
            let job = Task.detached(priority: .userInitiated) {
                let report: @Sendable (UpscaleProgress) -> Void = { value in
                    Task { @MainActor in progress = value }
                }
                let image = try Upscaler.open(url)
                return mode == .diffusion
                    ? try PhotoPipeline.diffuse(image, plan: plan, strength: detail, progress: report)
                    : try PhotoPipeline.faithful(image, scale: scale, progress: report)
            }
            do {
                let image = try await withTaskCancellationHandler { try await job.value } onCancel: { job.cancel() }
                preview = await shrunk(UIImage(cgImage: image), side: 8192)
                result = image
                showPreview = true
            } catch is CancellationError {
            } catch {
                message = error.localizedDescription
            }
            work = nil
            UIApplication.shared.isIdleTimerDisabled = false
        }
    }

    private func shrunk(_ image: UIImage, side: CGFloat = 4096) async -> UIImage? {
        let ratio = min(side / max(image.size.width, image.size.height, 1), 1)
        return await image.byPreparingThumbnail(
            ofSize: CGSize(width: image.size.width * ratio, height: image.size.height * ratio))
    }

    private var compare: some View {
        UpscalePreview(upscaled: preview ?? UIImage(), original: original, message: message,
                       onClose: { showPreview = false }) {
            Button { save(toPhotos: true) } label: { Text("Save to Photos").frame(maxWidth: .infinity) }
                .buttonStyle(.glassProminent).disabled(saving)
            Button { save(toPhotos: false) } label: { Text("Save to Files").frame(maxWidth: .infinity) }
                .buttonStyle(.glass).disabled(saving)
        }
        .sheet(isPresented: $showExporter) {
            FileExporter(files: exported.map { [$0] } ?? []) { saved in
                showExporter = false
                if saved { message = "Saved to Files" }
            }
            .ignoresSafeArea()
        }
    }

    private func save(toPhotos: Bool) {
        guard let result else { return }
        saving = true
        message = nil
        let url = self.url
        Task {
            defer { saving = false }
            do {
                let file = try await Task.detached {
                    let type = Upscaler.writableType(of: url) ?? .png
                    let folder = URL.temporaryDirectory.appending(path: UUID().uuidString, directoryHint: .isDirectory)
                    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
                    let name = url.deletingPathExtension().lastPathComponent + "_wizaird"
                    let file = folder.appending(path: name).appendingPathExtension(for: type)
                    try Upscaler.write(result, to: file, type: type, metadataFrom: url)
                    return file
                }.value
                if toPhotos {
                    try await Saving.toPhotos(file, video: false)
                    message = "Saved to Photos"
                } else {
                    exported = file
                    showExporter = true
                }
            } catch {
                message = error.localizedDescription
            }
        }
    }
}
