import AVFoundation
import CoreImage
import CoreML
import Observation
import UIKit

enum VideoModel: String, CaseIterable, Identifiable, Sendable {
    case fast = "Fast", best = "Best", diffusion = "Diffusion"
    var id: String { rawValue }
}

struct VideoInfo: Sendable {
    let size: CGSize          // as stored, before rotation
    let transform: CGAffineTransform
    let times: [Double]       // when each frame starts
    let duration: Double

    static func read(_ url: URL) async throws -> VideoInfo {
        let asset = AVURLAsset(url: url)
        guard let track = try await asset.loadTracks(withMediaType: .video).first else { throw UpscaleError.unreadable }
        let (size, transform) = try await track.load(.naturalSize, .preferredTransform)
        let duration = try await asset.load(.duration).seconds
        let reader = try AVAssetReader(asset: asset)
        let output = AVAssetReaderTrackOutput(track: track, outputSettings: nil)
        output.alwaysCopiesSampleData = false
        reader.add(output)
        guard reader.startReading() else { throw reader.error ?? UpscaleError.unreadable }
        var times: [Double] = []
        while let sample = output.copyNextSampleBuffer() {
            let time = CMSampleBufferGetPresentationTimeStamp(sample)
            if CMSampleBufferGetNumSamples(sample) > 0, time.isNumeric, time.seconds >= 0 { times.append(time.seconds) }
        }
        guard reader.status == .completed, !times.isEmpty else { throw reader.error ?? UpscaleError.unreadable }
        return VideoInfo(size: size, transform: transform, times: times.sorted(), duration: duration)
    }

    /// Limited to what the video encoder reliably takes.
    func outputSize(scale: Int) -> (width: Int, height: Int) {
        let factor = min(Double(scale), max(3840 / Double(max(size.width, size.height, 1)), 1))
        return (Int(Double(size.width) * factor) / 2 * 2, Int(Double(size.height) * factor) / 2 * 2)
    }

    var orientation: UIImage.Orientation {
        switch (Int((atan2(transform.b, transform.a) * 180 / .pi).rounded()) + 360) % 360 {
        case 90: return .right
        case 180: return .down
        case 270: return .left
        default: return .up
        }
    }
}

/// Upscales a stretch of video frame by frame, in short segments. If iOS interrupts the work
/// because the app was left, only the current segment is redone.
@MainActor
@Observable
final class VideoJob {
    private(set) var progress = UpscaleProgress(fraction: 0, text: "Preparing…")
    private(set) var preview: UIImage?

    nonisolated static let diffusionSteps = 4
    nonisolated private static let diffusionStrength = 0.2

    nonisolated static func diffusionSecondsPerFrame(width: Int, height: Int) -> Double {
        Double(DiffusionRefiner.tileCount(width: width, height: height))
            * (Double(diffusionSteps) * DiffusionPlan.secondsPerTile + 3) + 15
    }

    func run(_ url: URL, info: VideoInfo, range: Range<Int>, model kind: VideoModel, scale: Int) async throws -> URL {
        UIApplication.shared.isIdleTimerDisabled = true
        defer { UIApplication.shared.isIdleTimerDisabled = false }
        let folder = URL.temporaryDirectory.appending(path: "Video-\(UUID().uuidString)", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        var segments: [(file: URL, start: Double)] = []
        defer { segments.forEach { try? FileManager.default.removeItem(at: $0.file) } }

        let model = try await Task.detached { try Upscaler.loadModel(kind == .best ? .best : .fast) }.value
        let size = info.outputSize(scale: scale)
        let times = info.times, origin = times[range.lowerBound]
        func ends(_ index: Int) -> Double {
            index + 1 < times.count ? times[index + 1] : max(info.duration, times[index] + 1.0 / 60)
        }

        let length = kind == .diffusion ? 6 : 60
        var start = range.lowerBound, failures = 0
        var average: Double?
        while start < range.upperBound {
            try await waitUntilActive()
            let end = min(start + length, range.upperBound)
            let file = folder.appending(path: "segment-\(segments.count).mp4")
            try? FileManager.default.removeItem(at: file)
            do {
                let frames = try await FrameSource(url: url, from: times[start], to: ends(end - 1))
                let writer = try SegmentWriter(file: file, width: size.width, height: size.height,
                                               start: times[start] - origin)
                for index in start..<end {
                    try Task.checkCancellation()
                    let began = Date()
                    let frame = try await frames.frame(at: times[index])
                    let count = index - range.lowerBound
                    let label = "Frame \(count + 1) of \(range.count)"
                    let report: @Sendable (UpscaleProgress) -> Void = { [weak self] value in
                        guard kind == .diffusion else { return }
                        Task { @MainActor in
                            self?.progress.text = "\(label)\n\(value.text)"
                            self?.progress.fraction = (Double(count) + value.fraction) / Double(range.count)
                        }
                    }
                    let job = Task.detached(priority: .userInitiated) { () throws -> CGImage in
                        let ratio = Double(size.width) / Double(frame.width)
                        let larger = try Upscaler.upscale(frame, scale: ratio > 2 ? 4 : 2, model: model) { _ in }
                        guard kind == .diffusion else { return larger }
                        let base = try PhotoPipeline.resize(larger, width: size.width, height: size.height)
                        // The same noise on every frame keeps flicker down.
                        return try DiffusionRefiner.refine(
                            base, settings: .init(strength: Self.diffusionStrength, steps: Self.diffusionSteps),
                            measured: { DiffusionPlan.secondsPerTile = $0 }, progress: report)
                    }
                    let large = try await withTaskCancellationHandler { try await job.value } onCancel: { job.cancel() }
                    try await writer.append(large, at: times[index] - origin)

                    let took = Date().timeIntervalSince(began)
                    average = average.map { $0 * 0.9 + took * 0.1 } ?? took
                    progress = .init(fraction: Double(count + 1) / Double(range.count), text: label,
                                     secondsLeft: average.map { $0 * Double(range.count - count - 1) })
                    if index % 5 == 0 || index == start {
                        let side = 900 / CGFloat(max(large.width, large.height))
                        let small = await UIImage(cgImage: large).byPreparingThumbnail(ofSize: CGSize(
                            width: CGFloat(large.width) * side, height: CGFloat(large.height) * side))
                        preview = small?.cgImage.map { UIImage(cgImage: $0, scale: 1, orientation: info.orientation) }
                    }
                }
                try await writer.finish(at: ends(end - 1) - origin)
                segments.append((file, times[start] - origin))
                start = end
                failures = 0
            } catch is CancellationError {
                throw CancellationError()
            } catch {
                failures += 1
                if failures > 3 { throw error }
                progress.text = "Resuming…"
                try await Task.sleep(for: .seconds(2))
            }
        }

        progress = .init(fraction: 1, text: "Joining video and sound…")
        let output = folder.appending(path: url.deletingPathExtension().lastPathComponent + "_wizaird.mp4")
        let total = ends(range.upperBound - 1) - origin
        // Turn the enlarged picture the same way as the original.
        var transform = info.transform
        transform.tx *= CGFloat(size.width) / max(info.size.width, 1)
        transform.ty *= CGFloat(size.height) / max(info.size.height, 1)
        do {
            try await join(segments, sound: url, from: origin, length: total, transform: transform, to: output)
        } catch {
            // Some sound formats can't go into an MP4 as they are; keep the picture at least.
            try? FileManager.default.removeItem(at: output)
            try await join(segments, sound: nil, from: 0, length: total, transform: transform, to: output)
        }
        return output
    }

    private func waitUntilActive() async throws {
        while UIApplication.shared.applicationState != .active { try await Task.sleep(for: .seconds(1)) }
        try Task.checkCancellation()
    }

    private func join(_ segments: [(file: URL, start: Double)], sound: URL?, from origin: Double, length: Double,
                      transform: CGAffineTransform, to output: URL) async throws {
        func time(_ seconds: Double) -> CMTime { CMTime(seconds: seconds, preferredTimescale: 90_000) }
        let composition = AVMutableComposition()
        guard let video = composition.addMutableTrack(withMediaType: .video, preferredTrackID: kCMPersistentTrackID_Invalid)
        else { throw UpscaleError.failed }
        video.preferredTransform = transform
        for segment in segments {
            let asset = AVURLAsset(url: segment.file)
            guard let track = try await asset.loadTracks(withMediaType: .video).first else { throw UpscaleError.failed }
            try video.insertTimeRange(try await track.load(.timeRange), of: track, at: time(segment.start))
        }
        if let sound, let track = try? await AVURLAsset(url: sound).loadTracks(withMediaType: .audio).first,
           let audio = composition.addMutableTrack(withMediaType: .audio, preferredTrackID: kCMPersistentTrackID_Invalid) {
            let wanted = CMTimeRange(start: time(origin), duration: time(length))
            let range = try await track.load(.timeRange).intersection(wanted)
            if range.duration > .zero { try audio.insertTimeRange(range, of: track, at: range.start - time(origin)) }
        }
        guard let export = AVAssetExportSession(asset: composition, presetName: AVAssetExportPresetPassthrough)
        else { throw UpscaleError.failed }
        try await export.export(to: output, as: .mp4)
    }
}

/// Decodes frames in order. HDR video is converted to standard range.
@MainActor
private final class FrameSource {
    private let reader: AVAssetReader
    private let output: AVAssetReaderTrackOutput
    private let context = CIContext(options: [.cacheIntermediates: false])

    init(url: URL, from start: Double, to end: Double) async throws {
        let asset = AVURLAsset(url: url)
        guard let track = try await asset.loadTracks(withMediaType: .video).first else { throw UpscaleError.unreadable }
        reader = try AVAssetReader(asset: asset)
        reader.timeRange = CMTimeRange(start: CMTime(seconds: max(start - 0.001, 0), preferredTimescale: 90_000),
                                       end: CMTime(seconds: end + 0.001, preferredTimescale: 90_000))
        output = AVAssetReaderTrackOutput(track: track, outputSettings: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange,
        ])
        output.alwaysCopiesSampleData = false
        reader.add(output)
        guard reader.startReading() else { throw reader.error ?? UpscaleError.unreadable }
    }

    func frame(at time: Double) throws -> CGImage {
        while let sample = output.copyNextSampleBuffer() {
            guard let buffer = CMSampleBufferGetImageBuffer(sample),
                  CMSampleBufferGetPresentationTimeStamp(sample).seconds >= time - 0.0005 else { continue }
            let image = CIImage(cvPixelBuffer: buffer, options: [.toneMapHDRtoSDR: true])
            guard let result = context.createCGImage(image, from: image.extent, format: .BGRA8,
                                                     colorSpace: CGColorSpace(name: CGColorSpace.sRGB)!)
            else { throw UpscaleError.memory }
            return result
        }
        throw reader.error ?? UpscaleError.unreadable
    }
}

/// Encodes a short run of frames to HEVC.
@MainActor
private final class SegmentWriter {
    private let writer: AVAssetWriter
    private let input: AVAssetWriterInput
    private let adaptor: AVAssetWriterInputPixelBufferAdaptor
    private let width: Int
    private let height: Int

    init(file: URL, width: Int, height: Int, start: Double) throws {
        self.width = width
        self.height = height
        writer = try AVAssetWriter(outputURL: file, fileType: .mp4)
        input = AVAssetWriterInput(mediaType: .video, outputSettings: [
            AVVideoCodecKey: AVVideoCodecType.hevc,
            AVVideoWidthKey: width,
            AVVideoHeightKey: height,
            AVVideoColorPropertiesKey: [
                AVVideoColorPrimariesKey: AVVideoColorPrimaries_ITU_R_709_2,
                AVVideoTransferFunctionKey: AVVideoTransferFunction_ITU_R_709_2,
                AVVideoYCbCrMatrixKey: AVVideoYCbCrMatrix_ITU_R_709_2,
            ],
        ])
        input.expectsMediaDataInRealTime = false
        adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
            kCVPixelBufferWidthKey as String: width,
            kCVPixelBufferHeightKey as String: height,
        ])
        writer.add(input)
        guard writer.startWriting() else { throw writer.error ?? UpscaleError.failed }
        writer.startSession(atSourceTime: CMTime(seconds: start, preferredTimescale: 90_000))
    }

    func append(_ image: CGImage, at seconds: Double) async throws {
        while !input.isReadyForMoreMediaData {
            guard writer.status == .writing else { throw writer.error ?? UpscaleError.failed }
            try await Task.sleep(for: .milliseconds(10))
        }
        guard let pool = adaptor.pixelBufferPool else { throw writer.error ?? UpscaleError.failed }
        var created: CVPixelBuffer?
        CVPixelBufferPoolCreatePixelBuffer(nil, pool, &created)
        guard let buffer = created else { throw UpscaleError.memory }
        CVPixelBufferLockBaseAddress(buffer, [])
        let context = CGContext(
            data: CVPixelBufferGetBaseAddress(buffer), width: width, height: height, bitsPerComponent: 8,
            bytesPerRow: CVPixelBufferGetBytesPerRow(buffer), space: CGColorSpace(name: CGColorSpace.sRGB)!,
            bitmapInfo: CGImageAlphaInfo.noneSkipFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue)
        context?.interpolationQuality = .high
        context?.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
        CVPixelBufferUnlockBaseAddress(buffer, [])
        guard adaptor.append(buffer, withPresentationTime: CMTime(seconds: seconds, preferredTimescale: 90_000))
        else { throw writer.error ?? UpscaleError.failed }
    }

    func finish(at seconds: Double) async throws {
        input.markAsFinished()
        writer.endSession(atSourceTime: CMTime(seconds: seconds, preferredTimescale: 90_000))
        await writer.finishWriting()
        guard writer.status == .completed else { throw writer.error ?? UpscaleError.failed }
    }
}
