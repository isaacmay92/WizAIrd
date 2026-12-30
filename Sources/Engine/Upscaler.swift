import CoreGraphics
import CoreML
import CoreVideo
import Foundation
import ImageIO
import UniformTypeIdentifiers

enum UpscaleError: LocalizedError {
    case unreadable, missingModel, failed, memory

    var errorDescription: String? {
        switch self {
        case .unreadable: return "This picture couldn't be read."
        case .missingModel: return "The upscaling model is missing from this build."
        case .failed: return "Upscaling failed."
        case .memory: return "There isn't enough memory for a picture this large."
        }
    }
}

/// Runs the bundled upscaling models on the phone, one tile at a time.
enum Upscaler {
    private static let margin = 16       // overlap, so tile edges don't show
    private static let modelScale = 4
    static let maxOutputPixels = 52_000_000

    static func pixelSize(of url: URL) -> CGSize? {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
              let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
              let width = properties[kCGImagePropertyPixelWidth] as? Int,
              let height = properties[kCGImagePropertyPixelHeight] as? Int else { return nil }
        let orientation = properties[kCGImagePropertyOrientation] as? Int ?? 1
        return orientation > 4 ? CGSize(width: height, height: width) : CGSize(width: width, height: height)
    }

    enum Model: String {
        case fast = "RealESRGANFast", best = "RealESRGAN", faithful = "HATMax"
    }

    /// Each model is built for one tile size.
    private static func tileSize(_ model: MLModel) -> Int {
        model.modelDescription.inputDescriptionsByName["input"]?.imageConstraint?.pixelsWide ?? 256
    }

    static func loadModel(_ model: Model) throws -> MLModel {
        try ModelStore.load(model.rawValue, units: .cpuAndGPU)
    }

    /// For the video models.
    static func tileCount(width: Int, height: Int) -> Int {
        let step = 256 - margin * 2
        return ((width + step - 1) / step) * ((height + step - 1) / step)
    }

    /// Times one tile on this phone, for the estimates. The first run includes start-up cost.
    static func secondsPerTile(_ model: MLModel) throws -> Double {
        let tile = tileSize(model)
        var created: CVPixelBuffer?
        CVPixelBufferCreate(kCFAllocatorDefault, tile, tile, kCVPixelFormatType_32BGRA,
                            [kCVPixelBufferIOSurfacePropertiesKey: [:]] as CFDictionary, &created)
        guard let buffer = created else { throw UpscaleError.memory }
        let features = try MLDictionaryFeatureProvider(dictionary: ["input": MLFeatureValue(pixelBuffer: buffer)])
        _ = try model.prediction(from: features)
        let start = Date()
        _ = try model.prediction(from: features)
        return Date().timeIntervalSince(start)
    }

    /// Reads a picture upright and at full size.
    static func open(_ url: URL) throws -> CGImage {
        guard let size = pixelSize(of: url),
              let source = CGImageSourceCreateWithURL(url as CFURL, nil),
              let image = CGImageSourceCreateThumbnailAtIndex(source, 0, [
                  kCGImageSourceCreateThumbnailFromImageAlways: true,
                  kCGImageSourceCreateThumbnailWithTransform: true,
                  kCGImageSourceThumbnailMaxPixelSize: Int(max(size.width, size.height)),
              ] as CFDictionary)
        else { throw UpscaleError.unreadable }
        return image
    }

    /// Call off the main thread. `scale` is 2 or 4.
    static func upscale(
        _ image: CGImage, scale: Int, model: MLModel, progress: (Double) -> Void
    ) throws -> CGImage {
        let tile = tileSize(model)
        let width = image.width, height = image.height
        // Keep the photo's own color space, so wide-color photos don't lose their color.
        let space = image.colorSpace.flatMap { $0.model == .rgb && $0.supportsOutput ? $0 : nil }
            ?? CGColorSpace(name: CGColorSpace.sRGB)!
        let bgr = CGImageAlphaInfo.noneSkipFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue

        guard let input = CGContext(data: nil, width: width, height: height, bitsPerComponent: 8,
                                    bytesPerRow: width * 4, space: space, bitmapInfo: bgr),
              let output = CGContext(data: nil, width: width * scale, height: height * scale, bitsPerComponent: 8,
                                     bytesPerRow: width * scale * 4, space: space, bitmapInfo: bgr),
              let inputData = input.data, let outputData = output.data
        else { throw UpscaleError.memory }

        let bounds = CGRect(x: 0, y: 0, width: width, height: height)
        input.setFillColor(CGColor(gray: 1, alpha: 1))
        input.fill(bounds)
        input.draw(image, in: bounds)

        var created: CVPixelBuffer?
        CVPixelBufferCreate(kCFAllocatorDefault, tile, tile, kCVPixelFormatType_32BGRA,
                            [kCVPixelBufferIOSurfacePropertiesKey: [:]] as CFDictionary, &created)
        guard let buffer = created else { throw UpscaleError.memory }

        let from = inputData.assumingMemoryBound(to: UInt32.self)
        let into = outputData.assumingMemoryBound(to: UInt8.self)
        let step = tile - margin * 2
        let columns = (width + step - 1) / step
        let rows = (height + step - 1) / step
        let shrink = modelScale / scale  // 1 keeps the model's 4x, 2 averages down to 2x

        for row in 0..<rows {
            for column in 0..<columns {
                try Task.checkCancellation()
                try autoreleasepool {
                    let originX = column * step, originY = row * step

                    // Fill the tile, repeating edge pixels where it hangs over the picture.
                    CVPixelBufferLockBaseAddress(buffer, [])
                    let base = CVPixelBufferGetBaseAddress(buffer)!
                    let stride = CVPixelBufferGetBytesPerRow(buffer)
                    for y in 0..<tile {
                        let sourceY = min(max(originY - margin + y, 0), height - 1)
                        let line = (base + y * stride).assumingMemoryBound(to: UInt32.self)
                        for x in 0..<tile {
                            let sourceX = min(max(originX - margin + x, 0), width - 1)
                            line[x] = from[sourceY * width + sourceX]
                        }
                    }
                    CVPixelBufferUnlockBaseAddress(buffer, [])

                    let features = try MLDictionaryFeatureProvider(
                        dictionary: ["input": MLFeatureValue(pixelBuffer: buffer)])
                    let prediction = try model.prediction(from: features)
                    guard let result = prediction.featureValue(for: "output")?.imageBufferValue else {
                        throw UpscaleError.failed
                    }

                    CVPixelBufferLockBaseAddress(result, .readOnly)
                    defer { CVPixelBufferUnlockBaseAddress(result, .readOnly) }
                    let resultBase = CVPixelBufferGetBaseAddress(result)!.assumingMemoryBound(to: UInt8.self)
                    let resultStride = CVPixelBufferGetBytesPerRow(result)

                    // Copy the middle of the tile, leaving out the overlap.
                    let copyWidth = min(step, width - originX) * scale
                    let copyHeight = min(step, height - originY) * scale
                    let skip = margin * modelScale
                    for y in 0..<copyHeight {
                        let target = into + ((originY * scale + y) * width * scale + originX * scale) * 4
                        let first = resultBase + (skip + y * shrink) * resultStride + skip * 4
                        if shrink == 1 {
                            target.update(from: first, count: copyWidth * 4)
                        } else {
                            let second = first + resultStride
                            for x in 0..<copyWidth {
                                for channel in 0..<4 {
                                    let a = x * 8 + channel
                                    let sum = Int(first[a]) + Int(first[a + 4]) + Int(second[a]) + Int(second[a + 4])
                                    target[x * 4 + channel] = UInt8((sum + 2) / 4)
                                }
                            }
                        }
                    }
                }
                progress(Double(row * columns + column + 1) / Double(rows * columns))
            }
        }

        guard let opaque = output.makeImage() else { throw UpscaleError.memory }
        return try restoringAlpha(opaque, from: image, space: space)
    }

    /// Puts the original's transparency back, scaled up.
    static func restoringAlpha(_ opaque: CGImage, from image: CGImage, space: CGColorSpace) throws -> CGImage {
        let hasAlpha = ![.none, .noneSkipFirst, .noneSkipLast].contains(image.alphaInfo)
        guard hasAlpha else { return opaque }

        let full = CGRect(x: 0, y: 0, width: opaque.width, height: opaque.height)
        guard let masked = CGContext(data: nil, width: opaque.width, height: opaque.height, bitsPerComponent: 8,
                                     bytesPerRow: 0, space: space,
                                     bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)
        else { throw UpscaleError.memory }
        masked.draw(opaque, in: full)
        masked.setBlendMode(.destinationIn)
        masked.interpolationQuality = .high
        masked.draw(image, in: full)
        guard let result = masked.makeImage() else { throw UpscaleError.memory }
        return result
    }

    /// The original's format, if iOS can write it.
    static func writableType(of url: URL) -> UTType? {
        guard let type = UTType(filenameExtension: url.pathExtension) else { return nil }
        return [UTType.jpeg, .png, .heic, .tiff].contains(type) ? type : nil
    }

    /// Writes the result, keeping the original's date, camera and location details.
    static func write(_ image: CGImage, to destination: URL, type: UTType, metadataFrom original: URL) throws {
        var properties: [CFString: Any] = [:]
        if let source = CGImageSourceCreateWithURL(original as CFURL, nil),
           let found = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any] {
            for key in [kCGImagePropertyExifDictionary, kCGImagePropertyGPSDictionary,
                        kCGImagePropertyTIFFDictionary, kCGImagePropertyIPTCDictionary] {
                properties[key] = found[key]
            }
        }
        // The pixels are already upright.
        properties[kCGImagePropertyOrientation] = 1
        if var tiff = properties[kCGImagePropertyTIFFDictionary] as? [CFString: Any] {
            tiff[kCGImagePropertyTIFFOrientation] = 1
            properties[kCGImagePropertyTIFFDictionary] = tiff
        }
        properties[kCGImageDestinationLossyCompressionQuality] = 0.95
        guard let writer = CGImageDestinationCreateWithURL(
            destination as CFURL, type.identifier as CFString, 1, nil
        ) else { throw UpscaleError.failed }
        CGImageDestinationAddImage(writer, image, properties as CFDictionary)
        guard CGImageDestinationFinalize(writer) else { throw UpscaleError.failed }
    }
}
