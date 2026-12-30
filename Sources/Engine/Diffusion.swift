import CoreGraphics
import CoreML
import Foundation

struct UpscaleProgress: Sendable {
    var fraction: Double
    var text: String
    var secondsLeft: Double?
}

/// The noise schedule Stable Diffusion was trained with, and the DPM-Solver++ (2M) step.
struct NoiseSchedule {
    private let logAlphaBar: [Double]

    init() {
        var total = 0.0, values: [Double] = []
        let low = 0.00085.squareRoot(), high = 0.012.squareRoot()
        for i in 0..<1000 {
            let root = low + (high - low) * Double(i) / 999
            total += log(1 - root * root)
            values.append(total)
        }
        logAlphaBar = values
    }

    /// How much picture and how much noise there is at a timestep.
    func levels(_ timestep: Int) -> (alpha: Double, sigma: Double) {
        let bar = exp(logAlphaBar[min(max(timestep, 0), 999)])
        return (bar.squareRoot(), (1 - bar).squareRoot())
    }

    /// Weights that turn (current latent, predicted clean, previous predicted clean) into the next latent.
    func weights(from now: Int, to next: Int, previous: Int?) -> (x: Double, clean: Double, older: Double) {
        let (alpha, sigma) = levels(now), (nextAlpha, nextSigma) = levels(next)
        let h = log(nextAlpha / nextSigma) - log(alpha / sigma)
        let base = -nextAlpha * (exp(-h) - 1)
        guard let previous else { return (nextSigma / sigma, base, 0) }
        let (oldAlpha, oldSigma) = levels(previous)
        let ratio = (log(alpha / sigma) - log(oldAlpha / oldSigma)) / h
        return (nextSigma / sigma, base * (1 + 0.5 / ratio), -base * 0.5 / ratio)
    }
}

/// Redraws a picture with Stable Diffusion, guided by the picture itself.
///
/// Every denoising step covers the whole picture in overlapping tiles and averages them, so there are
/// no seams. Only the model for the current stage is in memory. With a deadline, it measures its own
/// speed and takes fewer, larger steps if needed to finish in time.
struct DiffusionRefiner {
    struct Settings {
        var strength: Double     // 0.2 stays close, 0.6 reinvents
        var steps: Int
        var seed: UInt64 = 1
        var guidance: Float = 5
        var deadline: Date?
    }

    static let tile = 64         // latent pixels; 512 picture pixels
    static let step = 48
    private static let latentScale: Float = 0.18215

    static func positions(_ length: Int) -> [Int] {
        var result = [0]
        while result[result.count - 1] + tile < length {
            result.append(min(result[result.count - 1] + step, length - tile))
        }
        return result
    }

    static func tileCount(width: Int, height: Int) -> Int {
        positions(max((width + 7) / 8, tile)).count * positions(max((height + 7) / 8, tile)).count
    }

    private struct Place { let column: Int, row: Int, x: Int, y: Int }

    /// Call off the main thread. `measured` receives the seconds one tile takes for one step.
    static func refine(
        _ image: CGImage, settings: Settings, measured: (Double) -> Void = { _ in },
        progress: (UpscaleProgress) -> Void
    ) throws -> CGImage {
        let width = image.width, height = image.height
        let latentWidth = max((width + 7) / 8, tile), latentHeight = max((height + 7) / 8, tile)
        let wide = latentWidth * 8, high = latentHeight * 8
        let space = image.colorSpace.flatMap { $0.model == .rgb && $0.supportsOutput ? $0 : nil }
            ?? CGColorSpace(name: CGColorSpace.sRGB)!
        let source = try canvas(image, wide: wide, high: high, space: space)
        guard let sourceData = source.data else { throw UpscaleError.memory }
        let from = sourceData.assumingMemoryBound(to: UInt8.self)

        let columns = positions(latentWidth), rows = positions(latentHeight)
        let places = rows.indices.flatMap { r in
            columns.indices.map { Place(column: $0, row: r, x: columns[$0], y: rows[r]) }
        }
        let area = latentWidth * latentHeight
        let window = tileWindow()

        // Everything written to a tile's place is divided by this total.
        var coverage = [Float](repeating: 0, count: area)
        for place in places {
            for y in 0..<tile {
                for x in 0..<tile { coverage[(place.y + y) * latentWidth + place.x + x] += window[y * tile + x] }
            }
        }
        func add(_ values: UnsafeBufferPointer<Float>, at place: Place, to sum: inout [Float]) {
            for channel in 0..<4 {
                for y in 0..<tile {
                    let target = channel * area + (place.y + y) * latentWidth + place.x
                    let start = (channel * tile + y) * tile
                    for x in 0..<tile { sum[target + x] += values[start + x] * window[y * tile + x] }
                }
            }
        }
        func average(_ sum: inout [Float]) throws {
            for channel in 0..<4 {
                for i in 0..<area { sum[channel * area + i] /= coverage[i] }
            }
            guard sum.allSatisfy(\.isFinite) else { throw UpscaleError.failed }
        }

        // 1. Picture to latent.
        progress(.init(fraction: 0, text: "Reading the picture…"))
        var latent = [Float](repeating: 0, count: 4 * area)
        var codecSeconds = 0.0
        try autoreleasepool {
            let encoder = try ModelStore.load("DiffusionEncoder", units: .cpuAndNeuralEngine)
            for (i, place) in places.enumerated() {
                try Task.checkCancellation()
                let began = Date()
                try autoreleasepool {
                    let input = try pixels(from, wide: wide, place: place, copies: 1, low: -1)
                    let output = try predict(encoder, ["x": input])
                    let values = try floats(output, count: 8 * tile * tile)  // mean, then variance
                    values.withUnsafeBufferPointer { add($0, at: place, to: &latent) }
                }
                if i > 0 || places.count == 1 { codecSeconds = max(codecSeconds, Date().timeIntervalSince(began)) }
                progress(.init(fraction: 0.05 * Double(i + 1) / Double(places.count), text: "Reading the picture…"))
            }
        }
        try average(&latent)

        // 2. Add noise, then remove it again while redrawing detail.
        let schedule = NoiseSchedule()
        var time = max(min(settings.strength, 1), 0.02) * 999
        var now = Int(time.rounded())
        var generator = Gaussian(seed: settings.seed)
        let start = schedule.levels(now)
        for i in latent.indices {
            latent[i] = latent[i] * latentScale * Float(start.alpha) + generator.next() * Float(start.sigma)
        }

        // Decoding is about twice the work of encoding.
        let decodeSeconds = codecSeconds * 2.2 * Double(places.count) + 15
        try autoreleasepool {
            progress(.init(fraction: 0.05, text: "Loading Stable Diffusion… (a few minutes the first time)"))
            let control = try ModelStore.load("DiffusionControl", units: .cpuAndNeuralEngine)
            let unet = try ModelStore.load("DiffusionUnet", units: .cpuAndNeuralEngine)
            let prompt = try promptEmbedding()

            var remaining = max(settings.steps, 1), taken = 0
            var older: [Float] = [], previous: Int?
            var secondsPerTile: Double?
            while remaining > 0 {
                if let deadline = settings.deadline, let secondsPerTile {
                    let left = deadline.timeIntervalSinceNow - decodeSeconds
                    remaining = min(remaining, max(Int(left / (secondsPerTile * Double(places.count))), 1))
                }
                var noise = [Float](repeating: 0, count: 4 * area)
                for (i, place) in places.enumerated() {
                    try Task.checkCancellation()
                    let began = Date()
                    try autoreleasepool {
                        let sample = try latentTile(latent, area: area, width: latentWidth, place: place, copies: 2)
                        let clock = try MLMultiArray(shape: [2], dataType: .float32)
                        clock[0] = NSNumber(value: Float(now))
                        clock[1] = clock[0]
                        let guide = try pixels(from, wide: wide, place: place, copies: 2, low: 0)
                        let shared = ["sample": sample, "timestep": clock, "encoder_hidden_states": prompt]
                        let hints = try control.prediction(from: features(
                            shared.merging(["controlnet_cond": guide]) { a, _ in a }))
                        var inputs = shared
                        for name in hints.featureNames { inputs[name] = hints.featureValue(for: name)?.multiArrayValue }
                        let output = try floats(predict(unet, inputs), count: 2 * 4 * tile * tile)
                        // First half ignores the prompt, second half follows it.
                        let half = 4 * tile * tile
                        let mixed = (0..<half).map { output[$0] + settings.guidance * (output[$0 + half] - output[$0]) }
                        mixed.withUnsafeBufferPointer { add($0, at: place, to: &noise) }
                    }
                    let took = Date().timeIntervalSince(began)
                    // The very first run includes start-up cost.
                    if taken > 0 || i > 0 { secondsPerTile = secondsPerTile.map { $0 * 0.9 + took * 0.1 } ?? took }
                    let all = Double((taken + remaining) * places.count)
                    let finished = Double(taken * places.count + i + 1)
                    progress(.init(
                        fraction: 0.05 + 0.8 * finished / all,
                        text: "Redrawing detail, pass \(taken + 1) of \(taken + remaining)",
                        secondsLeft: secondsPerTile.map { $0 * (all - finished) + decodeSeconds }))
                }
                try average(&noise)

                let (alpha, sigma) = schedule.levels(now)
                var clean = noise
                for i in clean.indices { clean[i] = (latent[i] - Float(sigma) * noise[i]) / Float(alpha) }
                time -= time / Double(remaining)
                remaining -= 1
                taken += 1
                let next = Int(time.rounded())
                if remaining == 0 || next <= 0 || next >= now {
                    latent = clean
                    break
                }
                let w = schedule.weights(from: now, to: next, previous: previous)
                for i in latent.indices {
                    latent[i] = Float(w.x) * latent[i] + Float(w.clean) * clean[i]
                        + (older.isEmpty ? 0 : Float(w.older) * older[i])
                }
                older = clean
                previous = now
                now = next
            }
            if let secondsPerTile { measured(secondsPerTile) }
        }

        // 3. Latent back to a picture.
        progress(.init(fraction: 0.85, text: "Finishing the picture…"))
        guard let output = CGContext(data: nil, width: wide, height: high, bitsPerComponent: 8,
                                     bytesPerRow: wide * 4, space: space, bitmapInfo: Self.bgr),
              let outputData = output.data else { throw UpscaleError.memory }
        let into = outputData.assumingMemoryBound(to: UInt8.self)
        for i in latent.indices { latent[i] /= latentScale }
        try autoreleasepool {
            let decoder = try ModelStore.load("DiffusionDecoder", units: .cpuAndNeuralEngine)
            for (i, place) in places.enumerated() {
                try Task.checkCancellation()
                try autoreleasepool {
                    let input = try latentTile(latent, area: area, width: latentWidth, place: place, copies: 1)
                    let side = tile * 8
                    let picture = try floats(predict(decoder, ["z": input]), count: 3 * side * side)
                    blend(picture, into: into, wide: wide, x: place.x * 8, y: place.y * 8,
                          overlapX: place.column > 0 ? (columns[place.column - 1] + tile - place.x) * 8 : 0,
                          overlapY: place.row > 0 ? (rows[place.row - 1] + tile - place.y) * 8 : 0)
                }
                progress(.init(fraction: 0.85 + 0.14 * Double(i + 1) / Double(places.count),
                               text: "Finishing the picture…"))
            }
        }
        matchTone(from, into, wide: wide, high: high)
        guard let full = output.makeImage(),
              let result = full.cropping(to: CGRect(x: 0, y: 0, width: width, height: height))
        else { throw UpscaleError.memory }
        progress(.init(fraction: 1, text: "Done"))
        return result
    }

    // MARK: Helpers

    private static let bgr = CGImageAlphaInfo.noneSkipFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue

    /// The picture in the top left, with its last row and column repeated to fill the rest.
    private static func canvas(_ image: CGImage, wide: Int, high: Int, space: CGColorSpace) throws -> CGContext {
        guard let context = CGContext(data: nil, width: wide, height: high, bitsPerComponent: 8,
                                      bytesPerRow: wide * 4, space: space, bitmapInfo: bgr),
              let data = context.data else { throw UpscaleError.memory }
        let bounds = CGRect(x: 0, y: high - image.height, width: image.width, height: image.height)
        context.setFillColor(CGColor(gray: 1, alpha: 1))
        context.fill(bounds)
        context.draw(image, in: bounds)
        let words = data.assumingMemoryBound(to: UInt32.self)
        for y in 0..<image.height {
            let last = words[y * wide + image.width - 1]
            for x in image.width..<max(wide, image.width) { words[y * wide + x] = last }
        }
        for y in image.height..<max(high, image.height) {
            (words + y * wide).update(from: words + (image.height - 1) * wide, count: wide)
        }
        return context
    }

    /// Tiles count most in their middle, where the model has the most context.
    private static func tileWindow() -> [Float] {
        let line = (0..<tile).map { i -> Float in
            let distance = (Float(i) - Float(tile - 1) / 2) / Float(tile)
            return exp(-distance * distance / 0.06)
        }
        return line.flatMap { y in line.map { $0 * y } }
    }

    private static func features(_ values: [String: MLMultiArray]) throws -> MLDictionaryFeatureProvider {
        try MLDictionaryFeatureProvider(dictionary: values.mapValues { MLFeatureValue(multiArray: $0) })
    }

    private static func predict(_ model: MLModel, _ inputs: [String: MLMultiArray]) throws -> MLMultiArray {
        let result = try model.prediction(from: features(inputs))
        guard let name = result.featureNames.first, let array = result.featureValue(for: name)?.multiArrayValue
        else { throw UpscaleError.failed }
        return array
    }

    /// Core ML may pad its rows, so go through a shaped array.
    private static func floats(_ array: MLMultiArray, count: Int) throws -> [Float] {
        let values = MLShapedArray<Float>(converting: array).scalars
        guard values.count == count else { throw UpscaleError.failed }
        return values
    }

    private static func promptEmbedding() throws -> MLMultiArray {
        let data = try Data(contentsOf: ModelStore.url("PromptEmbeddings", "bin"))
        let array = try MLMultiArray(shape: [2, 768, 1, 77], dataType: .float32)
        guard data.count == array.count * 4 else { throw UpscaleError.missingModel }
        array.withUnsafeMutableBytes { target, _ in _ = data.copyBytes(to: target) }
        return array
    }

    private static func latentTile(
        _ latent: [Float], area: Int, width: Int, place: Place, copies: Int
    ) throws -> MLMultiArray {
        let array = try MLMultiArray(shape: [NSNumber(value: copies), 4, NSNumber(value: tile), NSNumber(value: tile)],
                                     dataType: .float32)
        array.withUnsafeMutableBufferPointer(ofType: Float.self) { buffer, _ in
            var i = 0
            for _ in 0..<copies {
                for channel in 0..<4 {
                    for y in 0..<tile {
                        let line = channel * area + (place.y + y) * width + place.x
                        for x in 0..<tile {
                            buffer[i] = latent[line + x]
                            i += 1
                        }
                    }
                }
            }
        }
        return array
    }

    /// One 512 x 512 tile as RGB, from `low` (0 or -1) to 1.
    private static func pixels(
        _ from: UnsafeMutablePointer<UInt8>, wide: Int, place: Place, copies: Int, low: Float
    ) throws -> MLMultiArray {
        let side = tile * 8
        let array = try MLMultiArray(shape: [NSNumber(value: copies), 3, NSNumber(value: side), NSNumber(value: side)],
                                     dataType: .float32)
        let gain = (1 - low) / 255
        array.withUnsafeMutableBufferPointer(ofType: Float.self) { buffer, _ in
            var i = 0
            for _ in 0..<copies {
                for channel in 0..<3 {
                    for y in 0..<side {
                        // Memory is blue, green, red; the model wants red, green, blue.
                        var pixel = from + ((place.y * 8 + y) * wide + place.x * 8) * 4 + 2 - channel
                        for _ in 0..<side {
                            buffer[i] = Float(pixel.pointee) * gain + low
                            i += 1
                            pixel += 4
                        }
                    }
                }
            }
        }
        return array
    }

    private static func blend(
        _ picture: [Float], into: UnsafeMutablePointer<UInt8>, wide: Int, x: Int, y: Int, overlapX: Int, overlapY: Int
    ) {
        let side = tile * 8
        picture.withUnsafeBufferPointer { buffer in
            for row in 0..<side {
                let fadeY = row < overlapY ? Float(row + 1) / Float(overlapY + 1) : 1
                for column in 0..<side {
                    let fadeX = column < overlapX ? Float(column + 1) / Float(overlapX + 1) : 1
                    let weight = min(fadeX, fadeY)
                    let target = into + ((y + row) * wide + x + column) * 4
                    for channel in 0..<3 {
                        let value = buffer[(channel * side + row) * side + column]
                        let level = value.isFinite ? min(max((value + 1) * 127.5, 0), 255) : 0
                        let old = Float(target[2 - channel])
                        target[2 - channel] = UInt8((old + (level - old) * weight).rounded())
                    }
                    target[3] = 255
                }
            }
        }
    }

    /// Diffusion shifts brightness and color. Put the original's broad tones back, keeping new detail.
    private static func matchTone(
        _ source: UnsafeMutablePointer<UInt8>, _ result: UnsafeMutablePointer<UInt8>, wide: Int, high: Int
    ) {
        let block = 32
        let across = (wide + block - 1) / block, down = (high + block - 1) / block
        for channel in 0..<3 {
            var difference = [Float](repeating: 0, count: across * down)
            for by in 0..<down {
                for bx in 0..<across {
                    var sum = 0, count = 0
                    for y in (by * block)..<min((by + 1) * block, high) {
                        for x in (bx * block)..<min((bx + 1) * block, wide) {
                            let i = (y * wide + x) * 4 + channel
                            sum += Int(source[i]) - Int(result[i])
                            count += 1
                        }
                    }
                    difference[by * across + bx] = Float(sum) / Float(max(count, 1))
                }
            }
            for y in 0..<high {
                let fy = min(max((Float(y) + 0.5) / Float(block) - 0.5, 0), Float(down - 1))
                let y0 = Int(fy), y1 = min(y0 + 1, down - 1), wy = fy - Float(y0)
                for x in 0..<wide {
                    let fx = min(max((Float(x) + 0.5) / Float(block) - 0.5, 0), Float(across - 1))
                    let x0 = Int(fx), x1 = min(x0 + 1, across - 1), wx = fx - Float(x0)
                    let top = difference[y0 * across + x0] * (1 - wx) + difference[y0 * across + x1] * wx
                    let bottom = difference[y1 * across + x0] * (1 - wx) + difference[y1 * across + x1] * wx
                    let i = (y * wide + x) * 4 + channel
                    result[i] = UInt8(min(max(Float(result[i]) + top * (1 - wy) + bottom * wy, 0), 255).rounded())
                }
            }
        }
    }
}

/// Repeatable random noise, so the same settings give the same picture.
struct Gaussian {
    private var state: UInt64
    private var spare: Float?

    init(seed: UInt64) { state = seed }

    private mutating func uniform() -> Double {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return (Double((z ^ (z >> 31)) >> 11) + 0.5) / 9_007_199_254_740_992
    }

    mutating func next() -> Float {
        if let value = spare {
            spare = nil
            return value
        }
        let radius = (-2 * log(uniform())).squareRoot(), angle = 2 * Double.pi * uniform()
        spare = Float(radius * sin(angle))
        return Float(radius * cos(angle))
    }
}
