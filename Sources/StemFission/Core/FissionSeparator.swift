//
//  FissionSeparator.swift
//  StemFission
//
//  Created by David Sherlock on 2026.
//
//  Meta's Stem Fission on the GPU: a native port of
//  github.com/facebookresearch/stem-fission (MIT; LICENSES/STEM-FISSION-LICENSE.txt).
//

import Foundation
import MLX

/// Takes songs apart.
///
/// ```swift
/// let separator = try FissionSeparator(.small, folder: weights)
/// let song = try await separator.separate([left, right], sampleRate: 44_100)
/// song["vocals"]      // [left, right]
/// ```
///
/// Songs may be mono or stereo, at any rate; stems come back in stereo, at
/// the song's rate and exactly its length.
public actor FissionSeparator {

    public nonisolated let model: FissionModel
    /// The stems it makes, in the model's order.
    public nonisolated let stems: [String]
    /// Refinement passes over each chunk; 1 for a model that answers once.
    public nonisolated let passes: Int
    /// How many chunks cover each moment.
    public nonisolated let overlap: Int

    private let encoder: AudioEncoder
    private let networks: [(stems: [String], separator: Separator)]

    /// - Parameters:
    ///   - model: Which model.
    ///   - folder: Where its files are (``FissionModel/fileNames``).
    ///   - options: What to make and how; Meta's own choices unless told otherwise.
    /// - Throws: ``FissionError``.
    public init(_ model: FissionModel, folder: URL, options: FissionOptions = FissionOptions()) throws {
        let wanted = options.stems ?? model.stems, quality = options.quality ?? model.defaultQuality
        if let unknown = wanted.first(where: { !model.stems.contains($0) }) {
            throw FissionError.unknownStem(unknown, known: model.stems)
        }
        let passes = options.passes ?? quality.passes, overlap = options.overlap ?? quality.overlap
        guard !wanted.isEmpty else { throw FissionError.badOption("no stems were asked for") }
        guard FissionOptions.passRange.contains(passes) else { throw FissionError.badOption("passes is \(FissionOptions.passRange.lowerBound) to \(FissionOptions.passRange.upperBound)") }
        guard FissionOptions.overlapRange.contains(overlap) else { throw FissionError.badOption("overlap is \(FissionOptions.overlapRange.lowerBound) to \(FissionOptions.overlapRange.upperBound)") }
        self.model = model
        self.stems = model.stems.filter(wanted.contains)
        self.passes = model.refines ? passes : 1
        self.overlap = overlap
        let type: DType = options.precision == .full ? .float32 : .float16
        encoder = try AudioEncoder(WeightScope(contentsOf: folder.appendingPathComponent("encoder.safetensors"), type: type), shape: model.encoder)
        networks = try Self.needed(model, for: wanted).map { network in
            let scope = try WeightScope(contentsOf: folder.appendingPathComponent(network.file + ".safetensors"), type: type)
            return (network.stems, try Separator(scope, shape: model.shape, features: model.encoder.depth + 1))
        }
    }

    /// The networks that have to run to make `stems`.
    static func needed(_ model: FissionModel, for stems: [String]) -> [(file: String, stems: [String])] {
        model.networks.filter { network in
            model.residual.map(stems.contains) == true || network.stems.contains(where: stems.contains)
        }
    }

    /// Takes the song in an audio file apart: ``separate(_:sampleRate:progress:)``.
    public func separate(contentsOf url: URL, progress: (@Sendable (Double) -> Void)? = nil) async throws -> FissionStems {
        let (channels, sampleRate) = try AudioFileReader.read(url)
        return try await separate(channels, sampleRate: sampleRate, progress: progress)
    }

    /// Takes a song apart.
    ///
    /// - Parameters:
    ///   - channels: One or two channels of equal length.
    ///   - progress: Called with how much is done, 0 to 1.
    /// - Throws: ``FissionError/badAudio``, or `CancellationError`.
    public func separate(_ channels: [[Float]], sampleRate: Double,
                         progress: (@Sendable (Double) -> Void)? = nil) async throws -> FissionStems {
        guard (1...2).contains(channels.count), let count = channels.first?.count, count > 0,
              channels.allSatisfy({ $0.count == count }), sampleRate >= 1 else { throw FissionError.badAudio }
        // Freed buffers are handed back rather than hoarded.
        let cacheLimit = Memory.cacheLimit
        Memory.cacheLimit = 1 << 30
        defer {
            Memory.cacheLimit = cacheLimit
            Memory.clearCache()
        }
        let song = channels.count == 2 ? channels : [channels[0], channels[0]]
        let rate = Int(sampleRate.rounded())
        var found = try separateAtModelRate(Self.resampled(song, from: rate, to: SpectrumTransform.sampleRate), progress: progress)
        for (name, stem) in found {
            found[name] = Self.resampled(stem, from: SpectrumTransform.sampleRate, to: rate).map {
                Array($0.prefix(count)) + [Float](repeating: 0, count: max(0, count - $0.count))
            }
        }
        if let residual = model.residual, stems.contains(residual) {
            found[residual] = song.indices.map { side in
                found.values.reduce(song[side]) { rest, stem in zip(rest, stem[side]).map { $0 - $1 } }
            }
        }
        return FissionStems(stems: stems.map { .init(name: $0, channels: found[$0] ?? []) }, sampleRate: sampleRate)
    }

    /// Hands back the memory of separators that have gone.
    ///
    /// MLX keeps what a separator's weights took, up to 2 GB, in case it is wanted again. Call this
    /// after letting go of one, in an app that will carry on without it.
    public static func releaseMemory() {
        Memory.clearCache()
    }

    private static func resampled(_ channels: [[Float]], from source: Int, to target: Int) -> [[Float]] {
        guard source != target else { return channels }
        let resampler = Resampler.forSongs(from: source, to: target)
        return channels.map { resampler(MLXArray($0, [1, $0.count])).asArray(Float.self) }
    }

    private func separateAtModelRate(_ song: [[Float]], progress: (@Sendable (Double) -> Void)?) throws -> [String: [[Float]]] {
        let samples = song[0].count
        let plan = ChunkPlan(samples: samples, overlap: overlap, extendsEdges: model.extendsEdges)
        let long = song.map { ChunkPlan.mirrored($0, by: plan.padding) }, end = long[0].count
        let names = networks.flatMap(\.stems)
        var sums = names.map { _ in [[Float]](repeating: [Float](repeating: 0, count: end), count: 2) }
        var weight = [Float](repeating: 0, count: end)
        let total = plan.starts.count * networks.count * passes
        var done = 0

        for start in plan.starts {
            let stop = min(start + ChunkPlan.length, end), length = stop - start
            let window = ChunkPlan.window(length, isFirst: start == 0, isLast: stop == end, fades: overlap > 1)
            let estimates = try chunk(long.map { Array($0[start..<stop]) }) {
                done += 1
                progress?(Double(done) / Double(total))
                try Task.checkCancellation()
            }
            for (stem, estimate) in estimates.enumerated() {
                for side in 0..<2 {
                    for i in 0..<length { sums[stem][side][start + i] += estimate[side][i] * window[i] }
                }
            }
            for i in 0..<length { weight[start + i] += window[i] }
        }
        let kept = plan.padding..<plan.padding + samples
        return Dictionary(uniqueKeysWithValues: zip(names, sums).map { name, sides in
            (name, sides.map { side in kept.map { side[$0] / weight[$0] } })
        })
    }

    /// One chunk of up to eight seconds: every network's stems, in order, each `[side][sample]`.
    func chunk(_ sides: [[Float]], onPass: () throws -> Void = {}) throws -> [[[Float]]] {
        let length = sides[0].count, missing = ChunkPlan.length - length
        let audio = MLXArray(sides[0] + sides[1], [2, length])
        let features = encoder(audio)
        eval(features)
        let full = if missing > 0 {
            // A nearly full chunk is mirrored to length; a short one is followed by silence.
            model.extendsEdges && length > ChunkPlan.length / 2
                ? SpectrumTransform.mirrored(audio, by: missing)[0..., missing...]
                : padded(audio, widths: [0, [0, missing]])
        } else { audio }
        return try networks.flatMap { network in
            let answer = try network.separator(full, features: features, passes: passes, onPass: onPass)
            return network.stems.indices.map { stem in
                (0..<2).map { side in answer[stem, side, 0..<length].asArray(Float.self) }
            }
        }
    }
}
