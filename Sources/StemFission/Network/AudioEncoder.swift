//
//  AudioEncoder.swift
//  StemFission
//
//  Created by David Sherlock on 2026.
//
//  The network that listens: a transformer over patches of a mel spectrogram
//  (PupuM2D), whose every layer tells the separators what is playing.
//

import Foundation
import MLX

struct AudioEncoder {

    static let sampleRate = 24_000
    static let size = 1024
    static let hop = 240
    static let mels = 128
    /// Each token covers this many frames by this many mels.
    static let patch = (frames: 4, mels: 16)
    static let patchesPerStep = mels / patch.mels
    static let stepLength = patch.frames * hop
    static let pooled = 128
    /// The width of what the separators are told, per layer.
    static let featureWidth = patchesPerStep * pooled

    private let shape: EncoderShape
    private let resampler = Resampler.forEncoder()
    private let window = SpectrumTransform.hann(size)
    private let filters: MLXArray
    private let patchWeight: MLXArray
    private let patchBias: MLXArray
    private let patchNorm: LayerScale
    private let blocks: [Block]
    private let norm: LayerScale

    init(_ scope: WeightScope, shape: EncoderShape) throws {
        self.shape = shape
        filters = MLXArray(MelFilters.filters(bins: Self.size / 2 + 1, mels: Self.mels, sampleRate: Double(Self.sampleRate)),
                           [Self.size / 2 + 1, Self.mels])
        patchWeight = try scope["patch_embedding"].tensor("weight", shape.width, Self.patch.frames, Self.patch.mels, 1)
        patchBias = try scope["patch_embedding"].tensor("bias", shape.width)
        patchNorm = try LayerScale(scope["patch_norm"], shape.width)
        blocks = try (0..<shape.depth).map { try Block(scope["blocks"][$0], width: shape.width, heads: shape.heads) }
        norm = try LayerScale(scope["norm"], shape.width)
    }

    /// Stereo `[2, samples]` at the separators' rate, to `[1, frames, layers, featureWidth]`:
    /// one row for each of their frames that starts within the audio.
    func callAsFunction(_ audio: MLXArray) -> MLXArray {
        let frames = (audio.dim(1) + SpectrumTransform.hop - 1) / SpectrumTransform.hop
        var mono = resampler(oneChannel(audio))
        if mono.dim(1) < Self.stepLength { mono = padded(mono, widths: [0, [0, Self.stepLength - mono.dim(1)]]) }
        let features = layers(logMel(mono).asType(patchWeight.dtype))
        return layerNorm(stretched(features, to: frames), eps: 1e-5)
    }

    private func oneChannel(_ audio: MLXArray) -> MLXArray {
        guard shape.hearsLoudestChannel else { return audio.mean(axis: 0, keepDims: true) }
        let loudest = argMax((audio * audio).sum(axis: 1)).item(Int.self)
        return audio[loudest..<loudest + 1]
    }

    /// `[1, samples]` to `[1, frames, mels]`, scaled as in training.
    func logMel(_ mono: MLXArray) -> MLXArray {
        let wide = SpectrumTransform.mirrored(mono, by: (Self.size - Self.hop) / 2)
        let spectrum = rfft(SpectrumTransform.frames(wide, size: Self.size, hop: Self.hop) * window)
        let (real, imaginary) = (spectrum.realPart(), spectrum.imaginaryPart())
        let magnitude = sqrt(real * real + imaginary * imaginary + 1e-9)
        return (log(maximum(matmul(magnitude, filters), 1e-5)) + 4.089994845986366) / 2.0242277159094813
    }

    /// `[1, frames, mels]` to `[1, steps, layers, featureWidth]`.
    private func layers(_ mel: MLXArray) -> MLXArray {
        let patches = conv2d(mel.expandedDimensions(axis: -1), patchWeight, stride: [Self.patch.frames, Self.patch.mels]) + patchBias
        let steps = patches.dim(1)
        let turn = Self.turns(steps: steps, headWidth: shape.width / shape.heads)
        var x = patchNorm(patches.reshaped(1, steps * Self.patchesPerStep, shape.width))
        var features = [pool(x, steps: steps)]
        for (index, block) in blocks.enumerated() {
            x = block(x, turn: turn)
            if index == blocks.count - 1 { x = norm(x) }
            features.append(pool(x, steps: steps))
        }
        return stacked(features, axis: 2)
    }

    /// Averages each token down to `pooled` numbers and joins the tokens of a step.
    private func pool(_ x: MLXArray, steps: Int) -> MLXArray {
        x.reshaped(1, steps, Self.patchesPerStep * Self.pooled, -1).mean(axis: -1)
    }

    /// How far each token's channels are turned: half by its step, half by its mels.
    private static func turns(steps: Int, headWidth: Int) -> (cos: MLXArray, sin: MLXArray) {
        func line(_ count: Int) -> [Double] { (0..<count).map { count == 1 ? -1 : -1 + 2 * Double($0) / Double(count - 1) } }
        let quarter = headWidth / 4
        let speeds = (0..<quarter).map { Double.pi * pow(2, log2(112) * Double($0) / Double(quarter - 1)) }
        let marks = line(patchesPerStep)
        let angles = line(steps).flatMap { step in
            marks.flatMap { mark in speeds.map { step * $0 } + speeds.map { mark * $0 } }
        }
        let shape = [steps * patchesPerStep, headWidth / 2]
        return (MLXArray(angles.map { Float(Foundation.cos($0)) }, shape), MLXArray(angles.map { Float(Foundation.sin($0)) }, shape))
    }

    /// From the encoder's steps to the separators' frames, in straight lines between.
    private func stretched(_ features: MLXArray, to frames: Int) -> MLXArray {
        let last = features.dim(1) - 1
        let (left, weight) = Self.positions(frames: frames, last: last)
        let right = left.map { min($0 + 1, Int32(last)) }
        let a = features.take(MLXArray(left), axis: 1), b = features.take(MLXArray(right), axis: 1)
        return a + MLXArray(weight, [frames, 1, 1]).asType(features.dtype) * (b - a)
    }

    /// The step before each frame, and how far past it the frame is.
    static func positions(frames: Int, last: Int) -> (left: [Int32], weight: [Float]) {
        let positions = (0..<frames).map { frame in
            let sample = Double(frame * SpectrumTransform.hop) / Double(SpectrumTransform.sampleRate) * Double(sampleRate)
            return min(Double(last), max(0, (sample - Double(stepLength - 1) / 2) / Double(stepLength)))
        }
        return (positions.map { Int32($0) }, positions.map { Float($0 - $0.rounded(.down)) })
    }

    /// Attention, then a gated feed-forward layer.
    private struct Block {
        let attentionNorm: LayerScale
        let inputs: Dense
        let output: Dense
        let feedNorm: LayerScale
        let feedIn: Dense
        let feedOut: Dense
        let heads: Int

        init(_ scope: WeightScope, width: Int, heads: Int) throws {
            attentionNorm = try LayerScale(scope["attention_norm"], width)
            inputs = try Dense(scope["qkv"], width, 3 * width)
            output = try Dense(scope["attention_out"], width, width)
            feedNorm = try LayerScale(scope["feed_forward_norm"], width)
            feedIn = try Dense(scope["feed_forward_in"], width, 8 * width)
            feedOut = try Dense(scope["feed_forward_out"], 4 * width, width)
            self.heads = heads
        }

        func callAsFunction(_ x: MLXArray, turn: (cos: MLXArray, sin: MLXArray)) -> MLXArray {
            let (n, length, width) = (x.dim(0), x.dim(1), x.dim(2))
            let parts = inputs(attentionNorm(x)).reshaped(n, length, 3, heads, width / heads).transposed(2, 0, 3, 1, 4)
            let seen = scaledDotProductAttention(queries: turned(parts[0], turn), keys: turned(parts[1], turn), values: parts[2],
                                                 scale: 1 / Float(width / heads).squareRoot(), mask: nil)
            let y = x + output(seen.transposed(0, 2, 1, 3).reshaped(n, length, width))
            let halves = feedIn(feedNorm(y)).split(parts: 2, axis: -1)
            return y + feedOut(silu(halves[0]) * halves[1])
        }

        /// Turns each pair of neighbouring channels, in full precision.
        private func turned(_ x: MLXArray, _ turn: (cos: MLXArray, sin: MLXArray)) -> MLXArray {
            let pairs = x.asType(.float32).reshaped(x.dim(0), x.dim(1), x.dim(2), -1, 2)
            let (a, b) = (pairs[.ellipsis, 0], pairs[.ellipsis, 1])
            return stacked([a * turn.cos - b * turn.sin, a * turn.sin + b * turn.cos], axis: -1).reshaped(x.shape).asType(x.dtype)
        }
    }
}
