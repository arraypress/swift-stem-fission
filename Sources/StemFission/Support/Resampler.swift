//
//  Resampler.swift
//  StemFission
//
//  Created by David Sherlock on 2026.
//
//  Windowed-sinc resampling with torchaudio's arithmetic, so the networks hear
//  exactly what they were trained on.
//

import Foundation
import MLX

struct Resampler {

    /// The window over the sinc.
    enum Window {
        case hann
        case kaiser(beta: Double)
    }

    let from: Int
    let to: Int
    private let half: Int
    private let kernel: MLXArray

    /// - Parameters:
    ///   - zeros: How many of the sinc's zero crossings are kept each side.
    ///   - rolloff: Where the filter cuts, as a part of the lower Nyquist frequency.
    init(from source: Int, to target: Int, zeros: Int, rolloff: Double, window: Window) {
        let divisor = Self.commonDivisor(source, target)
        (from, to) = (source / divisor, target / divisor)
        let base = Double(min(from, to)) * rolloff
        half = Int((Double(zeros * from) / base).rounded(.up))
        let values = Self.taps(from: from, to: to, half: half, base: base, zeros: Double(zeros), window: window)
        kernel = MLXArray(values, [to, 2 * half + from, 1])
    }

    /// What the encoder hears through.
    static func forEncoder() -> Resampler {
        Resampler(from: SpectrumTransform.sampleRate, to: AudioEncoder.sampleRate, zeros: 6, rolloff: 0.99, window: .hann)
    }

    /// To and from a song's own rate.
    static func forSongs(from source: Int, to target: Int) -> Resampler {
        Resampler(from: source, to: target, zeros: 64, rolloff: 0.95, window: .kaiser(beta: 14.77))
    }

    /// `[channels, samples]` at the new rate.
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let count = x.dim(1)
        let wide = padded(x.expandedDimensions(axis: -1), widths: [0, [half, half + from], 0])
        let out = conv1d(wide, kernel, stride: from).reshaped(x.dim(0), -1)
        return out[0..., 0..<((to * count + from - 1) / from)]
    }

    private static func taps(from: Int, to: Int, half: Int, base: Double, zeros: Double, window: Window) -> [Float] {
        (0..<to).flatMap { phase in
            (-half..<half + from).map { i in
                let t = min(zeros, max(-zeros, (Double(i) / Double(from) - Double(phase) / Double(to)) * base))
                let shape = switch window {
                case .hann: pow(cos(t * .pi / zeros / 2), 2)
                case .kaiser(let beta): bessel(beta * (1 - (t / zeros) * (t / zeros)).squareRoot()) / bessel(beta)
                }
                let sinc = t == 0 ? 1 : sin(t * .pi) / (t * .pi)
                return Float(sinc * shape * base / Double(from))
            }
        }
    }

    /// The modified Bessel function of order zero.
    static func bessel(_ x: Double) -> Double {
        var sum = 1.0, term = 1.0, k = 1.0
        while term > sum * 1e-17 {
            term *= (x / 2 / k) * (x / 2 / k)
            sum += term
            k += 1
        }
        return sum
    }

    static func commonDivisor(_ a: Int, _ b: Int) -> Int { b == 0 ? a : commonDivisor(b, a % b) }
}
