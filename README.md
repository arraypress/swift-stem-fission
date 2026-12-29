# swift-stem-fission

A song taken apart into **vocals, drums, bass and everything else**, on your Mac's GPU. A native Swift
port of Meta's [Stem Fission](https://github.com/facebookresearch/stem-fission), on MLX: no Python,
no server, no key.

```swift
import StemFission

let separator = try FissionSeparator(.small, folder: weights)
let song = try await separator.separate(contentsOf: url)
song["vocals"]          // [left, right], at the song's own rate and exactly its length
```

The command-line tool on top of it is `stems --model fission-small`.

## The models

| | Meta's name | Makes | Parameters | Download | Peak memory |
|---|---|---|---|---|---|
| `.small` | `v1-Small` | vocals, drums, bass, other | 444M | 887 MB | 2.6 GB |
| `.large` | `v1-Large` | vocals, drums, bass, other | 1034M | 2.1 GB | 5.7 GB |
| `.dereverb` | `dereverb-v1-Large` | vocals, reverb, from an isolated vocal | 909M | 1.8 GB | 5.5 GB |

`other` in the large model, and `reverb`, are the input minus the other stems, so those sum back to it
exactly. The small model makes all four itself, and they only nearly do.

The weights are at [arraypress/stems-fission](https://huggingface.co/arraypress/stems-fission): a folder
for each model, holding `FissionModel.fileNames`. `Tools/convert_weights.py` makes them from Meta's own.

## What can be chosen

Everything Meta's code lets you choose. Leave it out for Meta's own choice.

```swift
let options = FissionOptions(stems: ["vocals"], quality: .high)
let separator = try FissionSeparator(.large, folder: weights, options: options)
```

| Option | What it does |
|---|---|
| `stems` | Only these. The large model has a network for each of vocals, drums and bass and runs only those asked for; its `other` needs all three |
| `quality` | `.medium`: one pass, every moment covered by two chunks. `.high`: three passes (large only). `.highest`: and four chunks. Small defaults to medium, the others to highest |
| `passes` | 1 to 12, instead of the quality's. Only the large model refines; it was trained for three, and more repeat the third |
| `overlap` | 1 to 16 chunks over each moment, instead of the quality's |
| `precision` | `.half` (the default) or `.full`, for a difference far below hearing |

## Checked against Meta's code

The same audio through Meta's PyTorch in 32-bit floats, and through this port as it ships. Decibels are
how far the difference lies below the stem.

| What | Match |
|---|---|
| small, one 8-second chunk | drums 58.8, bass 58.1, other 56.8, vocals 60.6 dB |
| large, one chunk, vocals, one pass | 60.2 dB |
| large, the same after three passes | 61.8 dB |
| dereverb, one chunk | 55.5 dB |
| small, a 14-second clip at 48 kHz (resampling, chunks and fades) | 59.8 dB |
| dereverb, the same clip | 58.9 dB |

`Tools/reference.py` makes the references and `ParityTests` holds the port to them.

## Work and memory

The large model works through every chunk once for each stem and each pass. At its default, `.highest`, that
is six times the work of `.medium`; asking for one stem is a third of it. The small model is far lighter.

The attention over a frame's 1,025 frequencies is worked out a hundred frames at a time. Frames do not
see each other there, so the answer is the same, and it is why this needs less than half the memory of
a straight port.

## Licence

MIT. Derived from Meta's code (MIT, `LICENSES/STEM-FISSION-LICENSE.txt`). The weights are Meta's, MIT;
their audio encoder is derived from [PupuM2D](https://github.com/sizigi/PupuM2D), also MIT
(`LICENSES/PUPUM2D-LICENSE.txt`).

> R. Dunn, L. Polisi, Z. Qian, J. Cheng, G.-P. Yang. *Stem Fission: Source Separation Using Pre-learned
> Embeddings.* 2026. [arXiv:2612.27694](https://arxiv.org/abs/2612.27694)
