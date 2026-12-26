# Qalta v0.1.0

This pilot transcribes Kazakh speech that may contain Russian words. It runs locally on a CPU. Check the result against the audio. Do not use it to make medical decisions or create unattended clinical records.

## What the download contains

`qalta.int4` holds a streaming ONNX graph and packed weights. `tokens.txt` maps predictions to text. Keep both files together. The package needs Qalta's loader from https://github.com/M1kado0/qalta. It is not a standalone ONNX file or a training checkpoint. The browser uses greedy CTC decoding in 640 ms chunks, including for uploaded files. The model has no punctuation restoration or speaker identification.

| Asset | Bytes |
|---|---:|
| INT4 package | 7,569,984 |
| Vocabulary | 9,166 |
| Total inference assets | 7,579,150 |

The runtime and page are separate downloads. The loader expands INT4 matrices to INT8 in memory. The size above does not predict browser memory use. No VAD or external language model ships with this version.

## Training

The model is a 13.4 million parameter causal Zipformer with a CTC head. Training started from random weights on two Kaggle T4 GPUs. The pilot used 658,242 filtered training examples (1,291.55 hours) and a 1,023-piece SentencePiece BPE vocabulary plus CTC blank. The checkpoint used for export is the averaged model at step 41,900. The training log estimates 16,728 hours of cumulative exposure including repeats.

- ISSAI KSC2, revision `cececbec1049f93f34a7421552500da01971ead8`, includes synthetic training speech.
- KazMedSpeech recorded train, revision `f13aac992663931134d979a18a76842c7f2e355a`. Its separate synthetic drug-name set was excluded.

## Preliminary evaluation

KazMedSpeech recorded development split, 645 recordings. The mixed slice contains 310 recordings marked for Russian switching. Lower word error rate (WER) is better. The reference normalization is `kk-v1`.

| Inference | WER all | WER mixed |
|---|---:|---:|
| Released streaming package, JavaScript via Node WASM | 30.4% | 35.2% |
| Released streaming package, Python | 30.5% | 35.2% |
| Floating point checkpoint, whole recordings in PyTorch | 27.40% | 31.97% |

The whole-recording result uses future audio unavailable to the demo. The fixed CPU evaluation used batches of up to 200 padded seconds. On one i5-12500H WASM thread the JavaScript recogniser processed 9,612 seconds in 409.3 seconds. This excludes page loading. Python and JavaScript returned identical text on 397 of 645 clips.

These are development results on medical dialogue. There is no final Qalta test score. Rare forms and Russian words are common sources of errors. This evaluation does not establish performance on Russian-only speech. The browser processes audio on the device after downloading the assets. A first visit to the hosted page needs network access.

## License and attribution

The source code and the pilot weights (`qalta.int4` and `tokens.txt`) are released under Apache-2.0, see `LICENSE`. The weights were trained on ISSAI KSC2 and KazMedSpeech, both published under CC BY 4.0. Keep the credits in `NOTICE` when you pass the weights on. The datasets are not part of this release and keep their own terms.
