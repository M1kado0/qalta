# Qalta («Қалта», pocket)

*How much language can fit in 10 MB?*

A small Kazakh-first speech recogniser that also handles Russian mixed into Kazakh speech, trained from scratch.

**Status: in progress.** The preliminary training run is still going on, so no accuracy result is reported yet.

## Goals

These are targets, not results.

- Whole recogniser at most 10,000,000 bytes, uncompressed: weights, vocabulary and VAD. The WASM runtime is reported separately.
- One set of weights for live streaming and recordings, running on a CPU in the browser.
- Mixed-speech WER on KazMedSpeech test below 26.0% (minimum) and below 24.1% (strong).
- A licence that allows commercial use.

## Model

Causal Zipformer2 (from [icefall](https://github.com/k2-fsa/icefall)) with a CTC head, 13.4M parameters. Training varies the chunk size and includes whole recordings; live mode uses 640 ms chunks and 2.56 s left context. With 4-bit matrices the whole recogniser is 9,783,253 bytes: model 7,569,984, token list 9,166, Silero VAD 2,204,103. The matrices are unpacked to 8 bits when the file is loaded.

## Baselines measured so far

KazMedSpeech recorded test set, 719 clips, 2.97 h, the dataset's kk-v1 text normalisation, empty output counted as deletions.

| System | Size unpacked | WER, all | WER, code-switched (311 clips) |
|---|---:|---:|---:|
| [TinyASR](https://github.com/dkaraush/tinyasr), beam 1 | 42.2 MB + 2.2 MB VAD | 23.8 | 26.0 |
| TinyASR, default beam 4 | same | 30.2 | 31.4 |
| QuartzNet15x5 Kazakh, INT8 | 19.4 MB | 38.2 | 40.8 |
| Vosk small kk 0.42 | 107.0 MB | 37.7 | 41.7 |

KazMedSpeech is medical speech only. A second test domain is needed before any general claim.

## Layout

- `qalta/`: model, features, data loading, training. `qalta/zipformer/` is copied from icefall.
- `scripts/prepare_data.py`: packs the corpora into FLAC shards and trains the BPE tokenizer.
- `scripts/build_kaggle.py`: builds the Kaggle training script.
- `scripts/export.py`: exports a checkpoint as a streaming ONNX graph, quantizes it, and reports size and dev WER.
- `scripts/evaluate.py`: dev WER of a checkpoint, in live chunks and on whole recordings.
- `web/`: the recognizer in the browser, for files and the microphone (`web/README.md`).

## Data

No audio is stored in this repository.

- [Kazakh Speech Corpus 2](https://huggingface.co/datasets/issai/Kazakh_Speech_Corpus_2). Our product uses ISSAI Kazakh Speech Corpus 2 (https://doi.org/10.48342/m90y-aj02), which is available under a Creative Commons Attribution 4.0 International License.
- [KazMedSpeech](https://huggingface.co/datasets/NU-UWaterloo-MedAI/KazMedSpeech), CC BY 4.0.

## Licence

Apache License 2.0, see [LICENSE](LICENSE).
