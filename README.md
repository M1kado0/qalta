# Qalta («Қалта», pocket)

*How much language can fit in 10 MB?*

A small Kazakh-first speech recogniser that also handles Russian mixed into Kazakh speech, trained from scratch.

[Browser demo](https://m1kado0.github.io/qalta/) · [v0.1.0 weights](https://github.com/M1kado0/qalta/releases/tag/v0.1.0) · [Model card](MODEL_CARD.md)

**Preliminary pilot results, 2026-12-26.** Step 41,900 on KazMedSpeech recorded dev (645 clips, 310 mixed). Qalta has no final test result yet.

| Mode | WER all | WER mixed |
|---|---:|---:|
| Whole recordings, PyTorch CPU | 27.40% | 31.97% |
| Live chunks, PyTorch CPU | 29.16% | 33.82% |
| Live chunks, INT4 package in Node WASM | 30.4% | 35.2% |

The [demo](web/README.md) uses the streaming model for both files and microphone input. Its model and tokens total 7,579,150 bytes. The size budget below includes Silero VAD, which the demo does not load yet.

## Run v0.1.0 locally

You need a checkout of the `v0.1.0` tag, Node.js with npm, and both files of the [v0.1.0 release](https://github.com/M1kado0/qalta/releases/tag/v0.1.0): `qalta-0.1.0-int4.zip` and `SHA256SUMS`. See the [model card](MODEL_CARD.md) for limitations.

From the checkout root, with both files in the current directory:

```sh
sha256sum -c SHA256SUMS
unzip -n qalta-0.1.0-int4.zip -d web/model
(cd web/model && sha256sum -c SHA256SUMS)
(cd web && npm ci --ignore-scripts)
python3 -m http.server 8765 --bind 127.0.0.1 --directory web
```

Open `http://127.0.0.1:8765/` and select a short recording. The JS demo does not need PyTorch or the training data. Do not expose this development server publicly. The separate static build includes only the files needed for distribution.

## Build a local release

After the local setup above, run `python3 scripts/build_release.py data/release/local` from the repository root. Choose a new output directory. Only `site/` inside it is intended for static hosting. Do not serve the full repository.

The source tree includes the reviewed ONNX Runtime 1.31.1 `LICENSE` and `ThirdPartyNotices.txt` in `web/notices/`. The builder checks the SHA-256 values in `scripts/build_release.py` before creating output. Compare the bundled texts with the corresponding files in the upstream `microsoft/onnxruntime` tag `v1.31.1` after normalizing whitespace. Preserve the bundled formatting to reproduce the exact hashes.

## Goals

These are targets, not results.

- Whole recogniser at most 10,000,000 bytes, uncompressed: weights, vocabulary and VAD. The WASM runtime is reported separately.
- One set of weights for live streaming and recordings, running on a CPU in the browser.
- Mixed-speech WER on KazMedSpeech test below 26.0% (minimum) and below 24.1% (strong).
- A licence that allows commercial use.

## Model

Causal Zipformer2 (from [icefall](https://github.com/k2-fsa/icefall)) with a CTC head, 13.4M parameters. Training varies the chunk size and includes whole recordings; live mode uses 640 ms chunks and 2.56 s left context. With 4-bit matrices the whole recogniser is 9,783,253 bytes: model 7,569,984, token list 9,166, Silero VAD 2,204,103. The matrices are unpacked to 8 bits when the file is loaded.

## Baselines measured so far

We selected TinyASR beam 1 after seeing the test results because the default beam dropped clips. This baseline choice was post hoc. Both scores are reported below. Qalta model selection uses dev recordings.

KazMedSpeech recorded test set, 719 clips, 2.97 h, the dataset's kk-v1 text normalisation, empty output counted as deletions.

| System | Size unpacked | WER, all | WER, code-switched (311 clips) |
|---|---:|---:|---:|
| [TinyASR](https://github.com/dkaraush/tinyasr), beam 1 | 42.2 MB + 2.2 MB VAD | 23.8 | 26.0 |
| TinyASR, default beam 4 | same | 30.2 | 31.4 |
| QuartzNet15x5 Kazakh, INT8 | 19.4 MB | 38.2 | 40.8 |
| Vosk small kk 0.42 | 107.0 MB | 37.6 | 41.7 |

KazMedSpeech is medical speech only. A second test domain is needed before any general claim.

## Layout

- `qalta/`: model, features, data loading, training. `qalta/zipformer/` is copied from icefall.
- `scripts/prepare_data.py`: packs the corpora into FLAC shards and trains the BPE tokenizer.
- `scripts/build_kaggle.py`: builds the Kaggle training script.
- `scripts/export.py`: exports a checkpoint as a streaming ONNX graph, quantizes it, and reports size and dev WER.
- `scripts/evaluate.py`: dev WER of a checkpoint, in live chunks and on whole recordings.
- `web/`: the recognizer in the browser, for files and the microphone (`web/README.md`).

## Compare checkpoints on CPU

Use Python 3.12 and `python -m pip install -r requirements.txt` in an isolated environment. These are direct versions from the local evaluation machine. The ZIP contains inference assets only. These commands require trusted PyTorch training checkpoints and the same prepared `data/shards` for both runs. Use a new output directory per checkpoint.

```sh
OMP_NUM_THREADS=4 python -m scripts.benchmark --checkpoint first.pt --out data/bench/first
OMP_NUM_THREADS=4 python -m scripts.benchmark --checkpoint second.pt --out data/bench/second \
  --baseline data/bench/first/predictions.jsonl
```

The benchmark uses averaged weights and batches capped at 200 padded seconds. It decodes all 645 KazMedSpeech dev clips before selecting the 310 mixed clips. KSC2 uses the pilot's 500-clip dev sample. The pilot index omitted 2,426 dev and 2,618 test `tv_news` rows due to doubled file extensions. The corrected parser includes them. To preserve historical comparisons, the 500-clip sampler still excludes `tv_news`. This sample does not measure performance on the entire KSC2 dev split. Rescoring requires a new output directory. The command refuses to overwrite a prior run. Keep predictions local because they contain reference transcripts.

```sh
python -m scripts.benchmark --predictions data/bench/second/predictions.jsonl \
  --baseline data/bench/first/predictions.jsonl --out data/bench/second-rescored
```

- `metrics.json` reports corpus WER and CER with spaces. Negative WER deltas favor the new checkpoint. The 95% intervals resample clips 2,000 times with the same draws for both models. They do not account for shared speakers or training seeds.
- `error_analysis.json` counts word edits and reference misses. Rare forms occur one to five times in retained training text. Letter groups are spelling heuristics. A word containing both marker sets goes into the Kazakh-letter group. Optional `--roots roots.json` accepts reviewed pairs such as `{"пациенттерге": "пациент"}`. A wrong word that keeps the stem prefix counts as an ending error.
- `run.json` records the prediction file digest and evaluation settings. Decoding records the checkpoint path and SHA-256. Rescoring checks the prediction digest and labels an inherited step as `source_report`. This check does not authenticate the reported step. Unknown steps remain null. `roots` and `baseline_input` identify optional inputs by path and SHA-256.

## Pilot checkpoint transition

P2 used `--pack-cap 0 --max-seconds 800`. P3 resumed P2 at step 30,600 with `--pack-cap 736 --max-seconds 800` on the same two ranks and the same ordered training rows. The trainer finishes a partial epoch using the saved `pack_cap` before applying the requested cap. A legacy checkpoint without that field is assumed to use P2's original plan. Keep `--max-seconds` unchanged. This assumption does not cover untagged checkpoints produced with other samplers.

At epoch 9, position 1,477 per rank, P3 completed the remaining 1,759 original batches per rank. It switched to packing by augmented duration at epoch 10. The CPU check verifies batch order. It does not guarantee identical stochastic augmentations or final weights.

## Preview a training mixture

```sh
python -m scripts.check_balance --kazmed 0.25 --seed 1234
```

The CPU preview compares a natural epoch with a mixture sampled by original audio duration. Each source is shuffled without replacement before repeats. Both plans use two ranks with equal step counts. The planner splits batches as needed to retain every sampled occurrence. `--russian` requires training rows explicitly tagged `russian`. No external Russian corpus is bundled. The preview leaves the active trainer unchanged.

## Data

No audio is stored in this repository.

- [Kazakh Speech Corpus 2](https://huggingface.co/datasets/issai/Kazakh_Speech_Corpus_2). Our product uses ISSAI Kazakh Speech Corpus 2 (https://doi.org/10.48342/m90y-aj02), which is available under a Creative Commons Attribution 4.0 International License.
- [KazMedSpeech](https://huggingface.co/datasets/NU-UWaterloo-MedAI/KazMedSpeech), CC BY 4.0.

## Licence

The code and the pilot weights are under the Apache License 2.0, see [LICENSE](LICENSE). The training datasets keep their own CC BY 4.0 terms. Keep the credits in [NOTICE](NOTICE) when you pass the weights on.
