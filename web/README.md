# Qalta in the browser

A page that recognizes a file or the microphone on the CPU. The text grows while the audio comes in, and the audio stays on the device.

## Run

With the pilot weight archive, use the [root quickstart](../README.md#run-v010-locally). Only use the following export path if you have a trusted training checkpoint and the prepared data. From the repository root:

```sh
python scripts/export.py --checkpoint last.pt --data data/shards --out export
mkdir -p web/model && cp export/qalta.int4 export/tokens.txt web/model/
cd web && npm ci --ignore-scripts && python3 -m http.server 8765 --bind 127.0.0.1
```

Then open http://127.0.0.1:8765/.

The page loads the package of `scripts/export.py` (7.6 MB, format in `qalta/package.py`): matrices are stored in 4 bits and `web/package.js` unpacks them to 8 bits. The demo has no voice activity detector.

## Check

`npm test` covers the features (against values from `qalta/features.py`), token decoding, chunking, the resampler and unpacking the package (against `qalta/package.py`).

`web/playwright/input-race.js` checks in a real browser that the page accepts one input at a time and closes the microphone and audio contexts. It uses a synthetic stream, and `npm test` does not run it. With the page served on port 8765 as above, from the repository root:

```sh
playwright-cli open http://127.0.0.1:8765/
playwright-cli run-code --filename=web/playwright/input-race.js  # expect ["ended","closed","closed"]
```

To compare the page's recognizer with the Python one on real dev clips (identical texts, and the WER of both), from the repository root:

```sh
python web/test/fixtures.py --data data/shards --export export --clips 645
cd web && node check.mjs ../export/qalta.int4 ../export/tokens.txt ../data/web-check
```

At step 41,900 the INT4 package produced identical transcripts on 397 of 645 KazMedSpeech dev clips in Node WASM and Python. Overall WER was 30.4% in JavaScript and 30.5% in Python. Mixed WER was 35.2% in both. One WASM thread processed 9,612 seconds of audio in 409.3 seconds on an i5-12500H. This measures the recogniser outside the browser UI. The cause of the transcript differences remains open.
