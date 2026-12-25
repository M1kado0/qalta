# Qalta in the browser

A page that recognizes a file or the microphone on the CPU. The text grows while the audio comes in, and the audio stays on the device.

## Run

From the repository root:

```sh
python scripts/export.py --checkpoint last.pt --data data/shards --out export
mkdir -p web/model && cp export/qalta.int4 export/tokens.txt web/model/
cd web && npm install && python3 -m http.server 8765 --bind 127.0.0.1
```

Then open http://127.0.0.1:8765/.

The page loads the package of `scripts/export.py` (7.6 MB, format in `qalta/package.py`): matrices are stored in 4 bits and `web/package.js` unpacks them to 8 bits. The demo has no voice activity detector.

## Check

`npm test` covers the features (against values from `qalta/features.py`), token decoding, chunking, the resampler and unpacking the package (against `qalta/package.py`).

To compare the page's recognizer with the Python one on real dev clips (identical texts, and the WER of both), from the repository root:

```sh
python web/test/fixtures.py --data data/shards --export export
cd web && node check.mjs ../export/qalta.int4 ../export/tokens.txt ../data/web-check
```

With fp32 weights (`--precision fp32`) both give the same text on 30 of 30 dev clips. With the 8-bit arithmetic of the package, at training step 9940, 368 of all 645 dev clips (`--clips 645`) give exactly the same text and WER is nearly the same: 44.0 in JavaScript, 44.1 in Python. Why the other texts differ is not checked.
