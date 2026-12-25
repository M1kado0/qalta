# Qalta in the browser

A page that recognizes a file or the microphone on the CPU. The text grows while the audio comes in, and the audio stays on the device.

## Run

From the repository root:

```sh
python scripts/export.py --checkpoint last.pt --data data/shards --out export
mkdir -p web/model && cp export/qalta.int8.onnx export/tokens.txt web/model/
cd web && npm install && python3 -m http.server 8765 --bind 127.0.0.1
```

Then open http://127.0.0.1:8765/.

The page runs the INT8 graph (15.6 MB). The 10 MB INT4 package of `scripts/export.py` has no browser loader yet, and the demo has no voice activity detector.

## Check

`npm test` covers the features (against values from `qalta/features.py`), token decoding, chunking and the resampler.

To compare the page's recognizer with the Python one on real dev clips, from the repository root:

```sh
python web/test/fixtures.py --data data/shards --export export
cd web && node check.mjs ../export/qalta.int8.onnx ../export/tokens.txt ../data/web-check
```

The fp32 graph gives the same text in both. The INT8 graph differs by a few letters, because the integer kernels of ONNX Runtime are not the same in WebAssembly and in native code.
