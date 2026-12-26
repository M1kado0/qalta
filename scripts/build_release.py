"""Package the reviewed P3 model and a static demo locally. Never upload files."""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "https://github.com/M1kado0/qalta"
WEB = ROOT / "web"
RUNTIME = WEB / "node_modules/onnxruntime-web"
NOTICES = WEB / "notices"
NOTICE_HASHES = {
    "LICENSE": "2f07c72751aed99790b8a4869cf2311df85a860b22ded05fa22803587a48922c",
    "ThirdPartyNotices.txt": "d85c5b9801c28c5cc66763e5175e97b6f502c57c73f8dac21aba69ce390daaf7",
}
MODEL = {
    "qalta.int4": "27c73f1f7a6d74e3b8ef8ae62473130a8d5e91dac5f77d3eec420e256ab6e7e4",
    "tokens.txt": "0c0b1ce949c6b2319f0971b86b36e45579e3ad0004a5ec8dd223f7e0ea653870",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def build(output):
    static = {}
    for src, dst in [
        ("LICENSE", "ORT-LICENSE.txt"),
        ("ThirdPartyNotices.txt", "ThirdPartyNotices.txt"),
    ]:
        data = (NOTICES / src).read_bytes()
        if digest(data) != NOTICE_HASHES[src]:
            raise ValueError(f"unexpected runtime notice: {src}")
        static[Path(dst)] = data
    for name in (
        "app.js",
        "capture.js",
        "resample.js",
        "worker.js",
        "recognizer.js",
        "package.js",
    ):
        static[Path(name)] = (WEB / name).read_bytes()
    dist = Path("node_modules/onnxruntime-web/dist")
    for name in (
        "ort.wasm.min.mjs",
        "ort-wasm-simd-threaded.mjs",
        "ort-wasm-simd-threaded.wasm",
    ):
        static[dist / name] = (WEB / dist / name).read_bytes()
    html = (WEB / "index.html").read_text()
    if html.count("<!-- release-notices -->") != 1:
        raise ValueError("expected one release notices placeholder")
    assets = {name: (WEB / "model" / name).read_bytes() for name in MODEL}
    if {name: digest(data) for name, data in assets.items()} != MODEL:
        raise ValueError("expected the pilot 3 model and vocabulary")
    credits = {
        name: (ROOT / name).read_bytes()
        for name in ("MODEL_CARD.md", "LICENSE", "NOTICE")
    }
    if json.loads((RUNTIME / "package.json").read_text())["version"] != "1.31.1":
        raise ValueError("run npm ci in web/ to install ONNX Runtime Web 1.31.1")
    files = {**assets, **credits}
    files["SHA256SUMS"] = "".join(
        f"{digest(data)}  {name}\n" for name, data in files.items()
    ).encode()
    output.mkdir(parents=True, exist_ok=False)
    archive = output / "qalta-0.1.0-int4.zip"
    with zipfile.ZipFile(archive, "x") as bundle:
        for name, data in files.items():
            info = zipfile.ZipInfo(name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            bundle.writestr(info, data)
    (output / "SHA256SUMS").write_text(
        f"{digest(archive.read_bytes())}  {archive.name}\n"
    )

    # Only this directory belongs on Pages. Never copy the entire web tree.
    site = output / "site"
    (site / "model").mkdir(parents=True)
    (site / ".nojekyll").touch()
    for name, data in assets.items():
        (site / "model" / name).write_bytes(data)
    for name, data in credits.items():
        (site / name).write_bytes(data)
    (site / dist).mkdir(parents=True)
    for relative, data in static.items():
        (site / relative).write_bytes(data)
    # Our own notices open as tagged pages on GitHub. The copies above stay for attribution.
    tagged = f"{SOURCE}/blob/v0.1.0"
    links = " · ".join(
        f'<a href="{url}">{text}</a>'
        for text, url in (
            ("Source code", SOURCE),
            ("Model details", f"{tagged}/MODEL_CARD.md"),
            ("License", f"{tagged}/LICENSE"),
            ("Credits", f"{tagged}/NOTICE"),
            ("Runtime license", "ORT-LICENSE.txt"),
            ("Third-party notices", "ThirdPartyNotices.txt"),
        )
    )
    page = html.replace("<!-- release-notices -->", f"<p>{links}</p>")
    (site / "index.html").write_text(page)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new local staging directory")
    build(parser.parse_args().output)
