"""TÜRK'ün yazdığı .onnx dosyalarını ONNX denetleyicisi ve ONNX Runtime ile doğrular.

Kullanım:
    ONNX_DOGRULAMA_DIZIN=/tmp/onnx cargo test --test onnx_gercek
    python scripts/onnx_dogrula.py /tmp/onnx

Her `ad.onnx` için yanındaki `ad.json` dosyasındaki girdiyle çalıştırır ve
çıktıyı TÜRK'ün kendi tahminiyle (`beklenen`) karşılaştırır.
"""

import json
import pathlib
import sys

import numpy as np
import onnx
import onnxruntime as ort


def main() -> int:
    dizin = pathlib.Path(sys.argv[1])
    dosyalar = sorted(dizin.glob("*.onnx"))
    if not dosyalar:
        print(f"{dizin} içinde .onnx dosyası yok", file=sys.stderr)
        return 1
    hata = 0
    for yol in dosyalar:
        model = onnx.load(str(yol))
        onnx.checker.check_model(model, full_check=True)
        veri = json.loads(yol.with_suffix(".json").read_text(encoding="utf-8"))
        x = np.asarray(veri["girdi"], dtype=np.float32)
        beklenen = np.asarray(veri["beklenen"], dtype=np.float64)
        oturum = ort.InferenceSession(str(yol), providers=["CPUExecutionProvider"])
        (cikti,) = oturum.run(["cikti"], {"girdi": x})
        fark = float(np.max(np.abs(cikti - beklenen)))
        tamam = np.allclose(cikti, beklenen, rtol=1e-4, atol=1e-5)
        print(f"{'✓' if tamam else '✗'} {yol.name}: en büyük fark {fark:.2e}")
        hata += not tamam
    return 1 if hata else 0


if __name__ == "__main__":
    sys.exit(main())
