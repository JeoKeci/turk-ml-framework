"""duygu_film_indir.py denetimleri; ağ gerekmez.

Çalıştır: python3 -m unittest discover -s scripts
"""

import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import duygu_film_indir as d


def jsonl(*kayitlar):
    return "\n".join(json.dumps(k, ensure_ascii=False) for k in kayitlar).encode("utf-8")


class DogrulaTesti(unittest.TestCase):
    def test_iki_ozet_turu_de_kabul_edilir(self):
        veri = b"deneme"
        d.dogrula("a", veri, 6, hashlib.sha256(veri).hexdigest())
        # `printf deneme | git hash-object --stdin`
        d.dogrula("a", veri, 6, "1b68d0a8f786643542427f12ba5dc8af3f16d271")

    def test_bozuk_ya_da_yarim_dosya_reddedilir(self):
        ozet = hashlib.sha256(b"deneme").hexdigest()
        for veri in (b"denem", b"denemf"):
            with self.assertRaises(d.VeriHatasi):
                d.dogrula("a", veri, 6, ozet)


class SatirlarTesti(unittest.TestCase):
    def test_etiket_ve_bosluklar(self):
        veri = jsonl(
            {"text": "çok\n güzel\u2028film", "label": "1"},
            {"text": "  ", "label": "1"},
            {"text": "kötü, \"sıkıcı\"", "label": 0},
        )
        self.assertEqual(
            d.satirlar("a", veri),
            [("çok güzel film", "olumlu"), ('kötü, "sıkıcı"', "olumsuz")],
        )

    def test_bilinmeyen_etiket_durdurur(self):
        with self.assertRaisesRegex(d.VeriHatasi, "satır 1"):
            d.satirlar("a", jsonl({"text": "film", "label": "2"}))

    def test_yazilan_csv_geri_okunur(self):
        kayitlar = [('kötü, "sıkıcı"', "olumsuz"), ("güzel", "olumlu")]
        with tempfile.TemporaryDirectory() as k:
            yol = Path(k) / "a.csv"
            d.yaz(yol, kayitlar)
            with open(yol, encoding="utf-8", newline="") as f:
                okunan = list(csv.reader(f))
            self.assertEqual([p.name for p in Path(k).iterdir()], ["a.csv"])
        self.assertEqual(okunan, [["metin", "etiket"], *map(list, kayitlar)])


if __name__ == "__main__":
    unittest.main()
