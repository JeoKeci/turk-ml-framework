# Gerçek film yorumları (duygu analizi)

Bu klasörde yalnız bu açıklama tutulur. Verinin kendisi depoda **yoktur**; kaynağından iner:

```bash
python3 scripts/duygu_film_indir.py   # yaklaşık 30 MB, yalnız Python 3.8+ gerekir
turk run examples/duygu_film.turk
```

## Kaynak ve lisans

| | |
|---|---|
| Veri seti | [SentiTurca](https://huggingface.co/datasets/turkish-nlp-suite/SentiTurca), `movies` bölümü |
| Makale | [arXiv:2512.22100](https://arxiv.org/abs/2512.22100) |
| Sabit sürüm | `1c60b26c0a2ec776b7fd7f9deba7f9f84cd296b8` |
| Lisans | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/deed.tr) |

Veri TÜRK'ün MIT lisansı kapsamında değildir. Veriyi ya da ondan türettiğiniz bir veri setini
paylaşırsanız kaynağı belirtmeniz ve aynı lisansı kullanmanız gerekir.

Betik inen her dosyanın boyutunu ve özetini denetler; tutmazsa CSV yazmadan durur. Beklenen değerler
[`scripts/duygu_film_indir.py`](../../scripts/duygu_film_indir.py) içindedir.

## Dosyalar

| Dosya | Yorum | Olumlu | Ne için |
|---|---:|---:|---|
| `egitim.csv` | 60.409 | %72,6 | Eğitim |
| `dogrulama.csv` | 8.905 | %70,9 | Ayar seçimi |
| `test.csv` | 8.934 | %71,0 | Yalnız sonucu bildirmek |

Sütunlar: `metin`, `etiket` (`olumlu` / `olumsuz`). Bölmeler kaynaktaki gibidir. Yapılan tek
dönüşüm: etiket `1` → `olumlu`, `0` → `olumsuz`; art arda boşluk ve satır sonları tek boşluğa iner.

## Sonuç

Test kümesi, TÜRK satırı üç koşunun (tohum 42, 1, 7) ortalaması, 22 Aralık 2026:

| Yöntem | Doğruluk | Dengeli doğruluk | F1 (olumlu) |
|---|---:|---:|---:|
| Hep «olumlu» demek | %71,0 | %50,0 | 0,830 |
| **TÜRK**: gömme + LSTM ([örnek](../../examples/duygu_film.turk)) | **%83,5** | **%78,3** | **0,886** |
| TF-IDF + lojistik regresyon (scikit-learn) | %85,0 | %78,4 | 0,899 |
| BERTurk (veri setinin sayfasında bildirilen) | %87,4 | – | 0,913 |

- Yorumların %71'i olumlu olduğu için doğruluk tek başına yanıltır. *Dengeli doğruluk*, iki sınıfın
  doğruluklarının ortalamasıdır.
- TÜRK modeli olumlu yorumların %90,7'sini, olumsuzların %65,9'unu doğru bildi. Olumsuz yorumlarda
  belirgin biçimde daha zayıftır.
- Model basit bir klasik yöntemi geçmedi. Bu örnek bir rekor değil, baştan sona `.turk` ile gerçek
  Türkçe metinde eğitimin ölçülmüş sonucudur.
- Ayarlar sekiz deneme arasından doğrulama kümesiyle seçildi. Üç koşu 4 çekirdekli Linux makinede
  aynı anda çalışırken her biri yaklaşık 6,5 dakika sürdü.

## Bilinen kusurlar

- Yorumlar film sitelerinden toplanmıştır: yazım hataları, argo, küfür ve filmin sonunu açık eden
  metinler içerir.
- Etiketler yorumun metninden değil, verilen puandan gelir. Puanla metin çelişebilir.
- Doğrulamadaki 17, testteki 13 yorum eğitim kümesinde de geçer. Kaynağa sadık kalmak için
  çıkarılmadı.
- Model film yorumlarıyla eğitilir; başka konularda aynı doğruluğu beklemeyin.
