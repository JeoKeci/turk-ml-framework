# Taslak örnekler — henüz çalışmaz

Bu klasördeki `.turk` dosyaları TÜRK dilinin **planlanan** blok model sözdizimini
(`Model X { ... }`, `Veri x = Veri_Yukle(...)`, `egitim.x`) ve henüz bulunmayan
özellikleri (NPZ veri, transfer öğrenme) kullanır. Yorumlayıcı
bunları bugün çalıştıramaz; CI'daki `turk check` denetimi bu klasörü atlar.
Değer tabanlı `Model(Katman.Giris(...), ...)` sözdizimi 0.7.1'den beri çalışır
(bkz. `examples/model_degeri.turk`).

Bunlar yol haritasının hedefleridir:

| Dosya | Gereken |
|-------|---------|
| `turk_cnn_goruntu.turk`, `cifar10_siniflandirici.turk` | Blok sözdizimi, NPZ veri yükleyici |
| `mnist_siniflandirici.turk` | Blok sözdizimi (çalışan karşılığı: `examples/turk_mnist.turk`) |
| `turk_duygu_analizi.turk`, `duygu_analizi.turk` | Blok sözdizimi (çalışan karşılığı: `examples/duygu_analizi.turk`) |
| `transformer_siniflandirici.turk` | Blok sözdizimi, `TransformerEncoder` bloğu (çalışan karşılığı: `examples/transformer_siniflandirici.turk`) |
| `mobilenet_transfer.turk` | Önceden eğitilmiş ağırlıklar, transfer öğrenme |

Bugün çalışan sözdizimi için [docs/dil_referansi.md](../../docs/dil_referansi.md)
ve `examples/*.turk` dosyalarına bakın. Bir taslağı çalışır hale getirdiğinizde
dosyayı `examples/` altına taşıyın; CI onu otomatik olarak denetlemeye başlar.
