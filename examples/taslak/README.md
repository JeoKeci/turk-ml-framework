# Taslak örnekler — henüz çalışmaz

Bu klasördeki `.turk` dosyaları TÜRK dilinin **planlanan** blok sözdizimini
(`Model X { ... }`, `Veri x = ...`, `Yazdir(...)`) ve henüz bulunmayan katmanları
(LSTM, Transformer, transfer öğrenme) kullanır. Yorumlayıcı bunları bugün
çalıştıramaz; CI'daki `turk check` denetimi bu klasörü atlar.

Bunlar yol haritasının hedefleridir:

| Dosya | Gereken |
|-------|---------|
| `turk_cnn_goruntu.turk`, `cifar10_siniflandirici.turk` | Blok sözdizimi, NPZ veri yükleyici |
| `mnist_siniflandirici.turk` | Blok sözdizimi (çalışan karşılığı: `examples/turk_mnist.turk`) |
| `turk_duygu_analizi.turk`, `duygu_analizi.turk` | Türkçe tokenizer, LSTM (Faz 3) |
| `transformer_siniflandirici.turk` | Dikkat katmanı (Faz 3) |
| `mobilenet_transfer.turk` | Önceden eğitilmiş ağırlıklar, transfer öğrenme |

Bugün çalışan sözdizimi için [docs/dil_referansi.md](../../docs/dil_referansi.md)
ve `examples/*.turk` dosyalarına bakın. Bir taslağı çalışır hale getirdiğinizde
dosyayı `examples/` altına taşıyın; CI onu otomatik olarak denetlemeye başlar.
