# TÜRK Dili Referansı

Bu belge, TÜRK yorumlayıcısının (`turk run` / `turk check`, `TurkDil::calistir`)
**bugün çalıştırdığı** dili tanımlar. Buradaki her örnek CI'da denetlenen
`examples/*.turk` dosyalarıyla aynı sözdizimini kullanır. Henüz çalışmayan,
planlanan yapılar en sonda ayrı bir bölümde listelenir.

## İçindekiler

- [Dosya yapısı](#dosya-yapısı)
- [Çalıştırma ve denetleme](#çalıştırma-ve-denetleme)
- [Komutlar](#komutlar)
- [Katmanlar](#katmanlar)
- [Aktivasyonlar](#aktivasyonlar)
- [Optimizer'lar](#optimizerlar)
- [Kayıp fonksiyonları](#kayıp-fonksiyonları)
- [Tam örnek](#tam-örnek)
- [Planlanan yapılar](#planlanan-yapılar)

## Dosya yapısı

- Bir `.turk` dosyası satır satır çalıştırılır; **her satır bir komuttur**.
- `#` ya da `//` ile başlayan satırlar yorumdur; boş satırlar atlanır.
- Komutlar `ad(argümanlar)` biçimindedir. Argümanlar virgülle ayrılır:
  - **konumsal**: `egit(200, 4)`
  - **adlandırılmış**: `egit(200, 4, sabir=15)` — `=` ya da `:` kullanılabilir
- Metinler çift tırnak içinde yazılır: `"relu"`, `"veri.csv"`. Aktivasyon adlarında
  tırnak isteğe bağlıdır (`yogun(2, 8, relu)` da geçerlidir).
- Hata mesajları satır ve sütun numarası verir.

## Çalıştırma ve denetleme

```bash
turk calistir dosya.turk   # ya da: turk run dosya.turk
turk denetle dosya.turk    # ya da: turk check dosya.turk — eğitmeden doğrular
```

`turk denetle` sözdizimini, katman zincirini ve veri ile modelin giriş boyutunun
uyumunu kontrol eder; eğitim yapmaz ve diske yazmaz. Veri dosyası diskte yoksa
(ör. henüz indirilmemiş MNIST CSV'si) hata yerine uyarı verir ve boyut kontrolünü atlar.

## Komutlar

| Komut | Ne yapar | Örnek |
|-------|----------|-------|
| `model_olustur()` | Boş bir sıralı (Sequential) model başlatır | `model_olustur()` |
| `katman_ekle(katman)` | Modele katman ekler — bkz. [Katmanlar](#katmanlar) | `katman_ekle(yogun(2, 8, "relu"))` |
| `derle(optimizer [, kayip] [, anahtarlar])` | Optimizer ve kayıp fonksiyonunu seçer | `derle(adam(0.01), ikili_capraz_entropi())` |
| `veri_yukle("kaynak" [, anahtarlar])` | CSV ya da yerleşik veri setini yükler | `veri_yukle("veri.csv", bolme=0.2)` |
| `egit(epoch, batch [, anahtarlar])` | Modeli eğitir | `egit(200, 4, sabir=15)` |
| `tahmin([[...], ...])` | Her satırı bir örnek olarak tahmin eder (`tahmin_et` de olur) | `tahmin([[0.0, 1.0], [1.0, 1.0]])` |
| `model_bilgisi()` | Katman zinciri, parametre sayısı, optimizer ve kaybı yazdırır | `model_bilgisi()` |
| `kaydet("dosya.json")` / `yukle("dosya.json")` | Modeli JSON olarak kaydeder / yükler | `kaydet("xor_model.json")` |
| `ikili_kaydet("dosya.bin")` / `ikili_yukle("dosya.bin")` | Bincode ikili checkpoint (`modeli_ikili_kaydet/yukle` de olur) | `ikili_kaydet("model.bin")` |
| `onnx_disa_aktar("dosya.onnx.json")` | ONNX uyumlu JSON tanımı yazar | `onnx_disa_aktar("model.onnx.json")` |
| `cihaz_bilgisi()` | Kullanılabilir hesaplama cihazlarını listeler (`cihazlar()` de olur) | `cihaz_bilgisi()` |
| `model_zoo()` | Model Zoo listesini gösterir | `model_zoo()` |
| `model_indir("id" [, "hedef"])` | Model Zoo'dan model betiğini indirir | `model_indir("xor")` |
| `model_calistir("id")` | İndirilen Zoo modelini çalıştırır | `model_calistir("xor")` |

### `derle` anahtarları

| Anahtar | Anlamı | Varsayılan |
|---------|--------|------------|
| 1. konumsal / `optimizer` | `adam`, `adam(0.01)`, `sgd(ogrenme_orani=0.1)` … | zorunlu |
| 2. konumsal / `loss` / `kayip` | Kayıp fonksiyonu adı, `()` isteğe bağlı | `mse` |
| `ogrenme_orani` / `lr` | Öğrenme oranı; optimizer içindeki değerden önceliklidir | `0.001` |
| `cihaz` | `cpu` ya da `paralel` | `cpu` |

### `veri_yukle` anahtarları

| Anahtar | Anlamı |
|---------|--------|
| 1. tırnaklı değer / `kaynak` | CSV yolu ya da yerleşik veri seti adı |
| `hedef_kolon` / `etiket` | Etiket sütununun adı (varsayılan: son sütun) |
| `bolme` | Doğrulamaya ayrılacak oran, ör. `0.2` |

Yerleşik veri setleri (aynı adlı bir dosya yoksa bellekten üretilir):

| Ad | İçerik |
|----|--------|
| `"xor"` | Klasik XOR: 4 örnek, 2 özellik, ikili etiket |
| `"kume"` | İki Gauss kümesi: 240 örnek, 2 özellik, ikili etiket (merkezler yaklaşık −1.5 ve +1.5) |

### `egit` anahtarları

| Anahtar | Anlamı |
|---------|--------|
| 1. konumsal / `epoch` | Epoch sayısı |
| 2. konumsal / `batch_boyutu` / `batch` | Batch boyutu |
| `sabir` | Erken durdurma: iyileşme olmadan beklenecek epoch |
| `min_delta` | Erken durdurma: iyileşme sayılacak en küçük fark |
| `devam_et` | `evet` ise son `kaydet` dosyasından eğitime devam eder |

## Katmanlar

| DSL adı (takma adlar) | Parametreler | Örnek |
|-----------------------|--------------|-------|
| `yogun` (`dense`) | girdi, çıktı, aktivasyon | `yogun(784, 128, "relu")` |
| `dropout` | oran | `dropout(0.3)` |
| `batch_norm` (`batchnorm`) | özellik sayısı [, epsilon, momentum] | `batch_norm(128)` |
| `conv2d` (`evrim`) | yükseklik, genişlik, kanal, filtre, çekirdek [, aktivasyon] | `conv2d(28, 28, 1, 8, 3, relu)` |
| `maxpool` (`havuz`) | yükseklik, genişlik, kanal, havuz boyutu | `maxpool(26, 26, 8, 2)` |
| `flatten` (`duzlestir`) | boyut | `flatten(400)` |
| `gommeli` (`embedding`, `gomme`) | `kelime`, `boyut`, `sekans` | `gommeli(kelime=1000, boyut=32, sekans=20)` |
| `evrisim1d` (`conv1d`) | `giris`, `cikis`, `cekirdek`, `uzunluk` | `evrisim1d(giris=32, cikis=16, cekirdek=3, uzunluk=20)` |

## Aktivasyonlar

`relu`, `leakyrelu`, `sigmoid`, `tanh`, `softmax`, `linear`, `elu`, `selu`, `swish`

## Optimizer'lar

| Ad | Not |
|----|-----|
| `sgd` | Momentumsuz stokastik gradyan iniş |
| `adam` | β1=0.9, β2=0.999 |
| `adamw` | Adam + 0.01 ağırlık azaltma |
| `rmsprop` | ρ=0.9 |

Öğrenme oranı üç biçimde verilebilir: `adam(0.01)`, `adam(ogrenme_orani=0.01)`
ya da `derle(adam, ogrenme_orani=0.01)`.

## Kayıp fonksiyonları

| Türkçe ad | Diğer adlar | Kullanım |
|-----------|-------------|----------|
| `ortalama_kare_hata` | `mse` | Regresyon, basit sınıflandırma |
| `ortalama_mutlak_hata` | `mae` | Aykırı değerlere dayanıklı regresyon |
| — | `huber` | MSE ile MAE arası |
| `ikili_capraz_entropi` | `binary_crossentropy` | Tek çıkışlı `sigmoid` ile ikili sınıflandırma |
| `capraz_entropi` | `categorical_crossentropy`, `crossentropy` | `softmax` ile çok sınıflı, one-hot etiket |
| `seyrek_capraz_entropi` | `sparse_categorical_crossentropy` | `softmax` ile çok sınıflı, tamsayı etiket |

## Tam örnek

```turk
# XOR — examples/xor.turk
model_olustur()
katman_ekle(yogun(2, 8, "relu"))
katman_ekle(yogun(8, 1, "sigmoid"))
derle(adam(0.01), ikili_capraz_entropi())
veri_yukle("xor")
egit(200, 4)
model_bilgisi()
tahmin([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
```

Diğer çalışan örnekler: `examples/basit_model.turk`, `examples/main.turk`,
`examples/proje.turk`, `examples/mnist_cnn.turk`, `examples/turk_mnist.turk`.

## Planlanan yapılar

Aşağıdakiler henüz **desteklenmez**; `examples/taslak/` altındaki dosyalar bu
yapılarla yazılmıştır ve yol haritasının hedefidir.

| Yapı | Örnek | Hedef |
|------|-------|-------|
| Değişken ve ifade | `kayip = degerlendir(...)`, `x = 5 + 2` | Faz 2 |
| Yazdırma | `yazdir("Kayıp:", kayip)` | Faz 2 |
| Koşul | `eger kayip < 0.1 { ... } degilse { ... }` | Faz 2 |
| Döngü | `her oran icin [0.1, 0.01] { ... }` | Faz 2 |
| Kullanıcı fonksiyonu | `islev blok(n) { ... }` | Faz 2 |
| Blok model tanımı | `Model Ad { Katman(...) }` | Faz 2 |
| Mantıksal değerler | `Dogru`, `Yanlis` | Faz 2 |
| Dizi katmanları | `lstm(...)`, `gru(...)`, `dikkat(...)` | Faz 3 |
| Türkçe metin ön işleme | `metin_vektorlestir(...)`, Türkçe tokenizer | Faz 3 |
