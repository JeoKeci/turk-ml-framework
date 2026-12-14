# Performans

Bu dosyadaki eski yüzdelik iyileşme rakamları ("%10–60") hiçbir benchmark ile
ölçülmemişti; kaldırıldı. Performans iddiaları yalnızca ölçümle yapılır.

Ölçmek için:

```bash
cargo bench --bench optimizer_benchmarks
cargo bench --bench layer_benchmarks
cargo bench --bench model_benchmarks
cargo bench --bench tensor_benchmarks
```

Ölçülmüş sonuçlar `CHANGELOG.md` içinde, ilgili değişikliğin yanında verilir
(ör. durumsuz optimizer adımı: Adam 40.7 → 28.1 µs, 128×64).

## Cihazlar

| `cihaz=` | Ne yapar | Sonuç |
|----------|----------|-------|
| `cpu` | Tek iş parçacığı; matris çarpımı `matrixmultiply` ile (çalışma anında AVX/FMA seçen SIMD çekirdekleri) | Referans |
| `paralel` | Matris çarpımının satır blokları Rayon ile bütün çekirdeklere dağıtılır | `cpu` ile **bit bit aynı** (`tests/cihaz_esdegerligi.rs`) |
| `gpu` | Yalnızca `--features cuda` derlemesinde ve gerçek NVIDIA GPU'da: büyük matris çarpımları cuBLAS ile | Kayan nokta yuvarlaması kadar farklı |

Neler bu cihazlardan yararlanır: Dense, Conv1D, Conv2D (im2col ile tek matris
çarpımı) ve öz-dikkat izdüşümleri. RNN/LSTM/GRU adımları, aktivasyonlar,
kayıplar ve optimizer güncellemeleri tek iş parçacığında CPU'da çalışır.

Kendi makinenizde ölçmek ve doğrulamak için:

```bash
turk cihaz olc 1024      # her cihazda matris çarpımı süresi ve CPU'dan fark
```

### GPU (CUDA)

```bash
cargo install --path crates/turk-cli --features cuda   # CUDA kurulmadan derlenir
turk cihaz                                             # gpu satırı ✓ olmalı
cargo test --features cuda --test cihaz_esdegerligi -- --ignored   # GPU testleri
```

Çalışma anında NVIDIA sürücüsü ve CUDA 12 cuBLAS kütüphanesi (`libcublas`)
gerekir. GPU yoksa `cihaz=gpu` sebebini yazan bir hata verir; sessizce CPU'ya
düşmez. Kaydedilmiş bir `gpu` modeli GPU'suz makinede uyarıyla `paralel`
cihazda açılır.

Bilinen sınırlar (bu sürüm):

- Ağırlıklar GPU'da kalıcı tutulmaz: her büyük çarpımda veri GPU'ya kopyalanıp
  geri alınır. Bu yüzden `m·k·n < 2²¹` olan çarpımlar CPU'da (paralel) yapılır
  (`hesap::GPU_ESIGI`). Küçük modellerde GPU hızlandırmaz.
- Varsayılan hassasiyet `f64`'tür; tüketici GPU'larında f64 hızı f32'nin
  1/32–1/64'üdür. GPU için `--features "cuda f32"` önerilir.
- **GPU yolu bu sürümde gerçek bir GPU'da çalıştırılmadı**: geliştirme ve CI
  makinelerinde NVIDIA GPU yok. CI, CUDA'lı derlemenin derlendiğini ve
  GPU'suz davranışı test eder; GPU üzerindeki eşdeğerlik ve hız testleri
  (`#[ignore]`) GPU'lu bir makinede çalıştırılmalıdır.

## Ölçümler (Aşama 2)

4 vCPU'lu Linux bulut makinesi, f64, `cargo bench --bench hesap_benchmarks`
(ortanca). Paylaşımlı makinede ölçümler koşudan koşuya ±%20 oynar.

| Ölçüm | Önce | Sonra |
|-------|------|-------|
| Matris çarpımı 1024³, `cpu` | — | 49.7 ms |
| Matris çarpımı 1024³, `paralel` | 49.7 ms (paralel değildi) | 15.3 ms (3.2 kat) |
| Matris çarpımı 256³, `paralel` | — | 0.35 ms (`cpu` 0.74 ms) |
| Dense ileri+geri 128×784→256 | 5.64 ms | 3.82 ms |
| Conv2D ileri+geri 32×28×28×1, 16 filtre 3×3 | 30.7 ms | 3.4 ms (9 kat) |
| Conv1D ileri+geri 32×100×8, 32 filtre k=5 | 6.82 ms | 1.49 ms (4.6 kat) |
| MLP 784→512→256→10, 1 epoch 2048 örnek, `cpu` | 282 ms | 214 ms |
| Aynısı, `paralel` | 300 ms | 178 ms |

"Önce" sütununda `cihaz=paralel`'in `cpu`'dan yavaş olduğu görülüyor: eski
kodda paralel mod yalnızca Rayon iş parçacığı havuzunu kuruyordu, matris
çarpımı yine tek iş parçacığındaydı.

Bir değişikliği ölçmek için criterion taban çizgisi kullanın:

```bash
git stash; cargo bench --bench hesap_benchmarks -- --save-baseline once
git stash pop; cargo bench --bench hesap_benchmarks -- --baseline once
```

## Bellek

`turk::utils::bellek_kullanimi()` sürecin yerleşik bellek kullanımını (RSS, bayt) verir;
Linux'ta `/proc/self/statm` okunur, diğer sistemlerde `None` döner.

`tests/bellek.rs` uzun akışlı eğitimde sızıntı arar: 32→64→4 ağ (Adam, dropout, gradyan
kırpma) 3 epoch ısındıktan sonra 20 epoch daha (2000 batch) eğitilir ve RSS artışının
2 MiB altında kalması beklenir. Ölçülen artış 0.05 MiB; batch başına bilerek eklenen 2 KiB'lık
sızıntıyı ise test yakalar (4.4 MiB artış).
