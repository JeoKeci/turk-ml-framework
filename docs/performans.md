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

TÜRK bugün yalnızca CPU kullanır. `cihaz=paralel` matris çarpımını Rayon ile
çok çekirdeğe dağıtır. Gerçek GPU desteği Aşama 2 (0.6.x) hedefidir.

## Bellek

`turk::utils::bellek_kullanimi()` sürecin yerleşik bellek kullanımını (RSS, bayt) verir;
Linux'ta `/proc/self/statm` okunur, diğer sistemlerde `None` döner.

`tests/bellek.rs` uzun akışlı eğitimde sızıntı arar: 32→64→4 ağ (Adam, dropout, gradyan
kırpma) 3 epoch ısındıktan sonra 20 epoch daha (2000 batch) eğitilir ve RSS artışının
2 MiB altında kalması beklenir. Ölçülen artış 0.05 MiB; batch başına bilerek eklenen 2 KiB'lık
sızıntıyı ise test yakalar (4.4 MiB artış).
