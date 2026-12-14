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
