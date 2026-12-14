# TÜRK performans notları

Bu dosyadaki eski içerik ölçülmemiş hız ve bellek yüzdeleri ile yanlış bir
bilgi ("matris çarpımı ndarray-rayon ile otomatik paralel") içeriyordu;
ndarray'in `rayon` özelliği `dot` çağrısını paralelleştirmez. Kaldırıldı.

Güncel ve ölçülmüş bilgi: [docs/performans.md](docs/performans.md).
