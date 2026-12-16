# ADR-0009: 0.7.x'te bilerek ertelenenler

- **Durum:** Accepted (geriye dönük)
- **Tarih:** 2026-12-16
- **Sahip/onay:** Proje sahibi (AetherS)
- **Bağlam:** Yol haritasındaki dil listesi 0.7.x'e sığmayacak kadar genişti; ilke "birbirinden kopuk 50 özellik yerine çalışan 5 özellik".
- **Karar:**
  - Bytecode ve sanal makine: yorumlayıcının payı ölçülmeden yapılmaz; ancak ölçüm gerektirirse.
  - Sınıflar, kalıtım, arayüzler: 0.7.3 sonrası, gerçek bir ihtiyaç çıkarsa.
  - Asenkron işlemler: 0.9.x (servis etme, REST API ile).
  - Paket yöneticisi: 0.9.x; temeli modül sistemi (0.7.2).
  - Hata ayıklayıcı ve profiler: 0.9.x.
  - Tam dil sunucusu (LSP, tamamlama): 0.9.x; hata gösterimi 0.7.4'te.
- **Alternatifler:**
  - Hepsini 0.7.x'e almak.
- **Gerekçe:** Plan belgesindeki "Neden şimdi değil" sütunu: kanıtsız performans iddiasından kaçınmak, tip sistemini büyütmemek, kullanım alanı olmayan özellik eklememek.
- **Sonuçlar:** Olumlu: dar ve sağlam kapsam. Olumsuz: bu özellikleri bekleyen kullanıcılar için gecikme.
- **Güvenlik etkisi:** Yok.
- **Performans etkisi:** VM kararı ölçüme bağlanır.
- **Uyumluluk/API etkisi:** Yok.
- **Test/doğrulama:** Kaynakta yok.
- **İlgili kararlar ve dosyalar:**
  - [ADR 0005](0005-dil-mimarisi.md)
  - `TODO.md`

## Kaynaklar
- "TÜRK 0.7.x dil planı" (proje sahibi onayı: 2026-12-16), "Bilerek ertelenenler".
