# ADR-0006: Model sözdizimi ve eski biçimlerin takvimi

- **Durum:** Accepted (geriye dönük)
- **Tarih:** 2026-12-16
- **Sahip/onay:** Proje sahibi (AetherS)
- **Bağlam:** Tek global model vardı; `model_olustur()`, `katman_ekle(...)`, `derle(...)`, `egit(...)` komutları argümanları ham metin olarak taşıyordu.
- **Karar:**
  - Hedef sözdizimi: `model = Model(Katman.Giris(100), Katman.Yogun(64, aktivasyon="relu"), ...)`, `model.derle(...)`, `model.egit(veri, ...)`. Model, katman ve veri dilin değerleridir; aynı anda birden çok model olabilir.
  - `Katman.Giris(n)` yalnızca giriş boyutunu verir; sonraki katmanların giriş boyutu çıkarılır.
  - Eski biçimler 0.7.x boyunca çalışır, 0.9.x'te `turk denetle` uyarı verir, 1.0.0'da kaldırılır.
  - `niceleme` dile, Blok4Bit gelmeden (0.8.0) eklenmez.
- **Alternatifler:**
  - Eski biçimi tek biçim olarak tutmak.
  - Eski biçimi hemen kaldırmak.
- **Gerekçe:** Değer tabanlı model birden çok modeli ve erken argüman hatalarını mümkün kılar; aşamalı takvim mevcut betikleri bozmaz.
- **Sonuçlar:** Olumlu: yol haritası örneği çalışır. Olumsuz: iki biçim 1.0.0'a kadar birlikte bakım ister.
- **Güvenlik etkisi:** Yok.
- **Performans etkisi:** Kaynakta yok.
- **Uyumluluk/API etkisi:** Eski komutlar 0.7.x'te değişmeden çalışır; 0.9.x ve 1.0.0 adımları kırıcı değişikliktir ve o zaman ayrıca duyurulur.
- **Test/doğrulama:** 0.7.1 bitti ölçütü: yol haritası örneği CI'da gerçek CSV ile uçtan uca çalışır; eski ve yeni biçimle kurulan aynı model aynı tohumla aynı kaybı verir.
- **İlgili kararlar ve dosyalar:**
  - `src/betik/nesne.rs`
  - `src/dil.rs`
  - `docs/dil_referansi.md`

## Kaynaklar
- "TÜRK 0.7.x dil planı" (proje sahibi onayı: 2026-12-16), "Hedef sözdizimi" ve "Açık kararlar" (model sözdizimi, geriye dönük uyumluluk).
- PR #37–#39 (0.7.1).
- `CHANGELOG.md` `[Unreleased]`, "model, katman ve veri birer değer (0.7.1)".
