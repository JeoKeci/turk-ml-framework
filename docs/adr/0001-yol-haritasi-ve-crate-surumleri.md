# ADR-0001: Yol haritası sürümleri ile crate sürümleri

- **Durum:** Accepted
- **Tarih:** 2026-12-16
- **Sahip/onay:** Proje sahibi (AetherS)
- **Bağlam:** Yol haritası aşamaları 0.7.0–0.7.4 gibi etiketlerle anılıyor; yayınlanan crate sürümleri ise `turk-ml`, `turk-cli` ve `turk-sistem` için 0.5.0. İki numaralandırma karıştırılabiliyor.
- **Karar:**
  - Yol haritası etiketleri (0.7.x, 0.8.0, 0.9.x, 1.0.0) bir iş planının aşamalarıdır; crate sürümü değildir.
  - Crate sürümleri yalnızca yol haritası etiketiyle aynı görünsün diye yükseltilmez. Sürüm, yayın yapılırken [QA_AND_RELEASE_POLICY](../muhendislik/QA_AND_RELEASE_POLICY.md) §8 kurallarıyla belirlenir.
  - CHANGELOG `[Unreleased]` girdileri aşamayı parantez içinde anabilir (ör. "(0.7.3)"); bu bir yayın iddiası değildir.
- **Alternatifler:**
  - Crate sürümlerini aşama etiketleriyle eşitlemek (0.7.3'e yükseltmek).
  - Yol haritasını crate sürümüne göre yeniden numaralandırmak.
- **Gerekçe:** Yayınlanmamış bir sürüm numarası kullanıcıya yanlış uyumluluk sinyali verir; aşama planı ise yayından bağımsız ilerler.
- **Sonuçlar:** Olumlu: sürüm numarası yalnızca yayınla değişir. Olumsuz: belgelerde iki numara birlikte görülür; bu ADR ve QA §8 ilişkiyi açıklar.
- **Güvenlik etkisi:** Yok.
- **Performans etkisi:** Yok.
- **Uyumluluk/API etkisi:** Yok; sürüm numaraları değişmez.
- **Test/doğrulama:** `Cargo.toml` dosyalarında sürüm 0.5.0; CHANGELOG son yayın `[0.5.0] — 2026-12-14`.
- **İlgili kararlar ve dosyalar:**
  - `Cargo.toml`, `crates/turk-cli/Cargo.toml`, `crates/turk-sistem/Cargo.toml`, `CHANGELOG.md`, `TODO.md`
  - [QA_AND_RELEASE_POLICY §8](../muhendislik/QA_AND_RELEASE_POLICY.md)

## Kaynaklar
- Proje sahibinin 2026-12-16 tarihli belge uyum kontrolü kararları, madde 4.
- Belge uyum kontrolü raporu, çelişki C4.
