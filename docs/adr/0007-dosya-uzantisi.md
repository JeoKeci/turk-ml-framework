# ADR-0007: Dosya uzantısı: `.turk` birincil, `.türk` kabul

- **Durum:** Accepted (geriye dönük)
- **Tarih:** 2026-12-16
- **Sahip/onay:** Proje sahibi (AetherS)
- **Bağlam:** `ü` harfi Windows komut satırında, git'te ve bazı editörlerde sorun çıkarabiliyor.
- **Karar:**
  - İki uzantı da kabul edilir.
  - Belgelerde ve örneklerde `.turk` kullanılır.
  - `kullan` uzantısız yazıldığında önce `.turk`, sonra `.türk` denenir.
- **Alternatifler:**
  - Yalnızca `.türk`.
  - Yalnızca `.turk`.
- **Gerekçe:** Araç uyumluluğu ile Türkçe adın birlikte korunması.
- **Sonuçlar:** Olumlu: araçlarla sorunsuz. Olumsuz: aynı ada sahip iki uzantılı dosya bulunursa ilk eşleşme kullanılır.
- **Güvenlik etkisi:** Yok.
- **Performans etkisi:** Yok.
- **Uyumluluk/API etkisi:** Yok; mevcut `.turk` dosyaları değişmez.
- **Test/doğrulama:** Uzantısız `kullan` için `.türk` denemesini doğrulayan ayrı bir test bulunamadı (`tests/kullan.rs`, `src/betik/mod.rs` tarandı).
- **İlgili kararlar ve dosyalar:**
  - `src/betik/mod.rs` (uzantısız `kullan` çözümlemesi)

## Kaynaklar
- "TÜRK 0.7.x dil planı" (proje sahibi onayı: 2026-12-16), "Açık kararlar" (dosya uzantısı).
- PR #40–#41 (0.7.2, `kullan`).
