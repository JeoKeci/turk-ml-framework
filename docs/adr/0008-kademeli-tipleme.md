# ADR-0008: Kademeli tipleme ve büyük harfli tip adları

- **Durum:** Accepted (geriye dönük)
- **Tarih:** 2026-12-16
- **Sahip/onay:** Proje sahibi (AetherS)
- **Bağlam:** Tip hataları yalnızca çalışma anında bulunuyordu.
- **Karar:**
  - Tip yazımı isteğe bağlıdır (kademeli): tip yazılmayan kod değişmeden çalışır; yazılan kodda hatalar çalıştırmadan bulunur.
  - Tip adları büyük harfle: `Sayı`, `Metin`, `Mantıksal`, `Liste[...]`, `Sözlük[...]`; `yapı` adları da tip olarak kullanılabilir.
  - Tip denetleyici `turk denetle` içinde çalışır; çalışma anı denetimi de sürer.
- **Alternatifler:**
  - Zorunlu tipler.
  - Küçük harfli tip adları (`sayı`, `metin`).
- **Gerekçe:** Mevcut betikleri bozmadan güvenlik eklemek; büyük harf, tipleri değişken adlarından ayırır.
- **Sonuçlar:** Olumlu: geriye dönük uyumluluk. Olumsuz: tipsiz kodda statik denetim sınırlı kalır.
- **Güvenlik etkisi:** Yok.
- **Performans etkisi:** Kaynakta yok.
- **Uyumluluk/API etkisi:** Tipsiz kod değişmez.
- **Test/doğrulama:** 0.7.3 bitti ölçütü; yanlış alarm koruması: hatasız çalışan her test betiği `cozumle::bulgular` ile bulgu vermemeli (`tests/dil_degerleri.rs`, `tests/kullan.rs`, `src/betik/mod.rs` testleri).
- **İlgili kararlar ve dosyalar:**
  - `src/betik/tip.rs`, `src/betik/tipdenetim.rs`
  - `docs/dil_referansi.md` "Tipler" ve "Yapılar" bölümleri

## Kaynaklar
- "TÜRK 0.7.x dil planı" (proje sahibi onayı: 2026-12-16), "Açık kararlar" (tip sistemi, tip adları).
- PR #42 (isteğe bağlı tipler), PR #43 (tip denetimi düzeltmeleri), PR #44 (`yapı`), hepsi 2026-12-16.
- `CHANGELOG.md` `[Unreleased]` 0.7.3 girdileri.
