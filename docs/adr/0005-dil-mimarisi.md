# ADR-0005: Dil mimarisi: lexer, parser, AST üzerinde yorumlayıcı

- **Durum:** Accepted (geriye dönük)
- **Tarih:** 2026-12-16
- **Sahip/onay:** Proje sahibi (AetherS)
- **Bağlam:** 0.7.0 öncesinde `.turk` dosyaları satır satır ayrıştırılıyordu; bir deyim tek satırı aşamıyor, model komutlarının argümanları ham metin olarak tutulup yeniden ayrıştırılıyordu. `src/lexer.rs`, `src/token.rs`, `src/ast.rs` yorumlayıcı tarafından kullanılmıyordu.
- **Karar:**
  - Konumlu sözcüklere (satır, sütun) bölen bir lexer: `src/betik/sozcuk.rs`.
  - Elle yazılmış özyinelemeli iniş parser'ı, tek AST: `src/betik/ayristirici.rs`. Parser ilk hatada durmaz; bir dosyada en çok 10 hata birlikte bildirilir.
  - AST üzerinde çalışan (tree-walking) yorumlayıcı: `src/betik/mod.rs`; model/katman/veri değerleri `nesne.rs`, standart kütüphane `modul.rs`.
  - Çalıştırmadan anlamsal denetim `cozumle.rs` (`turk denetle`), tip denetimi `tip.rs` ve `tipdenetim.rs` (0.7.3).
  - Eski `src/lexer.rs`, `src/token.rs`, `src/ast.rs` silindi.
  - Plan belgesindeki dosya adları (`src/dil2/lexer.rs` vb.) uygulamada `src/betik/` altındaki Türkçe adlarla gerçekleşti.
- **Alternatifler:**
  - Bytecode ve sanal makine (ertelendi, bkz. [ADR 0009](0009-bilerek-ertelenenler.md)).
  - Parser üreteci kullanmak: kaynakta yok.
- **Gerekçe:** TÜRK programlarında süre büyük ölçüde eğitim çekirdeklerinde geçiyor; önce doğru ve konumlu hata veren bir temel gerekiyordu.
- **Sonuçlar:** Olumlu: çok satırlı deyimler, satır:sütun ve `^` işaretli hatalar, çok hata toplama. Olumsuz: tree-walking yorumlayıcı, ölçüm gerektirirse ileride VM ile değiştirilebilir.
- **Güvenlik etkisi:** Bulanık (fuzz) test parser'ın panik etmediğini denetler; derin özyineleme için derinlik sınırı vardır (`AZAMI_DERINLIK`).
- **Performans etkisi:** Plan, yorumlayıcının payını ölçmek için bir benchmark öngörüyordu; durumu bu ADR'nin kaynaklarında yok.
- **Uyumluluk/API etkisi:** Mevcut `.turk` dosyaları aynı çıktıyı vermeye devam eder (bitti ölçütü).
- **Test/doğrulama:** Örnek dosyalarda eski ve yeni parser'ın aynı ağacı ürettiği test edildi; fuzz testi; `turk check` CI'da örneklerde çalışır (CHANGELOG 0.7.0 girdisi).
- **İlgili kararlar ve dosyalar:**
  - `src/betik/`
  - `docs/dil_referansi.md`
  - Kök `ARCHITECTURE.md`

## Kaynaklar
- "TÜRK 0.7.x dil planı" (proje sahibi onayı: 2026-12-16), "Mimari" ve "Sürüm adımları".
- PR #36 (0.7.0, 2026-12-16), PR #37–#44.
- `CHANGELOG.md` `[Unreleased]`, "yeni lexer ve parser (0.7.0)".
