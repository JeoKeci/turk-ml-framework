# Mühendislik belgeleri

**Durum:** Taslak — proje sahibi onayına tabidir. Belgeler, proje sahibi onayladığı andan
itibaren yürürlüğe girer ([Anayasa §2.1](AI_ENGINEERING_CONSTITUTION.md)).

Bu klasör TÜRK ML üzerinde çalışan insanların ve yapay zekâ ajanlarının uyduğu kuralları
tutar. Mimari kararlar (ADR) ayrı bir klasördedir: [`docs/adr/`](../adr/README.md).

## Belgeler

| Belge | Ne için |
|---|---|
| [AI_ENGINEERING_CONSTITUTION.md](AI_ENGINEERING_CONSTITUTION.md) | Temel ilkeler, onay politikası, AI çalışma kuralları ve TÜRK otonom araç güvenlik gereksinimleri |
| [SOFTWARE_LIFECYCLE.md](SOFTWARE_LIFECYCLE.md) | Bir işin talepten birleştirmeye kadar aşamaları; dal ve backlog kuralları |
| [TECHNICAL_AUDIT_PROTOCOL.md](TECHNICAL_AUDIT_PROTOCOL.md) | Salt okunur teknik denetim: izinler, adımlar ve rapor başlıkları |
| [QA_AND_RELEASE_POLICY.md](QA_AND_RELEASE_POLICY.md) | Test, kalite kapıları, GPU (wgpu / CUDA) doğrulama koşulları, sürümleme |
| [ARCHITECTURE_AND_DECISION_LOG.md](ARCHITECTURE_AND_DECISION_LOG.md) | Mimari harita ve ADR şablonları, karar dizini |
| [ENGINEERING_CHANGE_TEMPLATE.md](ENGINEERING_CHANGE_TEMPLATE.md) | Büyük işler için tasarım önerisi ve PR şablonu |
| [KUCUK_DEGISIKLIK_SABLONU.md](KUCUK_DEGISIKLIK_SABLONU.md) | XS düzeyindeki küçük düzeltmeler için kısa şablon |
| [CLAUDE_INITIAL_INSTRUCTIONS.md](CLAUDE_INITIAL_INSTRUCTIONS.md) | Yapay zekâ ajanına ilk talimatlar |

## Okuma sırası
1. Anayasa
2. Yazılım yaşam döngüsü
3. Kalite ve sürüm politikası
4. Mimari ve karar kaydı (ardından `docs/adr/`)
5. Değişiklik şablonları (tam ve XS)
6. Teknik denetim protokolü
7. Claude ilk talimatları

## Diğer belgelerle ilişki
- Kökteki `ARCHITECTURE.md` kod haritasıdır; ADR'ler kararların gerekçesini tutar.
- Resmî backlog GitHub Issues'tır; `TODO.md` yol haritası / faz listesi olarak kalır
  ([ADR 0003](../adr/0003-backlog-ve-belge-yerlesimi.md)).
- Yol haritası sürümleri (ör. 0.7.x) ile crate sürümleri ayrıdır
  ([ADR 0001](../adr/0001-yol-haritasi-ve-crate-surumleri.md)).
