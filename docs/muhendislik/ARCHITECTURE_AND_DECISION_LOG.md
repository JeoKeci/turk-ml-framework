# TÜRK ML — Architecture and Decision Log

**Durum:** Taslak — proje sahibi onayına tabidir.

Bu belge mimari kararların ve gerekçelerinin izlenebilir kaydıdır. Yeni kararlar mevcut kararları sessizce silmez; eski kayıt “superseded” olarak işaretlenir ve yerine geçen karar bağlanır.

- Her ADR, `docs/adr/` altında ayrı bir dosyadır (`NNNN-kisa-ad.md`). Bu belge şablonları ve karar dizinini (§5) tutar.
- Güncel mimari harita depo kökündeki `ARCHITECTURE.md`'dir. Mimari harita şablonu (§1) o belgenin genişletilmesinde kullanılır.
- Geriye dönük ADR'ler kaynaklarıyla (plan belgesi, PR, CHANGELOG) yazılır; kaynakta olmayan bilgi uydurulmaz, “kaynakta yok” diye bırakılır.

## 1. Mimari harita şablonu
Her katman için aşağıdakiler kaydedilir:
- Katman / crate / modül adı
- Sorumluluk ve kapsam dışı sorumluluklar
- Public API
- Bağımlı olduğu katmanlar
- Kendisine bağımlı katmanlar
- Veri ve kontrol akışı
- Platform koşulları
- Test ve CI kapsamı
- Güvenlik sınırı
- Bilinen teknik borç

## 2. Karar kayıt şablonu (ADR)
### ADR-XXXX: [Karar başlığı]
- **Durum:** Proposed / Accepted / Rejected / Superseded
- **Tarih:**
- **Sahip/onay:**
- **Bağlam:** Hangi sorun veya gereksinim kararı doğurdu?
- **Karar:** Ne seçildi?
- **Alternatifler:** Hangi seçenekler değerlendirildi?
- **Gerekçe:** Neden bu seçenek?
- **Sonuçlar:** Olumlu ve olumsuz etkiler.
- **Güvenlik etkisi:**
- **Performans etkisi:**
- **Uyumluluk/API etkisi:**
- **Test/doğrulama:**
- **İlgili kararlar ve dosyalar:**

## 3. Başlangıçta doğrulanması gereken mimari konular
Aşağıdakiler mevcut kod hakkında peşin hüküm değil, denetimde doğrulanacak sorulardır:
- DSL için birden fazla parser/yorumlayıcı yolu var mı; varsa her birinin rolü ve geçiş planı nedir?
- Büyük kaynak dosyalarında birden fazla sorumluluk birikmiş mi?
- GUI, CLI ve çekirdek arasında doğru bağımlılık yönü korunuyor mu?
- CPU ve GPU backend'leri aynı davranış sözleşmesini uyguluyor mu?
- Otonom sistemde dosya, terminal ve süreç araçları tüm giriş yollarında aynı güvenlik politikasına tabi mi?
- Manifest, crate, changelog ve doküman sürümleri tutarlı mı?
- Global lint bastırmaları gerçek kalite sinyallerini gizliyor mu?

## 4. Karar ilkeleri
- Karar, ölçülebilir gereksinim ve kanıta dayanır.
- Geçici çözüm ile kalıcı mimari ayrılır.
- Geri döndürülebilir kararlar küçük deneylerle sınanabilir.
- Geri döndürülmesi zor kararlar daha yüksek inceleme eşiğine tabidir.
- Performans, güvenlik veya bakım kazancı iddia ediliyorsa doğrulama yöntemi yazılır.

## 5. Değişiklik geçmişi
| ADR | Başlık | Durum | Tarih | Yerine geçen |
|---|---|---|---|---|
| [0001](../adr/0001-yol-haritasi-ve-crate-surumleri.md) | Yol haritası sürümleri ile crate sürümleri | Accepted | 2026-12-16 | — |
| [0002](../adr/0002-tek-calisma-dali.md) | Tek çalışma dalı kısıtı | Accepted | 2026-12-16 | — |
| [0003](../adr/0003-backlog-ve-belge-yerlesimi.md) | Backlog ve belge yerleşimi | Accepted | 2026-12-16 | — |
| [0004](../adr/0004-onay-politikasi.md) | Onay politikası ve kalıcı değişiklik tanımı | Accepted | 2026-12-16 | — |
| [0005](../adr/0005-dil-mimarisi.md) | Dil mimarisi: lexer, parser, AST üzerinde yorumlayıcı | Accepted (geriye dönük) | 2026-12-16 | — |
| [0006](../adr/0006-model-sozdizimi-ve-eski-bicimler.md) | Model sözdizimi ve eski biçimlerin takvimi | Accepted (geriye dönük) | 2026-12-16 | — |
| [0007](../adr/0007-dosya-uzantisi.md) | Dosya uzantısı: `.turk` birincil, `.türk` kabul | Accepted (geriye dönük) | 2026-12-16 | — |
| [0008](../adr/0008-kademeli-tipleme.md) | Kademeli tipleme ve büyük harfli tip adları | Accepted (geriye dönük) | 2026-12-16 | — |
| [0009](../adr/0009-bilerek-ertelenenler.md) | 0.7.x'te bilerek ertelenenler | Accepted (geriye dönük) | 2026-12-16 | — |
| [0010](../adr/0010-gpu-arka-uclari.md) | GPU arka uçları: wgpu ve ayrı CUDA özelliği | Accepted (geriye dönük) | 2026-12-15 | — |
| [0011](../adr/0011-otomasyon-onay-siniri.md) | Otomasyon araçlarında derleyiciyle zorlanan onay sınırı | Accepted; kısmen değiştirildi | 2026-12-20 | [0012](../adr/0012-isleme-bagli-onay.md) (kısmen) |
| [0012](../adr/0012-isleme-bagli-onay.md) | İstemciden bağımsız, işleme bağlı onay | Accepted | 2026-12-20 | — |
