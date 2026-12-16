# TÜRK ML — Architecture and Decision Log

Bu belge mimari kararların ve gerekçelerinin izlenebilir kaydıdır. Yeni kararlar mevcut kararları sessizce silmez; eski kayıt “superseded” olarak işaretlenir ve yerine geçen karar bağlanır.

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
| — | Henüz kayıt girilmedi | — | — | — |
