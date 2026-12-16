# TÜRK ML — QA and Release Policy

## 1. Amaç
Her değişikliğin doğruluğunu, geriye dönük uyumluluğunu, platform davranışını ve yayınlanabilirliğini tutarlı biçimde doğrulamak.

## 2. Test piramidi
- **Unit:** Küçük fonksiyon ve tip davranışları.
- **Integration:** Modüller ve crate'ler arası sözleşmeler.
- **Regression:** Önceden düzeltilmiş hataların geri gelmediğinin kontrolü.
- **Property/numerical:** Sayısal sınırlar, gradient ve invariant kontrolleri.
- **Backend parity:** CPU/GPU sonuç ve hata davranışı karşılaştırması.
- **Platform:** Windows, Linux, WASM, Python ve desteklenen diğer hedefler.
- **End-to-end:** Gerçek kullanıcı akışları.
- **Performance:** Tekrarlanabilir benchmark ve kaynak ölçümü.

## 3. Test kalitesi
Testler gerçek davranışı doğrulamalı; yalnızca kod satırı çalıştırmak yeterli değildir. Test, başarısızlığı gizlememeli veya beklenen sonucu gevşeterek yeşile çevirmemelidir. Her hata düzeltmesi mümkünse önce başarısız olan regresyon testiyle desteklenir.

## 4. CPU/GPU doğrulama
- Aynı girdiler ve uyumlu parametrelerle sonuçlar karşılaştırılır.
- Toleranslar dtype ve algoritmaya göre gerekçelendirilir.
- Shape, dtype, cihaz, hata ve fallback davranışları kontrol edilir.
- Yazılımsal GPU emülasyonu gerçek GPU donanım testi olarak raporlanmaz.
- Donanım bulunmuyorsa bu sınırlama açıkça belirtilir.

## 5. CI politikası
CI hedefleri ve platform matrisleri dokümante edilir. Yeşil CI, tek başına mimari güvenlik veya tam doğruluk kanıtı değildir. Atlanan, koşullu veya emüle edilmiş işler raporda belirtilir.

## 6. Lint ve statik analiz
Global lint bastırmaları istisna olmalıdır. `allow`/`ignore` kuralları mümkün olduğunca en dar kapsamda ve gerekçeli kullanılır. `dead_code` gibi geniş bastırmaların etkisi ayrıca değerlendirilir. Otomatik düzeltme yalnızca açıkça onaylanmış değişiklik işinin kapsamındaysa yapılır.

## 7. Yayın kapıları (release gates)
Yayın adayı aşağıdakileri sağlamalıdır:
- Kabul kriterleri tamamlanmış.
- İlgili testler başarılı; başarısız/atlanmış testler açıklanmış.
- Kritik ve yüksek önem dereceli açık hata yok veya proje sahibi açıkça kabul etmiş.
- Public API ve uyumluluk etkisi incelenmiş.
- CPU/GPU ve platform iddiaları kanıtlanmış.
- Güvenlik kontrolleri ve izin sınırları doğrulanmış.
- Dokümantasyon, changelog ve sürüm numarası tutarlı.
- Temiz kurulum/build yolu doğrulanmış.
- Bilinen sınırlamalar ve geri alma yöntemi kaydedilmiş.

## 8. Sürümleme
Semantik sürümleme ilkeleri:
- MAJOR: uyumsuz public API veya davranış değişimi.
- MINOR: geriye uyumlu yeni kabiliyet.
- PATCH: geriye uyumlu hata düzeltmesi.
Sürüm numaraları manifestler, crate'ler, changelog ve dokümanlarda tutarlı olmalıdır. Mevcut proje politikası farklıysa önce bu fark belgelenir; sessizce değiştirilmez.

## 9. Yayın raporu
Her yayın için sürüm, commit, değişiklik özeti, test matrisi, bilinen sorunlar, platform durumu, güvenlik notları ve geri alma adımları hazırlanır.

## 10. Yayın sonrası
Kullanıcı raporları, regresyonlar, performans sapmaları ve güvenlik olayları backlog'a kaydedilir. Acil düzeltmeler de aynı test ve inceleme ilkelerine tabidir.
