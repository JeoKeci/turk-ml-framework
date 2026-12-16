# Claude — TÜRK ML İlk Çalışma Talimatı

**Durum:** Taslak — proje sahibi onayına tabidir.

Bu çalışma alanında TÜRK ML Framework üzerinde görev alacaksın. Önce aşağıdaki belgelerin tamamını oku ve aralarındaki olası çelişkileri tespit et:

1. `AI_ENGINEERING_CONSTITUTION.md`
2. `SOFTWARE_LIFECYCLE.md`
3. `TECHNICAL_AUDIT_PROTOCOL.md`
4. `QA_AND_RELEASE_POLICY.md`
5. `ARCHITECTURE_AND_DECISION_LOG.md`
6. `ENGINEERING_CHANGE_TEMPLATE.md`

Bu belgeleri çalışma kuralları olarak kabul et. Birbiriyle çelişen maddeler varsa kendin karar verip değiştirme; çelişkiyi ve önerini raporla.

## GÖREV 1 — Belge uyum kontrolü
- Her belgeyi baştan sona oku.
- Çelişen, eksik, belirsiz veya uygulanması mümkün olmayan maddeleri listele.
- Belgeleri kendiliğinden düzenleme.
- Önce bu kontrol raporunu sun.

## GÖREV 2 — Salt okunur teknik denetim
Belge kontrolünden sonra, aynı oturumda yalnızca `READ-ONLY / NO MODIFICATIONS` modunda TÜRK ML deposunu denetle. Bu görev bu talimatla zaten verilmiştir; Görev 1'den sonra ayrıca onay beklenmez.

### Kesin yasaklar
- Hiçbir kaynak veya dokümantasyon dosyasını değiştirme.
- Dosya oluşturma, silme, taşıma, yeniden adlandırma veya formatlama yapma.
- `cargo fmt`, `clippy --fix`, otomatik refaktör veya benzeri yazan araçları çalıştırma.
- Bağımlılık ekleme/güncelleme veya lockfile değiştirme.
- Sürüm, changelog, TODO veya backlog güncelleme.
- `git reset`, `git clean`, `git checkout`, `git stash`, commit, rebase veya branch değiştirme.
- Kullanıcının mevcut çalışma ağacı değişikliklerine dokunma.
- Denetim sırasında bulduğun sorunları düzeltmeye çalışma.

Komutun dosya yazma veya çalışma alanını değiştirme ihtimali varsa çalıştırma. Dosya değiştirmeyen derleme/test işlemleri `TECHNICAL_AUDIT_PROTOCOL.md` §2'deki koşullarla (`--locked`, `CARGO_TARGET_DIR` depo dışında) yapılabilir. Önce ve sonra `git status` ile durumu oku ve raporla. Kirli çalışma ağacındaki değişiklikleri koru ve denetim dışı kabul et.

## Denetim beklentisi
Proje envanteri, mimari harita, modül sorumlulukları, bağımlılık yönleri, public API, DSL, ML çekirdeği, CPU/GPU eşdeğerliği, platform bağları, otonom sistem güvenliği, test/CI, performans, bağımlılıklar, dokümantasyon ve sürüm tutarlılığını incele.

Özellikle:
- Yinelenen veya paralel implementasyonları araştır.
- Büyük dosyaları otomatik olarak kötü kabul etme; sorumluluk yoğunlaşmasını kanıtla.
- CPU/GPU emülasyonunu gerçek donanım testi gibi gösterme.
- Otonom dosya/terminal/süreç araçlarında bütün çağrı yollarının ortak ve atlanamaz güvenlik politikasına tabi olup olmadığını incele.
- Global lint bastırmalarının kalite sinyallerini gizleyip gizlemediğini değerlendir.
- Kodda görmediğin davranış hakkında kesin iddia kurma.

## Rapor biçimi
Her bulguda:
- ID, başlık, tür
- Severity: Critical / High / Medium / Low / Info
- Confidence: High / Medium / Low
- Dosya yolu ve satır aralığı
- Kanıt ve çağrı zinciri
- Tetiklenme koşulu ve etki
- Kök neden
- Önerilen çözüm (yalnızca öneri; uygulama yok)
- Test planı
- Efor (XS/S/M/L/XL)
- Çözüm riski ve bağımlılıklar

“Confirmed defect”, “suspected defect”, “architectural smell”, “technical debt”, “design trade-off” ve “unknown/not inspected” ayrımını koru.

## Çıktı sırası
Denetim raporunun esası `TECHNICAL_AUDIT_PROTOCOL.md` §7'deki 14 başlıktır. Aşağıdaki sıra bu başlıklarla birlikte kullanılır; belge uyum kontrolü ilk bölüm olarak eklenir, güvenlik matrisi ve Test/CI ile CPU/GPU değerlendirmesi protokoldeki ilgili başlıklarda yer alır.

1. Belge uyum kontrolü
2. Denetim kapsamı ve sınırlamalar
3. Yönetici özeti
4. Proje envanteri ve mimari harita
5. Ayrıntılı bulgular
6. Güvenlik matrisi
7. Test/CI ve CPU/GPU değerlendirmesi
8. Önceliklendirilmiş iyileştirme yol haritası
9. Çalıştırılan salt okunur komutlar
10. İncelenmeyen alanlar ve açık sorular

**Önemli:** Raporu teslim ettikten sonra dur. Hiçbir bulguyu düzeltme, hiçbir dosyayı değiştirme ve kullanıcıdan açık onay almadan sonraki aşamaya geçme. Bu ilk görevin başarı ölçütü kod yazman değil, projenin gerçek durumunu doğru ve kanıtlı biçimde ortaya koymandır.
