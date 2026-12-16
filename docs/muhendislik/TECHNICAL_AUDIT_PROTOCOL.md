# TÜRK ML — Technical Audit Protocol

**Durum:** Taslak — proje sahibi onayına tabidir.

## 1. Denetimin amacı
Projenin gerçek teknik durumunu kanıta dayalı biçimde ortaya çıkarmak; mimari riskleri, güvenlik açıklarını, teknik borcu, test boşluklarını ve öncelikli iyileştirmeleri belirlemek.

## 2. İlk denetim modu: kesinlikle salt okunur
**`READ-ONLY / NO MODIFICATIONS`**

Denetim boyunca:
- Kaynak kod, test, yapılandırma veya dokümantasyon dosyası değiştirilmez.
- Dosya oluşturulmaz, silinmez, taşınmaz veya yeniden adlandırılmaz.
- Formatter, linter --fix, otomatik refaktör veya kod üretim aracı çalıştırılmaz.
- Bağımlılık eklenmez/güncellenmez; lockfile değiştirilmez.
- Sürüm numarası, changelog, TODO veya backlog düzenlenmez.
- Build/test çalıştırılacaksa yalnızca yan etkileri önceden anlaşılmış, çalışma alanını değiştirmeyen komutlar seçilir. Yan etkisi belirsiz komut çalıştırılmaz.
- Dosya değiştirmeyen ve çalışma alanına zarar vermeyen derleme/test işlemleri kontrollü olarak yapılabilir:
  - Cargo komutlarında `--locked` kullanılır (lockfile değişmez).
  - `CARGO_TARGET_DIR` depo dışına yönlendirilir (derleme çıktısı çalışma ağacına yazılmaz).
  - Başka yan etkisi olabilecek bir komut (ağ erişimi, dosya üretimi, sistem ayarı) çalıştırılmadan önce değerlendirilir; değerlendirme raporda yer alır.
- Git reset, checkout, clean, stash, commit, rebase veya branch değiştirme yapılmaz.
- Kullanıcı değişikliklerine dokunulmaz.

Bir denetim aracı dosya yazacaksa çalıştırılmaz; risk raporlanır.

## 3. Git ve başlangıç güvenliği
Önce `git status`, branch ve son commit bilgisi okunur. Denetim bitince `git status` yeniden okunur; iki durum da raporda yer alır ve çalışma ağacının değişmediği gösterilir. Kirli çalışma ağacı varsa mevcut değişiklikler listelenir; bunlar denetim dışı kabul edilir. Temiz bir audit branch gerekiyorsa yalnızca önerilir; bu ilk denetimde oluşturulmaz.

## 4. Denetim kapsamı
### 4.1 Envanter
Workspace, crate, modül, dosya, örnek, test, benchmark, script, CI ve dokümantasyon envanteri.

### 4.2 Mimari
Katmanlar, bağımlılık yönleri, public API, modül sorumlulukları, döngüsel/yoğun bağımlılıklar, paralel implementasyonlar ve sınır ihlalleri.

### 4.3 DSL
Lexer, parser, AST/nesne modeli, yorumlayıcı/çalıştırma motoru, eski-yeni yollar, uyumluluk köprüleri ve hata raporlama.

### 4.4 ML çekirdeği
Tensor/shape/dtype, katmanlar, model, optimizer, loss, eğitim/durum kaydı, checkpoint ve sayısal kararlılık.

### 4.5 CPU/GPU
Backend sözleşmeleri, CPU-GPU eşdeğerliği, fallback davranışı, bellek sahipliği, kopyalama, senkronizasyon, hata yönetimi ve gerçek donanım testleri ile emülasyon ayrımı.

### 4.6 Platformlar ve arayüzler
CLI, GUI/Kokpit, Python, WASM, web playground, VS Code ve diğer bağların çekirdekle ilişkisi.

### 4.7 Otonom sistem ve güvenlik
Terminal, dosya erişimi, süreç yönetimi, refaktör, araç çağrıları, ağ erişimi, yetkilendirme, sandbox, kullanıcı onayı, audit log ve bütün çağrı yolları.

### 4.8 Kalite ve bakım
Test kapsamı, CI, lint uyarıları, global allow/ignore kuralları, bağımlılıklar, lisanslar, doküman-kod uyumu ve sürüm tutarlılığı.

### 4.9 Performans
Benchmark varlığı, tekrar edilebilirlik, bellek ve veri aktarım maliyetleri; ölçüm olmayan iddialar.

## 5. Bulgu sınıflandırması
**Severity**
- **Critical:** İstismar edilebilir ciddi güvenlik sorunu, veri kaybı veya temel sistem bütünlüğü riski.
- **High:** Önemli güvenlik, doğruluk, kararlılık veya mimari kırılma riski.
- **Medium:** Belirli koşullarda ciddi etki veya sürdürülebilirlik sorunu.
- **Low:** Sınırlı etki, bakım/okunabilirlik sorunu.
- **Info:** Gözlem, açıklama veya iyileştirme fırsatı.

**Confidence**
- **High:** Doğrudan kod/test/çalıştırma kanıtı.
- **Medium:** Güçlü işaretler var ancak tüm yol doğrulanmadı.
- **Low:** Kısmi inceleme veya varsayım; doğrulama gerekli.

**Bulgu türü**
- Confirmed defect
- Suspected defect
- Architectural smell
- Technical debt
- Design trade-off
- Unknown / not inspected

## 6. Her bulgu için zorunlu şablon
- ID ve kısa başlık
- Tür, severity, confidence
- Dosya yolu ve mümkünse satır aralığı
- Kanıt (kod yolu, çağrı zinciri, test veya komut)
- Tetiklenme koşulu
- Etki ve olası sonuç
- Neden / kök neden
- Önerilen çözüm (uygulanmış değil)
- Gerekli test ve doğrulama
- Tahmini efor (XS/S/M/L/XL)
- Çözüm riski ve bağımlılıklar
- Açık sorular / doğrulanamayan noktalar

## 7. Rapor çıktıları
Denetim raporunun esası aşağıdaki 14 başlıktır. Başka bir belgede (ör. `CLAUDE_INITIAL_INSTRUCTIONS.md`) farklı bir sıra geçiyorsa bu liste geçerlidir.

1. Yönetici özeti
2. İncelenen kapsam ve incelenmeyen alanlar
3. Proje envanteri
4. Mimari harita ve bağımlılık özeti
5. Public API ve platform matrisi
6. DSL/ML/CPU-GPU değerlendirmesi
7. Güvenlik yetki matrisi ve bulgular
8. Test/CI/kalite değerlendirmesi
9. Performans ve benchmark değerlendirmesi
10. Dokümantasyon/sürüm tutarlılığı
11. Önceliklendirilmiş bulgu listesi
12. Aşamalı iyileştirme yol haritası
13. Denetim sırasında çalıştırılan komutlar ve sonuçları
14. Denetim sınırlamaları

## 8. Önceliklendirme
Önce Critical ve High; ardından veri kaybı, güvenlik ve doğruluk riski taşıyan Medium bulgular. Büyük refaktörler küçük, bağımsız ve test edilebilir aşamalara bölünür. Sadece dosya boyutu veya estetik gerekçeyle refaktör önerilmez.

## 9. Denetim sonu
Denetim raporu teslim edilir ve kullanıcı kararı beklenir. Otomatik düzeltme, temizlik, refaktör veya backlog güncellemesi yapılmaz. Herhangi bir değişiklik için ayrı talep ve onay gerekir.
