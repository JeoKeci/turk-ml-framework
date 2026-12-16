# TÜRK ML — Software Development Lifecycle

**Durum:** Taslak — proje sahibi onayına tabidir.

## 1. Yaşam döngüsü
Her iş aşağıdaki aşamalardan geçer:
1. Talep ve kapsam tanımı
2. Mevcut durum keşfi
3. Etki ve risk analizi
4. Tasarım önerisi
5. Proje sahibi onayı (tasarım önerisinin onayı)
6. Uygulama
7. Test ve doğrulama
8. Dokümantasyon ve karar kaydı
9. İnceleme ve kabul (ana dala birleştirme; kalıcı ürün değişikliği)
10. Sürümleme / yayın veya backlog'a geri dönüş

Aşamalar atlanacaksa nedeni ve riski açıkça kaydedilir. Hangi işlerin ayrıca onay gerektirdiği `AI_ENGINEERING_CONSTITUTION.md` §2.1'de, kalıcı ürün değişikliğinin tanımı §2.2'dedir.

## 2. İş sınıfları
- **Bug:** Beklenen davranıştan doğrulanabilir sapma.
- **Refaktör:** Dış davranışı değiştirmeden iç yapıyı iyileştirme.
- **Feature:** Kullanıcıya veya API tüketicisine yeni kabiliyet.
- **Security:** Yetki, izolasyon, veri güvenliği veya saldırı yüzeyi.
- **Performance:** Ölçülebilir kaynak veya gecikme iyileştirmesi.
- **Maintenance:** Bağımlılık, dokümantasyon, CI ve bakım işi.
- **Research/Spike:** Üretim koduna doğrudan girmeyen, sınırlı araştırma.

Bir iş birden fazla sınıfa girebilir; birincil sınıf belirtilir.

## 3. Kapsam kontrolü
Her iş için amaç, kapsam içi, kapsam dışı, kabul kriterleri ve riskler yazılır. AI talep edilmemiş özellikleri “faydalı olur” gerekçesiyle ekleyemez. Yan iş keşfedilirse ayrı backlog maddesi olarak önerir.

## 4. Keşif ve etki analizi
Uygulama öncesi:
- İlgili modüller, public API ve çağıranlar bulunur.
- Veri akışı ve hata akışı incelenir.
- Platform hedefleri belirlenir.
- Test ve CI kapsamı kontrol edilir.
- Güvenlik izinleri ve yan etkiler listelenir.
- Eski davranış ve uyumluluk gereksinimleri kaydedilir.

## 5. Değişiklik tasarımı
Öneri; değişecek dosyaları, değişiklik nedenini, alternatifleri, riskleri, test planını ve geri alma yöntemini içermelidir. Büyük değişiklikler küçük ve doğrulanabilir parçalara ayrılır.

## 6. Uygulama kuralları
- En küçük yeterli değişiklik tercih edilir.
- Mevcut kod stili ve mimari sözleşmeler izlenir.
- Yeni bağımlılık için gerekçe, bakım durumu, lisans ve alternatifler değerlendirilir.
- API kırılması varsa açıkça belirtilir ve sürümleme etkisi değerlendirilir.
- Hata durumları sessizce yutulmaz.
- Kaynak dosyalardaki kullanıcı değişiklikleri korunur.
- Onaylanmış işin kapsamındaki rutin uygulama ve testler için tekrar izin istenmez.
- Açık bir PR'ın kapsamı içindeki rutin inceleme düzeltmeleri (ör. otomatik inceleme bulgusu) önceden onaylıdır; kapsamı genişleten değişiklik ayrıca onaylanır.

## 7. Git çalışma güvenliği
İşe başlamadan `git status` ve mevcut branch incelenir. Kullanıcıya ait değişiklikler asla sıfırlanmaz, stash edilmez, üzerine yazılmaz veya otomatik biçimlendirmeyle değiştirilmez. Temiz başlangıç noktası yoksa durum raporlanır ve onay beklenir. Büyük işler için ayrı branch kullanılabilir; bu zorunlu kural değildir.

**Ortam kısıtı:** AI'ın mevcut çalışma ortamı yalnızca tek bir çalışma dalına itme izni verir. Bu nedenle PR'lar aynı daldan sırayla açılır ve bir PR açıkken o dala yapılan her commit o PR'ın kapsamına girer. Ayrıntılar ve sonuçları: `docs/adr/0002-tek-calisma-dali.md`.

## 8. İnceleme ve kabul
Her değişiklik için diff gözden geçirilir. Test sonuçları, bilinen sınırlamalar ve kalan riskler raporlanır. “Test edildi” ifadesi yalnızca gerçekten çalıştırılan testler için kullanılır.

## 9. Bakım ritmi
- Her PR/değişiklik: diff, test, güvenlik ve dokümantasyon kontrolü.
- Her geliştirme döngüsü: backlog ve teknik borç gözden geçirme.
- Aylık: bağımlılıklar, CI, uyarılar, kullanılmayan kod ve güvenlik izinleri.
- Sürüm öncesi: tam regresyon, platform matrisi, sürüm notları ve temiz kurulum doğrulaması.
- Büyük mimari değişiklik sonrası: mimari harita ve karar kayıtlarını güncelleme.

## 10. Backlog yönetimi
Resmî backlog GitHub Issues'tır. `TODO.md` yol haritası ve faz listesi olarak kalır; tek tek iş maddeleri issue olarak açılır.

Her madde için kimlik, açıklama, gerekçe, öncelik, etki, bağımlılık, kabul kriteri ve durum tutulur. AI backlog maddesini (issue) kullanıcı onayı olmadan kapatamaz, silemez veya kapsamını değiştiremez.
