# ADR-0012: İstemciden bağımsız, işleme bağlı onay

- **Durum:** Accepted (bu ADR'yi ekleyen PR'ın birleşmesiyle). ADR-0011'i kısmen değiştirir.
- **Tarih:** 2026-12-20
- **Sahip/onay:** Proje sahibi (AetherS). 20 Aralık 2026'da S-01 iş planını onayladı ("plana onay veriyorum"). Plan, kod değişikliklerinden önce bu ADR'nin ayrı bir PR olarak kabul edilmesini şart koşuyor.

## Bağlam

ADR-0011 ile `guvenlik::Onay` belirteci geldi. Dosya yazan, komut çalıştıran ve süreç sonlandıran fonksiyonlar `pub(crate)` oldu. Depo dışında kurulan bir crate ile yapılan denetim (bulgu S-01) ADR-0011'in iki vaadinin tuttuğunu gösterdi:
- `Onay` crate dışında kurulamıyor.
- Yan etki fonksiyonlarına crate dışından erişilemiyor.

Aynı denetim, onay sınırının şu noktalarda açık kaldığını da gösterdi:
1. **Onay neye verildiğini bilmiyor.** `TurkSistem::onayla()` "o an ne bekliyorsa" onu çalıştırıyor. Depo dışı kodun `mesaj_isle` + `onayla()` çağrısı, pencere açılmadan bir kabuk komutunu gerçekten çalıştırdı. Gösterilen ile onaylananın aynı olduğunu yalnız GUI'nin kendi disiplini sağlıyor; kütüphane sağlamıyor.
2. **Yetki mesajla taşınıyor.** `VekilKomut::OptimizasyonOnayla(liste)` ve `VekilKomut::OtonomMod(true)` mesajını gönderen herkes Vekil'e `Onay` ürettiriyor.
3. **Arka kapılar var.** `SistemVekili::otonom_mod_ayarla(true)` pencere ve kayıt olmadan otonom modu açıyor. `guvenlik::ayar_degistir` izinli kökü genişletebiliyor.
4. **Denetim kaydı kaynağı göstermiyor.** Yukarıdaki çağrı `"olay":"onaylandi"` olarak kaydedildi. Kayıtta onayın kaynağı ve istemcisi yok.
5. **Sohbette `evet` bağsız.** Vekil sonlandırmasını, sohbette gösterilmemiş bir listeyle onaylıyor. Aynı mesaj asistana da ayrıca gidiyor.

Kokpit bugün tek istemci, ama CLI ve LSP (ADR-0009'a göre 0.9.x) gibi istemciler aynı otomasyonu kullanabilir. Anayasa §6B güvenlik kontrolünün "tek bir GUI onayına bağlı kalmamasını" ister.

## Karar

### 1. Tehdit modeli
Onay sınırı şunlara karşı korur:
- model çıktısı, sohbet metni ya da bir araç sonucunun insan onayı olmadan yan etki üretmesi;
- gösterilenden farklı bir planın onaylanması ve onaydan sonra hedef veya parametre değişmesi;
- bir istemcinin ya da gelecekteki kodun onay **çağrısı yapmadan** yürütmesi veya yetkiyi bir mesajla taşıması (yürütme, ancak açık bir `onayla(kimlik, kaynak, istemci)` çağrısıyla doğan `OnaylanmisIstek` ile mümkündür);
- denetim kaydında yanlış kaynak;
- crate içinde gerekçesiz `Onay` üretimi.

Onay sınırı şunlara karşı **koruyamaz**, ve bunlar açıkça kalan risktir:
- **Kütüphaneyi gömen programın kendisi.** Aynı süreçteki kod `std::fs` ve `std::process` ile her şeyi yapabilir. Bu yüzden yetki taşımayan yardımcılar (`atomik_yaz`, `yedek_al`, `zaman_asimli_calistir`) sınır sorunu sayılmaz.
- **Bir istemcinin "insan onayladı" beyanının doğruluğu.** `OnayIstegi` alan bir istemci, isteği göstermeden ya da insana sormadan `onayla(..)` çağırabilir; kütüphane bunu engelleyemez. Kütüphane beyanı ölçülebilir kılar (belirli istek, kaynak, istemci adı kayıtta görünür) ama doğrulayamaz. Bu yüzden onay çağrısı yapan her istemci **güvenilen istemcidir** (bugün yalnız Kokpit) ve yeni bir istemci, onay çağrısını yalnız kullanıcı eyleminin (düğme, sohbet onayı) işleyicisinde yapmasıyla incelemeden geçer (§4 kural 6).

### 2. Model
`otomasyon::onay` modülü eklenir. Modülün egui ve tokio bağımlılığı yoktur.

| Tip | Rolü |
|---|---|
| `OnayKimligi` | Süreç içinde tekil, artan, yeniden kullanılmayan istek numarası |
| `OnayIstegi` | Değişmez işlem planı ve kimliği. Yalnız crate kurar; `Clone` ve `&mut` erişimi yoktur. Okuma: `kimlik()`, `pencere()`, `sohbet_metni()`, `yetki_sinifi()` |
| `OnayKaynagi` | `Pencere` \| `Sohbet`: istemcinin beyan ettiği insan onayı kanalı |
| `OnaylanmisIstek` | `OnayIstegi::onayla(self, kaynak, istemci)` ile isteği tüketerek doğar. Tek kullanımlıktır ve yalnız yürütücü kabul eder |

- `Onay` belirteci yürütme yeteneği olarak kalır (ADR-0011). Artık yalnız `OnaylanmisIstek`'ten üretilir. `Onay::kullanici_onayladi` yalnız `#[cfg(test)]` olur.
- Onaylanan nesne ile yürütülen nesne Rust sahipliği sayesinde aynı değerdir. Süreç içinde özet veya kriptografi gerekmez.
- **Programatik onay** yalnız **otonom yetki** olarak vardır:
  - Bir insanın bir `OtonomYetki` isteğini onaylamasıyla doğar.
  - Tek bir yetki sınıfıyla (süreç sonlandırma) sınırlıdır.
  - Süreç ömrüyle sınırlıdır; diske yazılmaz.
  - Her otonom eylem yetkinin `onay_id`'sini taşır.
  
  Yetkiyi azaltmak (otonom modu kapatmak) onay gerektirmez.
- **Sohbet onayı** şu kurallara uyar:
  - Yalnız içeriği sohbette kütüphanenin metniyle (`sohbet_metni()`) gösterilmiş ve hâlâ bekleyen **tek** bir isteğe bağlanır.
  - Belirsizlikte onay verilmez.
  - Onay olarak tüketilen mesaj asistana ayrıca gönderilmez.
  - Karar, kütüphanedeki tek bir saf fonksiyondadır. İstemciler bu mantığı kopyalamaz.
  - İlk aşamada sohbet onayı yalnız süreç sonlandırma listeleri için açıktır. Tam içerik gerektiren planlar pencereye bağlı kalır.
- **Denetim kaydı:**
  - Her satıra `onay_id`, `kaynak` (`pencere`, `sohbet`, `otonom`, `istemci` ya da `sistem`) ve `istemci` alanları eklenir.
  - İstemcinin kullanabildiği genel kayıt fonksiyonu her zaman `kaynak: "istemci"` yazar. Çekirdek olayları yalnız crate içi kod yazar.
  - `onaylandi` kaydı yazılamazsa onay oluşmaz.

### 3. API sınırı
| Bugün | Karar |
|---|---|
| `SistemVekili::otonom_mod_ayarla(bool)` pub | Kapanır. Açma yalnız onaylanmış otonom yetki isteğiyle; kapatma onaysız |
| `VekilKomut::OptimizasyonOnayla(..)`, `OtonomMod(bool)` | Bunların yerine `VekilKomut::Yurut(OnaylanmisIstek)` ve `OtonomKapat` gelir |
| `TurkSistem::onayla()`, `AsistanBeyni::bekleyeni_onayla()` | Kimlik + kaynak zorunlu. Eski kimlik reddedilir ve `onay_eskidi` yazılır |
| `guvenlik::ayar_degistir` pub | `pub(crate)` olur. Kök seçimi `TURK_CALISMA_KOKU` ile yapılır |
| `guvenlik::denetim_kaydet` pub | İstemci kaydı olur (`kaynak: "istemci"`) |
| `arac_calistir(.., Option<&Onay>)`, `zincir_yurut(.., Option<&Onay>)` | İmza aynı kalır |

### 4. Yeni istemciler için kurallar
1. İstemci `Onay`, `OnayIstegi` ya da `OnaylanmisIstek`'i kendi başına **kuramaz**; yalnız kütüphanenin oluşturduğu bir isteği onaylayabilir. Bu kural derleyiciyle zorlanır. Onay çağrısının gerçekten bir insan eyleminden geldiği derleyiciyle zorlanamaz (§1, kalan risk).
2. Her istemci sabit bir adla onaylar (`"kokpit"`, ileride `"cli"`, `"lsp"`). Ad kayıtta görünür.
3. Süreç dışı bir istemcide (ör. JSON-RPC) yalnız istek kimliği ve gösterim verisi taşınır. `OnaylanmisIstek` serileştirilmez ve kimlikler tek kullanımlıktır. Bekleyen istekleri sunucu tarafında tutan defter ancak o zaman eklenir.
4. `onay` modülünde istemciden bağımsız sözleşme testleri bulunur. Her yeni istemci kendi uyarlayıcısı için entegrasyon testi ekler.
5. S-01 kanıtındaki derlenmemesi gereken çağrılar `compile_fail` doctest'leri olarak tutulur.
6. Yan etki üreten yeni bir `pub` fonksiyon ya `OnaylanmisIstek` ya `&Onay` alır. Bir istemcide `onayla(..)` çağrısı yalnız kullanıcı eyleminin işleyicisinde yer alır. İncelemede ikisi de kontrol edilir.
7. İkinci gerçek istemci onay akışına ihtiyaç duyduğunda `onay` modülü ve denetim kaydı, eframe bağımlılığı olmayan hafif bir crate'e taşınır. Bu taşıma ayrı bir ADR ile yapılır.

## Alternatifler
- **Yalnız belge:** Kanıtlanan açıklar kalır.
- **Dar kapatma:** Yalnız arka kapılar kapanır ve kayda kaynak eklenir. Gerekli ama yetersiz, çünkü onayı plana bağlamaz. Bu yüzden bu kararın ilk adımları olarak içinde yer alır.
- **Onay penceresini crate'e taşımak:** Modeli GUI'ye bağlar ve CLI ile LSP için işe yaramaz.
- **İmzalı belirteç, plan özeti veya ayrı onay süreci:** Süreç içinde Rust sahipliği aynı güvenceyi bağımlılıksız verir. Yeni bağımlılık ve altyapı anayasa §4'e aykırı. Süreç dışı istemci geldiğinde yeniden değerlendirilir.
- **Merkezi bekleyen istek defteri:** Süreç içinde gerekmez. Bugün eklemek kullanılmayan katman olur.

## Gerekçe
Onay, istemciden bağımsız olarak belirli ve değişmez bir plana bağlanır. Mesajla yetki taşınamaz. Kaynak kayıtta doğru görünür. Crate içinde bile `Onay` yalnız onaylanmış bir istekten doğar. Bunun için yeni bağımlılık, trait, servis veya crate gerekmez.

## Sonuçlar
- **Olumlu:**
  - ADR-0011'in "crate içinde `kullanici_onayladi` hâlâ bir sorumluluktur" sonucu kapanır.
  - Vekil'in onay durumu ikiliden kütüphaneye taşınır.
  - Sohbet onayı da aynı modele bağlanır.
- **Olumsuz:**
  - `turk-sistem` genel API'si değişir. Crate yayımlanmıyor ve tek istemci aynı PR'larda uyarlanır.
  - Eski onaylar reddedildiği için kullanıcı nadiren yeniden onay verir. Bu bilinçli bir fail-closed tercih.
- **Kalan risk:** Bir istemcinin insan onayı beyanı doğrulanamaz (§1).

## Güvenlik etkisi
Anayasa §6B'yi uygular. Onay bütün istemcilerde aynı modelle, belirli bir plana ve tek yetki sınıfına bağlı olarak uygulanır ve denetim kaydında kaynağıyla görünür.

## Performans etkisi
Yok. Bir sayaç ve sahiplik taşıması.

## Uyumluluk/API etkisi
- §3 tablosundaki değişiklikler.
- Denetim kaydında yeni alanlar eklenir; mevcut alanlar ve olay adları korunur.
- ADR-0001 gereği paket sürümü yükseltilmez.

## Test/doğrulama
- Kanıt crate'indeki derlenmesi gereken ve gerekmeyen çağrılar `compile_fail` doctest'leri olur.
- Sözleşme testleri: eski kimlik reddi, tek kullanım, gösterilen = yürütülen, kayıt alanları, istemci kaydının çekirdek olayı taklit edememesi, kayıt yazılamazsa onayın oluşmaması, sohbet kararı tablo testi.
- Otonom yetki testleri.
- S-01 kanıt crate'i değişikliklerden sonra yeniden çalıştırılır.

## Uygulama sırası
Her biri ayrı bir PR:
1. Denetim kaydı kaynağı.
2. Arka kapıların kapatılması.
3. Asistan akışında işleme bağlı onay.
4. Vekil akışı ve otonom yetki.
5. Sohbet onayı ve SECURITY.md güncellemesi.

Her PR tek başına geri alınabilir; geri alma ters sırada yapılır.

## İlgili kararlar ve dosyalar
- [ADR-0011](0011-otomasyon-onay-siniri.md): kısmen değiştirilir. Belirteç ve `pub(crate)` yan etki fonksiyonları korunur. `Onay`'ın Vekil mesajlarından üretilmesi kalkar.
- [ADR-0004](0004-onay-politikasi.md), [ADR-0009](0009-bilerek-ertelenenler.md), [ADR-0001](0001-yol-haritasi-ve-crate-surumleri.md)
- [AI_ENGINEERING_CONSTITUTION §4, §5, §6B, §7](../muhendislik/AI_ENGINEERING_CONSTITUTION.md)
- `crates/turk-sistem/src/otomasyon/guvenlik.rs`, `vekil.rs`, `crates/turk-sistem/src/asistan/`

## Kaynaklar
- Denetim bulgusu S-01: depo dışı derleme ve çalışma kanıtı (proje dosyaları, `denetim/kararlar/S-01-vekil-onay-siniri.md`).
- S-01 iş planı (proje dosyaları, `denetim/is-planlari/S-01-is-plani.md`) ve proje sahibinin 20 Aralık 2026 tarihli onayı.
