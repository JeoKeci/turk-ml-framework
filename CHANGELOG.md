# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Bu dosyadaki köşeli parantezli başlıklar paket (crate) sürümleridir. Girdilerde parantez
içinde geçen yol haritası etiketleri ("(0.7.3)", "(0.7.4)" gibi) bir iş aşamasını gösterir;
sürüm ya da yayın iddiası değildir ([ADR 0001](docs/adr/0001-yol-haritasi-ve-crate-surumleri.md)).
Son yayımlanan sürüm [0.5.1]'dir.

## [Unreleased]

### Fixed

- **GPU eğitimi: kendinden emin yanlış tahminde gradyan kayboluyordu** — 0.5.0'da CPU yolunda
  düzeltilen sorun GPU yolunda (`hesap_egitim.wgsl`) duruyordu: doğru sınıfın olasılığı 1e-7'nin
  altına inince gradyan olması gerekenin küçük bir kesrine düşüyor, f32'de tam 0 olabiliyordu.
  Son katman `yogun` + softmax / sigmoid ve kayıp `capraz_entropi` / `ikili_capraz_entropi` ise GPU
  da artık CPU gibi doğrudan `p − y` türevini kullanıyor. Olağan bölgede sonuç değişmiyor.
- `examples/xor.turk` ve Ders 1, `f32` ile kurulan `turk` komutunda XOR'u öğrenemiyordu: küçük
  `relu` ağı bazı başlangıç ağırlıklarında takılıyordu. Örnekler artık `tanh` kullanır; sonuçları
  `f32` ve `f64` derlemelerinde sınanır.
- Playground ve web Kokpit (ALPER) yayında açılmıyordu: iş akışı Chart.js'i önbellekten gelen
  klasör yüzünden yanlış yere kopyalıyordu. Sayfaların kullandığı bir dosya eksikse yayın artık
  durur.
- Web Kokpit (ALPER) yanıtları: «72 fahrenheit kaç derece» doğru yöne çevrilir, eksi sıcaklıklar
  eksi kalır, «bir saatlik sayaç» 1 saat kurar; «karekök 16», «12 çarpı 7», «2 üzeri 8» ve yüzde
  hesapları çalışır. İlgisiz bilgi kartı gösterilmez («neresi» → NER gibi).
- Web Kokpit tanımadığı cümleyi kendiliğinden Wikipedia ve GitHub'a göndermez; arama düğmesi sunar.

## [0.5.1] — 2026-12-23

Gerçek Türkçe veriyle eğitilen örnek, çok daha hızlı sözlük eğitimi ve 0.5.0'ın gerçek
kurulumlarında görülen pürüzlerin düzeltmeleri. Kokpit maddeleri `pip` ve `cargo` paketlerinde değil,
depodaki masaüstü uygulamasındadır.

### Added

- **Gerçek Türkçe veriyle duygu analizi örneği (#57)** — `examples/duygu_film.turk`, SentiTurca film
  yorumlarıyla (60.409 eğitim) eğitilir ve sabit test kümesinde %83,5 doğruluk, %78,3 dengeli
  doğruluk verir. Veri (CC BY-SA 4.0) depoda değildir; `scripts/duygu_film_indir.py` sabit sürümü
  indirip özetini doğrular. Kaynak, kıyaslar ve bilinen kusurlar: `data/duygu_film/README.md`.
- `turk calistir --sessiz dosya.turk`: ayrıntı günlüğünü gizler; betiğin çıktısı ve uyarılar kalır.
- Sürüm sayfasına kurulabilir VS Code eklentisi (`turk-dili.vsix`). Yayından sonra `pip` ve `cargo`
  paketleri temiz makinede kurulup denenir (`kurulum.yml`).

### Changed

- **Alt-sözcük (BPE) sözlüğü çok daha hızlı öğreniliyor** — çift sayıları her birleştirmede baştan
  sayılmıyor, yalnız değişen sözcüklerde güncelleniyor. 8.905 yorum ve 2.000 birimle
  `metin_veri_yukle` 94 saniyeden 2,4 saniyeye indi; öğrenilen sözlük aynı.

### Fixed

- `turk check`, `tahmin_metin(...)` sonucunda metin yöntemi çağıran betikleri artık «yok değerinin
  yöntemi yok» diye reddetmiyor.
- **Kokpit: başarısız otomatik onarım geri alınıyor** — «otonom derle» projeyi derlenir hâle
  getiremezse değiştirdiği dosyalar özgün hâline döner. Yarıda duran zincir, önceki adımların
  değişikliklerinin durduğunu ve yedeklerin yerini söyler.
- **Kokpit: Windows satır sonları bozulmuyor** — kod ekleme, yorum temizliği ve otomatik onarım
  dokunmadığı satırların `CRLF` / `LF` sonunu korur.
- `turk` çıktısı dosyaya ya da boruya yönlendirilince renk kodları yazılmıyor. `yazdir` çıktısı
  olduğu gibi kalır.
- Kokpit'in hafıza dosyası atomik yazılıyor; yazma yarıda kesilirse eski dosya sağlam kalır.

### Removed

- Kokpit'te hiçbir yoldan çağrılmayan GGUF ve «yerel beyin» iskeleti (#54). Asistan önceden de
  kural tabanlıydı; davranışı değişmedi.

## [0.5.0] — 2026-12-23

crates.io ve PyPI'daki ilk sürüm (`turk-ml`).

### Security

- **Kokpit: Wikipedia özetlerinde eksik etiket temizliği** — `kokpit/index.html` arama
  özetlerindeki HTML etiketlerini tek geçişli `/<[^>]+>/g` ile siliyordu; `<<i>b>`
  gibi iç içe girdi bu geçişten sonra yeni bir etiket bırakır (CodeQL
  `js/incomplete-multi-character-sanitization`, uyarı 1 ve 2). İki yer de artık
  `htmlToPlainText` kullanıyor: etiketler değişiklik kalmayana dek silinir, eşi olmayan
  `<` ve `>` atılır. Bu metin zaten `escapeHtml` / `renderMarkdownLite` ile kaçışlandığı
  için sayfada çalıştırılabilir bir açık yoktu; düzeltme ikinci savunma hattıdır. Testler:
  `node --test kokpit/testler/*.test.mjs` (CI'da «Kokpit JS testleri»).
- **Kokpit: kod cümleleri artık süreç sonlandırmıyor (davranış değişikliği)** — Zincir
  planlayıcı metinde «temizle», «optimize» ya da «vekil» alt dizesi görünce plana Vekil
  (süreç sonlandırma) adımı ekliyordu; «projeyi derle ve optimize et» ya da «uyarıları
  temizle» gibi kod istekleri de onaydan sonra açık uygulamaları kapatabiliyordu. Karar
  artık kelime düzeyinde: açık «vekil» kelimesi ya da temizlik fiili + sistem nesnesi
  («sistem», «bellek», «RAM», «süreç»…) birlikte ve hiçbir kod bağlamı («kod», «proje»,
  «derle», «uyarı», dosya yolu…) olmadan. Belirsizlikte süreç sonlandırılmaz; «sistemi
  temizle ve projeyi derle» Vekil adımı üretmez, «vekil» diyerek açıkça istenebilir.
  Denetim bulgusu S-02 (T2). Testler: `kod_cumleleri_surec_sonlandirma_uretmez`,
  `acik_sistem_istekleri_vekil_uretir`, `cok_adimli_mi_kod_optimizasyonunu_vekil_saymaz`.
- **Kokpit: süreç kimliği PID + ad + başlangıç zamanıyla doğrulanıyor** — Vekil bir süreci
  sonlandırmadan önce yalnız PID'in var olduğuna ve adın aynı olduğuna bakıyordu; kapanan
  sürecin PID'i aynı adlı başka bir sürece verilmişse o süreç sonlandırılabiliyordu. Yeni
  `SurecKimligi` (PID, ad, başlangıç zamanı) yalnız sistemden okunarak kurulur; sonlandırmadan
  hemen önce yeniden okunur ve tutmazsa, süreç yoksa ya da başlangıç zamanı okunamazsa süreç
  atlanır (`atlandi`, nedeniyle denetim kaydına). Vekil paneli ve zincir aynı tipi ve aynı
  doğrulamayı kullanır. `turk-sistem` iç API'si değişti (yayımlanmayan crate):
  `surec_adaylari()`, `VekilOlay::KritikYuk { adaylar }` ve `VekilKomut::OptimizasyonOnayla`
  artık `Vec<SurecKimligi>` taşır. Denetim bulgusu S-02 (K1).
- **Kokpit: zincirde sonlandırılacak süreçler onayda gösteriliyor ve yalnız onlar
  sonlandırılıyor** — Zincirdeki Vekil adımı onay penceresinde yalnız «en fazla 3 süreci
  sonlandır» yazıyordu; hangi süreçlerin kapanacağı onaydan sonra, yürütme anında
  seçiliyordu. Liste artık onay isteği oluşturulurken bir kez alınıyor, pencerede her süreç
  adı ve PID'iyle görünüyor ve yürütme yalnız bu listeyi (kimliği hâlâ tutanları)
  sonlandırıyor; onaydan sonra aday yeniden seçilmiyor. `ZincirAdimi`'ne `adaylar` alanı
  eklendi (`turk-sistem` iç API'si). Denetim bulgusu S-02 (L1).
- **Kokpit: denetim kaydı onayın kaynağını yazıyor** — Her satır artık `kaynak`
  (`sistem`, `istemci`, `bilinmiyor`), `onay_id` ve `istemci` alanlarını taşıyor; son ikisi
  onay bir isteğe bağlanana kadar `null` (ADR-0012). Kütüphanenin iç kayıt fonksiyonları
  (`guvenlik::denetim_kaydet`, `denetim_kaydet_zorunlu`) crate dışına kapandı; istemciler
  `guvenlik::istemci_olayi_kaydet` kullanır ve bu satırlar her zaman `kaynak: "istemci"`
  taşır, böylece istemci kütüphanenin `onaylandi` gibi olaylarını taklit edemez. `onaylandi`
  ve `otonom_acildi` şimdilik `kaynak: "bilinmiyor"` yazar. Eski satırlarda yeni alanlar yok;
  okuyucular eksik alanı «bilinmiyor» saymalı. Denetim bulgusu S-01.
- **Kokpit: iki arka kapı kapandı (kırıcı iç API değişikliği)** — `SistemVekili::otonom_mod_ayarla`
  otonom modu onay penceresi ve denetim kaydı olmadan açabiliyordu; kaldırıldı. Otonom mod
  bugün yalnız Vekil kanalındaki `VekilKomut::OtonomMod` ile açılır (onu da ADR-0012'nin
  sonraki adımı onaylanmış isteğe bağlayacak). `guvenlik::ayar_degistir` izinli yazma kökünü
  crate dışından genişletebiliyordu; artık `pub(crate)`. Proje klasörü yine
  `TURK_CALISMA_KOKU` ile seçilir. `turk-sistem` yayımlanmayan bir crate'tir; dış kullanıcı
  yok. Sekiz `compile_fail` doctest'i (CF-1..8, `otomasyon::guvenlik` modül belgesi) onay
  sınırını derleyiciyle sabitliyor. Denetim bulgusu S-01, ADR-0012 adım 2.
- **Kokpit: asistan onayı belirli bir isteğe bağlandı (kırıcı iç API değişikliği)** —
  `TurkSistem::onayla()` «o an ne bekliyorsa» onu çalıştırıyordu: pencere açıkken yeni bir
  mesaj bekleyen işlemi değiştirirse eski pencerenin «Onayla»sı yeni işlemi çalıştırırdı.
  Artık onay gerektiren her işlem için kütüphane bir `OnayIstegi` kurar (süreç içinde tekil
  `OnayKimligi`). `TurkSistem::onayla(kimlik, kaynak, istemci)` ve `reddet(kimlik, istemci)`
  yalnız şu an bekleyen isteğin kimliğini kabul eder; eski ya da kullanılmış kimlik hiçbir
  şey çalıştırmaz, `onay_eskidi` kaydı yazılır ve yeni istek beklemeye devam eder.
  `bekleyen_onay()` kimliği pencere içeriğiyle birlikte döndürür; Kokpit penceresi kararı
  bu kimlikle bildirir. `Onay` belirteci asistan akışında yalnız onaylanmış istekten doğar.
  Denetim kaydında `onay_istendi`, `onaylandi` ve yürütme adımları (`calistiriliyor`,
  `tamamlandi`…) aynı `onay_id`'yi taşır; `onaylandi` ve adımlarda `kaynak` artık
  `pencere` ya da `sohbet`, `istemci` Kokpit için `kokpit`. `onaylandi` kaydı yazılamazsa
  onay oluşmaz. Kütüphane `onayla` çağrısının bir insandan geldiğini doğrulayamaz; bu
  çağrıyı yapan istemci güvenilen istemcidir (ADR-0012 §1). Denetim bulgusu S-01, ADR-0012
  adım 3. Vekil akışı adım 4'te bağlanacak.
- **Kokpit: Vekil sonlandırması ve otonom mod onaylanmış isteğe bağlandı (kırıcı iç API
  değişikliği)** — `VekilKomut::OptimizasyonOnayla(liste)` ve `OtonomMod(true)` mesajını
  gönderen her kod Vekil'e süreç sonlandırtabiliyordu: yetki mesajla taşınıyordu. Artık
  `VekilOlay::KritikYuk` önerilen süreçleri bir `OnayIstegi` olarak taşır; istemci onu
  gösterir ve kullanıcı onaylarsa `VekilKomut::Yurut(OnaylanmisIstek)` gönderir. Otonom mod
  `SistemVekili::otonom_yetki_iste()` isteğinin onaylanmasıyla açılır. Yetki yalnız süreç
  sonlandırmayı kapsar, süreç ömrüyle sınırlıdır (diske yazılmaz) ve her otonom eylem
  `kaynak: "otonom"` ve yetkinin `onay_id`'siyle kaydedilir. `VekilKomut::OtonomKapat` onay
  istemez (yetki azaltmak serbest). `Onay::kullanici_onayladi` yalnız testlerde var; `Onay`
  üretimde yalnız onaylanmış istekten ya da otonom yetkiden doğar. Retler (`reddedildi`)
  isteğin kimliğini ve kanalını (`pencere` / `sohbet`) yazar; `TurkSistem::reddet` de kanal
  alır. Denetim kaydındaki geçici `kaynak: "bilinmiyor"` kalktı. Denetim bulgusu S-01,
  ADR-0012 adım 4.
- **Kokpit: sohbette «evet» yalnız gösterilmiş listeyi onaylıyor; asistana ayrıca gitmiyor
  (davranış değişikliği)** — Vekil uyarısı sohbette süreç listesini göstermiyordu, «evet» o
  an bekleyen listeyi onaylıyordu ve aynı mesaj asistana da gidiyordu. Artık uyarı her
  sürecin adını ve PID'ini kütüphanenin metniyle (`OnayIstegi::sohbet_metni`) gösteriyor.
  Karar kütüphanedeki tek fonksiyonda (`otomasyon::sohbet_onay_karari`): yalnız onay
  sözcüklerinden oluşan mesaj, sohbette gösterilmiş ve hâlâ bekleyen tek bir isteği onaylar;
  birden fazlası bekliyorsa hiçbiri onaylanmaz. Onay olarak tüketilen mesaj asistana
  gönderilmez. Sohbet onayı yalnız süreç listeleri için açık; dosya yazan ya da komut
  çalıştıran planlar pencereye bağlı. `VekilMetinKarari::SonlandirmaOnayi` ve
  `TURK_VEKIL_UYARI_MESAJ` kaldırıldı. SECURITY.md güven modeli güncellendi. Denetim bulgusu
  S-01, ADR-0012 adım 5.

### Added

- **VS Code eklentisinde `turk denetle` hataları (0.7.4)** — `editors/vscode-turk` 0.2.0:
  `.turk` dosyası açılınca ve kaydedilince `turk denetle --json` çalışır; hatalar ve uyarılar
  satırların altında ve Sorunlar panelinde görünür. Derleme adımı ve npm bağımlılığı olmayan
  düz JavaScript. Yalnızca güvenilen çalışma alanında çalışır; `turk.yol` yalnızca kullanıcı
  ayarından okunur, program kabuksuz çalıştırılır. Yeni `turk denetle --json` bulguları satır
  ve sütunla tek satırlık JSON olarak verir. `.türk` uzantısı da eklentide tanınır.
- **`turk denetle` uyarıları (linter, 0.7.4)** — hatalardan ayrı, çalışmayı engellemeyen
  dört uyarı: kullanılmayan yerel değişken (işlev içinde atanıp okunmayan; globali
  değiştirdiğini sanan atamayı da yakalar), kullanılmayan parametre, `döndür` / `kır` /
  `devam` sonrasında ulaşılamayan kod ve kendine atama (`x = x`). `_` ile başlayan adlar
  uyarılmaz. Uyarılar çıkış kodunu değiştirmez; `turk denetle --kati` ile hata sayılır ve CI
  örnekleri böyle denetler. Ayrıntılar: `docs/dil_referansi.md` «Uyarılar».
- **`turk bicimle` biçimlendirici (0.7.4)** — `.turk` dosyalarının girintisini (4 boşluk),
  sözcükler arasındaki boşlukları ve boş satırlarını düzenler; dosyaları ya da klasörleri
  yerinde biçimlendirir, `--denetle` ile yazmadan denetler ve biçimsiz dosya varsa 1 ile
  çıkar. Sözcük tabanlıdır: sözcükler, satır yapısı ve yorumlar korunur; model komutlarının
  argümanlarının içine dokunulmaz. Her çalıştırmada sözcük dizisinin değişmediği denetlenir,
  sözdizimi hatası olan dosya değiştirilmez, yazma geçici dosya üzerinden yapılır. CI,
  örneklerin biçimli olduğunu denetler. Ayrıntılar: `docs/dil_referansi.md` «Biçimlendirme».
- **Kokpit: çalışma alanları ve tasarım dili** — masaüstü Kokpit tek ekrana sıkışmış üç panel
  yerine solda gezinme çubuğu olan yedi ekrana ayrıldı: Ana sayfa (kaynak kartları, hızlı
  eylemler, son etkinlik, son eğitim ve notlar), Eğitim Stüdyosu, Asistan, Sistem (kaynaklar,
  Vekil, filtreli günlük), Notlar ve hafıza (not listesi, notlarda arama, semantik bellek),
  Rehber ve Ayarlar. Asistan sağda her ekrandan açılan bir panel (`Ctrl+J`) ya da tam ekran.
  **Komut paleti** (`Ctrl+K`): ekranlara gider, 12 aracın örnek komutunu hazırlar, model
  betiğini açar, eğitimi başlatır, temayı değiştirir; arama Türkçe harflere duyarsız, eşleşme yoksa yazılanı
  asistana gönderir. Ekranlar arasında `Ctrl+1` … `Ctrl+7`. Renk, yazı boyutu ve boşluklar tek
  yerde (`turk_sistem::arayuz::tasarim`); **açık ve koyu tema** aynı kodla çizilir ve testler
  her metin renginin zeminde okunur kaldığını (WCAG karşıtlık oranı) denetler. **Ayarlar**
  ekranı: tema, ölçek (`Ctrl +/−` de kaydedilir), asistan paneli, yazılabilen klasörler ve
  Whisper yolları (salt okunur). Seçimler ve son açık ekran `~/.turk/sistem/ayarlar.json`'a
  yazılır; bozuk ya da eski dosya varsayılanlarla açılır. Komut kutusunda Enter gönderir,
  Shift+Enter yeni satır açar; ↑/↓ geçmiş ve Tab tamamlama yalnızca kutu odaktayken çalışır.
  Windows'ta kod ve günlükler artık Segoe UI yerine Consolas ile (eş aralıklı) yazılır.
  Notlarda arama (ekran ve `hafiza_tara` aracı) Türkçe harflere duyarsız: «ışık» «IŞIK»ı,
  «egitim» «Eğitim»i bulur. Ölçülemeyen disk değeri ana sayfada 0% yerine «—» gösterilir.
- **Kokpit: Eğitim Stüdyosu** — Kokpit'in Eğitim ekranı üç hazır model arasından seçim yapan
  bir düğmeden, terminal açmadan TÜRK betiği yazılıp eğitilen bir stüdyoya dönüştü. Satır
  numaralı ve renklendirilmiş **betik editörü**: Yeni, Aç (`Ctrl+O`), Kaydet (`Ctrl+S`), Farklı
  kaydet (`Ctrl+Shift+S`); veri gerektirmeyen örnekler ve Model Zoo betikleri (zoo önbelleğinin
  üzerine yazılmasın diye adsız kopya olarak) tek tıkla açılır, son açık betik bir sonraki
  açılışta yeniden yüklenir. Yazarken sözdizimi ve ad denetimi kendiliğinden yapılır;
  **hatalar kendi satırında** kırmızı vurgu ve satır sonundaki mesajla, ayrıca Sorunlar
  sekmesinde gösterilir (tıklanınca o satıra gidilir). **Denetle** (`Shift+F5`) `turk check`
  ile aynı denetimi yapar; **▶ Çalıştır** (`Ctrl+Enter` / `F5`) betiği ayrı bir işçi süreçte, betiğin
  dizininde çalıştırır (göreli `veri_yukle` / `kaydet` yolları betiğin yanını gösterir; Kokpit'in
  kendi çalışma dizini değişmez), **■ Durdur** ile eğitim yarıda kesilebilir, çalışan satırı
  vurgular, eğitim ve doğrulama **kayıp eğrisini** canlı çizer; konumsuz çalışma hatası
  o sırada çalışan komutun satırına yazılır. **Veri** sekmesi betikteki ya da seçilen CSV'nin
  ilk 20 satırını gösterir (ayraç ve başlık satırı kendiliğinden bulunur) ve seçilen dosyayı
  betikteki `veri_yukle` yoluna yazabilir. **Model ve tahmin**: son çalıştırmanın modeli
  kaydedilir ya da kaydedilmiş bir model yüklenir, mimarisi görülür, `0 1; 1 0` gibi yazılan
  örneklerle tahmin denenir. **Geçmiş**: her çalıştırmanın epoch, son ve en iyi kayıp, doğrulama
  ve süre özeti `~/.turk/sistem/egitim_gecmisi.json`'da (son 50) tutulur. Kaydedilmemiş betikle
  başka betik açarken ya da pencereyi kapatırken onay sorulur.
- **Kokpit Rehberi** — masaüstü Kokpit'i ilk kez açan birine neler yapabildiğini gösterir.
  İlk açılışta 5 adımlık bir tanıtım turu (ekranın bölümlerini sırayla vurgular, geçilebilir;
  bir kez gösterilir). Rehber ekranı ya da `rehber` / `yardım` komutu üç sekme açar: 12 aracın her biri için açıklama, örnek komut, "onay ister / anında" etiketi ve
  örneği komut satırına koyan «Dene» düğmesi; hazır modeller («Seç» ile seçilir); paneller ve
  özellikler. Testler her aracın bir kartı olduğunu ve her örnek komutun gerçekten o araca
  gittiğini doğrular; yeni araç kartsız eklenemez.

- **Çok başlıklı dikkat ve dolgu maskesi** — `dikkat(..., baslik=4)` boyutu başlıklara bölüp her
  başlıkta ayrı dikkat hesaplar (`baslik=1` önceki katmanla aynı; ağırlık düzeni değişmedi, eski
  modeller aynen yüklenir). `dikkat(..., maske=evet)` girdisi sıfır olan adımları dolgu sayar:
  onlara dikkat edilmez, ortalamaya katılmaz, dizi çıktısında sıfır kalır (üst üste maskeli
  katmanlar). Sıfır vektörü `gommeli(..., dolgu=evet)` üretir (`<dolgu>` öğrenilmez). Sayısal
  gradyan testleri (çok başlık × maske × iki çıkış türü), çok başlığın ayrı tek başlıkların
  birleşimine eşitliği ve maskeli uzun dizinin dolgusuz kısa diziyle aynı sonucu verdiği test
  ediliyor. Yeni örnek: `examples/transformer_siniflandirici.turk` (iki katman, 4 başlık). Bu
  küçük veri setinde (120 doğrulama örneği, 5 tohum) doğruluğu ~0.85; tek başlıklı
  `duygu_dikkat.turk` ~0.88. Fark gürültü düzeyinde, yani bu veride çok başlık ve maske
  doğruluk kazandırmıyor (#56)
- **Standart ONNX dışa aktarma** — `onnx_disa_aktar("model.onnx")` (ve `turk export model.json
  model.onnx`) artık gerçek protobuf ONNX yazıyor (IR 8, opset 13); dosya ONNX Runtime'da
  doğrudan çalışır. Desteklenen katmanlar: Dense (bütün aktivasyonlar; Swish, Mish ve GELU
  standart işlemlerden kurulur), BatchNorm, PReLU, Dropout, Flatten. Diğer katmanlar açık bir
  hata verip `.onnx.json` biçimini önerir. `onnx_ice_aktar` bu dosyaları da okur (biçim içerikten
  anlaşılır). CI, her aktivasyon ve BatchNorm/PReLU modeli için çıktıyı ONNX denetleyicisi ve
  ONNX Runtime ile çalıştırıp TÜRK'ün kendi tahminleriyle karşılaştırıyor; en büyük fark
  ~4·10⁻⁷ (`tests/onnx_gercek.rs`, `scripts/onnx_dogrula.py`). Protobuf kodlayıcı elle yazıldı,
  yeni bağımlılık yok (#58)
- **TÜRK dili: `yapı` ile kendi veri türleri (0.7.3)** — `yapı Nokta { x: Sayı  y: Sayı = 0
  işlev uzaklik() -> Sayı { ... } }`; `Nokta(3, 4)` ya da `Nokta(x=3)` ile kurulur, `p.x`,
  `p.x = 5`, `p.uzaklik()` ve yöntem içinde `bu`. Yapı adı bir tiptir (`Liste[Nokta]`). Alan
  tipleri çalışırken ve `turk denetle`de denetlenir; denetleyici eksik/fazla/bilinmeyen alanları,
  yanlış yöntem adlarını ve argümanlarını çalıştırmadan bulur. Örnek: `examples/deneyler.turk`
  (CI'da uçtan uca test ediliyor)
- **TÜRK dili: isteğe bağlı tipler (0.7.3)** — `x: Sayı = 1`, `islev ort(l: Liste[Sayı]) -> Sayı`,
  `Sözlük[Metin, Sayı]`, `Mantıksal`, `Model`, `Veri` … Tip yazmak isteğe bağlıdır; tipsiz kod
  değişmeden çalışır. Tip yazılmış değişkene, parametreye ve dönüşe uymayan değer çalışırken
  `Tip hatası` verir (listeler/sözlükler öğe öğe). `turk denetle` tipleri çalıştırmadan denetler:
  tip yazılmamış değişkenlerin tipini çıkarır, yerleşik ve modül işlevlerinin imzalarına göre
  argüman tiplerini ve işlemleri (`"a" - 1`) denetler; yalnızca kesin hataları bildirir.
  İmzaların çalışma zamanıyla tutarlılığı test ediliyor (`src/betik/tip.rs`,
  `src/betik/tipdenetim.rs`)
- **`turk denetle`: çalıştırmadan anlamsal denetim (0.7.2)** — tanımsız değişken ve bilinmeyen
  işlev, yanlış argüman sayısı (kendi işlevleriniz, yerleşik işlevler, modül işlevleri, model
  yöntemleri ve komutları) ve bilinmeyen anahtar argüman (`egit`, `derle`, `veri_yukle`,
  `metin_veri_yukle`, `model.egit` / `model.derle`, `Katman.*`) betik çalıştırılmadan, hiç
  çalışmayacak dallarda ve `kullan` ile alınan dosyalarda da bulunur; bütün hatalar satırlarıyla
  birlikte bildirilir (`src/betik/cozumle.rs`). Komut ve katman anahtar listeleri çalışma
  zamanıyla ortak; hatasız çalışan her test betiği ve her örnek yanlış alarm vermediği için
  denetleniyor. Yeni `TurkError::SemanticError`
- **TÜRK dili: `kullan` ve standart kütüphane (0.7.2)** — `kullan "ayarlar.turk"` başka bir
  dosyanın işlevlerini ve değişkenlerini alır: yol kullanan dosyanın dizinine göredir, her
  dosya bir kez yüklenir, döngüsel içe aktarma hata verir, yüklenen dosyadaki hata dosya adını
  ve satırını gösterir. `kullan matematik` / `metin` / `dosya` / `zaman` standart kütüphane
  modüllerini açar (`matematik.sin(x)`, `metin.bicimle("{} / {}", a, b)`, `dosya.oku(yol)`,
  `zaman.sayac()`). Çok dosyalı örnek: `examples/cok_dosyali/` (CI'da uçtan uca test
  ediliyor, `tests/kullan.rs`)
- **TÜRK dili: model, katman ve veri birer değer (0.7.1)** — `model = Model(Katman.Giris(100),
  Katman.Yogun(64, aktivasyon="relu"), ...)`, `model.derle(Adam(0.001), kayip=...)`,
  `gecmis = model.egit(veri, epoch=50)`, `model.dogruluk(veri.dogrulama)`, `model.kaydet(...)`.
  `veri = veri_yukle(...)` veriyi değer olarak verir. Aynı betikte birden çok model yan yana
  eğitilebilir; eski komutlar değişmeden çalışır. Aynı model iki biçimde kurulunca aynı
  tohumla aynı kaybı veriyor (`tests/dil_degerleri.rs`). Örnek:
  `examples/model_degeri.turk` (`examples/veri/yorumlar.csv`: `duygu.csv`'deki 600 yorumun
  en sık 100 kelimesi ve etiketi)
- **TÜRK dili: sözlük, demet, yöntemler, `dene / yakala` (0.7.1)** — `{"oran": 0.01}`
  sözlükleri (`ayar["oran"]`, `ayar.oran`), `(28, 28)` demetleri, metin / liste / demet /
  sözlük yöntemleri (`"istanbul".buyuk()` Türkçe kurallarıyla `"İSTANBUL"`, `bol`,
  `degistir`, `sirala`, `anahtarlar`, `al`, …), `dene { … } yakala hata { … }` ile hata
  yakalama (`hata.mesaj`, `hata.tur`). Çağrılarda `ad=değer` argümanlarının sözdizimi
- **TÜRK dili: yeni lexer ve parser (0.7.0)** — `.turk` dosyaları artık konumlu sözcüklere
  bölünüp özyinelemeli iniş parser'ıyla ağaca çevriliyor (`src/betik/sozcuk.rs`,
  `src/betik/ayristirici.rs`). Parantez ya da köşeli parantez içindeki deyimler birden çok
  satıra yayılabilir; tek satırlık bloklar (`eğer x { … }`) yazılabilir. Sözdizimi hataları
  satır ve sütun verir, `turk check` satırı gösterip `^` ile işaretler, bir dosyadaki en çok
  10 hata birlikte bildirilir. Bütün örnek dosyalarda eski ve yeni parser'ın aynı ağacı
  ürettiği test ediliyor; bulanık (fuzz) test parser'ın panik etmediğini denetliyor
- **GPU'da eğitim (wgpu)** — `cihaz=gpu` modelde `fit`, Dense ve Dropout katmanlarından oluşan
  modellerde bir epoch'u bütünüyle GPU'da çalıştırır: veri, ağırlıklar ve optimizer durumu
  epoch boyunca GPU'da kalır, batch'ler GPU'da toplanır, kayıp ve gradyan normu epoch sonunda
  bir kez okunur. Kayıplar: MSE, ikili ve kategorik çapraz entropi. Optimizer'lar: SGD
  (momentum, Nesterov, azalma), Adam, AdamW; gradyan kırpma ve dondurulmuş katmanlar dahil.
  Epoch sonunda ağırlıklar ve optimizer durumu CPU'ya indirilir (checkpoint, erken durdurma,
  kayıt, eğitime devam değişmeden çalışır). Karıştırma ve Dropout maskeleri CPU ile aynı
  üreteçten gelir. Desteklenmeyen katman / kayıp / optimizer'da bir kez uyarı ve katman
  katman yol. Yeni WGSL çekirdekleri: devrik okuyabilen genel matris çarpımı, kayıp ve
  gradyanı, aktivasyon türevleri, softmax geri yayılımı, bias gradyanı, indirgeme, optimizer
  adımları. CI'da lavapipe ve WARP ile 7 eşdeğerlik testi (`tests/gpu_egitim.rs`)
- **CNN'ler GPU'da eğitilir** — Conv2D, Conv1D (adımlı dahil), MaxPool2D ve Flatten GPU eğitim
  yolunda. Evrişim im2col ile; yama gradyanları ters indeks tablosuyla yarışsız toplanır;
  ağırlık gradyanı split-K çarpımla. MaxPool2D en büyüğü CPU ile aynı kuralla seçer. İki yeni
  eşdeğerlik testi (CNN, Conv1D)
- `turk cihaz egitim cnn [örnek]` — 28×28×1 girdili bir CNN'de aynı ölçüm
- `turk cihaz egitim [örnek]` — ~670 K parametreli bir MLP'de bir epoch eğitim süresi: CPU,
  paralel CPU, katman katman GPU ve bütünüyle GPU (tohumlu; kayıplar çalıştırmalar arasında aynı)
- **RX 6600'de ölçüldü (Vulkan, f32, 8192 örnek):** bütünüyle GPU'da bir epoch 82 ms
  (99 855 örnek/sn); paralel CPU 859 ms (10.5×), katman katman GPU 1038 ms, tek iş
  parçacıklı CPU 1365 ms. Kayıp CPU ile göreli 1.1e-4 içinde

- **Kalıcı GPU tensörleriyle çıkarım (wgpu)** — `cihaz=gpu` modelde `predict`, `evaluate` ve
  doğrulama kaybı, bütün katmanlar destekliyorsa veriyi katmanlar arasında GPU'da tutar: girdi
  bir kez yüklenir, katmanlar tek gönderimde çalışır, yalnızca çıktı okunur. Dense için
  matris çarpımı + bias + aktivasyon tek WGSL çekirdeğinde (bütün aktivasyonlar; Softmax ayrı
  satır geçişi). Ağırlıklar GPU'da kalır ve içerik parmak iziyle denetlenir (doğrudan
  değiştirilen `weights` alanı da yakalanır). Tamponlar boyut sınıfına göre havuzda yeniden
  kullanılır. Yeni API: `turk::hesap::gpu::{GpuTensor, GpuOturum}`,
  `Layer::gpu_destekler` / `Layer::gpu_ileri` (Dense ve Dropout uygular),
  `turk::hesap::gpu::kalici_cikarim_ayarla`. Desteklenmeyen katmanda model bir kez uyarır ve
  katman katman çalışır. CI'da lavapipe ile 7 eşdeğerlik testi (f64 ve f32): bütün
  aktivasyonlar, büyük girdilerde taşma, geniş Softmax satırı, ağırlık değişimi.
- `turk cihaz cikarim [örnek]` — 25 M parametreli bir MLP'de CPU, paralel CPU, katman katman GPU
  ve kalıcı tensörlü GPU çıkarım süresi
- **RX 6600'de ölçüldü (Vulkan, f32, 256 örnek):** kalıcı tensörlü GPU çıkarımı 20.7 ms; katman
  katman GPU 71.9 ms (3.5× yavaş), paralel CPU 187.1 ms, CPU 367.3 ms. Sürenin 5.2 ms'si
  CPU'daki ağırlık parmak izidir. `turk cihaz cikarim` hızlı cihazlarda en az 1 s ölçer

- **Taşınabilir GPU arka ucu (wgpu)** — `--features gpu` ile `cihaz=gpu`, büyük matris
  çarpımlarını Vulkan / DX12 / Metal üzerinden GPU'da yapar (AMD, NVIDIA, Intel, Apple).
  Kendi WGSL çekirdeği (64×64 karo). GPU f32 hesaplar; f64 derlemede veri çevrilir ve bir
  kez uyarılır. Yazılımsal sürücüler gerçek GPU sayılmaz (`TURK_YAZILIM_GPU=1` yalnızca test
  için). CI, wgpu yolunu Mesa lavapipe ile her PR'da çalıştırır: matris çarpımı ve MLP / CNN /
  öz-dikkat eğitimi CPU ile göreli 1e-4 içinde aynı. Gerçek GPU hız testi:
  `cargo test --features gpu --test cihaz_esdegerligi -- --include-ignored`
- `turk::hesap::gpu_esigini_ayarla` — küçük çarpımları CPU'da tutan eşiği değiştirir
- `turk cihaz olc` son GPU çarpımının süre dökümünü yazar (hazırlık / hesap / geri okuma)
- **Gerçek GPU'da doğrulandı:** AMD Radeon RX 6600 (Vulkan, Windows) üzerinde çarpım ve
  eğitim eşdeğerlik testleri geçti. İlk çekirdek 2048³ çarpımda 85 GFLOPS verdi (paralel
  CPU 102); çekirdek vec4 yazmaç toplayıcılarla yeniden yazıldı (hesap 36 ms). Hazırlık
  110 ms'ydi: GPU tamponları artık çağrılar arasında yeniden kullanılır (RX 6600'de 63 ms).
  Kalan hazırlık süresinin nedeni `queue.write_buffer`'ın her çağrıda 32 MB'lık yeni bir ara
  tampon ayırmasıydı. Veri artık kalıcı, eşlenebilir bir yükleme tamponundan GPU'ya kopyalanır;
  f32 derlemesinde bitişik matrisler f32'ye çevrilmeden doğrudan okunur (RX 6600, f32: 47 ms).
  f32 çevirme ve yükleme tamponuna yazma artık tüm çekirdeklerde paralel, ara dizi olmadan
  yapılır; geri okuma da paraleldir. `turk cihaz olc` hazırlığı eşleme ve yazma olarak ayırır
- `turk cihaz olc` destekleyen kartlarda GPU zaman damgalarıyla yükleme kopyası, çekirdek
  ve sonuç kopyası sürelerini ayrı yazar (`hesap::son_gpu_zamani`); kopya hızını GB/s
  olarak verir ve 2 GB/s altında yavaş PCIe bağlantısı uyarısı yazar
- wgpu arka ucu `WGPU_BACKEND` ortam değişkeniyle seçilebilir (ör. Windows'ta `dx12`)
- `dxc` özelliği: Windows DX12'de GPU çekirdeği gömülü DXC ile derlenir
  (`--features "gpu dxc"`). CI, DX12 + DXC yolunu Windows'ta WARP ile test eder
- turk-cli'ye `f32` özelliği: `cargo run -p turk-cli --features "gpu f32"`

- **Gerçek GPU arka ucu (deneysel)** — `--features cuda` ile `cihaz=gpu`, büyük matris
  çarpımlarını NVIDIA GPU'da cuBLAS ile yapar. Kütüphaneler çalışma anında yüklenir,
  derlemek için CUDA gerekmez. GPU yoksa `cihaz=gpu` sebebini yazan bir hata verir.
  **Gerçek bir GPU'da henüz çalıştırılmadı**: GPU eşdeğerlik ve hız testleri
  `cargo test --features cuda --test cihaz_esdegerligi -- --ignored` ile GPU'lu makinede
  koşulmalı
- `turk cihaz olc [boyut]` — her cihazda matris çarpımı süresi ve CPU sonucundan fark
- `turk::hesap` modülü: matris çarpımını etkin cihazda yapan tek giriş noktası
- `benches/hesap_benchmarks.rs` ve `tests/cihaz_esdegerligi.rs` (paralel eğitim CPU ile
  bit bit aynı: MLP, CNN, öz-dikkat)

- **Gradyan kırpma** — `egit(..., kirp=1.0)` / `Sequential::set_gradyan_kirpma`: bütün
  katmanların gradyanları tek global L2 normuyla ölçeklenir; gradyan normu NaN olursa eğitim
  "Eğitim ıraksadı" hatasıyla durur
- **Öğrenme oranı planı** — `egit(..., plan="kosinus"|"adim"|"sabit", isinma=N, adim_her,
  adim_carpan, min_oran, plan_suresi)`: ısınma + azalma, epoch başına uygulanır. Plan ve
  tamamlanan epoch sayısı model dosyasında saklanır (şema 1.2), `devam_et=true` planı kaldığı
  yerden sürdürür (kesintisiz eğitimle bit bit aynı, `tests/egitime_devam.rs`)
- **Nadam** ve **AdaGrad** optimizer'ları (Python referans değerleriyle test edildi,
  durumları checkpoint'e kaydedilir)
- **KL ıraksaması** (`kl`), **Hinge** (`hinge`, 0/1 etiketler ±1'e çevrilir) ve **odak kaybı**
  (`focal`, γ=2) kayıp fonksiyonları; sayısal gradyan kontrolü ve gerçek eğitim testleriyle
- **GELU** (tam erf), **Mish** aktivasyonları ve öğrenilebilir **PReLU** katmanı
- `tests/gercek_egitim.rs`: her optimizer ve yeni kayıplarla XOR'un gerçekten öğrenildiğini
  doğrulayan uçtan uca testler
- `turk::utils::bellek_kullanimi()` (RSS ölçümü) ve `tests/bellek.rs` uzun akışlı eğitim
  sızıntı testi (2000 batch'te artış 0.05 MiB)

- Aktivasyon testleri: dokuz aktivasyonun ileri değerleri Python `math` referanslarıyla,
  `geri_yay` sayısal türevle karşılaştırılır; ±1000 girdide NaN/sonsuz üretilmediği doğrulanır
- Embedding için sayısal gradyan kontrolü; token indeksinin gradyanı açıkça sıfırdır

- `tohum(42)` — ağırlık başlatma, veri karıştırma ve dropout'u tekrarlanabilir yapar
  (`turk::rastgele::tohum_ayarla`); `examples/xor.turk` artık her çalıştırmada aynı sonucu verir
- `onnx_ice_aktar("model.onnx.json")` — ONNX JSON dosyasından modeli DSL içinde geri yükler
- REPL'de `yardim` ve ASCII `cikis` komutları
- **ONNX JSON dışa aktarma bütün katmanları kapsar** — Embedding, SimpleRNN/LSTM/GRU, öz-dikkat
  ve Conv1D artık hata vermez; Conv2D/BatchNorm dahil tüm katmanların ağırlıkları taşınır, içe
  aktarılan model aynı tahminleri verir (`Yogun` dışındakiler `TurkCustom` düğümüdür)
- `turk veri mnist [dosya.csv] [satir]` — MNIST'i indirip `veri_yukle` biçiminde CSV'ye çevirir
  (`TURK_MNIST_KAYNAK` ile başka ayna ya da yerel dizin); MNIST dosyası bulunamadığında hata
  mesajı bu komutu önerir
- `egit(..., gecmis="yol.json")` — eğitim geçmişinin yazılacağı dosya
- `turk --version` / `turk -V`
- Intel macOS (x86_64) PyPI wheel'i

### Changed

- **Belgeler kanıtlanmış yeteneklerle eşitlendi** — README'ye her yeteneğin nasıl doğrulandığını
  gösteren tablo ve bilinen sınırlar eklendi. Duygu modelinin %83–93 iddiası düzeltildi: görülmemiş
  160 elle yazılmış yorumda doğruluk ortalama %50,3. INSTALL.md yalnız var olan özelliklerle yeniden
  yazıldı (`turk.toml`, `--config`, `TURK_LOG_LEVEL`, Dockerfile hiç yoktu). Rust alt sınırı 1.85,
  Kokpit için 1.96. SECURITY.md yayımlanmamış v0.5.x'i destekli göstermiyor.
- **CI: Kokpit'in macOS işi ayrı bir iş akışında** — macOS makinesi sıra bulamayınca ana iş akışı
  kırmızıya dönmüyor.
- Arayüz kütüphanesi eframe/egui 0.27 → 0.38, egui_plot 0.27 → 0.39, rfd 0.11 → 0.18 (Görsel
  Stüdyo `turk_gui` ve Kokpit `turk-sistem`). Böylece CI'daki `cargo audit`'in yok saydığı üç güvenlik
  uyarısı kapandı (RUSTSEC-2026-0194/0195 quick-xml, RUSTSEC-2026-0257 webbrowser) ve yok sayma
  listesi kaldırıldı; bakımsız bağımlılık uyarıları da 11'den 8'e indi. Görünüm egui'nin yeni
  varsayılan stiliyle biraz değişti; yerleşim aynı (#50)
- `onnx_disa_aktar` / `turk export`: adı `.onnx` ile biten dosyaya artık standart protobuf ONNX
  yazılıyor; önceden bu adla da JSON yazılıyordu. TÜRK'e özgü JSON biçimi için adı `.onnx.json`
  ile bitirin (`turk export`'un varsayılan çıktısı hâlâ `model.onnx.json`). Eski JSON içerikli
  `.onnx` dosyaları `onnx_ice_aktar` ile okunmaya devam ediyor
- İkili model dosyaları (`ikili_kaydet` / `modeli_ikili_kaydet`) artık `bincode` yerine TÜRK'ün
  kendi sürümlü biçimiyle yazılıyor: `TURKIKL\0` imzası + biçim sürümü + gövde
  (`src/ikili.rs`). `bincode` bağımlılığı kaldırıldı (RUSTSEC-2025-0141, bakım dışı). Gövde
  düzeni eski bincode düzeniyle bayt bayt aynı olduğundan 0.7.x'te kaydedilmiş `.bin` dosyaları
  (eski şema sürümleri dahil) aynı ağırlıklarla ve optimizer durumuyla okunmaya devam ediyor;
  bu, gerçek bincode 1.3.3 çıktılarından alınmış örnek dosyalarla test ediliyor
  (`tests/eski_ikili_uyum.rs`). Yeni dosyalar eski TÜRK sürümlerince okunamaz. Daha yeni bir
  biçim sürümü açık bir "TÜRK'ü güncelleyin" hatası verir. Rust API'de `to_ikili_bytes` /
  `load_from_ikili_bytes` eklendi; `to_bincode_bytes` / `load_from_bincode_bytes` kullanımdan
  kalktı (1.0.0'da silinecek) (#51)
- CI: bütün GitHub Actions adımları commit SHA'sına sabitlendi; Dependabot haftalık günceller.
  Kokpit (`turk-sistem`) artık Windows'un yanında Linux ve macOS'ta da derlenip test ediliyor

- **Yorumlayıcı hızlandı (ölçülerek)** — yeni `benches/betik_benchmarks.rs` ile: değişkendeki
  liste/sözlükten `l[i]` ve `ayar.alan` okumak artık bütün değeri kopyalamıyor; `l = l.ekle(x)`
  yerel ve tipsiz listede yerinde ekliyor; değişken tabloları hızlı karma kullanıyor. 4 çekirdekli
  Linux'ta: liste/sözlük döngüsü 22,9 ms → 0,70 ms, yapı yöntemleri −29%, özyineleme (fib 18)
  −22%, sıkı döngü −13%, metin −9%, sözdizimi −5%, anlamsal denetim −8%

- **Göktürk Kokpit güvenlik katmanı** — özellikler korunarak: dosya yazan, kabuk ya da cargo
  çalıştıran, kod düzenleyen araçlar ve bu adımları içeren zincirler onay penceresinde
  «Onayla» denmeden çalışmaz. Yazma yalnızca çalışma kökü (`TURK_CALISMA_KOKU` ile
  değiştirilebilir) ve TÜRK veri dizini altında; sembolik bağlantıyla kaçış engellenir.
  Üzerine yazılan dosyanın önce yedeği alınır (`~/.turk/sistem/yedek/`). Kabuk komutları
  60 saniye, cargo 15 dakika sonra kesilir. Onay, ret, çalıştırma, engelleme ve süreç
  sonlandırma `~/.turk/sistem/denetim.jsonl` dosyasına yazılır
- **Vekil** — yük uyarısı sonlandırılacak süreçleri listeler; yalnızca listelenen ve hâlâ aynı
  adla çalışan süreçler «Sonlandır» ya da «evet» ile kapatılır. Otonom mod ayrı bir onay
  penceresiyle açılır

- Kullanılmayan eski genel API (`open_file`, `read_file`, `create_file`, `write_file`,
  `TurkLang`, `Turk`, `SourcePosition`) kullanımdan kaldırıldı (`#[deprecated]`); 1.0.0'da
  silinecek. Davranış değişmedi
- `SECURITY.md`: desteklenen sürümler v0.5.x / v0.4.x; `.turk` betikleri ve Kokpit araçları
  için güven modeli bölümü
- **Model komutları yapılandırılmış argümanlarla çalışır** — `.turk` betiklerinde
  `egit(...)`, `katman_ekle(yogun(...))`, `derle(...)` gibi komutların argümanları artık
  metne çevrilip yeniden ayrıştırılmıyor: betik değerleri (sayı, metin, liste, iç çağrı)
  doğrudan `turk::arguman::Argumanlar` olarak iletiliyor. Metin olarak verilen eski
  komutlar (`TurkDil::calistir("egit(10, 4)")`, `VERI_YUKLE: (...)`) tek bir yerde
  (`Argumanlar::metinden`) çevriliyor. Bütün örnek dosyalar aynı tohumla main ile birebir
  aynı çıktıyı veriyor. Yan etkiler: `egit(..., devam_et=doğru)` artık doğru okunuyor;
  `derle("adam")` gibi tırnaklı optimizer adı kabul ediliyor; çağrılarda `ad: değer` de
  `ad=değer` gibi çalışıyor; `model_bilgisi(1)` gibi argümansız komutlara verilen
  argüman açık hata veriyor
- **API:** `KatmanKayit` katman üreteçleri artık `fn(&Argumanlar)` alıyor (önceden ham
  `&str`). Yeni `KatmanKayit::olustur(tip, &Argumanlar)`; `dsl_olustur(tip, "2, 8, relu")`
  eski metin biçimi için duruyor. `DslKomut::ad_ve_argumanlar()` ve
  `TurkDil::argumanli_komut(ad, &Argumanlar, satir, kontrol)` eklendi
- **`cihaz=paralel` artık gerçekten paralel** — önceden yalnızca Rayon havuzu kuruluyor,
  matris çarpımı tek iş parçacığında kalıyordu (ölçüm: paralel 300 ms, cpu 282 ms). Artık
  çarpımın satır blokları çekirdeklere dağıtılır; sonuç `cpu` ile bit bit aynıdır.
  1024³ çarpım 4 çekirdekte 49.7 → 15.3 ms
- **Conv1D ve Conv2D im2col ile** — yamalar tek matris çarpımına toplanır: Conv2D
  ileri+geri 30.7 → 3.4 ms, Conv1D 6.82 → 1.49 ms. Büyük batch'ler bellek sınırı için
  parçalanır
- Dense geri yayılımı ileri geçişteki `x·W + b` değerini yeniden kullanır (bir matris
  çarpımı daha az): 5.64 → 3.82 ms
- **`cihaz=gpu` yalnızca gerçek GPU demektir** — 0.5'te uyarıyla paralel CPU'ya
  düşüyordu, artık hata verir. GPU ile kaydedilmiş model GPU'suz makinede uyarıyla
  `paralel` açılır
- `README_PERF.md`'deki ölçülmemiş yüzdeler ve "dot otomatik paralel" iddiası kaldırıldı

- **Sınıf kimliği etiketleri** — son katman `k` çıkışlıysa CSV'deki tek etiket sütunu (0..k−1)
  otomatik one-hot'a çevrilir; MNIST örnekleri artık gerçekten sınıflandırma öğrenir
- `egit` çalışma dizinine dosya yazmaz: en iyi model ve geçmiş `kaydet` yolunun yanına
  (`<ad>_en_iyi.json`, `<ad>_gecmis.json`), `kaydet` yoksa geçici dizine yazılır
- `turk check`, diskteki modeli `yukle()` ile gerçekten yükleyip `tahmin` boyutlarını denetler;
  dosya yoksa modele bağlı komutlar uyarıyla geçilir
- Betik çalışma hataları doğru türde raporlanır (değer / tip / çalıştırma hatası)
- `examples/mnist_cnn.turk` eğitim, değerlendirme ve kayıt yapar
- Python sarmalayıcısı (`python/`) yerel paket adı `turk-ml-sarmalayici`

### Fixed

- **Derin iç içelik ve uzun ifadeler artık programı çökertmiyor** — Binlerce parantez, blok ya da
  ardışık işlem yığını taşırıp `turk`'ü iletisiz kapatıyordu; Windows debug derlemesinde 100 terimli
  bir toplama ve 25–29 derinlikte özyineleme yetiyordu. Betikler 256 MB yığınlı ayrı bir iş
  parçacığında çalışır; iç içelik 200, ardışık işlem 500 ile sınırlıdır ve aşan betik satır numaralı
  Türkçe hata alır. Dilin 200 çağrılık özyineleme sınırı artık gerçekten kullanılabilir.
- **BOM'lu `.turk` dosyaları açılıyor** — «UTF-8 with BOM» ile kaydedilen betik ilk karakterde
  sözdizimi hatası veriyordu.
- **Kokpit release modunda derleniyor** — `tasarim.rs` yalnız debug derlemede bulunan bir alanı
  kullanıyordu. CI artık Kokpit'i release modunda da derler.
- **Kokpit: Vekil Linux'ta iş parçacıklarını süreç saymıyor** — Korumalı bir sürecin iş parçacığı
  kendi adıyla sonlandırma listesine girebiliyordu.
- **Kokpit asistanı temel istekleri anlıyor** — «not al: …» adı `:` olan bir dosya oluşturmuyor,
  «notlarımı göster» notları listeliyor, model eğitme istekleri Eğitim Stüdyosu'na yönlendiriliyor.
  Tanınmayan istekte asistan bunu açıkça söyler ve kural tabanlı olduğunu gizlemez.
- **Web Kokpit yanlış yanıtı emin biçimde vermiyor** — «benim adım ne» ad olarak kaydedilmiyor,
  «5 gb kaç tb» MB ile yanıtlanmıyor, «5 km kaç metre» çalışıyor, cümlede karşılığı olmayan araç
  niyeti («bana bir şiir yaz» → saat) reddediliyor, başlığı birebir sorulan bilgi kartı öne geçiyor.
- **Playground dış sunucuya bağlı değil** — Chart.js siteyle birlikte sunuluyor; dış ağ kapalıyken
  sayfa «WASM yükleniyor…» yazısında kalmıyor. Sürüm yazısı derlenen paketten okunuyor (#76).
- Doğrulama verisi olmayan eğitimde özet «en iyi» yerine «son kayıp» yazıyor (#76).
- İlk örnekler (`examples/main.turk`, `basit_model.turk`, Ders 1, XOR zoo modeli, Playground, Kokpit
  şablonları) `tohum(...)` kullanıyor; önceden Ders 1'in 25 koşusundan 4'ü XOR'u çözemiyordu.
- **Kokpit: Vekil sonlandırma adaylarını CPU'ya göre de seçiyor; antivirüse dokunmuyor** —
  `surec_adaylari` süreç CPU'sunu tek ölçümle okuyordu; sysinfo ilk ölçümde her süreç için
  0 verdiğinden seçim fiilen yalnız belleğe göre yapılıyordu. Windows el denemesinde CPU'yu
  dolduran süreçler listeye girmedi, boşta duran msedge, Taskmgr ve Kaspersky'nin `avpui`
  süreci önerildi. Artık CPU iki ölçüm arasındaki farktan (500 ms) hesaplanıyor ve çekirdek
  sayısına bölünüyor; eşik toplam kapasitenin %10'u (önce çekirdek başına %25'ti). Antivirüs
  ve güvenlik süreçleri (Kaspersky, Microsoft Defender, Defender for Endpoint ve Windows Güvenlik, ESET, Avast,
  AVG, Bitdefender, Malwarebytes, McAfee, Norton) korumalı listede: hiçbir zaman önerilmez ve
  sonlandırılmaz. Testler: `mesgul_alt_surecin_cpu_su_olculur` (gerçek meşgul alt süreç; eski
  tek ölçümde 0,002 okunuyordu), `adaylar_cpu_ve_bellege_gore_secilir`,
  `guvenlik_yazilimlari_korumali`.
- **Kokpit: TÜRK'ün kendi işi ve kısa sıçramalar Vekil uyarısı üretmiyor** — Onaylanan
  `cargo check` ya da Kokpit'in açılışı tek bir 5 saniyelik ölçümde CPU eşiğini aşınca Vekil
  kritik yük ilan ediyor ve kullanıcının uygulamalarını kapatmayı öneriyordu. Artık Vekil
  TÜRK'ün kendi süreç ağacının (kendisi ve başlattığı cargo, rustc…) CPU payını toplam
  yükten düşüyor ve yükü ancak eşik arka arkaya 3 ölçüm (yaklaşık 15 sn) aşılırsa kritik
  sayıyor. Testler: `kisa_sicrama_kritik_sayilmaz`, `kendi_agacinin_cpu_su_toplanir`,
  `kendi_alt_surecimiz_kendi_payimiza_sayilir`.
- **Kokpit: «dosya listele .» ve göreli yollar doğru okunuyor** — Metinden yol ayıklanırken
  baştaki ve sondaki bütün noktalar siliniyordu: «.» boş yola, «./src» kök dizindeki «/src»'ye
  dönüyordu. Sohbetteki «dosya listele .» düğmesi bu yüzden «Yol bulunamadı» veriyor, yanıt
  yine de «Dizin listesi hazır» diyordu. Artık yalnız cümle noktalaması (virgül, sondaki tek
  nokta) atılıyor; «.», «..», «./src», «../x» olduğu gibi kalıyor. Listeleme başarısızsa yanıt
  «Dizini listeleyemedim» diyor. Testler: `dosya_listele_nokta_yolunu_korur`,
  `dosya_listele_hatasi_hazir_diye_yorumlanmaz`.
- **Kokpit: hareket yokken saniyede 60 kare çizilmiyor** — Kokpit her ekranda, pencere arka
  plandayken bile saniyede ~60 kare çiziyordu. Artık 60 kare yalnız açılışta, tanıtım turunda,
  ana sayfadaki canlı durum dalgasında, ses kaydında ve asistan yanıt verirken, pencere de
  odaktaysa çiziliyor. Öteki durumlarda ölçüm adımıyla aynı aralıkta (250 ms) çiziliyor; tıklama ve
  tuşlar yine anında çizdiriyor. Test: `hareket_yokken_seyrek_cizilir`.
- **Kokpit: dönen göstergeler pencere arka plandayken çizilmiyor** — egui'nin dönen göstergesi her
  karede yeniden çizim istiyor ve 250 ms aralığını geçersiz kılıyordu. Stüdyo betiği çalışırken ve
  asistan düşünürken gösterge artık yalnız pencere öndeyken dönüyor.
- **Kokpit: Vekil, Kokpit'in kendi işlemci payını yükten düşmüyor** — Windows denemesinde
  işlemci 36 sn %100'deyken uyarı gelmedi: Vekil TÜRK'ün bütün süreç ağacını, Kokpit'in kendisi
  dahil (~%12), toplamdan düşüyordu ve kalan yük %90 eşiğinin altında kalıyordu. Artık yalnız
  TÜRK'ün başlattığı alt süreçler (cargo, rustc…) düşülüyor. Test: `kendi_agacinin_cpu_su_toplanir`
  (genişletildi).
- **Kokpit: sistem ölçümleri arayüzü bekletmiyor** — Bellek, CPU, disk G/Ç (bütün süreç
  listesinin taranmasıyla) ve disk doluluğu ölçümleri her karede arayüz iş parçacığında
  yapılıyordu; Windows denemesinde işlemci %100'deyken Kokpit tıklamalara geç yanıt verdi.
  Artık ölçümler `turk-telemetri` iş parçacığında yapılıyor, arayüz yalnız son değeri
  kopyalıyor. Test: `telemetri_arka_planda_dolar`.
- **Kokpit: yerine yenisi gelen onay isteği sohbette söyleniyor** — Asistan aynı anda yalnız bir
  onay isteği tutar; yeni istek eskisini iptal ediyor, bunu yalnız denetim kaydına yazıyordu.
  Windows denemesinde önceki istek (cargo check) sohbette hiçbir not olmadan düştü. Artık yeni
  isteğin yanıtı «ℹ Önceki onay isteği iptal edildi, hiçbir şey çalıştırılmadı: …» satırıyla
  başlıyor. Test: `eski_kimlikle_onay_reddedilir` (genişletildi).
- **Kokpit: Vekil önde açık uygulamayı en sona alıyor** — Windows denemesinde iki turda da
  aday listesinin başında kullanıcının açık oyunu vardı. Artık ön plandaki pencerenin sahibi
  süreç eşiği aşsa bile öteki adayların arkasına konuyor; yalnız başka yeterli aday yoksa
  listeye giriyor. Yalnız Windows'ta (ön plan penceresi `GetForegroundWindow` ile okunuyor;
  mevcut `windows-sys` bağımlılığına `Win32_UI_WindowsAndMessaging` özelliği eklendi).
  Test: `on_plandaki_uygulama_listenin_sonuna_alinir`.
- **Kokpit: Vekil uyarısı yük sürerken kapanmıyor** — Windows denemesinde işlemci %100'deyken
  uyarı 10 sn sonra «Sistem yükü normale döndü» diye kapandı ve bekleyen aday listesi silindi;
  uyarı açılmak için 3 ardışık ölçüm beklerken kapanmak için tek düşük ölçüm yetiyordu. Artık
  normale dönüş de 3 ardışık ölçüm (yaklaşık 15 sn) istiyor. Test:
  `tek_dusuk_olcum_kritikligi_bitirmez`.
- **Kokpit: Vekil adayları darboğaz kaynağına göre seçiliyor** — Windows yeniden denemesinde
  (16 çekirdek, 12 meşgul döngü, işlemci %100) yükü yapan döngülerin hiçbiri listeye
  girmedi: her biri toplam kapasitenin %6–9'uydu ve %10'luk toplam eşiğin altında kaldı;
  liste açık oyunla boştaki msedge'e kaldı. Artık süreç eşiği tek çekirdeğe göre (%50) ve
  adaylar yalnız darboğaz olan kaynağa göre seçilip sıralanıyor: işlemci darboğazında bellek
  sıralamayı etkilemiyor, bellek darboğazında (bellek eşiği aşılmış, işlemci rahat) yalnız
  bellek sayılıyor. Ölçüm penceresi 500 ms'den 1 sn'ye çıktı. Testler:
  `dagilmis_islemci_yukunde_mesgul_surecler_secilir`, `darbogaz_bellek_yalniz_islemci_rahatken`.
- **Kokpit: Vekil uyarıları birikmiyor; otonom komutu asistana gitmiyor** — Windows el
  denemesinde geçmiş yük uyarıları sohbette geçerliymiş gibi kalıyor, «Son eylem» yük
  normale dönünce güncellenmiyordu. Artık son uyarı yük geçince, yeni uyarı gelince, onay ya
  da retle sohbette yerinde «Yük uyarısı kapandı: …» notuna dönüyor ve normale dönüş «Son
  eylem»e yazılıyor. «vekil otonom aç/kapat» yalnız Vekil'e gidiyor, asistana ayrıca
  sorulmuyor. «Onay bekleniyor» satırı aynı istek için her mesajda değil, yalnız yeni istekte
  yazılıyor. Test: `eski_yuk_uyarisi_yerinde_kapanir`.
- **Kokpit: otonom refaktör başarısızlıkta geri alır** — `proje_refaktor` aracı kaynak dosyayı
  değiştirip derleme temiz bitmediğinde (ya da bir adım hata verdiğinde) değişikliği yerinde
  bırakıyordu; otomatik onarımın dokunduğu başka dosyalar da öyle kalıyordu. Artık hat,
  yazdığı her dosyanın özgün hâlini kaydeder ve başarısızlıkta hepsini geri yükler, oluşturduğu
  dosyaları siler. `cargo check` derleyici mesajı vermeden başarısız bittiğinde otonom derleme
  döngüsü «✓ hata yok» yerine başarısızlık raporlar. Bağımlı dosya taramasının metin tabanlı
  bir tahmin olduğu log'da ve belgede açıkça yazılır.
- **Kokpit: denetim kaydı yazılamazsa kritik işlem başlamaz** — onay gerektiren bir araç
  (dosya yazma, kabuk komutu, derleme, refaktör) ve Vekil'in süreç sonlandırması, başlangıç
  kaydı denetim dosyasına yazılamazsa çalıştırılmaz. Bilgi amaçlı kayıtlar eskisi gibi uyarıyla
  geçer.
- **Kokpit: onay sınırı derleyiciyle zorlanır** — dosya yazan, komut çalıştıran ya da süreç
  sonlandıran araçlar yalnızca kullanıcı onayından sonra üretilen bir `Onay` değeriyle çalışır
  (`arac_calistir`, `zincir_yurut`); alttaki yazma, komut ve süreç fonksiyonları crate dışına
  kapatıldı. Onaysız denemeler hata verir ve denetim kaydına `engellendi` olarak düşer
  ([ADR-0011](docs/adr/0011-otomasyon-onay-siniri.md)).

- **Kokpit onay penceresi uzun ve çok adımlı işlemlerde kullanılabilir** — zincirde her adımın
  tam metni (yazılacak dosya, kabuk komutu) artık kendi özetinin altında, «3. adımın tam metni ·
  40 satır · 1.950 karakter» başlıklı ayrı bir kaydırma kutusunda; uzun bir dosya sonraki adımları
  aşağı itmiyor. Tam metin yine hiç kısaltılmıyor, ama yalnız görünen satırlar çiziliyor: 2 MB,
  satır sonu olmayan içerik ya da 20.000 satırlık dosya pencereyi dondurmuyor. Pencere ekran
  boyutuna uyuyor (1100×700'de de «Onayla / Reddet» görünür). Komut ya da içerikte satır başı,
  sıfır genişlikli, birleştirici ya da yazı yönünü değiştiren karakter (ör. U+202E, U+034F;
  Unicode «Default_Ignorable» kümesinin tamamı) varsa `‹U+202E›` biçiminde
  görünür yapılıyor ve uyarı çıkıyor; kısa komutlarda da. İşaretler uyarı renginde ve zeminle
  çiziliyor (Windows yazı tipinde `⟦ ⟧` köşeli paranteze benziyordu)
  ve satır sonunda bölünmüyor. Hata ayıklama derlemesinde
  `TURK_ONAY_ONIZLEME=zincir|uzun` ile pencere örnek içerikle açılıyor (görsel deneme için;
  hiçbir şey çalıştırılmaz; düğmeler günlüğe hata yerine «önizleme kapatıldı» notu düşer).
- **Denetim kaydı eşzamanlı yazımda bozulabiliyordu** — aynı anda kayıt düşen iş parçacıklarının
  satırları birbirine karışıp geçersiz JSON üretebiliyordu; her satır artık tek parça ve sırayla
  yazılıyor.
- **Softmax / sigmoid + çapraz entropi: kendinden emin yanlış tahminde gradyan kayboluyordu** —
  kayıp olasılığı 1e-7'de kırpıp `−y/p` döndürüyor, softmax Jacobian'ı (ya da sigmoid türevi)
  bunu kırpılmamış `p` ile çarpıyordu. Doğru sınıfın olasılığı 1e-7'nin altına düşünce (logit
  farkı ≈16'dan büyük) gradyan doğru değerin `p / 1e-7` katına iniyordu: fark 20'de ~1/50, 30'da
  ~1e-6; sigmoid + ikili çapraz entropide f32'de σ(z) 1'e yuvarlanınca tam 0. Eğitim döngüsü
  artık son katman Dense + softmax/sigmoid ve kayıp `capraz_entropi`, `seyrek_capraz_entropi` ya
  da `ikili_capraz_entropi` olduğunda aktivasyon girdisine göre birleşik türevi (`p − y`, aynı
  ölçekle) doğrudan kullanıyor (`Loss::logit_gradyani`, `Layer::backward_logit`). Olağan bölgede
  sonuç değişmiyor (testler `model.rs`'de). GPU eğitim yolu (`hesap_egitim.wgsl`) aynı kalıbı
  taşıyor; bu değişiklik ona dokunmuyor.
- **Kokpit onay penceresi ve Vekil onayı sıkılaştırıldı** — onay penceresi kabuk komutunu,
  yazılacak dosya içeriğini ve refaktör isteğini artık kısaltmadan, kaydırılabilir alanda
  gösteriyor (önceden komutun yalnız ilk 200 karakteri görünüyordu, dosya yazmada yalnız yol ve
  karakter sayısı). Dosya yazan adımlarda yazmaya izin verilen klasörler de listeleniyor. Vekil'in
  bekleyen sonlandırması yalnız onay kelimelerinden oluşan mesajla («evet», «Evet, sonlandır»)
  onaylanıyor; başka bir soruya verilen «evet, notu kaydet» artık süreç kapatmıyor. Yalnız disk
  eşiği aşıldığında süreç sonlandırma önerilmiyor ve otonom mod süreç kapatmıyor; dolu disk süreç
  kapatılarak boşalmaz
- **Kokpit terminal paneli taşması** — uzun sohbet satırları sağ paneli genişletip orta paneli
  (REZONANS) eziyordu; satırlar artık balon içinde alt alta sarılıyor ve yan panellerin genişliği
  sınırlı. Hata ayıklama derlemesinde görünen turuncu "Unaligned" egui işareti kapatıldı.
- **Kokpit `cargo check` / proje kontrolü** — var olmayan `--features turk_sistem` bayrağıyla
  çağrıldığı için her zaman "does not contain this feature" hatası veriyordu; bayrak kaldırıldı.
- **Kokpit proje kontrolü yorumu** — başarılı `cargo check` sonucunda ("Rust hatası
  bulunamadı") TÜRK yine "Kodda hata yakaladım" diyordu; yorum artık ✓ / ✗ önekine bakıyor.
  Araç hiç çalışamadıysa (dizin yok, cargo başlatılamadı) "kontrol tamamlanamadı" diyor.
- `veri_yukle("veri.npz")` gibi CSV olmayan dosyalar (NumPy, IDX, `.gz`, `.xlsx` …) CSV sanılıp
  anlamsız bir ayrıştırma hatası veriyordu; artık hem çalıştırırken hem `turk check`te dosyanın
  nasıl CSV'ye çevrileceğini söyleyen bir hata veriyor
- `turk veri mnist`: 28×28 olmayan IDX görüntü dosyası sessizce kaymış sütunlu bir CSV
  üretiyordu; artık reddediliyor

- **Kokpit: `İ` harfli komutlar** — `İ` içeren girdilerde komut, not ve anahtar sözcük ayıklama
  yanlış yeri kesiyor ya da paniğe düşüyordu; «İzmir» gibi şehir adları tanınmıyordu
- **Kokpit: Vekil komutları** — «vekil otonom açma» otonom modu açıyor, «onaylamıyorum» süreç
  sonlandırmayı onaylıyordu. Komutlar artık kelime düzeyinde eşleşir; olumsuz biçimler bir şey
  açmaz ya da onaylamaz
- Model kaydında aynı dosyaya eşzamanlı iki kayıt aynı geçici dosyayı kullanabiliyordu

- **En iyi checkpoint geri yüklemesi** — checkpoint dosyası yazılamadığında eğitim sonunda
  diskteki eski bir dosya eğitilen modelin üstüne yüklenebiliyordu. Artık yalnızca bu eğitimde
  başarıyla yazılmış checkpoint geri yüklenir
- **Model kaydı atomik** — `model.kaydet`, ikili kayıt ve eğitim geçmişi önce geçici dosyaya
  yazılıp `rename` ile yerine konur; yarıda kalan yazma eski dosyayı bozmaz
- Bağımlılıklarda bilinen güvenlik açıkları yamalı sürümlere çekildi (serde_json, url, rand,
  tokio, quinn-proto …); CI artık `cargo audit` çalıştırır ve her adımda `--locked` kullanır
- `turk cihaz` bilinmeyen bir alt komutu (ör. eski sürümde `cikarim`) sessizce yok sayıp yalnızca
  cihaz listesini yazıyordu; artık hata verir ve geçerli alt komutları sayar
- `cihaz=gpu` günlüğü wgpu kullanılırken de "(cuBLAS)" yazıyordu; artık kartın adı ve
  arka ucu yazılır (CUDA'da "(CUDA, cuBLAS)") ve her ileri geçişte değil bir kez yazılır
- **ONNX dışa aktarma aktivasyonları kaybetmiyor** — LeakyReLU, ELU, SELU, GELU, Mish ve Swish
  önceden dışa aktarmada düşüyor, içe aktarılan model farklı tahmin veriyordu
- SGD `decay` sayacı her katmanda değil her adımda bir artar (önceden katman sayısı kadar hızlı
  azalıyordu)
- **`cihaz=gpu` dürüstlüğü** — gerçek GPU desteği yoktur; `gpu` seçilince uyarı verilir ve
  paralel CPU kullanılır, `cihazlar()` tablosu bunu açıkça yazar. `INSTALL.md`'deki "CUDA
  destekli GPU" ifadesi ve `docs/performans.md`'deki ölçülmemiş yüzdeler kaldırıldı
- **Panik denetimi** — kayıp fonksiyonları boyut uyuşmazlığında ve boş batch'te, `argmax` NaN
  girdide, `mean_axis` geçersiz eksende panik yerine açık Türkçe hata verir; bozuk ağırlık
  dosyası sessizce rastgele ağırlıkla yüklenmek yerine hata verir

- **Checkpoint optimizer durumunu saklar, devam ettirme doğrulandı** — model dosyası
  (JSON ve bincode, şema 1.1) artık `optimizer_durumu` alanında optimizer'ın bütün ayarlarını
  ve birikmiş durumunu taşır (Adam/AdamW momentleri ve adım sayacı, SGD hızı, RMSProp kare
  ortalaması). Önceden yalnızca öğrenme oranı yazılıyordu: `devam_et=true` Adam'ı sıfır
  momentle yeniden başlatıyor, momentum/beta/weight decay ayarları varsayılana dönüyordu.
  `tests/egitime_devam.rs`, "N epoch → kaydet → yükle → N epoch" sonucunun kesintisiz 2N epoch ile
  bit bit aynı olduğunu altı optimizer ayarı ve iki dosya biçimi için doğrular. Eski dosyalar
  okunmaya devam eder (durum sıfırdan başlar)
- Momentumlu SGD kaydedilip yüklenince Nesterov'a dönüşmüyor
- En iyi checkpoint'e geri dönüş, eğitimde kullanılan optimizer ayarlarını varsayılana
  sıfırlamıyor
- JSON model dosyasındaki ağırlıklar bit bit aynı geri okunuyor (`serde_json`
  `float_roundtrip`; önceden bazı değerler son basamakta kayıyordu)
- Durumsuz `Optimizer::update` artık eğitimdeki durumlu yolla (`update_katman`) aynı formülü
  çalıştırır; dört optimizer'daki ikinci kopya matematik ve hiç okunmayan alanlar
  (`velocity_*`, `m_weights`/`v_weights`, `cache_*`, Adam `t`) kaldırıldı. Davranış aynı: her çağrı
  sıfır durumdan ilk adımdır. `cargo bench --bench optimizer_benchmarks` (128×64): SGD
  10.2→7.1 µs, Adam 40.7→28.1 µs, AdamW 44.3→28.0 µs, RMSProp 24.2→16.6 µs
- **Hedef sütun bulunamazsa hata**: `veri_yukle(..., hedef_kolon="x")` artık sütunları listeleyen
  açık bir hata verir (önceden uyarıyla son sütunu hedef alıp yanlış eğitiyordu); başlıksız
  dosyada `hedef_kolon` verilirse de hata verir
- **Noktalı virgüllü ve sekmeli CSV**: ayırıcı ilk satırdan algılanır; `;` / sekme dosyalarında
  ondalık virgül (`1,5`) kabul edilir (Türkçe Excel CSV'leri). UTF-8 BOM ilk sütun adından atılır
- **CSV okuma hızı ve UTF-8**: satırlar tamponlu okunur (36 MB dosyanın indekslenmesi 5,5 sn →
  0,03 sn) ve UTF-8 olarak çözülür; Türkçe sütun adları (`Işık`, `yaş`) bozulmaz, hedef sütun
  Türkçe büyük/küçük harf kurallarıyla eşleşir
- `derle`, `egit` ve `veri_yukle` bilinmeyen parametre adlarında (`egit(10, 4, sabirr=3)`),
  fazla konumsal değerde ve `adam(foo=1)` / `adam(0.1, 0.2)` gibi optimizer argümanlarında
  hata verir (önceden sessizce yok sayılıyordu)
- WASM: epoch metriklerinde doğruluk artık gerçekten ölçüldüğü epoch'ta yazılır (ALPER her epoch
  sonunda ölçer; oyun alanında yalnızca son epoch, diğerleri `null`). Önceden her epoch'a son
  doğruluk kopyalanıyordu
- `turk veri mnist dosya.csv 0` indirmeye başlamadan reddedilir
- **Dondurulmuş katmanlar eğitimde güncelleniyordu**: `set_trainable(false)` olan katmanlar
  artık optimizer adımından atlanır
- **Geri yayılım ileri geçişi tekrarlamıyor**: ara girdiler `forward` sırasında saklanır.
  Önceden Dropout kaybı bir maskeyle, gradyanı başka bir maskeyle hesaplıyor, BatchNorm hareketli
  ortalamaları adım başına iki kez güncelleniyordu; her adımda gereksiz bir ileri geçiş yapılıyordu
- Conv2D'de girdiden büyük çekirdek katman eklenirken açık hata verir (önceden eğitimde panic)
- Katman parametrelerinde bilinmeyen adlar (`lstm(..., birimm=3)`) ve fazla konumsal değerler
  sessizce yok sayılmak yerine hata verir; `conv1d` de `sekans=` kabul eder
- `onnx_ice_aktar` sonrası `derle(...)` çağırmadan tahmin yapılabilir (varsayılan Adam + MSE)
- Epoch eğitim kaybı örnek sayısıyla ağırlıklı ortalanır; küçük son batch sonucu çarpıtmaz
- **Gradyan hataları** (sayısal türevle karşılaştıran kalıcı testler eklendi:
  `tests/gradyan_kontrolu.rs`):
  - Huber kaybının gradyanı ters işaretliydi (model hedeften uzaklaşıyordu) ve çok çıkışlı
    modelde panik veriyordu
  - softmax + `seyrek_capraz_entropi`: yalnızca doğru sınıfa gradyan gidiyordu; artık tüm
    sınıflar güncellenir
  - softmax'ın türevi 1 sayılıyordu; artık tam Jacobian uygulanır (`Activation::geri_yay`),
    kayıplar olasılıklara göre gerçek türevi döndürür. softmax + MSE/Huber gibi birleşimler
    doğru eğitilir; softmax + çapraz entropi aynı sonucu verir
    (Dense, Conv1D ve Conv2D katmanlarında)
  - `swish` ileri hesaplamada kendi türevini döndürüyordu
- Precision / Recall / F1 gerçek tanımlarıyla hesaplanır (ikilide pozitif sınıf, çok
  sınıflıda makro ortalama); önceden üçü de doğruluğu veriyordu
- 2^28'den büyük ağırlık matrisi (ör. `yogun(100000, 100000)`) programı çökertmek yerine
  hata verir
- Gömme katmanı sözlük dışı ya da tam sayı olmayan kimlikleri sessizce kırpmak yerine hata verir
- `StandardScaler` / `MinMaxScaler` / `Normalizer` derlemenin `Float` türünü kullanır
  (önceden yalnızca f32)
- Betikte kesirli liste indeksi "tam sayı olmalı" hatası verir
- Derlenmeyen `src/python.rs`, `src/parser/` ve kullanılmayan 1 MB'lık iki
  `mnist_model.json` kaldırıldı (crates.io paketine giriyordu)
- CI artık `turk-cli` ve kokpit (`turk-sistem`) testlerini de çalıştırır
- **Kayıp fonksiyonu modelle birlikte kaydedilir.** JSON ve ikili kayıtlar kaybın adını
  taşır; önceden `yukle`, `devam_et` ve doğrulamalı `egit` sonunda en iyi modelin geri
  yüklenmesi kaybı sessizce MSE'ye çeviriyordu (aynı betikteki ikinci `egit` MSE ile
  eğitiyordu). Eski ikili dosyalar okunmaya devam eder
- Eğitim/doğrulama bölmesi her çalıştırmada aynıdır; `yukle` + `veri_yukle(bolme=…)` ile
  ölçülen doğruluk artık eğitimde görülen örnekleri içermez
- Python sarmalayıcı: hata durumunda TÜRK'ün mesajını taşıyan `TurkHatasi`; çalışma
  dizinini değiştirmez (CLI ile aynı göreli yol davranışı); `load_model_summary` doğru
  optimizer/kayıp bilgisini döndürür; olmayan `cargo.ps1` ve yalnızca Windows'a özgü yollar
  önerilmez
- Betikte sayı taşması (`us(10, 400)`, `1e308 * 10`) ve tanımsız sonuçlar hata verir;
  `yuvarla(x, 400)` NaN yerine `x` döndürür
- `egit(..., sabir=n)` için `min_delta` varsayılanı `0.0001`; önceden çok küçük
  iyileşmeler erken durdurmayı sonsuza dek erteliyordu
- `metin_veri_yukle`, kapanmayan çift tırnağı başladığı satırla bildirir
- Kokpit başlığı paket sürümünü gösterir
- CSV'deki `NaN` / `inf` hücreleri satır ve sütun bilgisiyle reddedilir; kayıp fonksiyonları
  NaN tahmini artık epsilon'a kırpıp gizlemez, böylece ıraksama koruması devreye girer
  (önceden ağırlıklar sessizce NaN oluyor, kaydedilen model geri yüklenemiyordu)
- CSV hata mesajları satır/sütun numarası verir; kısa doğrulama satırı panik yerine hata döner
- Boş MNIST IDX dosyası reddedilir; f32 derlemesinde temsil edilemeyen öğrenme oranı ve sonlu
  olmayan doğrulama kaybı eğitimi durdurur
- Doğrulama verisi olmadan `egit`, her iyileşmede modeli geçici dizine yazmaz (hiç geri
  yüklenmiyordu; büyük modellerde boşa disk yazımıydı)
- `model_bilgisi()`, `cihaz_bilgisi()`, `model_zoo()` çıktısı bir kez basılır; model özeti
  kutusu uzun katman adlarında hizalı kalır; çok satırlı sonuçlar girintili yazılır
- `turk run/check` hataları bir kez gösterilir; yardım ekranı güncel komutları listeler,
  eksik/bilinmeyen argümanda tüm yardım dökülmez
- Göreli CSV yolu bulunamadığında hata, çalışma dizinini ipucu olarak gösterir
- BatchNorm hareketli ortalama/varyansı `kaydet` / `yukle` ve ONNX ile kaydedilir; önceden
  yüklenen modelin tahminleri değişiyordu
- BatchNorm, tek örnekli eğitim batch'inde (veri sayısı batch'e bölünmeyince son batch) önceki
  batch'in önbelleğiyle yanlış gradyan hesaplıyor, önünde MaxPool/Conv varsa paniğe yol açıyordu
- `seyrek_capraz_entropi` ile çıkış sayısını aşan etiket panik yerine açıklayıcı hata verir
- Kayıp NaN/sonsuz olduğunda eğitim sessizce sürmek yerine öneriyle durur
- Sıfır ya da negatif öğrenme oranı, sıfır birimli `yogun` / `batch_norm` / `flatten` reddedilir
- `turk check`, katmansız ya da derlenmemiş modelde `egit`'i çalıştırmayla aynı mesajla reddeder
- Duygu Zoo modeli dropout + erken durdurma ile daha kararlı
- `turk zoo list` kutu hizası ve uzun açıklamaların satır kaydırması; banner hizası
- Karıştırma testi kararsızlığı; CSV testleri geçici dizine yazar

- Model Zoo, `pip install turk-ml` / `cargo install turk-ml` ile kurulan `turk`'te depo olmadan
  çalışır (dosyalar ikiliye gömülü)
- Etiket sütunu ile çıkış boyutu uyuşmadığında ndarray paniği yerine açıklayıcı hata
  (hem çalıştırmada hem `turk check`'te); `ikili_capraz_entropi` 0–1 dışı etiketi reddeder
- `egit(0, 4)` ve `egit(5, 0)` reddedilir
- `derle` günlüğünde varsayılan öğrenme oranı `NaN` yerine gerçek değeriyle yazılır
- `yukle` / `modeli_ikili_yukle` hataları dosya adını içerir
- `--features f32` ile başarısız olan dikkat testi; CI f32 testlerini de çalıştırır
- Model Zoo listesinde Türkçe karakterli metinlerde UTF-8 kısaltma paniği
- Geri çekilmiş (yanked) bağımlılık sürümleri güncellendi

### Removed

- Boş ya da eskimiş belgeler: `EXAMPLES.md`, `README_PERF.md`, `docs/ARCHITECTURE.md`
  (kökteki `ARCHITECTURE.md` geçerli), `dependencies_analysis.md`,
  `examples/taslak/MODEL_ZOO_ESKI.md`. `TODO.md` yalnızca yol haritasıdır; iş maddeleri GitHub
  Issues'ta
- `turk::ast`, `turk::lexer`, `turk::token` modülleri ve `Sequential::from_ast` — hiçbir
  çalışma yolu tarafından kullanılmayan eski komut ağacı. `.turk` dosyaları `turk::betik`
  ile çalışır

### 14 Aralık 2026'ya kadar eklenenler

Aşağıdaki üç başlık da 0.5.0'ın parçasıdır; numara manifestlere bu tarihte yazılmış, ama yayımlanmamıştı.

### Added

- **Betik yorumlayıcısı (`src/betik.rs`)** — `.turk` dosyalarında değişkenler, ifadeler
  (`+ - * / %`, karşılaştırma, `ve` / `veya` / `değil`), listeler ve indeksleme
- **Koşullar ve döngüler** — `eğer / değilse eğer / değilse`, `her x için liste`, `tekrarla n`,
  `kır`, `devam`; anahtar kelimeler Türkçe karakterli ya da karaktersiz yazılabilir
- **Kullanıcı işlevleri** — `işlev ad(a, b) { ... döndür ... }`, yerel kapsam, özyineleme
- **Yerleşik işlevler** — `yazdir`, `uzunluk`, `aralik`, `yuvarla`, `mutlak`, `karekok`, `us`,
  `min`, `maks`, `toplam`, `ortalama`, `metin`, `sayi`, `ekle`
- **Model komutlarında değişkenler** — `katman_ekle(yogun(2, gizli, "relu"))`,
  `derle(adam(oran))`, `kayip = egit(epoch * 2, 4)`
- **`degerlendir()` ve `dogruluk()`** — doğrulama (yoksa eğitim) kümesinde kayıp ve doğruluk döndürür
- **"… mi demek istediniz?" önerileri** — bilinmeyen komut, işlev ve değişken adları için
- **`turk repl`** — çok satırlı bloklar ve oturum boyunca kalan değişkenler/işlevler
- `examples/hiperparametre_taramasi.turk`
- **VS Code eklentisi** (`editors/vscode-turk/`) — `.turk` sözdizimi renklendirme, parantez
  eşleştirme ve blok girintisi
- **Tekrarlayan katmanlar** (`src/rnn.rs`) — `rnn`, `lstm`, `gru`; zamanda geri yayılım,
  `dizi_dondur` ile üst üste kullanım, JSON kaydet/yükle, sonlu fark gradyan testleri
- **Öz-dikkat katmanı** (`src/dikkat.rs`) — `dikkat(giris, sekans [, boyut, dizi_dondur])`
- **Türkçe alt-sözcük (BPE) tokenizer** (`src/metin.rs`) — Türkçe küçük harf (`I→ı`, `İ→i`),
  deterministik eğitim, kodla/çöz, JSON kaydet/yükle
- **`metin_veri_yukle`, `tahmin_metin`, `sozluk_kaydet`, `sozluk_yukle`** DSL komutları
- **Türkçe duygu veri seti** (`examples/veri/duygu.csv`, 600 yorum) ve
  `examples/duygu_analizi.turk` (LSTM), `examples/duygu_dikkat.turk` (öz-dikkat)

### Fixed

- **Optimizer durumu artık korunuyor** — `Adam`, `AdamW`, `RMSProp` ve momentumlu `SGD`
  her adımda sıfırdan başlıyordu (moment tahminleri kaybolduğu için Adam pratikte işaret-SGD
  gibi davranıyordu). Durum artık katman başına tutuluyor; AdamW ağırlık azaltması ayrık uygulanıyor.

### Changed

- **Paket adı `turk-ml`** — `turk` adı crates.io ve PyPI'da alınmış olduğu için. Kütüphane
  adı (`use turk::...`) ve `turk` komutu değişmedi
- **PyPI wheel'i** — `pip install turk-ml`, Rust gerektirmeden `turk` aracını kurar (maturin);
  sürüm iş akışı crates.io ve PyPI'ya (Trusted Publishing) yayınlar, CI yayın provası yapar
- **Sistem otomasyonu ayrı crate'e taşındı** — `asistan`, `otomasyon`, `ses` modülleri ve
  `turk_sistem` uygulaması artık `crates/turk-sistem` (çalıştırma: `cargo run -p turk-sistem`).
  `turk-ml` çekirdeği sysinfo / tokio / reqwest / cpal / windows-sys bağımlılıklarından kurtuldu;
  `turk_sistem` ve `turk_ses` özellikleri kaldırıldı
- `turk run` / `turk check`, Model Zoo ve WASM playground aynı betik yorumlayıcısını kullanır;
  sözdizimi hataları (kapanmayan blok dahil) çalıştırmadan önce bulunur

## [0.4.0] — 2026-12-14

### Added

- **ALPER v0.4 / Göktürk Kokpit** — 165 kartlık Türkçe bilgi bankası, Wikipedia köprüsü, not defteri / geri sayım / birim çevirici, Softmax top-3 çubukları, playground'da 2D karar sınırı
- **`tahmin([[...]])` DSL komutu** — eğitilmiş modelle çıkarım (`tahmin_et` takma adı); `turk check` girdi boyutunu doğrular
- **Satır içi öğrenme oranı** — `derle(adam(0.01), ikili_capraz_entropi())`; kayıp ikinci argüman olarak da verilebilir
- **Türkçe kayıp adları** — `ikili_capraz_entropi`, `capraz_entropi`, `seyrek_capraz_entropi`, `ortalama_kare_hata`, `ortalama_mutlak_hata`
- **Yerleşik veri setleri native'de** — `veri_yukle("xor")` ve `veri_yukle("kume")` artık CLI/masaüstünde de çalışır (önceden yalnızca WASM)
- **Türkçe CLI takma adları** — `turk calistir` (= `run`), `turk denetle` (= `check`)
- **CI: tüm `.turk` örnekleri denetlenir** — `examples/` ve `model_zoo/` altındaki her dosya `turk check` ile doğrulanır
- `model_zoo/xor/xor_data.csv` örnek verisi

### Changed

- `parallel` özelliği varsayılan oldu; `cihaz=paralel` artık ek bayrak olmadan çalışır
- `turk check`: diskte olmayan veri dosyası (ör. MNIST CSV) hata yerine uyarı verir; sözdizimi ve model kontrolü yine yapılır
- Çalışmayan blok sözdizimi örnekleri `examples/taslak/` altına taşındı; çalışan örnekler resmi sözdizimine çevrildi
- `docs/dil_referansi.md` gerçek dile göre yeniden yazıldı; planlanan yapılar ayrı bölümde
- DSL argümanları parantez/tırnak farkında bölünür (`adam(0.01, 0.9), mse`)

### Fixed

- README'deki XOR örneği (`adam(0.01)`) "Desteklenmeyen optimizasyon algoritması" hatası veriyordu
- Model Zoo `mnist_mlp`, `mnist_cnn` ve `xor` betikleri `turk check`'ten geçmiyordu
- Kokpit: Wikipedia sonuç bağlantıları `href` içinde kaçışlanır, yalnızca `http(s)` kabul edilir
- 0.3.0'da "eklendi" diye geçen `blas` bayrağı henüz etkisizdir; README ve `Cargo.toml` bunu açıkça belirtir

### Removed

- Kullanılmayan `src/parser_old.rs` ve `turk-gui/` iskeleti
- Kullanılmayan `gpu` özellik bayrağı (`cihaz=gpu` takma adı paralel CPU için çalışmaya devam eder)

---

## [0.3.0] — 2026-11-18

### Added

- **WASM browser playground** — tarayıcıda `.turk` DSL çalıştırma (`--features wasm`), GitHub Pages demosu
- **Göktürk Kokpit (ALPER)** — `/kokpit/` birleşik portal: yerli `turk` niyet beyni (TF-IDF→MLP), açık web araştırma, canlı eğitim/çıkarım (harici LLM yok)
- **Interactive live inference** — playground’da `tahmin_et` / `predict`, dinamik girdi alanları ve model JSON indirme
- **`f32` precision feature** — varsayılan `f64` yerine tek hassasiyet (`--features f32`)
- **Optional BLAS acceleration** — OpenBLAS üzerinden `ndarray` hızlandırma (`--features blas`)
- Sentetik `veri_yukle("kume")` — deterministik 2-küme ikili sınıflandırma veri seti (WASM / playground)

### Changed

- SemVer hizası: paket sürümü `0.3.0` (önceki yanlış etiket `v3.0.0` kaldırıldı)
- Yardımcı scriptler `scripts/` altına taşındı; kök `.turk` örnekleri `examples/` içinde
- İkili doğruluk metriği: tek çıkışlı modellerde 0.5 eşiği
- Doğrulama / `evaluate` sırasında Dropout ve BatchNorm **inference mode** (`set_training(false)`)
- CI/CD modernizasyonu (fmt, clippy `-D warnings`, çoklu OS test, Docs/Pages WASM yayınlama)

### Security

- PII sanitize, sıkılaştırılmış `.gitignore`, korumalı model/checkpoint yolları

[0.5.1]: https://github.com/SphereXLabs/turk-ml-framework/releases/tag/v0.5.1
[0.5.0]: https://github.com/SphereXLabs/turk-ml-framework/releases/tag/v0.5.0
[0.4.0]: https://github.com/SphereXLabs/turk-ml-framework/releases/tag/v0.4.0
[0.3.0]: https://github.com/SphereXLabs/turk-ml-framework/releases/tag/v0.3.0
