# ADR-0011: Otomasyon araçlarında derleyiciyle zorlanan onay sınırı

- **Durum:** Accepted; kısmen [ADR-0012](0012-isleme-bagli-onay.md) ile değiştirildi (`Onay` artık yalnız onaylanmış bir istekten üretilir; Vekil mesajlarından üretim kalkar)
- **Tarih:** 2026-12-20
- **Sahip/onay:** Proje sahibi (AetherS), 2026-12-20 tarihli karar: "Onay belgesi + iç fonksiyonları kapat".
- **Bağlam:** `crates/turk-sistem` içinde kullanıcı onayı yalnızca `AsistanBeyni` akışında uygulanıyordu. Dosya yazan, komut çalıştıran ve süreç sonlandıran fonksiyonlar (`arac_calistir`, `zincir_yurut`, `kod_yaz_uygula`, `proje_refaktor_yurut`, `terminal_komutu_calistir`, `surec_baslat`, `os_seviyesi_kontrol`, `cargo_check_json` …) `pub` ve `lib.rs`'den dışa açıktı; kendileri onay denetlemiyordu. Depodaki çağıranların hepsi onaydan sonra geliyordu, ama sınır yalnızca bir kural olarak duruyordu. Anayasa §5 ve §6B otonom araçların "ortak, merkezi ve atlanamaz" bir politikaya tabi olmasını ister.
- **Karar:**
  - `guvenlik::Onay` tipi eklendi: alanı gizli, `Clone`/`Default` yok, kurucusu `pub(crate)`. Crate dışında üretilemez.
  - Genel giriş noktaları onay gerektiren iş için `Onay` ister: `arac_calistir(arac, Option<&Onay>)` ve `zincir_yurut(plan, Option<&Onay>)`. `None` ile yalnızca salt okunur araçlar çalışır; ötekiler `engellendi` denetim kaydıyla hata verir.
  - `Onay` yalnızca kullanıcının açık onayından hemen sonra üretilir: `AsistanBeyni::bekleyeni_onayla` ve Vekil'in onay penceresinden gelen mesajları (`VekilKomut::OptimizasyonOnayla`, onay penceresiyle açılan `OtonomMod(true)`).
  - Alttaki yazma, komut, derleme ve süreç fonksiyonları `pub(crate)` oldu ve dışa aktarımdan çıkarıldı. Kullanılmaz hâle gelen `cargo_check_json_async` silindi.
- **Alternatifler:**
  - Yalnız iç fonksiyonları kapatmak (token yok): crate içinde onaysız çağrı derleyiciyle engellenmez.
  - Değiştirmemek, bulguyu kaydetmek: §6B ile çelişki sürer.
- **Gerekçe:** Onay sınırı derleme zamanında zorlanır; yeni bir çağıran onayı atlayamaz, crate içindeki kod da `Onay` olmadan onay gerektiren aracı çalıştıramaz.
- **Sonuçlar:** Olumlu: tek, atlanamaz giriş noktası; onaysız denemeler denetim kaydına düşer. Olumsuz: `turk-sistem` genel API'si daraldı (crate yayınlanmıyor, `publish = false`; depoda crate dışı çağıran yoktu). Crate içinde `Onay::kullanici_onayladi()` çağrısı hâlâ bir sorumluluktur; yeni çağrı yerleri incelemede gerekçelendirilmelidir.
- **Güvenlik etkisi:** Onay ve zorunlu denetim kaydı bütün yazma/komut/süreç yollarında geçerli.
- **Performans etkisi:** Yok.
- **Uyumluluk/API etkisi:** `arac_calistir` ve `zincir_yurut` imzası değişti; `dosya_yaz`, `dosya_olustur`, `proje_derle`, `proje_kontrol`, `terminal_komutu_calistir`, `surec_baslat`, `kod_yaz_uygula`, `kod_enjekte_et`, `proje_refaktor_yurut`, `cargo_check_json`, `otonom_derle_*`, `hata_onar`, `os_seviyesi_kontrol`, `secili_surecleri_sonlandir` artık crate dışından erişilemez.
- **Test/doğrulama:** `araclar::tests::onay_gerektiren_arac_onaysiz_calismaz`, `salt_okunur_arac_onaysiz_calisir`, `otonom_zincir_planlayici::tests::onaysiz_zincir_*`, mevcut `beyin` onay testleri.
- **İlgili kararlar ve dosyalar:**
  - [ADR-0004](0004-onay-politikasi.md)
  - [AI_ENGINEERING_CONSTITUTION §5, §6B](../muhendislik/AI_ENGINEERING_CONSTITUTION.md)
  - `crates/turk-sistem/src/otomasyon/guvenlik.rs`, `araclar.rs`, `vekil.rs`, `crates/turk-sistem/src/asistan/`

## Kaynaklar
- Dış inceleme bulgusu "B. Onay yalnızca çağrı zincirinin bir noktasında mı uygulanıyor?" ve proje sahibinin 2026-12-20 kararı.
