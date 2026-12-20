//! Kokpit güvenlik katmanı: yol sınırı, zaman aşımı, yedek ve denetim kaydı.
//!
//! Dosya yazan, süreç başlatan ya da süreç sonlandıran her araç bu modülden geçer:
//! - yazma yolları çalışma kökü (ya da TÜRK veri dizini) altında olmalıdır;
//! - üzerine yazılan kaynak dosyanın önce yedeği alınır;
//! - kabuk ve cargo komutları zaman aşımıyla çalışır;
//! - her onay, ret, çalıştırma ve engelleme denetim kaydına (JSON satırları) yazılır.
//!
//! ## Onay sınırı: derleyici kanıtı
//!
//! Aşağıdaki çağrıların hiçbiri crate dışından derlenmez (ADR-0011, ADR-0012). Bu
//! örnekler `compile_fail` doctest'leridir; biri derlenmeye başlarsa test kırmızıya döner.
//! Hata kodunun doğru olduğu (E0603, E0624, E0451, E0599) ayrıca kanıt crate'iyle denetlenir.
//!
//! CF-1: `Onay` crate dışında üretilemez.
//!
//! ```compile_fail
//! let _ = turk_sistem::Onay::kullanici_onayladi();
//! ```
//!
//! CF-2: `Onay` alan yazımıyla da kurulamaz.
//!
//! ```compile_fail
//! let _ = turk_sistem::Onay { _ozel: () };
//! ```
//!
//! CF-3: kabuk komutu onaysız başlatılamaz.
//!
//! ```compile_fail
//! let _ = turk_sistem::otomasyon::sistem::surec_baslat("echo x");
//! ```
//!
//! CF-4: süreç sonlandırma yolu dışarıya kapalıdır.
//!
//! ```compile_fail
//! let _ = turk_sistem::otomasyon::vekil::os_seviyesi_kontrol;
//! ```
//!
//! CF-5: dosya yazımı dışarıya kapalıdır.
//!
//! ```compile_fail
//! let _ = turk_sistem::otomasyon::kod_ustasi::dosya_yaz("a", "b");
//! ```
//!
//! CF-6: proje refaktörü dışarıya kapalıdır.
//!
//! ```compile_fail
//! let _ = turk_sistem::otomasyon::refaktor::proje_refaktor_yurut("a", "b");
//! ```
//!
//! CF-7: otonom mod pencere ve kayıt olmadan açılamaz (ADR-0012).
//!
//! ```compile_fail
//! turk_sistem::SistemVekili::otonom_mod_ayarla(true);
//! ```
//!
//! CF-8: yazma kökleri crate dışından genişletilemez (ADR-0012).
//!
//! ```compile_fail
//! let mut ayar = turk_sistem::otomasyon::guvenlik::ayar();
//! ayar.izinli_kokler = vec![std::path::PathBuf::from("/")];
//! turk_sistem::otomasyon::guvenlik::ayar_degistir(ayar);
//! ```

use super::onay::OnayKimligi;
use super::sistem::{proje_kok_dizini, turk_sistem_veri_dizini};
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::{OnceLock, RwLock};
use std::time::{Duration, Instant};

/// Kabuk komutları için varsayılan süre sınırı.
pub const KABUK_ZAMAN_ASIMI: Duration = Duration::from_secs(60);
/// `cargo check` / `cargo build` için süre sınırı.
pub const CARGO_ZAMAN_ASIMI: Duration = Duration::from_secs(15 * 60);

/// Güvenlik katmanının dizin ayarları.
#[derive(Debug, Clone)]
pub struct GuvenlikAyari {
    /// Yazmaya izin verilen kökler (kanonik).
    pub izinli_kokler: Vec<PathBuf>,
    /// Üzerine yazılan dosyaların yedeklendiği dizin.
    pub yedek_dizini: PathBuf,
    /// Denetim kaydı dosyası (JSON satırları).
    pub denetim_dosyasi: PathBuf,
}

impl GuvenlikAyari {
    fn varsayilan() -> Self {
        let veri = turk_sistem_veri_dizini();
        let mut kokler = Vec::new();
        let calisma = std::env::var_os("TURK_CALISMA_KOKU")
            .map(PathBuf::from)
            .unwrap_or_else(proje_kok_dizini);
        kokler.push(kanonik_ya_da_ayni(&calisma));
        kokler.push(kanonik_ya_da_ayni(&veri));
        Self {
            izinli_kokler: kokler,
            yedek_dizini: veri.join("yedek"),
            denetim_dosyasi: veri.join("denetim.jsonl"),
        }
    }
}

fn ayar_kilidi() -> &'static RwLock<GuvenlikAyari> {
    static AYAR: OnceLock<RwLock<GuvenlikAyari>> = OnceLock::new();
    AYAR.get_or_init(|| RwLock::new(GuvenlikAyari::varsayilan()))
}

/// Kullanıcı onayının kanıtı.
///
/// Dosya yazan, komut çalıştıran ya da süreç sonlandıran her genel giriş noktası
/// (`arac_calistir`, `zincir_yurut`) onay gerektiren bir iş için bunu ister. Değer yalnızca
/// bu crate'in onay akışlarında üretilir ve crate dışında oluşturulamaz, kopyalanamaz.
/// Asistan akışında yalnız onaylanmış bir istekten (`OnaylanmisIstek`) doğar ve o isteğin
/// `onay_id`, `kaynak` ve `istemci` alanlarını adım kayıtlarına taşır (ADR-0012). Vekil'de
/// hâlâ onay penceresinden gelen `VekilKomut` mesajlarıyla üretilir (ADR-0012 adım 4).
/// Alttaki yazma, komut ve süreç fonksiyonları `pub(crate)`'tir; böylece onay sınırı
/// derleyiciyle zorlanır, tek bir GUI kontrolüne bağlı kalmaz (anayasa §6B).
#[derive(Debug)]
pub struct Onay {
    _ozel: (),
    /// Onayı doğuran isteğin kimliği, kanalı ve istemcisi; isteğe bağlı değilse `None`.
    baglam: Option<(OnayKimligi, KayitKaynagi, &'static str)>,
}

impl Onay {
    /// Yalnızca kullanıcının açık onayından hemen sonra çağrılır. Bir isteğe bağlı değildir;
    /// asistan akışı bunun yerine `OnaylanmisIstek` kullanır.
    pub(crate) fn kullanici_onayladi() -> Self {
        Self {
            _ozel: (),
            baglam: None,
        }
    }

    /// Onaylanmış bir istekten doğan belirteç (`OnaylanmisIstek::yurutmeye_al`).
    pub(crate) fn istekten(
        kimlik: OnayKimligi,
        kaynak: KayitKaynagi,
        istemci: &'static str,
    ) -> Self {
        Self {
            _ozel: (),
            baglam: Some((kimlik, kaynak, istemci)),
        }
    }
}

/// Geçerli ayarların kopyası.
pub fn ayar() -> GuvenlikAyari {
    ayar_kilidi()
        .read()
        .map(|g| g.clone())
        .unwrap_or_else(|z| z.into_inner().clone())
}

/// Ayarları değiştirir. Yalnız crate içinden (testler ve `test_ortami`) çağrılır; dışarıdan
/// izinli kök genişletilemez (ADR-0012). Kullanıcının proje klasörü `TURK_CALISMA_KOKU` ile seçilir.
pub(crate) fn ayar_degistir(yeni: GuvenlikAyari) {
    let mut g = ayar_kilidi().write().unwrap_or_else(|z| z.into_inner());
    *g = GuvenlikAyari {
        izinli_kokler: yeni
            .izinli_kokler
            .iter()
            .map(|k| kanonik_ya_da_ayni(k))
            .collect(),
        ..yeni
    };
}

/// Testler için: bütün yazmaları süreç başına bir geçici dizine yönlendirir ve onu döndürür.
#[doc(hidden)]
pub fn test_ortami() -> PathBuf {
    static DIZIN: OnceLock<PathBuf> = OnceLock::new();
    DIZIN
        .get_or_init(|| {
            let d = std::env::temp_dir().join(format!("turk_sistem_test_{}", std::process::id()));
            let _ = std::fs::create_dir_all(&d);
            let d = kanonik_ya_da_ayni(&d);
            let mut a = ayar();
            a.izinli_kokler.push(d.clone());
            a.yedek_dizini = d.join("yedek");
            a.denetim_dosyasi = d.join("denetim.jsonl");
            ayar_degistir(a);
            d
        })
        .clone()
}

fn kanonik_ya_da_ayni(p: &Path) -> PathBuf {
    std::fs::canonicalize(p).unwrap_or_else(|_| mantiksal_normalle(p))
}

/// `..` ve `.` bileşenlerini diske bakmadan çözer.
fn mantiksal_normalle(p: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for c in p.components() {
        match c {
            Component::ParentDir => {
                out.pop();
            }
            Component::CurDir => {}
            diger => out.push(diger.as_os_str()),
        }
    }
    out
}

/// Henüz var olmayabilecek bir yolu kanonikleştirir: var olan en yakın atayı
/// kanonikleştirip kalan bileşenleri ekler. Sembolik bağlantıyla kökten kaçış böylece yakalanır.
pub fn kanonik_hedef(yol: &Path) -> PathBuf {
    let mutlak = if yol.is_absolute() {
        yol.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(yol)
    };
    let mutlak = mantiksal_normalle(&mutlak);
    let mut ata = mutlak.as_path();
    let mut kalan: Vec<std::ffi::OsString> = Vec::new();
    loop {
        if let Ok(k) = std::fs::canonicalize(ata) {
            let mut sonuc = k;
            for parca in kalan.iter().rev() {
                sonuc.push(parca);
            }
            return sonuc;
        }
        match (ata.parent(), ata.file_name()) {
            (Some(ust), Some(ad)) => {
                kalan.push(ad.to_os_string());
                ata = ust;
            }
            _ => return mutlak,
        }
    }
}

/// Yazma hedefinin izinli bir kök altında olduğunu doğrular; kanonik yolu döndürür.
pub fn yazma_yolu_dogrula(yol: &Path) -> Result<PathBuf, String> {
    let hedef = kanonik_hedef(yol);
    let a = ayar();
    if a.izinli_kokler.iter().any(|k| hedef.starts_with(k)) {
        Ok(hedef)
    } else {
        let mesaj = format!(
            "Güvenlik: {} çalışma kökü dışında; yazma engellendi. İzinli kökler: {}",
            hedef.display(),
            a.izinli_kokler
                .iter()
                .map(|k| k.display().to_string())
                .collect::<Vec<_>>()
                .join(", ")
        );
        denetim_kaydet("engellendi", "yol_siniri", &hedef.display().to_string());
        Err(mesaj)
    }
}

/// Dosya varsa yedek dizinine kopyalar; yedeğin yolunu döndürür.
pub fn yedek_al(yol: &Path) -> Result<Option<PathBuf>, String> {
    if !yol.is_file() {
        return Ok(None);
    }
    let dizin = ayar().yedek_dizini;
    std::fs::create_dir_all(&dizin)
        .map_err(|e| format!("Yedek dizini açılamadı ({}): {e}", dizin.display()))?;
    let ad = yol
        .file_name()
        .map(|a| a.to_string_lossy().into_owned())
        .unwrap_or_else(|| "dosya".into());
    let damga = chrono::Local::now().format("%Y%m%d-%H%M%S%.3f");
    let hedef = dizin.join(format!("{damga}_{ad}"));
    std::fs::copy(yol, &hedef).map_err(|e| format!("Yedek alınamadı ({}): {e}", yol.display()))?;
    denetim_kaydet(
        "yedek",
        "dosya",
        &format!("{} -> {}", yol.display(), hedef.display()),
    );
    Ok(Some(hedef))
}

/// Dosyayı aynı dizindeki geçici bir dosya üzerinden yazar ve `rename` ile yerine koyar.
///
/// Geçici dosya her çağrıda benzersiz adla ve `create_new` ile açılır: o adda bir dosya ya
/// da sembolik bağlantı zaten varsa takip edilmez, yazma başarısız olur. Böylece kökün
/// içine konmuş bir bağlantıyla kök dışındaki bir dosya ezilemez.
pub fn atomik_yaz(hedef: &Path, bayt: &[u8]) -> std::io::Result<()> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SAYAC: AtomicU64 = AtomicU64::new(0);
    let ad = hedef
        .file_name()
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, "dosya adı yok"))?;
    let mut gecici_ad = std::ffi::OsString::from(".");
    gecici_ad.push(ad);
    gecici_ad.push(format!(
        ".{}.{}.turk-gecici",
        std::process::id(),
        SAYAC.fetch_add(1, Ordering::Relaxed)
    ));
    let gecici = hedef.with_file_name(gecici_ad);
    let mut dosya = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&gecici)?;
    // Bu noktadan sonra geçici dosya bizim; hata olursa silinir.
    let sonuc = dosya
        .write_all(bayt)
        .and_then(|_| dosya.sync_all())
        .and_then(|_| {
            drop(dosya);
            std::fs::rename(&gecici, hedef)
        });
    if sonuc.is_err() {
        let _ = std::fs::remove_file(&gecici);
    }
    sonuc
}

/// Denetim kaydındaki `kaynak` alanı: kaydı kim yazdı, onay nereden geldi (ADR-0012).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum KayitKaynagi {
    /// Kütüphanenin kendi olayı (engellendi, sonlandırma başlıyor, tamamlandı…).
    Sistem,
    /// Kütüphaneyi kullanan istemcinin yazdığı olay (`istemci_olayi_kaydet`).
    Istemci,
    /// İnsan onayı onay penceresinden geldi (istemcinin beyanı).
    Pencere,
    /// İnsan onayı sohbetten geldi (istemcinin beyanı).
    Sohbet,
    /// Onayın kanalı bilinmiyor: onay henüz bir isteğe ve kaynağa bağlı değil (ADR-0012
    /// adım 4'e kadar Vekil mesajları).
    Bilinmiyor,
}

impl KayitKaynagi {
    fn ad(self) -> &'static str {
        match self {
            Self::Sistem => "sistem",
            Self::Istemci => "istemci",
            Self::Pencere => "pencere",
            Self::Sohbet => "sohbet",
            Self::Bilinmiyor => "bilinmiyor",
        }
    }
}

/// Denetim kaydına bir satır ekler. Kayıt yazılamazsa uyarı log'una yazar ve devam eder.
///
/// Bilgi amaçlı olaylar içindir (onay istendi, reddedildi, tamamlandı…). Kritik bir
/// işlemden *önce* yazılan kayıt için `denetim_kaydet_onayli_zorunlu` kullanılır. Yalnız crate
/// içindir (`kaynak: "sistem"`); istemciler `istemci_olayi_kaydet` kullanır.
pub(crate) fn denetim_kaydet(olay: &str, arac: &str, ayrinti: &str) {
    denetim_kaydet_kaynakli(olay, arac, ayrinti, KayitKaynagi::Sistem);
}

/// `denetim_kaydet` gibi, ama kaynağı açıkça verilir.
pub(crate) fn denetim_kaydet_kaynakli(olay: &str, arac: &str, ayrinti: &str, kaynak: KayitKaynagi) {
    denetim_kaydet_baglamli(olay, arac, ayrinti, kaynak, None, None);
}

/// Satırı onay isteğinin kimliği ve istemcisiyle yazar; yazılamazsa uyarı log'una yazar.
pub(crate) fn denetim_kaydet_baglamli(
    olay: &str,
    arac: &str,
    ayrinti: &str,
    kaynak: KayitKaynagi,
    onay_id: Option<OnayKimligi>,
    istemci: Option<&str>,
) {
    if let Err(e) = denetim_kaydet_baglamli_zorunlu(olay, arac, ayrinti, kaynak, onay_id, istemci) {
        log::warn!("{e}");
    }
}

/// `denetim_kaydet_baglamli` gibi, ama yazılamazsa hata döndürür.
pub(crate) fn denetim_kaydet_baglamli_zorunlu(
    olay: &str,
    arac: &str,
    ayrinti: &str,
    kaynak: KayitKaynagi,
    onay_id: Option<OnayKimligi>,
    istemci: Option<&str>,
) -> Result<(), String> {
    denetim_dosyasina_yaz(
        &ayar().denetim_dosyasi,
        &Satir {
            olay,
            arac,
            ayrinti,
            kaynak,
            onay_id,
            istemci,
        },
    )
}

/// Bir onayla yürütülen adımın kaydı: onay bir isteğe bağlıysa satır o isteğin `onay_id`,
/// `kaynak` ve `istemci` alanlarını taşır; değilse `kaynak: "sistem"` yazılır.
pub(crate) fn denetim_kaydet_onayli(olay: &str, arac: &str, ayrinti: &str, onay: &Onay) {
    if let Err(e) = denetim_kaydet_onayli_zorunlu(olay, arac, ayrinti, onay) {
        log::warn!("{e}");
    }
}

/// `denetim_kaydet_onayli` gibi, ama yazılamazsa hata döndürür.
///
/// Dosya yazan, komut çalıştıran ya da süreç sonlandıran işlemler başlamadan önce bununla
/// kayıt düşer ve hata alırsa işlemi başlatmaz: denetim kaydı olmadan kritik işlem yapılmaz.
pub(crate) fn denetim_kaydet_onayli_zorunlu(
    olay: &str,
    arac: &str,
    ayrinti: &str,
    onay: &Onay,
) -> Result<(), String> {
    match onay.baglam {
        Some((kimlik, kaynak, istemci)) => denetim_kaydet_baglamli_zorunlu(
            olay,
            arac,
            ayrinti,
            kaynak,
            Some(kimlik),
            Some(istemci),
        ),
        None => {
            denetim_kaydet_baglamli_zorunlu(olay, arac, ayrinti, KayitKaynagi::Sistem, None, None)
        }
    }
}

/// İstemcinin (ör. Kokpit arayüzü) denetim kaydına olay yazması için tek genel giriş.
///
/// Satır her zaman `kaynak: "istemci"` taşır; böylece istemci, kütüphanenin kendi
/// olaylarını (`onaylandi`, `surec_sonlandirildi`…) taklit edemez: aynı olay adı yazılsa
/// bile kaynağı ayırt edilir (ADR-0012). Kayıt yazılamazsa uyarı log'una yazılır.
///
/// Kütüphanenin iç kayıt fonksiyonları crate dışından çağrılamaz:
///
/// ```compile_fail
/// turk_sistem::otomasyon::guvenlik::denetim_kaydet("onaylandi", "vekil", "");
/// ```
pub fn istemci_olayi_kaydet(olay: &str, arac: &str, ayrinti: &str) {
    denetim_kaydet_kaynakli(olay, arac, ayrinti, KayitKaynagi::Istemci);
}

/// Denetim kaydının tek satırı.
struct Satir<'a> {
    olay: &'a str,
    arac: &'a str,
    ayrinti: &'a str,
    kaynak: KayitKaynagi,
    onay_id: Option<OnayKimligi>,
    istemci: Option<&'a str>,
}

#[cfg(test)]
thread_local! {
    static DENETIM_YAZILAMAZ: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Testler için: `f` çalışırken bu iş parçacığının denetim kaydı yazımları başarısız olur.
/// Ayar paylaşılan olduğu için dosya yolu değiştirilmez; paralel testler etkilenmez.
#[cfg(test)]
pub(crate) fn denetim_dosyasi_yazilamazken<T>(f: impl FnOnce() -> T) -> T {
    DENETIM_YAZILAMAZ.with(|d| d.set(true));
    let sonuc = f();
    DENETIM_YAZILAMAZ.with(|d| d.set(false));
    sonuc
}

fn denetim_dosyasina_yaz(dosya: &Path, s: &Satir<'_>) -> Result<(), String> {
    #[cfg(test)]
    if DENETIM_YAZILAMAZ.with(std::cell::Cell::get) {
        return Err(format!(
            "denetim kaydı yazılamadı ({}): test",
            dosya.display()
        ));
    }
    // `onay_id` ve `istemci` yalnız bir onay isteğine bağlı satırlarda dolar (ADR-0012);
    // ötekilerde boş (null) yazılır, satır biçimi sabit kalır.
    let satir = serde_json::json!({
        "zaman": chrono::Local::now().to_rfc3339(),
        "olay": s.olay,
        "arac": s.arac,
        "ayrinti": s.ayrinti,
        "kaynak": s.kaynak.ad(),
        "onay_id": s.onay_id.map(OnayKimligi::deger),
        "istemci": s.istemci,
    });
    // Satır tek parça yazılır ve yazımlar sıraya girer: Vekil, asistan ve zincir aynı anda
    // kayıt düşerse satırlar birbirine karışmaz (her satır geçerli JSON kalır).
    static YAZIM: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let satir = format!("{satir}\n");
    (|| -> std::io::Result<()> {
        if let Some(ust) = dosya.parent() {
            std::fs::create_dir_all(ust)?;
        }
        let _sira = YAZIM.lock().unwrap_or_else(|e| e.into_inner());
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(dosya)?;
        f.write_all(satir.as_bytes())
    })()
    .map_err(|e| format!("denetim kaydı yazılamadı ({}): {e}", dosya.display()))
}

/// Komutu süre sınırıyla çalıştırır; süre dolarsa süreci ve alt süreçlerini sonlandırır
/// ve hata döndürür.
///
/// Komut kendi süreç grubunda (Unix) başlatılır; zaman aşımında bütün grup, Windows'ta
/// `taskkill /T` ile bütün süreç ağacı sonlandırılır. Ana süreç bitse bile çıktı borusunu
/// açık tutan bir alt süreç beklemeyi süre sınırının ötesine uzatamaz.
pub fn zaman_asimli_calistir(komut: &mut Command, sure: Duration) -> Result<Output, String> {
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        komut.process_group(0);
    }
    let mut cocuk = komut
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("Süreç başlatılamadı: {e}"))?;
    let pid = cocuk.id();

    fn oku(mut akis: impl Read + Send + 'static) -> std::sync::mpsc::Receiver<Vec<u8>> {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let mut tampon = Vec::new();
            let _ = akis.read_to_end(&mut tampon);
            let _ = tx.send(tampon);
        });
        rx
    }
    let stdout = cocuk.stdout.take().map(oku);
    let stderr = cocuk.stderr.take().map(oku);

    let zaman_asimi = || {
        format!(
            "Zaman aşımı: komut {} saniyede bitmedi ve sonlandırıldı.",
            sure.as_secs()
        )
    };
    let son_an = Instant::now() + sure;
    let durum = loop {
        match cocuk.try_wait() {
            Ok(Some(d)) => break d,
            Ok(None) if Instant::now() >= son_an => {
                surec_agacini_sonlandir(pid);
                let _ = cocuk.kill();
                let _ = cocuk.wait();
                return Err(zaman_asimi());
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(25)),
            Err(e) => {
                surec_agacini_sonlandir(pid);
                return Err(format!("Süreç beklenemedi: {e}"));
            }
        }
    };

    // Ana süreç bitti; boruyu açık tutan bir alt süreç kalmışsa süre dolunca onu da kapat.
    let topla = |rx: Option<std::sync::mpsc::Receiver<Vec<u8>>>| -> Result<Vec<u8>, String> {
        let Some(rx) = rx else { return Ok(Vec::new()) };
        let kalan = son_an.saturating_duration_since(Instant::now());
        match rx.recv_timeout(kalan) {
            Ok(v) => Ok(v),
            Err(_) => {
                surec_agacini_sonlandir(pid);
                Err(zaman_asimi())
            }
        }
    };
    let stdout = topla(stdout)?;
    let stderr = topla(stderr)?;
    Ok(Output {
        status: durum,
        stdout,
        stderr,
    })
}

/// Süreci ve alt süreçlerini sonlandırır (Unix: süreç grubu, Windows: süreç ağacı).
fn surec_agacini_sonlandir(pid: u32) {
    #[cfg(unix)]
    let _ = Command::new("kill")
        .args(["-KILL", "--", &format!("-{pid}")])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
    #[cfg(windows)]
    let _ = Command::new("taskkill")
        .args(["/T", "/F", "/PID", &pid.to_string()])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
}

/// Türkçe girdiler için küçük harf: `İ` → `i` (Unicode'un `i̇` biçimi yerine), gerisi
/// `to_lowercase`. Böylece «İzmir» «izmir» ile, «İSTANBUL» «istanbul» ile eşleşir.
pub fn kucuk_harf(metin: &str) -> String {
    let mut out = String::with_capacity(metin.len());
    for c in metin.chars() {
        if c == 'İ' {
            out.push('i');
        } else {
            out.extend(c.to_lowercase());
        }
    }
    out
}

/// Türkçe metni aramaya hazırlar: küçük harf ve noktalı/noktasız i ile şapkalı
/// harfler tek biçime indirilir (`I`, `ı`, `İ`, `i` → `i`; `ç` → `c` …). Böylece
/// «IŞIK» «ışık» ile, «Eğitim» «egitim» ile eşleşir. Yalnızca karşılaştırma içindir;
/// karakter sayısı korunur, bayt dizinleri korunmaz.
pub fn arama_katla(metin: &str) -> String {
    kucuk_harf(metin)
        .chars()
        .map(|c| match c {
            'ç' => 'c',
            'ğ' => 'g',
            'ı' => 'i',
            'ö' => 'o',
            'ş' => 's',
            'ü' => 'u',
            'â' => 'a',
            'î' => 'i',
            'û' => 'u',
            _ => c,
        })
        .collect()
}

/// Küçük harfe çevrilmiş `aranan`ı `metin` içinde büyük/küçük harf duyarsız arar ve
/// eşleşmenin özgün metindeki bayt aralığını döndürür.
///
/// Küçük harfe çevirmek bazı harflerde bayt uzunluğunu değiştirir (`İ` 2 bayt, `i` 1 bayt),
/// bu yüzden küçük harfli kopyada bulunan dizin özgün metinde kullanılamaz. Bu işlev
/// dizinleri özgün metnin karakter sınırlarına eşler. `aranan` `kucuk_harf` biçiminde olmalı.
pub fn harf_duyarsiz_bul(metin: &str, aranan: &str) -> Option<(usize, usize)> {
    if aranan.is_empty() {
        return Some((0, 0));
    }
    let mut kucuk = String::with_capacity(metin.len());
    // kucuk'un her baytı için: onu üreten özgün karakterin (başlangıç, bitiş) baytı
    let mut harita: Vec<(usize, usize)> = Vec::with_capacity(metin.len());
    for (i, c) in metin.char_indices() {
        let bitis = i + c.len_utf8();
        let onceki = kucuk.len();
        if c == 'İ' {
            kucuk.push('i');
        } else {
            kucuk.extend(c.to_lowercase());
        }
        for _ in onceki..kucuk.len() {
            harita.push((i, bitis));
        }
    }
    let poz = kucuk.find(aranan)?;
    let bas = harita[poz].0;
    let son = harita[poz + aranan.len() - 1].1;
    Some((bas, son))
}

#[cfg(test)]
mod tests {

    /// Aynı anda yazan iş parçacıkları denetim kaydında satırları karıştırmaz.
    #[test]
    fn denetim_kaydi_eszamanli_yazimda_karismaz() {
        test_ortami();
        let uzun = "ç".repeat(4_000);
        let iscilar: Vec<_> = (0..8)
            .map(|i| {
                let uzun = uzun.clone();
                std::thread::spawn(move || {
                    for k in 0..25 {
                        denetim_kaydet("eszamanli_test", &format!("i{i}"), &format!("{k} {uzun}"));
                    }
                })
            })
            .collect();
        for i in iscilar {
            i.join().unwrap();
        }
        let metin = std::fs::read_to_string(ayar().denetim_dosyasi).unwrap();
        let mut sayi = 0;
        for satir in metin.lines() {
            let v: serde_json::Value =
                serde_json::from_str(satir).unwrap_or_else(|e| panic!("bozuk satır ({e})"));
            if v["olay"] == "eszamanli_test" {
                sayi += 1;
            }
        }
        assert_eq!(sayi, 200);
    }

    use super::*;

    #[test]
    fn harf_duyarsiz_bul_turkce_i() {
        let m = "İSTANBUL çalıştır: echo selam";
        let (_, son) = harf_duyarsiz_bul(m, "çalıştır:").unwrap();
        assert_eq!(m[son..].trim(), "echo selam");
        let m2 = "İİİ komut: ls";
        let (_, son) = harf_duyarsiz_bul(m2, "komut:").unwrap();
        assert_eq!(m2[son..].trim(), "ls");
        assert_eq!(harf_duyarsiz_bul("abc", "x"), None);
    }

    #[test]
    fn harf_duyarsiz_bul_ozgun_sinirlar() {
        let m = "İzmir";
        let (bas, son) = harf_duyarsiz_bul(m, "izmir").unwrap();
        assert_eq!(&m[bas..son], "İzmir");
        // genişleyen harf: "ẞ" -> "ß" ayrı, "ǅ" -> "ǆ"; sınırlar yine karakter sınırı
        let m = "AǅB";
        let (bas, son) = harf_duyarsiz_bul(m, "ǆb").unwrap();
        assert_eq!(&m[bas..son], "ǅB");
    }

    #[test]
    fn kucuk_harf_turkce() {
        assert_eq!(kucuk_harf("İzmir İSTANBUL"), "izmir istanbul");
    }

    #[test]
    fn yol_siniri_kok_disini_engeller() {
        let kok = test_ortami();
        assert!(yazma_yolu_dogrula(&kok.join("a/b.txt")).is_ok());
        assert!(yazma_yolu_dogrula(&kok.join("../disari.txt")).is_err());
        #[cfg(unix)]
        assert!(yazma_yolu_dogrula(Path::new("/etc/turk_test")).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn yol_siniri_sembolik_baglantiyi_cozer() {
        let kok = test_ortami();
        let bag = kok.join("kacis_bag");
        let _ = std::fs::remove_file(&bag);
        std::os::unix::fs::symlink("/tmp", &bag).unwrap();
        assert!(yazma_yolu_dogrula(&bag.join("x.txt")).is_err());
        let _ = std::fs::remove_file(&bag);
    }

    #[test]
    fn zaman_asimi_sureci_sonlandirir() {
        #[cfg(unix)]
        let mut k = {
            let mut k = Command::new("sh");
            k.args(["-c", "sleep 5"]);
            k
        };
        #[cfg(windows)]
        let mut k = {
            let mut k = Command::new("cmd");
            k.args(["/C", "ping -n 6 127.0.0.1 >NUL"]);
            k
        };
        let t = Instant::now();
        let sonuc = zaman_asimli_calistir(&mut k, Duration::from_millis(300));
        assert!(sonuc.unwrap_err().contains("Zaman aşımı"));
        assert!(t.elapsed() < Duration::from_secs(4));
    }

    #[cfg(unix)]
    #[test]
    fn zaman_asimi_alt_surecleri_de_sonlandirir() {
        // Ana kabuk hemen biter, arka plandaki alt süreç borular açıkken uzun süre çalışır.
        let mut k = Command::new("sh");
        k.args(["-c", "sleep 30 & echo basladi"]);
        let t = Instant::now();
        let sonuc = zaman_asimli_calistir(&mut k, Duration::from_millis(500));
        assert!(sonuc.unwrap_err().contains("Zaman aşımı"));
        assert!(t.elapsed() < Duration::from_secs(5));
    }

    #[test]
    fn zaman_asimli_cikti_doner() {
        #[cfg(unix)]
        let mut k = {
            let mut k = Command::new("sh");
            k.args(["-c", "echo selam"]);
            k
        };
        #[cfg(windows)]
        let mut k = {
            let mut k = Command::new("cmd");
            k.args(["/C", "echo selam"]);
            k
        };
        let cikti = zaman_asimli_calistir(&mut k, Duration::from_secs(10)).unwrap();
        assert!(String::from_utf8_lossy(&cikti.stdout).contains("selam"));
    }

    #[cfg(unix)]
    #[test]
    fn atomik_yaz_gecici_bagi_takip_etmez() {
        let kok = test_ortami();
        let hedef = kok.join("bag_hedef.rs");
        let dis = kok.join("dis_dosya.txt");
        std::fs::write(&dis, "dokunma").unwrap();
        // Saldırgan bütün olası geçici adları önceden bilemez; yine de var olan bir
        // geçici adın takip edilmediğini doğrulamak için create_new davranışını sınarız.
        let bag = kok.join("var_olan_bag");
        let _ = std::fs::remove_file(&bag);
        std::os::unix::fs::symlink(&dis, &bag).unwrap();
        let acilis = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&bag);
        assert!(acilis.is_err());
        atomik_yaz(&hedef, b"yeni").unwrap();
        assert_eq!(std::fs::read_to_string(&hedef).unwrap(), "yeni");
        assert_eq!(std::fs::read_to_string(&dis).unwrap(), "dokunma");
        let _ = std::fs::remove_file(&bag);
    }

    #[test]
    fn denetim_kaydi_yazilamazsa_hata_doner() {
        let kok = test_ortami();
        // Denetim dosyasının yerinde bir dizin var: kayıt açılamaz.
        let dizin = kok.join("denetim_dizin_engel");
        std::fs::create_dir_all(&dizin).unwrap();
        let satir = Satir {
            olay: "calistiriliyor",
            arac: "birim",
            ayrinti: "x",
            kaynak: KayitKaynagi::Sistem,
            onay_id: None,
            istemci: None,
        };
        let sonuc = denetim_dosyasina_yaz(&dizin, &satir);
        assert!(sonuc.unwrap_err().contains("denetim kaydı yazılamadı"));
        let dosya = kok.join("denetim_zorunlu.jsonl");
        denetim_dosyasina_yaz(&dosya, &satir).unwrap();
        assert!(std::fs::read_to_string(&dosya)
            .unwrap()
            .contains("\"olay\":\"calistiriliyor\""));
    }

    #[test]
    fn yedek_ve_denetim_kaydi() {
        let kok = test_ortami();
        let dosya = kok.join("yedeklenecek.txt");
        std::fs::write(&dosya, "eski").unwrap();
        let yedek = yedek_al(&dosya).unwrap().unwrap();
        assert_eq!(std::fs::read_to_string(&yedek).unwrap(), "eski");
        denetim_kaydet("test", "birim", "ayrinti");
        let kayit = std::fs::read_to_string(ayar().denetim_dosyasi).unwrap();
        assert!(kayit.lines().any(|l| l.contains("\"olay\":\"test\"")));
    }

    /// Kaydın satırlarını JSON olarak okur; `olay` ve `ayrinti` ile eşleşen ilk satır.
    fn kayit_satiri(olay: &str, ayrinti: &str) -> serde_json::Value {
        std::fs::read_to_string(ayar().denetim_dosyasi)
            .unwrap()
            .lines()
            .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
            .find(|v| v["olay"] == olay && v["ayrinti"] == ayrinti)
            .unwrap_or_else(|| panic!("kayıt yok: {olay} / {ayrinti}"))
    }

    /// Kütüphanenin olayları `kaynak: "sistem"` taşır; `onay_id` ve `istemci` alanları
    /// satırda bulunur (henüz boş).
    #[test]
    fn denetim_satiri_kaynak_alanlarini_tasir() {
        test_ortami();
        denetim_kaydet("engellendi", "birim", "kaynak_alani_sistem");
        let v = kayit_satiri("engellendi", "kaynak_alani_sistem");
        assert_eq!(v["kaynak"], "sistem");
        assert!(
            v.get("onay_id").is_some_and(serde_json::Value::is_null),
            "{v}"
        );
        assert!(
            v.get("istemci").is_some_and(serde_json::Value::is_null),
            "{v}"
        );
    }

    /// İstemci, çekirdek olay adını yazsa bile kaynağı «istemci» olarak görünür.
    #[test]
    fn istemci_kaydi_cekirdek_olayi_taklit_edemez() {
        test_ortami();
        istemci_olayi_kaydet("onaylandi", "vekil", "istemci_taklit_denemesi");
        let v = kayit_satiri("onaylandi", "istemci_taklit_denemesi");
        assert_eq!(v["kaynak"], "istemci", "{v}");
    }
}
