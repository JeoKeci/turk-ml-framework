//! Proaktif sistem koruyucusu — TÜRK Vekil arka plan dinleyicisi ve OS süreç yönetimi.

use super::guvenlik;
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use sysinfo::{Disks, ProcessRefreshKind, System};
use tokio::sync::mpsc;
use tokio::time::{self, Duration};

const KONTROL_ARALIGI: Duration = Duration::from_secs(5);
const CPU_ESIK: f32 = 90.0;
const RAM_ESIK: f32 = 90.0;
const DISK_ESIK: f32 = 95.0;
const SUREC_CPU_ESIK: f32 = 25.0;
const SUREC_RAM_YUZDE_ESIK: f32 = 5.0;
const MAX_SONLANDIRMA: usize = 3;

/// Yük eşiği ilk kez aşıldığında tek uyarı — mükerrer mesajı engeller.
static YUK_UYARISI_AKTIF: AtomicBool = AtomicBool::new(false);

/// Otonom mod — onay beklemeden süreç optimizasyonu.
static OTONOM_MOD_AKTIF: AtomicBool = AtomicBool::new(false);

/// GUI → Vekil komut kanalı
#[derive(Debug, Clone)]
pub enum VekilKomut {
    OtonomMod(bool),
    /// Kullanıcının onayladığı süreçleri (PID, ad) sonlandır. Yalnızca bu listedekiler
    /// ve hâlâ aynı adla çalışanlar sonlandırılır.
    OptimizasyonOnayla(Vec<(u32, String)>),
}

/// Vekil → GUI olay kanalı
#[derive(Debug, Clone)]
pub enum VekilOlay {
    /// CPU/RAM/disk eşiği ilk kez aşıldı
    KritikYuk {
        cpu: f32,
        ram: f32,
        disk: f32,
        /// Onaylanırsa sonlandırılacak süreçler (PID, ad)
        adaylar: Vec<(u32, String)>,
    },
    /// Metrikler normale döndü — flag sıfırlandı
    YukNormaleDondu,
    /// OS seviyesi süreç optimizasyonu tamamlandı
    OptimizasyonTamamlandi { sonlandirilan: Vec<String> },
}

/// Arka planda sistem metriklerini izleyen TÜRK vekili.
pub struct SistemVekili;

impl SistemVekili {
    /// Tokio döngüsünü ayrı thread'de başlatır; GUI donmaz.
    /// Dönüş: (komut gönderici, olay alıcı)
    pub fn baslat() -> (mpsc::Sender<VekilKomut>, mpsc::Receiver<VekilOlay>) {
        let (tx_olay, rx_olay) = mpsc::channel(16);
        let (tx_komut, rx_komut) = mpsc::channel(16);

        std::thread::Builder::new()
            .name("turk-vekil".into())
            .spawn(move || {
                let rt = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .expect("vekil tokio runtime");
                rt.block_on(vekil_dongusu(tx_olay, rx_komut));
            })
            .expect("vekil thread");

        (tx_komut, rx_olay)
    }

    pub fn otonom_mod_ayarla(aktif: bool) {
        OTONOM_MOD_AKTIF.store(aktif, Ordering::SeqCst);
    }

    pub fn otonom_mod_aktif() -> bool {
        OTONOM_MOD_AKTIF.load(Ordering::SeqCst)
    }
}

async fn vekil_dongusu(tx: mpsc::Sender<VekilOlay>, mut rx_komut: mpsc::Receiver<VekilKomut>) {
    let mut sys = System::new_all();

    loop {
        tokio::select! {
            _ = time::sleep(KONTROL_ARALIGI) => {
                sys.refresh_cpu();
                sys.refresh_memory();

                let cpu = cpu_ortalama(&sys);
                let ram = ram_yuzde(&sys);
                let disk = ana_disk_yuzde();
                let (kritik, surec_onerilir) = yuk_karari(cpu, ram, disk);

                if kritik {
                    if !YUK_UYARISI_AKTIF.swap(true, Ordering::SeqCst) {
                        if surec_onerilir && OTONOM_MOD_AKTIF.load(Ordering::SeqCst) {
                            optimizasyon_calistir(&tx, None).await;
                        } else if tx
                            .send(VekilOlay::KritikYuk {
                                cpu,
                                ram,
                                disk,
                                adaylar: surec_onerilir.then(surec_adaylari).unwrap_or_default(),
                            })
                            .await
                            .is_err()
                        {
                            break;
                        }
                    }
                } else if YUK_UYARISI_AKTIF.swap(false, Ordering::SeqCst)
                    && tx.send(VekilOlay::YukNormaleDondu).await.is_err()
                {
                    break;
                }
            }
            Some(komut) = rx_komut.recv() => {
                match komut {
                    VekilKomut::OtonomMod(aktif) => {
                        OTONOM_MOD_AKTIF.store(aktif, Ordering::SeqCst);
                        guvenlik::denetim_kaydet(
                            if aktif { "otonom_acildi" } else { "otonom_kapatildi" },
                            "vekil",
                            "",
                        );
                    }
                    VekilKomut::OptimizasyonOnayla(secili) => {
                        optimizasyon_calistir(&tx, Some(secili)).await;
                    }
                }
            }
        }
    }
}

/// (yük kritik mi, süreç sonlandırma önerilir mi). Sonlandırma yalnız CPU ya da RAM
/// eşiği aşıldığında önerilir: dolu disk, süreç kapatılarak boşalmaz.
fn yuk_karari(cpu: f32, ram: f32, disk: f32) -> (bool, bool) {
    let surec_yuku = cpu >= CPU_ESIK || ram >= RAM_ESIK;
    (surec_yuku || disk >= DISK_ESIK, surec_yuku)
}

async fn optimizasyon_calistir(tx: &mpsc::Sender<VekilOlay>, secili: Option<Vec<(u32, String)>>) {
    let sonlandirilan = match std::thread::Builder::new()
        .name("turk-os-kontrol".into())
        .spawn(move || {
            // Buraya iki yoldan gelinir: kullanıcının onay penceresinde seçtiği süreçler
            // (`VekilKomut::OptimizasyonOnayla`) ya da kullanıcının onay penceresiyle açtığı
            // otonom mod (`VekilKomut::OtonomMod(true)`). İkisi de GUI'deki açık onaydır.
            let onay = guvenlik::Onay::kullanici_onayladi();
            match secili {
                Some(liste) => secili_surecleri_sonlandir(&liste, &onay),
                None => os_seviyesi_kontrol(&onay),
            }
        }) {
        Ok(handle) => handle
            .join()
            .ok()
            .and_then(|r| r.map_err(|e| log::warn!("Vekil: {e}")).ok())
            .unwrap_or_default(),
        Err(_) => Vec::new(),
    };
    let _ = tx
        .send(VekilOlay::OptimizasyonTamamlandi { sonlandirilan })
        .await;
}

/// Windows/Linux süreç listesini tarayıp aşırı kaynak tüketenleri sonlandırır.
///
/// Onaysız çağrılmaz: zincirde plan onayından sonra, Vekil'de ise yalnızca kullanıcının
/// onay penceresiyle açtığı otonom modda çalışır. Her sonlandırma denetim kaydına yazılır.
pub(crate) fn os_seviyesi_kontrol(onay: &guvenlik::Onay) -> Result<Vec<String>, String> {
    let adaylar = surec_adaylari();
    secili_surecleri_sonlandir(&adaylar, onay)
}

/// Onaylanan süreçleri sonlandırır; PID artık başka bir sürece aitse dokunmaz.
///
/// Başlamadan önce denetim kaydına yazar; kayıt yazılamazsa hiçbir süreci sonlandırmaz.
pub(crate) fn secili_surecleri_sonlandir(
    secili: &[(u32, String)],
    _onay: &guvenlik::Onay,
) -> Result<Vec<String>, String> {
    if secili.is_empty() {
        return Ok(Vec::new());
    }
    guvenlik::denetim_kaydet_zorunlu(
        "sonlandirma_basliyor",
        "vekil",
        &secili
            .iter()
            .take(MAX_SONLANDIRMA)
            .map(|(pid, ad)| format!("{ad} (PID {pid})"))
            .collect::<Vec<_>>()
            .join(", "),
    )
    .map_err(|e| format!("Güvenlik: {e}. Hiçbir süreç sonlandırılmadı."))?;
    let mut sys = System::new_all();
    sys.refresh_processes();
    let mut sonlandirilan = Vec::new();
    for (pid, ad) in secili.iter().take(MAX_SONLANDIRMA) {
        let hala_ayni = sys
            .process(sysinfo::Pid::from_u32(*pid))
            .is_some_and(|p| p.name() == ad.as_str());
        if !hala_ayni || surec_korumali(ad) {
            guvenlik::denetim_kaydet("atlandi", "vekil", &format!("{ad} (PID {pid})"));
            continue;
        }
        match surec_sonlandir(*pid) {
            Ok(()) => {
                guvenlik::denetim_kaydet(
                    "surec_sonlandirildi",
                    "vekil",
                    &format!("{ad} (PID {pid})"),
                );
                sonlandirilan.push(format!("{ad} (PID {pid})"));
            }
            Err(e) => {
                guvenlik::denetim_kaydet("hata", "vekil", &format!("{ad} (PID {pid}): {e}"));
            }
        }
    }
    Ok(sonlandirilan)
}

/// Yükü en yüksek, korumalı olmayan en fazla `MAX_SONLANDIRMA` süreç (PID, ad).
pub fn surec_adaylari() -> Vec<(u32, String)> {
    let mut sys = System::new_all();
    sys.refresh_all();
    sys.refresh_processes_specifics(ProcessRefreshKind::new().with_cpu().with_memory());

    let toplam_ram = sys.total_memory().max(1);
    let mut adaylar: Vec<(u32, String, f32, f32)> = Vec::new();

    for (pid, proc) in sys.processes() {
        let ad = proc.name().to_string();
        if surec_korumali(&ad) {
            continue;
        }
        let cpu = proc.cpu_usage();
        let ram_yuzde = (proc.memory() as f64 / toplam_ram as f64) * 100.0;
        if cpu >= SUREC_CPU_ESIK || ram_yuzde >= SUREC_RAM_YUZDE_ESIK as f64 {
            adaylar.push((pid.as_u32(), ad, cpu, ram_yuzde as f32));
        }
    }

    adaylar.sort_by(|a, b| {
        (b.2 + b.3)
            .partial_cmp(&(a.2 + a.3))
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    adaylar
        .into_iter()
        .take(MAX_SONLANDIRMA)
        .map(|(pid, ad, _, _)| (pid, ad))
        .collect()
}

fn surec_korumali(ad: &str) -> bool {
    let k = ad.to_lowercase();
    const KORUMALI: &[&str] = &[
        "system",
        "idle",
        "registry",
        "csrss",
        "wininit",
        "services",
        "lsass",
        "smss",
        "dwm",
        "explorer",
        "turk_sistem",
        "turk",
        "cargo",
        "rustc",
        "rust-analyzer",
        "msmpeng",
        "winlogon",
        "fontdrvhost",
        "sihost",
        "taskhostw",
        "conhost",
    ];
    KORUMALI.iter().any(|p| k.contains(p))
}

#[cfg(windows)]
fn surec_sonlandir(pid: u32) -> Result<(), String> {
    let out = Command::new("taskkill")
        .args(["/F", "/PID", &pid.to_string()])
        .output()
        .map_err(|e| format!("taskkill başlatılamadı: {e}"))?;
    if out.status.success() {
        Ok(())
    } else {
        Err(format!(
            "taskkill başarısız: {}",
            String::from_utf8_lossy(&out.stderr)
        ))
    }
}

#[cfg(not(windows))]
fn surec_sonlandir(pid: u32) -> Result<(), String> {
    let out = Command::new("kill")
        .args(["-9", &pid.to_string()])
        .output()
        .map_err(|e| format!("kill başlatılamadı: {e}"))?;
    if out.status.success() {
        Ok(())
    } else {
        Err(format!(
            "kill başarısız: {}",
            String::from_utf8_lossy(&out.stderr)
        ))
    }
}

fn cpu_ortalama(sys: &System) -> f32 {
    let cpus = sys.cpus();
    if cpus.is_empty() {
        sys.global_cpu_info().cpu_usage()
    } else {
        cpus.iter().map(|c| c.cpu_usage()).sum::<f32>() / cpus.len() as f32
    }
    .clamp(0.0, 100.0)
}

fn ram_yuzde(sys: &System) -> f32 {
    let toplam = sys.total_memory();
    if toplam == 0 {
        return 0.0;
    }
    (sys.used_memory() as f32 / toplam as f32) * 100.0
}

fn ana_disk_yuzde() -> f32 {
    Disks::new_with_refreshed_list()
        .iter()
        .find(|d| {
            #[cfg(windows)]
            {
                d.mount_point().to_str() == Some("C:\\")
            }
            #[cfg(not(windows))]
            {
                d.mount_point().to_str() == Some("/")
            }
        })
        .map(|d| {
            let total = d.total_space();
            if total > 0 {
                ((total - d.available_space()) as f32 / total as f32) * 100.0
            } else {
                0.0
            }
        })
        .unwrap_or(0.0)
}

/// Sohbetteki bir mesajın Vekil için anlamı.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VekilMetinKarari {
    /// «vekil otonom aç» — onay penceresi açılmalı
    OtonomAc,
    /// «vekil otonom kapat»
    OtonomKapat,
    /// «vekil otonom …» ama açma/kapatma anlaşılmadı
    OtonomAnlasilmadi,
    /// Bekleyen sonlandırmaya açık «evet»
    SonlandirmaOnayi,
    /// Vekil ile ilgisi yok
    Yok,
}

/// Mesajı kelime düzeyinde yorumlar. Alt dize eşleşmesi kullanılmaz: «açma», «aç» değildir;
/// «onaylamıyorum» ya da «hayır» içeren mesaj onay sayılmaz.
pub fn vekil_metin_karari(metin: &str) -> VekilMetinKarari {
    let k = guvenlik::kucuk_harf(metin);
    let kelimeler: Vec<&str> = k
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .collect();
    let var = |liste: &[&str]| kelimeler.iter().any(|w| liste.contains(w));

    if var(&["vekil"]) && var(&["otonom"]) {
        return if var(&["kapat", "kapa", "kapalı", "kapali", "durdur"]) {
            VekilMetinKarari::OtonomKapat
        } else if var(&[
            "aç",
            "ac",
            "açık",
            "acik",
            "etkinleştir",
            "etkinlestir",
            "başlat",
            "baslat",
        ]) {
            VekilMetinKarari::OtonomAc
        } else {
            VekilMetinKarari::OtonomAnlasilmadi
        };
    }

    const OLUMLU: &[&str] = &[
        "evet",
        "onaylıyorum",
        "onayliyorum",
        "onayla",
        "sonlandır",
        "sonlandir",
    ];
    const DOLGU: &[&str] = &["lütfen", "lutfen", "tamam"];
    // Yalnız onay kelimelerinden oluşan mesaj onaydır («evet», «Evet, sonlandır»). Başka bir
    // soruya verilen «evet, notu kaydet» ya da olumsuz kelime içeren mesaj süreç sonlandırmaz.
    let yalniz_onay = kelimeler
        .iter()
        .all(|w| OLUMLU.contains(w) || DOLGU.contains(w));
    if var(OLUMLU) && yalniz_onay {
        VekilMetinKarari::SonlandirmaOnayi
    } else {
        VekilMetinKarari::Yok
    }
}

/// Sohbet paneline düşecek sabit TÜRK vekil uyarı metni.
pub const TURK_VEKIL_UYARI_MESAJ: &str = "\
[TÜRK Uyarısı]: sistemde yüksek yük tespit ettim. \
Yükü en yüksek süreçleri Vekil panelinde listeledim; sonlandırmamı istersen «Sonlandır»a bas \
ya da yalnız «evet» yaz. 🚨";

/// Yük yüksek ama sonlandırılacak süreç önerilmiyor (ör. yalnız disk dolu).
pub const TURK_VEKIL_ADAYSIZ_MESAJ: &str = "\
[TÜRK Uyarısı]: sistemde yüksek yük tespit ettim, ama sonlandırmayı önereceğim bir süreç yok. \
Disk doluysa süreç kapatmak yer açmaz; dosya temizliği gerekir. 🚨";

/// Süreç optimizasyonu tamamlandığında panel logu.
pub const TURK_VEKIL_OPTIMIZE_MESAJ: &str = "\
🚨 [TÜRK Vekil]: Kritik sistem yükü nedeniyle arka plan süreçleri otonom olarak optimize edildi, hazır!";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vekil_metni_kelime_duzeyinde() {
        use VekilMetinKarari::*;
        assert_eq!(vekil_metin_karari("vekil otonom aç"), OtonomAc);
        assert_eq!(vekil_metin_karari("Vekil otonom modu AÇ"), OtonomAc);
        assert_eq!(vekil_metin_karari("vekil otonom açma"), OtonomAnlasilmadi);
        assert_eq!(vekil_metin_karari("vekil otonom kapat"), OtonomKapat);
        assert_eq!(vekil_metin_karari("vekil otonom açma, kapat"), OtonomKapat);
        assert_eq!(vekil_metin_karari("evet"), SonlandirmaOnayi);
        assert_eq!(vekil_metin_karari("Evet, sonlandır"), SonlandirmaOnayi);
        assert_eq!(vekil_metin_karari("onaylamıyorum"), Yok);
        assert_eq!(vekil_metin_karari("hayır, onay yok"), Yok);
        assert_eq!(vekil_metin_karari("optimize edilmiş model"), Yok);
        assert_eq!(vekil_metin_karari("hadi"), Yok);
        assert_eq!(vekil_metin_karari("evet lütfen"), SonlandirmaOnayi);
        assert_eq!(vekil_metin_karari("evet, notu kaydet"), Yok);
        assert_eq!(vekil_metin_karari("Evet, dosyayı oluştur ve derle"), Yok);
        assert_eq!(vekil_metin_karari("evet dur"), Yok);
    }

    #[test]
    fn dolu_disk_surec_sonlandirma_onermez() {
        assert_eq!(yuk_karari(10.0, 20.0, 97.0), (true, false));
        assert_eq!(yuk_karari(95.0, 20.0, 50.0), (true, true));
        assert_eq!(yuk_karari(10.0, 92.0, 97.0), (true, true));
        assert_eq!(yuk_karari(10.0, 20.0, 50.0), (false, false));
    }

    #[test]
    fn test_surec_korumali() {
        assert!(surec_korumali("turk_sistem.exe"));
        assert!(surec_korumali("csrss.exe"));
        assert!(!surec_korumali("chrome.exe"));
    }
}
