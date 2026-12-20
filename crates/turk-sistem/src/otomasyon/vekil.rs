//! Proaktif sistem koruyucusu — TÜRK Vekil arka plan dinleyicisi ve OS süreç yönetimi.

use super::guvenlik::{self, KayitKaynagi, Onay};
use super::onay::{OnayIstegi, OnaylanmisIstek, OtonomYetki, Yurutme};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use sysinfo::{Disks, Pid, Process, ProcessRefreshKind, System};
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

/// Otonom yetki açık mı (yalnız okuma için ayna; yetkinin kendisi Vekil döngüsündedir).
static OTONOM_MOD_AKTIF: AtomicBool = AtomicBool::new(false);

/// Sonlandırma adayı bir sürecin kimliği: PID, ad ve başlangıç zamanı.
///
/// PID tek başına yetmez: süreç kapanıp aynı PID başka bir sürece verilmiş olabilir.
/// Sonlandırmadan hemen önce üçü birden yeniden okunur; biri tutmazsa süreç atlanır.
/// Kimlik yalnız sistemden okunarak kurulur (crate dışında elle oluşturulamaz).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SurecKimligi {
    pid: u32,
    ad: String,
    /// Sürecin başlangıç zamanı (Unix saniyesi); 0 = okunamadı.
    baslangic: u64,
}

impl SurecKimligi {
    fn sistemden(pid: Pid, surec: &Process) -> Self {
        Self {
            pid: pid.as_u32(),
            ad: surec.name().to_string(),
            baslangic: surec.start_time(),
        }
    }

    pub fn pid(&self) -> u32 {
        self.pid
    }

    pub fn ad(&self) -> &str {
        &self.ad
    }

    /// Başlangıç zamanı (Unix saniyesi); 0 = okunamadı.
    pub fn baslangic(&self) -> u64 {
        self.baslangic
    }
}

#[cfg(test)]
impl SurecKimligi {
    /// Testler için: elle kurulmuş kimlik.
    pub(crate) fn test_icin(pid: u32, ad: &str, baslangic: u64) -> Self {
        Self {
            pid,
            ad: ad.into(),
            baslangic,
        }
    }

    /// Testler için: çalışan bir sürecin kimliğini sistemden okur.
    pub(crate) fn calisan(pid: u32) -> Option<Self> {
        let mut sys = System::new_all();
        sys.refresh_processes();
        let pid = Pid::from_u32(pid);
        sys.process(pid).map(|p| Self::sistemden(pid, p))
    }
}

impl std::fmt::Display for SurecKimligi {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} (PID {})", self.ad, self.pid)
    }
}

/// Bir sürecin sonlandırılmadan atlanma nedeni (denetim kaydına yazılır).
fn atlama_nedeni(sys: &System, kimlik: &SurecKimligi) -> Option<&'static str> {
    if surec_korumali(&kimlik.ad) {
        return Some("korumali");
    }
    if kimlik.baslangic == 0 {
        return Some("baslangic_okunamadi");
    }
    let Some(surec) = sys.process(Pid::from_u32(kimlik.pid)) else {
        return Some("surec_yok");
    };
    if SurecKimligi::sistemden(Pid::from_u32(kimlik.pid), surec) != *kimlik {
        return Some("kimlik_uyusmadi");
    }
    None
}

/// İstemci → Vekil komut kanalı. Mesaj yetkiyi değil, insanca onaylanmış isteği taşır
/// (ADR-0012); `OnaylanmisIstek` crate dışında kurulamaz.
#[derive(Debug)]
pub enum VekilKomut {
    /// Onaylanmış istek: süreç listesi (yalnız listedekiler ve kimliği — PID + ad + başlangıç
    /// zamanı — hâlâ tutanlar sonlandırılır) ya da otonom yetki.
    Yurut(OnaylanmisIstek),
    /// Otonom yetkiyi bırakır. Yetkiyi azaltmak onay gerektirmez.
    OtonomKapat,
}

/// Vekil → istemci olay kanalı
#[derive(Debug)]
pub enum VekilOlay {
    /// CPU/RAM/disk eşiği ilk kez aşıldı
    KritikYuk {
        cpu: f32,
        ram: f32,
        disk: f32,
        /// Sonlandırılması önerilen süreçlerin onay isteği; önerilecek süreç yoksa `None`.
        istek: Option<OnayIstegi>,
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

    pub fn otonom_mod_aktif() -> bool {
        OTONOM_MOD_AKTIF.load(Ordering::SeqCst)
    }

    /// Otonom yetki isteği. İstemci bunu gösterir; kullanıcı onaylarsa onaylanmış isteği
    /// `VekilKomut::Yurut` ile gönderir. İstek kurmak hiçbir yetki vermez.
    pub fn otonom_yetki_iste() -> OnayIstegi {
        OnayIstegi::otonom_yetki()
    }
}

/// Vekil döngüsünün onay durumu: insanca onaylanmış otonom yetki (varsa).
#[derive(Debug, Default)]
struct VekilDurumu {
    otonom: Option<OtonomYetki>,
}

impl VekilDurumu {
    /// Komutu uygular; süreç sonlandırılacaksa liste ve ona bağlı `Onay` döner.
    fn komut_uygula(&mut self, komut: VekilKomut) -> Option<(Vec<SurecKimligi>, Onay)> {
        match komut {
            VekilKomut::Yurut(istek) => match istek.yurutmeye_al() {
                Yurutme::SurecListesi(liste, onay) => Some((liste, onay)),
                Yurutme::OtonomYetki(yetki) => {
                    guvenlik::denetim_kaydet_onayli(
                        "otonom_acildi",
                        "vekil",
                        "",
                        &yetki.eylem_onayi(),
                    );
                    self.otonom = Some(yetki);
                    OTONOM_MOD_AKTIF.store(true, Ordering::SeqCst);
                    None
                }
                Yurutme::Asistan(islem, _) => {
                    guvenlik::denetim_kaydet(
                        "engellendi",
                        "vekil",
                        &format!("asistan isteği Vekil'de yürütülmez: {}", islem.etiket()),
                    );
                    None
                }
            },
            VekilKomut::OtonomKapat => {
                if let Some(yetki) = self.otonom.take() {
                    guvenlik::denetim_kaydet_baglamli(
                        "otonom_kapatildi",
                        "vekil",
                        "",
                        KayitKaynagi::Istemci,
                        Some(yetki.kimlik()),
                        None,
                    );
                }
                OTONOM_MOD_AKTIF.store(false, Ordering::SeqCst);
                None
            }
        }
    }

    /// Otonom yetki açıksa tek bir otonom eylemin belirteci.
    fn otonom_onayi(&self) -> Option<Onay> {
        self.otonom.as_ref().map(OtonomYetki::eylem_onayi)
    }
}

async fn vekil_dongusu(tx: mpsc::Sender<VekilOlay>, mut rx_komut: mpsc::Receiver<VekilKomut>) {
    let mut sys = System::new_all();
    let mut durum = VekilDurumu::default();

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
                        match durum.otonom_onayi().filter(|_| surec_onerilir) {
                            Some(onay) => optimizasyon_calistir(&tx, None, onay).await,
                            None => {
                                let adaylar = surec_onerilir.then(surec_adaylari).unwrap_or_default();
                                let istek = (!adaylar.is_empty())
                                    .then(|| OnayIstegi::surec_listesi(adaylar));
                                if tx
                                    .send(VekilOlay::KritikYuk { cpu, ram, disk, istek })
                                    .await
                                    .is_err()
                                {
                                    break;
                                }
                            }
                        }
                    }
                } else if YUK_UYARISI_AKTIF.swap(false, Ordering::SeqCst)
                    && tx.send(VekilOlay::YukNormaleDondu).await.is_err()
                {
                    break;
                }
            }
            Some(komut) = rx_komut.recv() => {
                if let Some((liste, onay)) = durum.komut_uygula(komut) {
                    optimizasyon_calistir(&tx, Some(liste), onay).await;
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

/// `secili` onaylanmış süreç listesidir; `None` ise otonom yetkiyle adaylar o an seçilir.
/// `onay` ya o listenin onayına ya da otonom yetkiye bağlıdır.
async fn optimizasyon_calistir(
    tx: &mpsc::Sender<VekilOlay>,
    secili: Option<Vec<SurecKimligi>>,
    onay: Onay,
) {
    let sonlandirilan = match std::thread::Builder::new()
        .name("turk-os-kontrol".into())
        .spawn(move || match secili {
            Some(liste) => secili_surecleri_sonlandir(&liste, &onay),
            None => os_seviyesi_kontrol(&onay),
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
/// Onaysız çağrılmaz: yalnız insanca onaylanmış otonom yetkiyle çalışır. Her sonlandırma
/// yetkinin kimliğiyle (`kaynak: "otonom"`) denetim kaydına yazılır.
pub(crate) fn os_seviyesi_kontrol(onay: &guvenlik::Onay) -> Result<Vec<String>, String> {
    let adaylar = surec_adaylari();
    secili_surecleri_sonlandir(&adaylar, onay)
}

/// Onaylanan süreçleri sonlandırır. Sonlandırmadan hemen önce her sürecin kimliğini
/// (PID + ad + başlangıç zamanı) yeniden okur; tutmayan, korumalı ya da başlangıç zamanı
/// okunamayan süreç atlanır ve nedeniyle denetim kaydına yazılır.
///
/// Başlamadan önce denetim kaydına yazar; kayıt yazılamazsa hiçbir süreci sonlandırmaz.
pub(crate) fn secili_surecleri_sonlandir(
    secili: &[SurecKimligi],
    onay: &guvenlik::Onay,
) -> Result<Vec<String>, String> {
    if secili.is_empty() {
        return Ok(Vec::new());
    }
    guvenlik::denetim_kaydet_onayli_zorunlu(
        "sonlandirma_basliyor",
        "vekil",
        &secili
            .iter()
            .take(MAX_SONLANDIRMA)
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(", "),
        onay,
    )
    .map_err(|e| format!("Güvenlik: {e}. Hiçbir süreç sonlandırılmadı."))?;
    let mut sys = System::new_all();
    sys.refresh_processes();
    let mut sonlandirilan = Vec::new();
    for kimlik in secili.iter().take(MAX_SONLANDIRMA) {
        if let Some(neden) = atlama_nedeni(&sys, kimlik) {
            guvenlik::denetim_kaydet_onayli(
                "atlandi",
                "vekil",
                &format!("{kimlik}: {neden}"),
                onay,
            );
            continue;
        }
        match surec_sonlandir(kimlik.pid) {
            Ok(()) => {
                guvenlik::denetim_kaydet_onayli(
                    "surec_sonlandirildi",
                    "vekil",
                    &kimlik.to_string(),
                    onay,
                );
                sonlandirilan.push(kimlik.to_string());
            }
            Err(e) => {
                guvenlik::denetim_kaydet_onayli("hata", "vekil", &format!("{kimlik}: {e}"), onay);
            }
        }
    }
    Ok(sonlandirilan)
}

/// Sonlandırma isteğinin tek satırlık özeti: süreçlerin adları ve PID'leri.
pub(crate) fn sonlandirma_ozeti(adaylar: &[SurecKimligi]) -> String {
    if adaylar.is_empty() {
        "Vekil: sonlandırılacak süreç bulunamadı (bu adım hiçbir süreci sonlandırmaz)".to_string()
    } else {
        format!(
            "Vekil: şu süreçler sonlandırılacak — {}",
            adaylar
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        )
    }
}

/// Yükü en yüksek, korumalı olmayan en fazla `MAX_SONLANDIRMA` süreç.
pub fn surec_adaylari() -> Vec<SurecKimligi> {
    let mut sys = System::new_all();
    sys.refresh_all();
    sys.refresh_processes_specifics(ProcessRefreshKind::new().with_cpu().with_memory());

    let toplam_ram = sys.total_memory().max(1);
    let mut adaylar: Vec<(SurecKimligi, f32)> = Vec::new();

    for (pid, proc) in sys.processes() {
        if surec_korumali(proc.name()) {
            continue;
        }
        let cpu = proc.cpu_usage();
        let ram_yuzde = (proc.memory() as f64 / toplam_ram as f64) * 100.0;
        if cpu >= SUREC_CPU_ESIK || ram_yuzde >= SUREC_RAM_YUZDE_ESIK as f64 {
            adaylar.push((SurecKimligi::sistemden(*pid, proc), cpu + ram_yuzde as f32));
        }
    }

    adaylar.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    adaylar
        .into_iter()
        .take(MAX_SONLANDIRMA)
        .map(|(kimlik, _)| kimlik)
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

    // --- Süreç kimliği (S-02, K1): testler yalnız kendi başlattıkları alt süreci hedefler.

    /// 30 sn yaşayan, adı korumalı listeye takılmayan bir alt süreç.
    fn uzun_alt_surec() -> std::process::Child {
        #[cfg(windows)]
        let mut komut = {
            let mut k = Command::new("ping");
            k.args(["-n", "30", "127.0.0.1"]);
            k
        };
        #[cfg(not(windows))]
        let mut komut = {
            let mut k = Command::new("sleep");
            k.arg("30");
            k
        };
        komut
            .stdout(std::process::Stdio::null())
            .spawn()
            .expect("alt süreç başlatılamadı")
    }

    fn kimligi_oku(cocuk: &std::process::Child) -> SurecKimligi {
        let pid = Pid::from_u32(cocuk.id());
        let mut sys = System::new_all();
        sys.refresh_processes();
        let surec = sys.process(pid).expect("alt süreç listede yok");
        SurecKimligi::sistemden(pid, surec)
    }

    /// Alt süreç birkaç saniye içinde sonlandı mı?
    fn sonlandi_mi(cocuk: &mut std::process::Child) -> bool {
        for _ in 0..50 {
            if cocuk.try_wait().expect("try_wait").is_some() {
                return true;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        false
    }

    fn temizle(mut cocuk: std::process::Child) {
        let _ = cocuk.kill();
        let _ = cocuk.wait();
    }

    fn denetim_satiri_var(pid: u32, olay: &str, parca: &str) -> bool {
        let kayit = std::fs::read_to_string(guvenlik::ayar().denetim_dosyasi).unwrap_or_default();
        kayit.lines().any(|l| {
            l.contains(&format!("\"olay\":\"{olay}\""))
                && l.contains(&format!("PID {pid}"))
                && l.contains(parca)
        })
    }

    fn onayli_satir(olay: &str, onay_id: u64) -> Option<serde_json::Value> {
        std::fs::read_to_string(guvenlik::ayar().denetim_dosyasi)
            .unwrap_or_default()
            .lines()
            .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
            .find(|v| v["olay"] == olay && v["onay_id"] == onay_id)
    }

    /// ADR-0012: Vekil yalnız onaylanmış istekteki listeyi sonlandırır; adım kayıtları o
    /// isteğin kimliğini ve onay kanalını taşır.
    #[test]
    fn onaylanan_liste_istegin_kimligiyle_sonlandirilir() {
        guvenlik::test_ortami();
        let mut cocuk = uzun_alt_surec();
        let kimlik = kimligi_oku(&cocuk);
        let istek = OnayIstegi::surec_listesi(vec![kimlik.clone()]);
        assert_eq!(istek.surecler(), std::slice::from_ref(&kimlik));
        let onay_id = istek.kimlik().deger();
        let onaylanmis = istek
            .onayla(super::super::onay::OnayKaynagi::Sohbet, "test")
            .unwrap();

        let mut durum = VekilDurumu::default();
        let (liste, onay) = durum
            .komut_uygula(VekilKomut::Yurut(onaylanmis))
            .expect("süreç listesi yürütülmeli");
        assert_eq!(liste, vec![kimlik.clone()]);
        let sonuc = secili_surecleri_sonlandir(&liste, &onay).unwrap();
        assert_eq!(sonuc, vec![kimlik.to_string()]);
        assert!(sonlandi_mi(&mut cocuk), "süreç sonlandırılmadı: {kimlik}");
        let satir = onayli_satir("surec_sonlandirildi", onay_id).expect("sonlandırma kaydı");
        assert_eq!(satir["kaynak"], "sohbet");
        assert_eq!(satir["istemci"], "test");
        assert!(onayli_satir("onaylandi", onay_id).is_some());
    }

    /// U-9, U-10 (ADR-0012): otonom yetki yalnız onaylanmış istekle açılır; her otonom eylem
    /// yetkinin kimliğini `kaynak: "otonom"` ile taşır; kapatmak onay istemez. Tek testte:
    /// `OTONOM_MOD_AKTIF` aynası süreç genelidir.
    #[test]
    fn otonom_yetki_onayla_acilir_kimligini_tasir_ve_onaysiz_kapanir() {
        guvenlik::test_ortami();
        let mut durum = VekilDurumu::default();
        assert!(durum.otonom_onayi().is_none(), "yetki baştan kapalı");

        let istek = SistemVekili::otonom_yetki_iste();
        let yetki_id = istek.kimlik().deger();
        assert!(durum.otonom_onayi().is_none(), "istek kurmak yetki vermez");
        let onaylanmis = istek
            .onayla(super::super::onay::OnayKaynagi::Pencere, "test")
            .unwrap();
        assert!(durum.komut_uygula(VekilKomut::Yurut(onaylanmis)).is_none());
        assert!(SistemVekili::otonom_mod_aktif());
        let acildi = onayli_satir("otonom_acildi", yetki_id).expect("otonom_acildi kaydı");
        assert_eq!(acildi["kaynak"], "otonom");

        let mut cocuk = uzun_alt_surec();
        let kimlik = kimligi_oku(&cocuk);
        let onay = durum.otonom_onayi().expect("yetki açık");
        secili_surecleri_sonlandir(std::slice::from_ref(&kimlik), &onay).unwrap();
        assert!(sonlandi_mi(&mut cocuk), "süreç sonlandırılmadı: {kimlik}");
        let satir = std::fs::read_to_string(guvenlik::ayar().denetim_dosyasi)
            .unwrap()
            .lines()
            .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
            .find(|v| {
                v["olay"] == "surec_sonlandirildi"
                    && v["ayrinti"].as_str() == Some(kimlik.to_string().as_str())
            })
            .expect("otonom sonlandırma kaydı");
        assert_eq!(satir["kaynak"], "otonom");
        assert_eq!(satir["onay_id"], yetki_id);
        assert_eq!(satir["istemci"], "test");

        assert!(durum.komut_uygula(VekilKomut::OtonomKapat).is_none());
        assert!(durum.otonom_onayi().is_none());
        assert!(!SistemVekili::otonom_mod_aktif());
        assert!(onayli_satir("otonom_kapatildi", yetki_id).is_some());
    }

    /// Vekil asistan isteğini yürütmez: yanlış yürütücüye giden onay engellenir.
    #[test]
    fn asistan_istegi_vekilde_yurutulmez() {
        let kok = guvenlik::test_ortami();
        let yol = kok.join("vekil_asistan_istegi.txt");
        let istek = OnayIstegi::asistan(crate::asistan::BekleyenIslem::Arac {
            girdi: String::new(),
            arac: crate::otomasyon::araclar::AracKomut::DosyaYaz {
                yol: yol.display().to_string(),
                icerik: "x".into(),
            },
        });
        let onaylanmis = istek
            .onayla(super::super::onay::OnayKaynagi::Pencere, "test")
            .unwrap();
        let mut durum = VekilDurumu::default();
        assert!(durum.komut_uygula(VekilKomut::Yurut(onaylanmis)).is_none());
        assert!(durum.otonom_onayi().is_none());
        assert!(!yol.exists());
    }

    #[test]
    fn kimligi_tutan_surec_sonlandirilir() {
        guvenlik::test_ortami();
        let mut cocuk = uzun_alt_surec();
        let kimlik = kimligi_oku(&cocuk);
        assert_ne!(
            kimlik.baslangic(),
            0,
            "başlangıç zamanı okunamadı: {kimlik:?}"
        );
        let onay = guvenlik::Onay::kullanici_onayladi();
        let sonuc = secili_surecleri_sonlandir(std::slice::from_ref(&kimlik), &onay).unwrap();
        assert_eq!(sonuc, vec![kimlik.to_string()]);
        assert!(sonlandi_mi(&mut cocuk), "süreç sonlandırılmadı: {kimlik}");
        assert!(denetim_satiri_var(kimlik.pid(), "surec_sonlandirildi", ""));
    }

    #[test]
    fn baslangic_zamani_tutmazsa_surec_atlanir() {
        guvenlik::test_ortami();
        let mut cocuk = uzun_alt_surec();
        let gercek = kimligi_oku(&cocuk);
        // Aynı PID ve ad, başka bir başlangıç zamanı: PID başka bir sürece verilmiş gibi.
        let eski = SurecKimligi {
            baslangic: gercek.baslangic().saturating_sub(3600).max(1),
            ..gercek.clone()
        };
        let onay = guvenlik::Onay::kullanici_onayladi();
        let sonuc = secili_surecleri_sonlandir(std::slice::from_ref(&eski), &onay).unwrap();
        assert!(sonuc.is_empty(), "{sonuc:?}");
        assert!(
            !sonlandi_mi_hemen(&mut cocuk),
            "kimliği tutmayan süreç sonlandırıldı"
        );
        assert!(denetim_satiri_var(
            gercek.pid(),
            "atlandi",
            "kimlik_uyusmadi"
        ));
        temizle(cocuk);
    }

    #[test]
    fn ad_tutmazsa_surec_atlanir() {
        guvenlik::test_ortami();
        let mut cocuk = uzun_alt_surec();
        let gercek = kimligi_oku(&cocuk);
        let baska = SurecKimligi {
            ad: "baska_uygulama".into(),
            ..gercek.clone()
        };
        let onay = guvenlik::Onay::kullanici_onayladi();
        let sonuc = secili_surecleri_sonlandir(std::slice::from_ref(&baska), &onay).unwrap();
        assert!(sonuc.is_empty(), "{sonuc:?}");
        assert!(
            !sonlandi_mi_hemen(&mut cocuk),
            "adı tutmayan süreç sonlandırıldı"
        );
        assert!(denetim_satiri_var(
            gercek.pid(),
            "atlandi",
            "kimlik_uyusmadi"
        ));
        temizle(cocuk);
    }

    #[test]
    fn baslangic_okunamazsa_surec_atlanir() {
        guvenlik::test_ortami();
        let mut cocuk = uzun_alt_surec();
        let bilinmeyen = SurecKimligi {
            baslangic: 0,
            ..kimligi_oku(&cocuk)
        };
        let onay = guvenlik::Onay::kullanici_onayladi();
        let sonuc = secili_surecleri_sonlandir(std::slice::from_ref(&bilinmeyen), &onay).unwrap();
        assert!(sonuc.is_empty(), "{sonuc:?}");
        assert!(
            !sonlandi_mi_hemen(&mut cocuk),
            "başlangıcı bilinmeyen süreç sonlandırıldı"
        );
        assert!(denetim_satiri_var(
            bilinmeyen.pid(),
            "atlandi",
            "baslangic_okunamadi"
        ));
        temizle(cocuk);
    }

    #[test]
    fn olmus_surec_atlanir() {
        guvenlik::test_ortami();
        let mut cocuk = uzun_alt_surec();
        let kimlik = kimligi_oku(&cocuk);
        cocuk.kill().unwrap();
        cocuk.wait().unwrap();
        let onay = guvenlik::Onay::kullanici_onayladi();
        let sonuc = secili_surecleri_sonlandir(std::slice::from_ref(&kimlik), &onay).unwrap();
        assert!(sonuc.is_empty(), "{sonuc:?}");
        assert!(denetim_satiri_var(kimlik.pid(), "atlandi", "surec_yok"));
    }

    /// Kısa bekleme: süreç sonlandırılmadıysa 1 sn içinde hâlâ yaşıyor olmalı.
    fn sonlandi_mi_hemen(cocuk: &mut std::process::Child) -> bool {
        std::thread::sleep(Duration::from_millis(500));
        cocuk.try_wait().expect("try_wait").is_some()
    }
}
