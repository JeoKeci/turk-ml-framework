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
/// İşlemci darboğazında bir sürecin aday sayılması için tek çekirdeğin yüzdesi (bir çekirdeği
/// dolduran süreç = 100). Toplam kapasiteye göre bir eşik çok çekirdekli makinede yükü
/// paylaşan süreçlerin hiçbirini yakalamıyordu: 16 çekirdekte tek çekirdeği dolduran süreç
/// toplamın %6,25'i.
const SUREC_CPU_CEKIRDEK_ESIK: f32 = 50.0;
const SUREC_RAM_YUZDE_ESIK: f32 = 5.0;
/// Süreç CPU ölçümünün penceresi: sysinfo süreç CPU'sunu iki yenileme arasındaki farktan
/// hesaplar; ilk yenilemede değer 0'dır. Pencere kısa olursa boştaki bir sürecin anlık
/// sıçraması onu yüklü gösterebilir.
const CPU_OLCUM_ARALIGI: std::time::Duration = std::time::Duration::from_millis(1000);
const MAX_SONLANDIRMA: usize = 3;
/// Yük kritik sayılmadan önce eşiğin arka arkaya kaç ölçümde aşılması, normale dönmeden önce
/// de kaç ölçümde altında kalması gerekir (`KONTROL_ARALIGI` ile yaklaşık 15 sn). Kısa bir
/// sıçrama uyarı üretmez, tek bir düşük ölçüm de uyarıyı kapatmaz.
const KRITIK_ARDISIK_OLCUM: u32 = 3;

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
    let mut yuk_sayaci = YukSayaci::default();

    loop {
        tokio::select! {
            _ = time::sleep(KONTROL_ARALIGI) => {
                sys.refresh_cpu();
                sys.refresh_memory();
                sys.refresh_processes_specifics(ProcessRefreshKind::new().with_cpu());

                // TÜRK'ün kendi işi (onaylanan cargo check, açılış) kullanıcının uygulamalarını
                // kapatma önerisi doğurmasın: kendi süreç ağacımızın payı düşülür.
                let cpu = (cpu_ortalama(&sys) - kendi_alt_surecleri_cpu(&sys)).max(0.0);
                let ram = ram_yuzde(&sys);
                let disk = ana_disk_yuzde();
                let (asildi, surec_onerilir) = yuk_karari(cpu, ram, disk);
                let kritik = yuk_sayaci.gozle(asildi);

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

/// Kritik yük durumu, iki yönde de gecikmeli. Yük ancak `KRITIK_ARDISIK_OLCUM` ölçüm boyunca
/// eşiğin üstünde kalırsa kritik olur ve ancak aynı sayıda ölçüm boyunca altında kalırsa
/// kritiklikten çıkar. Tek bir aykırı ölçüm (kısa sıçrama ya da %100 civarında bir oynama)
/// durumu değiştirmez; yoksa uyarı yük sürerken kapanıp bekleyen liste siliniyordu.
#[derive(Debug, Default)]
struct YukSayaci {
    kritik: bool,
    /// Mevcut durumun tersini gösteren ardışık ölçüm sayısı
    ters: u32,
}

impl YukSayaci {
    fn gozle(&mut self, esik_asildi: bool) -> bool {
        if esik_asildi == self.kritik {
            self.ters = 0;
        } else {
            self.ters = self.ters.saturating_add(1);
            if self.ters >= KRITIK_ARDISIK_OLCUM {
                self.kritik = esik_asildi;
                self.ters = 0;
            }
        }
        self.kritik
    }
}

/// TÜRK'ün başlattığı alt süreçlerin (cargo, rustc…) toplam CPU'su, toplam kapasitenin yüzdesi
/// olarak. Kokpit sürecinin kendisi sayılmaz: Windows denemesinde işlemci 36 sn %100'deyken
/// Kokpit'in kendi payı (~%12) düşülünce yük %90 eşiğinin altında kaldı ve uyarı hiç gelmedi.
/// Makine doluysa Kokpit'in çizim yükü de o doluluğun parçasıdır.
fn kendi_alt_surecleri_cpu(sys: &System) -> f32 {
    let cekirdek = sys.cpus().len().max(1) as f32;
    let surecler: Vec<(u32, Option<u32>, f32)> = sys
        .processes()
        .iter()
        // İş parçacığının CPU'su sürecinkinin içinde; ayrıca toplanırsa iki kez sayılır
        .filter(|(_, p)| !is_parcacigi_mi(p))
        .map(|(pid, p)| (pid.as_u32(), p.parent().map(Pid::as_u32), p.cpu_usage()))
        .collect();
    alt_agac_cpu(&surecler, std::process::id()) / cekirdek
}

/// `kok`un torunlarının CPU toplamı; `kok`un kendisi hariç.
fn alt_agac_cpu(surecler: &[(u32, Option<u32>, f32)], kok: u32) -> f32 {
    let kendi: f32 = surecler
        .iter()
        .filter(|(pid, _, _)| *pid == kok)
        .map(|(_, _, cpu)| cpu)
        .sum();
    (agac_cpu(surecler, kok) - kendi).max(0.0)
}

/// `kok` ve torunlarının CPU toplamı. Girdi (pid, ebeveyn, cpu); döngüye karşı korumalı.
fn agac_cpu(surecler: &[(u32, Option<u32>, f32)], kok: u32) -> f32 {
    let mut agac = vec![kok];
    let mut i = 0;
    while i < agac.len() {
        let ebeveyn = agac[i];
        for &(pid, ust, _) in surecler {
            if ust == Some(ebeveyn) && !agac.contains(&pid) {
                agac.push(pid);
            }
        }
        i += 1;
    }
    surecler
        .iter()
        .filter(|(pid, _, _)| agac.contains(pid))
        .map(|(_, _, cpu)| cpu)
        .sum()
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

/// Aday seçimi için bir sürecin ölçümü.
#[derive(Debug, Clone)]
struct SurecOlcumu {
    kimlik: SurecKimligi,
    /// Tek çekirdeğin yüzdesi (bir çekirdeği dolduran süreç = 100; çok iş parçacıklı süreçte
    /// 100'ü aşabilir).
    cpu: f32,
    /// Toplam belleğin yüzdesi.
    ram: f32,
}

/// Hangi kaynak darboğaz: adaylar yalnız o kaynağa göre seçilir ve sıralanır.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Darbogaz {
    Cpu,
    Ram,
}

/// Bellek eşiği aşılmış ama işlemci eşiği aşılmamışsa bellek, aksi halde işlemci.
fn darbogaz(cpu: f32, ram: f32) -> Darbogaz {
    if ram >= RAM_ESIK && cpu < CPU_ESIK {
        Darbogaz::Ram
    } else {
        Darbogaz::Cpu
    }
}

/// Yükü en yüksek, korumalı olmayan en fazla `MAX_SONLANDIRMA` süreç.
///
/// Süreç CPU'su iki ölçüm arasındaki farktan hesaplanır: önce yenilenir, `CPU_OLCUM_ARALIGI`
/// beklenir, sonra yeniden yenilenir. Tek ölçümde sysinfo her sürecin CPU'sunu 0 verir ve
/// seçim yalnız belleğe göre yapılırdı. Aynı pencerede sistemin işlemci ve bellek doluluğu da
/// ölçülür; adaylar darboğaz olan kaynağa göre seçilir.
///
/// Kullanıcının o an önünde açık olan uygulama (ön plandaki pencerenin sahibi) listenin sonuna
/// alınır: yalnız başka yeterli aday yoksa listeye girer.
pub fn surec_adaylari() -> Vec<SurecKimligi> {
    let (olcumler, darbogaz) = surec_olcumleri();
    adaylari_sec(olcumler, darbogaz, on_plandaki_surec())
}

/// Ön plandaki pencerenin sahibi sürecin PID'i. Windows dışında bilinmez (`None`).
#[cfg(windows)]
fn on_plandaki_surec() -> Option<u32> {
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        GetForegroundWindow, GetWindowThreadProcessId,
    };
    // SAFETY: iki çağrı da yalnız pencere tanıtıcısı ve yerel bir u32 alır; tanıtıcı 0 ise
    // (ön planda pencere yok) PID okunmaz.
    unsafe {
        let pencere = GetForegroundWindow();
        if pencere == 0 {
            return None;
        }
        let mut pid = 0u32;
        GetWindowThreadProcessId(pencere, &mut pid);
        (pid != 0).then_some(pid)
    }
}

#[cfg(not(windows))]
fn on_plandaki_surec() -> Option<u32> {
    None
}

/// Bütün süreçlerin iki örnekli CPU ve bellek ölçümü ve o andaki darboğaz.
/// Kayıt bir süreç değil de iş parçacığı mı? Linux'ta sysinfo iş parçacıklarını da listeler;
/// adları süreçten farklı olabilir (rustc'nin `opt cgu.0`'ı) ve koruma listesini atlatır.
fn is_parcacigi_mi(surec: &Process) -> bool {
    surec.thread_kind().is_some()
}

fn surec_olcumleri() -> (Vec<SurecOlcumu>, Darbogaz) {
    let yenile = ProcessRefreshKind::new().with_cpu().with_memory();
    let mut sys = System::new_all();
    sys.refresh_cpu();
    sys.refresh_processes_specifics(yenile);
    std::thread::sleep(CPU_OLCUM_ARALIGI.max(sysinfo::MINIMUM_CPU_UPDATE_INTERVAL));
    sys.refresh_cpu();
    sys.refresh_memory();
    sys.refresh_processes_specifics(yenile);

    let toplam_ram = sys.total_memory().max(1) as f64;
    let olcumler = sys
        .processes()
        .iter()
        .filter(|(_, proc)| !is_parcacigi_mi(proc))
        .map(|(pid, proc)| SurecOlcumu {
            kimlik: SurecKimligi::sistemden(*pid, proc),
            cpu: proc.cpu_usage(),
            ram: (proc.memory() as f64 / toplam_ram * 100.0) as f32,
        })
        .collect();
    // Vekil döngüsündeki gibi TÜRK'ün alt süreçlerinin (cargo, rustc…) payı düşülür: yoksa
    // bellek alarmı sırasında süren bir derleme darboğazı işlemci gösterip bellek
    // adaylarını eler.
    let cpu = (cpu_ortalama(&sys) - kendi_alt_surecleri_cpu(&sys)).max(0.0);
    (olcumler, darbogaz(cpu, ram_yuzde(&sys)))
}

/// Ölçümlerden adayları seçer: korumalı olmayan ve darboğaz kaynağında eşiği aşan süreçler,
/// o kaynağın kullanımına göre azalan sırada, en fazla `MAX_SONLANDIRMA` tane. İşlemci
/// darboğazında bellek sıralamayı etkilemez: belleği çok ama işlemcisi boşta bir tarayıcı,
/// işlemciyi dolduran süreçlerin önüne geçemez. `on_plan` (kullanıcının önündeki uygulama)
/// eşiği aşsa bile öteki adayların arkasına konur.
fn adaylari_sec(
    mut olcumler: Vec<SurecOlcumu>,
    darbogaz: Darbogaz,
    on_plan: Option<u32>,
) -> Vec<SurecKimligi> {
    let deger = |o: &SurecOlcumu| match darbogaz {
        Darbogaz::Cpu => o.cpu,
        Darbogaz::Ram => o.ram,
    };
    let esik = match darbogaz {
        Darbogaz::Cpu => SUREC_CPU_CEKIRDEK_ESIK,
        Darbogaz::Ram => SUREC_RAM_YUZDE_ESIK,
    };
    olcumler.retain(|o| !surec_korumali(&o.kimlik.ad) && deger(o) >= esik);
    let onde = |o: &SurecOlcumu| on_plan == Some(o.kimlik.pid());
    olcumler.sort_by(|a, b| {
        onde(a).cmp(&onde(b)).then(
            deger(b)
                .partial_cmp(&deger(a))
                .unwrap_or(std::cmp::Ordering::Equal),
        )
    });
    olcumler
        .into_iter()
        .take(MAX_SONLANDIRMA)
        .map(|o| o.kimlik)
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
        "winlogon",
        // Güvenlik yazılımları: Vekil antivirüs ve güvenlik duvarı süreçlerini hiçbir zaman
        // önermez ve sonlandırmaz (kapatmak makineyi korumasız bırakır).
        "msmpeng",               // Microsoft Defender
        "mssense",               // Defender for Endpoint algılayıcısı
        "senseir",               // Defender for Endpoint
        "sensecncproxy",         // Defender for Endpoint
        "sensendr",              // Defender for Endpoint
        "sensesampleuploader",   // Defender for Endpoint
        "nissrv",                // Defender ağ denetimi
        "mpdefendercoreservice", // Defender
        "securityhealth",        // Windows Güvenlik
        "smartscreen",           // Microsoft SmartScreen
        "avp",                   // Kaspersky (avp.exe, avpui.exe)
        "kaspersky",             // Kaspersky
        "ksde",                  // Kaspersky Endpoint
        "klnagent",              // Kaspersky ağ aracısı
        "ekrn",                  // ESET
        "avastsvc",              // Avast
        "avastui",               // Avast
        "avgsvc",                // AVG
        "avgui",                 // AVG
        "bdagent",               // Bitdefender
        "bdservicehost",         // Bitdefender
        "vsserv",                // Bitdefender
        "mbam",                  // Malwarebytes
        "mcshield",              // McAfee
        "ccsvchst",              // Norton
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
    /// Vekil ile ilgisi yok
    Yok,
}

/// Mesajı kelime düzeyinde yorumlar. Alt dize eşleşmesi kullanılmaz: «açma», «aç» değildir;
/// sohbet onayı burada değil, `onay::sohbet_onay_karari`'ndadır (ADR-0012).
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

    VekilMetinKarari::Yok
}

/// Sohbet paneline düşecek TÜRK vekil uyarısı: yük yüksek ama sonlandırılacak süreç önerilmiyor (ör. yalnız disk dolu).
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
        // Sohbet onayı `onay::sohbet_onay_karari`'nda (ADR-0012); burada yalnız otonom komutları.
        assert_eq!(vekil_metin_karari("evet"), Yok);
        assert_eq!(vekil_metin_karari("onaylamıyorum"), Yok);
        assert_eq!(vekil_metin_karari("hayır, onay yok"), Yok);
        assert_eq!(vekil_metin_karari("optimize edilmiş model"), Yok);
        assert_eq!(vekil_metin_karari("hadi"), Yok);
        assert_eq!(vekil_metin_karari("evet, notu kaydet"), Yok);
        assert_eq!(vekil_metin_karari("Evet, dosyayı oluştur ve derle"), Yok);
        assert_eq!(vekil_metin_karari("evet dur"), Yok);
    }

    /// Kısa bir sıçrama (ör. Kokpit açılışı) uyarı üretmez; yük ancak arka arkaya
    /// `KRITIK_ARDISIK_OLCUM` ölçüm eşiğin üstünde kalırsa kritik olur.
    #[test]
    fn kisa_sicrama_kritik_sayilmaz() {
        let mut s = YukSayaci::default();
        assert!(!s.gozle(true));
        assert!(!s.gozle(false), "tek düşük ölçüm sayacı sıfırlar");
        assert!(!s.gozle(true));
        assert!(!s.gozle(true));
        assert!(s.gozle(true), "üçüncü ardışık ölçümde kritik");
        assert!(s.gozle(true), "yük sürdükçe kritik kalır");
    }

    /// Windows denemesi: işlemci %100'deyken tek bir düşük ölçüm uyarıyı 10 sn sonra
    /// «normale döndü» diye kapatıp bekleyen listeyi siliyordu.
    #[test]
    fn tek_dusuk_olcum_kritikligi_bitirmez() {
        let mut s = YukSayaci::default();
        for _ in 0..3 {
            s.gozle(true);
        }
        assert!(s.gozle(false), "tek düşük ölçüm kritikliği bitirmez");
        assert!(s.gozle(true));
        assert!(s.gozle(false));
        assert!(s.gozle(false), "araya yüksek ölçüm girince sayaç baştan");
        assert!(
            !s.gozle(false),
            "üçüncü ardışık düşük ölçümde normale döner"
        );
        assert!(!s.gozle(true), "yeniden kritik olmak için yine üç ölçüm");
    }

    /// TÜRK'ün süreç ağacı (kendisi, cargo, onun rustc'leri) toplanır; ilgisiz süreçler ve
    /// ebeveyn döngüsü sonucu bozmaz.
    #[test]
    fn kendi_agacinin_cpu_su_toplanir() {
        let surecler = [
            (100, Some(1), 5.0),
            (200, Some(100), 20.0),
            (300, Some(200), 150.0),
            (301, Some(200), 90.0),
            (400, Some(1), 300.0),
            (500, Some(501), 7.0),
            (501, Some(500), 7.0),
        ];
        assert_eq!(agac_cpu(&surecler, 100), 265.0, "turk + cargo + iki rustc");
        assert_eq!(
            agac_cpu(&surecler, 400),
            300.0,
            "kullanıcının uygulaması ayrı"
        );
        assert_eq!(agac_cpu(&surecler, 500), 14.0, "döngü sonsuza gitmez");
        // Vekil yalnız alt süreçleri düşer: Kokpit'in kendi payı (5) yükten çıkarılmaz.
        assert_eq!(
            alt_agac_cpu(&surecler, 100),
            260.0,
            "cargo + iki rustc, turk hariç"
        );
        assert_eq!(alt_agac_cpu(&surecler, 999), 0.0, "bilinmeyen kök");
        assert_eq!(agac_cpu(&surecler, 999), 0.0);
    }

    /// Gerçek alt süreç: kendi ağacımızda başlattığımız meşgul süreç TÜRK'ün payına sayılır.
    #[test]
    fn kendi_alt_surecimiz_kendi_payimiza_sayilir() {
        // PowerShell açılışı CI'da ölçüm penceresinden uzun sürebilir; cmd döngüsü hemen döner.
        #[cfg(windows)]
        let mut komut = {
            let mut k = Command::new("cmd");
            k.args(["/C", "for /L %i in (0,0,1) do @rem"]);
            k
        };
        #[cfg(not(windows))]
        let mut komut = {
            let mut k = Command::new("sh");
            k.args(["-c", "while :; do :; done"]);
            k
        };
        let cocuk = komut
            .stdout(std::process::Stdio::null())
            .spawn()
            .expect("meşgul alt süreç başlatılamadı");
        let mut sys = System::new_all();
        let cekirdek = sys.cpus().len().max(1) as f32;
        // Üç ölçüme kadar: yalnız alt sürecin ısınma süresini karşılar.
        let mut pay = 0.0_f32;
        for _ in 0..3 {
            std::thread::sleep(Duration::from_millis(500));
            sys.refresh_cpu();
            sys.refresh_processes_specifics(ProcessRefreshKind::new().with_cpu());
            pay = pay.max(kendi_alt_surecleri_cpu(&sys));
            if pay >= 50.0 / cekirdek {
                break;
            }
        }
        temizle(cocuk);
        assert!(
            pay >= 50.0 / cekirdek,
            "kendi ağacımızın payı {pay} (çekirdek {cekirdek})"
        );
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
        assert!(!surec_korumali("msedge.exe"));
    }

    /// Antivirüs ve güvenlik süreçleri hiçbir zaman aday olmaz (Windows el denemesinde
    /// Kaspersky'nin `avpui.exe` süreci önerildi).
    #[test]
    fn guvenlik_yazilimlari_korumali() {
        for ad in [
            "avp.exe",
            "avpui.exe",
            "MsMpEng.exe",
            "NisSrv.exe",
            "MsSense.exe",
            "SenseIR.exe",
            "SecurityHealthService.exe",
            "ekrn.exe",
            "AvastSvc.exe",
            "bdagent.exe",
            "MBAMService.exe",
        ] {
            assert!(surec_korumali(ad), "{ad} korumalı olmalı");
        }
    }

    fn olcum(pid: u32, ad: &str, cpu: f32, ram: f32) -> SurecOlcumu {
        SurecOlcumu {
            kimlik: SurecKimligi::test_icin(pid, ad, 1_700_000_000),
            cpu,
            ram,
        }
    }

    fn adlar(secilen: &[SurecKimligi]) -> Vec<&str> {
        secilen.iter().map(SurecKimligi::ad).collect()
    }

    /// CPU'yu dolduran süreçler bellek kullanan ama boşta duran süreçlerin önüne geçer;
    /// korumalı süreç ne kadar yüklü olursa olsun seçilmez.
    #[test]
    fn adaylar_cpu_ve_bellege_gore_secilir() {
        let secilen = adaylari_sec(
            vec![
                olcum(1, "msedge.exe", 5.0, 6.0),
                olcum(2, "Taskmgr.exe", 16.0, 0.5),
                olcum(3, "avpui.exe", 640.0, 2.0),
                olcum(4, "hesap1.exe", 99.0, 0.4),
                olcum(5, "hesap2.exe", 98.0, 0.4),
                olcum(6, "hesap3.exe", 97.0, 0.4),
            ],
            Darbogaz::Cpu,
            None,
        );
        assert_eq!(adlar(&secilen), ["hesap1.exe", "hesap2.exe", "hesap3.exe"]);
        // Bellek darboğazında yalnız bellek sayılır.
        let secilen = adaylari_sec(
            vec![
                olcum(1, "msedge.exe", 5.0, 6.0),
                olcum(2, "Taskmgr.exe", 16.0, 0.5),
                olcum(4, "hesap1.exe", 99.0, 0.4),
            ],
            Darbogaz::Ram,
            None,
        );
        assert_eq!(adlar(&secilen), ["msedge.exe"]);
    }

    /// Windows yeniden denemesi (16 çekirdek, 12 meşgul döngü, işlemci %100): her döngü
    /// toplamın %6–9'u olduğu için %10'luk toplam eşiği hiçbirini seçmiyor, liste oyunla
    /// boştaki msedge'e kalıyordu. Çekirdek eşiği ve yalnız CPU'ya göre sıralama döngüleri seçer;
    /// belleği büyük ama işlemcisi düşük msedge seçilmez.
    #[test]
    fn dagilmis_islemci_yukunde_mesgul_surecler_secilir() {
        let mut olcumler = vec![
            olcum(1, "StrandedSteam.exe", 92.0, 3.0),
            olcum(2, "msedge.exe", 72.0, 4.4),
        ];
        for i in 0..12 {
            olcumler.push(olcum(
                100 + i,
                "powershell.exe",
                100.0 + i as f32 * 0.1,
                0.3,
            ));
        }
        let secilen = adaylari_sec(olcumler, Darbogaz::Cpu, None);
        assert_eq!(
            adlar(&secilen),
            ["powershell.exe", "powershell.exe", "powershell.exe"]
        );
        assert!(secilen.iter().all(|k| k.pid() >= 100));
    }

    /// Windows denemesi: iki turda da listenin başında kullanıcının açık oyunu vardı. Önde
    /// açık uygulama listenin sonuna alınır; başka yeterli aday yoksa yine görünür.
    #[test]
    fn on_plandaki_uygulama_listenin_sonuna_alinir() {
        let olcumler = || {
            vec![
                olcum(9276, "StrandedSteam.exe", 300.0, 3.0),
                olcum(3764, "powershell.exe", 100.0, 0.3),
                olcum(8924, "powershell.exe", 99.0, 0.3),
                olcum(5488, "powershell.exe", 98.0, 0.3),
            ]
        };
        let pidler = |v: Vec<SurecKimligi>| v.iter().map(SurecKimligi::pid).collect::<Vec<_>>();
        assert_eq!(
            pidler(adaylari_sec(olcumler(), Darbogaz::Cpu, None)),
            [9276, 3764, 8924]
        );
        assert_eq!(
            pidler(adaylari_sec(olcumler(), Darbogaz::Cpu, Some(9276))),
            [3764, 8924, 5488]
        );
        // Başka yeterli aday yoksa önde açık uygulama da listede kalır, en sonda.
        let az = vec![
            olcum(9276, "StrandedSteam.exe", 300.0, 3.0),
            olcum(3764, "powershell.exe", 100.0, 0.3),
        ];
        assert_eq!(
            pidler(adaylari_sec(az, Darbogaz::Cpu, Some(9276))),
            [3764, 9276]
        );
    }

    #[test]
    fn darbogaz_bellek_yalniz_islemci_rahatken() {
        assert_eq!(darbogaz(95.0, 50.0), Darbogaz::Cpu);
        assert_eq!(darbogaz(95.0, 95.0), Darbogaz::Cpu);
        assert_eq!(darbogaz(40.0, 95.0), Darbogaz::Ram);
        assert_eq!(darbogaz(40.0, 40.0), Darbogaz::Cpu);
    }

    /// Tek ölçümde sysinfo süreç CPU'sunu 0 verir; iki örnekli ölçüm bir çekirdeği
    /// dolduran gerçek bir alt süreci görür. Test yalnız kendi alt sürecine bakar.
    #[test]
    fn mesgul_alt_surecin_cpu_su_olculur() {
        // cmd'nin `for /L` döngüsü milisaniyede başlar; PowerShell'in açılışı CI'da
        // ölçüm penceresinden uzun sürüp süreci boşta gösterebiliyordu.
        #[cfg(windows)]
        let mut komut = {
            let mut k = Command::new("cmd");
            k.args(["/C", "for /L %i in (0,0,1) do @rem"]);
            k
        };
        #[cfg(not(windows))]
        let mut komut = {
            let mut k = Command::new("sh");
            k.args(["-c", "while :; do :; done"]);
            k
        };
        let cocuk = komut
            .stdout(std::process::Stdio::null())
            .spawn()
            .expect("meşgul alt süreç başlatılamadı");
        let pid = cocuk.id();
        let cekirdek = System::new_all().cpus().len().max(1) as f32;
        // Sınanan şey ölçümün 0 kalmaması: tek örnekli eski yol her denemede 0 veriyordu.
        // Makine doluyken meşgul sürece yarım çekirdekten az düşebildiği için adaylık
        // eşiği değil, boştaki bir sürecin ulaşamayacağı küçük bir pay aranır.
        let esik = 5.0;
        let mut en_yuksek = None::<f32>;
        for _ in 0..3 {
            let cpu = surec_olcumleri()
                .0
                .into_iter()
                .find(|o| o.kimlik.pid() == pid)
                .map(|o| o.cpu);
            if let Some(c) = cpu {
                en_yuksek = Some(en_yuksek.map_or(c, |e| e.max(c)));
            }
            if en_yuksek.is_some_and(|c| c >= esik) {
                break;
            }
        }
        temizle(cocuk);
        let cpu = en_yuksek.unwrap_or_else(|| panic!("alt süreç (PID {pid}) ölçülmedi"));
        assert!(
            cpu >= esik,
            "meşgul sürecin CPU'su {cpu} (çekirdek {cekirdek})"
        );
    }

    // --- Süreç kimliği (S-02, K1): testler yalnız kendi başlattıkları alt süreci hedefler.

    /// Bir sürecin iş parçacığı ayrı süreç gibi önerilemez: korumalı `rustc`nin `opt cgu.0`
    /// adlı iş parçacığı sonlandırma listesine giriyordu.
    #[cfg(target_os = "linux")]
    #[test]
    fn is_parcaciklari_surec_sayilmaz() {
        let (hazir_tx, hazir) = std::sync::mpsc::channel();
        let (birak, bekle) = std::sync::mpsc::channel::<()>();
        let ip = std::thread::Builder::new()
            .name("opt cgu.0".into())
            .spawn(move || {
                let kimlik = std::fs::read_link("/proc/thread-self").unwrap();
                let tid: u32 = kimlik
                    .file_name()
                    .and_then(|t| t.to_str()?.parse().ok())
                    .unwrap();
                hazir_tx.send(tid).unwrap();
                let _ = bekle.recv();
            })
            .unwrap();
        let tid = hazir.recv().unwrap();
        let olcumler = surec_olcumleri().0;
        drop(birak);
        ip.join().unwrap();
        assert!(olcumler
            .iter()
            .any(|o| o.kimlik.pid() == std::process::id()));
        assert!(olcumler.iter().all(|o| o.kimlik.pid() != tid));
    }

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
                    && v["onay_id"] == yetki_id
                    && v["ayrinti"].as_str() == Some(kimlik.to_string().as_str())
            })
            .expect("otonom sonlandırma kaydı");
        assert_eq!(satir["kaynak"], "otonom");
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
