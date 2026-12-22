#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

//! TÜRK Göktürk Kokpit — masaüstü uygulaması.
//!
//! Bu dosya uygulamanın durumunu ve arka plan işlerini (eğitim, asistan, ses,
//! Vekil) yönetir. Ekranlar `ekranlar.rs`'te, tasarım dili ve palet
//! `turk_sistem::arayuz`'dadır.

mod ekranlar;
#[path = "../../../src/kokpit_ui.rs"]
mod kokpit_ui;
mod studyo;
mod studyo_ekrani;

use chrono::Local;
use eframe::egui;
use kokpit_ui::{fontlari_yukle, pencere_simgesi, renk_lerp, LogFiltre, VEKIL_TARAMA_SURE};
use std::collections::VecDeque;
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};
use sysinfo::{Disks, MemoryRefreshKind, ProcessRefreshKind, RefreshKind, System};
use turk_sistem::arayuz::{palet, tasarim, Alan, Ayarlar, PaletOgesi, Renkler};
use turk_sistem::asistan::onay_penceresi::OnayPenceresi;
use turk_sistem::otomasyon::notlar::{self, HafizaEslesme};
use turk_sistem::otomasyon::{OnayIstegi, OnayKaynagi, OnayKimligi};
use turk_sistem::rehber::{self, TurHedefi};
use turk_sistem::{
    cpu_kullanim_guncelle, konusmayi_metne_cevir, whisper_hazir_mi, Kulak, SesSinyal, SistemVekili,
    TurkSistem, VekilKomut, VekilOlay, TURK_VEKIL_ADAYSIZ_MESAJ, TURK_VEKIL_OPTIMIZE_MESAJ,
};

const ZINCIR_MUHUR_METIN: &str =
    "✓ Çoklu operasyon zinciri başarıyla kararlı sonuca ulaştırıldı, hazır!";

const CPU_OLCUM_ARALIGI: Duration = Duration::from_millis(1000);
const DISK_IO_ARALIGI: Duration = Duration::from_millis(1000);
const ANIMASYON_ARALIGI: Duration = Duration::from_millis(16);
/// Hareketli bir şey görünmezken yeniden çizim aralığı: ölçüm adımıyla (`TELEMETRI_ADIMI`) aynı,
/// böylece değerler yine her yeni örnekte ekrana gelir. Tıklama ve tuşlar zaten anında çizdirir.
const BOSTA_CIZIM_ARALIGI: Duration = Duration::from_millis(250);
/// Notlar ekranındaki listenin diskten yeniden okunma aralığı.
const NOT_YENILEME_ARALIGI: Duration = Duration::from_secs(5);
struct DiskIoOlcum {
    son_zaman: Instant,
    baslatildi: bool,
    okuma_mbps: f32,
    yazma_mbps: f32,
}

impl Default for DiskIoOlcum {
    fn default() -> Self {
        Self {
            son_zaman: Instant::now(),
            baslatildi: false,
            okuma_mbps: 0.0,
            yazma_mbps: 0.0,
        }
    }
}

fn main() -> Result<(), eframe::Error> {
    // Eğitim Stüdyosu betikleri bu programın işçi kipinde, ayrı süreçte çalışır
    let argumanlar: Vec<String> = std::env::args().skip(1).collect();
    if argumanlar.first().map(String::as_str) == Some(studyo::ISCI_BAYRAGI) {
        // Windows'ta ana iş parçacığının yığını 1 MB: betik geniş yığında çalışır
        let kod = turk::betik::genis_yiginda(|| studyo::isci_ana(&argumanlar[1..]));
        std::process::exit(kod);
    }
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1360.0, 860.0])
            .with_min_inner_size([1100.0, 700.0])
            .with_icon(pencere_simgesi()),
        ..Default::default()
    };

    eframe::run_native(
        concat!("TÜRK v", env!("CARGO_PKG_VERSION"), " — Göktürk Kokpit"),
        options,
        Box::new(|cc| {
            fontlari_yukle(&cc.egui_ctx);
            let ayarlar = Ayarlar::yukle();
            tasarim::uygula(&cc.egui_ctx, ayarlar.tema);
            cc.egui_ctx.set_zoom_factor(ayarlar.olcek);
            Ok(Box::new(TurkSistemGui::yeni(ayarlar)))
        }),
    )
}

fn uptime_metni() -> String {
    let s = System::uptime();
    let gun = s / 86_400;
    let saat = (s % 86_400) / 3_600;
    let dakika = (s % 3_600) / 60;
    format!("{gun}g {saat}s {dakika}dk")
}

fn disk_io_guncelle(sistem: &mut System, olcum: &mut DiskIoOlcum) -> (f32, f32) {
    if olcum.son_zaman.elapsed() < DISK_IO_ARALIGI {
        return (olcum.okuma_mbps, olcum.yazma_mbps);
    }

    sistem.refresh_processes_specifics(ProcessRefreshKind::new().with_disk_usage());
    let mut okuma = 0u64;
    let mut yazma = 0u64;
    for p in sistem.processes().values() {
        let u = p.disk_usage();
        okuma += u.read_bytes;
        yazma += u.written_bytes;
    }

    let saniye = olcum.son_zaman.elapsed().as_secs_f32().max(0.001);
    if olcum.baslatildi {
        olcum.okuma_mbps = (okuma as f32 / 1_048_576.0) / saniye;
        olcum.yazma_mbps = (yazma as f32 / 1_048_576.0) / saniye;
    }
    olcum.baslatildi = true;
    olcum.son_zaman = Instant::now();
    (olcum.okuma_mbps, olcum.yazma_mbps)
}

/// Arka plandaki ölçüm iş parçacığının son ölçümü; arayüz yalnız bunu kopyalar.
#[derive(Debug, Clone, Default)]
struct TelemetriOrnek {
    cpu_oran: f32,
    ram_oran: f32,
    ram_gb: f32,
    ram_toplam_gb: f32,
    disk_oran: Option<f32>,
    okuma_mbps: f32,
    yazma_mbps: f32,
    uptime: Option<String>,
}

/// Ölçüm döngüsünün adımı. Ölçümlerin kendi aralıkları var (CPU, disk G/Ç ve açık kalma süresi
/// 1 sn, disk doluluğu 2 sn); döngü bunlardan sık döner.
const TELEMETRI_ADIMI: Duration = Duration::from_millis(250);

/// Sistem ölçümlerini (bellek, CPU, süreç listesi üzerinden disk G/Ç, disk listesi) arayüz iş
/// parçacığının dışında yapar. Bu ölçümler her karede arayüzde yapılıyordu; Windows'ta süreç
/// listesini taramak işlemci doluyken onlarca milisaniye sürebiliyor ve o sürede Kokpit
/// tıklamalara yanıt vermiyordu. İş parçacığı süreç bitince kendiliğinden biter.
fn telemetri_baslat() -> Arc<Mutex<TelemetriOrnek>> {
    let paylasim = Arc::new(Mutex::new(TelemetriOrnek::default()));
    let yazilan = Arc::clone(&paylasim);
    let baslat = thread::Builder::new()
        .name("turk-telemetri".into())
        .spawn(move || {
            let mut sistem = System::new_with_specifics(
                RefreshKind::new()
                    .with_memory(MemoryRefreshKind::everything())
                    .with_processes(ProcessRefreshKind::new().with_disk_usage()),
            );
            let mut disk_io = DiskIoOlcum::default();
            let mut son_uptime: Option<Instant> = None;
            let mut son_disk: Option<Instant> = None;
            loop {
                // Arayüz kapandıysa (yalnız bu iş parçacığı tutuyorsa) dur.
                if Arc::strong_count(&yazilan) == 1 {
                    break;
                }
                sistem.refresh_memory();
                let toplam = sistem.total_memory() as f64;
                let kullanilan = sistem.used_memory() as f64;
                let cpu = cpu_kullanim_guncelle();
                let (okuma, yazma) = disk_io_guncelle(&mut sistem, &mut disk_io);
                let uptime =
                    (son_uptime.is_none_or(|t| t.elapsed() >= CPU_OLCUM_ARALIGI)).then(|| {
                        son_uptime = Some(Instant::now());
                        uptime_metni()
                    });
                let disk =
                    (son_disk.is_none_or(|t| t.elapsed() >= Duration::from_secs(2))).then(|| {
                        son_disk = Some(Instant::now());
                        ana_disk_yuzdesi()
                    });
                if let Ok(mut o) = yazilan.lock() {
                    if toplam > 0.0 {
                        o.ram_toplam_gb = (toplam / (1024.0 * 1024.0 * 1024.0)) as f32;
                        o.ram_gb = (kullanilan / (1024.0 * 1024.0 * 1024.0)) as f32;
                        o.ram_oran = ((kullanilan / toplam) as f32).clamp(0.0, 1.0);
                    }
                    o.cpu_oran = (cpu / 100.0).clamp(0.0, 1.0);
                    o.okuma_mbps = okuma;
                    o.yazma_mbps = yazma;
                    if let Some(u) = uptime {
                        o.uptime = Some(u);
                    }
                    if let Some(d) = disk {
                        o.disk_oran = d;
                    }
                }
                thread::sleep(TELEMETRI_ADIMI);
            }
        });
    if let Err(e) = baslat {
        log::warn!("Telemetri iş parçacığı başlatılamadı: {e}");
    }
    paylasim
}

// ── Rezonans dalga motoru ─────────────────────────────────────────────────────

fn catmull_rom(
    p0: egui::Pos2,
    p1: egui::Pos2,
    p2: egui::Pos2,
    p3: egui::Pos2,
    t: f32,
) -> egui::Pos2 {
    let t2 = t * t;
    let t3 = t2 * t;
    egui::pos2(
        0.5 * ((2.0 * p1.x)
            + (-p0.x + p2.x) * t
            + (2.0 * p0.x - 5.0 * p1.x + 4.0 * p2.x - p3.x) * t2
            + (-p0.x + 3.0 * p1.x - 3.0 * p2.x + p3.x) * t3),
        0.5 * ((2.0 * p1.y)
            + (-p0.y + p2.y) * t
            + (2.0 * p0.y - 5.0 * p1.y + 4.0 * p2.y - p3.y) * t2
            + (-p0.y + 3.0 * p1.y - 3.0 * p2.y + p3.y) * t3),
    )
}

fn akiskan_y_koordinati(t: f32, fazi: f32, genlik: f32, frekans: f32) -> f32 {
    let u = t * std::f32::consts::TAU;
    (fazi * frekans + u * 1.1).sin() * genlik * 0.55
        + (fazi * 0.55 + u * 2.3).sin() * genlik * 0.30
        + (fazi * 0.25 + u * 0.7).cos() * genlik * 0.15
}

fn bezier_dalga_yolu(
    rect: egui::Rect,
    fazi: f32,
    genlik: f32,
    frekans: f32,
    faz_ofset: f32,
) -> Vec<egui::Pos2> {
    let ic = rect.shrink(8.0);
    let n_ankor = 8_usize;
    let mut ankorlar: Vec<egui::Pos2> = Vec::with_capacity(n_ankor);
    for i in 0..n_ankor {
        let t = i as f32 / (n_ankor - 1) as f32;
        let x = ic.left() + t * ic.width();
        let y = ic.center().y + akiskan_y_koordinati(t, fazi + faz_ofset, genlik, frekans);
        ankorlar.push(egui::pos2(x, y));
    }
    let mut yol = Vec::new();
    if ankorlar.len() < 4 {
        return ankorlar;
    }
    for i in 0..ankorlar.len() - 1 {
        let p0 = ankorlar[i.saturating_sub(1)];
        let p1 = ankorlar[i];
        let p2 = ankorlar[i + 1];
        let p3 = ankorlar[(i + 2).min(ankorlar.len() - 1)];
        let adim = 12_usize;
        for s in 0..adim {
            let t = s as f32 / adim as f32;
            yol.push(catmull_rom(p0, p1, p2, p3, t));
        }
    }
    yol.push(*ankorlar.last().unwrap());
    yol
}

fn akiskan_nabiz_ciz(
    painter: &egui::Painter,
    rect: egui::Rect,
    fazi: f32,
    temel_genlik: f32,
    hiz_carp: f32,
    renkler: [egui::Color32; 3],
) {
    let katmanlar: [(f32, f32, f32, f32); 3] = [
        (0.0, 1.0, 1.0, 0.55),
        (1.8, 0.65, 1.25, 0.38),
        (3.2, 0.40, 1.55, 0.22),
    ];
    for (faz_ofset, gen_carp, frek, opak) in katmanlar {
        let yol = bezier_dalga_yolu(
            rect,
            fazi * hiz_carp,
            temel_genlik * gen_carp,
            frek,
            faz_ofset,
        );
        if yol.len() < 2 {
            continue;
        }
        let renk = if faz_ofset < 0.1 {
            renkler[0].linear_multiply(opak)
        } else if faz_ofset < 2.5 {
            renkler[1].linear_multiply(opak)
        } else {
            renkler[2].linear_multiply(opak * 1.4)
        };
        painter.add(egui::Shape::Path(egui::epaint::PathShape {
            points: yol.clone(),
            closed: false,
            fill: egui::Color32::TRANSPARENT,
            stroke: egui::Stroke::new(2.5_f32, renk.linear_multiply(0.12)).into(),
        }));
        painter.add(egui::Shape::Path(egui::epaint::PathShape {
            points: yol,
            closed: false,
            fill: egui::Color32::TRANSPARENT,
            stroke: egui::Stroke::new(1.0_f32, renk).into(),
        }));
    }
}

fn sohbet_gosterim_satirlari(metin: &str) -> Vec<&str> {
    if !metin.contains("[ZİNCİR]") && !metin.starts_with("[Plan:") {
        return metin.lines().filter(|l| !l.trim().is_empty()).collect();
    }
    metin
        .lines()
        .filter(|l| {
            let t = l.trim();
            !t.is_empty()
                && !t.contains("[ZİNCİR]")
                && !t.starts_with("[Plan:")
                && !t.starts_with("---")
        })
        .collect()
}

/// Asistan iş parçacığına verilen iş
enum TurkIs {
    Mesaj(String),
    /// Kullanıcının onay penceresinde onayladığı isteğin kimliği
    Onayla(OnayKimligi),
}

/// Kokpit'in onay kayıtlarındaki sabit istemci adı (ADR-0012 §4 kural 2).
const ISTEMCI: &str = "kokpit";

enum TurkSinyal {
    Tamamlandi {
        zincir_loglari: Vec<String>,
        alper_basarili: bool,
        semantik: Vec<String>,
        /// Onay bekleyen isteğin kimliği ve içeriği (onay penceresi açılır)
        onay: Option<(OnayKimligi, OnayPenceresi)>,
    },
    Hata(String),
}

struct TurkSistemGui {
    /// Eğitim Stüdyosu: betik editörü, çalıştırma, model ve tahmin.
    studyo: studyo::Studyo,
    /// Kaydedilmemiş betikle kapatılmak istendi: onay penceresi açık.
    kapanis_onayi: bool,
    /// Kullanıcı kaydetmeden çıkmayı seçti; bir sonraki kapanış isteği engellenmez.
    kapanisa_izin: bool,
    loglar: Vec<String>,

    sohbet: Arc<Mutex<Vec<(String, String)>>>,
    girdi: String,
    turk_dusunuyor: bool,
    bekleyen_komutlar: VecDeque<String>,
    turk_rx: Option<Receiver<TurkSinyal>>,
    dalga_fazi: f32,

    /// Arka plandaki ölçüm iş parçacığının son ölçümü (`telemetri_baslat`)
    telemetri: Arc<Mutex<TelemetriOrnek>>,
    os_ad: String,
    cpu_kullanim: f32,
    ram_kullanim_oran: f32,
    ram_kullanim_gb: f32,
    ram_toplam_gb: f32,
    disk_kullanim_oran: Option<f32>,
    disk_io: DiskIoOlcum,
    uptime_metin: String,

    // Sesli komut (STT)
    kulak: Option<Kulak>,
    ses_dinliyor: bool,
    ses_ceviriyor: bool,
    ses_rx: Option<Receiver<SesSinyal>>,

    // TÜRK proaktif vekil (tokio mpsc — çift yönlü)
    kritik_yuk: bool,
    /// Vekil'in sonlandırmayı önerdiği süreçlerin onay isteği (onay bekleniyorsa)
    vekil_istek: Option<OnayIstegi>,
    /// Sohbette `sohbet_metni()` ile gösterilmiş Vekil isteğinin kimliği
    vekil_sohbette_gosterilen: Option<OnayKimligi>,
    /// Sohbetteki son Vekil yük uyarısı (sıra, metin): liste geçersizleşince güncellenir
    vekil_sohbet_uyarisi: Option<(usize, String)>,
    vekil_otonom_mod: bool,
    /// Otonom yetki isteği: varsa onay penceresi açıktır
    vekil_otonom_istek: Option<OnayIstegi>,
    /// Asistanın onay bekleyen işlemi (araç ya da zincir)
    onay_bekleyen: Option<ekranlar::OnayGorunumu>,
    vekil_tx: tokio::sync::mpsc::Sender<VekilKomut>,
    vekil_rx: tokio::sync::mpsc::Receiver<VekilOlay>,

    anim_zaman: f32,
    splash_baslangic: Instant,
    log_filtre: LogFiltre,
    komut_gecmisi: VecDeque<String>,
    komut_gecmis_idx: Option<usize>,
    vekil_son_eylem: String,
    vekil_son_tarama: Instant,
    ses_seviye: f32,

    // v3 — semantik hafıza + zincir mührü
    turk_sistem: Arc<Mutex<TurkSistem>>,
    semantik_bellek: Vec<String>,
    zincir_muhur: Option<String>,

    // Rehber: yetenek kataloğu ve ilk açılış turu
    rehber_sekme: RehberSekme,
    tur_adim: Option<usize>,
    /// Son karede çizilen bölgeler (tur vurgusu için): üst, sol, orta, sağ, komut
    bolgeler: [Option<egui::Rect>; 5],

    // Çalışma alanları, tema ve komut paleti
    alan: Alan,
    ayarlar: Ayarlar,
    /// Geçerli temanın renkleri (her ekran buradan okur).
    renk: Renkler,
    palet_acik: bool,
    palet_sorgu: String,
    palet_secim: usize,
    palet_ogeleri: Vec<PaletOgesi>,
    /// Bir sonraki karede komut kutusuna odaklan (palet ya da «Dene» sonrası).
    komut_odak_iste: bool,
    /// Komut kutusunun son ölçülen yüksekliği (sohbet listesi kalan yeri alır).
    komut_kutusu_yuksekligi: f32,
    ayar_hatasi: Option<String>,
    /// En son uygulanan yakınlaştırma; klavyeyle yapılan değişikliği ayırt etmek için.
    uygulanan_olcek: f32,

    // Notlar ekranı
    notlar: Vec<HafizaEslesme>,
    notlar_okundu: Option<Instant>,
    not_arama: String,
    not_arama_sonuc: Option<Vec<HafizaEslesme>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RehberSekme {
    Yetenekler,
    Egitim,
    Ozellikler,
}

fn bolge_indeksi(h: TurHedefi) -> usize {
    match h {
        TurHedefi::Ust => 0,
        TurHedefi::Sol => 1,
        TurHedefi::Orta => 2,
        TurHedefi::Sag => 3,
        TurHedefi::Komut => 4,
    }
}

impl TurkSistemGui {
    fn yeni(ayarlar: Ayarlar) -> Self {
        let sohbet = Arc::new(Mutex::new(vec![(
            "TÜRK".into(),
            "Merhaba. Sistem durumu, dosya listeleme, not alma, proje kontrol veya sesli komut (🎙️) için yazabilirsin.".into(),
        )]));

        let mut loglar = Vec::new();
        let damga = Local::now().format("%H:%M:%S").to_string();
        loglar.push(format!("[{damga}] ▸ TÜRK çevrimiçi — yerel mod aktif."));
        if whisper_hazir_mi() {
            loglar.push(format!("[{damga}] ▸ Whisper STT hazır."));
            loglar.push(format!("[{damga}] ▸ Mikrofon: [ 🎤 MIC ] ile etkinleştir."));
        } else {
            loglar.push(format!(
                "[{damga}] ▸ Whisper: .\\scripts\\whisper-kur.ps1 ile kurun."
            ));
        }
        loglar.push(format!(
            "[{damga}] ▸ TÜRK v{} — Göktürk Kokpit (Semantik Hafıza + Otonom Zincir) aktif.",
            env!("CARGO_PKG_VERSION")
        ));

        let (vekil_tx, vekil_rx) = SistemVekili::baslat();
        let turk_sistem = Arc::new(Mutex::new(TurkSistem::yeni()));
        let semantik_bellek = turk_sistem
            .lock()
            .map(|m| m.semantik_son_hatirlanan())
            .unwrap_or_default();

        Self {
            studyo: studyo::Studyo::yeni(ayarlar.son_betik.as_deref()),
            kapanis_onayi: false,
            kapanisa_izin: false,
            loglar,
            sohbet,
            girdi: String::new(),
            turk_dusunuyor: false,
            bekleyen_komutlar: VecDeque::new(),
            turk_rx: None,
            dalga_fazi: 0.0,
            telemetri: telemetri_baslat(),
            os_ad: System::name().unwrap_or_else(|| "Bilinmiyor".into()),
            cpu_kullanim: 0.0,
            ram_kullanim_oran: 0.0,
            ram_kullanim_gb: 0.0,
            ram_toplam_gb: 0.0,
            disk_kullanim_oran: None,
            disk_io: DiskIoOlcum::default(),
            uptime_metin: uptime_metni(),
            kulak: None,
            ses_dinliyor: false,
            ses_ceviriyor: false,
            ses_rx: None,
            kritik_yuk: false,
            vekil_istek: None,
            vekil_sohbette_gosterilen: None,
            vekil_sohbet_uyarisi: None,
            vekil_otonom_mod: false,
            vekil_otonom_istek: None,
            onay_bekleyen: ekranlar::onay_onizlemesi(),
            vekil_tx,
            vekil_rx,
            anim_zaman: 0.0,
            splash_baslangic: Instant::now(),
            log_filtre: LogFiltre::Tum,
            komut_gecmisi: VecDeque::new(),
            komut_gecmis_idx: None,
            vekil_son_eylem: "Beklemede".into(),
            vekil_son_tarama: Instant::now(),
            ses_seviye: 0.0,
            turk_sistem,
            semantik_bellek,
            zincir_muhur: None,
            rehber_sekme: RehberSekme::Yetenekler,
            tur_adim: if rehber::tur_goruldu_mu() || ekranlar::onay_onizlemesi_acik() {
                None
            } else {
                Some(0)
            },
            bolgeler: [None; 5],
            alan: ayarlar.son_alan,
            renk: tasarim::renkler(ayarlar.tema),
            uygulanan_olcek: ayarlar.olcek,
            ayarlar,
            palet_acik: false,
            palet_sorgu: String::new(),
            palet_secim: 0,
            palet_ogeleri: palet::tum_ogeler(),
            komut_odak_iste: true,
            komut_kutusu_yuksekligi: 110.0,
            ayar_hatasi: None,
            notlar: Vec::new(),
            notlar_okundu: None,
            not_arama: String::new(),
            not_arama_sonuc: None,
        }
    }
}

impl TurkSistemGui {
    fn sohbet_sayisi(&self) -> usize {
        self.sohbet.lock().map(|g| g.len()).unwrap_or(0)
    }

    fn log_ekle(&mut self, satir: impl Into<String>) {
        let mesaj = satir.into();
        if mesaj.contains("[TÜRK Vekil]") || mesaj.contains('🚨') {
            self.vekil_son_eylem = mesaj
                .trim_start_matches('▸')
                .trim_start_matches('🚨')
                .trim()
                .to_string();
            self.vekil_son_tarama = Instant::now();
        }
        let damga = Local::now().format("%H:%M:%S").to_string();
        self.loglar.push(format!("[{damga}] {mesaj}"));
        if self.loglar.len() > 120 {
            self.loglar.remove(0);
        }
    }

    fn sistem_yuku_ortalama(&self) -> f32 {
        let disk = self.disk_kullanim_oran.unwrap_or(0.0);
        (self.cpu_kullanim + self.ram_kullanim_oran + disk) / 3.0
    }

    fn kritik_banner_goster(&self) -> bool {
        self.kritik_yuk || self.disk_kullanim_oran.is_some_and(|d| d >= 0.90)
    }

    fn otonom_arac_etiketi(&self) -> Option<&'static str> {
        for satir in self.loglar.iter().rev().take(8) {
            if satir.contains("[REFAKTÖR]") {
                return Some("[REFAKTÖR]");
            }
            if satir.contains("[DERLE]") {
                return Some("[DERLE]");
            }
            if satir.contains("[KOD]") {
                return Some("[KOD]");
            }
        }
        None
    }

    /// Ekranda sürekli hareket eden bir şey var mı: açılış, tanıtım turu, ana sayfadaki canlı
    /// durum dalgası, ses seviyesi göstergesi ya da asistanın akan yanıtı.
    fn animasyon_gorunur(&self) -> bool {
        self.splash_baslangic.elapsed() < kokpit_ui::SPLASH_SURESI
            || self.tur_adim.is_some()
            || self.alan == Alan::AnaSayfa
            || self.ses_dinliyor
            || self.ses_ceviriyor
            || self.turk_dusunuyor
    }

    fn vekil_sonraki_tarama_kalan(&self) -> f32 {
        let gecen = self.vekil_son_tarama.elapsed().as_secs_f32();
        (VEKIL_TARAMA_SURE.as_secs_f32() - gecen).max(0.0)
    }

    fn dalga_hiz_carpani(&self) -> f32 {
        let yuk = self.sistem_yuku_ortalama();
        let yuk_carp = 1.0 + yuk * 2.2;
        let temel = if self.kritik_yuk {
            2.8
        } else if self.ses_dinliyor {
            3.4
        } else if self.ses_ceviriyor {
            2.6
        } else if self.turk_dusunuyor {
            3.2
        } else if self.studyo.egitim_suruyor() {
            1.6
        } else {
            1.0
        };
        temel * yuk_carp
    }

    fn rezonans_genligi(&self) -> f32 {
        let yuk = self.sistem_yuku_ortalama();
        let temel = 10.0 + yuk * 18.0;
        if self.turk_dusunuyor || self.otonom_rezonans_aktif() {
            temel * 1.35
        } else if self.kritik_yuk {
            temel * 1.15
        } else {
            temel
        }
    }

    fn otonom_rezonans_aktif(&self) -> bool {
        self.turk_dusunuyor
            || self
                .loglar
                .iter()
                .rev()
                .take(3)
                .any(|s| s.contains("[REFAKTÖR]") || s.contains("[DERLE]") || s.contains("[KOD]"))
    }

    fn dalga_rengi(&self) -> egui::Color32 {
        let r = &self.renk;
        if self.kritik_yuk {
            return r.hata.linear_multiply(0.8);
        }
        if self.otonom_rezonans_aktif() {
            let t = (self.anim_zaman * 0.8).sin() * 0.5 + 0.5;
            return renk_lerp(r.tunc, r.vurgu, t).linear_multiply(0.88);
        }
        if self.ses_dinliyor || self.turk_dusunuyor {
            r.vurgu.linear_multiply(0.85)
        } else {
            r.vurgu.linear_multiply(0.65)
        }
    }

    fn vekil_guncelle(&mut self, ctx: &egui::Context) {
        loop {
            match self.vekil_rx.try_recv() {
                Ok(VekilOlay::KritikYuk {
                    cpu,
                    ram,
                    disk,
                    istek,
                }) => {
                    self.kritik_yuk = true;
                    // Liste kütüphanenin metniyle sohbette gösterilir; «evet» yalnız bu
                    // gösterilen isteğe bağlanabilir (ADR-0012 §2).
                    let uyari = match istek.as_ref().and_then(OnayIstegi::sohbet_metni) {
                        Some(metin) => {
                            format!("[TÜRK Uyarısı]: sistemde yüksek yük tespit ettim. {metin} 🚨")
                        }
                        None => TURK_VEKIL_ADAYSIZ_MESAJ.to_string(),
                    };
                    self.vekil_sohbette_gosterilen = istek
                        .as_ref()
                        .filter(|i| i.sohbet_metni().is_some())
                        .map(OnayIstegi::kimlik);
                    self.vekil_istek = istek;
                    self.log_ekle(format!(
                        "🚨 YÜKSEK YÜK — CPU:{cpu:.0}% RAM:{ram:.0}% Disk:{disk:.0}%"
                    ));
                    self.vekil_uyarisini_kapat("yerine yenisi geldi");
                    {
                        let mut g = self.sohbet.lock().expect("sohbet");
                        self.vekil_sohbet_uyarisi = Some((g.len(), uyari.clone()));
                        g.push(("TÜRK".into(), uyari));
                    }
                    ctx.request_repaint();
                }
                Ok(VekilOlay::YukNormaleDondu) => {
                    if self.kritik_yuk {
                        self.kritik_yuk = false;
                        // Yük geçti: bekleyen öneri artık geçersiz; düşürülür, yürütülmez.
                        self.vekil_istek = None;
                        self.vekil_sohbette_gosterilen = None;
                        self.vekil_uyarisini_kapat(
                            "sistem yükü normale döndü, hiçbir süreç kapatılmadı",
                        );
                        self.log_ekle("▸ [TÜRK Vekil] Sistem yükü normale döndü.");
                        ctx.request_repaint();
                    }
                }
                Ok(VekilOlay::OptimizasyonTamamlandi { sonlandirilan }) => {
                    self.log_ekle(TURK_VEKIL_OPTIMIZE_MESAJ.trim());
                    if !sonlandirilan.is_empty() {
                        self.log_ekle(format!(
                            "▸ [TÜRK Vekil] Sonlandırılan süreçler: {}",
                            sonlandirilan.join(", ")
                        ));
                    }
                    ctx.request_repaint();
                }
                Err(tokio::sync::mpsc::error::TryRecvError::Empty) => break,
                Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => break,
            }
        }
    }

    /// Sohbetten Vekil komutları (kelime düzeyinde, bkz. `vekil_metin_karari`).
    /// Mesaj bir Vekil komutuysa onu uygular ve `true` döner; komut asistana ayrıca gitmez.
    fn vekil_komut_isle(&mut self, metin: &str) -> bool {
        use turk_sistem::otomasyon::{vekil_metin_karari, VekilMetinKarari};
        match vekil_metin_karari(metin) {
            VekilMetinKarari::OtonomAc => self.vekil_otonom_iste(),
            VekilMetinKarari::OtonomKapat => self.vekil_otonom_kapat(),
            VekilMetinKarari::OtonomAnlasilmadi => self.log_ekle(
                "▸ [TÜRK Vekil] Otonom mod komutu anlaşılmadı: «vekil otonom aç» ya da «vekil otonom kapat» yaz.",
            ),
            VekilMetinKarari::Yok => return false,
        }
        true
    }

    /// Sohbetteki son Vekil yük uyarısını yerinde günceller: liste artık geçerli değilse
    /// (yük geçti, onaylandı, reddedildi) uyarı biriken eski bir çağrı gibi durmaz.
    fn vekil_uyarisini_kapat(&mut self, sonuc: &str) {
        let Some((sira, metin)) = self.vekil_sohbet_uyarisi.take() else {
            return;
        };
        if let Ok(mut g) = self.sohbet.lock() {
            sohbet_uyarisini_kapat(&mut g, sira, &metin, sonuc);
        }
    }

    /// Sohbette «evet»: karar kütüphanede (`sohbet_onay_karari`). Mesaj onay olarak
    /// tüketildiyse (onaylandı ya da belirsiz olduğu için soruldu) `true`.
    fn sohbet_onayi_isle(&mut self, metin: &str) -> bool {
        use turk_sistem::otomasyon::{sohbet_onay_karari, SohbetKarari};
        let gosterilen: Vec<OnayKimligi> = self.vekil_sohbette_gosterilen.into_iter().collect();
        let bekleyen: Vec<OnayKimligi> = self
            .vekil_istek
            .as_ref()
            .map(OnayIstegi::kimlik)
            .into_iter()
            .collect();
        match sohbet_onay_karari(metin, &gosterilen, &bekleyen) {
            SohbetKarari::Onayla(kimlik) => {
                if self.vekil_istek.as_ref().map(OnayIstegi::kimlik) == Some(kimlik) {
                    self.vekil_sonlandirmayi_onayla(OnayKaynagi::Sohbet);
                }
                true
            }
            SohbetKarari::Belirsiz => {
                if let Ok(mut g) = self.sohbet.lock() {
                    g.push((
                        "TÜRK".into(),
                        "Birden fazla onay bekliyor; hangisini onayladığın belli değil, hiçbirini \
                         çalıştırmadım. Onayı ilgili pencereden ya da panelden ver."
                            .into(),
                    ));
                }
                true
            }
            SohbetKarari::Yok => false,
        }
    }

    /// Otonom yetki isteği kurulur ve onay penceresi açılır (zaten açıksa aynı istek kalır).
    fn vekil_otonom_iste(&mut self) {
        if self.vekil_otonom_istek.is_none() {
            self.vekil_otonom_istek = Some(SistemVekili::otonom_yetki_iste());
        }
    }

    /// Otonom penceresindeki karar. Onay yalnız pencerenin gösterdiği isteğe verilir.
    fn vekil_otonom_karari(&mut self, onay: bool) {
        let Some(istek) = self.vekil_otonom_istek.take() else {
            return;
        };
        if !onay {
            istek.reddet(OnayKaynagi::Pencere, ISTEMCI);
            self.log_ekle("▸ [TÜRK Vekil] Otonom mod açılmadı.");
            return;
        }
        match istek.onayla(OnayKaynagi::Pencere, ISTEMCI) {
            Ok(onaylanmis) => {
                let _ = self.vekil_tx.try_send(VekilKomut::Yurut(onaylanmis));
                self.vekil_otonom_mod = true;
                self.log_ekle("▸ [TÜRK Vekil] Otonom mod AÇIK");
            }
            Err(e) => self.log_ekle(format!("✗ [TÜRK Vekil] {e}")),
        }
    }

    /// Otonom yetkiyi bırakır; yetki azaltmak onay gerektirmez.
    fn vekil_otonom_kapat(&mut self) {
        let _ = self.vekil_tx.try_send(VekilKomut::OtonomKapat);
        self.vekil_otonom_mod = false;
        self.log_ekle("▸ [TÜRK Vekil] Otonom mod KAPALI");
    }

    fn vekil_sonlandirmayi_onayla(&mut self, kaynak: OnayKaynagi) {
        self.vekil_sohbette_gosterilen = None;
        let Some(istek) = self.vekil_istek.take() else {
            return;
        };
        let adlar = istek
            .surecler()
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        match istek.onayla(kaynak, ISTEMCI) {
            Ok(onaylanmis) => {
                let _ = self.vekil_tx.try_send(VekilKomut::Yurut(onaylanmis));
                self.vekil_uyarisini_kapat(&format!("sonlandırma onaylandı ({adlar})"));
                self.log_ekle(format!("▸ [TÜRK Vekil] Sonlandırma onaylandı: {adlar}"));
            }
            Err(e) => self.log_ekle(format!("✗ [TÜRK Vekil] {e}")),
        }
    }

    fn vekil_sonlandirmayi_reddet(&mut self) {
        self.vekil_sohbette_gosterilen = None;
        if let Some(istek) = self.vekil_istek.take() {
            istek.reddet(OnayKaynagi::Pencere, ISTEMCI);
        }
        self.vekil_uyarisini_kapat("sonlandırma reddedildi, hiçbir süreç kapatılmadı");
        self.log_ekle("▸ [TÜRK Vekil] Sonlandırma reddedildi; hiçbir süreç kapatılmadı.");
    }

    fn kulak_etkinlestir(&mut self) -> bool {
        if self.kulak.is_some() {
            return true;
        }
        match Kulak::ac() {
            Ok(k) => {
                self.kulak = Some(k);
                self.log_ekle("▸ Mikrofon (Kulak) hazır — 🎙️ aktif.");
                true
            }
            Err(e) => {
                self.log_ekle(format!("▸ Mikrofon açılamadı: {e}"));
                false
            }
        }
    }

    fn ses_mikrofon_toggle(&mut self, ctx: &egui::Context) {
        if !self.kulak_etkinlestir() {
            return;
        }
        let Some(kulak) = self.kulak.clone() else {
            return;
        };

        if !self.ses_dinliyor {
            if kulak.kayit_baslat().is_err() {
                self.log_ekle("Kayıt başlatılamadı.");
                return;
            }
            if !whisper_hazir_mi() {
                self.log_ekle("Whisper kurulu degil — .\\scripts\\whisper-kur.ps1 calistirin.");
            }
            self.ses_dinliyor = true;
            self.log_ekle("🎙️ Dinleniyor — tekrar tıkla");
            ctx.request_repaint();
            return;
        }

        self.ses_dinliyor = false;
        self.ses_ceviriyor = true;
        self.log_ekle("🎙️ Whisper işleniyor...");

        let (tx, rx) = mpsc::channel();
        self.ses_rx = Some(rx);

        thread::Builder::new()
            .name("turk-whisper".into())
            .spawn(move || {
                let sonuc = match kulak.kayit_durdur() {
                    Ok(kayit) => konusmayi_metne_cevir(&kayit.ornekler, kayit.ornekleme_hz)
                        .map(|m| SesSinyal::Metin { metin: m }),
                    Err(e) => Ok(SesSinyal::Hata(e)),
                };
                match sonuc {
                    Ok(sinyal) => {
                        let _ = tx.send(sinyal);
                    }
                    Err(e) => {
                        let _ = tx.send(SesSinyal::Hata(e));
                    }
                }
            })
            .expect("whisper thread");

        ctx.request_repaint();
    }

    fn ses_metni_isle(&mut self, metin: String, ctx: &egui::Context) {
        let metin = metin.trim().to_string();
        if metin.is_empty() {
            return;
        }
        self.girdi = metin.clone();
        self.log_ekle(format!("🎙️ «{metin}»"));

        {
            let mut gecmis = self.sohbet.lock().expect("sohbet kilidi");
            gecmis.push(("Sen".into(), format!("🎙️ {metin}")));
        }

        if self.turk_dusunuyor {
            self.log_ekle(format!(
                "⏳ Kuyruğa alındı ({}): {metin}",
                self.bekleyen_komutlar.len() + 1
            ));
            self.bekleyen_komutlar.push_back(metin);
        } else {
            self.turk_komut_baslat(metin);
        }
        ctx.request_repaint();
    }

    fn ses_guncelle(&mut self, ctx: &egui::Context) {
        let mut bitti = false;
        if let Some(rx) = self.ses_rx.as_ref() {
            if let Ok(msg) = rx.try_recv() {
                match msg {
                    SesSinyal::Metin { metin } => {
                        self.ses_metni_isle(metin, ctx);
                    }
                    SesSinyal::Hata(e) => {
                        self.log_ekle(format!("🎙️ Hata: {e}"));
                        {
                            let mut g = self.sohbet.lock().expect("sohbet");
                            g.push(("TÜRK".into(), format!("[Ses] {e}")));
                        }
                    }
                }
                bitti = true;
            }
        }
        if bitti {
            self.ses_ceviriyor = false;
            self.ses_rx = None;
            ctx.request_repaint();
        }
    }

    fn turk_gonder(&mut self) {
        let metin = self.girdi.trim().to_string();
        if metin.is_empty() {
            return;
        }
        if self.komut_gecmisi.back().map(|s| s.as_str()) != Some(metin.as_str()) {
            self.komut_gecmisi.push_back(metin.clone());
            if self.komut_gecmisi.len() > 50 {
                self.komut_gecmisi.pop_front();
            }
        }
        self.komut_gecmis_idx = None;
        self.girdi.clear();

        {
            let mut gecmis = self.sohbet.lock().expect("sohbet kilidi");
            gecmis.push(("Sen".into(), metin.clone()));
        }

        if rehber::rehber_komutu_mu(&metin) {
            self.alana_git(Alan::Rehber);
        }

        if self.sohbet_onayi_isle(&metin) {
            // Onay olarak tüketilen mesaj asistana ayrıca gönderilmez (ADR-0012 §2).
            return;
        }

        if self.vekil_komut_isle(&metin) {
            return;
        }

        if self.turk_dusunuyor {
            self.bekleyen_komutlar.push_back(metin.clone());
            let sira = self.bekleyen_komutlar.len();
            self.log_ekle(format!("⏳ Kuyruk ({sira}): {metin}"));
            return;
        }

        self.turk_komut_baslat(metin);
    }

    fn turk_komut_baslat(&mut self, metin: String) {
        self.log_ekle(format!("→ {metin}"));
        self.turk_is_baslat(TurkIs::Mesaj(metin));
    }

    /// Onay penceresindeki «Onayla»: bekleyen işlemi arka planda çalıştırır.
    fn onay_ver(&mut self, kimlik: OnayKimligi) {
        self.onay_bekleyen = None;
        self.log_ekle("✓ Onaylandı — işlem çalıştırılıyor.");
        self.turk_is_baslat(TurkIs::Onayla(kimlik));
    }

    /// Onay penceresindeki «Reddet»: hiçbir şey çalıştırılmaz.
    fn onay_reddet(&mut self, kimlik: OnayKimligi) {
        self.onay_bekleyen = None;
        let yanit = self
            .turk_sistem
            .lock()
            .ok()
            .and_then(|mut m| m.reddet(kimlik, OnayKaynagi::Pencere, ISTEMCI));
        if let Some(y) = yanit {
            if let Ok(mut g) = self.sohbet.lock() {
                g.push(("TÜRK".into(), y));
            }
        }
        self.log_ekle("✗ Reddedildi — işlem çalıştırılmadı.");
    }

    fn turk_is_baslat(&mut self, is: TurkIs) {
        self.turk_dusunuyor = true;
        self.zincir_muhur = None;

        let (tx, rx) = mpsc::channel();
        self.turk_rx = Some(rx);

        let sohbet = Arc::clone(&self.sohbet);
        let turk_sistem = Arc::clone(&self.turk_sistem);

        thread::Builder::new()
            .name("turk-asistan".into())
            .spawn(move || {
                let (sonuc, onay) = {
                    let mut motor = turk_sistem.lock().expect("turk_sistem kilidi");
                    let sonuc = match &is {
                        TurkIs::Mesaj(metin) => motor.mesaj_isle(metin),
                        TurkIs::Onayla(kimlik) => {
                            motor.onayla(*kimlik, OnayKaynagi::Pencere, ISTEMCI)
                        }
                    };
                    (sonuc, motor.bekleyen_onay())
                };
                match sonuc {
                    Ok(yanit) => {
                        let zincir_loglari: Vec<String> = yanit
                            .lines()
                            .filter(|l| {
                                let t = l.trim();
                                t.contains("[ZİNCİR]") || t.starts_with("[Plan:")
                            })
                            .map(|l| l.trim().to_string())
                            .collect();
                        let zincir_basarili = yanit.contains("operasyon zinciri başarıyla");
                        let semantik = turk_sistem
                            .lock()
                            .map(|m| m.semantik_son_hatirlanan())
                            .unwrap_or_default();
                        if let Ok(mut g) = sohbet.lock() {
                            g.push(("TÜRK".into(), yanit));
                        }
                        let _ = tx.send(TurkSinyal::Tamamlandi {
                            zincir_loglari,
                            alper_basarili: zincir_basarili,
                            semantik,
                            onay,
                        });
                    }
                    Err(e) => {
                        if let Ok(mut g) = sohbet.lock() {
                            g.push(("TÜRK".into(), format!("Hata: {e}")));
                        }
                        let _ = tx.send(TurkSinyal::Hata(e.to_string()));
                    }
                }
            })
            .expect("asistan thread");
    }

    fn egitim_guncelle(&mut self, ctx: &egui::Context) {
        let (yenile, loglar) = self.studyo.guncelle();
        for satir in loglar {
            self.log_ekle(satir);
        }
        self.son_betigi_hatirla();
        if yenile {
            ctx.request_repaint();
        }
    }

    /// Stüdyoda açık betiğin yolu değiştiyse bir sonraki açılış için hatırlanır.
    fn son_betigi_hatirla(&mut self) {
        if self.ayarlar.son_betik != self.studyo.yol {
            self.ayarlar.son_betik = self.studyo.yol.clone();
            self.ayarlari_kaydet();
        }
    }

    /// Pencere kapatılmak istendiğinde kaydedilmemiş betik varsa sorar.
    fn kapanisi_denetle(&mut self, ctx: &egui::Context) {
        if !ctx.input(|i| i.viewport().close_requested()) {
            return;
        }
        if self.studyo.degisti() && !self.kapanisa_izin {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            self.kapanis_onayi = true;
            self.alana_git(Alan::Egitim);
        } else {
            // Pencere kapanıyor: arka planda eğitim süreci kalmasın
            self.studyo.kapanirken();
        }
    }

    fn ajans_gunlugu_cikar(&mut self, yanit: &str) {
        for satir in yanit.lines() {
            let t = satir.trim();
            if t.starts_with("▸ [KOD]")
                || t.starts_with("✓ [KOD]")
                || t.starts_with("▸ [DERLE]")
                || t.starts_with("✓ [DERLE]")
                || t.starts_with("✗ [DERLE]")
                || t.starts_with("▸ [REFAKTÖR]")
                || t.starts_with("✓ [REFAKTÖR]")
                || t.contains("[ZİNCİR]")
                || t.starts_with("[Plan:")
                || t.contains("[TÜRK Vekil]")
            {
                self.log_ekle(t);
            }
        }
    }

    fn turk_guncelle(&mut self, ctx: &egui::Context) {
        let mut bitti = false;
        let mut log_satirlari: Vec<String> = Vec::new();
        let mut son_yanit: Option<String> = None;
        let mut alper_basarili = false;

        if let Some(rx) = self.turk_rx.as_ref() {
            while let Ok(msg) = rx.try_recv() {
                match msg {
                    TurkSinyal::Tamamlandi {
                        zincir_loglari,
                        alper_basarili: alper_ok,
                        semantik,
                        onay,
                    } => {
                        // Aynı istek için her mesajda yeniden yazılmaz; yalnız yeni istekte.
                        let yeni_istek = onay.as_ref().map(|(k, _)| *k);
                        let gosterilen = self
                            .onay_bekleyen
                            .as_ref()
                            .and_then(ekranlar::OnayGorunumu::kimlik);
                        if yeni_istek.is_some() && yeni_istek != gosterilen {
                            log_satirlari.push("⚠ Onay bekleniyor — onay penceresine bak.".into());
                        }
                        self.onay_bekleyen =
                            onay.map(|(kimlik, p)| ekranlar::OnayGorunumu::yeni(kimlik, p));
                        for z in &zincir_loglari {
                            log_satirlari.push(z.clone());
                        }
                        alper_basarili = alper_ok;
                        self.semantik_bellek = semantik;
                        if let Ok(g) = self.sohbet.lock() {
                            if let Some((_, son)) = g.last() {
                                son_yanit = Some(son.clone());
                                log_satirlari
                                    .push(format!("← {}", son.lines().next().unwrap_or("")));
                            }
                        }
                    }
                    TurkSinyal::Hata(e) => {
                        log_satirlari.push(format!("HATA: {e}"));
                    }
                }
                bitti = true;
            }
        }

        for satir in log_satirlari {
            self.log_ekle(satir);
        }

        if let Some(yanit) = son_yanit {
            self.ajans_gunlugu_cikar(&yanit);
        }

        if alper_basarili {
            self.zincir_muhur = Some(ZINCIR_MUHUR_METIN.into());
        }

        if bitti {
            self.turk_dusunuyor = false;
            self.turk_rx = None;
            ctx.request_repaint();

            if let Some(siradaki) = self.bekleyen_komutlar.pop_front() {
                self.turk_komut_baslat(siradaki);
            }
        }
    }
}

/// Ekranlar arası geçiş, tema, ölçek ve komut paleti eylemleri.
impl TurkSistemGui {
    fn alana_git(&mut self, alan: Alan) {
        self.alan = alan;
        if alan == Alan::Notlar || alan == Alan::AnaSayfa {
            // Ekran açılınca not listesi hemen tazelensin.
            self.notlar_okundu = None;
        }
        if self.ayarlar.son_alan != alan {
            self.ayarlar.son_alan = alan;
            self.ayarlari_kaydet();
        }
    }

    fn ayarlari_kaydet(&mut self) {
        self.ayar_hatasi = self.ayarlar.kaydet().err();
    }

    fn tema_ayarla(&mut self, ctx: &egui::Context, tema: tasarim::TemaTuru) {
        self.ayarlar.tema = tema;
        self.renk = tasarim::renkler(tema);
        tasarim::uygula(ctx, tema);
        self.ayarlari_kaydet();
    }

    fn olcek_uygula(&mut self, ctx: &egui::Context) {
        self.ayarlar = self.ayarlar.clone().duzelt();
        ctx.set_zoom_factor(self.ayarlar.olcek);
        self.uygulanan_olcek = self.ayarlar.olcek;
        self.ayarlari_kaydet();
    }

    /// Ctrl + / Ctrl − ile değişen yakınlaştırmayı ayarlara yazar (sınırlar içinde).
    fn olcek_esitle(&mut self, ctx: &egui::Context) {
        let z = ctx.zoom_factor();
        if (z - self.uygulanan_olcek).abs() > 0.001 {
            self.ayarlar.olcek = z;
            self.olcek_uygula(ctx);
        }
    }

    fn asistan_paneli_degistir(&mut self) {
        self.ayarlar.asistan_paneli = !self.ayarlar.asistan_paneli;
        self.ayarlari_kaydet();
    }

    /// Asistanın görünür olup olmadığı (Asistan ekranı ya da sağ panel).
    fn asistan_gorunur(&self) -> bool {
        self.alan == Alan::Asistan || self.ayarlar.asistan_paneli
    }

    /// Metni komut kutusuna koyar ve kutuya odaklanır; asistan kapalıysa açar.
    fn komut_hazirla(&mut self, metin: &str) {
        self.girdi = metin.to_string();
        self.komut_odak_iste = true;
        if !self.asistan_gorunur() {
            self.asistan_paneli_degistir();
        }
    }

    /// Onay istemeyen bir komutu doğrudan gönderir (hızlı eylemler).
    fn komut_gonder(&mut self, metin: &str) {
        self.girdi = metin.to_string();
        if !self.asistan_gorunur() {
            self.asistan_paneli_degistir();
        }
        self.turk_gonder();
    }

    fn turu_baslat(&mut self) {
        // Tur sağ paneli ve komut kutusunu da gösterir: ikisi de görünür olmalı.
        if self.alan == Alan::Asistan {
            self.alana_git(Alan::AnaSayfa);
        }
        if !self.ayarlar.asistan_paneli {
            self.asistan_paneli_degistir();
        }
        self.tur_adim = Some(0);
    }

    fn vekil_otonom_degistir(&mut self) {
        if self.vekil_otonom_mod {
            self.vekil_otonom_kapat();
        } else {
            // Açmak onay ister
            self.vekil_otonom_iste();
        }
    }

    fn palet_ac(&mut self) {
        self.palet_acik = true;
        self.palet_sorgu.clear();
        self.palet_secim = 0;
    }

    fn palet_eylemi_uygula(&mut self, ctx: &egui::Context, eylem: palet::PaletEylemi) {
        use palet::PaletEylemi as E;
        self.palet_acik = false;
        match eylem {
            E::AlanaGit(a) => self.alana_git(a),
            E::KomutDoldur(k) => self.komut_hazirla(k),
            E::ModelSec(id) => {
                self.studyo.zoo_ac(id);
                self.alana_git(Alan::Egitim);
            }
            E::EgitimBaslat => {
                self.alana_git(Alan::Egitim);
                self.studyo.calistir(false);
            }
            E::TemaDegistir => self.tema_ayarla(ctx, self.ayarlar.tema.diger()),
            E::AsistanPaneli => self.asistan_paneli_degistir(),
            E::TuruBaslat => self.turu_baslat(),
            E::VekilOtonom => self.vekil_otonom_degistir(),
            E::AsistanaSor(metin) => self.komut_gonder(&metin),
        }
    }

    /// Her ekranda geçerli kısayollar: Ctrl+K palet, Ctrl+J asistan, Ctrl+1…7 ekranlar.
    fn kisayollar(&mut self, ctx: &egui::Context) {
        use egui::{Key, Modifiers};
        if ctx.input_mut(|i| i.consume_key(Modifiers::COMMAND, Key::K)) {
            if self.palet_acik {
                self.palet_acik = false;
            } else {
                self.palet_ac();
            }
        }
        if ctx.input_mut(|i| i.consume_key(Modifiers::COMMAND, Key::J)) {
            self.asistan_paneli_degistir();
        }
        const RAKAMLAR: [Key; 7] = [
            Key::Num1,
            Key::Num2,
            Key::Num3,
            Key::Num4,
            Key::Num5,
            Key::Num6,
            Key::Num7,
        ];
        for (i, tus) in RAKAMLAR.into_iter().enumerate() {
            if ctx.input_mut(|inp| inp.consume_key(Modifiers::COMMAND, tus)) {
                if let Some(a) = Alan::siradan(i + 1) {
                    self.alana_git(a);
                }
            }
        }

        // Eğitim Stüdyosu: Ctrl+S kaydet, Ctrl+Shift+S farklı kaydet, Ctrl+O aç,
        // Ctrl+Enter ya da F5 çalıştır, Shift+F5 denetle
        if self.alan == Alan::Egitim && !self.palet_acik {
            let kisayol = |m, k| ctx.input_mut(|i| i.consume_key(m, k));
            if kisayol(Modifiers::COMMAND | Modifiers::SHIFT, Key::S) {
                self.studyo.kaydet(true);
                self.son_betigi_hatirla();
            } else if kisayol(Modifiers::COMMAND, Key::S) {
                self.studyo.kaydet(false);
                self.son_betigi_hatirla();
            }
            if kisayol(Modifiers::COMMAND, Key::O) {
                self.studyo.dosya_ac_diyalogu();
                self.son_betigi_hatirla();
            }
            if kisayol(Modifiers::SHIFT, Key::F5) {
                self.studyo.calistir(true);
            } else if kisayol(Modifiers::COMMAND, Key::Enter) || kisayol(Modifiers::NONE, Key::F5) {
                self.studyo.calistir(false);
            }
        }
    }

    /// Not listesini en çok `NOT_YENILEME_ARALIGI`'nda bir diskten okur.
    fn notlari_tazele(&mut self) {
        if self
            .notlar_okundu
            .is_none_or(|t| t.elapsed() >= NOT_YENILEME_ARALIGI)
        {
            self.notlar = notlar::notlari_listele(200);
            self.notlar_okundu = Some(Instant::now());
        }
    }

    /// Her karede yalnız arka plan ölçümünün son değerini kopyalar; ölçüm burada yapılmaz.
    fn telemetri_guncelle(&mut self) {
        let ornek = match self.telemetri.lock() {
            Ok(o) => o.clone(),
            Err(_) => return,
        };
        self.ram_toplam_gb = ornek.ram_toplam_gb;
        self.ram_kullanim_gb = ornek.ram_gb;
        self.ram_kullanim_oran = ornek.ram_oran;
        self.cpu_kullanim = ornek.cpu_oran;
        self.disk_io.okuma_mbps = ornek.okuma_mbps;
        self.disk_io.yazma_mbps = ornek.yazma_mbps;
        self.disk_kullanim_oran = ornek.disk_oran;
        if let Some(u) = ornek.uptime {
            self.uptime_metin = u;
        }

        if self.vekil_otonom_mod && self.vekil_sonraki_tarama_kalan() <= 0.0 {
            self.vekil_son_tarama = Instant::now();
        }
    }
}

impl eframe::App for TurkSistemGui {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = &ui.ctx().clone();
        let dt = ctx.input(|i| i.unstable_dt).min(0.05);
        self.anim_zaman += dt;
        if self.ses_dinliyor {
            self.ses_seviye = (0.35 + (self.anim_zaman * 5.5).sin().abs() * 0.45).clamp(0.1, 0.95);
        } else {
            self.ses_seviye = (self.ses_seviye * 0.9).max(0.0);
        }

        let rezonans = if self.otonom_rezonans_aktif() {
            1.4
        } else {
            1.0
        };
        self.dalga_fazi += dt * 2.8 * self.dalga_hiz_carpani() * rezonans;

        self.telemetri_guncelle();
        self.egitim_guncelle(ctx);
        self.turk_guncelle(ctx);
        self.ses_guncelle(ctx);
        self.vekil_guncelle(ctx);
        if matches!(self.alan, Alan::Notlar | Alan::AnaSayfa) {
            self.notlari_tazele();
        }
        self.kisayollar(ctx);
        self.olcek_esitle(ctx);
        self.kapanisi_denetle(ctx);

        let odakta = ctx.input(|i| i.focused);
        ctx.request_repaint_after(cizim_araligi(self.animasyon_gorunur(), odakta));

        self.ekran_ciz(ui, ctx);
    }
}

/// Kokpit önceden hep saniyede ~60 kare çiziyordu. Windows'ta işlemci %100'deyken bu Kokpit'e
/// makinenin ~%12'sine mal oluyordu (debug derleme). Artık 60 kare yalnız hareket görünürken ve
/// pencere odaktayken çiziliyor.
fn cizim_araligi(animasyon_gorunur: bool, odakta: bool) -> Duration {
    if animasyon_gorunur && odakta {
        ANIMASYON_ARALIGI
    } else {
        BOSTA_CIZIM_ARALIGI
    }
}

fn ana_disk_yuzdesi() -> Option<f32> {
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
                ((total - d.available_space()) as f32 / total as f32).clamp(0.0, 1.0)
            } else {
                0.0
            }
        })
}

/// `sira`daki mesaj hâlâ gösterilen uyarıysa yerine kapanış notunu yazar. Sohbet arada
/// temizlenmiş ya da kaymışsa başka bir mesaj ezilmez; `true` yalnız güncellemede.
fn sohbet_uyarisini_kapat(
    sohbet: &mut [(String, String)],
    sira: usize,
    metin: &str,
    sonuc: &str,
) -> bool {
    match sohbet.get_mut(sira).filter(|(_, m)| m == metin) {
        Some((_, eski)) => {
            *eski = format!("[TÜRK Vekil] Yük uyarısı kapandı: {sonuc}.");
            true
        }
        None => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Hareket yokken ya da pencere arka plandayken saniyede 60 kare çizilmez.
    #[test]
    fn hareket_yokken_seyrek_cizilir() {
        assert_eq!(cizim_araligi(true, true), ANIMASYON_ARALIGI);
        assert_eq!(cizim_araligi(false, true), BOSTA_CIZIM_ARALIGI);
        assert_eq!(
            cizim_araligi(true, false),
            BOSTA_CIZIM_ARALIGI,
            "arka plandaki pencere"
        );
        assert_eq!(
            BOSTA_CIZIM_ARALIGI, TELEMETRI_ADIMI,
            "değerler her örnekte ekrana gelir"
        );
    }

    /// Ölçümler arka planda yapılır: arayüz hiçbir ölçüm yapmadan dolu bir örnek okur.
    #[test]
    fn telemetri_arka_planda_dolar() {
        let paylasim = telemetri_baslat();
        let bitis = Instant::now() + Duration::from_secs(5);
        let ornek = loop {
            let o = paylasim.lock().unwrap().clone();
            if (o.ram_toplam_gb > 0.0 && o.uptime.is_some()) || Instant::now() > bitis {
                break o;
            }
            thread::sleep(Duration::from_millis(50));
        };
        assert!(ornek.ram_toplam_gb > 0.0, "{ornek:?}");
        assert!((0.0..=1.0).contains(&ornek.ram_oran), "{ornek:?}");
        assert!(ornek.uptime.is_some(), "{ornek:?}");
    }

    #[test]
    fn eski_yuk_uyarisi_yerinde_kapanir() {
        let uyari = "[TÜRK Vekil] Yük kritik: ...".to_string();
        let mut sohbet = vec![
            ("Sen".to_string(), "merhaba".to_string()),
            ("TÜRK".to_string(), uyari.clone()),
        ];
        assert!(sohbet_uyarisini_kapat(
            &mut sohbet,
            1,
            &uyari,
            "sistem yükü normale döndü"
        ));
        assert_eq!(
            sohbet[1].1,
            "[TÜRK Vekil] Yük uyarısı kapandı: sistem yükü normale döndü."
        );
        // İkinci kez (artık metin değişti) ve kaymış/temizlenmiş sohbette hiçbir şey ezilmez.
        assert!(!sohbet_uyarisini_kapat(&mut sohbet, 1, &uyari, "x"));
        assert!(!sohbet_uyarisini_kapat(&mut sohbet, 0, &uyari, "x"));
        assert!(!sohbet_uyarisini_kapat(&mut sohbet, 9, &uyari, "x"));
        assert_eq!(sohbet[0].1, "merhaba");
    }
}
