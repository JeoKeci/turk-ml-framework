#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

//! TÜRK Göktürk Kokpit — masaüstü uygulaması.
//!
//! Bu dosya uygulamanın durumunu ve arka plan işlerini (eğitim, asistan, ses,
//! Vekil) yönetir. Ekranlar `ekranlar.rs`'te, tasarım dili ve palet
//! `turk_sistem::arayuz`'dadır.

mod ekranlar;
#[path = "../../../src/kokpit_ui.rs"]
mod kokpit_ui;

use chrono::Local;
use eframe::egui;
use kokpit_ui::{fontlari_yukle, pencere_simgesi, renk_lerp, LogFiltre, VEKIL_TARAMA_SURE};
use std::collections::VecDeque;
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};
use sysinfo::{Disks, MemoryRefreshKind, ProcessRefreshKind, RefreshKind, System};
use turk::{EgitimIlerleme, TurkDil};
use turk_sistem::arayuz::{palet, tasarim, Alan, Ayarlar, PaletOgesi, Renkler};
use turk_sistem::otomasyon::notlar::{self, HafizaEslesme};
use turk_sistem::rehber::{self, TurHedefi};
use turk_sistem::{
    cpu_kullanim_guncelle, konusmayi_metne_cevir, whisper_hazir_mi, Kulak, SesSinyal, SistemVekili,
    TurkSistem, VekilKomut, VekilOlay, TURK_VEKIL_OPTIMIZE_MESAJ, TURK_VEKIL_UYARI_MESAJ,
};

const ZINCIR_MUHUR_METIN: &str =
    "✓ Çoklu operasyon zinciri başarıyla kararlı sonuca ulaştırıldı, hazır!";

const CPU_OLCUM_ARALIGI: Duration = Duration::from_millis(1000);
const DISK_IO_ARALIGI: Duration = Duration::from_millis(1000);
const ANIMASYON_ARALIGI: Duration = Duration::from_millis(16);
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
    Onayla,
}

enum TurkSinyal {
    Tamamlandi {
        zincir_loglari: Vec<String>,
        alper_basarili: bool,
        semantik: Vec<String>,
        /// Onay bekleyen işlemin satırları (onay penceresi açılır)
        onay: Option<Vec<String>>,
    },
    Hata(String),
}

struct TurkSistemGui {
    secili_model: String,
    csv_yolu: String,
    egitim_calisiyor: bool,
    toplam_epoch: usize,
    guncel_epoch: usize,
    epoch_ilerleme: f32,
    indeksleme_satir: usize,
    egitim_asamasi: bool,
    loss_gecmisi: Vec<f64>,
    val_loss_gecmisi: Vec<f64>,
    durum_mesaji: String,
    hata: Option<String>,
    egitim_rx: Option<Receiver<EgitimIlerleme>>,
    loglar: Vec<String>,

    sohbet: Arc<Mutex<Vec<(String, String)>>>,
    girdi: String,
    turk_dusunuyor: bool,
    bekleyen_komutlar: VecDeque<String>,
    turk_rx: Option<Receiver<TurkSinyal>>,
    dalga_fazi: f32,

    sistem_bilgisi: System,
    os_ad: String,
    cpu_kullanim: f32,
    ram_kullanim_oran: f32,
    ram_kullanim_gb: f32,
    ram_toplam_gb: f32,
    disk_kullanim_oran: Option<f32>,
    disk_io: DiskIoOlcum,
    uptime_metin: String,
    son_cpu_olcumu: Instant,
    son_disk_olcumu: Instant,

    // Sesli komut (STT)
    kulak: Option<Kulak>,
    ses_dinliyor: bool,
    ses_ceviriyor: bool,
    ses_rx: Option<Receiver<SesSinyal>>,

    // TÜRK proaktif vekil (tokio mpsc — çift yönlü)
    kritik_yuk: bool,
    vekil_onay_bekliyor: bool,
    /// Onaylanırsa sonlandırılacak süreçler (PID, ad)
    vekil_adaylari: Vec<(u32, String)>,
    vekil_otonom_mod: bool,
    /// Otonom modu açmadan önce gösterilen onay penceresi
    vekil_otonom_onay_penceresi: bool,
    /// Asistanın onay bekleyen işlemi (araç ya da zincir)
    onay_bekleyen: Option<Vec<String>>,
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
        let mut sistem_bilgisi = System::new_with_specifics(
            RefreshKind::new()
                .with_memory(MemoryRefreshKind::everything())
                .with_processes(ProcessRefreshKind::new().with_disk_usage()),
        );
        sistem_bilgisi.refresh_memory();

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
            secili_model: "xor".into(),
            csv_yolu: String::new(),
            egitim_calisiyor: false,
            toplam_epoch: 200,
            guncel_epoch: 0,
            epoch_ilerleme: 0.0,
            indeksleme_satir: 0,
            egitim_asamasi: false,
            loss_gecmisi: Vec::new(),
            val_loss_gecmisi: Vec::new(),
            durum_mesaji: "TÜRK Model Zoo hazır.".into(),
            hata: None,
            egitim_rx: None,
            loglar,
            sohbet,
            girdi: String::new(),
            turk_dusunuyor: false,
            bekleyen_komutlar: VecDeque::new(),
            turk_rx: None,
            dalga_fazi: 0.0,
            sistem_bilgisi,
            os_ad: System::name().unwrap_or_else(|| "Bilinmiyor".into()),
            cpu_kullanim: 0.0,
            ram_kullanim_oran: 0.0,
            ram_kullanim_gb: 0.0,
            ram_toplam_gb: 0.0,
            disk_kullanim_oran: None,
            disk_io: DiskIoOlcum::default(),
            uptime_metin: uptime_metni(),
            son_cpu_olcumu: Instant::now(),
            son_disk_olcumu: Instant::now(),
            kulak: None,
            ses_dinliyor: false,
            ses_ceviriyor: false,
            ses_rx: None,
            kritik_yuk: false,
            vekil_onay_bekliyor: false,
            vekil_otonom_mod: false,
            vekil_adaylari: Vec::new(),
            vekil_otonom_onay_penceresi: false,
            onay_bekleyen: None,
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
            tur_adim: if rehber::tur_goruldu_mu() {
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

    fn vekil_sonraki_tarama_kalan(&self) -> f32 {
        let gecen = self.vekil_son_tarama.elapsed().as_secs_f32();
        (VEKIL_TARAMA_SURE.as_secs_f32() - gecen).max(0.0)
    }

    fn mnist_modeli_mi(&self) -> bool {
        self.secili_model.starts_with("mnist")
    }

    fn egitimi_baslat(&mut self) {
        if self.egitim_calisiyor {
            return;
        }
        if self.mnist_modeli_mi() && self.csv_yolu.trim().is_empty() {
            self.hata = Some("MNIST için mnist_train.csv gerekli.".into());
            return;
        }

        self.hata = None;
        self.egitim_calisiyor = true;
        self.epoch_ilerleme = 0.0;
        self.guncel_epoch = 0;
        self.indeksleme_satir = 0;
        self.egitim_asamasi = false;
        self.loss_gecmisi.clear();
        self.val_loss_gecmisi.clear();
        self.durum_mesaji = format!("Eğitim: {}...", self.secili_model);
        self.log_ekle(format!("▸ Eğitim başlatıldı: {}", self.secili_model));

        let (tx, rx) = mpsc::channel();
        self.egitim_rx = Some(rx);
        let model_id = self.secili_model.clone();
        let csv = if self.mnist_modeli_mi() {
            Some(self.csv_yolu.clone())
        } else {
            None
        };

        thread::spawn(move || {
            let mut dil = TurkDil::new();
            dil.egitim_kanali_ayarla(tx.clone());
            if let Err(e) = dil.zoo_betik_calistir(&model_id, csv.as_deref()) {
                let _ = tx.send(EgitimIlerleme::Hata(e.to_string()));
            }
        });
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
        } else if self.egitim_calisiyor {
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
                    adaylar,
                }) => {
                    self.kritik_yuk = true;
                    self.vekil_onay_bekliyor = !adaylar.is_empty();
                    self.vekil_adaylari = adaylar;
                    self.log_ekle(format!(
                        "🚨 YÜKSEK YÜK — CPU:{cpu:.0}% RAM:{ram:.0}% Disk:{disk:.0}%"
                    ));
                    {
                        let mut g = self.sohbet.lock().expect("sohbet");
                        g.push(("TÜRK".into(), TURK_VEKIL_UYARI_MESAJ.into()));
                    }
                    ctx.request_repaint();
                }
                Ok(VekilOlay::YukNormaleDondu) => {
                    if self.kritik_yuk {
                        self.kritik_yuk = false;
                        self.vekil_onay_bekliyor = false;
                        self.vekil_adaylari.clear();
                        self.log_ekle("▸ Sistem yükü normale döndü.");
                        ctx.request_repaint();
                    }
                }
                Ok(VekilOlay::OptimizasyonTamamlandi { sonlandirilan }) => {
                    self.vekil_onay_bekliyor = false;
                    self.vekil_adaylari.clear();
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
    fn vekil_komut_isle(&mut self, metin: &str) {
        use turk_sistem::otomasyon::{vekil_metin_karari, VekilMetinKarari};
        match vekil_metin_karari(metin) {
            VekilMetinKarari::OtonomAc => {
                // Otonom mod onay sormadan süreç sonlandırır: önce onay penceresi
                self.vekil_otonom_onay_penceresi = true;
            }
            VekilMetinKarari::OtonomKapat => self.vekil_otonom_ayarla(false),
            VekilMetinKarari::OtonomAnlasilmadi => self.log_ekle(
                "▸ [TÜRK Vekil] Otonom mod komutu anlaşılmadı: «vekil otonom aç» ya da «vekil otonom kapat» yaz.",
            ),
            VekilMetinKarari::SonlandirmaOnayi if self.vekil_onay_bekliyor => {
                self.vekil_sonlandirmayi_onayla();
            }
            _ => {}
        }
    }

    fn vekil_otonom_ayarla(&mut self, aktif: bool) {
        self.vekil_otonom_mod = aktif;
        let _ = self.vekil_tx.try_send(VekilKomut::OtonomMod(aktif));
        self.log_ekle(format!(
            "▸ [TÜRK Vekil] Otonom mod {}",
            if aktif { "AÇIK" } else { "KAPALI" }
        ));
    }

    fn vekil_sonlandirmayi_onayla(&mut self) {
        let secili = std::mem::take(&mut self.vekil_adaylari);
        self.vekil_onay_bekliyor = false;
        let adlar = secili
            .iter()
            .map(|(pid, ad)| format!("{ad} (PID {pid})"))
            .collect::<Vec<_>>()
            .join(", ");
        let _ = self
            .vekil_tx
            .try_send(VekilKomut::OptimizasyonOnayla(secili));
        self.log_ekle(format!("▸ [TÜRK Vekil] Sonlandırma onaylandı: {adlar}"));
    }

    fn vekil_sonlandirmayi_reddet(&mut self) {
        self.vekil_adaylari.clear();
        self.vekil_onay_bekliyor = false;
        turk_sistem::otomasyon::guvenlik::denetim_kaydet("reddedildi", "vekil", "");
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

        self.vekil_komut_isle(&metin);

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
    fn onay_ver(&mut self) {
        self.onay_bekleyen = None;
        self.log_ekle("✓ Onaylandı — işlem çalıştırılıyor.");
        self.turk_is_baslat(TurkIs::Onayla);
    }

    /// Onay penceresindeki «Reddet»: hiçbir şey çalıştırılmaz.
    fn onay_reddet(&mut self) {
        self.onay_bekleyen = None;
        let yanit = self.turk_sistem.lock().ok().and_then(|mut m| m.reddet());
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
                        TurkIs::Onayla => motor.onayla(),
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
        let mut bitti = false;
        let mut yenile = false;
        let mut log_satirlari: Vec<String> = Vec::new();

        if let Some(rx) = self.egitim_rx.as_ref() {
            while let Ok(msg) = rx.try_recv() {
                match msg {
                    EgitimIlerleme::Indeksleme { satir } => {
                        self.indeksleme_satir = satir;
                        self.durum_mesaji = if satir == 0 {
                            "Doğrulama seti yükleniyor...".into()
                        } else {
                            format!("CSV indeksleniyor: {satir} satır")
                        };
                        yenile = true;
                    }
                    EgitimIlerleme::Durum { mesaj } => {
                        self.durum_mesaji = mesaj.clone();
                        log_satirlari.push(mesaj);
                        yenile = true;
                    }
                    EgitimIlerleme::Epoch {
                        epoch,
                        toplam,
                        train_loss,
                        val_loss,
                    } => {
                        self.egitim_asamasi = true;
                        self.toplam_epoch = toplam;
                        self.guncel_epoch = epoch;
                        self.epoch_ilerleme = epoch as f32 / toplam.max(1) as f32;
                        self.loss_gecmisi.push(train_loss);
                        if let Some(v) = val_loss {
                            self.val_loss_gecmisi.push(v);
                        }
                        let satir = format!("Epoch {epoch}/{toplam} loss={train_loss:.4}");
                        self.durum_mesaji = satir.clone();
                        log_satirlari.push(satir);
                        yenile = true;
                    }
                    EgitimIlerleme::Tamamlandi {
                        epoch_sayisi,
                        en_iyi_train,
                        en_iyi_val,
                    } => {
                        self.durum_mesaji = format!("Tamamlandı — {epoch_sayisi} epoch");
                        log_satirlari.push(format!(
                            "En iyi: loss={en_iyi_train:.6}{}",
                            en_iyi_val
                                .map(|v| format!(", val={v:.6}"))
                                .unwrap_or_default()
                        ));
                        self.epoch_ilerleme = 1.0;
                        self.guncel_epoch = epoch_sayisi;
                        bitti = true;
                        yenile = true;
                    }
                    EgitimIlerleme::Hata(e) => {
                        self.hata = Some(e.clone());
                        log_satirlari.push(format!("HATA: {e}"));
                        bitti = true;
                    }
                }
            }
        }

        for satir in log_satirlari {
            self.log_ekle(satir);
        }

        if bitti {
            self.egitim_calisiyor = false;
            self.egitim_rx = None;
        }
        if yenile {
            ctx.request_repaint();
        }
        if self.egitim_calisiyor {
            ctx.request_repaint_after(ANIMASYON_ARALIGI);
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
                        if onay.is_some() {
                            log_satirlari.push("⚠ Onay bekleniyor — onay penceresine bak.".into());
                        }
                        self.onay_bekleyen = onay;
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
            self.vekil_otonom_ayarla(false);
        } else {
            // Açmak onay ister
            self.vekil_otonom_onay_penceresi = true;
        }
    }

    fn model_sec(&mut self, id: &str) {
        if self.egitim_calisiyor {
            return;
        }
        self.secili_model = id.to_string();
        self.hata = None;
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
                self.model_sec(id);
                self.alana_git(Alan::Egitim);
            }
            E::EgitimBaslat => {
                self.alana_git(Alan::Egitim);
                self.egitimi_baslat();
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

    fn telemetri_guncelle(&mut self) {
        self.sistem_bilgisi.refresh_memory();
        let toplam_bytes = self.sistem_bilgisi.total_memory() as f64;
        let kullanilan_bytes = self.sistem_bilgisi.used_memory() as f64;
        if toplam_bytes > 0.0 {
            self.ram_toplam_gb = (toplam_bytes / (1024.0 * 1024.0 * 1024.0)) as f32;
            self.ram_kullanim_gb = (kullanilan_bytes / (1024.0 * 1024.0 * 1024.0)) as f32;
            self.ram_kullanim_oran = ((kullanilan_bytes / toplam_bytes) as f32).clamp(0.0, 1.0);
        }

        let cpu_yuku = cpu_kullanim_guncelle();
        self.cpu_kullanim = (cpu_yuku / 100.0).clamp(0.0, 1.0);
        if self.son_cpu_olcumu.elapsed() >= CPU_OLCUM_ARALIGI {
            self.son_cpu_olcumu = Instant::now();
            self.uptime_metin = uptime_metni();
        }

        disk_io_guncelle(&mut self.sistem_bilgisi, &mut self.disk_io);

        if self.son_disk_olcumu.elapsed() >= Duration::from_secs(2) {
            self.disk_kullanim_oran = ana_disk_yuzdesi();
            self.son_disk_olcumu = Instant::now();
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

        ctx.request_repaint_after(ANIMASYON_ARALIGI);

        self.ekran_ciz(ui, ctx);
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
