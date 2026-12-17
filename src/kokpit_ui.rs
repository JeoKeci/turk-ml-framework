//! Göktürk Kokpit — yazı tipleri, simge, açılış ekranı ve komut yardımcıları.
//!
//! Renkler burada değil, `turk_sistem::arayuz::tasarim`ta: her çizim geçerli
//! temanın renklerini parametre olarak alır.

use eframe::egui;
use std::time::{Duration, Instant};

pub const SPLASH_SURESI: Duration = Duration::from_millis(600);
pub const VEKIL_TARAMA_SURE: Duration = Duration::from_secs(5);

pub const TURK_TAMGA: &str = "𐱅𐰇𐰼𐰰";

/// egui LTR painter — ekranda 𐱅𐰇𐰼𐰰 (T→K) soldan sağa görünsün
pub const TURK_TAMGA_GOSTER: &str = "𐰰𐰼𐰇𐱅";

/// Metindeki TÜRK tamgasını ekran sırasına çevirir
pub fn turk_tamga_duzelt(metin: &str) -> String {
    metin.replace(TURK_TAMGA, TURK_TAMGA_GOSTER)
}

/// Pencere simgesi (Göktürk tamga, çoklu çözünürlük)
pub fn pencere_simgesi() -> egui::IconData {
    eframe::icon_data::from_png_bytes(include_bytes!("../assets/icons/turk_tamga_256.png"))
        .expect("turk_tamga ikon PNG")
}

pub const BILINEN_KOMUTLAR: &[&str] = &[
    "sistem durumu",
    "not al",
    "cargo check",
    "proje refaktör",
    "proje refaktor",
    "dosya listele",
    "vekil otonom aç",
    "vekil otonom kapat",
    "evet optimize et",
];

#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub enum LogFiltre {
    #[default]
    Tum,
    Vekil,
    Derle,
    Sohbet,
}

pub fn renk_lerp(a: egui::Color32, b: egui::Color32, t: f32) -> egui::Color32 {
    let t = t.clamp(0.0, 1.0);
    egui::Color32::from_rgb(
        (a.r() as f32 + (b.r() as f32 - a.r() as f32) * t) as u8,
        (a.g() as f32 + (b.g() as f32 - a.g() as f32) * t) as u8,
        (a.b() as f32 + (b.b() as f32 - a.b() as f32) * t) as u8,
    )
}

pub fn fontlari_yukle(ctx: &egui::Context) {
    let mut fonts = egui::FontDefinitions::default();

    // Windows'ta arayüz metni Segoe UI, kod ve günlükler Consolas ile yazılır.
    // Eş aralıklı aileye orantılı yazı tipi konmaz: tablolar ve günlük hizası bozulur.
    #[cfg(windows)]
    {
        if let Ok(windir) = std::env::var("WINDIR") {
            for (ad, dosya, aile) in [
                ("segoe_ui", "segoeui.ttf", egui::FontFamily::Proportional),
                ("consolas", "consola.ttf", egui::FontFamily::Monospace),
            ] {
                if let Ok(bytes) = std::fs::read(format!(r"{windir}\Fonts\{dosya}")) {
                    fonts.font_data.insert(
                        ad.to_owned(),
                        std::sync::Arc::new(egui::FontData::from_owned(bytes)),
                    );
                    if let Some(list) = fonts.families.get_mut(&aile) {
                        list.insert(0, ad.to_owned());
                    }
                }
            }
        }
    }

    fonts.font_data.insert(
        "gokturk".to_owned(),
        std::sync::Arc::new(egui::FontData::from_static(include_bytes!(
            "../assets/fonts/NotoSansOldTurkic-Regular.ttf"
        ))),
    );
    for family in [egui::FontFamily::Proportional, egui::FontFamily::Monospace] {
        fonts
            .families
            .entry(family)
            .or_default()
            .push("gokturk".to_owned());
    }
    ctx.set_fonts(fonts);
}

pub fn gokturk_tamga_filigrani(
    painter: &egui::Painter,
    rect: egui::Rect,
    anim: f32,
    otonom: bool,
    renk: egui::Color32,
) {
    let base = if otonom { 0.04 } else { 0.035 };
    let pulse = if otonom {
        base + (anim * 1.2).sin().abs() * 0.045
    } else {
        base + (anim * 0.35).sin().abs() * 0.012
    };
    painter.text(
        rect.center(),
        egui::Align2::CENTER_CENTER,
        TURK_TAMGA_GOSTER,
        egui::FontId::proportional((rect.height() * 0.8).min(148.0)),
        renk.linear_multiply(pulse),
    );
}

pub fn vu_metre_ciz(
    ui: &mut egui::Ui,
    seviye: f32,
    anim: f32,
    renk: egui::Color32,
    iz: egui::Color32,
) {
    let w = ui.available_width().min(120.0);
    let (rect, _) = ui.allocate_exact_size(egui::vec2(w, 10.0), egui::Sense::hover());
    let painter = ui.painter_at(rect);
    let cy = rect.center().y;
    painter.line_segment(
        [egui::pos2(rect.left(), cy), egui::pos2(rect.right(), cy)],
        egui::Stroke::new(0.5_f32, iz),
    );
    let s = (seviye + (anim * 8.0).sin().abs() * 0.08).clamp(0.05, 1.0);
    let x = rect.left() + rect.width() * s;
    painter.line_segment(
        [egui::pos2(rect.left(), cy), egui::pos2(x, cy)],
        egui::Stroke::new(1.5_f32, renk),
    );
    painter.circle_filled(egui::pos2(x, cy), 2.5, renk);
}

pub fn log_filtre_uygun(satir: &str, filtre: LogFiltre) -> bool {
    match filtre {
        LogFiltre::Tum => true,
        LogFiltre::Vekil => {
            satir.contains("[TÜRK Vekil]") || satir.contains("Vekil") || satir.contains('🚨')
        }
        LogFiltre::Derle => {
            satir.contains("[DERLE]")
                || satir.contains("[KOD]")
                || satir.contains("[REFAKTÖR]")
                || satir.contains("[ZİNCİR]")
                || satir.starts_with("[Plan:")
                || satir.contains("Eğitim")
                || satir.contains("Epoch")
        }
        LogFiltre::Sohbet => {
            satir.contains('→')
                || satir.contains('←')
                || satir.contains('🎙')
                || satir.contains("Kuyruk")
                || satir.contains("operasyon zinciri")
        }
    }
}

pub fn tab_oneri(metin: &str) -> Option<String> {
    let t = metin.trim();
    if t.is_empty() {
        return None;
    }
    let lower = t.to_lowercase();
    BILINEN_KOMUTLAR
        .iter()
        .find(|k| k.starts_with(&lower) && k.len() > lower.len())
        .map(|k| k.to_string())
}

pub fn komut_satir_sayisi(metin: &str) -> usize {
    metin.lines().count().clamp(1, 4)
}

pub fn splash_ciz(
    ctx: &egui::Context,
    baslangic: Instant,
    anim: f32,
    zemin: egui::Color32,
    vurgu: egui::Color32,
    soluk: egui::Color32,
) {
    let gecen = baslangic.elapsed().as_secs_f32();
    let sure = SPLASH_SURESI.as_secs_f32();
    if gecen >= sure {
        return;
    }
    let alpha = if gecen > sure * 0.55 {
        1.0 - ((gecen - sure * 0.55) / (sure * 0.45)).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let ekran = ctx.content_rect();
    let painter = ctx.layer_painter(egui::LayerId::new(
        egui::Order::Foreground,
        egui::Id::unique("turk_splash"),
    ));
    painter.rect_filled(ekran, 0.0, zemin.gamma_multiply(alpha));
    let pulse = 0.55 + (anim * 2.0).sin() * 0.15;
    painter.text(
        ekran.center(),
        egui::Align2::CENTER_CENTER,
        TURK_TAMGA_GOSTER,
        egui::FontId::proportional(112.0),
        vurgu.linear_multiply(pulse * alpha),
    );
    painter.text(
        ekran.center() + egui::vec2(0.0, 80.0),
        egui::Align2::CENTER_CENTER,
        "GÖKTÜRK KOKPİT",
        egui::FontId::proportional(16.0),
        soluk.linear_multiply(alpha),
    );
}
