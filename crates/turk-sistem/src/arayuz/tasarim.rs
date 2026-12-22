//! Kokpit tasarım dili: renkler, yazı boyutları ve boşluklar tek yerde.
//!
//! Ekran kodu sabit renk kullanmaz; her rengi geçerli temanın [`Renkler`]
//! tablosundan alır. Böylece açık ve koyu tema aynı kodla çizilir. Testler, metin
//! renklerinin zemin üzerinde okunabilir (WCAG karşıtlık oranı) kaldığını denetler.

use eframe::egui::{self, Color32};
use serde::{Deserialize, Serialize};

/// Arayüz teması.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum TemaTuru {
    /// Göktürk koyu: lacivert zemin, turkuaz vurgu, tunç ikincil renk.
    #[default]
    Koyu,
    /// Açık: beyaz zemin, koyu turkuaz vurgu.
    Acik,
}

impl TemaTuru {
    pub fn ad(self) -> &'static str {
        match self {
            TemaTuru::Koyu => "Koyu (Göktürk)",
            TemaTuru::Acik => "Açık",
        }
    }

    pub fn diger(self) -> TemaTuru {
        match self {
            TemaTuru::Koyu => TemaTuru::Acik,
            TemaTuru::Acik => TemaTuru::Koyu,
        }
    }
}

/// Bir temanın renk tablosu. Adlar görevi anlatır, rengi değil.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Renkler {
    /// Pencere zemini.
    pub zemin: Color32,
    /// Kart, panel ve gezinme çubuğu yüzeyi.
    pub yuzey: Color32,
    /// Yüzeyin üstündeki katman: düğme, seçili satır, girdi kutusu çevresi.
    pub yuzey_ust: Color32,
    /// Metin kutularının iç zemini.
    pub girdi: Color32,
    pub kenar: Color32,
    pub metin: Color32,
    pub metin_ikincil: Color32,
    /// Yer tutucu, zaman damgası gibi önemsiz metin.
    pub metin_soluk: Color32,
    /// Ana vurgu (turkuaz): seçili alan, birincil düğme, bağlantı.
    pub vurgu: Color32,
    /// Vurgu renkli zeminin üstündeki metin.
    pub vurgu_ustu: Color32,
    /// İkincil vurgu (tunç): kategori başlıkları, onay isteyen işlemler.
    pub tunc: Color32,
    pub basari: Color32,
    pub uyari: Color32,
    pub hata: Color32,
    pub bilgi: Color32,
    /// Zincir / plan satırları.
    pub zincir: Color32,
}

const fn hex(rgb: u32) -> Color32 {
    Color32::from_rgb((rgb >> 16) as u8, (rgb >> 8) as u8, rgb as u8)
}

pub const KOYU: Renkler = Renkler {
    zemin: hex(0x0E1116),
    yuzey: hex(0x151A21),
    yuzey_ust: hex(0x1F2630),
    girdi: hex(0x0A0D11),
    kenar: hex(0x2A3340),
    metin: hex(0xE6EAF0),
    metin_ikincil: hex(0xA7B0BD),
    metin_soluk: hex(0x7D8796),
    vurgu: hex(0x2DD4BF),
    vurgu_ustu: hex(0x06201C),
    tunc: hex(0xC9965A),
    basari: hex(0x3FB950),
    uyari: hex(0xD29922),
    hata: hex(0xF85149),
    bilgi: hex(0x58A6FF),
    zincir: hex(0xE3C55B),
};

pub const ACIK: Renkler = Renkler {
    zemin: hex(0xF4F6F8),
    yuzey: hex(0xFFFFFF),
    yuzey_ust: hex(0xE9EDF1),
    girdi: hex(0xFFFFFF),
    kenar: hex(0xD0D7DE),
    metin: hex(0x1B1F24),
    metin_ikincil: hex(0x4A5462),
    metin_soluk: hex(0x66707D),
    vurgu: hex(0x0F766E),
    vurgu_ustu: hex(0xFFFFFF),
    tunc: hex(0x8A5A1F),
    basari: hex(0x1A7F37),
    uyari: hex(0x9A6700),
    hata: hex(0xCF222E),
    bilgi: hex(0x0969DA),
    zincir: hex(0x7D5E00),
};

pub fn renkler(tema: TemaTuru) -> Renkler {
    match tema {
        TemaTuru::Koyu => KOYU,
        TemaTuru::Acik => ACIK,
    }
}

/// Boşluk ölçeği (nokta). Kenar boşlukları ve aralıklar yalnızca bunları kullanır.
pub mod bosluk {
    pub const XS: f32 = 4.0;
    pub const S: f32 = 8.0;
    pub const M: f32 = 12.0;
    pub const L: f32 = 16.0;
    pub const XL: f32 = 24.0;
}

/// Yazı boyutları (nokta).
pub mod yazi {
    pub const SAYFA_BASLIGI: f32 = 22.0;
    pub const BOLUM_BASLIGI: f32 = 16.0;
    pub const GOVDE: f32 = 14.5;
    pub const DUGME: f32 = 14.0;
    pub const KUCUK: f32 = 12.5;
    pub const KOD: f32 = 13.5;
    /// Ana sayfadaki büyük sayılar (CPU %, RAM %).
    pub const SAYI: f32 = 26.0;
}

/// Köşe yarıçapları.
pub mod yaricap {
    pub const KUCUK: u8 = 4;
    pub const ORTA: u8 = 6;
    pub const KART: u8 = 10;
}

/// Gezinme çubuğu genişliği (nokta).
pub const GEZINME_GENISLIK: f32 = 208.0;
pub const UST_CUBUK_YUKSEKLIK: f32 = 52.0;
pub const DURUM_CUBUGU_YUKSEKLIK: f32 = 26.0;

/// Kullanıcı ölçeğinin sınırları (Ayarlar → Ölçek).
pub const OLCEK_ARALIK: std::ops::RangeInclusive<f32> = 0.8..=1.6;

/// Temayı egui'ye uygular: görseller, yazı stilleri ve boşluklar.
/// Yazı tipleri ayrıca bir kez yüklenir (`kokpit_ui::fontlari_yukle`).
pub fn uygula(ctx: &egui::Context, tema: TemaTuru) {
    let r = renkler(tema);
    let mut v = match tema {
        TemaTuru::Koyu => egui::Visuals::dark(),
        TemaTuru::Acik => egui::Visuals::light(),
    };
    v.override_text_color = None;
    v.panel_fill = r.zemin;
    v.window_fill = r.yuzey;
    v.window_stroke = egui::Stroke::new(1.0, r.kenar);
    v.window_corner_radius = egui::CornerRadius::same(yaricap::KART);
    v.menu_corner_radius = egui::CornerRadius::same(yaricap::ORTA);
    v.extreme_bg_color = r.girdi;
    v.faint_bg_color = r.yuzey_ust;
    v.hyperlink_color = r.bilgi;
    v.warn_fg_color = r.uyari;
    v.error_fg_color = r.hata;
    v.selection.bg_fill = r.vurgu.gamma_multiply(0.30);
    v.selection.stroke = egui::Stroke::new(1.0, r.vurgu);

    let kose = egui::CornerRadius::same(yaricap::ORTA);
    let w = &mut v.widgets;
    w.noninteractive.bg_fill = r.yuzey;
    w.noninteractive.weak_bg_fill = r.yuzey;
    w.noninteractive.bg_stroke = egui::Stroke::new(1.0, r.kenar);
    w.noninteractive.fg_stroke = egui::Stroke::new(1.0, r.metin);
    w.noninteractive.corner_radius = kose;

    w.inactive.bg_fill = r.yuzey_ust;
    w.inactive.weak_bg_fill = r.yuzey_ust;
    w.inactive.bg_stroke = egui::Stroke::new(1.0, r.kenar);
    w.inactive.fg_stroke = egui::Stroke::new(1.0, r.metin);
    w.inactive.corner_radius = kose;

    let ust_hover = karistir(r.yuzey_ust, r.vurgu, 0.12);
    w.hovered.bg_fill = ust_hover;
    w.hovered.weak_bg_fill = ust_hover;
    w.hovered.bg_stroke = egui::Stroke::new(1.0, r.vurgu.gamma_multiply(0.7));
    w.hovered.fg_stroke = egui::Stroke::new(1.5, r.metin);
    w.hovered.corner_radius = kose;

    let ust_aktif = karistir(r.yuzey_ust, r.vurgu, 0.25);
    w.active.bg_fill = ust_aktif;
    w.active.weak_bg_fill = ust_aktif;
    w.active.bg_stroke = egui::Stroke::new(1.0, r.vurgu);
    w.active.fg_stroke = egui::Stroke::new(1.5, r.metin);
    w.active.corner_radius = kose;

    w.open.bg_fill = r.yuzey_ust;
    w.open.weak_bg_fill = r.yuzey_ust;
    w.open.bg_stroke = egui::Stroke::new(1.0, r.kenar);
    w.open.fg_stroke = egui::Stroke::new(1.0, r.metin);
    w.open.corner_radius = kose;

    ctx.set_visuals(v);

    let mut s = (*ctx.global_style()).clone();
    s.spacing.item_spacing = egui::vec2(bosluk::S, 6.0);
    s.spacing.button_padding = egui::vec2(bosluk::M, 5.0);
    s.spacing.interact_size.y = 28.0;
    s.spacing.window_margin = egui::Margin::same(bosluk::M as i8);
    s.spacing.menu_margin = egui::Margin::same(bosluk::S as i8);
    use egui::{FontId, TextStyle};
    s.text_styles = [
        (
            TextStyle::Heading,
            FontId::proportional(yazi::SAYFA_BASLIGI),
        ),
        (TextStyle::Body, FontId::proportional(yazi::GOVDE)),
        (TextStyle::Button, FontId::proportional(yazi::DUGME)),
        (TextStyle::Small, FontId::proportional(yazi::KUCUK)),
        (TextStyle::Monospace, FontId::monospace(yazi::KOD)),
    ]
    .into();
    // Hata ayıklama derlemesinde egui piksel hizasız kenarları turuncu
    // "Unaligned" yazısıyla işaretler; kullanıcı arayüzünde istenmiyor.
    // `debug` alanı release derlemesinde yoktur.
    #[cfg(debug_assertions)]
    {
        s.debug.show_unaligned = false;
    }
    ctx.set_global_style(s);
}

/// İki rengi `t` oranında karıştırır (0 → a, 1 → b). Alfa `a`'dan alınır.
pub fn karistir(a: Color32, b: Color32, t: f32) -> Color32 {
    let t = t.clamp(0.0, 1.0);
    let k = |x: u8, y: u8| (x as f32 + (y as f32 - x as f32) * t).round() as u8;
    Color32::from_rgba_premultiplied(k(a.r(), b.r()), k(a.g(), b.g()), k(a.b(), b.b()), a.a())
}

/// Bir yüzde değerinin (0–1) durum rengi: normal, yüksek, kritik.
pub fn doluluk_rengi(r: &Renkler, oran: f32) -> Color32 {
    if oran >= 0.90 {
        r.hata
    } else if oran >= 0.72 {
        r.uyari
    } else {
        r.basari
    }
}

/// Günlük ve sohbet satırlarının türü; rengi temadan gelir.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SatirTuru {
    Zincir,
    Basari,
    Surec,
    Alarm,
    Akis,
    Hata,
    Normal,
}

/// Günlük satırını türüne ayırır (eski `log_satir_rengi` kuralları).
pub fn log_satir_turu(satir: &str) -> SatirTuru {
    let arac_etiketi = |s: &str| {
        s.contains("[KOD]")
            || s.contains("[DERLE]")
            || s.contains("[REFAKTÖR]")
            || s.contains("[TÜRK Vekil]")
    };
    if satir.contains("[ZİNCİR]") || satir.starts_with("[Plan:") {
        SatirTuru::Zincir
    } else if satir.contains("operasyon zinciri başarıyla")
        || (satir.contains('✓')
            && (satir.contains("[KOD]")
                || satir.contains("[DERLE]")
                || satir.contains("[REFAKTÖR]")
                || (satir.contains("[TÜRK Vekil]") && satir.contains("optimize edildi"))))
    {
        SatirTuru::Basari
    } else if satir.contains('▸') && arac_etiketi(satir) {
        SatirTuru::Surec
    } else if satir.contains('🚨') {
        SatirTuru::Alarm
    } else if satir.contains('→') || satir.contains('←') {
        SatirTuru::Akis
    } else if satir.contains("HATA") || satir.contains('✗') {
        SatirTuru::Hata
    } else {
        SatirTuru::Normal
    }
}

pub fn satir_rengi(r: &Renkler, tur: SatirTuru) -> Color32 {
    match tur {
        SatirTuru::Zincir => r.zincir,
        SatirTuru::Basari => r.basari,
        SatirTuru::Surec => r.uyari,
        SatirTuru::Alarm | SatirTuru::Hata => r.hata,
        SatirTuru::Akis => r.bilgi,
        SatirTuru::Normal => r.metin_ikincil,
    }
}

/// WCAG 2.x göreli parlaklık.
fn parlaklik(c: Color32) -> f64 {
    let kanal = |v: u8| {
        let s = v as f64 / 255.0;
        if s <= 0.03928 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    };
    0.2126 * kanal(c.r()) + 0.7152 * kanal(c.g()) + 0.0722 * kanal(c.b())
}

/// İki rengin WCAG karşıtlık oranı (1–21).
pub fn karsitlik(a: Color32, b: Color32) -> f64 {
    let (la, lb) = (parlaklik(a), parlaklik(b));
    let (acik, koyu) = if la > lb { (la, lb) } else { (lb, la) };
    (acik + 0.05) / (koyu + 0.05)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temalar() -> [(TemaTuru, Renkler); 2] {
        [(TemaTuru::Koyu, KOYU), (TemaTuru::Acik, ACIK)]
    }

    #[test]
    fn karsitlik_formulu() {
        let k = karsitlik(Color32::BLACK, Color32::WHITE);
        assert!((k - 21.0).abs() < 0.01, "{k}");
        assert!((karsitlik(KOYU.metin, KOYU.metin) - 1.0).abs() < 1e-9);
    }

    /// Ana metin AAA (7:1), ikincil metin AA (4.5:1) düzeyinde okunur olmalı;
    /// zemin, yüzey ve yüzey üstü katmanların hepsinde.
    #[test]
    fn metin_renkleri_okunur() {
        for (tema, r) in temalar() {
            for (ad, zemin) in [
                ("zemin", r.zemin),
                ("yuzey", r.yuzey),
                ("yuzey_ust", r.yuzey_ust),
            ] {
                let k = karsitlik(r.metin, zemin);
                assert!(k >= 7.0, "{tema:?} metin/{ad}: {k:.2}");
                let k = karsitlik(r.metin_ikincil, zemin);
                assert!(k >= 4.5, "{tema:?} metin_ikincil/{ad}: {k:.2}");
                let k = karsitlik(r.metin_soluk, zemin);
                assert!(k >= 3.5, "{tema:?} metin_soluk/{ad}: {k:.2}");
            }
        }
    }

    /// Durum renkleri metin olarak da kullanılır (✓, ✗, uyarı satırları): AA.
    #[test]
    fn durum_renkleri_okunur() {
        for (tema, r) in temalar() {
            for (ad, c) in [
                ("vurgu", r.vurgu),
                ("tunc", r.tunc),
                ("basari", r.basari),
                ("uyari", r.uyari),
                ("hata", r.hata),
                ("bilgi", r.bilgi),
                ("zincir", r.zincir),
            ] {
                let k = karsitlik(c, r.yuzey);
                assert!(k >= 4.5, "{tema:?} {ad}/yuzey: {k:.2}");
            }
        }
    }

    #[test]
    fn birincil_dugme_metni_okunur() {
        for (tema, r) in temalar() {
            let k = karsitlik(r.vurgu_ustu, r.vurgu);
            assert!(k >= 4.5, "{tema:?} vurgu_ustu/vurgu: {k:.2}");
        }
    }

    #[test]
    fn tema_degisimi() {
        assert_eq!(TemaTuru::Koyu.diger(), TemaTuru::Acik);
        assert_eq!(TemaTuru::Acik.diger(), TemaTuru::Koyu);
        assert_eq!(renkler(TemaTuru::Acik), ACIK);
    }

    #[test]
    fn log_satir_turleri() {
        assert_eq!(
            log_satir_turu("[12:00:00] [ZİNCİR] adım 1"),
            SatirTuru::Zincir
        );
        assert_eq!(log_satir_turu("[Plan: 3 adım]"), SatirTuru::Zincir);
        assert_eq!(log_satir_turu("✓ [DERLE] tamam"), SatirTuru::Basari);
        assert_eq!(log_satir_turu("▸ [KOD] yazılıyor"), SatirTuru::Surec);
        assert_eq!(log_satir_turu("🚨 kritik yük"), SatirTuru::Alarm);
        assert_eq!(log_satir_turu("→ sistem durumu"), SatirTuru::Akis);
        assert_eq!(log_satir_turu("✗ Reddedildi"), SatirTuru::Hata);
        assert_eq!(log_satir_turu("▸ TÜRK çevrimiçi"), SatirTuru::Normal);
    }

    #[test]
    fn doluluk_esikleri() {
        assert_eq!(doluluk_rengi(&KOYU, 0.10), KOYU.basari);
        assert_eq!(doluluk_rengi(&KOYU, 0.80), KOYU.uyari);
        assert_eq!(doluluk_rengi(&KOYU, 0.95), KOYU.hata);
    }
}
