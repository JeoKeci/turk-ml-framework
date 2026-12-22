//! Kokpit ekranları: üst çubuk, sol gezinme, çalışma alanları, asistan paneli,
//! komut paleti, onay pencereleri ve tanıtım turu.
//!
//! Renkler her zaman `self.renk`ten (geçerli tema) alınır; ölçüler
//! `tasarim::{bosluk, yazi, yaricap}` sabitleridir.

use super::*;
use crate::kokpit_ui::{
    gokturk_tamga_filigrani, komut_satir_sayisi, log_filtre_uygun, splash_ciz, tab_oneri,
    turk_tamga_duzelt, vu_metre_ciz, SPLASH_SURESI,
};
use egui::{Align, Color32, Key, Layout, Margin, Modifiers, RichText, Sense, Stroke};
use egui_plot::{Legend, Line, Plot, PlotPoints};
use turk_sistem::arayuz::tasarim::{
    bosluk, doluluk_rengi, karistir, log_satir_turu, satir_rengi, yaricap, yazi, TemaTuru,
    DURUM_CUBUGU_YUKSEKLIK, GEZINME_GENISLIK, OLCEK_ARALIK, UST_CUBUK_YUKSEKLIK,
};
use turk_sistem::asistan::onay_penceresi::{self, OnayPenceresi};
use turk_sistem::otomasyon::{OnayKaynagi, OnayKimligi};

const KOMUT_GIRDI_ID: &str = "turk_komut_kutusu";

// ── Küçük yapı taşları ─────────────────────────────────────────────────────────

/// Standart kart: yüzey rengi, ince kenar, yuvarlak köşe.
pub(super) fn kart<R>(
    ui: &mut egui::Ui,
    r: &Renkler,
    icerik: impl FnOnce(&mut egui::Ui) -> R,
) -> R {
    egui::Frame::NONE
        .fill(r.yuzey)
        .stroke(Stroke::new(1.0, r.kenar))
        .corner_radius(yaricap::KART)
        .inner_margin(Margin::same(bosluk::L as i8))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            // `ui.columns` iki yana yaslı düzen verir; etiketler harf aralığını
            // açarak satırı doldurmasın diye düz düzene geçilir.
            ui.with_layout(Layout::top_down(Align::Min), icerik).inner
        })
        .inner
}

/// Tıklanabilir kart. Arka plan içerikten önce yer tutulup sonra boyanır;
/// böylece fare üstündeyken ya da seçiliyken metnin altında kalır.
fn tiklanir_kart(
    ui: &mut egui::Ui,
    r: &Renkler,
    secili: bool,
    icerik: impl FnOnce(&mut egui::Ui),
) -> egui::Response {
    let zemin = ui.painter().add(egui::Shape::Noop);
    let ic = egui::Frame::NONE
        .inner_margin(Margin::symmetric(bosluk::M as i8, 10))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.with_layout(Layout::top_down(Align::Min), icerik);
        });
    let yanit = ic
        .response
        .interact(Sense::click())
        .on_hover_cursor(egui::CursorIcon::PointingHand);
    let dolgu = if secili {
        karistir(r.yuzey, r.vurgu, 0.14)
    } else if yanit.hovered() {
        r.yuzey_ust
    } else {
        r.yuzey
    };
    let kenar = if secili {
        r.vurgu
    } else if yanit.hovered() {
        karistir(r.kenar, r.vurgu, 0.5)
    } else {
        r.kenar
    };
    ui.painter().set(
        zemin,
        egui::Shape::rect_filled(yanit.rect, yaricap::KART, dolgu),
    );
    ui.painter().rect_stroke(
        yanit.rect,
        yaricap::KART,
        Stroke::new(1.0, kenar),
        egui::StrokeKind::Inside,
    );
    yanit
}

pub(super) fn bolum_basligi(ui: &mut egui::Ui, r: &Renkler, metin: &str) {
    ui.label(
        RichText::new(metin)
            .size(yazi::BOLUM_BASLIGI)
            .strong()
            .color(r.metin),
    );
}

pub(super) fn ikincil(ui: &mut egui::Ui, r: &Renkler, metin: impl Into<String>) {
    ui.add(egui::Label::new(RichText::new(metin).color(r.metin_ikincil)).wrap());
}

pub(super) fn soluk(ui: &mut egui::Ui, r: &Renkler, metin: impl Into<String>) {
    ui.add(egui::Label::new(RichText::new(metin).small().color(r.metin_soluk)).wrap());
}

pub(super) fn birincil_dugme(
    ui: &mut egui::Ui,
    r: &Renkler,
    metin: &str,
    etkin: bool,
) -> egui::Response {
    ui.add_enabled(
        etkin,
        egui::Button::new(RichText::new(metin).strong().color(r.vurgu_ustu))
            .fill(r.vurgu)
            .min_size(egui::vec2(0.0, 30.0)),
    )
}

/// Yuvarlak uçlu doluluk çubuğu.
fn oran_cubugu(ui: &mut egui::Ui, r: &Renkler, oran: f32, renk: Color32, yukseklik: f32) {
    let w = ui.available_width();
    let (rect, _) = ui.allocate_exact_size(egui::vec2(w, yukseklik), Sense::hover());
    let p = ui.painter();
    let yc = (yukseklik / 2.0) as u8;
    p.rect_filled(rect, yc, r.yuzey_ust);
    let o = oran.clamp(0.0, 1.0);
    if o > 0.0 {
        let dolu = egui::Rect::from_min_size(rect.min, egui::vec2(rect.width() * o, yukseklik));
        p.rect_filled(dolu, yc, renk);
    }
}

/// Küçük renkli etiket (durum çipi). Elle çizilir: çevresindeki düzen ne olursa
/// olsun yüksekliği sabit kalır.
pub(super) fn cip(ui: &mut egui::Ui, r: &Renkler, metin: &str, renk: Color32) {
    let galley = ui.painter().layout_no_wrap(
        metin.to_string(),
        egui::FontId::proportional(yazi::KUCUK),
        renk,
    );
    let boyut = galley.size() + egui::vec2(16.0, 6.0);
    let (rect, _) = ui.allocate_exact_size(boyut, Sense::hover());
    ui.painter()
        .rect_filled(rect, yaricap::KART, karistir(r.yuzey, renk, 0.16));
    ui.painter()
        .galley(rect.center() - galley.size() / 2.0, galley, renk);
}

pub(super) fn durum_noktasi(ui: &mut egui::Ui, renk: Color32) {
    let (rect, _) = ui.allocate_exact_size(egui::vec2(8.0, 8.0), Sense::hover());
    ui.painter().circle_filled(rect.center(), 4.0, renk);
}

/// Sohbet balonu. Kullanıcı sağda, TÜRK solda.
fn sohbet_baloncugu(ui: &mut egui::Ui, r: &Renkler, gonderen: &str, metin: &str) {
    let kullanici = gonderen == "Sen";
    let uyari = !kullanici && metin.trim_start().starts_with("[TÜRK Uyarısı]");
    // Satırlar önce hazırlanır ve ölçülür: balon metin kadar geniş olsun, kısa
    // mesajlar paneli boydan boya kaplamasın.
    let max_w = (ui.available_width() * 0.86).max(160.0);
    let mut satirlar: Vec<(String, egui::FontId, Color32)> = Vec::new();
    if !kullanici {
        satirlar.push((
            gonderen.to_string(),
            egui::FontId::proportional(yazi::KUCUK),
            r.vurgu,
        ));
    }
    for satir in sohbet_gosterim_satirlari(metin) {
        let t = satir.trim_end();
        let kirpik = t.trim_start();
        if kirpik.is_empty() {
            continue;
        }
        let renk = if uyari || kirpik.starts_with("[TÜRK Uyarısı]") {
            r.hata
        } else if kirpik.contains("[ZİNCİR]") || kirpik.starts_with("[Plan:") {
            r.zincir
        } else if kirpik.starts_with('✗') || kirpik.starts_with("Hata") {
            r.hata
        } else if kirpik.starts_with('✓') || kirpik.contains("operasyon zinciri başarıyla") {
            r.basari
        } else if kirpik.starts_with("[Araç:") {
            r.bilgi
        } else {
            r.metin
        };
        // Girintili ya da araç çıktısı satırları eş aralıklı yazılır.
        let kod = t.starts_with("  ")
            || kirpik.starts_with("[Araç:")
            || kirpik.starts_with('│')
            || kirpik.starts_with("Dosya:")
            || kirpik.starts_with("Yol:");
        let yazi_tipi = if kod {
            egui::FontId::monospace(yazi::KOD)
        } else {
            egui::FontId::proportional(yazi::GOVDE)
        };
        satirlar.push((turk_tamga_duzelt(t), yazi_tipi, renk));
    }
    let genislik = satirlar
        .iter()
        .map(|(t, f, c)| {
            ui.painter()
                .layout(t.clone(), f.clone(), *c, max_w)
                .size()
                .x
        })
        .fold(0.0_f32, f32::max)
        .ceil();

    let (dolgu, kenar) = if uyari {
        (karistir(r.yuzey, r.hata, 0.14), r.hata)
    } else if kullanici {
        (
            karistir(r.yuzey, r.vurgu, 0.16),
            karistir(r.kenar, r.vurgu, 0.4),
        )
    } else {
        (r.yuzey_ust, r.kenar)
    };
    let yerlesim = if kullanici {
        Layout::right_to_left(Align::TOP)
    } else {
        Layout::left_to_right(Align::TOP)
    };
    ui.with_layout(yerlesim, |ui| {
        egui::Frame::NONE
            .fill(dolgu)
            .stroke(Stroke::new(1.0, kenar))
            .corner_radius(yaricap::KART)
            .inner_margin(Margin::symmetric(bosluk::M as i8, bosluk::S as i8))
            .show(ui, |ui| {
                ui.set_width(genislik);
                ui.with_layout(Layout::top_down(Align::Min), |ui| {
                    ui.spacing_mut().item_spacing.y = 2.0;
                    for (t, f, c) in satirlar {
                        ui.add(egui::Label::new(RichText::new(t).font(f).color(c)).wrap());
                    }
                });
            });
    });
    ui.add_space(bosluk::S);
}

/// Rehber kartı. «Dene» ya da «Seç» düğmesine basılırsa `true` döner.
fn rehber_karti(
    ui: &mut egui::Ui,
    r: &Renkler,
    baslik: &str,
    aciklama: &str,
    ornek: Option<&str>,
    onay: Option<bool>,
    dugme: Option<&str>,
) -> bool {
    let mut basildi = false;
    kart(ui, r, |ui| {
        ui.horizontal(|ui| {
            ui.label(RichText::new(baslik).strong().color(r.metin));
            if let Some(onay) = onay {
                if onay {
                    cip(ui, r, "onay ister", r.tunc);
                } else {
                    cip(ui, r, "anında", r.basari);
                }
            }
            if let Some(d) = dugme {
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui.button(d).clicked() {
                        basildi = true;
                    }
                });
            }
        });
        ikincil(ui, r, aciklama);
        if let Some(o) = ornek {
            egui::Frame::NONE
                .fill(r.yuzey_ust)
                .corner_radius(yaricap::KUCUK)
                .inner_margin(Margin::symmetric(8, 4))
                .show(ui, |ui| {
                    ui.add(egui::Label::new(RichText::new(o).monospace().color(r.metin)).wrap());
                });
        }
    });
    ui.add_space(bosluk::S);
    basildi
}

// ── Ekran düzeni ───────────────────────────────────────────────────────────────

impl TurkSistemGui {
    /// Bir karenin tamamını çizer.
    pub(crate) fn ekran_ciz(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let r = self.renk;

        let ust = egui::Panel::top("turk_ust_cubuk")
            .exact_size(UST_CUBUK_YUKSEKLIK)
            .frame(
                egui::Frame::NONE
                    .fill(r.yuzey)
                    .inner_margin(Margin::symmetric(bosluk::L as i8, 0)),
            )
            .show(ui, |ui| self.ust_cubuk(ui));

        if self.kritik_banner_goster() {
            egui::Panel::top("turk_kritik")
                .frame(
                    egui::Frame::NONE
                        .fill(karistir(r.zemin, r.hata, 0.18))
                        .inner_margin(Margin::symmetric(bosluk::L as i8, 6)),
                )
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(format!(
                                "⚠ Kritik yük — CPU {:.0}% · RAM {:.0}% · Disk {:.0}%",
                                self.cpu_kullanim * 100.0,
                                self.ram_kullanim_oran * 100.0,
                                self.disk_kullanim_oran.unwrap_or(0.0) * 100.0
                            ))
                            .strong()
                            .color(r.hata),
                        );
                        if ui.small_button("Sistem ekranını aç").clicked() {
                            self.alana_git(Alan::Sistem);
                        }
                    });
                });
        }

        egui::Panel::bottom("turk_durum_cubugu")
            .exact_size(DURUM_CUBUGU_YUKSEKLIK)
            .frame(
                egui::Frame::NONE
                    .fill(r.yuzey)
                    .inner_margin(Margin::symmetric(bosluk::M as i8, 0)),
            )
            .show(ui, |ui| self.durum_cubugu(ui));

        let sol = egui::Panel::left("turk_gezinme")
            .exact_size(GEZINME_GENISLIK)
            .resizable(false)
            .frame(
                egui::Frame::NONE
                    .fill(r.yuzey)
                    .inner_margin(Margin::symmetric(bosluk::S as i8, bosluk::M as i8)),
            )
            .show(ui, |ui| self.gezinme(ui));

        let mut sag_rect = None;
        let mut komut_rect = None;
        if self.alan != Alan::Asistan && self.ayarlar.asistan_paneli {
            let sag = egui::Panel::right("turk_asistan_paneli")
                .resizable(true)
                .default_size(380.0)
                .size_range(300.0..=640.0)
                .frame(
                    egui::Frame::NONE
                        .fill(r.yuzey)
                        .inner_margin(Margin::same(bosluk::M as i8)),
                )
                .show(ui, |ui| self.asistan_paneli(ui, ctx));
            sag_rect = Some(sag.response.rect);
            komut_rect = sag.inner;
        }

        let orta = egui::CentralPanel::default()
            .frame(
                egui::Frame::NONE
                    .fill(r.zemin)
                    .inner_margin(Margin::symmetric(bosluk::XL as i8, bosluk::L as i8)),
            )
            .show(ui, |ui| self.calisma_alani(ui, ctx));
        if let Some(k) = orta.inner {
            komut_rect = Some(k);
        }

        self.bolgeler = [
            Some(ust.response.rect),
            Some(sol.response.rect),
            Some(orta.response.rect),
            sag_rect,
            komut_rect,
        ];

        self.onay_pencereleri(ctx);
        if self.palet_acik {
            self.komut_paleti(ctx);
        }
        splash_ciz(
            ctx,
            self.splash_baslangic,
            self.anim_zaman,
            r.zemin,
            r.vurgu,
            r.metin_soluk,
        );
        if self.splash_baslangic.elapsed() >= SPLASH_SURESI {
            self.tur_ciz(ctx);
        }
    }

    fn ust_cubuk(&mut self, ui: &mut egui::Ui) {
        let r = self.renk;
        ui.horizontal_centered(|ui| {
            ui.label(
                RichText::new(kokpit_ui::TURK_TAMGA_GOSTER)
                    .size(20.0)
                    .color(r.vurgu),
            );
            ui.label(
                RichText::new("TÜRK Kokpit")
                    .strong()
                    .size(15.0)
                    .color(r.metin),
            );
            ui.label(
                RichText::new(concat!("v", env!("CARGO_PKG_VERSION")))
                    .small()
                    .color(r.metin_soluk),
            );
            ui.add_space(bosluk::S);
            ui.label(RichText::new("›").color(r.metin_soluk));
            ui.label(RichText::new(self.alan.baslik()).color(r.metin_ikincil));

            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui
                    .add(egui::Button::new(RichText::new("❓").size(15.0)).frame(false))
                    .on_hover_text("Rehber: tüm yetenekler ve tanıtım turu")
                    .clicked()
                {
                    self.alana_git(Alan::Rehber);
                }
                let acik = self.asistan_gorunur();
                if ui
                    .selectable_label(acik, "💬 Asistan")
                    .on_hover_text("Asistan panelini aç / kapat (Ctrl+J)")
                    .clicked()
                {
                    if self.alan == Alan::Asistan {
                        self.alana_git(Alan::AnaSayfa);
                    } else {
                        self.asistan_paneli_degistir();
                    }
                }
                ui.add_space(bosluk::S);
                if whisper_hazir_mi() {
                    cip(ui, &r, "🎤 Whisper hazır", r.basari);
                } else {
                    cip(ui, &r, "🎤 Whisper yok", r.metin_soluk);
                }
                cip(ui, &r, "Yerel", r.vurgu);
                ui.add_space(bosluk::M);
                let w = ui.available_width().clamp(160.0, 440.0);
                if self.arama_kutusu(ui, w).clicked() {
                    self.palet_ac();
                }
            });
        });
    }

    /// Üst çubuktaki arama kutusu görünümlü düğme (paleti açar).
    fn arama_kutusu(&self, ui: &mut egui::Ui, genislik: f32) -> egui::Response {
        let r = self.renk;
        let (rect, yanit) = ui.allocate_exact_size(egui::vec2(genislik, 30.0), Sense::click());
        let yanit = yanit.on_hover_cursor(egui::CursorIcon::PointingHand);
        let p = ui.painter();
        p.rect_filled(rect, yaricap::ORTA, r.girdi);
        p.rect_stroke(
            rect,
            yaricap::ORTA,
            Stroke::new(1.0, if yanit.hovered() { r.vurgu } else { r.kenar }),
            egui::StrokeKind::Inside,
        );
        p.text(
            rect.left_center() + egui::vec2(10.0, 0.0),
            egui::Align2::LEFT_CENTER,
            "🔍  Ara ya da komut çalıştır…",
            egui::FontId::proportional(yazi::GOVDE),
            r.metin_soluk,
        );
        let kisayol = p.layout_no_wrap(
            "Ctrl+K".into(),
            egui::FontId::proportional(yazi::KUCUK),
            r.metin_ikincil,
        );
        let kutu = egui::Rect::from_center_size(
            rect.right_center() - egui::vec2(10.0 + kisayol.size().x / 2.0 + 6.0, 0.0),
            kisayol.size() + egui::vec2(12.0, 4.0),
        );
        p.rect_filled(kutu, yaricap::KUCUK, r.yuzey_ust);
        p.galley(
            kutu.center() - kisayol.size() / 2.0,
            kisayol,
            r.metin_ikincil,
        );
        yanit
    }

    fn durum_cubugu(&mut self, ui: &mut egui::Ui) {
        let r = self.renk;
        ui.horizontal_centered(|ui| {
            let (renk, metin) = if self.turk_dusunuyor {
                let kuyruk = self.bekleyen_komutlar.len();
                let ek = if kuyruk > 0 {
                    format!(" · kuyrukta {kuyruk}")
                } else {
                    String::new()
                };
                (r.uyari, format!("TÜRK düşünüyor{ek}"))
            } else if self.studyo.calisiyor() {
                (
                    r.bilgi,
                    format!("Stüdyo: {} · {}", self.studyo.ad(), self.studyo.durum),
                )
            } else if self.ses_dinliyor {
                (r.uyari, "Dinleniyor…".to_string())
            } else if self.onay_bekleyen.is_some() {
                (r.tunc, "Onayını bekleyen bir işlem var".to_string())
            } else {
                (r.basari, "Hazır".to_string())
            };
            durum_noktasi(ui, renk);
            ui.label(RichText::new(metin).small().color(r.metin_ikincil));
            ui.label(RichText::new("·").small().color(r.metin_soluk));
            ui.label(
                RichText::new(if self.vekil_otonom_mod {
                    "Vekil: otonom"
                } else {
                    "Vekil: izlemede"
                })
                .small()
                .color(r.metin_ikincil),
            );

            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.label(
                    RichText::new(Local::now().format("%H:%M").to_string())
                        .small()
                        .color(r.metin_ikincil),
                );
                ui.label(RichText::new("·").small().color(r.metin_soluk));
                ui.label(
                    RichText::new(format!(
                        "CPU {:.0}%  ·  RAM {:.0}%",
                        self.cpu_kullanim * 100.0,
                        self.ram_kullanim_oran * 100.0
                    ))
                    .small()
                    .color(r.metin_ikincil),
                );
                ui.label(RichText::new("Ctrl+K: palet").small().color(r.metin_soluk));
            });
        });
    }

    fn gezinme(&mut self, ui: &mut egui::Ui) {
        let r = self.renk;
        let mut git = None;
        let mut satir = |ui: &mut egui::Ui, alan: Alan, secili: bool| {
            let (rect, yanit) =
                ui.allocate_exact_size(egui::vec2(ui.available_width(), 36.0), Sense::click());
            let yanit = yanit
                .on_hover_text(format!("{} (Ctrl+{})", alan.aciklama(), alan.sira()))
                .on_hover_cursor(egui::CursorIcon::PointingHand);
            let p = ui.painter();
            if secili {
                p.rect_filled(rect, yaricap::ORTA, karistir(r.yuzey, r.vurgu, 0.14));
                let cubuk = egui::Rect::from_min_size(
                    rect.left_top() + egui::vec2(0.0, 8.0),
                    egui::vec2(3.0, rect.height() - 16.0),
                );
                p.rect_filled(cubuk, 2, r.vurgu);
            } else if yanit.hovered() {
                p.rect_filled(rect, yaricap::ORTA, r.yuzey_ust);
            }
            let renk = if secili { r.metin } else { r.metin_ikincil };
            p.text(
                rect.left_center() + egui::vec2(14.0, 0.0),
                egui::Align2::LEFT_CENTER,
                alan.simge(),
                egui::FontId::proportional(16.0),
                if secili { r.vurgu } else { r.metin_ikincil },
            );
            p.text(
                rect.left_center() + egui::vec2(42.0, 0.0),
                egui::Align2::LEFT_CENTER,
                alan.baslik(),
                egui::FontId::proportional(yazi::GOVDE),
                renk,
            );
            if alan == Alan::Asistan && self.turk_dusunuyor {
                p.circle_filled(rect.right_center() - egui::vec2(14.0, 0.0), 4.0, r.uyari);
            }
            if alan == Alan::Sistem && (self.kritik_yuk || self.vekil_istek.is_some()) {
                p.circle_filled(rect.right_center() - egui::vec2(14.0, 0.0), 4.0, r.hata);
            }
            if yanit.clicked() {
                git = Some(alan);
            }
        };

        ui.label(
            RichText::new("ÇALIŞMA ALANLARI")
                .small()
                .color(r.metin_soluk),
        );
        ui.add_space(bosluk::XS);
        for alan in [
            Alan::AnaSayfa,
            Alan::Egitim,
            Alan::Asistan,
            Alan::Sistem,
            Alan::Notlar,
        ] {
            satir(ui, alan, self.alan == alan);
        }
        ui.add_space(bosluk::M);
        ui.label(
            RichText::new("YARDIM VE AYARLAR")
                .small()
                .color(r.metin_soluk),
        );
        ui.add_space(bosluk::XS);
        for alan in [Alan::Rehber, Alan::Ayarlar] {
            satir(ui, alan, self.alan == alan);
        }

        ui.with_layout(Layout::bottom_up(Align::Min), |ui| {
            ui.add_space(bosluk::XS);
            ui.label(
                RichText::new(format!("Açık kalma süresi {}", self.uptime_metin))
                    .small()
                    .color(r.metin_soluk),
            );
            ui.vertical(|ui| {
                ui.spacing_mut().item_spacing.y = 3.0;
                for (ad, oran) in [
                    ("İşlemci", self.cpu_kullanim),
                    ("Bellek", self.ram_kullanim_oran),
                ] {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(ad).small().color(r.metin_ikincil));
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.label(
                                RichText::new(format!("{:.0}%", oran * 100.0))
                                    .small()
                                    .color(r.metin_ikincil),
                            );
                        });
                    });
                    oran_cubugu(ui, &r, oran, doluluk_rengi(&r, oran), 4.0);
                    ui.add_space(4.0);
                }
            });
        });

        if let Some(a) = git {
            self.alana_git(a);
        }
    }

    /// Sağdaki asistan paneli. Komut kutusunun alanını döndürür (tur için).
    fn asistan_paneli(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) -> Option<egui::Rect> {
        let r = self.renk;
        ui.horizontal(|ui| {
            ui.label(RichText::new("💬 Asistan").strong().color(r.metin));
            ui.label(
                RichText::new(format!("{} mesaj", self.sohbet_sayisi()))
                    .small()
                    .color(r.metin_soluk),
            );
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui
                    .add(egui::Button::new("✕").frame(false))
                    .on_hover_text("Paneli kapat (Ctrl+J)")
                    .clicked()
                {
                    self.asistan_paneli_degistir();
                }
                if ui
                    .add(egui::Button::new("⛶").frame(false))
                    .on_hover_text("Asistan ekranında aç")
                    .clicked()
                {
                    self.alana_git(Alan::Asistan);
                }
            });
        });
        ui.separator();
        self.sohbet_ve_kutu(ui, ctx)
    }

    /// Sohbet listesi ve altında komut kutusu; kutunun alanını döndürür.
    ///
    /// Kutunun yüksekliği bir önceki karede ölçülür; sohbet kalan yeri doldurur.
    fn sohbet_ve_kutu(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) -> Option<egui::Rect> {
        let sohbet_h = (ui.available_height() - self.komut_kutusu_yuksekligi - bosluk::S).max(80.0);
        ui.allocate_ui_with_layout(
            egui::vec2(ui.available_width(), sohbet_h),
            Layout::top_down(Align::Min),
            |ui| {
                ui.set_min_height(sohbet_h);
                self.sohbet_listesi(ui, sohbet_h);
            },
        );
        ui.add_space(bosluk::S);
        let kutu = ui.scope(|ui| self.komut_kutusu(ui, ctx));
        self.komut_kutusu_yuksekligi = kutu.response.rect.height();
        Some(kutu.inner)
    }

    fn sohbet_listesi(&mut self, ui: &mut egui::Ui, yukseklik: f32) {
        let r = self.renk;
        let gecmis = self.sohbet.lock().map(|g| g.clone()).unwrap_or_default();
        let mut oneri_secildi = None;
        egui::ScrollArea::vertical()
            .id_salt("turk_sohbet")
            .max_height(yukseklik)
            .auto_shrink([false, false])
            .stick_to_bottom(true)
            .show(ui, |ui| {
                for (gonderen, metin) in &gecmis {
                    sohbet_baloncugu(ui, &r, gonderen, metin);
                }
                if gecmis.len() <= 1 && !self.turk_dusunuyor {
                    ui.add_space(bosluk::S);
                    soluk(ui, &r, "Başlamak için birini seç:");
                    ui.horizontal_wrapped(|ui| {
                        for oneri in ["sistem durumu", "dosya listele .", "cargo check", "rehber"] {
                            if ui.button(oneri).clicked() {
                                oneri_secildi = Some(oneri);
                            }
                        }
                    });
                }
                if self.turk_dusunuyor {
                    ui.horizontal(|ui| {
                        // Dönen gösterge her karede yeniden çizim ister: yalnız pencere öndeyken.
                        if ui.input(|i| i.focused) {
                            ui.spinner();
                        }
                        ui.label(
                            RichText::new("TÜRK düşünüyor…")
                                .italics()
                                .color(r.metin_ikincil),
                        );
                    });
                }
            });
        if let Some(o) = oneri_secildi {
            if o == "rehber" {
                self.alana_git(Alan::Rehber);
            } else {
                self.komut_gonder(o);
            }
        }
    }

    /// İmleci komut kutusundaki metnin sonuna taşır (geçmiş ve Tab tamamlamadan sonra).
    fn imleci_sona_al(&self, ctx: &egui::Context, id: egui::Id) {
        if let Some(mut durum) = egui::TextEdit::load_state(ctx, id) {
            let son = egui::text::CCursor::new(self.girdi.chars().count());
            durum
                .cursor
                .set_char_range(Some(egui::text::CCursorRange::one(son)));
            durum.store(ctx, id);
        }
    }

    /// Komut kutusu: Enter gönderir, Shift+Enter yeni satır, ↑/↓ geçmiş, Tab tamamlar.
    fn komut_kutusu(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) -> egui::Rect {
        let r = self.renk;
        let girdi_id = egui::Id::unique(KOMUT_GIRDI_ID);

        if let Some(muhur) = &self.zincir_muhur {
            ui.add(egui::Label::new(RichText::new(muhur).small().strong().color(r.basari)).wrap());
        }
        if self.ses_dinliyor {
            ui.horizontal(|ui| {
                ui.label(RichText::new("🎤 Dinleniyor").small().color(r.uyari));
                vu_metre_ciz(ui, self.ses_seviye, self.anim_zaman, r.uyari, r.kenar);
            });
        }

        let baska_odak = ui.memory(|m| m.focused().is_some_and(|f| f != girdi_id));
        if self.komut_odak_iste || (!baska_odak && !self.palet_acik && self.onay_bekleyen.is_none())
        {
            ui.memory_mut(|m| m.request_focus(girdi_id));
            self.komut_odak_iste = false;
        }

        let mut gonder = false;
        if ui.memory(|m| m.has_focus(girdi_id)) {
            if ui.input_mut(|i| i.consume_key(Modifiers::NONE, Key::Enter)) {
                gonder = true;
            }
            if let Some(oneri) = tab_oneri(&self.girdi) {
                if ui.input_mut(|i| i.consume_key(Modifiers::NONE, Key::Tab)) {
                    self.girdi = oneri;
                    self.imleci_sona_al(ctx, girdi_id);
                }
            }
            if !self.girdi.contains('\n') {
                if ui.input_mut(|i| i.consume_key(Modifiers::NONE, Key::ArrowUp))
                    && !self.komut_gecmisi.is_empty()
                {
                    let idx = self.komut_gecmis_idx.unwrap_or(self.komut_gecmisi.len());
                    if let Some(yeni) = idx.checked_sub(1) {
                        if let Some(k) = self.komut_gecmisi.get(yeni) {
                            self.girdi = k.clone();
                            self.komut_gecmis_idx = Some(yeni);
                            self.imleci_sona_al(ctx, girdi_id);
                        }
                    }
                }
                if let Some(idx) = self.komut_gecmis_idx {
                    if ui.input_mut(|i| i.consume_key(Modifiers::NONE, Key::ArrowDown)) {
                        if let Some(k) = self.komut_gecmisi.get(idx + 1) {
                            self.girdi = k.clone();
                            self.komut_gecmis_idx = Some(idx + 1);
                        } else {
                            self.girdi.clear();
                            self.komut_gecmis_idx = None;
                        }
                        self.imleci_sona_al(ctx, girdi_id);
                    }
                }
            }
        }

        let odakta = ui.memory(|m| m.has_focus(girdi_id));
        let satirlar = komut_satir_sayisi(&self.girdi);
        let cerceve = egui::Frame::NONE
            .fill(r.girdi)
            .stroke(Stroke::new(1.0, if odakta { r.vurgu } else { r.kenar }))
            .corner_radius(yaricap::KART)
            .inner_margin(Margin::symmetric(bosluk::M as i8, bosluk::S as i8))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.add(
                    egui::TextEdit::multiline(&mut self.girdi)
                        .id(girdi_id)
                        .hint_text("TÜRK'e yaz… «sistem durumu», «not al …», «cargo check»")
                        .frame(egui::Frame::NONE)
                        .background_color(Color32::TRANSPARENT)
                        .margin(Margin::ZERO)
                        .desired_width(f32::INFINITY)
                        .desired_rows(satirlar)
                        .return_key(egui::KeyboardShortcut::new(Modifiers::SHIFT, Key::Enter)),
                );
                ui.horizontal(|ui| {
                    let mic_metin = if self.ses_dinliyor {
                        "⏹ Durdur"
                    } else if self.ses_ceviriyor {
                        "… Çevriliyor"
                    } else {
                        "🎤"
                    };
                    let mic = ui
                        .add_enabled(
                            whisper_hazir_mi() && !self.ses_ceviriyor,
                            egui::Button::new(mic_metin),
                        )
                        .on_hover_text("Sesli komut (Whisper)")
                        .on_disabled_hover_text(
                            "Whisper kurulu değil: .\\scripts\\whisper-kur.ps1 (Ayarlar → Ses)",
                        );
                    if mic.clicked() {
                        self.ses_mikrofon_toggle(ctx);
                    }
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if birincil_dugme(ui, &r, "Gönder ↵", !self.girdi.trim().is_empty())
                            .clicked()
                        {
                            gonder = true;
                        }
                        let ipucu = match tab_oneri(&self.girdi) {
                            Some(oneri) => format!("Tab: {oneri}"),
                            None => "Enter gönderir · Shift+Enter yeni satır · ↑ geçmiş".into(),
                        };
                        ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                            ui.add(
                                egui::Label::new(RichText::new(ipucu).small().color(r.metin_soluk))
                                    .truncate(),
                            );
                        });
                    });
                });
            });

        if gonder && !self.girdi.trim().is_empty() {
            self.turk_gonder();
            self.komut_odak_iste = true;
        }
        cerceve.response.rect
    }

    // ── Çalışma alanları ──────────────────────────────────────────────────────

    /// Ortadaki çalışma alanı. Asistan ekranında komut kutusunun alanını döndürür.
    fn calisma_alani(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) -> Option<egui::Rect> {
        let r = self.renk;
        ui.label(
            RichText::new(self.alan.baslik())
                .size(yazi::SAYFA_BASLIGI)
                .strong()
                .color(r.metin),
        );
        ikincil(ui, &r, self.alan.aciklama());
        ui.add_space(bosluk::L);

        if self.alan == Alan::Asistan {
            return self.sohbet_ve_kutu(ui, ctx);
        }
        if self.alan == Alan::Egitim {
            // Stüdyo kendi kaydırma alanlarını yönetir (editör, sekmeler)
            self.egitim_alani(ui, ctx);
            return None;
        }
        egui::ScrollArea::vertical()
            .id_salt(("turk_alan", self.alan.sira()))
            .auto_shrink([false, false])
            .show(ui, |ui| match self.alan {
                Alan::AnaSayfa => self.ana_sayfa(ui),
                Alan::Egitim => {}
                Alan::Sistem => self.sistem_alani(ui),
                Alan::Notlar => self.notlar_alani(ui),
                Alan::Rehber => self.rehber_alani(ui),
                Alan::Ayarlar => self.ayarlar_alani(ui, ctx),
                Alan::Asistan => {}
            });
        None
    }

    fn ana_sayfa(&mut self, ui: &mut egui::Ui) {
        let r = self.renk;
        // Kaynak kartları
        ui.columns(4, |s| {
            for (i, (ad, oran, alt)) in [
                (
                    "İşlemci",
                    Some(self.cpu_kullanim),
                    format!("{} · {}", self.os_ad, self.uptime_metin),
                ),
                (
                    "Bellek",
                    Some(self.ram_kullanim_oran),
                    format!("{:.1} / {:.1} GB", self.ram_kullanim_gb, self.ram_toplam_gb),
                ),
                (
                    "Disk",
                    self.disk_kullanim_oran,
                    format!(
                        "↓ {:.1}  ↑ {:.1} MB/s",
                        self.disk_io.okuma_mbps, self.disk_io.yazma_mbps
                    ),
                ),
            ]
            .into_iter()
            .enumerate()
            {
                kart(&mut s[i], &r, |ui| {
                    ui.label(RichText::new(ad).small().color(r.metin_ikincil));
                    // Ölçülemeyen değer (ör. sistem diski bulunamadı) 0% gibi
                    // sağlıklı görünmesin: «—» yazılır, çubuk boş kalır.
                    let deger = oran.map_or("—".to_string(), |o| format!("{:.0}%", o * 100.0));
                    ui.label(
                        RichText::new(deger)
                            .size(yazi::SAYI)
                            .strong()
                            .color(r.metin),
                    );
                    let o = oran.unwrap_or(0.0);
                    oran_cubugu(ui, &r, o, doluluk_rengi(&r, o), 6.0);
                    ui.add(
                        egui::Label::new(RichText::new(alt).small().color(r.metin_soluk))
                            .truncate(),
                    );
                });
            }
            kart(&mut s[3], &r, |ui| {
                ui.label(RichText::new("Vekil").small().color(r.metin_ikincil));
                let (deger, renk) = if self.vekil_istek.is_some() {
                    ("Onay bekliyor", r.hata)
                } else if self.vekil_otonom_mod {
                    ("Otonom", r.uyari)
                } else {
                    ("İzlemede", r.basari)
                };
                ui.label(RichText::new(deger).size(yazi::SAYI).strong().color(renk));
                ui.add(
                    egui::Label::new(
                        RichText::new(format!("Son: {}", self.vekil_son_eylem))
                            .small()
                            .color(r.metin_soluk),
                    )
                    .truncate(),
                );
            });
        });
        ui.add_space(bosluk::L);

        let mut eylem: Option<u8> = None;
        ui.columns(2, |s| {
            kart(&mut s[0], &r, |ui| {
                bolum_basligi(ui, &r, "Hızlı eylemler");
                ui.add_space(bosluk::XS);
                for (i, (simge, baslik, aciklama)) in [
                    (
                        "📈",
                        "Model eğit",
                        "Eğitim Stüdyosu'nu aç; XOR saniyeler içinde biter.",
                    ),
                    (
                        "🖥",
                        "Sistem durumunu sor",
                        "İşlemci, bellek ve disk özetini asistan versin.",
                    ),
                    (
                        "📝",
                        "Not al",
                        "Komut kutusuna «not al» yazar; notu sen tamamlarsın.",
                    ),
                    (
                        "✔",
                        "Hata var mı? (cargo check)",
                        "Projeyi derlemeden denetler.",
                    ),
                    ("❓", "Neler yapabilir?", "Tüm komutlar ve tanıtım turu."),
                ]
                .into_iter()
                .enumerate()
                {
                    let y = tiklanir_kart(ui, &r, false, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(simge).size(18.0).color(r.vurgu));
                            ui.vertical(|ui| {
                                ui.label(RichText::new(baslik).strong().color(r.metin));
                                ui.label(RichText::new(aciklama).small().color(r.metin_ikincil));
                            });
                        });
                    });
                    if y.clicked() {
                        eylem = Some(i as u8);
                    }
                    ui.add_space(bosluk::XS);
                }
            });

            kart(&mut s[1], &r, |ui| {
                bolum_basligi(ui, &r, "Canlı durum");
                let w = ui.available_width();
                let (rect, _) = ui.allocate_exact_size(egui::vec2(w, 110.0), Sense::hover());
                self.rezonans_ciz(ui, rect);
                ui.add_space(bosluk::S);
                bolum_basligi(ui, &r, "Son etkinlik");
                for satir in self.loglar.iter().rev().take(7) {
                    let renk = satir_rengi(&r, log_satir_turu(satir));
                    ui.add(
                        egui::Label::new(
                            RichText::new(turk_tamga_duzelt(satir))
                                .monospace()
                                .size(yazi::KUCUK)
                                .color(renk),
                        )
                        .truncate(),
                    );
                }
            });
        });
        ui.add_space(bosluk::L);

        ui.columns(2, |s| {
            kart(&mut s[0], &r, |ui| {
                bolum_basligi(ui, &r, "Son eğitim");
                if self.studyo.kayiplar.is_empty() {
                    match self.studyo.gecmis.kayitlar.first() {
                        Some(k) => soluk(
                            ui,
                            &r,
                            format!(
                                "Son çalıştırma: {} · {} · {} epoch{}",
                                k.zaman,
                                k.betik,
                                k.epoch,
                                k.en_iyi_kayip
                                    .map(|v| format!(" · en iyi kayıp {v:.4}"))
                                    .unwrap_or_default()
                            ),
                        ),
                        None => soluk(
                            ui,
                            &r,
                            "Henüz eğitim yok. Eğitim Stüdyosu'nda bir betik açıp ▶ Çalıştır'a bas.",
                        ),
                    }
                } else {
                    ikincil(
                        ui,
                        &r,
                        format!(
                            "{} · epoch {}/{} · son kayıp {:.4}",
                            self.studyo.ad(),
                            self.studyo.guncel_epoch,
                            self.studyo.toplam_epoch,
                            self.studyo.kayiplar.last().copied().unwrap_or_default()
                        ),
                    );
                    kayip_grafigi(ui, &r, &self.studyo.kayiplar, &self.studyo.dogrulama, 120.0, false);
                }
                if ui.button("Eğitim Stüdyosu'nu aç").clicked() {
                    eylem = Some(0);
                }
            });
            kart(&mut s[1], &r, |ui| {
                bolum_basligi(ui, &r, "Son notlar");
                if self.notlar.is_empty() {
                    soluk(ui, &r, "Henüz not yok. Komut kutusuna «not al …» yaz.");
                }
                for n in self.notlar.iter().take(4) {
                    ui.label(RichText::new(&n.onizleme).color(r.metin));
                    soluk(ui, &r, &n.olusturulma);
                    ui.add_space(bosluk::XS);
                }
                if ui.button("Tüm notlar").clicked() {
                    eylem = Some(10);
                }
            });
        });

        match eylem {
            Some(0) => self.alana_git(Alan::Egitim),
            Some(1) => self.komut_gonder("sistem durumu"),
            Some(2) => self.komut_hazirla("not al "),
            Some(3) => self.komut_gonder("cargo check"),
            Some(4) => self.alana_git(Alan::Rehber),
            Some(10) => self.alana_git(Alan::Notlar),
            _ => {}
        }
    }

    /// Ana sayfadaki canlı durum dalgası (asistan, ses, Vekil ve eğitimle hızlanır).
    fn rezonans_ciz(&self, ui: &egui::Ui, rect: egui::Rect) {
        let r = self.renk;
        let p = ui.painter_at(rect);
        p.rect_filled(rect, yaricap::ORTA, r.yuzey_ust);
        gokturk_tamga_filigrani(
            &p,
            rect,
            self.anim_zaman,
            self.otonom_rezonans_aktif(),
            r.vurgu,
        );
        let amp = self.rezonans_genligi()
            * if self.otonom_rezonans_aktif() {
                1.0
            } else {
                0.65
            };
        akiskan_nabiz_ciz(
            &p,
            rect.shrink(10.0),
            self.dalga_fazi,
            amp.min(rect.height() * 0.35),
            self.dalga_hiz_carpani(),
            [self.dalga_rengi(), r.vurgu, r.tunc],
        );
        let durum = if self.kritik_banner_goster() {
            "Kritik yük".to_string()
        } else if self.ses_dinliyor {
            "Dinleniyor".into()
        } else if self.ses_ceviriyor {
            "Ses yazıya çevriliyor".into()
        } else if let Some(arac) = self.otonom_arac_etiketi() {
            format!("Çalışıyor {arac}")
        } else if self.turk_dusunuyor {
            "Asistan çalışıyor".into()
        } else if self.studyo.egitim_suruyor() {
            "Eğitim sürüyor".into()
        } else {
            "Beklemede".into()
        };
        p.text(
            rect.left_bottom() + egui::vec2(10.0, -8.0),
            egui::Align2::LEFT_BOTTOM,
            durum,
            egui::FontId::proportional(yazi::KUCUK),
            r.metin_ikincil,
        );
    }

    fn sistem_alani(&mut self, ui: &mut egui::Ui) {
        let r = self.renk;
        let mut vekil_eylem: Option<u8> = None;
        ui.columns(2, |s| {
            kart(&mut s[0], &r, |ui| {
                bolum_basligi(ui, &r, "Kaynaklar");
                ui.label(
                    RichText::new(format!("{} · açık kalma {}", self.os_ad, self.uptime_metin))
                        .small()
                        .color(r.metin_soluk),
                );
                ui.add_space(bosluk::S);
                let mut satirlar = vec![
                    (
                        "İşlemci",
                        self.cpu_kullanim,
                        format!("{:.0}%", self.cpu_kullanim * 100.0),
                    ),
                    (
                        "Bellek",
                        self.ram_kullanim_oran,
                        format!(
                            "{:.0}% · {:.1} / {:.1} GB",
                            self.ram_kullanim_oran * 100.0,
                            self.ram_kullanim_gb,
                            self.ram_toplam_gb
                        ),
                    ),
                ];
                if let Some(d) = self.disk_kullanim_oran {
                    satirlar.push(("Disk", d, format!("{:.0}%", d * 100.0)));
                }
                for (ad, oran, deger) in satirlar {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(ad).color(r.metin));
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.label(RichText::new(deger).color(r.metin_ikincil));
                        });
                    });
                    oran_cubugu(ui, &r, oran, doluluk_rengi(&r, oran), 8.0);
                    ui.add_space(bosluk::S);
                }
                ui.label(
                    RichText::new(format!(
                        "Disk G/Ç  ↓ {:.1} MB/s  ·  ↑ {:.1} MB/s",
                        self.disk_io.okuma_mbps, self.disk_io.yazma_mbps
                    ))
                    .color(r.metin_ikincil),
                );
            });

            kart(&mut s[1], &r, |ui| {
                ui.horizontal(|ui| {
                    bolum_basligi(ui, &r, "Vekil");
                    if self.vekil_otonom_mod {
                        cip(ui, &r, "otonom", r.uyari);
                    } else {
                        cip(ui, &r, "izlemede", r.basari);
                    }
                });
                ikincil(
                    ui,
                    &r,
                    "Sistem çok yüklenince en çok kaynak tüketen süreçleri listeler. Otonom mod \
                     kapalıyken sen onaylamadan hiçbirini kapatmaz.",
                );
                ui.add_space(bosluk::S);
                if let Some(istek) = &self.vekil_istek {
                    ui.label(
                        RichText::new("⚠ Bu süreçleri sonlandırmak için onayın bekleniyor:")
                            .color(r.hata),
                    );
                    for kimlik in istek.surecler() {
                        ui.label(
                            RichText::new(format!("• {kimlik}"))
                                .monospace()
                                .color(r.metin),
                        );
                    }
                    ui.horizontal(|ui| {
                        if ui.button("Sonlandır").clicked() {
                            vekil_eylem = Some(1);
                        }
                        if ui.button("Vazgeç").clicked() {
                            vekil_eylem = Some(2);
                        }
                    });
                    ui.add_space(bosluk::S);
                }
                ui.label(
                    RichText::new(format!("Son eylem: {}", self.vekil_son_eylem))
                        .color(r.metin_ikincil),
                );
                if self.vekil_otonom_mod {
                    ui.label(
                        RichText::new(format!(
                            "Sonraki tarama: {:.0} sn",
                            self.vekil_sonraki_tarama_kalan()
                        ))
                        .color(r.metin_ikincil),
                    );
                }
                ui.add_space(bosluk::S);
                let etiket = if self.vekil_otonom_mod {
                    "Otonom modu kapat"
                } else {
                    "Otonom modu aç…"
                };
                if ui.button(etiket).clicked() {
                    vekil_eylem = Some(3);
                }
            });
        });
        match vekil_eylem {
            Some(1) => self.vekil_sonlandirmayi_onayla(OnayKaynagi::Pencere),
            Some(2) => self.vekil_sonlandirmayi_reddet(),
            Some(3) => self.vekil_otonom_degistir(),
            _ => {}
        }
        ui.add_space(bosluk::L);

        kart(ui, &r, |ui| {
            ui.horizontal(|ui| {
                bolum_basligi(ui, &r, "Sistem günlüğü");
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    for (etiket, filtre) in [
                        ("Sohbet", LogFiltre::Sohbet),
                        ("Derleme", LogFiltre::Derle),
                        ("Vekil", LogFiltre::Vekil),
                        ("Tümü", LogFiltre::Tum),
                    ] {
                        ui.selectable_value(&mut self.log_filtre, filtre, etiket);
                    }
                });
            });
            ui.add_space(bosluk::XS);
            egui::Frame::NONE
                .fill(r.girdi)
                .corner_radius(yaricap::ORTA)
                .inner_margin(Margin::same(bosluk::S as i8))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    egui::ScrollArea::vertical()
                        .id_salt("turk_gunluk")
                        .max_height(320.0)
                        .auto_shrink([false, true])
                        .stick_to_bottom(true)
                        .show(ui, |ui| {
                            for satir in self
                                .loglar
                                .iter()
                                .filter(|s| log_filtre_uygun(s, self.log_filtre))
                            {
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(turk_tamga_duzelt(satir))
                                            .monospace()
                                            .color(satir_rengi(&r, log_satir_turu(satir))),
                                    )
                                    .wrap(),
                                );
                            }
                        });
                });
        });
    }

    fn notlar_alani(&mut self, ui: &mut egui::Ui) {
        let r = self.renk;
        let mut not_al = false;
        ui.horizontal(|ui| {
            let w = (ui.available_width() - 220.0).max(200.0);
            let kutu = ui.add(
                egui::TextEdit::singleline(&mut self.not_arama)
                    .hint_text("Notlarda ara…")
                    .desired_width(w),
            );
            let enter = kutu.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));
            if ui.button("Ara").clicked() || enter {
                let k = self.not_arama.trim();
                self.not_arama_sonuc = if k.is_empty() {
                    None
                } else {
                    Some(notlar::hafiza_tara(k))
                };
            }
            if self.not_arama_sonuc.is_some() && ui.button("Temizle").clicked() {
                self.not_arama.clear();
                self.not_arama_sonuc = None;
            }
            if birincil_dugme(ui, &r, "+ Not al", true).clicked() {
                not_al = true;
            }
        });
        ui.add_space(bosluk::M);

        ui.columns(2, |s| {
            let ui = &mut s[0];
            let (baslik, liste) = match &self.not_arama_sonuc {
                Some(sonuc) => (format!("Arama sonuçları ({})", sonuc.len()), sonuc),
                None => (format!("Tüm notlar ({})", self.notlar.len()), &self.notlar),
            };
            bolum_basligi(ui, &r, &baslik);
            ui.add_space(bosluk::XS);
            if liste.is_empty() {
                soluk(
                    ui,
                    &r,
                    if self.not_arama_sonuc.is_some() {
                        "Eşleşen not bulunamadı."
                    } else {
                        "Henüz not yok. «+ Not al» ile ya da komut kutusuna «not al …» yazarak başla."
                    },
                );
            }
            for n in liste.iter() {
                kart(ui, &r, |ui| {
                    ui.add(egui::Label::new(RichText::new(&n.onizleme).color(r.metin)).wrap());
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(&n.olusturulma).small().color(r.metin_soluk));
                        ui.label(RichText::new("·").small().color(r.metin_soluk));
                        ui.label(RichText::new(&n.dosya_adi).small().color(r.metin_soluk))
                            .on_hover_text(n.yol.display().to_string());
                    });
                });
                ui.add_space(bosluk::S);
            }

            let ui = &mut s[1];
            kart(ui, &r, |ui| {
                bolum_basligi(ui, &r, "Semantik bellek");
                ikincil(
                    ui,
                    &r,
                    "Asistanın son mesajınla ilgili hatırladığı önceki konuşmalar.",
                );
                ui.add_space(bosluk::S);
                if self.semantik_bellek.is_empty() {
                    soluk(ui, &r, "Henüz hatırlanan bağlam yok.");
                }
                for satir in &self.semantik_bellek {
                    ui.add(
                        egui::Label::new(RichText::new(satir).small().color(r.metin_ikincil))
                            .wrap(),
                    );
                }
            });
            ui.add_space(bosluk::M);
            soluk(
                ui,
                &r,
                format!(
                    "Notlar klasörü: {}",
                    notlar::HafizaMerkezi::notlar_dizini().display()
                ),
            );
        });
        if not_al {
            self.komut_hazirla("not al ");
        }
    }

    fn rehber_alani(&mut self, ui: &mut egui::Ui) {
        let r = self.renk;
        let mut dene: Option<&'static str> = None;
        let mut model_sec: Option<&'static str> = None;
        let mut turu_baslat = false;
        ui.horizontal(|ui| {
            for (sekme, ad) in [
                (RehberSekme::Yetenekler, "Komutlar"),
                (RehberSekme::Egitim, "Model eğitimi"),
                (RehberSekme::Ozellikler, "Ekranlar ve özellikler"),
            ] {
                ui.selectable_value(&mut self.rehber_sekme, sekme, ad);
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if birincil_dugme(ui, &r, "▶ Tanıtım turunu başlat", true).clicked() {
                    turu_baslat = true;
                }
            });
        });
        ui.add_space(bosluk::M);
        match self.rehber_sekme {
            RehberSekme::Yetenekler => {
                ikincil(
                    ui,
                    &r,
                    "Asistana Türkçe yazman yeterli. «Dene» örneği komut kutusuna koyar; Enter'a \
                     basınca çalışır. «Onay ister» yazanlar çalışmadan önce onay penceresi açar.",
                );
                ui.add_space(bosluk::S);
                let mut kategori = "";
                for y in rehber::ARAC_YETENEKLERI {
                    if y.kategori != kategori {
                        kategori = y.kategori;
                        ui.add_space(bosluk::S);
                        ui.label(
                            RichText::new(kategori.to_uppercase())
                                .small()
                                .strong()
                                .color(r.tunc),
                        );
                        ui.add_space(bosluk::XS);
                    }
                    let onay = turk_sistem::otomasyon::json_veya_metin_arac(y.ornek)
                        .map(|a| a.onay_gerekir())
                        .unwrap_or(true);
                    if rehber_karti(
                        ui,
                        &r,
                        y.baslik,
                        y.aciklama,
                        Some(y.ornek),
                        Some(onay),
                        Some("Dene ↵"),
                    ) {
                        dene = Some(y.ornek);
                    }
                }
            }
            RehberSekme::Egitim => {
                ikincil(
                    ui,
                    &r,
                    "Eğitim Stüdyosu bir TÜRK betiği editörüdür: betiği aç ya da yaz, ▶ Çalıştır'a \
                     bas. Kayıp (loss) eğrisi düştükçe model öğreniyor demektir. «Aç» bir hazır \
                     modelin betiğini editöre koyar; ilk deneme için XOR'u aç.",
                );
                ui.add_space(bosluk::S);
                for m in rehber::ZOO_MODELLERI {
                    let aciklama = format!("{}\nVeri: {}", m.aciklama, m.veri);
                    if rehber_karti(ui, &r, m.baslik, &aciklama, None, None, Some("Aç")) {
                        model_sec = Some(m.id);
                    }
                }
                soluk(
                    ui,
                    &r,
                    "Stüdyoda Ctrl+S kaydeder, Ctrl+Enter (ya da F5) çalıştırır, Shift+F5 \
                     eğitim yapmadan denetler (turk check). Hatalar kendi satırında gösterilir.",
                );
            }
            RehberSekme::Ozellikler => {
                for o in rehber::OZELLIKLER {
                    let aciklama = format!("{}\nNasıl: {}", o.aciklama, o.nasil);
                    rehber_karti(ui, &r, o.baslik, &aciklama, None, None, None);
                }
            }
        }
        if let Some(ornek) = dene {
            self.komut_hazirla(ornek);
        }
        if let Some(id) = model_sec {
            self.studyo.zoo_ac(id);
            self.log_ekle(format!("▸ Rehber: model betiği açıldı — {id}"));
            self.alana_git(Alan::Egitim);
        }
        if turu_baslat {
            self.turu_baslat();
        }
    }

    fn ayarlar_alani(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let r = self.renk;

        kart(ui, &r, |ui| {
            bolum_basligi(ui, &r, "Görünüm");
            ui.add_space(bosluk::XS);
            ui.horizontal(|ui| {
                ui.label(RichText::new("Tema").color(r.metin));
                ui.add_space(bosluk::M);
                for tema in [TemaTuru::Koyu, TemaTuru::Acik] {
                    if ui
                        .selectable_label(self.ayarlar.tema == tema, tema.ad())
                        .clicked()
                        && self.ayarlar.tema != tema
                    {
                        self.tema_ayarla(ctx, tema);
                    }
                }
            });
            ui.add_space(bosluk::S);
            ui.horizontal(|ui| {
                ui.label(RichText::new("Ölçek").color(r.metin));
                ui.add_space(bosluk::M);
                let kaydirici = ui.add(
                    egui::Slider::new(&mut self.ayarlar.olcek, OLCEK_ARALIK)
                        .step_by(0.05)
                        .custom_formatter(|v, _| format!("%{:.0}", v * 100.0)),
                );
                // Sürüklerken yakınlaştırma değişirse kaydırıcı imlecin altından kayar;
                // değer bırakınca uygulanır.
                if !kaydirici.dragged() && (self.uygulanan_olcek - self.ayarlar.olcek).abs() > 0.001
                {
                    self.olcek_uygula(ctx);
                }
                if ui.button("Varsayılan").clicked() {
                    self.ayarlar.olcek = 1.0;
                    self.olcek_uygula(ctx);
                }
            });
            soluk(ui, &r, "Ctrl + / Ctrl − ile de büyütüp küçültebilirsin.");
            ui.add_space(bosluk::S);
            let mut panel = self.ayarlar.asistan_paneli;
            if ui
                .checkbox(
                    &mut panel,
                    "Asistan panelini diğer ekranlarda göster (Ctrl+J)",
                )
                .changed()
            {
                self.asistan_paneli_degistir();
            }
        });
        ui.add_space(bosluk::L);

        let guvenlik = turk_sistem::otomasyon::guvenlik::ayar();
        kart(ui, &r, |ui| {
            bolum_basligi(ui, &r, "Klasörler");
            ikincil(
                ui,
                &r,
                "TÜRK yalnızca bu klasörlere yazabilir. Liste güvenlik gereği buradan \
                 değiştirilemez; proje klasörü TURK_CALISMA_KOKU ortam değişkeniyle seçilir.",
            );
            ui.add_space(bosluk::S);
            egui::Grid::new("turk_klasorler")
                .num_columns(2)
                .spacing([bosluk::L, bosluk::S])
                .show(ui, |ui| {
                    let satir = |ui: &mut egui::Ui, ad: &str, yol: String| {
                        ui.label(RichText::new(ad).color(r.metin_ikincil));
                        ui.label(RichText::new(yol).monospace().color(r.metin));
                        ui.end_row();
                    };
                    for (i, kok) in guvenlik.izinli_kokler.iter().enumerate() {
                        satir(
                            ui,
                            if i == 0 { "Yazmaya izinli" } else { "" },
                            kok.display().to_string(),
                        );
                    }
                    satir(
                        ui,
                        "Veri",
                        turk_sistem::otomasyon::turk_sistem_veri_dizini()
                            .display()
                            .to_string(),
                    );
                    satir(
                        ui,
                        "Notlar",
                        notlar::HafizaMerkezi::notlar_dizini().display().to_string(),
                    );
                    satir(ui, "Yedekler", guvenlik.yedek_dizini.display().to_string());
                    satir(
                        ui,
                        "Denetim kaydı",
                        guvenlik.denetim_dosyasi.display().to_string(),
                    );
                    satir(
                        ui,
                        "Ayar dosyası",
                        Ayarlar::dosya_yolu().display().to_string(),
                    );
                });
        });
        ui.add_space(bosluk::L);

        kart(ui, &r, |ui| {
            ui.horizontal(|ui| {
                bolum_basligi(ui, &r, "Ses (Whisper)");
                if whisper_hazir_mi() {
                    cip(ui, &r, "hazır", r.basari);
                } else {
                    cip(ui, &r, "kurulu değil", r.uyari);
                }
            });
            egui::Grid::new("turk_whisper")
                .num_columns(2)
                .spacing([bosluk::L, bosluk::S])
                .show(ui, |ui| {
                    ui.label(RichText::new("Program").color(r.metin_ikincil));
                    ui.label(
                        RichText::new(turk_sistem::whisper_cli_yolu().display().to_string())
                            .monospace()
                            .color(r.metin),
                    );
                    ui.end_row();
                    ui.label(RichText::new("Model").color(r.metin_ikincil));
                    ui.label(
                        RichText::new(turk_sistem::whisper_model_yolu().display().to_string())
                            .monospace()
                            .color(r.metin),
                    );
                    ui.end_row();
                });
            if !whisper_hazir_mi() {
                soluk(
                    ui,
                    &r,
                    "Kurmak için PowerShell'de: .\\scripts\\whisper-kur.ps1 \
                     (TURK_WHISPER_CLI ve TURK_WHISPER_MODEL ile başka yol seçilebilir).",
                );
            }
        });
        ui.add_space(bosluk::L);

        kart(ui, &r, |ui| {
            bolum_basligi(ui, &r, "Tanıtım turu");
            ikincil(ui, &r, "Ekranın bölümlerini adım adım yeniden tanıtır.");
            if ui.button("▶ Turu başlat").clicked() {
                self.turu_baslat();
            }
        });

        if let Some(h) = &self.ayar_hatasi {
            ui.add_space(bosluk::M);
            ui.label(RichText::new(format!("✗ Ayarlar kaydedilemedi: {h}")).color(r.hata));
        }
    }

    // ── Pencereler ─────────────────────────────────────────────────────────────

    fn komut_paleti(&mut self, ctx: &egui::Context) {
        let r = self.renk;
        let bulunan = palet::filtrele(&self.palet_ogeleri, &self.palet_sorgu);
        let sorgu = self.palet_sorgu.trim().to_string();
        // Son satır: yazılanı asistana sor (sorgu boş değilse)
        let toplam = bulunan.len() + usize::from(!sorgu.is_empty());
        if toplam == 0 {
            self.palet_secim = 0;
        } else {
            self.palet_secim = self.palet_secim.min(toplam - 1);
        }

        let mut secilen: Option<usize> = None;
        if ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::ArrowDown)) && toplam > 0 {
            self.palet_secim = (self.palet_secim + 1) % toplam;
        }
        if ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::ArrowUp)) && toplam > 0 {
            self.palet_secim = (self.palet_secim + toplam - 1) % toplam;
        }
        if ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::Enter)) && toplam > 0 {
            secilen = Some(self.palet_secim);
        }

        let ekran = ctx.content_rect();
        let modal = egui::Modal::new(egui::Id::unique("turk_komut_paleti"))
            .backdrop_color(Color32::from_black_alpha(110))
            .frame(
                egui::Frame::NONE
                    .fill(r.yuzey)
                    .stroke(Stroke::new(1.0, r.kenar))
                    .corner_radius(yaricap::KART)
                    .inner_margin(Margin::same(bosluk::M as i8)),
            )
            .area(
                egui::Modal::default_area(egui::Id::unique("turk_komut_paleti_alan")).anchor(
                    egui::Align2::CENTER_TOP,
                    egui::vec2(0.0, ekran.height() * 0.12),
                ),
            )
            .show(ctx, |ui| {
                ui.set_width(560.0_f32.min(ekran.width() - 80.0));
                let kutu = ui.add(
                    egui::TextEdit::singleline(&mut self.palet_sorgu)
                        .id(egui::Id::unique("turk_palet_girdi"))
                        .hint_text("Ekran, komut ya da model ara…")
                        .desired_width(f32::INFINITY)
                        .font(egui::FontId::proportional(16.0)),
                );
                kutu.request_focus();
                if kutu.changed() {
                    self.palet_secim = 0;
                }
                ui.add_space(bosluk::S);
                egui::ScrollArea::vertical()
                    .max_height(360.0)
                    .auto_shrink([false, true])
                    .show(ui, |ui| {
                        let satir_say = bulunan.len();
                        for (sira, &i) in bulunan.iter().enumerate() {
                            let oge = &self.palet_ogeleri[i];
                            if self.palet_satiri(
                                ui,
                                &oge.baslik,
                                &oge.aciklama,
                                &oge.ipucu,
                                sira == self.palet_secim,
                            ) {
                                secilen = Some(sira);
                            }
                        }
                        if !sorgu.is_empty() {
                            let baslik = format!("Asistana sor: «{sorgu}»");
                            if self.palet_satiri(
                                ui,
                                &baslik,
                                "Yazdığını asistana komut olarak gönderir.",
                                "Enter",
                                satir_say == self.palet_secim,
                            ) {
                                secilen = Some(satir_say);
                            }
                        }
                    });
                ui.add_space(bosluk::XS);
                ui.label(
                    RichText::new("↑↓ seç  ·  Enter çalıştır  ·  Esc kapat")
                        .small()
                        .color(r.metin_soluk),
                );
            });
        if modal.should_close() {
            self.palet_acik = false;
        }
        if let Some(s) = secilen {
            let eylem = match bulunan.get(s) {
                Some(&i) => self.palet_ogeleri[i].eylem.clone(),
                None => palet::PaletEylemi::AsistanaSor(sorgu),
            };
            self.palet_eylemi_uygula(ctx, eylem);
        }
    }

    /// Paletteki tek satır; tıklanırsa `true`.
    fn palet_satiri(
        &self,
        ui: &mut egui::Ui,
        baslik: &str,
        aciklama: &str,
        ipucu: &str,
        secili: bool,
    ) -> bool {
        let r = self.renk;
        let zemin = ui.painter().add(egui::Shape::Noop);
        let ic = egui::Frame::NONE
            .inner_margin(Margin::symmetric(10, 6))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.horizontal(|ui| {
                    ui.vertical(|ui| {
                        ui.label(RichText::new(baslik).color(r.metin));
                        ui.add(
                            egui::Label::new(
                                RichText::new(aciklama).small().color(r.metin_ikincil),
                            )
                            .truncate(),
                        );
                    });
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.label(RichText::new(ipucu).small().color(r.metin_soluk));
                    });
                });
            });
        let y = ic.response.interact(Sense::click());
        if secili {
            y.scroll_to_me(None);
        }
        let dolgu = if secili {
            karistir(r.yuzey, r.vurgu, 0.16)
        } else if y.hovered() {
            r.yuzey_ust
        } else {
            Color32::TRANSPARENT
        };
        ui.painter().set(
            zemin,
            egui::Shape::rect_filled(y.rect, yaricap::ORTA, dolgu),
        );
        y.clicked()
    }

    /// Araç / zincir onayı ve Vekil otonom mod onayı pencereleri.
    fn onay_pencereleri(&mut self, ctx: &egui::Context) {
        let r = self.renk;
        if let Some(mut gorunum) = self.onay_bekleyen.take() {
            let mut karar: Option<bool> = None;
            let mesgul = self.turk_dusunuyor;
            let ekran = ctx.content_rect();
            // Pencere küçük ekranda da düğmeleri gösterir: içerik alanı ekranın yarısını aşmaz.
            let genislik = (ekran.width() - 2.0 * bosluk::XL).clamp(320.0, 640.0);
            let icerik_yuksekligi = (ekran.height() * 0.5).clamp(160.0, 460.0);
            egui::Window::new("⚠ Onayın gerekiyor")
                .collapsible(false)
                .resizable(false)
                .min_width(genislik)
                .max_width(genislik)
                .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
                .show(ctx, |ui| {
                    let adim = gorunum.pencere.adimlar.len();
                    ikincil(
                        ui,
                        &r,
                        if adim > 1 {
                            format!(
                                "Bu {adim} adımlı işlem dosya yazar, süreç başlatır ya da \
                                 sonlandırır. Her adımı ve tam metnini gözden geçir:"
                            )
                        } else {
                            "Bu işlem dosya yazar, süreç başlatır ya da sonlandırır:".to_string()
                        },
                    );
                    ui.add_space(bosluk::S);
                    egui::Frame::NONE
                        .fill(r.girdi)
                        .corner_radius(yaricap::ORTA)
                        .inner_margin(Margin::same(bosluk::S as i8))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            egui::ScrollArea::vertical()
                                .id_salt("turk_onay_adimlari")
                                .max_height(icerik_yuksekligi)
                                .auto_shrink([false, true])
                                .show(ui, |ui| onay_adimlarini_ciz(ui, &r, &mut gorunum));
                        });
                    if let Some(kok) = &gorunum.pencere.kok_notu {
                        ui.add_space(bosluk::XS);
                        ikincil(ui, &r, kok);
                    }
                    ui.add_space(bosluk::S);
                    soluk(
                        ui,
                        &r,
                        "Her adım denetim kaydına yazılır; düzenlenen dosyaların yedeği alınır.",
                    );
                    ui.add_space(bosluk::M);
                    ui.horizontal(|ui| {
                        if birincil_dugme(ui, &r, "Onayla", !mesgul).clicked() {
                            karar = Some(true);
                        }
                        if ui
                            .add_enabled(!mesgul, egui::Button::new("Reddet"))
                            .clicked()
                        {
                            karar = Some(false);
                        }
                    });
                });
            match karar {
                // Karar, pencerenin gösterdiği isteğin kimliğiyle bildirilir (ADR-0012).
                Some(k) => match gorunum.kimlik {
                    Some(kimlik) if k => self.onay_ver(kimlik),
                    Some(kimlik) => self.onay_reddet(kimlik),
                    None => self.log_ekle(format!(
                        "ℹ Önizleme kapatıldı ({}): örnek işlem, hiçbir şey çalıştırılmadı.",
                        if k { "Onayla" } else { "Reddet" }
                    )),
                },
                None => self.onay_bekleyen = Some(gorunum),
            }
        }

        if let Some(istek) = &self.vekil_otonom_istek {
            let mut karar: Option<bool> = None;
            // Metin kütüphaneden gelir: pencere, onaylanacak isteğin kendisini gösterir.
            let metin = istek
                .pencere()
                .adimlar
                .first()
                .map(|a| a.ozet.clone())
                .unwrap_or_default();
            egui::Window::new("⚠ Vekil otonom mod")
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
                .show(ctx, |ui| {
                    ui.set_max_width(480.0);
                    ikincil(ui, &r, metin);
                    ui.add_space(bosluk::M);
                    ui.horizontal(|ui| {
                        if birincil_dugme(ui, &r, "Otonom modu aç", true).clicked() {
                            karar = Some(true);
                        }
                        if ui.button("Vazgeç").clicked() {
                            karar = Some(false);
                        }
                    });
                });
            if let Some(k) = karar {
                self.vekil_otonom_karari(k);
            }
        }
    }

    /// Tanıtım turu: sırayla bir bölgeyi vurgular ve kısa açıklama gösterir.
    fn tur_ciz(&mut self, ctx: &egui::Context) {
        let r = self.renk;
        let Some(i) = self.tur_adim else {
            return;
        };
        let Some(adim) = rehber::TUR.get(i) else {
            self.tur_adim = None;
            return;
        };
        let Some(hedef) = self.bolgeler[bolge_indeksi(adim.hedef)] else {
            // Bölge bu karede çizilmedi (ör. asistan paneli kapalı): görünür yap.
            if matches!(adim.hedef, TurHedefi::Sag | TurHedefi::Komut) {
                self.turu_baslat();
                self.tur_adim = Some(i);
            }
            return;
        };

        let ekran = ctx.content_rect();
        let boya = ctx.layer_painter(egui::LayerId::new(
            egui::Order::Middle,
            egui::Id::unique("turk_rehber_turu"),
        ));
        let karanlik = Color32::from_black_alpha(150);
        for parca in [
            egui::Rect::from_min_max(ekran.min, egui::pos2(ekran.max.x, hedef.min.y)),
            egui::Rect::from_min_max(egui::pos2(ekran.min.x, hedef.max.y), ekran.max),
            egui::Rect::from_min_max(
                egui::pos2(ekran.min.x, hedef.min.y),
                egui::pos2(hedef.min.x, hedef.max.y),
            ),
            egui::Rect::from_min_max(
                egui::pos2(hedef.max.x, hedef.min.y),
                egui::pos2(ekran.max.x, hedef.max.y),
            ),
        ] {
            boya.rect_filled(parca, 0.0, karanlik);
        }
        let nabiz = 0.7 + (self.anim_zaman * 3.0).sin() * 0.3;
        boya.rect_stroke(
            hedef.shrink(2.0),
            6.0,
            Stroke::new(2.5, r.vurgu.linear_multiply(nabiz)),
            egui::StrokeKind::Inside,
        );

        let (konum, pivot) = match adim.hedef {
            TurHedefi::Ust => (
                hedef.center_bottom() + egui::vec2(0.0, 16.0),
                egui::Align2::CENTER_TOP,
            ),
            TurHedefi::Sol => (
                hedef.right_center() + egui::vec2(16.0, 0.0),
                egui::Align2::LEFT_CENTER,
            ),
            TurHedefi::Orta => (hedef.center(), egui::Align2::CENTER_CENTER),
            TurHedefi::Sag => (
                hedef.left_center() - egui::vec2(16.0, 0.0),
                egui::Align2::RIGHT_CENTER,
            ),
            TurHedefi::Komut => (
                hedef.center_top() - egui::vec2(0.0, 16.0),
                egui::Align2::CENTER_BOTTOM,
            ),
        };

        let son = i + 1 == rehber::TUR.len();
        let mut sonraki: Option<Option<usize>> = None;
        egui::Window::new(format!("{} ({}/{})", adim.baslik, i + 1, rehber::TUR.len()))
            .id(egui::Id::unique("turk_rehber_tur_penceresi"))
            .collapsible(false)
            .resizable(false)
            .pivot(pivot)
            .fixed_pos(konum)
            .default_width(360.0)
            .order(egui::Order::Foreground)
            .show(ctx, |ui| {
                ui.set_max_width(360.0);
                ui.add(egui::Label::new(RichText::new(adim.metin).color(r.metin)).wrap());
                ui.add_space(bosluk::M);
                ui.horizontal(|ui| {
                    if ui.button("Turu geç").clicked() {
                        sonraki = Some(None);
                    }
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let ileri = if son { "Bitir ✓" } else { "İleri ▶" };
                        if birincil_dugme(ui, &r, ileri, true).clicked() {
                            sonraki = Some(if son { None } else { Some(i + 1) });
                        }
                        if i > 0 && ui.button("◀ Geri").clicked() {
                            sonraki = Some(Some(i - 1));
                        }
                    });
                });
            });

        if let Some(yeni) = sonraki {
            self.tur_adim = yeni;
            if yeni.is_none() {
                rehber::tur_goruldu_isaretle();
                self.log_ekle("▸ Rehber turu tamamlandı — tekrar görmek için «rehber» yaz.");
            }
        }
    }
}

/// Eğitim (ve varsa doğrulama) kaybı eğrisi.
pub(super) fn kayip_grafigi(
    ui: &mut egui::Ui,
    r: &Renkler,
    kayiplar: &[f64],
    dogrulama: &[f64],
    yukseklik: f32,
    eksenler: bool,
) {
    let noktalar = |v: &[f64]| -> PlotPoints {
        v.iter()
            .enumerate()
            .map(|(i, &y)| [i as f64 + 1.0, y])
            .collect()
    };
    let mut plot = Plot::new(("turk_kayip", eksenler))
        .height(yukseklik)
        .allow_zoom(false)
        .allow_drag(false)
        .allow_scroll(false)
        .show_grid([eksenler, eksenler])
        .show_axes([eksenler, eksenler]);
    if eksenler {
        plot = plot
            .legend(Legend::default())
            .x_axis_label("epoch")
            .y_axis_label("kayıp");
    }
    plot.show(ui, |p| {
        p.line(
            Line::new("eğitim kaybı", noktalar(kayiplar))
                .color(r.vurgu)
                .width(2.0_f32),
        );
        if !dogrulama.is_empty() {
            p.line(
                Line::new("doğrulama kaybı", noktalar(dogrulama))
                    .color(r.tunc)
                    .width(2.0_f32),
            );
        }
    });
}

// ── Onay penceresi içeriği ─────────────────────────────────────────────────────

/// Tam metin kutusunun en fazla yüksekliği; daha uzun metin kutu içinde kaydırılır.
const TAM_METIN_YUKSEKLIK: f32 = 170.0;

/// Onay penceresinin içeriği ve tam metinlerin pencere genişliğine göre bölünmüş satırları.
/// Satırlar yalnız genişlik değişince yeniden bölünür; megabaytlık içerik her karede
/// baştan işlenmez.
pub(crate) struct OnayGorunumu {
    /// Pencerenin gösterdiği onay isteğinin kimliği; karar bununla bildirilir. `None` yalnız
    /// `TURK_ONAY_ONIZLEME` örneğinde: asistanda bekleyen işlem yok, düğmeler yalnız kapatır.
    kimlik: Option<OnayKimligi>,
    pub(crate) pencere: OnayPenceresi,
    /// (sütun sayısı, adım başına bölünmüş satırlar)
    bolunmus: Option<(usize, Vec<Vec<String>>)>,
}

impl OnayGorunumu {
    pub(crate) fn yeni(kimlik: OnayKimligi, pencere: OnayPenceresi) -> Self {
        Self {
            kimlik: Some(kimlik),
            pencere,
            bolunmus: None,
        }
    }

    /// Pencerenin gösterdiği onay isteğinin kimliği (önizlemede `None`).
    pub(crate) fn kimlik(&self) -> Option<OnayKimligi> {
        self.kimlik
    }

    fn satirlar(&mut self, sutun: usize) -> &[Vec<String>] {
        if self.bolunmus.as_ref().map(|(s, _)| *s) != Some(sutun) {
            let v = self
                .pencere
                .adimlar
                .iter()
                .map(|a| {
                    a.tam_metin
                        .as_ref()
                        .map(|t| onay_penceresi::satirlara_bol(&t.metin, sutun))
                        .unwrap_or_default()
                })
                .collect();
            self.bolunmus = Some((sutun, v));
        }
        &self.bolunmus.as_ref().expect("bölünmüş satırlar").1
    }
}

/// Adımlar: özet, altında (varsa) başlıklı tam metin kutusu. Tam metin eş aralıklı yazıyla
/// sabit genişlikte satırlara bölünür ve yalnız görünen satırlar çizilir.
fn onay_adimlarini_ciz(ui: &mut egui::Ui, r: &Renkler, g: &mut OnayGorunumu) {
    let yazi_tipi = egui::FontId::monospace(yazi::KOD);
    let (harf, satir_yuk) =
        ui.fonts_mut(|f| (f.glyph_width(&yazi_tipi, 'M'), f.row_height(&yazi_tipi)));
    // Kutunun iç boşluğu ve kaydırma çubuğu için pay bırakılır.
    let sutun = (((ui.available_width() - 2.0 * bosluk::S - 14.0) / harf).floor() as usize).max(20);
    let zincir = g.pencere.zincir;
    let basliklar: Vec<(String, Option<(String, bool)>)> = g
        .pencere
        .adimlar
        .iter()
        .enumerate()
        .map(|(i, a)| {
            let tam = a
                .tam_metin
                .as_ref()
                .map(|t| (t.baslik(zincir.then_some(i + 1)), t.gizli_karakter));
            (a.ozet.clone(), tam)
        })
        .collect();
    let satirlar = g.satirlar(sutun);
    for (i, (ozet, tam)) in basliklar.into_iter().enumerate() {
        if i > 0 {
            ui.add_space(bosluk::XS);
            ui.separator();
        }
        ui.add(egui::Label::new(RichText::new(ozet).monospace().color(r.metin)).wrap());
        let Some((baslik, gizli)) = tam else { continue };
        ui.add_space(bosluk::XS);
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new(baslik).small().color(r.metin_ikincil));
            if gizli {
                ui.label(
                    RichText::new("⚠ gizli karakter var, ‹U+…› olarak gösterildi")
                        .small()
                        .color(r.uyari),
                );
            }
        });
        let bolum = &satirlar[i];
        egui::Frame::NONE
            .fill(r.zemin)
            .stroke(Stroke::new(1.0, r.kenar))
            .corner_radius(yaricap::KUCUK)
            .inner_margin(Margin::same(bosluk::XS as i8))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                egui::ScrollArea::vertical()
                    .id_salt(("turk_onay_tam_metin", i))
                    .max_height(TAM_METIN_YUKSEKLIK)
                    .auto_shrink([false, true])
                    .show_rows(ui, satir_yuk, bolum.len(), |ui, aralik| {
                        for s in &bolum[aralik] {
                            ui.add(egui::Label::new(isaretli_satir(s, &yazi_tipi, r)).extend());
                        }
                    });
            });
    }
}

/// Tam metin satırı: gizli karakter işaretleri (‹U+202E›) uyarı renginde ve zeminle, gerçek
/// metinden ayırt edilsin diye.
fn isaretli_satir(s: &str, yazi_tipi: &egui::FontId, r: &Renkler) -> egui::text::LayoutJob {
    let duz = egui::TextFormat::simple(yazi_tipi.clone(), r.metin);
    let isaret = egui::TextFormat {
        color: r.uyari,
        background: karistir(r.zemin, r.uyari, 0.18),
        ..duz.clone()
    };
    let mut is = egui::text::LayoutJob::default();
    let mut i = 0;
    for a in onay_penceresi::isaret_araliklari(s) {
        is.append(&s[i..a.start], 0.0, duz.clone());
        is.append(&s[a.clone()], 0.0, isaret.clone());
        i = a.end;
    }
    is.append(&s[i..], 0.0, duz);
    is
}

/// Yalnız hata ayıklama derlemesi: `TURK_ONAY_ONIZLEME=zincir|uzun` ile uygulama onay
/// penceresi örnek içerikle açık başlar (arayüzü elle ve farklı işletim sistemlerinde görsel
/// denemek için). Örnek işlem asistana verilmez; «Onayla» hiçbir şey çalıştırmaz.
pub(crate) fn onay_onizlemesi() -> Option<OnayGorunumu> {
    if !onay_onizlemesi_acik() {
        return None;
    }
    let tur = std::env::var("TURK_ONAY_ONIZLEME").ok()?;
    let islem = onay_penceresi::ornek_islem(&tur)?;
    Some(OnayGorunumu {
        kimlik: None,
        pencere: islem.onay_penceresi(),
        bolunmus: None,
    })
}

/// Önizleme kipi açık mı (tanıtım turu o zaman gösterilmez).
pub(crate) fn onay_onizlemesi_acik() -> bool {
    cfg!(debug_assertions) && std::env::var_os("TURK_ONAY_ONIZLEME").is_some()
}
