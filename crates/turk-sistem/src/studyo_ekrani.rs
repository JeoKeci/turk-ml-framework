//! Eğitim Stüdyosu ekranı: araç çubuğu, satır numaralı ve renklendirilmiş betik
//! editörü (hatalar kendi satırında), kayıp eğrisi ve Çıktı / Sorunlar / Veri /
//! Model / Geçmiş sekmeleri.

use super::*;
use crate::ekranlar::{
    birincil_dugme, bolum_basligi, cip, durum_noktasi, ikincil, kart, kayip_grafigi, soluk,
};
use crate::studyo::{AcilacakBetik, CiktiTuru, StudyoSekme};
use egui::text::{CCursor, CCursorRange, LayoutJob};
use egui::{Align, Color32, FontId, Layout, Margin, RichText, Sense, Stroke, TextFormat};
use turk_sistem::arayuz::studyo::{self as cekirdek, ParcaTuru, ORNEKLER, YENI_BETIK};
use turk_sistem::arayuz::tasarim::{bosluk, karistir, yaricap, yazi};

const EDITOR_ID: &str = "turk_studyo_editor";
/// CSV önizlemede gösterilen en fazla sütun (MNIST'te 785 sütun var).
const AZAMI_ONIZLEME_SUTUN: usize = 12;
/// Bu genişliğin altında editör ve sekmeler alt alta dizilir.
const YAN_YANA_GENISLIK: f32 = 860.0;

fn parca_rengi(r: &Renkler, t: ParcaTuru) -> Color32 {
    match t {
        ParcaTuru::Duz => r.metin,
        ParcaTuru::Yorum => r.metin_soluk,
        ParcaTuru::Metin => r.tunc,
        ParcaTuru::Sayi => r.bilgi,
        ParcaTuru::Komut => r.vurgu,
        ParcaTuru::Anahtar => r.uyari,
    }
}

/// Kaynağı renklendirilmiş, satır kaydırmasız bir metin düzenine çevirir.
fn renkli_duzen(kaynak: &str, font: &FontId, r: &Renkler) -> LayoutJob {
    let mut is = LayoutJob::default();
    for (aralik, tur) in cekirdek::renklendir(kaynak) {
        is.append(
            &kaynak[aralik],
            0.0,
            TextFormat::simple(font.clone(), parca_rengi(r, tur)),
        );
    }
    is
}

/// `[ 12] …` biçimindeki çıktı satırının satır numarası.
fn cikti_satir_no(metin: &str) -> Option<usize> {
    let ic = metin.strip_prefix('[')?.split_once(']')?.0;
    ic.trim().parse().ok()
}

impl TurkSistemGui {
    pub(crate) fn egitim_alani(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        self.studyo_arac_cubugu(ui);
        ui.add_space(bosluk::XS);
        self.studyo_durum_satiri(ui);
        ui.add_space(bosluk::S);

        let w = ui.available_width();
        let h = ui.available_height().max(320.0);
        if w >= YAN_YANA_GENISLIK {
            let sol = (w * 0.56).max(420.0);
            ui.horizontal_top(|ui| {
                ui.allocate_ui_with_layout(
                    egui::vec2(sol, h),
                    Layout::top_down(Align::Min),
                    |ui| self.betik_editoru(ui, h),
                );
                ui.add_space(bosluk::M);
                let kalan = ui.available_width();
                ui.allocate_ui_with_layout(
                    egui::vec2(kalan, h),
                    Layout::top_down(Align::Min),
                    |ui| self.studyo_yan_panel(ui, true),
                );
            });
        } else {
            self.betik_editoru(ui, (h * 0.5).max(220.0));
            ui.add_space(bosluk::S);
            self.studyo_yan_panel(ui, false);
        }
        self.studyo_onay_pencereleri(ctx);
    }

    fn studyo_arac_cubugu(&mut self, ui: &mut egui::Ui) {
        let r = self.renk;
        let calisiyor = self.studyo.calisiyor();
        ui.horizontal(|ui| {
            if ui.button("Yeni").clicked() {
                self.studyo.ac_iste(AcilacakBetik {
                    kaynak: YENI_BETIK.to_string(),
                    yol: None,
                    aciklama: "Yeni betik".into(),
                });
            }
            if ui.button("Aç…").on_hover_text("Ctrl+O").clicked() {
                self.studyo.dosya_ac_diyalogu();
            }
            ui.menu_button("Örnekler ▾", |ui| {
                ui.label(
                    RichText::new("Veri gerektirmez")
                        .small()
                        .color(r.metin_soluk),
                );
                for o in ORNEKLER {
                    if ui.button(o.baslik).on_hover_text(o.aciklama).clicked() {
                        self.studyo.ac_iste(AcilacakBetik {
                            kaynak: o.kaynak.to_string(),
                            yol: None,
                            aciklama: format!("Örnek açıldı: {}", o.baslik),
                        });
                        ui.close();
                    }
                }
                ui.separator();
                ui.label(RichText::new("Model Zoo").small().color(r.metin_soluk));
                for m in rehber::ZOO_MODELLERI {
                    if ui.button(m.baslik).on_hover_text(m.veri).clicked() {
                        self.studyo.zoo_ac(m.id);
                        ui.close();
                    }
                }
            });
            let kaydedilebilir = self.studyo.degisti() || self.studyo.yol.is_none();
            if ui
                .add_enabled(kaydedilebilir, egui::Button::new("Kaydet"))
                .on_hover_text("Ctrl+S")
                .clicked()
            {
                self.studyo.kaydet(false);
            }
            if ui
                .button("Farklı kaydet…")
                .on_hover_text("Ctrl+Shift+S")
                .clicked()
            {
                self.studyo.kaydet(true);
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if calisiyor {
                    if ui
                        .add(
                            egui::Button::new(RichText::new("■ Durdur").strong().color(r.hata))
                                .min_size(egui::vec2(0.0, 30.0)),
                        )
                        .on_hover_text("Çalışan betiği (ve eğitimi) durdurur")
                        .clicked()
                    {
                        self.studyo.durdur();
                    }
                } else if birincil_dugme(ui, &r, "▶ Çalıştır", true)
                    .on_hover_text(
                        "Betiği çalıştırır, egit() varsa modeli eğitir · Ctrl+Enter / F5",
                    )
                    .clicked()
                {
                    self.studyo.calistir(false);
                }
                if ui
                    .add_enabled(!calisiyor, egui::Button::new("Denetle"))
                    .on_hover_text("Eğitim yapmadan bütün betiği denetler (turk check) · Shift+F5")
                    .clicked()
                {
                    self.studyo.calistir(true);
                }
            });
        });
    }

    fn studyo_durum_satiri(&mut self, ui: &mut egui::Ui) {
        let r = self.renk;
        let sorun = self.studyo.tum_tanilar().count();
        ui.horizontal(|ui| {
            // Dosya adı (kaydedilmemişse ●); üstüne gelince tam yol
            let ad = if self.studyo.degisti() {
                format!("{} ●", self.studyo.ad())
            } else {
                self.studyo.ad()
            };
            let yol = self
                .studyo
                .yol
                .as_ref()
                .map(|y| y.display().to_string())
                .unwrap_or_else(|| "Henüz kaydedilmedi".into());
            ui.label(RichText::new(ad).monospace().color(r.metin))
                .on_hover_text(yol);
            ui.separator();
            let renk = if self.studyo.calisiyor() {
                r.bilgi
            } else if sorun > 0 {
                r.hata
            } else {
                r.basari
            };
            // Dönen gösterge her karede yeniden çizim ister; pencere arka plandayken
            // 60 kare çizilmesin diye yerine sabit nokta konur.
            if self.studyo.calisiyor() && ui.input(|i| i.focused) {
                ui.spinner();
            } else {
                durum_noktasi(ui, renk);
            }
            ui.label(RichText::new(&self.studyo.durum).color(r.metin_ikincil));
            if sorun > 0 && !self.studyo.calisiyor() {
                cip(ui, &r, &format!("{sorun} sorun"), r.hata);
            }
            if let Some((metin, basarili)) = &self.studyo.bildiri {
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let renk = if *basarili { r.metin_soluk } else { r.hata };
                    ui.add(egui::Label::new(RichText::new(metin).small().color(renk)).truncate());
                });
            }
        });
        if self.studyo.egitim_suruyor() && self.studyo.toplam_epoch > 0 {
            ui.add(
                egui::ProgressBar::new(self.studyo.epoch_orani())
                    .desired_height(6.0)
                    .fill(r.vurgu),
            );
        }
    }

    fn betik_editoru(&mut self, ui: &mut egui::Ui, yukseklik: f32) {
        let r = self.renk;
        let font = FontId::monospace(yazi::KOD);
        let satir_h = ui.fonts_mut(|f| f.row_height(&font));
        let rakam_w = ui.fonts_mut(|f| f.glyph_width(&font, '0'));
        let satir_sayisi = self.studyo.kaynak.split('\n').count();
        let oluk_w = satir_sayisi.to_string().len().max(2) as f32 * rakam_w + 24.0;
        let tanilar: Vec<(usize, String)> = self
            .studyo
            .tum_tanilar()
            .filter(|t| t.bu_dosyada())
            .map(|t| (t.satir, t.mesaj.clone()))
            .collect();
        let aktif = self.studyo.aktif_satir;
        let git = self.studyo.git_satir.take();
        let ic_h = (yukseklik - 10.0).max(160.0);

        egui::Frame::NONE
            .fill(r.girdi)
            .stroke(Stroke::new(1.0, r.kenar))
            .corner_radius(yaricap::ORTA)
            .inner_margin(Margin::same(4))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.set_height(ic_h);
                egui::ScrollArea::both()
                    .id_salt("turk_studyo_editor_kaydirma")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        ui.horizontal_top(|ui| {
                            ui.spacing_mut().item_spacing.x = 0.0;
                            let (oluk, _) = ui.allocate_exact_size(
                                egui::vec2(oluk_w, satir_sayisi as f32 * satir_h),
                                Sense::hover(),
                            );
                            let zemin = ui.painter().add(egui::Shape::Noop);
                            let mut layouter =
                                |ui: &egui::Ui, buf: &dyn egui::TextBuffer, _w: f32| {
                                    ui.fonts_mut(|f| {
                                        f.layout_job(renkli_duzen(buf.as_str(), &font, &r))
                                    })
                                };
                            let satir_hedefi = ((ic_h - 8.0) / satir_h).floor().max(4.0) as usize;
                            let cikti = egui::TextEdit::multiline(&mut self.studyo.kaynak)
                                .id(egui::Id::unique(EDITOR_ID))
                                .font(font.clone())
                                .code_editor()
                                .lock_focus(true)
                                .frame(egui::Frame::NONE)
                                .margin(Margin::symmetric(6, 0))
                                .desired_width(f32::INFINITY)
                                .desired_rows(satir_hedefi)
                                .layouter(&mut layouter)
                                .show(ui);

                            // Satır numaraları, hata ve çalışan satır vurguları
                            let p = ui.painter();
                            let mut zeminler = Vec::new();
                            let sag = cikti.response.rect.right().max(ui.clip_rect().right());
                            let kucuk = FontId::monospace(yazi::KUCUK);
                            for (i, satir) in cikti.galley.rows.iter().enumerate() {
                                let no = i + 1;
                                let rr = satir.rect().translate(cikti.galley_pos.to_vec2());
                                let tam = egui::Rect::from_x_y_ranges(
                                    oluk.left()..=sag,
                                    rr.top()..=rr.bottom(),
                                );
                                let tani = tanilar.iter().find(|(s, _)| *s == no);
                                if let Some((_, mesaj)) = tani {
                                    zeminler.push(egui::Shape::rect_filled(
                                        tam,
                                        0.0,
                                        karistir(r.girdi, r.hata, 0.16),
                                    ));
                                    p.circle_filled(
                                        egui::pos2(oluk.left() + 7.0, rr.center().y),
                                        3.0,
                                        r.hata,
                                    );
                                    p.text(
                                        egui::pos2(rr.right() + 28.0, rr.center().y),
                                        egui::Align2::LEFT_CENTER,
                                        format!("← {mesaj}"),
                                        kucuk.clone(),
                                        r.hata,
                                    );
                                } else if aktif == Some(no) {
                                    zeminler.push(egui::Shape::rect_filled(
                                        tam,
                                        0.0,
                                        karistir(r.girdi, r.bilgi, 0.18),
                                    ));
                                }
                                let renk = if tani.is_some() {
                                    r.hata
                                } else if aktif == Some(no) {
                                    r.bilgi
                                } else {
                                    r.metin_soluk
                                };
                                p.text(
                                    egui::pos2(oluk.right() - 10.0, rr.center().y),
                                    egui::Align2::RIGHT_CENTER,
                                    no.to_string(),
                                    kucuk.clone(),
                                    renk,
                                );
                            }
                            p.set(zemin, egui::Shape::Vec(zeminler));

                            if let Some(n) = git.filter(|n| *n > 0) {
                                let ofset: usize = self
                                    .studyo
                                    .kaynak
                                    .split('\n')
                                    .take(n - 1)
                                    .map(|s| s.chars().count() + 1)
                                    .sum();
                                let mut durum = cikti.state.clone();
                                durum
                                    .cursor
                                    .set_char_range(Some(CCursorRange::one(CCursor::new(ofset))));
                                durum.store(ui.ctx(), cikti.response.id);
                                ui.memory_mut(|m| m.request_focus(cikti.response.id));
                                if let Some(satir) = cikti.galley.rows.get(n - 1) {
                                    let rr = satir.rect().translate(cikti.galley_pos.to_vec2());
                                    ui.scroll_to_rect(rr, Some(Align::Center));
                                }
                            }
                            if cikti.response.changed() {
                                self.studyo.kaynak_degisti();
                            }
                        });
                    });
            });
    }

    /// Kayıp eğrisi ve sekmeler. `genis` değilse (editörün altında) eğri yalnızca
    /// veri varken ve küçük çizilir.
    fn studyo_yan_panel(&mut self, ui: &mut egui::Ui, genis: bool) {
        let r = self.renk;
        if !genis && self.studyo.kayiplar.is_empty() {
            // yer sekmelere kalsın
        } else if !genis {
            kayip_grafigi(
                ui,
                &r,
                &self.studyo.kayiplar,
                &self.studyo.dogrulama,
                110.0,
                false,
            );
            ui.add_space(bosluk::XS);
        } else {
            self.kayip_karti(ui);
            ui.add_space(bosluk::S);
        }
        self.studyo_sekmeleri(ui);
    }

    fn kayip_karti(&mut self, ui: &mut egui::Ui) {
        let r = self.renk;
        kart(ui, &r, |ui| {
            ui.horizontal(|ui| {
                bolum_basligi(ui, &r, "Kayıp eğrisi");
                if self.studyo.guncel_epoch > 0 {
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let son = self.studyo.kayiplar.last().copied().unwrap_or_default();
                        ui.label(
                            RichText::new(format!(
                                "epoch {}/{} · {son:.4}",
                                self.studyo.guncel_epoch, self.studyo.toplam_epoch
                            ))
                            .small()
                            .color(r.metin_ikincil),
                        );
                    });
                }
            });
            if self.studyo.kayiplar.is_empty() {
                let (rect, _) =
                    ui.allocate_exact_size(egui::vec2(ui.available_width(), 150.0), Sense::hover());
                ui.painter().text(
                    rect.center(),
                    egui::Align2::CENTER_CENTER,
                    "Betikte egit(…) çalışınca kayıp eğrisi burada çizilir.\n\
                     Eğri düştükçe model öğreniyor demektir.",
                    egui::FontId::proportional(yazi::KUCUK),
                    r.metin_soluk,
                );
            } else {
                kayip_grafigi(
                    ui,
                    &r,
                    &self.studyo.kayiplar,
                    &self.studyo.dogrulama,
                    170.0,
                    true,
                );
            }
        });
    }

    fn studyo_sekmeleri(&mut self, ui: &mut egui::Ui) {
        let sorun = self.studyo.tum_tanilar().count();
        ui.horizontal(|ui| {
            for (sekme, ad) in [
                (StudyoSekme::Cikti, "Çıktı".to_string()),
                (
                    StudyoSekme::Sorunlar,
                    if sorun > 0 {
                        format!("Sorunlar ({sorun})")
                    } else {
                        "Sorunlar".into()
                    },
                ),
                (StudyoSekme::Veri, "Veri".into()),
                (StudyoSekme::Model, "Model ve tahmin".into()),
                (StudyoSekme::Gecmis, "Geçmiş".into()),
            ] {
                ui.selectable_value(&mut self.studyo.sekme, sekme, ad);
            }
        });
        ui.separator();
        let sekme = self.studyo.sekme;
        egui::ScrollArea::vertical()
            .id_salt(("turk_studyo_sekme", sekme as u8))
            .auto_shrink([false, false])
            .stick_to_bottom(sekme == StudyoSekme::Cikti)
            .show(ui, |ui| match sekme {
                StudyoSekme::Cikti => self.sekme_cikti(ui),
                StudyoSekme::Sorunlar => self.sekme_sorunlar(ui),
                StudyoSekme::Veri => self.sekme_veri(ui),
                StudyoSekme::Model => self.sekme_model(ui),
                StudyoSekme::Gecmis => self.sekme_gecmis(ui),
            });
    }

    fn sekme_cikti(&mut self, ui: &mut egui::Ui) {
        let r = self.renk;
        if self.studyo.cikti.is_empty() {
            soluk(
                ui,
                &r,
                "▶ Çalıştır'a basınca betiğin komutları, yazdir() çıktıları ve tahmin \
                 sonuçları burada görünür. Bir komut satırına tıklamak editörde o satıra gider.",
            );
            return;
        }
        let mut git = None;
        for (tur, metin) in &self.studyo.cikti {
            let renk = match tur {
                CiktiTuru::Komut => r.metin_ikincil,
                CiktiTuru::Sonuc => r.metin,
                CiktiTuru::Bilgi => r.bilgi,
                CiktiTuru::Basari => r.basari,
                CiktiTuru::Hata => r.hata,
            };
            let etiket = egui::Label::new(
                RichText::new(metin)
                    .monospace()
                    .size(yazi::KUCUK)
                    .color(renk),
            )
            .wrap();
            if *tur == CiktiTuru::Komut {
                let y = ui
                    .add(etiket.sense(Sense::click()))
                    .on_hover_cursor(egui::CursorIcon::PointingHand);
                if y.clicked() {
                    git = cikti_satir_no(metin);
                }
            } else {
                ui.add(etiket);
            }
        }
        if git.is_some() {
            self.studyo.git_satir = git;
        }
    }

    fn sekme_sorunlar(&mut self, ui: &mut egui::Ui) {
        let r = self.renk;
        let mut git = None;
        let calisma = self.studyo.calisma_tanilari.len();
        for (i, t) in self.studyo.tum_tanilar().enumerate() {
            ui.horizontal_top(|ui| {
                let yer = match (&t.dosya, t.satir) {
                    (Some(d), s) => format!("{d} · {s}"),
                    (None, 0) => "genel".into(),
                    (None, s) => format!("satır {s}"),
                };
                cip(ui, &r, &yer, r.hata);
                ui.add_space(bosluk::S);
                let y = ui.add(
                    egui::Label::new(RichText::new(&t.mesaj).color(r.metin))
                        .wrap()
                        .sense(Sense::click()),
                );
                if t.bu_dosyada() && y.clicked() {
                    git = Some(t.satir);
                }
            });
            if i + 1 == calisma && calisma > 0 {
                soluk(ui, &r, "↑ son çalıştırmadan · betiği değiştirince silinir");
            }
            ui.add_space(bosluk::XS);
        }
        if self.studyo.tum_tanilar().next().is_none() {
            ui.label(RichText::new("✓ Sorun bulunmadı").color(r.basari));
            soluk(
                ui,
                &r,
                "Yazarken sözdizimi ve ad denetimi kendiliğinden yapılır. «Denetle» bunun \
                 üstüne model komutlarını eğitim yapmadan işletir (turk check).",
            );
        }
        if git.is_some() {
            self.studyo.git_satir = git;
        }
    }

    fn sekme_veri(&mut self, ui: &mut egui::Ui) {
        let r = self.renk;
        if self.studyo.csv.is_none() {
            // Sekme açıkken betikte bir CSV varsa kendiliğinden önizlenir
            self.studyo.csv_betikten_yenile();
        }
        ui.horizontal(|ui| {
            if ui.button("CSV seç…").clicked() {
                self.studyo.csv_sec();
            }
            if ui
                .button("Betikteki veriyi önizle")
                .on_hover_text("Betikteki ilk veri_yukle(\"….csv\") dosyasını açar")
                .clicked()
            {
                self.studyo.csv_betikten_yenile();
            }
            if matches!(self.studyo.csv, Some(Ok(_)))
                && ui
                    .button("Bu yolu betiğe yaz")
                    .on_hover_text("Betikteki ilk veri_yukle(\"…\") yolunu bu dosyayla değiştirir")
                    .clicked()
            {
                self.studyo.csv_yolunu_betige_yaz();
            }
        });
        ui.add_space(bosluk::S);
        match &self.studyo.csv {
            None => soluk(
                ui,
                &r,
                "Betik veri_yukle(\"dosya.csv\") ile bir CSV okuyorsa «Betikteki veriyi önizle» \
                 ilk satırlarını gösterir. Yerleşik veriler («xor», «kume») dosya gerektirmez. \
                 Başka bir dosyaya bakmak için «CSV seç».",
            ),
            Some(Err(e)) => {
                ui.label(RichText::new(format!("✗ {e}")).color(r.hata));
            }
            Some(Ok(o)) => {
                ui.label(
                    RichText::new(o.yol.display().to_string())
                        .monospace()
                        .small()
                        .color(r.metin),
                );
                let ayrac = match o.ayrac {
                    '\t' => "sekme".to_string(),
                    c => format!("«{c}»"),
                };
                soluk(
                    ui,
                    &r,
                    format!(
                        "{} sütun · ayraç {ayrac} · {} · {}",
                        o.basliklar.len(),
                        cekirdek::boyut_metni(o.boyut_bayt),
                        if o.baslik_var {
                            "ilk satır başlık"
                        } else {
                            "başlık satırı yok"
                        }
                    ),
                );
                ui.add_space(bosluk::XS);
                let gorunen = o.basliklar.len().min(AZAMI_ONIZLEME_SUTUN);
                let fazla = o.basliklar.len() - gorunen;
                egui::ScrollArea::horizontal()
                    .id_salt("turk_csv_onizleme")
                    .show(ui, |ui| {
                        ui.spacing_mut().interact_size.y = 18.0;
                        egui::Grid::new("turk_csv_tablo")
                            .striped(true)
                            .min_col_width(36.0)
                            .spacing(egui::vec2(14.0, 4.0))
                            .show(ui, |ui| {
                                for b in &o.basliklar[..gorunen] {
                                    ui.label(RichText::new(b).small().strong().color(r.metin));
                                }
                                if fazla > 0 {
                                    ui.label(
                                        RichText::new(format!("+{fazla} sütun"))
                                            .small()
                                            .color(r.metin_soluk),
                                    );
                                }
                                ui.end_row();
                                for satir in &o.satirlar {
                                    for h in satir.iter().take(gorunen) {
                                        ui.label(
                                            RichText::new(h)
                                                .monospace()
                                                .small()
                                                .color(r.metin_ikincil),
                                        );
                                    }
                                    if fazla > 0 {
                                        ui.label(RichText::new("…").small().color(r.metin_soluk));
                                    }
                                    ui.end_row();
                                }
                            });
                    });
                if o.devami_var {
                    soluk(
                        ui,
                        &r,
                        format!("İlk {} satır gösteriliyor.", o.satirlar.len()),
                    );
                }
            }
        }
    }

    fn sekme_model(&mut self, ui: &mut egui::Ui) {
        let r = self.renk;
        let Some(model) = &self.studyo.model else {
            soluk(
                ui,
                &r,
                "Henüz model yok. Betiği çalıştır (model_olustur … egit) ya da kaydedilmiş bir \
                 modeli yükle.",
            );
            ui.add_space(bosluk::S);
            if ui.button("Model yükle…").clicked() {
                self.studyo.model_yukle();
            }
            return;
        };
        let ozet = model.summary();
        ui.horizontal(|ui| {
            cip(ui, &r, "Model hazır", r.basari);
            ui.label(
                RichText::new(&self.studyo.model_kaynagi)
                    .small()
                    .color(r.metin_ikincil),
            );
        });
        ui.add_space(bosluk::S);
        ui.horizontal(|ui| {
            if ui.button("Modeli kaydet…").clicked() {
                self.studyo.modeli_kaydet();
            }
            if ui.button("Model yükle…").clicked() {
                self.studyo.model_yukle();
            }
        });
        egui::CollapsingHeader::new("Mimari")
            .id_salt("turk_model_mimari")
            .show(ui, |ui| {
                ui.label(
                    RichText::new(ozet)
                        .monospace()
                        .small()
                        .color(r.metin_ikincil),
                );
            });
        ui.add_space(bosluk::M);

        bolum_basligi(ui, &r, "Tahmin dene");
        let girdi = self.studyo.model_girdi_sayisi();
        let ornek = match girdi {
            Some(n) if n <= 8 => vec!["0"; n].join(" "),
            _ => "0 1; 1 0".to_string(),
        };
        ikincil(
            ui,
            &r,
            match girdi {
                Some(n) => format!(
                    "Model {n} değer bekliyor. Her satıra bir örnek yaz ya da örnekleri ; ile ayır."
                ),
                None => "Her satıra bir örnek yaz ya da örnekleri ; ile ayır.".into(),
            },
        );
        ui.add(
            egui::TextEdit::multiline(&mut self.studyo.tahmin_girdisi)
                .font(FontId::monospace(yazi::KOD))
                .desired_rows(3)
                .desired_width(f32::INFINITY)
                .hint_text(ornek),
        );
        if birincil_dugme(ui, &r, "Tahmin et", true).clicked() {
            self.studyo.tahmin_et();
        }
        match &self.studyo.tahmin_sonucu {
            Some(Ok(t)) => {
                ui.add_space(bosluk::S);
                egui::Frame::NONE
                    .fill(r.yuzey_ust)
                    .corner_radius(yaricap::ORTA)
                    .inner_margin(Margin::same(bosluk::S as i8))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.label(RichText::new(t).monospace().color(r.metin));
                    });
            }
            Some(Err(e)) => {
                ui.label(RichText::new(format!("✗ {e}")).color(r.hata));
            }
            None => {}
        }
    }

    fn sekme_gecmis(&mut self, ui: &mut egui::Ui) {
        let r = self.renk;
        if self.studyo.gecmis.kayitlar.is_empty() {
            soluk(
                ui,
                &r,
                "Her çalıştırmanın özeti (betik, epoch, en iyi kayıp, süre) burada tutulur.",
            );
            return;
        }
        let sayi = |v: Option<f64>| v.map(|v| format!("{v:.4}")).unwrap_or_else(|| "—".into());
        egui::ScrollArea::horizontal()
            .id_salt("turk_gecmis_tablo")
            .show(ui, |ui| {
                ui.spacing_mut().interact_size.y = 18.0;
                egui::Grid::new("turk_egitim_gecmisi")
                    .striped(true)
                    .spacing(egui::vec2(14.0, 5.0))
                    .show(ui, |ui| {
                        for b in [
                            "",
                            "Zaman",
                            "Betik",
                            "Epoch",
                            "Son kayıp",
                            "En iyi",
                            "Doğrulama",
                            "Süre",
                        ] {
                            ui.label(RichText::new(b).small().strong().color(r.metin));
                        }
                        ui.end_row();
                        for k in &self.studyo.gecmis.kayitlar {
                            let (simge, renk) = if k.basarili {
                                ("✓", r.basari)
                            } else {
                                ("✗", r.hata)
                            };
                            let y = ui.label(RichText::new(simge).color(renk));
                            if let Some(h) = &k.hata {
                                y.on_hover_text(h);
                            }
                            let hucre = |ui: &mut egui::Ui, m: String| {
                                ui.label(RichText::new(m).small().color(r.metin_ikincil));
                            };
                            hucre(ui, k.zaman.clone());
                            hucre(ui, k.betik.clone());
                            hucre(ui, k.epoch.to_string());
                            hucre(ui, sayi(k.son_kayip));
                            hucre(ui, sayi(k.en_iyi_kayip));
                            hucre(ui, sayi(k.en_iyi_dogrulama));
                            hucre(ui, format!("{:.1} sn", k.sure_sn));
                            ui.end_row();
                        }
                    });
            });
    }

    /// Kaydedilmemiş değişiklik onayları: başka betik açarken ve pencereyi kapatırken.
    fn studyo_onay_pencereleri(&mut self, ctx: &egui::Context) {
        let r = self.renk;
        let cerceve = egui::Frame::NONE
            .fill(r.yuzey)
            .stroke(Stroke::new(1.0, r.kenar))
            .corner_radius(yaricap::KART)
            .inner_margin(Margin::same(bosluk::XL as i8));

        if self.studyo.bekleyen_acma.is_some() {
            let mut secim = 0u8;
            let ad = self.studyo.ad();
            let modal = egui::Modal::new(egui::Id::unique("turk_studyo_acma_onayi"))
                .backdrop_color(Color32::from_black_alpha(110))
                .frame(cerceve)
                .show(ctx, |ui| {
                    ui.set_width(420.0);
                    bolum_basligi(ui, &r, "Kaydedilmemiş değişiklikler var");
                    ui.add_space(bosluk::S);
                    ikincil(
                        ui,
                        &r,
                        format!("«{ad}» içindeki değişiklikler, başka betik açılırsa kaybolur."),
                    );
                    ui.add_space(bosluk::L);
                    ui.horizontal(|ui| {
                        if birincil_dugme(ui, &r, "Önce kaydet", true).clicked() {
                            secim = 1;
                        }
                        if ui.button("Kaydetmeden aç").clicked() {
                            secim = 2;
                        }
                        if ui.button("Vazgeç").clicked() {
                            secim = 3;
                        }
                    });
                });
            if modal.should_close() && secim == 0 {
                secim = 3;
            }
            match secim {
                1 => {
                    if self.studyo.kaydet(false).is_some() {
                        if let Some(a) = self.studyo.bekleyen_acma.take() {
                            self.studyo.ac(a);
                        }
                    }
                }
                2 => {
                    if let Some(a) = self.studyo.bekleyen_acma.take() {
                        self.studyo.ac(a);
                    }
                }
                3 => self.studyo.bekleyen_acma = None,
                _ => {}
            }
        }

        if self.kapanis_onayi {
            let mut secim = 0u8;
            let ad = self.studyo.ad();
            let modal = egui::Modal::new(egui::Id::unique("turk_studyo_kapanis_onayi"))
                .backdrop_color(Color32::from_black_alpha(110))
                .frame(cerceve)
                .show(ctx, |ui| {
                    ui.set_width(420.0);
                    bolum_basligi(ui, &r, "Çıkmadan önce kaydedilsin mi?");
                    ui.add_space(bosluk::S);
                    ikincil(
                        ui,
                        &r,
                        format!("«{ad}» içinde kaydedilmemiş değişiklikler var."),
                    );
                    ui.add_space(bosluk::L);
                    ui.horizontal(|ui| {
                        if birincil_dugme(ui, &r, "Kaydet ve çık", true).clicked() {
                            secim = 1;
                        }
                        if ui.button("Kaydetmeden çık").clicked() {
                            secim = 2;
                        }
                        if ui.button("Vazgeç").clicked() {
                            secim = 3;
                        }
                    });
                });
            if modal.should_close() && secim == 0 {
                secim = 3;
            }
            let cik = match secim {
                1 => self.studyo.kaydet(false).is_some(),
                2 => true,
                3 => {
                    self.kapanis_onayi = false;
                    false
                }
                _ => false,
            };
            if cik {
                self.kapanis_onayi = false;
                self.kapanisa_izin = true;
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::cikti_satir_no;

    #[test]
    fn cikti_satirindan_numara() {
        assert_eq!(cikti_satir_no("[ 12] egit(10, 4)"), Some(12));
        assert_eq!(cikti_satir_no("[3] x"), Some(3));
        assert_eq!(cikti_satir_no("Eğitim bitti"), None);
    }
}
