//! Eğitim Stüdyosu'nun durumu ve arka plan işleri: betiği aç/kaydet, denetle,
//! çalıştır (eğit), modeli kaydet/yükle, tahmin dene.
//!
//! Çizim `studyo_ekrani.rs`'te; denetlenebilir saf mantık
//! `turk_sistem::arayuz::studyo`'dadır.

use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::thread;
use std::time::Instant;
use turk::{EgitimIlerleme, Sequential, TurkDil, Value};
use turk_sistem::arayuz::studyo::{
    self as cekirdek, CsvOnizleme, EgitimGecmisi, EgitimKaydi, Tani, YENI_BETIK,
};

/// Yazmayı bıraktıktan ne kadar sonra statik denetim yapılır.
const DENETIM_GECIKMESI: std::time::Duration = std::time::Duration::from_millis(350);
/// Çıktı panelinde tutulan en fazla satır.
const AZAMI_CIKTI: usize = 2000;
/// CSV önizlemede gösterilen satır.
pub const ONIZLEME_SATIR: usize = 20;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StudyoSekme {
    Cikti,
    Sorunlar,
    Veri,
    Model,
    Gecmis,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CiktiTuru {
    Komut,
    Sonuc,
    Bilgi,
    Basari,
    Hata,
}

/// Arka plandaki betik iş parçacığından gelen olay.
enum StudyoOlay {
    Komut {
        satir: usize,
        kaynak: String,
    },
    Sonuc(String),
    Yazdir(String),
    Bitti {
        sonuc: Result<usize, String>,
        model: Option<Box<Sequential>>,
    },
}

struct Calisma {
    olay_rx: Receiver<StudyoOlay>,
    ilerleme_rx: Receiver<EgitimIlerleme>,
    baslangic: Instant,
    kontrol: bool,
    betik: String,
}

/// Editörde açılmak üzere bekleyen içerik (kaydedilmemiş değişiklik onayı için).
pub struct AcilacakBetik {
    pub kaynak: String,
    pub yol: Option<PathBuf>,
    pub aciklama: String,
}

pub struct Studyo {
    pub kaynak: String,
    pub yol: Option<PathBuf>,
    kayitli_kaynak: String,
    /// Yazarken yapılan statik denetimin sonucu.
    pub tanilar: Vec<Tani>,
    denetlenen: Option<String>,
    son_degisiklik: Option<Instant>,
    /// Çalıştırmada (ya da tam denetimde) çıkan hatalar.
    pub calisma_tanilari: Vec<Tani>,

    calisma: Option<Calisma>,
    pub cikti: Vec<(CiktiTuru, String)>,
    pub kayiplar: Vec<f64>,
    pub dogrulama: Vec<f64>,
    pub guncel_epoch: usize,
    pub toplam_epoch: usize,
    pub durum: String,
    pub aktif_satir: Option<usize>,

    pub model: Option<Sequential>,
    pub model_kaynagi: String,
    pub tahmin_girdisi: String,
    pub tahmin_sonucu: Option<Result<String, String>>,

    pub csv: Option<Result<CsvOnizleme, String>>,
    pub sekme: StudyoSekme,
    pub gecmis: EgitimGecmisi,
    /// Editörde imlecin gideceği satır (bir sorun ya da çıktı satırına tıklanınca).
    pub git_satir: Option<usize>,
    pub bildiri: Option<(String, bool)>,
    pub bekleyen_acma: Option<AcilacakBetik>,
}

impl Studyo {
    pub fn yeni(son_betik: Option<&Path>) -> Self {
        let mut s = Self {
            kaynak: YENI_BETIK.to_string(),
            yol: None,
            kayitli_kaynak: YENI_BETIK.to_string(),
            tanilar: Vec::new(),
            denetlenen: None,
            son_degisiklik: None,
            calisma_tanilari: Vec::new(),
            calisma: None,
            cikti: Vec::new(),
            kayiplar: Vec::new(),
            dogrulama: Vec::new(),
            guncel_epoch: 0,
            toplam_epoch: 0,
            durum: "Hazır".into(),
            aktif_satir: None,
            model: None,
            model_kaynagi: String::new(),
            tahmin_girdisi: String::new(),
            tahmin_sonucu: None,
            csv: None,
            sekme: StudyoSekme::Cikti,
            gecmis: EgitimGecmisi::yukle(),
            git_satir: None,
            bildiri: None,
            bekleyen_acma: None,
        };
        if let Some(y) = son_betik {
            if let Ok(k) = cekirdek::betik_oku(y) {
                s.kaynak = k.clone();
                s.kayitli_kaynak = k;
                s.yol = Some(y.to_path_buf());
            }
        }
        s.statik_denetimi_simdi_yap();
        s
    }

    pub fn calisiyor(&self) -> bool {
        self.calisma.is_some()
    }

    pub fn egitim_suruyor(&self) -> bool {
        self.calisma.as_ref().is_some_and(|c| !c.kontrol)
    }

    pub fn degisti(&self) -> bool {
        self.kaynak != self.kayitli_kaynak
    }

    pub fn ad(&self) -> String {
        cekirdek::betik_adi(self.yol.as_deref())
    }

    pub fn epoch_orani(&self) -> f32 {
        if self.toplam_epoch == 0 {
            0.0
        } else {
            self.guncel_epoch as f32 / self.toplam_epoch as f32
        }
    }

    /// Editörde gösterilecek bütün sorunlar (önce çalıştırma hataları).
    pub fn tum_tanilar(&self) -> impl Iterator<Item = &Tani> {
        self.calisma_tanilari.iter().chain(self.tanilar.iter())
    }

    pub fn cikti_ekle(&mut self, tur: CiktiTuru, metin: impl Into<String>) {
        let metin = metin.into();
        for satir in metin.lines() {
            self.cikti.push((tur, satir.to_string()));
        }
        if self.cikti.len() > AZAMI_CIKTI {
            let fazla = self.cikti.len() - AZAMI_CIKTI;
            self.cikti.drain(..fazla);
        }
    }

    fn bildir(&mut self, metin: impl Into<String>, basarili: bool) {
        self.bildiri = Some((metin.into(), basarili));
    }

    /// Editörde metin değişti: denetimi ertele, eski çalıştırma hatalarını sil.
    pub fn kaynak_degisti(&mut self) {
        self.son_degisiklik = Some(Instant::now());
        self.calisma_tanilari.clear();
        if !self.calisiyor() {
            self.durum = "Hazır".into();
        }
    }

    fn statik_denetimi_simdi_yap(&mut self) {
        self.tanilar = cekirdek::statik_denetle(&self.kaynak, self.yol.as_deref());
        self.denetlenen = Some(self.kaynak.clone());
        self.son_degisiklik = None;
    }

    /// Her karede çağrılır: arka plan olaylarını işler, gerekirse statik denetim
    /// yapar. Yeniden çizim gerekiyorsa `true`.
    pub fn guncelle(&mut self) -> (bool, Vec<String>) {
        let mut yenile = false;
        let mut kokpit_log = Vec::new();
        if let Some(t) = self.son_degisiklik {
            if t.elapsed() >= DENETIM_GECIKMESI {
                if self.denetlenen.as_deref() != Some(self.kaynak.as_str()) {
                    self.statik_denetimi_simdi_yap();
                } else {
                    self.son_degisiklik = None;
                }
                yenile = true;
            }
        }
        let Some(c) = self.calisma.as_mut() else {
            return (yenile, kokpit_log);
        };
        let mut ilerlemeler = Vec::new();
        while let Ok(i) = c.ilerleme_rx.try_recv() {
            ilerlemeler.push(i);
        }
        let mut olaylar = Vec::new();
        let mut koptu = false;
        loop {
            match c.olay_rx.try_recv() {
                Ok(o) => olaylar.push(o),
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    koptu = true;
                    break;
                }
            }
        }
        yenile |= !ilerlemeler.is_empty() || !olaylar.is_empty();
        for i in ilerlemeler {
            self.ilerleme_isle(i);
        }
        let mut bitti = false;
        for o in olaylar {
            match o {
                StudyoOlay::Komut { satir, kaynak } => {
                    self.aktif_satir = Some(satir);
                    self.cikti_ekle(CiktiTuru::Komut, format!("[{satir:>3}] {kaynak}"));
                }
                StudyoOlay::Sonuc(m) => self.cikti_ekle(CiktiTuru::Sonuc, m),
                StudyoOlay::Yazdir(m) => self.cikti_ekle(CiktiTuru::Sonuc, m),
                StudyoOlay::Bitti { sonuc, model } => {
                    self.bitti_isle(sonuc, model, &mut kokpit_log);
                    bitti = true;
                }
            }
        }
        if koptu && !bitti {
            self.bitti_isle(
                Err("Çalıştırma beklenmedik biçimde durdu (iş parçacığı çöktü).".into()),
                None,
                &mut kokpit_log,
            );
            yenile = true;
        }
        (yenile, kokpit_log)
    }

    fn ilerleme_isle(&mut self, i: EgitimIlerleme) {
        match i {
            EgitimIlerleme::Indeksleme { satir } => {
                self.durum = if satir == 0 {
                    "Doğrulama verisi hazırlanıyor…".into()
                } else {
                    format!("Veri indeksleniyor: {satir} satır")
                };
            }
            EgitimIlerleme::Durum { mesaj } => {
                self.cikti_ekle(CiktiTuru::Bilgi, mesaj.clone());
                self.durum = mesaj;
            }
            EgitimIlerleme::Epoch {
                epoch,
                toplam,
                train_loss,
                val_loss,
            } => {
                // Betikte ikinci bir egit() başladıysa eğri baştan çizilir
                if epoch == 1 && !self.kayiplar.is_empty() {
                    self.kayiplar.clear();
                    self.dogrulama.clear();
                }
                self.guncel_epoch = epoch;
                self.toplam_epoch = toplam;
                self.kayiplar.push(train_loss);
                if let Some(v) = val_loss {
                    self.dogrulama.push(v);
                }
                self.durum = format!("Epoch {epoch}/{toplam} · kayıp {train_loss:.4}");
            }
            EgitimIlerleme::Tamamlandi {
                epoch_sayisi,
                en_iyi_train,
                en_iyi_val,
            } => {
                self.guncel_epoch = epoch_sayisi;
                self.toplam_epoch = self.toplam_epoch.max(epoch_sayisi);
                self.cikti_ekle(
                    CiktiTuru::Basari,
                    format!(
                        "Eğitim bitti: {epoch_sayisi} epoch, en iyi kayıp {en_iyi_train:.6}{}",
                        en_iyi_val
                            .map(|v| format!(", doğrulama {v:.6}"))
                            .unwrap_or_default()
                    ),
                );
            }
            EgitimIlerleme::Hata(e) => self.cikti_ekle(CiktiTuru::Hata, e),
        }
    }

    fn bitti_isle(
        &mut self,
        sonuc: Result<usize, String>,
        model: Option<Box<Sequential>>,
        kokpit_log: &mut Vec<String>,
    ) {
        let Some(c) = self.calisma.take() else {
            return;
        };
        let son_satir = self.aktif_satir.take();
        let sure = c.baslangic.elapsed().as_secs_f64();
        match &sonuc {
            Ok(n) => {
                let ne = if c.kontrol {
                    "Denetim geçti"
                } else {
                    "Tamamlandı"
                };
                self.durum = format!("{ne} · {n} komut · {sure:.1} sn");
                self.cikti_ekle(CiktiTuru::Basari, format!("✓ {}", self.durum));
                kokpit_log.push(format!("✓ Stüdyo: {} — {}", c.betik, self.durum));
                if c.kontrol {
                    self.calisma_tanilari.clear();
                } else {
                    self.sekme = StudyoSekme::Cikti;
                }
            }
            Err(e) => {
                self.durum = if c.kontrol {
                    "Denetimde hata".into()
                } else {
                    "Hata ile durdu".into()
                };
                self.cikti_ekle(CiktiTuru::Hata, format!("✗ {e}"));
                kokpit_log.push(format!("✗ Stüdyo: {} — {e}", c.betik));
                self.calisma_tanilari = cekirdek::tanilari_ayikla(e);
                // Konumsuz çalışma hatası: o sırada çalışan komutun satırına yazılır
                if let (Some(n), [t]) = (son_satir, self.calisma_tanilari.as_mut_slice()) {
                    if t.satir == 0 && t.dosya.is_none() {
                        t.satir = n;
                    }
                }
                self.sekme = StudyoSekme::Sorunlar;
                if let Some(t) = self.calisma_tanilari.iter().find(|t| t.bu_dosyada()) {
                    self.git_satir = Some(t.satir);
                }
            }
        }
        if !c.kontrol {
            if let Some(m) = model {
                self.model = Some(*m);
                self.model_kaynagi = format!("{} çalıştırmasından", c.betik);
                self.tahmin_sonucu = None;
            }
            let (son, en_iyi) = cekirdek::kayip_ozeti(&self.kayiplar);
            let (_, en_iyi_val) = cekirdek::kayip_ozeti(&self.dogrulama);
            self.gecmis.ekle(EgitimKaydi {
                zaman: chrono::Local::now().format("%Y-%m-%d %H:%M").to_string(),
                betik: c.betik.clone(),
                epoch: self.guncel_epoch,
                son_kayip: son,
                en_iyi_kayip: en_iyi,
                en_iyi_dogrulama: en_iyi_val,
                sure_sn: sure,
                basarili: sonuc.is_ok(),
                hata: sonuc.err(),
            });
            if let Err(e) = self.gecmis.kaydet() {
                self.cikti_ekle(CiktiTuru::Hata, format!("Eğitim geçmişi yazılamadı: {e}"));
            }
        }
    }

    /// Betiği arka planda çalıştırır. `kontrol` doğruysa `turk check` gibi:
    /// önce statik denetim, sonra model komutları eğitim yapmadan işletilir.
    pub fn calistir(&mut self, kontrol: bool) {
        if self.calisiyor() {
            return;
        }
        self.statik_denetimi_simdi_yap();
        self.calisma_tanilari.clear();
        self.bildiri = None;
        if !self.tanilar.is_empty() {
            self.sekme = StudyoSekme::Sorunlar;
            self.durum = "Önce betikteki sorunları düzelt".into();
            if let Some(t) = self.tanilar.iter().find(|t| t.bu_dosyada()) {
                self.git_satir = Some(t.satir);
            }
            return;
        }
        let betik = self.ad();
        if !kontrol {
            self.kayiplar.clear();
            self.dogrulama.clear();
            self.guncel_epoch = 0;
            self.toplam_epoch = 0;
        }
        self.cikti.clear();
        self.cikti_ekle(
            CiktiTuru::Bilgi,
            format!(
                "▸ {} {betik}",
                if kontrol {
                    "Denetleniyor:"
                } else {
                    "Çalıştırılıyor:"
                }
            ),
        );
        self.durum = if kontrol {
            "Denetleniyor…".into()
        } else {
            "Çalışıyor…".into()
        };
        self.sekme = StudyoSekme::Cikti;

        let (olay_tx, olay_rx) = mpsc::channel();
        let (ilerleme_tx, ilerleme_rx) = mpsc::channel();
        let kaynak = self.kaynak.clone();
        let yol = self.yol.clone();
        thread::spawn(move || {
            let mut dil = TurkDil::new();
            dil.egitim_kanali_ayarla(ilerleme_tx);
            let tx = olay_tx.clone();
            let mut gozlemci = |olay: turk::betik::BetikOlay| {
                let o = match olay {
                    turk::betik::BetikOlay::KomutBasliyor { satir, kaynak } => StudyoOlay::Komut {
                        satir,
                        kaynak: kaynak.trim().to_string(),
                    },
                    turk::betik::BetikOlay::KomutSonucu { deger, .. } => match deger_metni(deger) {
                        Some(m) => StudyoOlay::Sonuc(m),
                        None => return,
                    },
                    turk::betik::BetikOlay::Yazdir(m) => StudyoOlay::Yazdir(m.to_string()),
                };
                let _ = tx.send(o);
            };
            let sonuc = betik_isle(&mut dil, yol.as_deref(), &kaynak, kontrol, &mut gozlemci);
            let model = if kontrol {
                None
            } else {
                dil.model.take().map(Box::new)
            };
            let _ = olay_tx.send(StudyoOlay::Bitti { sonuc, model });
        });
        self.calisma = Some(Calisma {
            olay_rx,
            ilerleme_rx,
            baslangic: Instant::now(),
            kontrol,
            betik,
        });
    }

    // ---------------------------------------------------------------- dosya

    /// Editöre yeni içerik yükler; kaydedilmemiş değişiklik varsa önce onay ister.
    pub fn ac_iste(&mut self, a: AcilacakBetik) {
        if self.degisti() {
            self.bekleyen_acma = Some(a);
        } else {
            self.ac(a);
        }
    }

    pub fn ac(&mut self, a: AcilacakBetik) {
        // Adsız içerik (örnek, Model Zoo) de açıldığı hâliyle "değişmemiş" sayılır
        self.kayitli_kaynak = a.kaynak.clone();
        self.kaynak = a.kaynak;
        self.yol = a.yol;
        self.calisma_tanilari.clear();
        self.statik_denetimi_simdi_yap();
        self.git_satir = Some(1);
        self.bildir(a.aciklama, true);
        self.csv_betikten_yenile();
    }

    pub fn dosya_ac_diyalogu(&mut self) -> Option<PathBuf> {
        let yol = rfd::FileDialog::new()
            .add_filter("TÜRK betiği", &["turk"])
            .add_filter("Tüm dosyalar", &["*"])
            .pick_file()?;
        match cekirdek::betik_oku(&yol) {
            Ok(k) => {
                let aciklama = format!("Açıldı: {}", yol.display());
                self.ac_iste(AcilacakBetik {
                    kaynak: k,
                    yol: Some(yol.clone()),
                    aciklama,
                });
                Some(yol)
            }
            Err(e) => {
                self.bildir(e, false);
                None
            }
        }
    }

    /// Kaydeder; dosya yolu yoksa ya da `farkli` ise kaydetme penceresi açılır.
    /// Kaydedilen yolu döndürür.
    pub fn kaydet(&mut self, farkli: bool) -> Option<PathBuf> {
        let yol = match (&self.yol, farkli) {
            (Some(y), false) => y.clone(),
            _ => {
                let mut d = rfd::FileDialog::new()
                    .add_filter("TÜRK betiği", &["turk"])
                    .set_file_name(self.ad());
                if let Some(dizin) = self.yol.as_deref().and_then(Path::parent) {
                    d = d.set_directory(dizin);
                }
                let mut y = d.save_file()?;
                if y.extension().is_none() {
                    y.set_extension("turk");
                }
                y
            }
        };
        match cekirdek::betik_yaz(&yol, &self.kaynak) {
            Ok(()) => {
                self.kayitli_kaynak = self.kaynak.clone();
                self.yol = Some(yol.clone());
                self.bildir(format!("Kaydedildi: {}", yol.display()), true);
                Some(yol)
            }
            Err(e) => {
                self.bildir(e, false);
                None
            }
        }
    }

    /// Model Zoo modelinin betiğini adsız bir kopya olarak açar (zoo önbelleğindeki
    /// dosyanın üzerine yazılmaz; her indirme o dizini yeniler).
    pub fn zoo_ac(&mut self, id: &str) {
        let sonuc = turk::model_zoo::model_script_yolu(id)
            .map_err(|e| e.to_string())
            .and_then(|y| cekirdek::betik_oku(&y));
        match sonuc {
            Ok(kaynak) => self.ac_iste(AcilacakBetik {
                kaynak,
                yol: None,
                aciklama: format!(
                    "Model Zoo «{id}» betiği açıldı. Değiştirip kendi klasörüne kaydedebilirsin."
                ),
            }),
            Err(e) => self.bildir(format!("«{id}» açılamadı: {e}"), false),
        }
    }

    // ---------------------------------------------------------------- veri

    /// Betikteki ilk `veri_yukle("….csv")` dosyasını önizler (betiğin dizinine göre).
    pub fn csv_betikten_yenile(&mut self) {
        let Some((_, yol, _)) = cekirdek::veri_cagrilari(&self.kaynak)
            .into_iter()
            .find(|(_, y, _)| y.to_lowercase().ends_with(".csv"))
        else {
            self.csv = None;
            return;
        };
        let mut tam = PathBuf::from(&yol);
        if tam.is_relative() {
            if let Some(d) = self.yol.as_deref().and_then(Path::parent) {
                tam = d.join(tam);
            }
        }
        self.csv = Some(cekirdek::csv_onizle(&tam, ONIZLEME_SATIR));
    }

    /// CSV seç; betikte `veri_yukle` varsa yolunu bununla değiştir.
    pub fn csv_sec(&mut self) {
        let Some(yol) = rfd::FileDialog::new()
            .add_filter("CSV", &["csv", "tsv", "txt"])
            .pick_file()
        else {
            return;
        };
        self.csv = Some(cekirdek::csv_onizle(&yol, ONIZLEME_SATIR));
        self.sekme = StudyoSekme::Veri;
    }

    pub fn csv_yolunu_betige_yaz(&mut self) {
        let Some(Ok(o)) = &self.csv else {
            return;
        };
        let yeni = o.yol.display().to_string();
        match cekirdek::veri_yolunu_degistir(&self.kaynak, &yeni) {
            Some(k) => {
                self.kaynak = k;
                self.kaynak_degisti();
                self.bildir("Betikteki veri_yukle yolu güncellendi.", true);
            }
            None => self.bildir(
                "Betikte veri_yukle(\"…\") satırı yok; önce bir tane ekle.",
                false,
            ),
        }
    }

    // ---------------------------------------------------------------- model

    pub fn modeli_kaydet(&mut self) {
        let Some(m) = &self.model else {
            return;
        };
        let mut d = rfd::FileDialog::new()
            .add_filter("TÜRK modeli (JSON)", &["json"])
            .set_file_name("model.json");
        if let Some(dizin) = self.yol.as_deref().and_then(Path::parent) {
            d = d.set_directory(dizin);
        }
        let Some(mut yol) = d.save_file() else {
            return;
        };
        if yol.extension().is_none() {
            yol.set_extension("json");
        }
        match m.save(&yol.to_string_lossy()) {
            Ok(()) => self.bildir(format!("Model kaydedildi: {}", yol.display()), true),
            Err(e) => self.bildir(format!("Model kaydedilemedi: {e}"), false),
        }
    }

    pub fn model_yukle(&mut self) {
        let Some(yol) = rfd::FileDialog::new()
            .add_filter("TÜRK modeli (JSON)", &["json"])
            .pick_file()
        else {
            return;
        };
        let mut m = Sequential::new();
        match m.load(&yol.to_string_lossy()) {
            Ok(()) => {
                self.model = Some(m);
                self.model_kaynagi = format!("{} dosyasından", cekirdek::betik_adi(Some(&yol)));
                self.tahmin_sonucu = None;
                self.bildir(format!("Model yüklendi: {}", yol.display()), true);
            }
            Err(e) => self.bildir(format!("Model yüklenemedi: {e}"), false),
        }
    }

    /// Modelin beklediği girdi sayısı (bilinmiyorsa `None`).
    pub fn model_girdi_sayisi(&self) -> Option<usize> {
        let n = self.model.as_ref()?.layers.first()?.input_size();
        (n > 0).then_some(n)
    }

    pub fn tahmin_et(&mut self) {
        let Some(m) = &self.model else {
            return;
        };
        let sonuc = cekirdek::tahmin_girdisi_ayristir(&self.tahmin_girdisi).and_then(|o| {
            let mut dil = TurkDil::new();
            dil.model = Some(m.clone());
            match dil.calistir(&cekirdek::tahmin_komutu(&o)) {
                Ok(Value::Text(t)) => Ok(t.trim_end().to_string()),
                Ok(v) => Ok(deger_metni(&v).unwrap_or_default()),
                Err(e) => Err(e.to_string()),
            }
        });
        self.tahmin_sonucu = Some(sonuc);
    }
}

/// Betik sonucunu çıktı paneline yazılacak metne çevirir.
fn deger_metni(v: &Value) -> Option<String> {
    match v {
        Value::Text(t) => Some(t.trim_end().to_string()),
        Value::Number(n) if n.fract() == 0.0 && n.abs() < 1e15 => Some(format!("→ {n}")),
        Value::Number(n) => Some(format!("→ {n:.6}")),
        Value::Boolean(b) => Some(if *b { "doğru" } else { "yanlış" }.into()),
        Value::Model(_) | Value::None => None,
    }
}

/// Betiği çalıştırır. Dosyası varsa çalışma dizini betiğin dizinine alınır:
/// `veri_yukle("x.csv")` ve `kaydet("m.json")` gibi göreli yollar betiğin
/// yanındaki dosyaları gösterir (`turk run` ile aynı davranış için dizinden
/// çalıştırmak gerekir; Model Zoo eğitimi de böyle yapıyor).
fn betik_isle(
    dil: &mut TurkDil,
    yol: Option<&Path>,
    kaynak: &str,
    kontrol: bool,
    gozlemci: &mut dyn FnMut(turk::betik::BetikOlay),
) -> Result<usize, String> {
    if kontrol {
        turk::betik::anlamsal_denetle(kaynak, yol).map_err(|e| e.to_string())?;
    }
    // Çalışma dizini değişeceği için yol önce mutlak yapılır
    let tam = yol.map(|y| std::fs::canonicalize(y).unwrap_or_else(|_| y.to_path_buf()));
    let yol = tam.as_deref();
    let onceki = std::env::current_dir().ok();
    let dizin = yol
        .and_then(Path::parent)
        .filter(|d| !d.as_os_str().is_empty());
    if let Some(d) = dizin {
        std::env::set_current_dir(d)
            .map_err(|e| format!("Betiğin dizinine geçilemedi ({}): {e}", d.display()))?;
    }
    let sonuc = match yol {
        Some(y) => turk::betik::dosya_calistir(dil, y, kaynak, kontrol, gozlemci),
        None => turk::betik::calistir(dil, kaynak, kontrol, gozlemci),
    };
    if dizin.is_some() {
        if let Some(c) = onceki {
            let _ = std::env::set_current_dir(c);
        }
    }
    sonuc.map(|o| o.komut_sayisi).map_err(|e| e.to_string())
}
