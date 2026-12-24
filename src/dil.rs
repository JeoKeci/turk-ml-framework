use crate::aktivasyon::Activation;
use crate::arguman::{Arg, Argumanlar};
use crate::cihaz::{cihaz_listesi_metin, Cihaz};
use crate::dtype::{self, Float};
use crate::error::{Result, TurkError};
use crate::initializers::{GlorotUniform, Zeros};
use crate::katman_kayit::KatmanKayit;
use crate::layer::Dense;
use crate::loss::create_loss;
use crate::model::{EarlyStopping, Sequential};
#[cfg(not(target_arch = "wasm32"))]
use crate::model_zoo::{model_bilgi_metin, model_indir, zoo_listesi_metin};
use crate::optimizer::{Adam, AdamW, RMSProp, SGD};
use crate::veri::CsvVeriAkisi;
use log::{debug, info, warn};
use std::any::Any;
use std::collections::HashMap;
use std::fmt::Debug;

/// Türkçe DSL değer türleri
#[derive(Debug, Clone)]
pub enum Value {
    Number(f64),
    Text(String),
    Boolean(bool),
    Model(Box<dyn ModelExt>),
    None,
}

/// Model trait'i için uzantı
pub trait ModelExt: Any + Send + Sync + Debug {
    fn as_any(&self) -> &dyn Any;
    fn as_any_mut(&mut self) -> &mut dyn Any;
    fn clone_box(&self) -> Box<dyn ModelExt>;
}

impl Clone for Box<dyn ModelExt> {
    fn clone(&self) -> Self {
        self.clone_box()
    }
}

impl ModelExt for Sequential {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn clone_box(&self) -> Box<dyn ModelExt> {
        Box::new(self.clone())
    }
}

/// Yüklü veri seti — lazy CSV akışı (RAM'de yalnızca batch tutulur)
pub type YukluVeri = CsvVeriAkisi;

/// GUI / arka plan eğitim geri bildirimi
#[derive(Debug, Clone)]
pub enum EgitimIlerleme {
    /// CSV satir indeksleme ilerlemesi (MNIST gibi buyuk dosyalar)
    Indeksleme {
        satir: usize,
    },
    /// Ara durum (veri indeksleme, model kurulumu vb.)
    Durum {
        mesaj: String,
    },
    Epoch {
        epoch: usize,
        toplam: usize,
        train_loss: f64,
        val_loss: Option<f64>,
    },
    Tamamlandi {
        epoch_sayisi: usize,
        en_iyi_train: f64,
        en_iyi_val: Option<f64>,
    },
    Hata(String),
}

/// TÜRK dili yorumlayıcısı
pub struct TurkDil {
    pub model: Option<Sequential>,
    /// Adlandırılmış veri setleri: veri_yukle ile yüklenenler
    veri_setleri: HashMap<String, YukluVeri>,
    /// Varsayılan aktif veri seti (en son yüklenen)
    aktif_veri: Option<String>,
    /// Son `kaydet(...)` ile yazılan dosya yolu (resume için)
    kaydet_yolu: Option<String>,
    /// Canlı epoch güncellemeleri (GUI kanalı)
    egitim_tx: Option<std::sync::mpsc::Sender<EgitimIlerleme>>,
    /// Statik analiz: `veri_yukle` dosyası diskte yok, eğitim çalışma zamanına kaldı
    harici_veri_bekleniyor: bool,
    /// Statik analizde `yukle()` edilen model dosyası diskte yoksa true —
    /// modele bağlı sonraki komutlar (tahmin, kaydet, ...) uyarıyla geçilir.
    harici_model_bekleniyor: bool,
    /// `metin_veri_yukle` ya da `dil_verisi_yukle` ile eğitilen (ya da `sozluk_yukle`
    /// ile yüklenen) tokenizer
    metin_isleyici: Option<MetinIsleyici>,
    /// Son `egit` çağrısında gerçekten çalışan epoch sayısı (erken durdurma dahil)
    son_egitim_epoch: Option<usize>,
}

/// Metin modelleri için tokenizer + dizi uzunluğu + sınıf adları.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct MetinIsleyici {
    pub tokenizer: crate::metin::AltSozcukTokenizer,
    pub uzunluk: usize,
    /// Sınıflandırmada etiket adları; metin üreten modelde (`dil_verisi_yukle`) boş.
    pub siniflar: Vec<String>,
}

impl MetinIsleyici {
    /// Sözlük metin üretmek için mi kuruldu (`dil_verisi_yukle`)?
    fn uretim_icin_mi(&self) -> bool {
        self.siniflar.is_empty()
    }
}

impl TurkDil {
    /// Yeni bir TurkDil yorumlayıcısı oluşturur
    pub fn new() -> Self {
        Self {
            model: None,
            veri_setleri: HashMap::new(),
            aktif_veri: None,
            kaydet_yolu: None,
            egitim_tx: None,
            harici_veri_bekleniyor: false,
            harici_model_bekleniyor: false,
            metin_isleyici: None,
            son_egitim_epoch: None,
        }
    }

    /// Betik değerleri (`Model(...)`, `veri_yukle(...)`) için: etkin modeli ve
    /// son kayıt yolunu verilenlerle değiştirir, öncekileri döndürür.
    pub(crate) fn model_degistir(
        &mut self,
        model: Option<Sequential>,
        kaydet_yolu: Option<String>,
    ) -> (Option<Sequential>, Option<String>) {
        (
            std::mem::replace(&mut self.model, model),
            std::mem::replace(&mut self.kaydet_yolu, kaydet_yolu),
        )
    }

    /// Etkin veri setinin adı ve kopyası (`veri = veri_yukle(...)` için).
    /// Statik analizde dosya diskte yoksa `None` döner.
    /// Son eğitimde çalışan epoch sayısını verir ve sıfırlar.
    pub(crate) fn son_egitim_epoch_al(&mut self) -> Option<usize> {
        self.son_egitim_epoch.take()
    }

    pub(crate) fn etkin_veri(&self) -> Option<(String, YukluVeri)> {
        let isim = self.aktif_veri.clone()?;
        let veri = self.veri_setleri.get(&isim)?.clone();
        Some((isim, veri))
    }

    /// `f`'yi verilen veri seti etkinken çalıştırır, sonra önceki duruma döner.
    /// `veri` `None` ise veri diskte yok sayılır (yalnızca statik analizde).
    pub(crate) fn veri_ile<R>(
        &mut self,
        veri: Option<(&str, &YukluVeri)>,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        let onceki_aktif = self.aktif_veri.take();
        let onceki_harici = self.harici_veri_bekleniyor;
        let mut onceki_kayit = None;
        match veri {
            Some((isim, v)) => {
                onceki_kayit = self.veri_setleri.insert(isim.to_string(), v.clone());
                self.aktif_veri = Some(isim.to_string());
            }
            None => self.harici_veri_bekleniyor = true,
        }
        let sonuc = f(self);
        if let Some((isim, _)) = veri {
            match onceki_kayit {
                Some(eski) => {
                    self.veri_setleri.insert(isim.to_string(), eski);
                }
                None => {
                    self.veri_setleri.remove(isim);
                }
            }
        }
        self.aktif_veri = onceki_aktif;
        self.harici_veri_bekleniyor = onceki_harici;
        sonuc
    }

    /// GUI için epoch güncellemelerini gönderen kanal
    pub fn egitim_kanali_ayarla(&mut self, tx: std::sync::mpsc::Sender<EgitimIlerleme>) {
        self.egitim_tx = Some(tx);
    }

    /// Aktif veri setinin eğitim (+ varsa doğrulama) matrislerini döndürür.
    /// WASM playground doğruluk hesabı için kullanılır.
    pub fn aktif_degerlendirme_verisi(
        &self,
    ) -> Option<(ndarray::Array2<Float>, ndarray::Array2<Float>)> {
        use ndarray::{concatenate, Axis};

        let isim = self.aktif_veri.as_ref()?;
        let veri = self.veri_setleri.get(isim)?;
        let (x_tr, y_tr) = veri.egitim_matrisleri()?;
        if let Some((x_val, y_val)) = veri.val_veri() {
            let x = concatenate(Axis(0), &[x_tr.view(), x_val.view()]).ok()?;
            let y = concatenate(Axis(0), &[y_tr.view(), y_val.view()]).ok()?;
            Some((x, y))
        } else {
            Some((x_tr, y_tr))
        }
    }

    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    fn egitim_durum_gonder(&self, mesaj: impl Into<String>) {
        if let Some(tx) = &self.egitim_tx {
            let _ = tx.send(EgitimIlerleme::Durum {
                mesaj: mesaj.into(),
            });
        }
    }

    /// Model Zoo betiğini çalıştırır; MNIST için `csv_yolu` zorunlu olabilir
    #[cfg(not(target_arch = "wasm32"))]
    pub fn zoo_betik_calistir(&mut self, id: &str, csv_yolu: Option<&str>) -> Result<()> {
        use std::fs;

        self.egitim_durum_gonder(format!("Model Zoo hazirlaniyor: {id}"));

        let yol = model_indir(id, None)?;
        let script = yol.join("model.turk");
        if !script.is_file() {
            return Err(TurkError::IOError(format!(
                "Betik bulunamadı: {}",
                script.display()
            )));
        }

        let onceki_cwd = std::env::current_dir().ok();
        std::env::set_current_dir(&yol)
            .map_err(|e| TurkError::IOError(format!("Model dizinine geçilemedi: {e}")))?;

        let sonuc = (|| {
            if let Some(csv) = csv_yolu {
                self.egitim_durum_gonder(format!(
                    "CSV indeksleniyor (lazy stream, ana thread serbest): {csv}"
                ));
                let veri_komut = format!("veri_yukle(\"{csv}\", bolme=0.1)");
                self.calistir_satir(&veri_komut, 1)?;
            }

            self.egitim_durum_gonder("Model mimarisi ve eğitim başlatılıyor...");

            let icerik = fs::read_to_string(&script).map_err(|e| {
                TurkError::IOError(format!("'{}' okunamadı: {e}", script.display()))
            })?;

            // GUI kendi CSV'sini verdiyse betikteki veri_yukle satırları atlanır
            // (satır numaraları korunur)
            let kaynak: String = icerik
                .lines()
                .map(|satir| {
                    if csv_yolu.is_some() && satir.trim_start().starts_with("veri_yukle(") {
                        ""
                    } else {
                        satir
                    }
                })
                .collect::<Vec<_>>()
                .join("\n");
            crate::betik::calistir(self, &kaynak, false, &mut |_| {})?;
            Ok(())
        })();

        if let Some(cwd) = onceki_cwd {
            let _ = std::env::set_current_dir(cwd);
        }

        sonuc
    }

    /// WASM: Model Zoo disk erişimi yok.
    #[cfg(target_arch = "wasm32")]
    pub fn zoo_betik_calistir(&mut self, _id: &str, _csv_yolu: Option<&str>) -> Result<()> {
        Err(TurkError::RuntimeError(
            "Model Zoo WASM ortamında desteklenmiyor; sentetik veri_yukle(\"xor\") kullanın."
                .into(),
        ))
    }

    /// Türkçe DSL komutunu çalıştırır
    pub fn calistir(&mut self, komut: &str) -> Result<Value> {
        self.calistir_satir(komut, 1)
    }

    /// Satır numarası ile komut çalıştırır (hata konumlandırma için).
    pub fn calistir_satir(&mut self, komut: &str, satir_no: usize) -> Result<Value> {
        self.komut_isle(komut, satir_no, false)
    }

    /// Tek bir DSL komutunu çalıştırır ya da (kontrol modunda) doğrular ve
    /// sonucunu döndürür. Betik yorumlayıcısı (`crate::betik`) bunu kullanır.
    pub fn komut_calistir(&mut self, komut: &str, satir_no: usize, kontrol: bool) -> Result<Value> {
        self.komut_isle(komut, satir_no, kontrol)
    }

    /// Statik analiz modu — eğitim başlatmadan script'i doğrular.
    ///
    /// `egit` komutu yalnızca ön koşulları kontrol eder; `fit` çağrılmaz.
    /// `kaydet` / `yukle` komutları sözdizimi düzeyinde doğrulanır, disk I/O yapılmaz.
    pub fn kontrol_et(&mut self, komut: &str) -> Result<()> {
        self.kontrol_et_satir(komut, 1)
    }

    /// Satır numarası ile statik analiz.
    pub fn kontrol_et_satir(&mut self, komut: &str, satir_no: usize) -> Result<()> {
        self.komut_isle(komut, satir_no, true).map(|_| ())
    }

    fn komut_isle(&mut self, komut: &str, satir_no: usize, kontrol_modu: bool) -> Result<Value> {
        let komut = komut.trim();
        if komut.is_empty() || komut.starts_with('#') || komut.starts_with("//") {
            return Ok(Value::None);
        }

        // Eski metin biçimi tek yerde yapılandırılmış argümanlara çevrilir
        let (ad, argumanlar) =
            crate::dsl_parser::komut_ayristir(komut, satir_no)?.ad_ve_argumanlar();
        debug!(
            "Komut {}: {}",
            if kontrol_modu {
                "kontrol"
            } else {
                "çalıştırma"
            },
            komut
        );
        self.argumanli_komut(ad, &argumanlar, satir_no, kontrol_modu)
    }

    /// Model komutunu yapılandırılmış argümanlarla çalıştırır. `.turk` betikleri
    /// bu yolu kullanır: argümanlar metne çevrilmeden doğrudan iletilir.
    /// `kontrol` doğruysa eğitim yapılmaz (`turk check`).
    pub fn argumanli_komut(
        &mut self,
        ad: &str,
        a: &Argumanlar,
        satir_no: usize,
        kontrol: bool,
    ) -> Result<Value> {
        let _ = satir_no;
        let kontrol_modu = kontrol;
        let ad = match ad {
            "ikili_kaydet" => "modeli_ikili_kaydet",
            "ikili_yukle" => "modeli_ikili_yukle",
            "tahmin_et" => "tahmin",
            "cihazlar" => "cihaz_bilgisi",
            diger => diger,
        };
        if ARGUMANSIZ_KOMUTLAR.contains(&ad) && !a.bos_mu() {
            return Err(TurkError::SyntaxError(format!(
                "{ad}() argüman almaz (gelen: {})",
                a.kaynak()
            )));
        }

        if kontrol_modu
            && self.model.is_none()
            && self.harici_model_bekleniyor
            && matches!(
                ad,
                "tahmin"
                    | "tahmin_metin"
                    | "metin_uret"
                    | "degerlendir"
                    | "dogruluk"
                    | "model_bilgisi"
                    | "kaydet"
                    | "modeli_ikili_kaydet"
                    | "onnx_disa_aktar"
            )
        {
            warn!("⚠ Satır {satir_no}: yüklenecek model diskte yok — kontrol atlandı");
            return Ok(Value::None);
        }

        match ad {
            "model_olustur" => {
                info!("Yeni model oluşturuluyor");
                self.harici_model_bekleniyor = false;
                self.model = Some(Sequential::new());
                Ok(Value::None)
            }
            "katman_ekle" => self.katman_ekle_icerik(a),
            "derle" => self.derle_icerik(a),
            "model_bilgisi" => self.model_bilgisi_komutu(),
            "egit" => {
                if kontrol_modu {
                    self.egit_on_kontrol_icerik(a)
                } else {
                    self.egit_icerik(a)
                }
            }
            "degerlendir" => self.degerlendir_komutu(kontrol_modu),
            "dogruluk" => self.dogruluk_komutu(kontrol_modu),
            "tahmin" => self.tahmin_icerik(a, kontrol_modu),
            "metin_veri_yukle" => self.metin_veri_yukle_icerik(a, kontrol_modu),
            "tahmin_metin" => self.tahmin_metin_icerik(a, kontrol_modu),
            "dil_verisi_yukle" => self.dil_verisi_yukle_icerik(a, kontrol_modu),
            "metin_uret" => self.metin_uret_icerik(a, kontrol_modu),
            "sozluk_kaydet" => self.sozluk_kaydet_icerik(a, kontrol_modu),
            "sozluk_yukle" => self.sozluk_yukle_icerik(a, kontrol_modu),
            "veri_yukle" => {
                if kontrol_modu {
                    self.veri_yukle_on_kontrol_icerik(a)
                } else {
                    self.veri_yukle_icerik(a)
                }
            }
            "kaydet" => {
                if kontrol_modu {
                    self.kaydet_on_kontrol_icerik(a)
                } else {
                    self.kaydet_icerik(a)
                }
            }
            "yukle" => {
                if kontrol_modu {
                    self.yukle_on_kontrol_icerik(a, false)
                } else {
                    self.yukle_icerik(a)
                }
            }
            "modeli_ikili_kaydet" => {
                if kontrol_modu {
                    self.kaydet_on_kontrol_icerik(a)
                } else {
                    self.ikili_kaydet_icerik(a)
                }
            }
            "modeli_ikili_yukle" => {
                if kontrol_modu {
                    self.yukle_on_kontrol_icerik(a, true)
                } else {
                    self.ikili_yukle_icerik(a)
                }
            }
            "onnx_disa_aktar" => {
                let dosya = match a.konum(0) {
                    Some(Arg::Metin(m)) if a.konumsal.len() == 1 && a.adlandirilmis.is_empty() => {
                        m.clone()
                    }
                    _ => {
                        return Err(TurkError::SyntaxError(
                            "onnx_disa_aktar(\"dosya.onnx.json\") bekleniyor".into(),
                        ))
                    }
                };
                if kontrol_modu {
                    self.onnx_on_kontrol(dosya.as_str())
                } else {
                    self.onnx_disa_aktar_komutu(dosya.as_str())
                }
            }
            "tohum" => {
                let metin = a.konum(0).map(Arg::metin).unwrap_or_default();
                let tohum = match a.konum(0).and_then(Arg::tamsayi) {
                    Some(t) if a.konumsal.len() == 1 && a.adlandirilmis.is_empty() => t as u64,
                    _ => {
                        return Err(TurkError::ValueError(format!(
                            "tohum: negatif olmayan bir tam sayı bekleniyordu, gelen '{}'",
                            if a.konumsal.len() == 1 {
                                metin
                            } else {
                                a.kaynak()
                            }
                        )))
                    }
                };
                if !kontrol_modu {
                    crate::rastgele::tohum_ayarla(Some(tohum));
                    info!("Rastgele tohum ayarlandı: {tohum}");
                }
                Ok(Value::None)
            }
            "onnx_ice_aktar" => self.onnx_ice_aktar_komutu(a, kontrol_modu),
            "cihaz_bilgisi" => Ok(Value::Text(cihaz_listesi_metin())),
            "model_zoo" => {
                #[cfg(not(target_arch = "wasm32"))]
                {
                    Ok(Value::Text(zoo_listesi_metin()))
                }
                #[cfg(target_arch = "wasm32")]
                {
                    let metin = "Model Zoo WASM'da kapalı. Örnek: veri_yukle(\"xor\")".to_string();
                    Ok(Value::Text(metin))
                }
            }
            "model_indir" | "model_calistir" => {
                let (id, hedef) = zoo_argumanlari(ad, a)?;
                #[cfg(not(target_arch = "wasm32"))]
                {
                    if kontrol_modu {
                        model_bilgi_metin(id.as_str())?;
                        Ok(Value::None)
                    } else if ad == "model_indir" {
                        self.model_indir_komutu(id.as_str(), hedef.as_deref())
                    } else {
                        self.model_calistir_komutu(id.as_str())
                    }
                }
                #[cfg(target_arch = "wasm32")]
                {
                    let _ = (id, hedef, kontrol_modu);
                    Err(TurkError::RuntimeError(format!(
                        "{ad} WASM ortamında desteklenmiyor."
                    )))
                }
            }
            diger => Err(TurkError::SyntaxError(format!(
                "Desteklenmeyen komut: {diger}({})",
                a.kaynak()
            ))),
        }
    }

    /// Katman türü, `KatmanKayit::varsayilan()` üzerinden çözülür.
    fn katman_ekle_icerik(&mut self, a: &Argumanlar) -> Result<Value> {
        let (tip, katman_a) = match (a.konumsal.as_slice(), a.adlandirilmis.is_empty()) {
            ([k @ Arg::Cagri(..)], true) => k.cagri(),
            ([], true) => {
                return Err(TurkError::SyntaxError(
                    "katman_ekle() içi boş olamaz".into(),
                ))
            }
            _ => {
                return Err(TurkError::SyntaxError(format!(
                    "Geçersiz katman formatı: '{}'. Beklenen: tip(parametre,...)",
                    a.kaynak()
                )))
            }
        };
        let model = self
            .model
            .as_mut()
            .ok_or_else(|| TurkError::RuntimeError("Önce model oluşturmalısınız".into()))?;

        info!("Katman ekleniyor: {tip}({})", katman_a.kaynak());

        // ── KatmanKayit üzerinden üret (artık match/if-else yok) ──────────
        let katman = KatmanKayit::varsayilan().olustur(&tip, &katman_a)?;

        // ── Önceki katmanla boyut uyum kontrolü ───────────────────────────
        // (sadece boyutu bilinen katmanlar için — 0 dönenler atlanır)
        if let Some(onceki) = model.layers.last() {
            let beklenen = onceki.output_size();
            let gelen = katman.input_size();
            if beklenen != 0 && gelen != 0 && gelen != beklenen {
                return Err(TurkError::ShapeMismatch(format!(
                    "Katman boyut uyumsuzluğu!\n  \
                     Önceki katman çıkışı : {beklenen}\n  \
                     Yeni katman girişi   : {gelen}\n  \
                     İpucu: ilk parametreyi {beklenen} yapın."
                )));
            }
        }

        info!(
            "Katman eklendi: {} (girdi={}, çıktı={})",
            katman.layer_type(),
            katman.input_size(),
            katman.output_size()
        );
        model.add_boxed(katman);
        Ok(Value::None)
    }

    /// Derleme komutunu işler.
    ///
    /// ```text
    /// derle(adam)
    /// derle(adam, loss=mse)
    /// derle(optimizer=adam, loss=mse, ogrenme_orani=0.05)
    /// ```
    fn derle_icerik(&mut self, a: &Argumanlar) -> Result<Value> {
        let model = self
            .model
            .as_mut()
            .ok_or_else(|| TurkError::RuntimeError("Önce model oluşturmalısınız".into()))?;

        let params = derle_parametreleri(a)?;
        let optimizer = optimizer_olustur(&params.optimizer, params.ogrenme_orani)?;
        let loss = create_loss(&params.loss)?;

        info!(
            "Model derleniyor: optimizer={}, loss={}, lr={}{}",
            params.optimizer,
            params.loss,
            optimizer.learning_rate(),
            if params.ogrenme_orani.is_none() {
                " (varsayılan)"
            } else {
                ""
            }
        );

        model.compile_with_loss(optimizer, loss);

        if let Some(cihaz_str) = params.cihaz {
            let cihaz = Cihaz::from_str(&cihaz_str)?;
            cihaz.hazirla()?;
            model.set_cihaz(cihaz);
            info!("Cihaz ayarlandı: {}", cihaz.ad());
        }

        Ok(Value::None)
    }

    /// `degerlendir()` / `dogruluk()` için kullanılan küme: doğrulama verisi varsa o,
    /// yoksa bellekteki eğitim verisi.
    fn degerlendirme_kumesi(&self) -> Result<(ndarray::Array2<Float>, ndarray::Array2<Float>)> {
        let isim = self.aktif_veri.as_ref().ok_or_else(|| {
            TurkError::DataError(
                "Değerlendirme için veri yok. Önce veri_yukle() komutunu kullanın.".into(),
            )
        })?;
        let veri = self
            .veri_setleri
            .get(isim)
            .ok_or_else(|| TurkError::DataError(format!("Veri seti bulunamadı: {isim}")))?;
        let (x, y) = match veri.val_veri() {
            Some((x, y)) => (x.clone(), y.clone()),
            None => veri.egitim_matrisleri().ok_or_else(|| {
                TurkError::DataError(
                    "Büyük CSV verisi bellekte tutulmuyor; değerlendirme için \
                     veri_yukle(\"dosya.csv\", bolme=0.2) ile doğrulama kümesi ayırın."
                        .into(),
                )
            })?,
        };
        // Eğitimdeki etiket dönüşümünün aynısı (ör. sınıf kimliği → one-hot)
        let donusum = match &self.model {
            Some(model) => etiket_uyumu(
                veri.etiket_sutun_sayisi(),
                model.layers.last().map(|k| k.output_size()).unwrap_or(0),
                model.loss_name(),
                veri.kaynak(),
            )?,
            None => EtiketDonusumu::Yok,
        };
        Ok((x, etiketleri_donustur(y, donusum)?))
    }

    fn degerlendirme_on_kontrol(&self) -> Result<()> {
        let model = self
            .model
            .as_ref()
            .ok_or_else(|| TurkError::RuntimeError("Önce model oluşturup eğitmelisiniz".into()))?;
        if model.optimizer.is_none() {
            return Err(TurkError::RuntimeError(
                "Model derlenmemiş. Önce derle(adam) kullanın.".into(),
            ));
        }
        if self.aktif_veri.is_none() && !self.harici_veri_bekleniyor {
            return Err(TurkError::DataError(
                "Değerlendirme için veri yok. Önce veri_yukle() komutunu kullanın.".into(),
            ));
        }
        Ok(())
    }

    /// `degerlendir()` — kaybı (MSE) sayı olarak döndürür.
    fn degerlendir_komutu(&mut self, kontrol_modu: bool) -> Result<Value> {
        if kontrol_modu {
            self.degerlendirme_on_kontrol()?;
            return Ok(Value::Number(0.0));
        }
        let (x, y) = self.degerlendirme_kumesi()?;
        let model = self
            .model
            .as_mut()
            .ok_or_else(|| TurkError::RuntimeError("Önce model oluşturup eğitmelisiniz".into()))?;
        let kayip = model.evaluate(&x.view(), &y.view())?;
        Ok(Value::Number(dtype::to_f64(kayip)))
    }

    /// `dogruluk()` — 0 ile 1 arasında doğruluk oranı döndürür.
    fn dogruluk_komutu(&mut self, kontrol_modu: bool) -> Result<Value> {
        use crate::metrics::{Accuracy, Metric};
        if kontrol_modu {
            self.degerlendirme_on_kontrol()?;
            return Ok(Value::Number(0.0));
        }
        let (x, y) = self.degerlendirme_kumesi()?;
        let model = self
            .model
            .as_mut()
            .ok_or_else(|| TurkError::RuntimeError("Önce model oluşturup eğitmelisiniz".into()))?;
        let tahmin = model.predict(&x.view())?;
        let oran = Accuracy::new().compute(&y.view(), &tahmin.view());
        Ok(Value::Number(dtype::to_f64(oran)))
    }

    /// `tahmin([[x1, x2], ...])` — her satır bir örnek. Statik analizde yalnızca
    /// girdi biçimi ve boyutu doğrulanır.
    /// `metin_veri_yukle("yorumlar.csv", metin="metin", etiket="etiket",
    /// sozluk=300, uzunluk=20, bolme=0.2)`
    ///
    /// Metin sütunundan alt-sözcük (BPE) tokenizer eğitir, her metni `uzunluk`
    /// kimliğe kodlar (gömme katmanının girdisi) ve etiketleri sınıf
    /// kimliklerine çevirir: iki sınıf → tek sütun 0/1, daha fazlası → one-hot.
    fn metin_veri_yukle_icerik(&mut self, a: &Argumanlar, kontrol_modu: bool) -> Result<Value> {
        a.denetle("metin_veri_yukle", METIN_VERI_YUKLE_ANAHTARLARI, 1)?;
        let mut dosya = a.konum(0).map(Arg::metin);
        let mut metin_sutun = "metin".to_string();
        let mut etiket_sutun = "etiket".to_string();
        let mut sozluk = 300usize;
        let mut uzunluk = 20usize;
        let mut bolme: Option<f64> = None;
        let sayi = |anahtar: &str, d: &str| -> Result<usize> {
            d.parse::<usize>().map_err(|_| {
                TurkError::SyntaxError(format!(
                    "metin_veri_yukle: {anahtar} pozitif tamsayı olmalı, gelen: '{d}'"
                ))
            })
        };
        for (anahtar, d) in &a.adlandirilmis {
            let deger = d.metin();
            match anahtar.as_str() {
                "dosya" | "kaynak" => dosya = Some(deger),
                "metin" | "metin_kolon" | "text" => metin_sutun = deger,
                "etiket" | "hedef" | "label" => etiket_sutun = deger,
                "sozluk" | "sozluk_boyutu" | "kelime" => sozluk = sayi("sozluk", &deger)?,
                "uzunluk" | "sekans" => uzunluk = sayi("uzunluk", &deger)?,
                "bolme" => {
                    bolme = Some(deger.parse::<f64>().map_err(|_| {
                        TurkError::SyntaxError(format!(
                            "bolme sayısal olmalı (örn. 0.2), gelen: '{deger}'"
                        ))
                    })?)
                }
                diger => {
                    return Err(TurkError::SyntaxError(format!(
                        "metin_veri_yukle: bilinmeyen parametre '{diger}' \
                         (geçerli: metin, etiket, sozluk, uzunluk, bolme)"
                    )))
                }
            }
        }
        let dosya = dosya.ok_or_else(|| {
            TurkError::SyntaxError(
                "metin_veri_yukle: dosya belirtilmedi. Örnek: metin_veri_yukle(\"yorumlar.csv\")"
                    .into(),
            )
        })?;
        if uzunluk == 0 || sozluk < 3 {
            return Err(TurkError::ValueError(
                "metin_veri_yukle: uzunluk > 0 ve sozluk ≥ 3 olmalı".into(),
            ));
        }

        #[cfg(target_arch = "wasm32")]
        {
            let _ = (kontrol_modu, bolme, metin_sutun, etiket_sutun);
            return Err(TurkError::RuntimeError(format!(
                "metin_veri_yukle WASM ortamında desteklenmiyor (disk yok): '{dosya}'"
            )));
        }

        #[cfg(not(target_arch = "wasm32"))]
        {
            if kontrol_modu && !std::path::Path::new(&dosya).exists() {
                warn!("⚠ '{dosya}' bulunamadı — veri boyutu kontrolü atlandı");
                self.harici_veri_bekleniyor = true;
                self.aktif_veri = None;
                return Ok(Value::None);
            }
            let icerik = std::fs::read_to_string(&dosya)
                .map_err(|e| TurkError::DataError(format!("'{dosya}' okunamadı: {e}")))?;
            let satirlar = crate::metin::csv_ayristir_denetli(&icerik).map_err(|e| match e {
                TurkError::DataError(m) => TurkError::DataError(format!("'{dosya}': {m}")),
                diger => diger,
            })?;
            let (baslik, govde) = satirlar
                .split_first()
                .ok_or_else(|| TurkError::DataError(format!("'{dosya}' boş")))?;
            let sutun = |ad: &str| -> Result<usize> {
                baslik.iter().position(|b| b.trim() == ad).ok_or_else(|| {
                    TurkError::DataError(format!(
                        "'{dosya}' içinde '{ad}' sütunu yok (sütunlar: {})",
                        baslik.join(", ")
                    ))
                })
            };
            let (mi, ei) = (sutun(&metin_sutun)?, sutun(&etiket_sutun)?);
            let mut metinler = Vec::with_capacity(govde.len());
            let mut etiketler = Vec::with_capacity(govde.len());
            for (i, satir) in govde.iter().enumerate() {
                let (Some(m), Some(e)) = (satir.get(mi), satir.get(ei)) else {
                    return Err(TurkError::DataError(format!(
                        "'{dosya}' {}. satırda sütun eksik",
                        i + 2
                    )));
                };
                metinler.push(m.as_str());
                etiketler.push(e.trim().to_string());
            }
            if metinler.is_empty() {
                return Err(TurkError::DataError(format!(
                    "'{dosya}' veri satırı içermiyor"
                )));
            }

            let tokenizer =
                crate::metin::AltSozcukTokenizer::egit(metinler.iter().copied(), sozluk)?;
            if tokenizer.sozluk_boyutu() > sozluk {
                warn!(
                    "⚠ Metinlerde {} farklı karakter var; sözlük {} birime çıktı \
                     (gommeli(kelime=...) en az bu kadar olmalı)",
                    tokenizer.sozluk_boyutu() - 2,
                    tokenizer.sozluk_boyutu()
                );
            }

            let mut siniflar: Vec<String> = etiketler.clone();
            siniflar.sort_by(|a, b| match (a.parse::<f64>(), b.parse::<f64>()) {
                (Ok(x), Ok(y)) => x.partial_cmp(&y).unwrap_or(std::cmp::Ordering::Equal),
                _ => a.cmp(b),
            });
            siniflar.dedup();
            if siniflar.len() < 2 {
                return Err(TurkError::DataError(format!(
                    "'{dosya}': en az iki farklı etiket gerekli, bulunan: {siniflar:?}"
                )));
            }
            let n = metinler.len();
            let mut x = ndarray::Array2::<Float>::zeros((n, uzunluk));
            for (i, m) in metinler.iter().enumerate() {
                for (t, k) in tokenizer.kodla_sabit(m, uzunluk).into_iter().enumerate() {
                    x[[i, t]] = k as Float;
                }
            }
            let ikili = siniflar.len() == 2;
            let mut y =
                ndarray::Array2::<Float>::zeros((n, if ikili { 1 } else { siniflar.len() }));
            for (i, e) in etiketler.iter().enumerate() {
                let s = siniflar.iter().position(|c| c == e).unwrap_or(0);
                if ikili {
                    y[[i, 0]] = s as Float;
                } else {
                    y[[i, s]] = 1.0;
                }
            }

            let veri = CsvVeriAkisi::bellekten(&dosya, x, y, bolme.map(dtype::from_f64))?;
            let ozet = format!(
                "Metin verisi: {n} örnek ({} eğitim, {} doğrulama), sözlük {} birim, \
                 uzunluk {uzunluk}, sınıflar: {}",
                veri.egitim_satir_sayisi(),
                veri.val_satir_sayisi(),
                tokenizer.sozluk_boyutu(),
                siniflar.join(" / ")
            );
            info!("{ozet}");
            self.veri_setleri.insert(dosya.clone(), veri);
            self.aktif_veri = Some(dosya);
            self.metin_isleyici = Some(MetinIsleyici {
                tokenizer,
                uzunluk,
                siniflar,
            });
            if kontrol_modu {
                return Ok(Value::None);
            }
            Ok(Value::Text(ozet))
        }
    }

    /// `tahmin_metin("çok güzel bir film")` — metni kodlayıp modelle sınıflandırır.
    fn tahmin_metin_icerik(&mut self, a: &Argumanlar, kontrol_modu: bool) -> Result<Value> {
        if let Some((k, d)) = a.adlandirilmis.first() {
            return Err(TurkError::SyntaxError(format!(
                "tahmin_metin: tırnaklı metin bekleniyordu, gelen: '{k}={}'",
                d.kaynak()
            )));
        }
        let metinler: Vec<String> = a
            .konumsal
            .iter()
            .map(|d| match d {
                Arg::Metin(m) => Ok(m.clone()),
                diger => Err(TurkError::SyntaxError(format!(
                    "tahmin_metin: tırnaklı metin bekleniyordu, gelen: '{}'",
                    diger.kaynak()
                ))),
            })
            .collect::<Result<_>>()?;
        if metinler.is_empty() || metinler.iter().all(|m| m.trim().is_empty()) {
            return Err(TurkError::ValueError(
                "tahmin_metin: metin boş olamaz".into(),
            ));
        }
        let isleyici =
            match &self.metin_isleyici {
                Some(i) => i,
                None if kontrol_modu && self.harici_veri_bekleniyor => {
                    return Ok(Value::Text(String::new()))
                }
                None => return Err(TurkError::RuntimeError(
                    "tahmin_metin: önce metin_veri_yukle(...) ya da sozluk_yukle(...) çalıştırın"
                        .into(),
                )),
            };
        if isleyici.uretim_icin_mi() {
            return Err(TurkError::RuntimeError(
                "tahmin_metin: sözlük dil_verisi_yukle ile kuruldu, sınıf adı yok. Metin \
                 üretmek için metin_uret(...) kullanın."
                    .into(),
            ));
        }
        let model = self
            .model
            .as_mut()
            .ok_or_else(|| TurkError::RuntimeError("Önce model oluşturup eğitmelisiniz".into()))?;
        let girdi = model.layers.first().map(|l| l.input_size()).unwrap_or(0);
        if girdi != 0 && girdi != isleyici.uzunluk {
            return Err(TurkError::ShapeMismatch(format!(
                "tahmin_metin: model {girdi} girdi bekliyor, metinler {} kimliğe kodlanıyor",
                isleyici.uzunluk
            )));
        }
        if kontrol_modu {
            // Çalışırken de metin döner: sonuç üzerinde metin yöntemi çağıran betik hatalı sayılmasın
            return Ok(Value::Text(String::new()));
        }
        let mut x = ndarray::Array2::<Float>::zeros((metinler.len(), isleyici.uzunluk));
        for (i, m) in metinler.iter().enumerate() {
            for (t, k) in isleyici
                .tokenizer
                .kodla_sabit(m, isleyici.uzunluk)
                .into_iter()
                .enumerate()
            {
                x[[i, t]] = k as Float;
            }
        }
        let cikti = model.predict(&x.view())?;
        let mut sonuc = String::new();
        for (m, satir) in metinler.iter().zip(cikti.rows()) {
            let (sinif, olasilik) = if satir.len() == 1 {
                let p = dtype::to_f64(satir[0]);
                if p >= 0.5 {
                    (isleyici.siniflar.get(1), p)
                } else {
                    (isleyici.siniflar.first(), 1.0 - p)
                }
            } else {
                let (i, p) = satir
                    .iter()
                    .enumerate()
                    .fold((0, f64::MIN), |(bi, bp), (i, &v)| {
                        let v = dtype::to_f64(v);
                        if v > bp {
                            (i, v)
                        } else {
                            (bi, bp)
                        }
                    });
                (isleyici.siniflar.get(i), p)
            };
            let sinif = sinif.map(String::as_str).unwrap_or("?");
            sonuc.push_str(&format!("\"{m}\" → {sinif} (%{:.0})\n", olasilik * 100.0));
        }
        Ok(Value::Text(sonuc))
    }

    /// `dil_verisi_yukle("adlar.txt", sozluk=300, uzunluk=20, bolme=0.1)`
    ///
    /// Düz metin dosyasının boş olmayan her satırı bir metindir. Metinlerden alt-sözcük
    /// (BPE) tokenizer eğitir ve her konum için "önceki `uzunluk` birim → sonraki birim"
    /// örneği kurar ([`crate::dil_modeli`]). Doğrulama kümesi satır satır ayrılır: aynı
    /// satırın parçaları iki kümeye birden düşmez.
    fn dil_verisi_yukle_icerik(&mut self, a: &Argumanlar, kontrol_modu: bool) -> Result<Value> {
        a.denetle("dil_verisi_yukle", DIL_VERISI_YUKLE_ANAHTARLARI, 1)?;
        let dosya = a
            .al(&["dosya", "kaynak"], 0)
            .map(Arg::metin)
            .filter(|d| !d.trim().is_empty())
            .ok_or_else(|| {
                TurkError::SyntaxError(
                    "dil_verisi_yukle: dosya belirtilmedi. Örnek: dil_verisi_yukle(\"adlar.txt\")"
                        .into(),
                )
            })?;
        let sayi = |adlar: &[&str], varsayilan: usize| -> Result<usize> {
            a.ad(adlar).map_or(Ok(varsayilan), |d| {
                d.tamsayi().ok_or_else(|| {
                    TurkError::SyntaxError(format!(
                        "dil_verisi_yukle: {} pozitif tamsayı olmalı, gelen: '{}'",
                        adlar[0],
                        d.metin()
                    ))
                })
            })
        };
        let sozluk = sayi(&["sozluk", "sozluk_boyutu", "kelime"], 300)?;
        let uzunluk = sayi(&["uzunluk", "sekans"], 20)?;
        let bolme = a
            .ad(&["bolme"])
            .map(|d| {
                d.sayi().filter(|b| (0.0..1.0).contains(b)).ok_or_else(|| {
                    TurkError::ValueError(format!(
                        "dil_verisi_yukle: bolme 0 ile 1 arasında olmalı (örn. 0.1), gelen: '{}'",
                        d.metin()
                    ))
                })
            })
            .transpose()?;
        if uzunluk == 0 || sozluk < 3 {
            return Err(TurkError::ValueError(
                "dil_verisi_yukle: uzunluk > 0 ve sozluk ≥ 3 olmalı".into(),
            ));
        }

        #[cfg(target_arch = "wasm32")]
        {
            let _ = (kontrol_modu, bolme);
            return Err(TurkError::RuntimeError(format!(
                "dil_verisi_yukle WASM ortamında desteklenmiyor (disk yok): '{dosya}'"
            )));
        }

        #[cfg(not(target_arch = "wasm32"))]
        {
            use crate::dil_modeli;

            if kontrol_modu && !std::path::Path::new(&dosya).exists() {
                warn!("⚠ '{dosya}' bulunamadı — veri boyutu kontrolü atlandı");
                self.harici_veri_bekleniyor = true;
                self.aktif_veri = None;
                return Ok(Value::None);
            }
            let icerik = std::fs::read_to_string(&dosya)
                .map_err(|e| TurkError::DataError(format!("'{dosya}' okunamadı: {e}")))?;
            let tokenizer = crate::metin::AltSozcukTokenizer::egit(icerik.lines(), sozluk)?;
            if tokenizer.sozluk_boyutu() > sozluk {
                warn!(
                    "⚠ Metinlerde {} farklı karakter var; sözlük {} birime çıktı \
                     (gommeli(kelime=...) ve son katman en az bu kadar olmalı)",
                    tokenizer.sozluk_boyutu() - 2,
                    tokenizer.sozluk_boyutu()
                );
            }
            let metinler: Vec<Vec<usize>> = icerik
                .lines()
                .map(|satir| tokenizer.kodla(satir))
                .filter(|m| !m.is_empty())
                .collect();
            let ornek = dil_modeli::ornek_sayisi(&metinler);
            if ornek.saturating_mul(uzunluk) > DIL_VERISI_AZAMI_GIRDI {
                return Err(TurkError::DataError(format!(
                    "'{dosya}': {ornek} örnek × {uzunluk} birim çok büyük (sınır: çarpımları \
                     {DIL_VERISI_AZAMI_GIRDI}). Dosyayı ya da uzunluk değerini küçültün."
                )));
            }

            let bolme = bolme.map(dtype::from_f64);
            let (egitim, dogrulama) = crate::veri::bellek_bol(metinler.len(), bolme);
            let kume = |sira: &[usize]| {
                let secilen: Vec<Vec<usize>> = sira.iter().map(|&i| metinler[i].clone()).collect();
                dil_modeli::ornekler(&secilen, uzunluk)
            };
            let veri = CsvVeriAkisi::bellekten_ayrik(
                &dosya,
                kume(&egitim),
                (!dogrulama.is_empty()).then(|| kume(&dogrulama)),
                bolme,
            );
            let ozet = format!(
                "Dil verisi: {} satır ({} eğitim, {} doğrulama), {ornek} örnek, \
                 sözlük {} birim, uzunluk {uzunluk}",
                metinler.len(),
                egitim.len(),
                dogrulama.len(),
                tokenizer.sozluk_boyutu()
            );
            info!("{ozet}");
            self.veri_setleri.insert(dosya.clone(), veri);
            self.aktif_veri = Some(dosya);
            self.metin_isleyici = Some(MetinIsleyici {
                tokenizer,
                uzunluk,
                siniflar: Vec::new(),
            });
            if kontrol_modu {
                return Ok(Value::None);
            }
            Ok(Value::Text(ozet))
        }
    }

    /// `metin_uret("kara", uzunluk=20, sicaklik=0.8)` — başlangıcın devamını modele yazdırır.
    ///
    /// Model metni bitirene ya da `uzunluk` yeni birim üretilene kadar sürer; başlangıç
    /// verilmezse metin baştan yazılır. Sonuç küçük harflidir (sözlük de öyle).
    fn metin_uret_icerik(&mut self, a: &Argumanlar, kontrol_modu: bool) -> Result<Value> {
        use crate::dil_modeli::{baglam_yaz, sonraki_birim, BITTI};
        use rand::Rng;

        a.denetle("metin_uret", METIN_URET_ANAHTARLARI, 1)?;
        let baslangic = match a.al(&["baslangic"], 0) {
            None => "",
            Some(Arg::Metin(m)) => m.as_str(),
            Some(diger) => {
                return Err(TurkError::SyntaxError(format!(
                    "metin_uret: tırnaklı metin bekleniyordu, gelen: '{}'",
                    diger.kaynak()
                )))
            }
        };
        let azami = a.ad(&["uzunluk"]).map_or(Ok(40), |d| {
            d.tamsayi().ok_or_else(|| {
                TurkError::SyntaxError(format!(
                    "metin_uret: uzunluk pozitif tamsayı olmalı, gelen: '{}'",
                    d.metin()
                ))
            })
        })?;
        let sicaklik = a.ad(&["sicaklik"]).map_or(Ok(0.8), |d| {
            d.sayi()
                .filter(|t| t.is_finite() && *t >= 0.0)
                .ok_or_else(|| {
                    TurkError::ValueError(format!(
                        "metin_uret: sicaklik 0 ya da pozitif bir sayı olmalı, gelen: '{}'",
                        d.metin()
                    ))
                })
        })?;
        let isleyici = match &self.metin_isleyici {
            Some(i) => i,
            None if kontrol_modu && self.harici_veri_bekleniyor => {
                return Ok(Value::Text(String::new()))
            }
            None => {
                return Err(TurkError::RuntimeError(
                    "metin_uret: önce dil_verisi_yukle(...) ya da sozluk_yukle(...) çalıştırın"
                        .into(),
                ))
            }
        };
        if !isleyici.uretim_icin_mi() {
            return Err(TurkError::RuntimeError(
                "metin_uret: sözlük metin_veri_yukle ile sınıflandırma için kuruldu. Veriyi \
                 dil_verisi_yukle(...) ile yükleyip modeli onunla eğitin."
                    .into(),
            ));
        }
        let mut kimlikler = isleyici.tokenizer.kodla(baslangic);
        if kimlikler.contains(&1) {
            return Err(TurkError::ValueError(format!(
                "metin_uret: '{baslangic}' eğitim verisinde hiç geçmeyen bir karakter içeriyor"
            )));
        }

        let model = self
            .model
            .as_mut()
            .ok_or_else(|| TurkError::RuntimeError("Önce model oluşturup eğitmelisiniz".into()))?;
        let sozluk = isleyici.tokenizer.sozluk_boyutu();
        let girdi = model.layers.first().map_or(0, |l| l.input_size());
        if girdi != 0 && girdi != isleyici.uzunluk {
            return Err(TurkError::ShapeMismatch(format!(
                "metin_uret: model {girdi} girdi bekliyor, metinler {} kimliğe kodlanıyor",
                isleyici.uzunluk
            )));
        }
        let olasilik_verir = model.layers.last().is_some_and(|son| {
            son.output_size() >= sozluk && son.activation_type() == Activation::Softmax
        });
        if !olasilik_verir {
            return Err(TurkError::ShapeMismatch(format!(
                "metin_uret: model her birim için bir olasılık vermeli. Son katmanı \
                 yogun(..., {sozluk}, \"softmax\") yapın."
            )));
        }
        if kontrol_modu {
            return Ok(Value::Text(String::new()));
        }

        let mut x = ndarray::Array2::<Float>::zeros((1, isleyici.uzunluk));
        for _ in 0..azami {
            baglam_yaz(&kimlikler, x.row_mut(0));
            let cikti = model.predict(&x.view())?;
            let mut olasiliklar: Vec<f64> = cikti
                .iter()
                .take(sozluk)
                .map(|&p| dtype::to_f64(p))
                .collect();
            olasiliklar[1] = 0.0; // <bilinmeyen> yazılmaz
            if kimlikler.is_empty() {
                olasiliklar[BITTI] = 0.0; // boş metin üretilmez
            }
            let r = crate::rastgele::ile(|u| u.gen::<f64>());
            let birim = sonraki_birim(&olasiliklar, sicaklik, r).ok_or_else(|| {
                TurkError::RuntimeError(
                    "metin_uret: model geçerli bir olasılık vermedi (eğitim ıraksamış olabilir)"
                        .into(),
                )
            })?;
            if birim == BITTI {
                break;
            }
            kimlikler.push(birim);
        }
        Ok(Value::Text(isleyici.tokenizer.coz(&kimlikler)))
    }

    /// `sozluk_kaydet("sozluk.json")` — tokenizer, uzunluk ve sınıf adlarını yazar.
    fn sozluk_kaydet_icerik(&mut self, a: &Argumanlar, kontrol_modu: bool) -> Result<Value> {
        let yol = dosya_yolu_argumandan(a)?;
        if kontrol_modu {
            return Ok(Value::None);
        }
        let isleyici = self.metin_isleyici.as_ref().ok_or_else(|| {
            TurkError::RuntimeError(
                "sozluk_kaydet: önce metin_veri_yukle(...) ya da dil_verisi_yukle(...) çalıştırın"
                    .into(),
            )
        })?;
        #[cfg(target_arch = "wasm32")]
        {
            let _ = (yol, isleyici);
            return Err(TurkError::RuntimeError(
                "sozluk_kaydet WASM ortamında desteklenmiyor (disk yok).".into(),
            ));
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            std::fs::write(&yol, serde_json::to_string_pretty(isleyici)?)?;
            info!("Sözlük kaydedildi: {yol}");
            Ok(Value::None)
        }
    }

    /// `sozluk_yukle("sozluk.json")`
    fn sozluk_yukle_icerik(&mut self, a: &Argumanlar, kontrol_modu: bool) -> Result<Value> {
        let yol = dosya_yolu_argumandan(a)?;
        #[cfg(target_arch = "wasm32")]
        {
            let _ = (yol, kontrol_modu);
            return Err(TurkError::RuntimeError(
                "sozluk_yukle WASM ortamında desteklenmiyor (disk yok).".into(),
            ));
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            if kontrol_modu && !std::path::Path::new(&yol).exists() {
                warn!("⚠ '{yol}' bulunamadı — sözlük çalışma zamanında yüklenecek");
                self.harici_veri_bekleniyor = true;
                return Ok(Value::None);
            }
            let icerik = std::fs::read_to_string(&yol)?;
            let mut isleyici: MetinIsleyici = serde_json::from_str(&icerik)?;
            // Arama tablolarını yeniden kur
            isleyici.tokenizer = crate::metin::AltSozcukTokenizer::json_den(
                &serde_json::to_string(&isleyici.tokenizer)?,
            )?;
            self.metin_isleyici = Some(isleyici);
            Ok(Value::None)
        }
    }

    fn tahmin_icerik(&mut self, a: &Argumanlar, kontrol_modu: bool) -> Result<Value> {
        let satirlar: Vec<Vec<f64>> = tahmin_girdisi(a).ok_or_else(|| {
            TurkError::SyntaxError(format!(
                "tahmin: girdi sayı listesi olmalı, örnek: tahmin([[0.0, 1.0]]) (gelen: '{}')",
                a.kaynak()
            ))
        })?;
        if satirlar.is_empty() {
            return Err(TurkError::ValueError(
                "tahmin: en az bir örnek gerekli".into(),
            ));
        }

        let model = self
            .model
            .as_mut()
            .ok_or_else(|| TurkError::RuntimeError("Önce model oluşturup eğitmelisiniz".into()))?;
        let girdi = model.layers.first().map(|l| l.input_size()).unwrap_or(0);
        let genislik = satirlar[0].len();
        if let Some((i, s)) = satirlar
            .iter()
            .enumerate()
            .find(|(_, s)| s.len() != genislik)
        {
            return Err(TurkError::ShapeMismatch(format!(
                "tahmin: {}. örnek {} değer içeriyor, ilk örnek {genislik}",
                i + 1,
                s.len()
            )));
        }
        if girdi != 0 && genislik != girdi {
            return Err(TurkError::ShapeMismatch(format!(
                "tahmin: model {girdi} girdi bekliyor, örnekler {genislik} değer içeriyor"
            )));
        }
        if kontrol_modu {
            return Ok(Value::None);
        }

        let veri: Vec<Float> = satirlar
            .iter()
            .flatten()
            .copied()
            .map(dtype::from_f64)
            .collect();
        let x = ndarray::Array2::from_shape_vec((satirlar.len(), genislik), veri)
            .map_err(|e| TurkError::ShapeMismatch(format!("tahmin: {e}")))?;
        let cikti = model.predict(&x.view())?;

        let mut metin = String::new();
        for (girdi_satiri, cikti_satiri) in satirlar.iter().zip(cikti.rows()) {
            let degerler: Vec<String> = cikti_satiri
                .iter()
                .map(|v| format!("{:.4}", dtype::to_f64(*v)))
                .collect();
            metin.push_str(&format!("{girdi_satiri:?} → [{}]\n", degerler.join(", ")));
        }
        Ok(Value::Text(metin))
    }

    /// Model bilgisi komutunu işler — katman zinciri, parametre sayısı, optimizer/loss.
    fn model_bilgisi_komutu(&mut self) -> Result<Value> {
        let model = self
            .model
            .as_ref()
            .ok_or_else(|| TurkError::RuntimeError("Önce model oluşturmalısınız".into()))?;

        // Yazdırma çağırana bırakılır (CLI, REPL, WASM); burada basmak çift çıktı verirdi.
        Ok(Value::Text(model.summary()))
    }

    /// Eğitim komutunu işler.
    ///
    /// Sözdizimi:
    /// ```text
    /// egit(epoch, batch_boyutu)
    /// egit(200, 4, devam_et=true)
    /// egit(200, 4, sabir=10, min_delta=0.0001)
    /// egit(epoch=200, batch_boyutu=4, sabir=10)
    /// ```
    fn egit_icerik(&mut self, a: &Argumanlar) -> Result<Value> {
        let p = egit_parametreleri(a)?;

        let veri_ismi = self.aktif_veri.clone().ok_or_else(|| {
            TurkError::DataError(
                "Eğitim verisi yüklenmemiş. Önce veri_yukle() komutunu kullanın.".into(),
            )
        })?;
        let veri = self
            .veri_setleri
            .get(&veri_ismi)
            .ok_or_else(|| TurkError::DataError(format!("Veri seti bulunamadı: {veri_ismi}")))?
            .clone();

        if p.devam_et {
            #[cfg(not(target_arch = "wasm32"))]
            {
                let kayit_yolu = self.kaydet_yolu.clone().unwrap_or_else(|| {
                    warn!(
                        "devam_et=true verildi ancak kaydet_yolu bilinmiyor; \
                           'xor_model.json' varsayılanı kullanılıyor."
                    );
                    "xor_model.json".to_string()
                });

                if std::path::Path::new(&kayit_yolu).exists() {
                    info!("▶ Checkpoint yükleniyor: '{kayit_yolu}'");
                    let model = self.model.as_mut().ok_or_else(|| {
                        TurkError::RuntimeError("Model henüz oluşturulmamış".into())
                    })?;
                    model.load(&kayit_yolu)?;
                    info!("Checkpoint başarıyla yüklendi — eğitime kaldığı yerden devam ediliyor.");
                } else {
                    warn!(
                        "devam_et=true verildi ancak '{kayit_yolu}' bulunamadı; \
                         sıfırdan eğitim başlatılıyor."
                    );
                }
            }
            #[cfg(target_arch = "wasm32")]
            {
                warn!("devam_et WASM'da yok sayıldı (disk checkpoint yok).");
            }
        }

        let model = self.model.as_mut().ok_or_else(|| {
            TurkError::RuntimeError("Önce model oluşturmalı ve derlemelisiniz".into())
        })?;
        egitim_on_kosullari(model)?;
        if let Some(k) = p.kirp {
            model.set_gradyan_kirpma(Some(dtype::from_f64(k)))?;
        }
        if let Some(plan) = p.plan {
            // Devam ederken aynı plan yeniden verildiyse kaldığı yerden sürer;
            // farklı bir plan yeni bir plan başlatır.
            let ayni = model.egitim.plan.map(|mut eski| {
                if plan.toplam.is_none() {
                    eski.toplam = None;
                }
                eski.baslangic = 0;
                eski == plan
            });
            if ayni != Some(true) {
                model.set_ogrenme_plani(Some(plan));
            }
        }

        let veri_ozellik = veri.ozellik_sayisi();
        if let Some(ilk_katman) = model.layers.first() {
            let model_girdi = ilk_katman.input_size();
            if model_girdi != 0 && veri_ozellik != model_girdi {
                return Err(TurkError::ShapeMismatch(format!(
                    "Veri–Model giriş boyutu uyumsuzluğu!\n  \
                     CSV özellik sayısı   : {veri_ozellik}\n  \
                     Modelin ilk katmanı  : {model_girdi} giriş bekliyor\n  \
                     Kaynak               : {}\n  \
                     İpucu: CSV'deki sütun sayısını veya modelin ilk katmanını güncelleyin.",
                    veri.kaynak()
                )));
            }
        }

        let cikti = model.layers.last().map(|k| k.output_size()).unwrap_or(0);
        let donusum = etiket_uyumu(
            veri.etiket_sutun_sayisi(),
            cikti,
            model.loss_name(),
            veri.kaynak(),
        )?;
        if let EtiketDonusumu::OneHot(k) = donusum {
            info!("Etiketler sınıf kimliği olarak okunup {k} sınıflı one-hot'a çevriliyor.");
        }

        // En iyi model: kaydet() önceden çağrıldıysa onun yanına, yoksa geçici dizine
        // (eğitimden sonra silinir) — çalışma dizinine istenmeyen dosya yazılmaz.
        #[cfg(not(target_arch = "wasm32"))]
        let (checkpoint_yolu, checkpoint_gecici) = match &self.kaydet_yolu {
            Some(yol) => (
                format!("{}_en_iyi.json", yol.trim_end_matches(".json")),
                false,
            ),
            None => {
                let ad = format!(
                    "turk_{}_{}_en_iyi.json",
                    std::process::id(),
                    std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map(|d| d.as_nanos())
                        .unwrap_or(0)
                );
                (
                    std::env::temp_dir().join(ad).to_string_lossy().into_owned(),
                    true,
                )
            }
        };

        let validation_data = match veri.val_veri() {
            Some((x, y)) => Some((x.clone(), etiketleri_donustur(y.clone(), donusum)?)),
            None => None,
        };

        // Doğrulama yoksa geçici en iyi model hiç geri yüklenmez; her iyileşmede
        // tüm modeli diske yazmak boşa I/O olur (büyük modellerde eğitimi yavaşlatır).
        #[cfg(not(target_arch = "wasm32"))]
        let checkpoint =
            (!checkpoint_gecici || validation_data.is_some()).then_some(checkpoint_yolu.as_str());

        let mut early_stopping = p.sabir.map(|patience| {
            // 1e-4'ten küçük iyileşmeler sayılmaz; 0 olunca kayıp çok küçük adımlarla
            // düşerken `sabir` hiç tetiklenmiyordu.
            EarlyStopping::new(
                patience,
                dtype::from_f64(p.min_delta.unwrap_or(VARSAYILAN_MIN_DELTA)),
            )
        });

        info!(
            "Model eğitiliyor (lazy stream): kaynak='{}', egitim={}, val={}, {} özellik, \
             {} epoch, batch={} | loss={} | devam_et={}",
            veri.kaynak(),
            veri.egitim_satir_sayisi(),
            veri.val_satir_sayisi(),
            veri_ozellik,
            p.epochs,
            p.batch_size,
            model.loss_name(),
            p.devam_et
        );

        let batch_boyutu = p.batch_size;

        let mut epoch_cb: Option<crate::model::EpochCallback> = None;
        if let Some(tx) = self.egitim_tx.clone() {
            epoch_cb = Some(Box::new(move |epoch, toplam, loss, val| {
                let _ = tx.send(EgitimIlerleme::Epoch {
                    epoch,
                    toplam,
                    train_loss: dtype::to_f64(loss),
                    val_loss: val.map(dtype::to_f64),
                });
            }));
        }

        let history_sonuc = {
            let batch_kaynak = || {
                veri.epoch_batchleri(batch_boyutu).map(|okuyucu| {
                    okuyucu.map(move |b| {
                        b.and_then(|(x, y)| Ok((x, etiketleri_donustur(y, donusum)?)))
                    })
                })
            };
            #[cfg(not(target_arch = "wasm32"))]
            {
                model.fit_streaming_with_checkpoint(
                    batch_kaynak,
                    p.epochs,
                    validation_data,
                    early_stopping.as_mut(),
                    checkpoint,
                    epoch_cb,
                )
            }
            #[cfg(target_arch = "wasm32")]
            {
                model.fit_streaming_with_checkpoint(
                    batch_kaynak,
                    p.epochs,
                    validation_data,
                    early_stopping.as_mut(),
                    None,
                    epoch_cb,
                )
            }
        };
        #[cfg(not(target_arch = "wasm32"))]
        if checkpoint_gecici {
            let _ = std::fs::remove_file(&checkpoint_yolu);
        }
        let history = history_sonuc?;
        self.son_egitim_epoch = Some(history.epochs_run());

        let son_kayip = if veri.val_satir_sayisi() > 0 {
            if let Some((en_iyi_train, en_iyi_val, en_iyi_ep)) = history.en_iyi_val_kayitlari() {
                info!(
                    "Eğitim tamamlandı — {} epoch çalıştırıldı | \
                     en iyi model geri yüklendi (epoch {en_iyi_ep}): \
                     loss={en_iyi_train:.6}, val_loss={en_iyi_val:.6}",
                    history.epochs_run(),
                );
                dtype::to_f64(en_iyi_train)
            } else {
                let son = history.last_train_loss().unwrap_or(Float::NAN);
                info!(
                    "Eğitim tamamlandı — {} epoch, son kayıp: {son:.6}",
                    history.epochs_run(),
                );
                dtype::to_f64(son)
            }
        } else {
            let son = history.last_train_loss().unwrap_or(Float::NAN);
            info!(
                "Eğitim tamamlandı — {} epoch, son kayıp: {son:.6}",
                history.epochs_run(),
            );
            dtype::to_f64(son)
        };

        if let Some(tx) = &self.egitim_tx {
            let (en_iyi_train, en_iyi_val) = history
                .en_iyi_val_kayitlari()
                .map(|(t, v, _)| (dtype::to_f64(t), Some(dtype::to_f64(v))))
                .unwrap_or_else(|| {
                    (
                        dtype::to_f64(history.last_train_loss().unwrap_or(Float::NAN)),
                        history.last_val_loss().map(dtype::to_f64),
                    )
                });
            let _ = tx.send(EgitimIlerleme::Tamamlandi {
                epoch_sayisi: history.epochs_run(),
                en_iyi_train,
                en_iyi_val,
            });
        }

        // Geçmiş: egit(..., gecmis="yol.json") ya da kaydet() yolunun yanına
        // (`<ad>_gecmis.json`). İkisi de yoksa diske yazılmaz.
        #[cfg(not(target_arch = "wasm32"))]
        {
            let gecmis_yolu = p.gecmis.clone().or_else(|| {
                self.kaydet_yolu
                    .as_ref()
                    .map(|y| format!("{}_gecmis.json", y.trim_end_matches(".json")))
            });
            if let Some(yol) = gecmis_yolu {
                match history.dosyaya_kaydet(&yol) {
                    Ok(_) => info!("Eğitim geçmişi '{yol}' dosyasına kaydedildi."),
                    Err(e) => warn!("Eğitim geçmişi kaydedilemedi: {e}"),
                }
            }
        }

        Ok(Value::Number(son_kayip))
    }

    /// `check` modunda egit — parametreleri ve boyut uyumunu doğrular, eğitim başlatmaz.
    /// Statik analizde `veri_yukle`: dosya diskte yoksa (ör. büyük MNIST CSV'si
    /// henüz indirilmemişse) uyarı verilir ve boyut kontrolü atlanır; sözdizimi
    /// yine doğrulanır.
    #[cfg(not(target_arch = "wasm32"))]
    fn veri_yukle_on_kontrol_icerik(&mut self, a: &Argumanlar) -> Result<Value> {
        if let Ok(yol) = veri_yolu(a) {
            crate::veri::bicim_denetle(&yol)?;
            let yerlesik = matches!(yol.to_lowercase().as_str(), "xor" | "kume");
            if !yerlesik && !std::path::Path::new(&yol).exists() {
                let ipucu = if yol.to_lowercase().contains("mnist") {
                    format!(" (indirmek için: turk veri mnist {yol})")
                } else {
                    String::new()
                };
                warn!(
                    "⚠ '{yol}' bulunamadı{ipucu} — veri boyutu kontrolü atlandı \
                     (çalıştırmadan önce dosyayı oluşturun)"
                );
                self.harici_veri_bekleniyor = true;
                // Önceki veri setinin boyutlarıyla yanlış doğrulama yapılmasın
                self.aktif_veri = None;
                return Ok(Value::None);
            }
        }
        self.veri_yukle_icerik(a)
    }

    #[cfg(target_arch = "wasm32")]
    fn veri_yukle_on_kontrol_icerik(&mut self, a: &Argumanlar) -> Result<Value> {
        self.veri_yukle_icerik(a)
    }

    fn egit_on_kontrol_icerik(&mut self, a: &Argumanlar) -> Result<Value> {
        let p = egit_parametreleri(a)?;

        let model = self.model.as_ref().ok_or_else(|| {
            TurkError::RuntimeError("Önce model oluşturmalı ve derlemelisiniz".into())
        })?;
        egitim_on_kosullari(model)?;

        let veri_ismi = match self.aktif_veri.clone() {
            Some(v) => v,
            None if self.harici_veri_bekleniyor => {
                warn!(
                    "⚠ egit(): veri diskte yok — epoch={}, batch={} sözdizimi geçerli, \
                     boyut kontrolü atlandı",
                    p.epochs, p.batch_size
                );
                return Ok(Value::Number(0.0));
            }
            None => {
                return Err(TurkError::DataError(
                    "Eğitim verisi yüklenmemiş. Önce veri_yukle() komutunu kullanın.".into(),
                ))
            }
        };
        let veri = self
            .veri_setleri
            .get(&veri_ismi)
            .ok_or_else(|| TurkError::DataError(format!("Veri seti bulunamadı: {veri_ismi}")))?;

        let veri_ozellik = veri.ozellik_sayisi();
        if let Some(ilk_katman) = model.layers.first() {
            let model_girdi = ilk_katman.input_size();
            if model_girdi != 0 && veri_ozellik != model_girdi {
                return Err(TurkError::ShapeMismatch(format!(
                    "Veri–Model giriş boyutu uyumsuzluğu!\n  \
                     CSV özellik sayısı   : {veri_ozellik}\n  \
                     Modelin ilk katmanı  : {model_girdi} giriş bekliyor\n  \
                     Kaynak               : {}",
                    veri.kaynak()
                )));
            }
        }

        if let (Some(isleyici), Some(ilk)) = (&self.metin_isleyici, model.layers.first()) {
            if ilk.layer_type() == "Embedding" {
                let kelime = ilk
                    .layer_metadata()
                    .get("kelime_sayisi")
                    .copied()
                    .unwrap_or(0.0) as usize;
                let gereken = isleyici.tokenizer.sozluk_boyutu();
                if kelime < gereken {
                    return Err(TurkError::ShapeMismatch(format!(
                        "Gömme katmanı {kelime} kelimelik, tokenizer sözlüğü {gereken} birim. \
                         gommeli(kelime={gereken}, ...) kullanın."
                    )));
                }
            }
        }

        let cikti = model.layers.last().map(|k| k.output_size()).unwrap_or(0);
        etiket_uyumu(
            veri.etiket_sutun_sayisi(),
            cikti,
            model.loss_name(),
            veri.kaynak(),
        )?;

        info!(
            "✓ egit() statik kontrol geçti — epoch={}, batch={}, kaynak='{}'{}{}",
            p.epochs,
            p.batch_size,
            veri.kaynak(),
            p.sabir.map(|s| format!(", sabir={s}")).unwrap_or_default(),
            if p.devam_et { ", devam_et=true" } else { "" }
        );
        Ok(Value::Number(0.0))
    }

    fn kaydet_on_kontrol_icerik(&self, a: &Argumanlar) -> Result<Value> {
        self.model
            .as_ref()
            .ok_or_else(|| TurkError::RuntimeError("Kaydedilecek model bulunmuyor".into()))?;
        dosya_yolu_argumandan(a)?;
        Ok(Value::None)
    }

    /// Statik analizde `yukle` / `modeli_ikili_yukle`: dosya varsa model gerçekten
    /// yüklenir (sonraki `tahmin` gibi komutlar boyut denetimi yapabilsin);
    /// yoksa uyarı verilir ve modele bağlı komutlar atlanır.
    fn yukle_on_kontrol_icerik(&mut self, a: &Argumanlar, ikili: bool) -> Result<Value> {
        let dosya_yolu = dosya_yolu_argumandan(a)?;
        #[cfg(not(target_arch = "wasm32"))]
        if std::path::Path::new(&dosya_yolu).exists() {
            let mut model = Sequential::new();
            if ikili {
                model.modeli_ikili_yukle(&dosya_yolu)?;
            } else {
                model.load(&dosya_yolu)?;
            }
            self.model = Some(model);
            self.harici_model_bekleniyor = false;
            return Ok(Value::None);
        }
        let _ = ikili;
        warn!("⚠ '{dosya_yolu}' bulunamadı — model boyut kontrolleri atlanacak");
        self.model = None;
        self.harici_model_bekleniyor = true;
        Ok(Value::None)
    }

    fn onnx_on_kontrol(&self, dosya: &str) -> Result<Value> {
        self.model
            .as_ref()
            .ok_or_else(|| TurkError::RuntimeError("Dışa aktarılacak model bulunmuyor".into()))?;
        if dosya.is_empty() {
            return Err(TurkError::SyntaxError(
                "onnx_disa_aktar: dosya yolu boş olamaz".into(),
            ));
        }
        Ok(Value::None)
    }

    fn onnx_disa_aktar_komutu(&mut self, dosya: &str) -> Result<Value> {
        #[cfg(target_arch = "wasm32")]
        {
            let _ = dosya;
            return Err(TurkError::RuntimeError(
                "ONNX dışa aktarma WASM ortamında desteklenmiyor.".into(),
            ));
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let model = self.model.as_ref().ok_or_else(|| {
                TurkError::RuntimeError("Dışa aktarılacak model bulunmuyor".into())
            })?;
            info!("ONNX dışa aktarılıyor: {dosya}");
            crate::onnx::export_onnx(model, dosya)?;
            let mesaj = format!("ONNX dışa aktarıldı: {dosya}");
            Ok(Value::Text(mesaj))
        }
    }

    /// `onnx_ice_aktar("model.onnx.json")`: ONNX JSON dosyasından model yükler.
    fn onnx_ice_aktar_komutu(&mut self, a: &Argumanlar, kontrol_modu: bool) -> Result<Value> {
        let dosya = dosya_yolu_argumandan(a)?;
        #[cfg(target_arch = "wasm32")]
        {
            let _ = (dosya, kontrol_modu);
            return Err(TurkError::RuntimeError(
                "ONNX içe aktarma WASM ortamında desteklenmiyor.".into(),
            ));
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            if kontrol_modu && !std::path::Path::new(&dosya).exists() {
                warn!("⚠ '{dosya}' bulunamadı — model boyut kontrolleri atlanacak");
                self.model = None;
                self.harici_model_bekleniyor = true;
                return Ok(Value::None);
            }
            let mut model = crate::onnx::import_onnx(&dosya)?;
            // ONNX optimizer/kayıp taşımaz; JSON yüklemesi gibi doğrudan tahmin
            // yapılabilsin diye varsayılan Adam + MSE ile derlenir.
            // Eğitimden önce derle(...) ile değiştirilebilir.
            if !model.is_compiled() {
                model.compile_boxed(Box::new(Adam::new(0.001, 0.9, 0.999, 1e-8)));
            }
            let katman = model.layers.len();
            self.model = Some(model);
            self.harici_model_bekleniyor = false;
            if kontrol_modu {
                return Ok(Value::None);
            }
            Ok(Value::Text(format!(
                "ONNX'ten yüklendi: {dosya} ({katman} katman). \
                 Tahmine hazır; farklı optimizer/kayıpla eğitmek için derle(...) çağırın."
            )))
        }
    }

    /// Model Zoo'dan model indirir
    #[cfg(not(target_arch = "wasm32"))]
    fn model_indir_komutu(&mut self, id: &str, hedef: Option<&str>) -> Result<Value> {
        let hedef_yol = hedef.map(std::path::Path::new);
        let yol = model_indir(id, hedef_yol)?;
        let mesaj = format!("Model indirildi: {}", yol.display());
        info!("{mesaj}");
        println!("{mesaj}");
        Ok(Value::Text(mesaj))
    }

    /// İndirilmiş Model Zoo betiğini çalıştırır (model dizinine geçerek)
    #[cfg(not(target_arch = "wasm32"))]
    fn model_calistir_komutu(&mut self, id: &str) -> Result<Value> {
        use std::fs;

        let yol = model_indir(id, None)?;
        let script = yol.join("model.turk");
        if !script.is_file() {
            return Err(TurkError::IOError(format!(
                "Betik bulunamadı: {}",
                script.display()
            )));
        }

        let onceki_cwd = std::env::current_dir().ok();
        std::env::set_current_dir(&yol)
            .map_err(|e| TurkError::IOError(format!("Model dizinine geçilemedi: {e}")))?;

        let icerik = fs::read_to_string(&script)
            .map_err(|e| TurkError::IOError(format!("'{}' okunamadı: {e}", script.display())))?;

        info!("Model Zoo çalıştırılıyor: {} ({})", id, script.display());
        let sonuc = crate::betik::calistir(self, &icerik, false, &mut |_| {}).map(|_| Value::None);

        if let Some(cwd) = onceki_cwd {
            let _ = std::env::set_current_dir(cwd);
        }

        sonuc
    }

    /// Veri yükleme — parser tarafından ayrıştırılmış içerik.
    fn veri_yukle_icerik(&mut self, a: &Argumanlar) -> Result<Value> {
        a.denetle("veri_yukle", VERI_YUKLE_ANAHTARLARI, 1)?;
        let dosya_yolu = veri_yolu(a).ok();
        if let Some(y) = &dosya_yolu {
            crate::veri::bicim_denetle(y)?;
        }
        let hedef_kolon = a
            .ad(&["hedef_kolon", "hedef", "label", "etiket"])
            .map(Arg::metin);
        let bolme = a
            .ad(&["bolme", "val_oran", "validation"])
            .map(|d| {
                d.sayi().ok_or_else(|| {
                    TurkError::SyntaxError(format!(
                        "bolme sayısal olmalı (örn. 0.2), gelen: '{}'",
                        d.metin()
                    ))
                })
            })
            .transpose()?;

        let dosya_yolu = dosya_yolu.ok_or_else(|| {
            TurkError::SyntaxError(
                "veri_yukle: kaynak dosya belirtilmedi. Örnek: veri_yukle(\"dosya.csv\")".into(),
            )
        })?;

        // WASM / tarayıcı: disk yok — sentetik anahtarlar bellekten yüklenir
        #[cfg(target_arch = "wasm32")]
        let veri = {
            let _ = &hedef_kolon;
            let anahtar = dosya_yolu.to_lowercase();
            let bolme_f = bolme.map(dtype::from_f64);
            if anahtar.contains("kume") || anahtar.contains("cluster") {
                info!("WASM sentetik veri yükleniyor: '{dosya_yolu}' → 2-küme (240 örnek)");
                CsvVeriAkisi::sentetik_kume(bolme_f)?
            } else if anahtar.contains("xor") || anahtar == "sentetik" || anahtar.ends_with(".csv")
            {
                info!("WASM sentetik veri yükleniyor: '{dosya_yolu}' → XOR");
                CsvVeriAkisi::sentetik_xor(bolme_f)?
            } else {
                return Err(TurkError::DataError(format!(
                    "WASM'da yalnızca sentetik veri desteklenir. Örnek: veri_yukle(\"xor\") \
                     veya veri_yukle(\"kume\") (istenen: '{dosya_yolu}')"
                )));
            }
        };

        // Yerleşik veri setleri: aynı adlı bir dosya yoksa bellekten üretilir
        #[cfg(not(target_arch = "wasm32"))]
        let yerlesik = match dosya_yolu.to_lowercase().as_str() {
            "xor" | "kume" if !std::path::Path::new(&dosya_yolu).exists() => {
                Some(dosya_yolu.to_lowercase())
            }
            _ => None,
        };

        #[cfg(not(target_arch = "wasm32"))]
        let veri = if let Some(ad) = yerlesik {
            info!("Yerleşik veri seti yükleniyor: '{ad}'");
            let bolme_f = bolme.map(dtype::from_f64);
            if ad == "kume" {
                CsvVeriAkisi::sentetik_kume(bolme_f)?
            } else {
                CsvVeriAkisi::sentetik_xor(bolme_f)?
            }
        } else if let Some(tx) = self.egitim_tx.clone() {
            let mut on_satir = move |n: usize| {
                let _ = tx.send(EgitimIlerleme::Indeksleme { satir: n });
            };
            CsvVeriAkisi::yeni_bolme_with_progress(
                &dosya_yolu,
                hedef_kolon.as_deref(),
                bolme.map(dtype::from_f64),
                Some(&mut on_satir),
            )?
        } else {
            CsvVeriAkisi::yeni_bolme(
                &dosya_yolu,
                hedef_kolon.as_deref(),
                bolme.map(dtype::from_f64),
            )?
        };

        if let Some(tx) = &self.egitim_tx {
            let _ = tx.send(EgitimIlerleme::Durum {
                mesaj: format!(
                    "CSV hazır: {} eğitim + {} doğrulama satırı ({} özellik)",
                    veri.egitim_satir_sayisi(),
                    veri.val_satir_sayisi(),
                    veri.ozellik_sayisi()
                ),
            });
        }

        info!(
            "Veri akışı hazır: '{}' — {} özellik, egitim={}, val={}{}",
            dosya_yolu,
            veri.ozellik_sayisi(),
            veri.egitim_satir_sayisi(),
            veri.val_satir_sayisi(),
            bolme.map(|b| format!(", bolme={b}")).unwrap_or_default()
        );

        if veri.ozellik_sayisi() == 784 {
            info!("MNIST boyutu algılandı: 784 özellik (28×28 piksel)");
        }

        let isim = dosya_yolu.clone();
        self.veri_setleri.insert(isim.clone(), veri);
        self.aktif_veri = Some(isim);

        Ok(Value::None)
    }

    fn kaydet_icerik(&mut self, a: &Argumanlar) -> Result<Value> {
        #[cfg(target_arch = "wasm32")]
        {
            let _ = a;
            return Err(TurkError::RuntimeError(
                "kaydet() WASM ortamında desteklenmiyor (disk yok).".into(),
            ));
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let model = self
                .model
                .as_ref()
                .ok_or_else(|| TurkError::RuntimeError("Kaydedilecek model bulunmuyor".into()))?;
            let dosya_yolu = dosya_yolu_argumandan(a)?;
            info!("Model kaydediliyor: {dosya_yolu}");
            model.save(&dosya_yolu)?;
            self.kaydet_yolu = Some(dosya_yolu);
            Ok(Value::None)
        }
    }

    fn yukle_icerik(&mut self, a: &Argumanlar) -> Result<Value> {
        #[cfg(target_arch = "wasm32")]
        {
            let _ = a;
            return Err(TurkError::RuntimeError(
                "yukle() WASM ortamında desteklenmiyor (disk yok).".into(),
            ));
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let dosya_yolu = dosya_yolu_argumandan(a)?;
            info!("Model yükleniyor: {dosya_yolu}");
            let mut model = Sequential::new();
            model.load(&dosya_yolu)?;
            self.model = Some(model);

            Ok(Value::None)
        }
    }

    fn ikili_kaydet_icerik(&mut self, a: &Argumanlar) -> Result<Value> {
        #[cfg(target_arch = "wasm32")]
        {
            let _ = a;
            return Err(TurkError::RuntimeError(
                "modeli_ikili_kaydet() WASM ortamında desteklenmiyor (disk yok).".into(),
            ));
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let model = self
                .model
                .as_ref()
                .ok_or_else(|| TurkError::RuntimeError("Kaydedilecek model bulunmuyor".into()))?;
            let dosya_yolu = dosya_yolu_argumandan(a)?;
            info!("Model ikili kaydediliyor: {dosya_yolu}");
            model.modeli_ikili_kaydet(&dosya_yolu)?;
            self.kaydet_yolu = Some(dosya_yolu);
            Ok(Value::None)
        }
    }

    fn ikili_yukle_icerik(&mut self, a: &Argumanlar) -> Result<Value> {
        #[cfg(target_arch = "wasm32")]
        {
            let _ = a;
            return Err(TurkError::RuntimeError(
                "modeli_ikili_yukle() WASM ortamında desteklenmiyor (disk yok).".into(),
            ));
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let dosya_yolu = dosya_yolu_argumandan(a)?;
            info!("Model ikili yükleniyor: {dosya_yolu}");
            let mut model = Sequential::new();
            model.modeli_ikili_yukle(&dosya_yolu)?;
            self.model = Some(model);
            Ok(Value::None)
        }
    }

    /// Katman ekle - Dense
    pub fn dense(
        &mut self,
        girdi_boyutu: usize,
        cikti_boyutu: usize,
        aktivasyon: &str,
    ) -> Result<()> {
        let model = self
            .model
            .as_mut()
            .ok_or_else(|| TurkError::RuntimeError("Önce model oluşturmalısınız".into()))?;

        let activation = Activation::from_str(aktivasyon)?;
        let kernel_init = Box::new(GlorotUniform::new());
        let bias_init = Box::new(Zeros::new());

        let dense = Dense::new(
            girdi_boyutu,
            cikti_boyutu,
            activation,
            kernel_init,
            bias_init,
            true, // use_bias
        )?;

        model.add(dense);
        Ok(())
    }
}

// ─── Yardımcı Fonksiyonlar ─────────────────────────────────────────────────

/// `dil_verisi_yukle`: örnek sayısı × uzunluk sınırı (f64 derlemede 512 MB girdi).
#[cfg(not(target_arch = "wasm32"))]
const DIL_VERISI_AZAMI_GIRDI: usize = 64_000_000;

// ─── Komut imzaları ─────────────────────────────────────────────────────────
// Çalışırken `Argumanlar::denetle` ve çalıştırmadan `turk denetle` aynı listeyi kullanır.

pub(crate) const METIN_VERI_YUKLE_ANAHTARLARI: &[&str] = &[
    "dosya",
    "kaynak",
    "metin",
    "metin_kolon",
    "text",
    "etiket",
    "hedef",
    "label",
    "sozluk",
    "sozluk_boyutu",
    "kelime",
    "uzunluk",
    "sekans",
    "bolme",
];
pub(crate) const DIL_VERISI_YUKLE_ANAHTARLARI: &[&str] = &[
    "dosya",
    "kaynak",
    "sozluk",
    "sozluk_boyutu",
    "kelime",
    "uzunluk",
    "sekans",
    "bolme",
];
pub(crate) const METIN_URET_ANAHTARLARI: &[&str] = &["baslangic", "uzunluk", "sicaklik"];
pub(crate) const VERI_YUKLE_ANAHTARLARI: &[&str] = &[
    "kaynak",
    "dosya",
    "source",
    "hedef_kolon",
    "hedef",
    "label",
    "etiket",
    "bolme",
    "val_oran",
    "validation",
];
pub(crate) const DERLE_ANAHTARLARI: &[&str] = &[
    "optimizer",
    "eniyileyici",
    "loss",
    "kayip",
    "ogrenme_orani",
    "lr",
    "learning_rate",
    "cihaz",
];
pub(crate) const EGIT_ANAHTARLARI: &[&str] = &[
    "epoch",
    "epochs",
    "batch_boyutu",
    "batch",
    "devam_et",
    "devam",
    "sabir",
    "patience",
    "min_delta",
    "esik",
    "gecmis",
    "kirp",
    "plan",
    "isinma",
    "adim_her",
    "adim_carpan",
    "min_oran",
    "plan_suresi",
];

/// Komutun kabul ettiği adlandırılmış argümanlar ve en çok konumsal argüman sayısı.
/// `None`: bu komutun argümanları çalıştırmadan denetlenmez.
pub(crate) fn komut_imzasi(ad: &str) -> Option<(&'static [&'static str], usize)> {
    Some(match ad {
        "veri_yukle" => (VERI_YUKLE_ANAHTARLARI, 1),
        "metin_veri_yukle" => (METIN_VERI_YUKLE_ANAHTARLARI, 1),
        "dil_verisi_yukle" => (DIL_VERISI_YUKLE_ANAHTARLARI, 1),
        "metin_uret" => (METIN_URET_ANAHTARLARI, 1),
        "derle" => (DERLE_ANAHTARLARI, 2),
        "egit" => (EGIT_ANAHTARLARI, 3),
        "model_indir" => (&[], 2),
        "model_calistir" => (&[], 1),
        _ if ARGUMANSIZ_KOMUTLAR.contains(&ad) => (&[], 0),
        _ => return None,
    })
}

/// Komutun en az kaç konumsal argüman istediği (ör. `model_indir("id")`).
pub(crate) fn komut_en_az(ad: &str) -> usize {
    usize::from(matches!(ad, "model_indir" | "model_calistir"))
}

/// Argüman almayan komutlar.
pub(crate) const ARGUMANSIZ_KOMUTLAR: &[&str] = &[
    "model_olustur",
    "model_bilgisi",
    "cihaz_bilgisi",
    "cihazlar",
    "model_zoo",
    "degerlendir",
    "dogruluk",
];

/// İçerikteki ilk `"..."` değerini döndürür.
/// `egit(..., sabir=n)` için varsayılan en küçük iyileşme.
const VARSAYILAN_MIN_DELTA: f64 = 1e-4;

/// `kaydet("...")` / `yukle("...")`: tek konumsal argüman dosya yoludur.
fn dosya_yolu_argumandan(a: &Argumanlar) -> Result<String> {
    let yol = match (a.konumsal.as_slice(), a.adlandirilmis.is_empty()) {
        ([d], true) => d.metin(),
        ([], true) => String::new(),
        _ => a.kaynak(),
    };
    let yol = yol.trim();
    if yol.is_empty() {
        return Err(TurkError::SyntaxError("Dosya yolu boş olamaz".into()));
    }
    Ok(yol.to_string())
}

/// `veri_yukle` / `metin_veri_yukle` kaynağı: `kaynak=` / `dosya=` ya da ilk konumsal argüman.
fn veri_yolu(a: &Argumanlar) -> Result<String> {
    a.al(&["kaynak", "dosya", "source"], 0)
        .map(Arg::metin)
        .ok_or_else(|| {
            TurkError::SyntaxError(
                "veri_yukle: kaynak dosya belirtilmedi. Örnek: veri_yukle(\"dosya.csv\")".into(),
            )
        })
}

/// `tahmin([[0, 1], [1, 0]])` ya da tek örnek `tahmin([0, 1])`.
fn tahmin_girdisi(a: &Argumanlar) -> Option<Vec<Vec<f64>>> {
    if !a.adlandirilmis.is_empty() || a.konumsal.len() != 1 {
        return None;
    }
    let sayilar = |l: &[Arg]| -> Option<Vec<f64>> {
        l.iter()
            .map(|d| match d {
                Arg::Sayi(n) => Some(*n),
                _ => None,
            })
            .collect()
    };
    match &a.konumsal[0] {
        Arg::Liste(l) if l.iter().all(|d| matches!(d, Arg::Liste(_))) => l
            .iter()
            .map(|d| match d {
                Arg::Liste(ic) => sayilar(ic),
                _ => None,
            })
            .collect(),
        Arg::Liste(l) => sayilar(l).map(|v| vec![v]),
        _ => None,
    }
}

/// `model_indir("id" [, "hedef"])`, `model_calistir("id")`.
fn zoo_argumanlari(ad: &str, a: &Argumanlar) -> Result<(String, Option<String>)> {
    a.denetle(ad, &[], if ad == "model_indir" { 2 } else { 1 })?;
    let id = a
        .konum(0)
        .map(Arg::metin)
        .filter(|m| !m.trim().is_empty())
        .ok_or_else(|| TurkError::SyntaxError(format!("{ad}: model id belirtilmedi")))?;
    Ok((id, a.konum(1).map(Arg::metin)))
}

/// Sayı argümanı; değilse `{ad} sayısal olmalı` hatası.
fn sayi_arg(d: &Arg, ad: &str) -> Result<f64> {
    d.sayi()
        .ok_or_else(|| TurkError::SyntaxError(format!("{ad} sayısal olmalı: '{}'", d.metin())))
}

fn tamsayi_arg(d: &Arg, ad: &str) -> Result<usize> {
    d.tamsayi()
        .ok_or_else(|| TurkError::SyntaxError(format!("{ad} tamsayı olmalı: '{}'", d.metin())))
}

// ─── DSL Parametre Yardımcıları ─────────────────────────────────────────────

struct DerleParametreleri {
    optimizer: String,
    loss: String,
    ogrenme_orani: Option<f64>,
    cihaz: Option<String>,
}

struct EgitParametreleri {
    epochs: usize,
    batch_size: usize,
    devam_et: bool,
    sabir: Option<usize>,
    min_delta: Option<f64>,
    /// `gecmis="yol.json"` — eğitim geçmişinin yazılacağı dosya.
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    gecmis: Option<String>,
    /// `kirp=1.0` — global L2 norm gradyan kırpma eşiği.
    kirp: Option<f64>,
    /// `plan="kosinus"|"adim"|"sabit"` ve ayarları; verilmezse model
    /// dosyasındaki (ya da önceki) plan korunur.
    plan: Option<crate::zamanlayici::OgrenmePlani>,
}

fn derle_parametreleri(a: &Argumanlar) -> Result<DerleParametreleri> {
    a.denetle("derle", DERLE_ANAHTARLARI, 2)?;

    let (optimizer, opt_argumanlar) = a
        .al(&["optimizer", "eniyileyici"], 0)
        .ok_or_else(|| {
            TurkError::SyntaxError("derle: optimizer belirtilmedi. Örnek: derle(adam)".into())
        })?
        .cagri();

    // `adam(0.01)` veya `adam(ogrenme_orani=0.01)` — satır içi öğrenme oranı
    if opt_argumanlar.konumsal.len() + opt_argumanlar.adlandirilmis.len() > 1 {
        return Err(TurkError::SyntaxError(format!(
            "{optimizer}(...): yalnızca öğrenme oranı verilebilir, ör. {optimizer}(0.01)"
        )));
    }
    let mut satir_ici_lr = None;
    for (anahtar, d) in &opt_argumanlar.adlandirilmis {
        if !matches!(anahtar.as_str(), "ogrenme_orani" | "lr" | "learning_rate") {
            return Err(TurkError::SyntaxError(format!(
                "{optimizer}(...): bilinmeyen parametre '{anahtar}' \
                 (geçerli adlar: ogrenme_orani, lr, learning_rate)"
            )));
        }
        satir_ici_lr = Some(sayi_arg(d, "ogrenme_orani")?);
    }
    if let Some(d) = opt_argumanlar.konumsal.first() {
        satir_ici_lr = Some(sayi_arg(d, "ogrenme_orani")?);
    }

    // Kayıp: `loss=` / `kayip=` anahtarı ya da ikinci konumsal argüman
    // (`derle(adam(0.01), ikili_capraz_entropi())`).
    let loss = a
        .al(&["loss", "kayip"], 1)
        .map(|d| d.cagri().0)
        .unwrap_or_else(|| "mse".to_string());

    let ogrenme_orani = a
        .ad(&["ogrenme_orani", "lr", "learning_rate"])
        .map(|d| sayi_arg(d, "ogrenme_orani"))
        .transpose()?
        .or(satir_ici_lr);

    let cihaz = a.ad(&["cihaz"]).map(Arg::metin);

    Ok(DerleParametreleri {
        optimizer,
        loss,
        ogrenme_orani,
        cihaz,
    })
}

fn optimizer_olustur(ad: &str, lr: Option<f64>) -> Result<Box<dyn crate::optimizer::Optimizer>> {
    if let Some(oran) = lr {
        if !oran.is_finite() || oran <= 0.0 {
            return Err(TurkError::ValueError(format!(
                "Öğrenme oranı pozitif bir sayı olmalı, gelen: {oran} (ör. adam(0.001))"
            )));
        }
    }
    let lr = dtype::from_f64(lr.unwrap_or(0.001));
    // f32 derlemesinde çok küçük/büyük f64 değerler 0 ya da sonsuza yuvarlanabilir
    if !lr.is_finite() || lr <= 0.0 {
        return Err(TurkError::ValueError(format!(
            "Öğrenme oranı bu sayı duyarlığında temsil edilemiyor: {lr}"
        )));
    }
    match ad.to_lowercase().as_str() {
        "sgd" => Ok(Box::new(SGD::new(lr, None, false))),
        "adam" => Ok(Box::new(Adam::new(lr, 0.9, 0.999, 1e-8))),
        "adamw" => Ok(Box::new(AdamW::new(lr, 0.9, 0.999, 1e-8, 0.01))),
        "rmsprop" => Ok(Box::new(RMSProp::new(lr, 0.9, 1e-8))),
        "nadam" => Ok(Box::new(crate::optimizer::Nadam::new(lr, 0.9, 0.999, 1e-8))),
        "adagrad" => Ok(Box::new(crate::optimizer::AdaGrad::new(lr, 1e-10))),
        _ => Err(TurkError::ValueError(format!(
            "Desteklenmeyen optimizasyon algoritması: {ad}"
        ))),
    }
}

/// `egit` için ortak ön koşullar — hem `turk check` hem çalıştırma aynı mesajı verir.
fn egitim_on_kosullari(model: &Sequential) -> Result<()> {
    if model.layers.is_empty() {
        return Err(TurkError::RuntimeError(
            "Modelde hiç katman yok. Önce katman_ekle(...) ile katman ekleyin.".into(),
        ));
    }
    if model.optimizer.is_none() {
        return Err(TurkError::RuntimeError(
            "Model derlenmemiş. Önce derle(adam) veya derle(sgd) kullanın.".into(),
        ));
    }
    Ok(())
}

/// Etiketlerin modele verilmeden önce nasıl dönüştürüleceği.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EtiketDonusumu {
    /// Etiket matrisi olduğu gibi kullanılır.
    Yok,
    /// Tek sütunlu sınıf kimlikleri `k` sınıflı one-hot matrise çevrilir.
    OneHot(usize),
    /// İkili çapraz entropi: etiketler 0 ile 1 arasında olmalı.
    Ikili,
    /// Seyrek çapraz entropi: etiketler 0..k−1 arası tamsayı sınıf kimliği olmalı.
    Seyrek(usize),
}

/// Veri etiketleri ile modelin çıkış boyutunu ve kayıp fonksiyonunu karşılaştırır.
///
/// * Etiket sütunu sayısı = çıkış boyutu → olduğu gibi.
/// * Tek etiket sütunu, çok çıkış → sınıf kimlikleri one-hot'a çevrilir
///   (seyrek çapraz entropi kimliği doğrudan kullandığı için çevrilmez).
/// * Diğer her durum → açıklayıcı `ShapeMismatch` hatası.
fn etiket_uyumu(
    etiket_sutun: usize,
    cikti: usize,
    kayip: &str,
    kaynak: &str,
) -> Result<EtiketDonusumu> {
    let seyrek = kayip == "sparse_categorical_crossentropy";
    if cikti == 0 {
        return Ok(EtiketDonusumu::Yok);
    }
    if seyrek {
        if etiket_sutun != 1 {
            return Err(TurkError::ShapeMismatch(format!(
                "seyrek_capraz_entropi tek sütunlu sınıf kimliği bekler, '{kaynak}' \
                 {etiket_sutun} etiket sütunu veriyor. capraz_entropi kullanın."
            )));
        }
        if cikti < 2 {
            return Err(TurkError::ShapeMismatch(
                "seyrek_capraz_entropi için son katman en az 2 çıkışlı olmalı \
                 (her sınıf için bir çıkış)."
                    .into(),
            ));
        }
        return Ok(EtiketDonusumu::Seyrek(cikti));
    }
    if etiket_sutun == cikti {
        if kayip == "binary_crossentropy" {
            return Ok(EtiketDonusumu::Ikili);
        }
        return Ok(EtiketDonusumu::Yok);
    }
    if etiket_sutun == 1 {
        return Ok(EtiketDonusumu::OneHot(cikti));
    }
    Err(TurkError::ShapeMismatch(format!(
        "Etiket–Model çıkış boyutu uyumsuzluğu!\n  \
         Etiket sütunu (sınıf) sayısı : {etiket_sutun}\n  \
         Modelin son katmanı          : {cikti} çıkış veriyor\n  \
         Kaynak                       : {kaynak}\n  \
         İpucu: son katmanı yogun(..., {etiket_sutun}, \"softmax\") yapın."
    )))
}

/// Tek sütunlu sınıf kimliklerini `k` sütunlu one-hot matrise çevirir.
fn etiketleri_donustur(
    y: ndarray::Array2<Float>,
    donusum: EtiketDonusumu,
) -> Result<ndarray::Array2<Float>> {
    let k = match donusum {
        EtiketDonusumu::Yok => return Ok(y),
        EtiketDonusumu::Ikili => {
            if let Some(&kotu) = y.iter().find(|v| !(0.0..=1.0).contains(*v)) {
                return Err(TurkError::DataError(format!(
                    "ikili_capraz_entropi 0 ile 1 arasında etiket bekler, {kotu} bulundu. \
                     Çok sınıflı veri için son katmanı sınıf sayısı kadar çıkışlı yapıp \
                     capraz_entropi kullanın."
                )));
            }
            return Ok(y);
        }
        EtiketDonusumu::Seyrek(k) => {
            sinif_kimliklerini_dogrula(&y, k)?;
            return Ok(y);
        }
        EtiketDonusumu::OneHot(k) => k,
    };
    sinif_kimliklerini_dogrula(&y, k)?;
    let mut cikis = ndarray::Array2::<Float>::zeros((y.nrows(), k));
    for (i, &deger) in y.column(0).iter().enumerate() {
        cikis[[i, deger.round() as usize]] = 1.0;
    }
    Ok(cikis)
}

/// Tek sütunlu etiketlerin 0..k−1 arası tamsayı olduğunu doğrular.
fn sinif_kimliklerini_dogrula(y: &ndarray::Array2<Float>, k: usize) -> Result<()> {
    for &deger in y.column(0).iter() {
        let sinif = deger.round();
        if !deger.is_finite() || (deger - sinif).abs() > 1e-6 || sinif < 0.0 || sinif as usize >= k
        {
            return Err(TurkError::DataError(format!(
                "Etiket {deger} geçerli bir sınıf kimliği değil: model {k} çıkışlı, \
                 etiketler 0..{} arası tamsayı olmalı. Daha fazla sınıf varsa son katmanın \
                 çıkış sayısını artırın; regresyon için son katmanı 1 çıkışlı yapın.",
                k - 1
            )));
        }
    }
    Ok(())
}

fn egit_parametreleri(a: &Argumanlar) -> Result<EgitParametreleri> {
    a.denetle("egit", EGIT_ANAHTARLARI, 3)?;

    let epochs = a
        .al(&["epoch", "epochs"], 0)
        .ok_or_else(|| TurkError::SyntaxError("egit: epoch belirtilmedi.".into()))?
        .tamsayi()
        .ok_or_else(|| TurkError::SyntaxError("Epoch sayısı tamsayı olmalıdır.".into()))?;

    let batch_size = a
        .al(&["batch_boyutu", "batch"], 1)
        .ok_or_else(|| TurkError::SyntaxError("egit: batch_boyutu belirtilmedi.".into()))?
        .tamsayi()
        .ok_or_else(|| TurkError::SyntaxError("Batch boyutu tamsayı olmalıdır.".into()))?;

    if epochs == 0 {
        return Err(TurkError::ValueError(
            "egit: epoch en az 1 olmalıdır.".into(),
        ));
    }
    if batch_size == 0 {
        return Err(TurkError::ValueError(
            "egit: batch_boyutu en az 1 olmalıdır.".into(),
        ));
    }

    let devam_et = match a.ad(&["devam_et", "devam"]) {
        Some(d) => d.mantiksal(),
        None => a
            .konum(2)
            .is_some_and(|d| d.mantiksal() || d.metin().eq_ignore_ascii_case("devam")),
    };

    let tamsayi = |adlar: &[&str]| -> Result<Option<usize>> {
        a.ad(adlar).map(|d| tamsayi_arg(d, adlar[0])).transpose()
    };
    let sayi = |adlar: &[&str]| -> Result<Option<f64>> {
        a.ad(adlar).map(|d| sayi_arg(d, adlar[0])).transpose()
    };
    let sabir = tamsayi(&["sabir", "patience"])?;
    let min_delta = sayi(&["min_delta", "esik"])?;
    let kirp = sayi(&["kirp"])?;
    if let Some(k) = kirp {
        if !(k.is_finite() && k > 0.0) {
            return Err(TurkError::ValueError(format!(
                "kirp pozitif bir sayı olmalı: {k}"
            )));
        }
    }
    let isinma = tamsayi(&["isinma"])?;
    let plan_adi = a.ad(&["plan"]).map(|p| p.metin().to_lowercase());
    let plan_ayari_var = isinma.is_some()
        || ["adim_her", "adim_carpan", "min_oran", "plan_suresi"]
            .iter()
            .any(|k| a.ad(&[k]).is_some());
    let plan = if plan_adi.is_some() || plan_ayari_var {
        use crate::zamanlayici::{Azalma, OgrenmePlani};
        let azalma = match plan_adi.as_deref().unwrap_or("sabit") {
            "sabit" => Azalma::Sabit,
            "adim" | "adım" | "step" => Azalma::Adim {
                her: tamsayi(&["adim_her"])?.unwrap_or(10),
                carpan: dtype::from_f64(sayi(&["adim_carpan"])?.unwrap_or(0.5)),
            },
            "kosinus" | "kosinüs" | "cosine" => Azalma::Kosinus {
                min_carpan: dtype::from_f64(sayi(&["min_oran"])?.unwrap_or(0.0)),
            },
            diger => {
                return Err(TurkError::SyntaxError(format!(
                    "Bilinmeyen öğrenme oranı planı: '{diger}'. Geçerli: sabit, adim, kosinus"
                )))
            }
        };
        let mut plan = OgrenmePlani::yeni(isinma.unwrap_or(0), azalma)?;
        plan.toplam = tamsayi(&["plan_suresi"])?;
        Some(plan)
    } else {
        None
    };

    Ok(EgitParametreleri {
        kirp,
        plan,
        epochs,
        batch_size,
        devam_et,
        sabir,
        min_delta,
        gecmis: a.ad(&["gecmis"]).map(Arg::metin).filter(|g| !g.is_empty()),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_model_olustur() {
        let mut dil = TurkDil::new();
        let result = dil.calistir("model_olustur()").unwrap();
        assert!(matches!(result, Value::None));
        assert!(dil.model.is_some());
    }

    #[test]
    fn test_katman_ekle() {
        let mut dil = TurkDil::new();
        dil.calistir("model_olustur()").unwrap();
        let result = dil.calistir("katman_ekle(yogun(10, 5, \"relu\"))").unwrap();
        assert!(matches!(result, Value::None));

        let model = dil.model.as_ref().unwrap();
        assert_eq!(model.layers.len(), 1);
    }

    #[test]
    fn test_csv_yukle_basit() {
        // Geçici CSV dosyası oluştur
        let gecici = tempfile::tempdir().unwrap();
        let dosya = gecici
            .path()
            .join("test_xor_dil.csv")
            .display()
            .to_string()
            .replace('\\', "/");
        let dosya = dosya.as_str();
        std::fs::write(dosya, "x1,x2,label\n0,0,0\n0,1,1\n1,0,1\n1,1,0\n").unwrap();

        let veri = CsvVeriAkisi::yeni(dosya, Some("label")).unwrap();
        assert_eq!(veri.ozellik_sayisi(), 2);
    }

    #[test]
    fn test_veri_yukle_komutu() {
        let gecici = tempfile::tempdir().unwrap();
        let dosya = gecici
            .path()
            .join("test_veri_yukle_komutu.csv")
            .display()
            .to_string()
            .replace('\\', "/");
        let dosya = dosya.as_str();
        std::fs::write(dosya, "x1,x2,y\n0,0,0\n1,1,0\n0,1,1\n1,0,1\n").unwrap();

        let mut dil = TurkDil::new();
        let sonuc = dil.calistir(&format!("veri_yukle(\"{dosya}\")"));
        assert!(sonuc.is_ok(), "veri_yukle komutu başarısız: {:?}", sonuc);
        assert!(dil.aktif_veri.is_some());
    }

    #[test]
    fn test_egit_komutu_gercek_veri() {
        let gecici = tempfile::tempdir().unwrap();
        let dosya = gecici
            .path()
            .join("test_egit_gercek.csv")
            .display()
            .to_string()
            .replace('\\', "/");
        let dosya = dosya.as_str();
        std::fs::write(dosya, "x1,x2,label\n0,0,0\n0,1,1\n1,0,1\n1,1,0\n").unwrap();

        let mut dil = TurkDil::new();
        dil.calistir("model_olustur()").unwrap();
        dil.calistir("katman_ekle(yogun(2, 4, \"sigmoid\"))")
            .unwrap();
        dil.calistir("katman_ekle(yogun(4, 1, \"sigmoid\"))")
            .unwrap();
        dil.calistir("derle(adam)").unwrap();
        dil.calistir(&format!("veri_yukle(\"{dosya}\")")).unwrap();
        let sonuc = dil.calistir("egit(5, 4)");
        assert!(sonuc.is_ok(), "Eğitim başarısız: {:?}", sonuc);
        if let Ok(Value::Number(kayip)) = sonuc {
            assert!(kayip >= 0.0, "Kayıp negatif: {kayip}");
        }
    }

    #[test]
    fn test_katman_boyut_kontrol() {
        let mut dil = TurkDil::new();
        dil.calistir("model_olustur()").unwrap();
        dil.calistir("katman_ekle(yogun(2, 4, \"relu\"))").unwrap();
        let sonuc = dil.kontrol_et("katman_ekle(yogun(8, 1, \"sigmoid\"))");
        assert!(sonuc.is_err());
    }

    #[test]
    fn test_egit_on_kontrol() {
        let gecici = tempfile::tempdir().unwrap();
        let dosya = gecici
            .path()
            .join("test_egit_on_kontrol.csv")
            .display()
            .to_string()
            .replace('\\', "/");
        let dosya = dosya.as_str();
        std::fs::write(dosya, "x1,x2,label\n0,0,0\n0,1,1\n1,0,1\n1,1,0\n").unwrap();

        let mut dil = TurkDil::new();
        dil.calistir("model_olustur()").unwrap();
        dil.calistir("katman_ekle(yogun(2, 4, \"sigmoid\"))")
            .unwrap();
        dil.calistir("katman_ekle(yogun(4, 1, \"sigmoid\"))")
            .unwrap();
        dil.calistir("derle(adam)").unwrap();
        dil.calistir(&format!("veri_yukle(\"{dosya}\")")).unwrap();
        assert!(dil.kontrol_et("egit(5, 4)").is_ok());
    }

    #[test]
    fn test_derle_loss_parametresi() {
        let mut dil = TurkDil::new();
        dil.calistir("model_olustur()").unwrap();
        dil.calistir("katman_ekle(yogun(2, 1, \"sigmoid\"))")
            .unwrap();
        dil.calistir("derle(adam, loss=mse)").unwrap();
        let model = dil.model.as_ref().unwrap();
        assert!(model.is_compiled());
        assert_eq!(model.loss_name(), "mse");
    }

    #[test]
    fn test_veri_yukle_bolme() {
        let gecici = tempfile::tempdir().unwrap();
        let dosya = gecici
            .path()
            .join("test_veri_bolme.csv")
            .display()
            .to_string()
            .replace('\\', "/");
        let dosya = dosya.as_str();
        std::fs::write(dosya, "x1,x2,y\n0,0,0\n0,1,1\n1,0,1\n1,1,0\n").unwrap();

        let mut dil = TurkDil::new();
        dil.calistir(&format!("veri_yukle(\"{dosya}\", bolme=0.25)"))
            .unwrap();
        assert!(dil.aktif_veri.is_some());

        let veri = CsvVeriAkisi::yeni_bolme(dosya, Some("y"), Some(0.25)).unwrap();
        assert_eq!(veri.egitim_satir_sayisi(), 3);
        assert_eq!(veri.val_satir_sayisi(), 1);
    }

    #[test]
    fn test_model_bilgisi_ozet() {
        let mut dil = TurkDil::new();
        dil.calistir("model_olustur()").unwrap();
        dil.calistir("katman_ekle(yogun(2, 4, \"relu\"))").unwrap();
        dil.calistir("derle(adam)").unwrap();
        let sonuc = dil.calistir("model_bilgisi()").unwrap();
        if let Value::Text(t) = sonuc {
            assert!(t.contains("TÜRK Model Özeti"));
            assert!(t.contains("Dense"));
            assert!(t.contains("Adam") || t.contains("adam"));
        } else {
            panic!("model_bilgisi Text döndürmeli");
        }
    }

    #[test]
    fn test_cnn_katman_zinciri_kontrol() {
        let mut dil = TurkDil::new();
        dil.calistir("model_olustur()").unwrap();
        dil.calistir("katman_ekle(conv2d(28, 28, 1, 8, 3, relu))")
            .unwrap();
        dil.calistir("katman_ekle(maxpool(26, 26, 8, 2))").unwrap();
        dil.calistir("katman_ekle(yogun(1352, 10, sigmoid))")
            .unwrap();
        dil.calistir("derle(adam)").unwrap();
        assert!(dil.kontrol_et("egit(1, 2)").is_err()); // veri yok — beklenen
    }

    #[test]
    fn test_mnist_784_boyut_esleme() {
        let gecici = tempfile::tempdir().unwrap();
        let dosya = gecici
            .path()
            .join("test_mnist_784.csv")
            .display()
            .to_string()
            .replace('\\', "/");
        let dosya = dosya.as_str();
        let mut header = String::new();
        for i in 0..784 {
            header.push_str(&format!("p{i},"));
        }
        header.push_str("label\n");
        let satir = format!("{},0\n", "0.5,".repeat(784).trim_end_matches(','));
        std::fs::write(dosya, format!("{header}{satir}")).unwrap();

        let mut dil = TurkDil::new();
        dil.calistir("model_olustur()").unwrap();
        dil.calistir("katman_ekle(yogun(784, 128, relu))").unwrap();
        dil.calistir("derle(adam)").unwrap();
        dil.calistir(&format!("veri_yukle(\"{dosya}\", bolme=0.0)"))
            .unwrap();
        assert!(dil.kontrol_et("egit(1, 64)").is_ok());
    }

    #[test]
    fn test_ust_duzey_bol_parantez_ve_tirnak() {
        assert_eq!(
            crate::arguman::ust_duzey_bol("adam(0.01, 0.9), mse, \"a,b\""),
            vec!["adam(0.01, 0.9)", " mse", " \"a,b\""]
        );
    }

    #[test]
    fn test_derle_satir_ici_ogrenme_orani() {
        let p = derle_parametreleri(&Argumanlar::metinden("adam(0.01), ikili_capraz_entropi()"))
            .unwrap();
        assert_eq!(p.optimizer, "adam");
        assert_eq!(p.loss, "ikili_capraz_entropi");
        assert_eq!(p.ogrenme_orani, Some(0.01));

        let p =
            derle_parametreleri(&Argumanlar::metinden("sgd(ogrenme_orani=0.1), loss=mae")).unwrap();
        assert_eq!(p.optimizer, "sgd");
        assert_eq!(p.loss, "mae");
        assert_eq!(p.ogrenme_orani, Some(0.1));

        // Açık anahtar satır içi değerden önceliklidir
        let p =
            derle_parametreleri(&Argumanlar::metinden("adam(0.5), ogrenme_orani=0.002")).unwrap();
        assert_eq!(p.ogrenme_orani, Some(0.002));

        // Eski biçim aynen çalışır
        let p = derle_parametreleri(&Argumanlar::metinden("adam, loss=mse, ogrenme_orani=0.05"))
            .unwrap();
        assert_eq!(p.optimizer, "adam");
        assert_eq!(p.loss, "mse");
        assert_eq!(p.ogrenme_orani, Some(0.05));
    }

    #[test]
    fn test_derle_gecersiz_ogrenme_orani() {
        assert!(derle_parametreleri(&Argumanlar::metinden("adam(hizli)")).is_err());
    }

    #[test]
    fn test_readme_xor_ornegi_calisir() {
        let mut dil = TurkDil::new();
        dil.calistir("model_olustur()").unwrap();
        dil.calistir("katman_ekle(yogun(2, 8, \"relu\"))").unwrap();
        dil.calistir("katman_ekle(yogun(8, 1, \"sigmoid\"))")
            .unwrap();
        dil.calistir("derle(adam(0.01), ikili_capraz_entropi())")
            .unwrap();
        dil.calistir("veri_yukle(\"xor\")").unwrap();
        // Paralel testler aynı `model_en_iyi.json`'a yazmasın
        let dizin = tempfile::tempdir().unwrap();
        let yol = dizin.path().join("xor.json");
        dil.calistir(&format!(
            "kaydet(\"{}\")",
            yol.display().to_string().replace('\\', "/")
        ))
        .unwrap();
        dil.calistir("egit(5, 4)").unwrap();
        assert!(dil.calistir("tahmin([[0.0, 0.0], [1.0, 1.0]])").is_ok());
    }

    #[test]
    fn egit_kirpma_ve_ogrenme_plani() {
        let mut dil = TurkDil::new();
        dil.calistir("model_olustur()").unwrap();
        dil.calistir("katman_ekle(yogun(2, 4, \"tanh\"))").unwrap();
        dil.calistir("katman_ekle(yogun(4, 1, \"sigmoid\"))")
            .unwrap();
        dil.calistir("derle(adam(0.02), ikili_capraz_entropi())")
            .unwrap();
        dil.calistir("veri_yukle(\"xor\")").unwrap();
        dil.calistir("egit(4, 4, kirp=0.5, plan=\"kosinus\", isinma=1, min_oran=0.1)")
            .unwrap();
        let m = dil.model.as_ref().unwrap();
        assert_eq!(m.gradyan_kirpma, Some(0.5));
        let plan = m.egitim.plan.unwrap();
        assert_eq!((plan.isinma, plan.toplam), (1, Some(4)));
        assert_eq!(m.egitim.tamamlanan_epoch, 4);
        let oo = m.optimizer.as_ref().unwrap().learning_rate();
        assert!((oo - 0.02 * plan.carpan(3)).abs() < 1e-9, "{oo}");

        for hatali in [
            "egit(1, 4, kirp=0)",
            "egit(1, 4, plan=\"ucgen\")",
            "egit(1, 4, plan=\"adim\", adim_her=0)",
        ] {
            assert!(dil.calistir(hatali).is_err(), "{hatali}");
        }
    }

    #[test]
    fn test_metin_veri_yukle_ve_tahmin_metin() {
        let dizin = tempfile::tempdir().unwrap();
        let csv = dizin.path().join("yorum.csv");
        let mut icerik = String::from("metin,etiket\n");
        for i in 0..20 {
            icerik.push_str(&format!("\"Ürün {i} çok güzeldi, beğendim\",olumlu\n"));
            icerik.push_str(&format!("\"Ürün {i} çok kötüydü, beğenmedim\",olumsuz\n"));
        }
        std::fs::write(&csv, icerik).unwrap();
        let yol = |p: &std::path::Path| p.display().to_string().replace('\\', "/");

        let mut dil = TurkDil::new();
        let ozet = dil
            .calistir(&format!(
                "metin_veri_yukle(\"{}\", sozluk=60, uzunluk=8)",
                yol(&csv)
            ))
            .unwrap();
        assert!(matches!(ozet, Value::Text(ref t) if t.contains("olumlu / olumsuz")));
        let isleyici = dil.metin_isleyici.clone().unwrap();
        assert!(isleyici.tokenizer.sozluk_boyutu() <= 60);

        dil.calistir("model_olustur()").unwrap();
        // Sözlükten küçük gömme katmanı: statik kontrol yakalamalı
        dil.calistir("katman_ekle(gommeli(kelime=5, boyut=4, sekans=8))")
            .unwrap();
        dil.calistir("katman_ekle(gru(giris=4, gizli=4, sekans=8))")
            .unwrap();
        dil.calistir("katman_ekle(yogun(4, 1, \"sigmoid\"))")
            .unwrap();
        dil.calistir("derle(adam(0.02), ikili_capraz_entropi)")
            .unwrap();
        assert!(dil.kontrol_et("egit(1, 8)").is_err());

        dil.calistir("model_olustur()").unwrap();
        dil.calistir("katman_ekle(gommeli(kelime=60, boyut=4, sekans=8))")
            .unwrap();
        dil.calistir("katman_ekle(gru(giris=4, gizli=4, sekans=8))")
            .unwrap();
        dil.calistir("katman_ekle(yogun(4, 1, \"sigmoid\"))")
            .unwrap();
        dil.calistir("derle(adam(0.02), ikili_capraz_entropi)")
            .unwrap();
        dil.calistir(&format!(
            "kaydet(\"{}\")",
            yol(&dizin.path().join("m.json"))
        ))
        .unwrap();
        // turk check: çalışırken olduğu gibi metin döner
        assert!(matches!(
            dil.komut_isle("tahmin_metin(\"iyi\")", 1, true).unwrap(),
            Value::Text(_)
        ));
        dil.calistir("egit(40, 8)").unwrap();
        let Value::Text(t) = dil
            .calistir("tahmin_metin(\"Ürün 99 çok güzeldi\", \"Ürün 98 çok kötüydü\")")
            .unwrap()
        else {
            panic!("metin sonucu bekleniyordu")
        };
        let satirlar: Vec<&str> = t.lines().collect();
        assert!(satirlar[0].contains("→ olumlu"), "{t}");
        assert!(satirlar[1].contains("→ olumsuz"), "{t}");

        // Sözlük kaydet / yükle
        let sozluk = yol(&dizin.path().join("sozluk.json"));
        dil.calistir(&format!("sozluk_kaydet(\"{sozluk}\")"))
            .unwrap();
        let mut dil2 = TurkDil::new();
        dil2.calistir(&format!("sozluk_yukle(\"{sozluk}\")"))
            .unwrap();
        let geri = dil2.metin_isleyici.unwrap();
        assert_eq!(geri.siniflar, isleyici.siniflar);
        assert_eq!(
            geri.tokenizer.kodla("güzeldi"),
            isleyici.tokenizer.kodla("güzeldi")
        );
    }

    #[test]
    fn dil_verisi_yukle_ve_metin_uret() {
        let _kilit = crate::rastgele::TEST_KILIDI
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let dizin = tempfile::tempdir().unwrap();
        let yol = |ad: &str| {
            let yol = dizin.path().join(ad);
            yol.display().to_string().replace('\\', "/")
        };
        std::fs::write(
            yol("adlar.txt"),
            "Elma\nArmut\n\nKiraz\nÜzüm\n  \nIhlamur\n",
        )
        .unwrap();
        let metin = |v: Value| match v {
            Value::Text(t) => t,
            diger => panic!("metin bekleniyordu: {diger:?}"),
        };
        let kur = |dil: &mut TurkDil, cikis: usize, son: &str| {
            for k in [
                "model_olustur()".to_string(),
                "katman_ekle(gommeli(kelime=40, boyut=8, sekans=4))".into(),
                format!("katman_ekle(yogun(32, {cikis}, \"{son}\"))"),
                "derle(adam(0.05), seyrek_capraz_entropi)".into(),
            ] {
                dil.calistir(&k).unwrap();
            }
        };

        let mut dil = TurkDil::new();
        dil.calistir("tohum(7)").unwrap();
        // Bağlam 4 birim, adların çoğu daha uzun: pencere kaymak zorunda
        let veri = format!(
            "dil_verisi_yukle(\"{}\", sozluk=3, uzunluk=4)",
            yol("adlar.txt")
        );
        let ozet = metin(dil.calistir(&veri).unwrap());
        // 5 ad: 25 harf ve 5 "bitti"
        assert!(
            ozet.contains("5 satır") && ozet.contains("30 örnek"),
            "{ozet}"
        );

        // Çıkış sözlükten küçükse ya da olasılık değilse `turk check` de yakalar
        for (cikis, son) in [(5, "softmax"), (40, "relu")] {
            kur(&mut dil, cikis, son);
            for kontrol in [true, false] {
                let e = dil.komut_isle("metin_uret()", 1, kontrol).unwrap_err();
                assert!(e.to_string().contains("softmax"), "{e}");
            }
        }

        kur(&mut dil, 40, "softmax");
        dil.calistir(&format!("kaydet(\"{}\")", yol("m.json")))
            .unwrap();
        assert!(matches!(
            dil.komut_isle("metin_uret(\"ar\")", 1, true).unwrap(),
            Value::Text(t) if t.is_empty()
        ));
        dil.calistir("egit(60, 8)").unwrap();

        // Sıcaklık 0: ezberlenen adın devamı; büyük harf Türkçe kuralla küçülür
        let uret = |dil: &mut TurkDil, k: &str| metin(dil.calistir(k).unwrap());
        assert_eq!(uret(&mut dil, "metin_uret(\"ar\", sicaklik=0)"), "armut");
        assert_eq!(uret(&mut dil, "metin_uret(\"IH\", sicaklik=0)"), "ıhlamur");
        assert_eq!(
            uret(&mut dil, "metin_uret(\"ki\", sicaklik=0, uzunluk=2)"),
            "kira"
        );
        // Baştan üretim öğrenilen adları verir ve aynı tohumla yinelenir
        let on_ad = |dil: &mut TurkDil| -> Vec<String> {
            dil.calistir("tohum(3)").unwrap();
            (0..10)
                .map(|_| uret(dil, "metin_uret(sicaklik=0.5)"))
                .collect()
        };
        let ilk = on_ad(&mut dil);
        assert_eq!(ilk, on_ad(&mut dil));
        assert!(ilk.iter().any(|a| a != &ilk[0]), "hep aynı ad: {ilk:?}");
        for ad in &ilk {
            assert!(
                ["elma", "armut", "kiraz", "üzüm", "ıhlamur"].contains(&ad.as_str()),
                "{ilk:?}"
            );
        }

        // Model ve sözlük kaydedilip yüklenince aynı metinler
        for (komut, dosya) in [("kaydet", "m2.json"), ("sozluk_kaydet", "s.json")] {
            dil.calistir(&format!("{komut}(\"{}\")", yol(dosya)))
                .unwrap();
        }
        let mut dil2 = TurkDil::new();
        for (komut, dosya) in [("yukle", "m2.json"), ("sozluk_yukle", "s.json")] {
            dil2.calistir(&format!("{komut}(\"{}\")", yol(dosya)))
                .unwrap();
        }
        assert_eq!(on_ad(&mut dil2), ilk);

        for (komut, beklenen) in [
            ("metin_uret(\"q\")", "hiç geçmeyen"),
            ("metin_uret(sicaklik=-1)", "sicaklik"),
            ("metin_uret(uzunluk=1.5)", "uzunluk"),
            ("metin_uret(5)", "tırnaklı metin"),
            ("tahmin_metin(\"ar\")", "metin_uret"),
            ("dil_verisi_yukle(\"x.txt\", bolme=1.5)", "bolme"),
            ("dil_verisi_yukle(\"x.txt\", uzunluk=0)", "uzunluk"),
        ] {
            let e = dil.calistir(komut).unwrap_err().to_string();
            assert!(e.contains(beklenen), "{komut}: {e}");
        }
        crate::rastgele::tohum_ayarla(None);
    }

    #[test]
    fn dil_verisi_dogrulamasi_satir_satir_ayrilir() {
        let dizin = tempfile::tempdir().unwrap();
        let dosya = dizin.path().join("adlar.txt");
        // Her satırın harfi başka: örneğin hangi satırdan geldiği son harfinden bellidir
        let satirlar: Vec<String> = "abcçdefgğh"
            .chars()
            .map(|h| h.to_string().repeat(5))
            .collect();
        std::fs::write(&dosya, satirlar.join("\n")).unwrap();
        let mut dil = TurkDil::new();
        dil.calistir(&format!(
            "dil_verisi_yukle(\"{}\", sozluk=3, uzunluk=8, bolme=0.3)",
            dosya.display().to_string().replace('\\', "/")
        ))
        .unwrap();
        let isleyici = dil.metin_isleyici.clone().unwrap();
        let (_, veri) = dil.etkin_veri().unwrap();
        let harfler = |x: &ndarray::Array2<Float>| -> std::collections::BTreeSet<String> {
            x.column(7)
                .iter()
                .filter(|&&k| k > 0.0)
                .map(|&k| isleyici.tokenizer.coz(&[k as usize]))
                .collect()
        };
        let (x_egitim, _) = veri.egitim_matrisleri().unwrap();
        let (x_dogrulama, y_dogrulama) = veri.val_veri().unwrap();
        assert_eq!((x_egitim.nrows(), x_dogrulama.nrows()), (7 * 6, 3 * 6));
        assert_eq!(y_dogrulama.iter().filter(|&&y| y == 0.0).count(), 3);
        let (e, d) = (harfler(&x_egitim), harfler(x_dogrulama));
        assert_eq!((e.len(), d.len()), (7, 3));
        assert!(e.is_disjoint(&d), "{e:?} {d:?}");
    }

    #[test]
    fn test_kontrol_modunda_egit_sifir_dondurur() {
        let mut dil = TurkDil::new();
        for k in [
            "veri_yukle(\"xor\")",
            "model_olustur()",
            "katman_ekle(yogun(2, 1, \"sigmoid\"))",
            "derle(adam)",
        ] {
            dil.komut_calistir(k, 1, true).unwrap();
        }
        assert!(matches!(
            dil.komut_calistir("egit(5, 4)", 1, true).unwrap(),
            Value::Number(n) if n == 0.0
        ));
    }

    #[test]
    fn test_kontrol_harici_veri_uyari_verir() {
        let mut dil = TurkDil::new();
        dil.kontrol_et("model_olustur()").unwrap();
        dil.kontrol_et("katman_ekle(yogun(784, 10, \"sigmoid\"))")
            .unwrap();
        dil.kontrol_et("derle(adam)").unwrap();
        dil.kontrol_et("veri_yukle(\"olmayan_dosya_123.csv\")")
            .unwrap();
        assert!(dil.kontrol_et("egit(1, 32)").is_ok());
    }

    #[test]
    fn desteklenmeyen_veri_bicimi_acik_hata_verir() {
        for yol in [
            "veri.npz",
            "dizi.NPY",
            "train-images-idx3-ubyte",
            "veri.csv.gz",
            "tablo.xlsx",
        ] {
            let komut = format!("veri_yukle(\"{yol}\")");
            // Çalıştırırken de, `turk check` ile denetlerken de (dosya olmasa bile)
            let hata = TurkDil::new().calistir(&komut).unwrap_err().to_string();
            assert!(
                hata.contains("desteklenmeyen bir veri biçimi"),
                "{yol}: {hata}"
            );
            let hata = TurkDil::new().kontrol_et(&komut).unwrap_err().to_string();
            assert!(
                hata.contains("desteklenmeyen bir veri biçimi"),
                "{yol}: {hata}"
            );
        }
        assert!(crate::veri::bicim_denetle("veri.csv").is_ok());
        assert!(crate::veri::bicim_denetle("xor").is_ok());
    }

    #[test]
    fn test_kontrol_eksik_dosya_onceki_veriyi_kullanmaz() {
        let mut dil = TurkDil::new();
        dil.kontrol_et("veri_yukle(\"xor\")").unwrap();
        dil.kontrol_et("veri_yukle(\"olmayan_mnist_123.csv\")")
            .unwrap();
        dil.kontrol_et("model_olustur()").unwrap();
        dil.kontrol_et("katman_ekle(yogun(784, 10, \"sigmoid\"))")
            .unwrap();
        dil.kontrol_et("derle(adam)").unwrap();
        // xor'un 2 özelliğiyle değil, bekleyen CSV ile denetlenmeli (atlanmalı)
        assert!(dil.kontrol_et("egit(1, 32)").is_ok());
    }

    #[test]
    fn test_kontrol_veri_yoksa_egit_hata() {
        let mut dil = TurkDil::new();
        dil.kontrol_et("model_olustur()").unwrap();
        dil.kontrol_et("katman_ekle(yogun(2, 1, \"sigmoid\"))")
            .unwrap();
        dil.kontrol_et("derle(adam)").unwrap();
        assert!(dil.kontrol_et("egit(1, 4)").is_err());
    }

    #[test]
    fn etiket_uyumu_kurallari() {
        use EtiketDonusumu::*;
        assert_eq!(etiket_uyumu(1, 1, "mse", "x").unwrap(), Yok);
        assert_eq!(
            etiket_uyumu(1, 1, "binary_crossentropy", "x").unwrap(),
            Ikili
        );
        assert_eq!(etiket_uyumu(1, 10, "mse", "x").unwrap(), OneHot(10));
        assert_eq!(
            etiket_uyumu(3, 3, "categorical_crossentropy", "x").unwrap(),
            Yok
        );
        assert_eq!(
            etiket_uyumu(1, 4, "sparse_categorical_crossentropy", "x").unwrap(),
            Seyrek(4)
        );
        // çok sütunlu etiket, tek çıkış → panik yerine açıklayıcı hata
        assert!(matches!(
            etiket_uyumu(3, 1, "binary_crossentropy", "x"),
            Err(TurkError::ShapeMismatch(_))
        ));
        assert!(etiket_uyumu(1, 1, "sparse_categorical_crossentropy", "x").is_err());
    }

    #[test]
    fn etiketler_one_hot_cevrilir() {
        let y = ndarray::array![[0.0], [2.0], [1.0]];
        let h = etiketleri_donustur(y, EtiketDonusumu::OneHot(3)).unwrap();
        assert_eq!(
            h,
            ndarray::array![[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]
        );
        assert!(etiketleri_donustur(ndarray::array![[3.0]], EtiketDonusumu::OneHot(3)).is_err());
        assert!(etiketleri_donustur(ndarray::array![[0.5]], EtiketDonusumu::OneHot(3)).is_err());
        assert!(etiketleri_donustur(ndarray::array![[2.0]], EtiketDonusumu::Ikili).is_err());
        // seyrek: etiket çıkış sayısını aşarsa panik yerine hata
        assert!(etiketleri_donustur(ndarray::array![[1.0]], EtiketDonusumu::Seyrek(2)).is_ok());
        assert!(etiketleri_donustur(ndarray::array![[5.0]], EtiketDonusumu::Seyrek(2)).is_err());
    }

    #[test]
    fn egit_sifir_epoch_ve_batch_reddedilir() {
        assert!(matches!(
            egit_parametreleri(&Argumanlar::metinden("0, 4")),
            Err(TurkError::ValueError(_))
        ));
        assert!(matches!(
            egit_parametreleri(&Argumanlar::metinden("5, 0")),
            Err(TurkError::ValueError(_))
        ));
        let p = egit_parametreleri(&Argumanlar::metinden("5, 4, gecmis=\"g.json\"")).unwrap();
        assert_eq!(p.gecmis.as_deref(), Some("g.json"));
    }

    #[test]
    fn cok_cikisli_model_sinif_kimligiyle_egitilir() {
        let mut dil = TurkDil::new();
        dil.calistir("veri_yukle(\"kume\")").unwrap();
        dil.calistir("model_olustur()").unwrap();
        dil.calistir("katman_ekle(yogun(2, 2, \"softmax\"))")
            .unwrap();
        dil.calistir("derle(adam(0.05), capraz_entropi())").unwrap();
        dil.kontrol_et("egit(2, 16)").unwrap();
        dil.calistir("egit(2, 16)").unwrap();
    }

    #[test]
    fn kontrol_yukle_dosya_yoksa_tahmini_atlar() {
        let mut dil = TurkDil::new();
        dil.kontrol_et("yukle(\"olmayan_model_dosyasi.json\")")
            .unwrap();
        dil.kontrol_et("tahmin([[0.0, 1.0]])").unwrap();
        let hata = dil
            .calistir("yukle(\"olmayan_model_dosyasi.json\")")
            .unwrap_err();
        assert!(
            hata.to_string().contains("olmayan_model_dosyasi.json"),
            "{hata}"
        );
    }

    #[test]
    fn kontrol_yukle_dosya_varsa_boyut_denetler() {
        let dizin = tempfile::tempdir().unwrap();
        let yol = dizin
            .path()
            .join("m.json")
            .display()
            .to_string()
            .replace('\\', "/");
        let mut dil = TurkDil::new();
        dil.calistir("model_olustur()").unwrap();
        dil.calistir("katman_ekle(yogun(2, 1, \"sigmoid\"))")
            .unwrap();
        dil.calistir("derle(adam(0.01), mse)").unwrap();
        dil.calistir(&format!("kaydet(\"{yol}\")")).unwrap();

        let mut k = TurkDil::new();
        k.kontrol_et(&format!("yukle(\"{yol}\")")).unwrap();
        k.kontrol_et("tahmin([[0.0, 1.0]])").unwrap();
        assert!(k.kontrol_et("tahmin([[0.0, 1.0, 2.0]])").is_err());
    }

    #[test]
    fn cok_buyuk_katman_hata_verir() {
        let mut dil = TurkDil::new();
        dil.calistir("model_olustur()").unwrap();
        let hata = dil
            .calistir("katman_ekle(yogun(100000, 100000, \"relu\"))")
            .unwrap_err()
            .to_string();
        assert!(hata.contains("çok büyük"), "{hata}");
    }

    #[test]
    fn bilinmeyen_komut_parametresi_hata_verir() {
        let mut dil = TurkDil::new();
        for k in [
            "veri_yukle(\"xor\")",
            "model_olustur()",
            "katman_ekle(yogun(2, 1, \"sigmoid\"))",
            "derle(adam, mse)",
        ] {
            dil.calistir(k).unwrap();
        }
        for (komut, beklenen) in [
            ("veri_yukle(\"xor\", bolmee=0.2)", "bolmee"),
            ("derle(adam, mse, ogrenmee_orani=0.1)", "ogrenmee_orani"),
            ("derle(adam(foo=1), mse)", "foo"),
            ("derle(adam(0.1, 0.2), mse)", "yalnızca öğrenme oranı"),
            ("egit(10, 4, sabirr=3)", "sabirr"),
            ("egit(1, 2, 3, 4, 5)", "konumsal"),
        ] {
            let hata = dil.calistir(komut).unwrap_err().to_string();
            assert!(hata.contains(beklenen), "{komut}: {hata}");
        }
        assert!(
            egit_parametreleri(&Argumanlar::metinden("10, 4, sabir=3, min_delta=0.001")).is_ok()
        );
        assert!(
            derle_parametreleri(&Argumanlar::metinden("adam(lr=0.01), kayip=mse, cihaz=cpu"))
                .is_ok()
        );
    }

    #[test]
    fn bilinmeyen_katman_parametresi_hata_verir() {
        let mut dil = TurkDil::new();
        dil.calistir("model_olustur()").unwrap();
        for (komut, beklenen) in [
            ("katman_ekle(yogun(4, 2, \"relu\", filtre=3))", "filtre"),
            (
                "katman_ekle(lstm(giris=4, gizli=4, sekans=2, birimm=3))",
                "birimm",
            ),
            ("katman_ekle(yogun(4, 2, \"relu\", 5))", "konumsal"),
            ("katman_ekle(conv2d(4, 6, 1, 2, 7))", "büyük olamaz"),
        ] {
            let hata = dil.calistir(komut).unwrap_err().to_string();
            assert!(hata.contains(beklenen), "{komut}: {hata}");
        }
        // conv1d de rnn/dikkat gibi sekans= kabul eder
        dil.calistir("katman_ekle(conv1d(giris=3, cikis=2, cekirdek=3, sekans=8))")
            .unwrap();
    }

    #[test]
    fn gomme_sozluk_disi_kimlik_hata_verir() {
        let mut dil = TurkDil::new();
        for k in [
            "model_olustur()",
            "katman_ekle(gommeli(kelime=10, boyut=2, sekans=2))",
            "derle(adam)",
        ] {
            dil.calistir(k).unwrap();
        }
        assert!(dil.calistir("tahmin([[1, 9]])").is_ok());
        for kotu in [
            "tahmin([[1, 10]])",
            "tahmin([[-1, 2]])",
            "tahmin([[1.5, 2]])",
        ] {
            assert!(dil.calistir(kotu).is_err(), "{kotu}");
        }
    }

    #[test]
    fn tohum_ayni_sonucu_verir() {
        let _kilit = crate::rastgele::TEST_KILIDI
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let calistir = || {
            let mut dil = TurkDil::new();
            for k in [
                "tohum(5)",
                "model_olustur()",
                "katman_ekle(yogun(2, 4, \"relu\"))",
                "katman_ekle(dropout(0.2))",
                "katman_ekle(yogun(4, 1, \"sigmoid\"))",
                "derle(adam(0.05), ikili_capraz_entropi())",
                "veri_yukle(\"xor\")",
                "egit(5, 2)",
            ] {
                dil.calistir(k).unwrap();
            }
            match dil.calistir("tahmin([[0.0, 1.0]])").unwrap() {
                Value::Text(t) => t,
                diger => panic!("metin bekleniyordu: {diger:?}"),
            }
        };
        let a = calistir();
        let b = calistir();
        crate::rastgele::tohum_ayarla(None);
        assert_eq!(a, b);
        assert!(TurkDil::new().calistir("tohum(-1)").is_err());
    }

    #[test]
    fn onnx_ice_aktar_komutu_modeli_geri_yukler() {
        let dizin = tempfile::tempdir().unwrap();
        let yol = dizin.path().join("m.onnx.json");
        let yol = yol.to_string_lossy();
        let mut dil = TurkDil::new();
        for k in [
            "model_olustur()",
            "katman_ekle(yogun(2, 3, \"tanh\"))",
            "katman_ekle(yogun(3, 1, \"sigmoid\"))",
            "derle(adam)",
        ] {
            dil.calistir(k).unwrap();
        }
        let once = dil.calistir("tahmin([[0.5, -0.5]])").unwrap();
        dil.calistir(&format!("onnx_disa_aktar(\"{yol}\")"))
            .unwrap();

        let mut yeni = TurkDil::new();
        yeni.calistir(&format!("onnx_ice_aktar(\"{yol}\")"))
            .unwrap();
        // derle(...) gerekmeden tahmin yapılabilir
        let sonra = yeni.calistir("tahmin([[0.5, -0.5]])").unwrap();
        assert_eq!(format!("{once:?}"), format!("{sonra:?}"));
    }

    #[test]
    fn egit_on_kosullari_iki_modda_ayni() {
        for kontrol in [true, false] {
            let mut dil = TurkDil::new();
            dil.calistir("veri_yukle(\"xor\")").unwrap();
            dil.calistir("model_olustur()").unwrap();
            dil.calistir("derle(adam(0.01), mse)").unwrap();
            let hata = if kontrol {
                dil.kontrol_et("egit(2, 4)").unwrap_err()
            } else {
                dil.calistir("egit(2, 4)").unwrap_err()
            };
            assert!(hata.to_string().contains("hiç katman yok"), "{hata}");

            let mut dil = TurkDil::new();
            dil.calistir("veri_yukle(\"xor\")").unwrap();
            dil.calistir("model_olustur()").unwrap();
            dil.calistir("katman_ekle(yogun(2, 1, \"sigmoid\"))")
                .unwrap();
            let hata = if kontrol {
                dil.kontrol_et("egit(2, 4)").unwrap_err()
            } else {
                dil.calistir("egit(2, 4)").unwrap_err()
            };
            assert!(hata.to_string().contains("derlenmemiş"), "{hata}");
        }
    }

    #[test]
    fn gecersiz_ogrenme_orani_reddedilir() {
        let mut dil = TurkDil::new();
        dil.calistir("model_olustur()").unwrap();
        dil.calistir("katman_ekle(yogun(2, 1, \"sigmoid\"))")
            .unwrap();
        assert!(dil.calistir("derle(adam(-1), mse)").is_err());
        assert!(dil.calistir("derle(sgd(0), mse)").is_err());
        assert!(dil.calistir("katman_ekle(yogun(1, 0, \"relu\"))").is_err());
    }

    #[test]
    fn iraksayan_egitim_durur() {
        let mut dil = TurkDil::new();
        dil.calistir("veri_yukle(\"kume\")").unwrap();
        dil.calistir("model_olustur()").unwrap();
        dil.calistir("katman_ekle(yogun(2, 8, \"relu\"))").unwrap();
        dil.calistir("katman_ekle(yogun(8, 1, \"linear\"))")
            .unwrap();
        dil.calistir("derle(sgd(10), mse)").unwrap();
        let hata = dil.calistir("egit(20, 4)").unwrap_err();
        assert!(hata.to_string().contains("ıraksadı"), "{hata}");
    }

    #[test]
    fn seyrek_etiket_siniri_panik_vermez() {
        let dizin = tempfile::tempdir().unwrap();
        let yol = dizin.path().join("c.csv");
        std::fs::write(&yol, "a,b,hedef\n0,1,0\n1,0,5\n1,1,1\n0,0,0\n").unwrap();
        let yol = yol.display().to_string().replace('\\', "/");
        let mut dil = TurkDil::new();
        dil.calistir(&format!("veri_yukle(\"{yol}\")")).unwrap();
        dil.calistir("model_olustur()").unwrap();
        dil.calistir("katman_ekle(yogun(2, 2, \"softmax\"))")
            .unwrap();
        dil.calistir("derle(adam(0.01), seyrek_capraz_entropi)")
            .unwrap();
        let hata = dil.calistir("egit(1, 4)").unwrap_err();
        assert!(hata.to_string().contains("sınıf kimliği"), "{hata}");
    }
}
