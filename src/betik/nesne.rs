//! Model, katman, veri ve optimizer değerleri.
//!
//! ```turk
//! veri = veri_yukle("yorumlar.csv", bolme=0.2)
//! model = Model(
//!     Katman.Giris(100),
//!     Katman.Yogun(64, aktivasyon="relu"),
//!     Katman.Yogun(2, aktivasyon="softmax")
//! )
//! model.derle(Adam(0.001), kayip="capraz_entropi")
//! gecmis = model.egit(veri, epoch=50)
//! ```
//!
//! Her `Model` değeri kendi `Sequential`'ını taşır; bir yöntem çağrısı süresince
//! bu model (ve verilen veri) [`TurkDil`]'in etkin modeli yapılır ve komut, eski
//! `egit(...)` / `derle(...)` komutlarının çalıştığı aynı yoldan çalışır. Böylece
//! iki biçim aynı tohumla aynı sonucu verir.

use std::cell::RefCell;
use std::fmt;
use std::rc::Rc;

use super::{katla, oneri, Deger};
use crate::arguman::{Arg, Argumanlar};
use crate::dil::{TurkDil, Value, YukluVeri};
use crate::error::{Result, TurkError};
use crate::katman_kayit::KatmanKayit;
use crate::model::Sequential;

/// Değerler arasında paylaşılan nesne: kopyalanınca aynı nesneyi gösterir,
/// eşitlik kimlik eşitliğidir.
pub struct Nesne<T>(pub Rc<T>);

impl<T> Clone for Nesne<T> {
    fn clone(&self) -> Self {
        Nesne(Rc::clone(&self.0))
    }
}

impl<T> PartialEq for Nesne<T> {
    fn eq(&self, diger: &Self) -> bool {
        Rc::ptr_eq(&self.0, &diger.0)
    }
}

impl<T> fmt::Debug for Nesne<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<nesne>")
    }
}

impl<T> std::ops::Deref for Nesne<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.0
    }
}

/// `Model(...)` değeri.
pub struct ModelNesnesi {
    pub model: RefCell<Option<Sequential>>,
    kaydet_yolu: RefCell<Option<String>>,
}

/// `Katman.Yogun(64, aktivasyon="relu")`: tür adı ve argümanlar. Katman,
/// giriş boyutu bilindiğinde `Model(...)` içinde kurulur.
#[derive(Debug)]
pub struct KatmanTarifi {
    /// Yazıldığı gibi tür adı (`Yogun`)
    pub ad: String,
    pub argumanlar: Argumanlar,
}

/// `veri_yukle(...)` değeri. `veri` statik analizde dosya yoksa `None`.
pub struct VeriNesnesi {
    pub isim: String,
    pub veri: Option<YukluVeri>,
    /// `veri.dogrulama`: yalnızca değerlendirmede kullanılabilir
    pub dogrulama: bool,
}

/// `Adam(0.001)`: optimizer adı ve argümanları.
#[derive(Debug)]
pub struct OptimizerTarifi {
    pub ad: String,
    pub argumanlar: Argumanlar,
}

/// Optimizer kurucuları (büyük-küçük harf ve Türkçe karakter fark etmez).
pub const OPTIMIZERLER: &[&str] = &["adam", "adamw", "sgd", "rmsprop", "nadam", "adagrad"];

pub fn model_metni(m: &ModelNesnesi) -> String {
    match &*m.model.borrow() {
        Some(s) => format!(
            "<Model: {} katman, {} parametre>",
            s.layers.len(),
            s.layers.iter().map(|k| k.param_count()).sum::<usize>()
        ),
        None => "<Model>".into(),
    }
}

pub fn katman_metni(k: &KatmanTarifi) -> String {
    format!("Katman.{}({})", k.ad, k.argumanlar.kaynak())
}

pub fn veri_metni(v: &VeriNesnesi) -> String {
    format!(
        "<Veri: {}{}>",
        v.isim,
        if v.dogrulama { " (doğrulama)" } else { "" }
    )
}

pub fn optimizer_metni(o: &OptimizerTarifi) -> String {
    format!("{}({})", o.ad, o.argumanlar.kaynak())
}

fn hata(satir: usize, mesaj: impl fmt::Display) -> TurkError {
    TurkError::RuntimeError(format!("Satır {satir}: {mesaj}"))
}

fn tip_hatasi(satir: usize, mesaj: impl fmt::Display) -> TurkError {
    TurkError::TypeError(format!("Satır {satir}: {mesaj}"))
}

/// Değerler model yöntemlerine giden argümana çevrilir.
fn arg(d: &Deger, satir: usize) -> Result<Arg> {
    super::deger_arg(d).map_err(|m| tip_hatasi(satir, m))
}

// ─── Kurucular ──────────────────────────────────────────────────────────────

/// `Katman.Ad(...)`
pub fn katman_kur(ad: &str, argumanlar: Argumanlar) -> Deger {
    Deger::Katman(Nesne(Rc::new(KatmanTarifi {
        ad: ad.to_string(),
        argumanlar,
    })))
}

/// `Adam(0.001)`; ad bir optimizer değilse `None`.
pub fn optimizer_kur(ad: &str, argumanlar: Argumanlar) -> Option<Deger> {
    let katli = katla(ad);
    OPTIMIZERLER.contains(&katli.as_str()).then(|| {
        Deger::Optimizer(Nesne(Rc::new(OptimizerTarifi {
            ad: ad.to_string(),
            argumanlar,
        })))
    })
}

/// `Model(Katman.Giris(4), Katman.Yogun(8, aktivasyon="relu"), ...)`.
///
/// `Katman.Giris(n)` giriş boyutunu verir; `Yogun`, `Dropout`, `BatchNorm`,
/// `Duzlestir` ve `PReLU` giriş boyutunu önceki katmandan alır. Diğer katmanlar
/// (`Conv2D`, `LSTM`, …) bugünkü komutlardaki argümanların tamamıyla yazılır.
pub fn model_kur(ogeler: &[Deger], satir: usize) -> Result<Deger> {
    let mut model = Sequential::new();
    let mut giris: Option<usize> = None;
    for (i, oge) in ogeler.iter().enumerate() {
        let Deger::Katman(k) = oge else {
            return Err(tip_hatasi(
                satir,
                format!(
                    "Model(...) yalnızca katman alır; {}. argüman {}",
                    i + 1,
                    oge.tur_adi()
                ),
            ));
        };
        let tur = katla(&k.ad);
        let a = &k.argumanlar;
        if matches!(tur.as_str(), "giris" | "girdi") {
            if i != 0 {
                return Err(hata(satir, "Katman.Giris(...) modelin ilk katmanı olmalı"));
            }
            katman_denetle(a, "Katman.Giris", "giris")?;
            giris = Some(
                a.konum(0)
                    .and_then(Arg::tamsayi)
                    .filter(|&n| n > 0)
                    .ok_or_else(|| hata(satir, "Katman.Giris(n): n pozitif tam sayı olmalı"))?,
            );
            continue;
        }
        // Boyutu korunan katmanlar (Dropout) 0 bildirir: son bilinen boyut kullanılır
        let onceki = giris;
        let boyut_gerekli = || {
            onceki.filter(|&n| n > 0).ok_or_else(|| {
                hata(
                    satir,
                    format!(
                        "Katman.{}: giriş boyutu bilinmiyor; modele Katman.Giris(n) ile başlayın",
                        k.ad
                    ),
                )
            })
        };
        let (tip, kayit_a) = match tur.as_str() {
            "yogun" | "dense" => {
                katman_denetle(a, "Katman.Yogun", "yogun")?;
                let cikis = a
                    .konum(0)
                    .cloned()
                    .ok_or_else(|| hata(satir, "Katman.Yogun(n): çıkış boyutu belirtilmedi"))?;
                let mut konumsal = vec![Arg::Sayi(boyut_gerekli()? as f64), cikis];
                if let Some(akt) = a.al(&["aktivasyon"], 1) {
                    konumsal.push(akt.clone());
                }
                (
                    "yogun",
                    Argumanlar {
                        konumsal,
                        adlandirilmis: Vec::new(),
                    },
                )
            }
            "batchnorm" | "batch_norm" => {
                katman_denetle(a, "Katman.BatchNorm", "batchnorm")?;
                let mut konumsal = vec![Arg::Sayi(boyut_gerekli()? as f64)];
                konumsal.extend(a.konumsal.iter().cloned());
                (
                    "batch_norm",
                    Argumanlar {
                        konumsal,
                        adlandirilmis: Vec::new(),
                    },
                )
            }
            "duzlestir" | "flatten" => {
                katman_denetle(a, "Katman.Duzlestir", "duzlestir")?;
                (
                    "flatten",
                    Argumanlar {
                        konumsal: vec![Arg::Sayi(boyut_gerekli()? as f64)],
                        adlandirilmis: Vec::new(),
                    },
                )
            }
            "prelu" => {
                katman_denetle(a, "Katman.PReLU", "prelu")?;
                let mut konumsal = vec![Arg::Sayi(boyut_gerekli()? as f64)];
                konumsal.extend(a.konumsal.iter().cloned());
                (
                    "prelu",
                    Argumanlar {
                        konumsal,
                        adlandirilmis: Vec::new(),
                    },
                )
            }
            _ => (tur.as_str(), a.clone()),
        };
        let katman = KatmanKayit::varsayilan()
            .olustur(tip, &kayit_a)
            .map_err(|e| match e {
                TurkError::SyntaxError(m) if m.starts_with("Bilinmeyen katman tipi") => {
                    let mut mesaj = format!("Bilinmeyen katman 'Katman.{}'", k.ad);
                    if let Some(o) = oneri(&tur, KATMAN_ADLARI.iter().copied()) {
                        mesaj.push_str(&format!(" — '{o}' mi demek istediniz?"));
                    }
                    hata(satir, mesaj)
                }
                diger => diger,
            })?;
        if let Some(n) = onceki {
            let gelen = katman.input_size();
            if n != 0 && gelen != 0 && gelen != n {
                return Err(TurkError::ShapeMismatch(format!(
                    "Satır {satir}: Katman.{} {gelen} giriş bekliyor, önceki katmanın çıkışı {n}",
                    k.ad
                )));
            }
        }
        if katman.output_size() > 0 {
            giris = Some(katman.output_size());
        }
        model.add_boxed(katman);
    }
    if model.layers.is_empty() {
        return Err(hata(satir, "Model(...) en az bir katman içermeli"));
    }
    Ok(Deger::Model(Nesne(Rc::new(ModelNesnesi {
        model: RefCell::new(Some(model)),
        kaydet_yolu: RefCell::new(None),
    }))))
}

/// Öneri için katman adları.
/// Giriş boyutunu `Model(...)`'den alan katmanların adlandırılmış argümanları ve
/// en çok konumsal argüman sayısı. Diğer katmanlar argümanlarını katman kaydına
/// olduğu gibi verir ve orada denetlenir.
pub(super) fn katman_imzasi(tur: &str) -> Option<(&'static [&'static str], usize)> {
    Some(match tur {
        "giris" | "girdi" => (&[], 1),
        "yogun" | "dense" => (&["aktivasyon"], 2),
        "batchnorm" | "batch_norm" => (&[], 2),
        "duzlestir" | "flatten" => (&[], 0),
        "prelu" => (&[], 1),
        _ => return None,
    })
}

fn katman_denetle(a: &Argumanlar, gosterim: &str, tur: &str) -> Result<()> {
    let (izinli, azami) = katman_imzasi(tur).expect("imzası olan katman");
    a.denetle(gosterim, izinli, azami)
}

/// `Katman.<ad>` bilinen bir katman mı? (`ad` katlanmış)
pub(super) fn katman_var_mi(tur: &str) -> bool {
    katman_imzasi(tur).is_some() || KatmanKayit::varsayilan().dsl_kayitli(tur)
}

pub(super) const KATMAN_ADLARI: &[&str] = &[
    "giris",
    "yogun",
    "dropout",
    "batchnorm",
    "duzlestir",
    "prelu",
    "conv2d",
    "maxpool",
    "evrisim1d",
    "gommeli",
    "rnn",
    "lstm",
    "gru",
    "dikkat",
];

/// `veri_yukle(...)` sonrası etkin veri seti.
pub fn veri_degeri(dil: &TurkDil, kaynak: Option<&Arg>) -> Deger {
    match dil.etkin_veri() {
        Some((isim, veri)) => Deger::Veri(Nesne(Rc::new(VeriNesnesi {
            isim,
            veri: Some(veri),
            dogrulama: false,
        }))),
        None => Deger::Veri(Nesne(Rc::new(VeriNesnesi {
            isim: kaynak.map(Arg::metin).unwrap_or_default(),
            veri: None,
            dogrulama: false,
        }))),
    }
}

// ─── Özellikler ve yöntemler ────────────────────────────────────────────────

/// `veri.dogrulama`, `model.katman_sayisi`, …; tanınmazsa `None`.
pub fn uye(nesne: &Deger, ad: &str, satir: usize) -> Option<Result<Deger>> {
    let katli = katla(ad);
    Some(match nesne {
        Deger::Veri(v) => match katli.as_str() {
            "dogrulama" => {
                let var = v.veri.as_ref().is_none_or(|d| d.val_veri().is_some());
                if var {
                    Ok(Deger::Veri(Nesne(Rc::new(VeriNesnesi {
                        isim: v.isim.clone(),
                        veri: v.veri.clone(),
                        dogrulama: true,
                    }))))
                } else {
                    Err(hata(
                        satir,
                        format!(
                            "'{}' için doğrulama kümesi yok; veri_yukle(..., bolme=0.2) kullanın",
                            v.isim
                        ),
                    ))
                }
            }
            "kaynak" => Ok(Deger::Metin(v.isim.clone())),
            "ozellik_sayisi" => Ok(Deger::Sayi(
                v.veri.as_ref().map_or(0, |d| d.ozellik_sayisi()) as f64,
            )),
            _ => return None,
        },
        Deger::Model(m) => {
            let model = m.model.borrow();
            let Some(s) = model.as_ref() else {
                return Some(Err(hata(satir, "Model boş")));
            };
            match katli.as_str() {
                "katman_sayisi" => Ok(Deger::Sayi(s.layers.len() as f64)),
                "parametre_sayisi" => Ok(Deger::Sayi(
                    s.layers.iter().map(|k| k.param_count()).sum::<usize>() as f64,
                )),
                _ => return None,
            }
        }
        _ => return None,
    })
}

/// Model yöntemleri: `derle`, `egit`, `dogruluk`, `degerlendir`, `tahmin`,
/// `kaydet`, `ozet`.
pub fn model_yontemi(
    dil: &mut TurkDil,
    m: &ModelNesnesi,
    ad: &str,
    konumsal: &[Deger],
    adlandirilmis: &[(String, Deger)],
    satir: usize,
    kontrol: bool,
) -> Result<Deger> {
    let katli = katla(ad);
    let ad_arg = |a: &[(String, Deger)]| -> Result<Vec<(String, Arg)>> {
        a.iter()
            .map(|(k, d)| Ok((katla(k), arg(d, satir)?)))
            .collect()
    };
    // Komutu bu modelle çalıştır: model ve kayıt yolu geçici olarak etkin yapılır
    let calistir = |dil: &mut TurkDil,
                    komut: &str,
                    a: &Argumanlar,
                    veri: Option<&VeriNesnesi>|
     -> Result<Value> {
        let model = m.model.borrow_mut().take();
        let yol = m.kaydet_yolu.borrow_mut().take();
        let (onceki_model, onceki_yol) = dil.model_degistir(model, yol);
        let sonuc = match veri {
            Some(v) => dil.veri_ile(v.veri.as_ref().map(|d| (v.isim.as_str(), d)), |dil| {
                dil.argumanli_komut(komut, a, satir, kontrol)
            }),
            None => dil.argumanli_komut(komut, a, satir, kontrol),
        };
        let (model, yol) = dil.model_degistir(onceki_model, onceki_yol);
        *m.model.borrow_mut() = model;
        *m.kaydet_yolu.borrow_mut() = yol;
        sonuc
    };
    let veri_al = |i: usize, egitim: bool| -> Result<Nesne<VeriNesnesi>> {
        match konumsal.get(i) {
            Some(Deger::Veri(v)) => {
                if egitim && v.dogrulama {
                    Err(hata(satir, "Doğrulama kümesiyle eğitilemez; 'veri' verin"))
                } else {
                    Ok(v.clone())
                }
            }
            Some(d) => Err(tip_hatasi(
                satir,
                format!("model.{ad}: veri bekleniyordu, {} geldi", d.tur_adi()),
            )),
            None => Err(tip_hatasi(
                satir,
                format!("model.{ad}(veri, ...): veri belirtilmedi"),
            )),
        }
    };
    let sayi_ya_da_yok = |v: Value| match v {
        Value::Number(n) => Deger::Sayi(n),
        diger => Deger::from(&diger),
    };
    match katli.as_str() {
        "derle" => {
            if konumsal.len() > 1 {
                return Err(tip_hatasi(
                    satir,
                    "model.derle(optimizer, kayip=..., cihaz=...): tek konumsal argüman",
                ));
            }
            let mut a = Argumanlar {
                konumsal: konumsal
                    .iter()
                    .map(|d| arg(d, satir))
                    .collect::<Result<_>>()?,
                adlandirilmis: ad_arg(adlandirilmis)?,
            };
            if a.konumsal.is_empty() && a.ad(&["optimizer", "eniyileyici"]).is_none() {
                a.konumsal.push(Arg::Ad("adam".into()));
            }
            calistir(dil, "derle", &a, None)?;
            Ok(Deger::Yok)
        }
        "egit" => {
            let v = veri_al(0, true)?;
            if konumsal.len() > 1 {
                return Err(tip_hatasi(
                    satir,
                    "model.egit(veri, epoch=..., batch=...): ayarlar adlandırılmış verilir",
                ));
            }
            let mut a = Argumanlar {
                konumsal: Vec::new(),
                adlandirilmis: ad_arg(adlandirilmis)?,
            };
            // `ogrenme_orani` gibi derle ayarları burada verilmez
            if a.ad(&["batch_boyutu", "batch"]).is_none() {
                a.adlandirilmis
                    .push(("batch_boyutu".into(), Arg::Sayi(VARSAYILAN_BATCH as f64)));
            }
            dil.son_egitim_epoch_al();
            let kayip = calistir(dil, "egit", &a, Some(&v))?;
            let son = match kayip {
                Value::Number(n) => Deger::Sayi(n),
                _ => Deger::Yok,
            };
            // `sabir` ile erken duran eğitimde istenen değil, çalışan epoch sayısı
            let epoch = dil.son_egitim_epoch_al();
            Ok(Deger::Sozluk(vec![
                ("son_kayip".into(), son),
                (
                    "epoch".into(),
                    epoch.map_or(Deger::Yok, |e| Deger::Sayi(e as f64)),
                ),
            ]))
        }
        "dogruluk" | "degerlendir" => {
            let v = veri_al(0, false)?;
            if konumsal.len() > 1 || !adlandirilmis.is_empty() {
                return Err(tip_hatasi(
                    satir,
                    format!("model.{ad}(veri) tek argüman alır"),
                ));
            }
            let komut = if katli == "dogruluk" {
                "dogruluk"
            } else {
                "degerlendir"
            };
            Ok(sayi_ya_da_yok(calistir(
                dil,
                komut,
                &Argumanlar::default(),
                Some(&v),
            )?))
        }
        "tahmin" | "kaydet" => {
            if konumsal.len() != 1 || !adlandirilmis.is_empty() {
                return Err(tip_hatasi(
                    satir,
                    format!("model.{ad}(...) tek argüman alır"),
                ));
            }
            let a = Argumanlar {
                konumsal: vec![arg(&konumsal[0], satir)?],
                adlandirilmis: Vec::new(),
            };
            let deger = calistir(dil, &katli, &a, None)?;
            Ok(Deger::from(&deger))
        }
        "ozet" => {
            if !konumsal.is_empty() || !adlandirilmis.is_empty() {
                return Err(tip_hatasi(satir, "model.ozet() argüman almaz"));
            }
            let deger = calistir(dil, "model_bilgisi", &Argumanlar::default(), None)?;
            Ok(Deger::from(&deger))
        }
        _ => {
            let mut mesaj = format!("model değerinin '{ad}' yöntemi yok");
            if let Some(o) = oneri(&katli, MODEL_YONTEMLERI.iter().copied()) {
                mesaj.push_str(&format!(" — '{o}' mi demek istediniz?"));
            }
            Err(tip_hatasi(satir, mesaj))
        }
    }
}

/// `model.egit(veri, ...)` batch boyutu verilmezse.
pub const VARSAYILAN_BATCH: usize = 32;

pub(super) const MODEL_YONTEMLERI: &[&str] = &[
    "derle",
    "egit",
    "dogruluk",
    "degerlendir",
    "tahmin",
    "kaydet",
    "ozet",
];
