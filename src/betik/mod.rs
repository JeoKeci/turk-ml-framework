//! TÜRK betik yorumlayıcısı — `.turk` dosyalarına değişken, ifade, koşul,
//! döngü ve kullanıcı işlevi ekler.
//!
//! Model komutları (`model_olustur`, `katman_ekle`, `derle`, `egit`, …) olduğu
//! gibi [`TurkDil`]'e iletilir; bu katman yalnızca onların etrafındaki dil
//! yapılarını çalıştırır:
//!
//! ```text
//! oranlar = [0.1, 0.01]
//! her oran icin oranlar {
//!     model_olustur()
//!     katman_ekle(yogun(2, 8, "relu"))
//!     katman_ekle(yogun(8, 1, "sigmoid"))
//!     derle(adam(oran), ikili_capraz_entropi())
//!     veri_yukle("xor")
//!     kayip = egit(100, 4)
//!     eger kayip < 0.1 {
//!         yazdir("İyi oran:", oran, "kayıp:", yuvarla(kayip, 4))
//!     }
//! }
//! ```
//!
//! Anahtar kelimeler Türkçe karakterli ya da karaktersiz yazılabilir
//! (`eğer` / `eger`, `için` / `icin`, `işlev` / `islev`, …).

use crate::arguman::{Arg, Argumanlar};
use crate::dil::{TurkDil, Value};
use crate::error::{Result, TurkError};
use std::collections::HashSet;
use std::hash::{BuildHasherDefault, Hasher};

/// Yorumlayıcının değişken, işlev ve yapı tabloları için hızlı karma (FxHash).
///
/// Anahtarlar betiğin kendi adlarıdır; karma taşma saldırısına karşı direnç (SipHash)
/// burada gerekmez, her değişken okumasında ise ölçülebilir maliyeti vardı.
#[derive(Default, Clone, Copy)]
struct HizliHasher(u64);

impl Hasher for HizliHasher {
    #[inline]
    fn write(&mut self, bayt: &[u8]) {
        const K: u64 = 0x51_7c_c1_b7_27_22_0a_95;
        let tam = bayt.len() / 8 * 8;
        let mut i = 0;
        while i < tam {
            let w = u64::from_le_bytes(bayt[i..i + 8].try_into().expect("8 bayt"));
            self.0 = (self.0.rotate_left(5) ^ w).wrapping_mul(K);
            i += 8;
        }
        for &b in &bayt[tam..] {
            self.0 = (self.0.rotate_left(5) ^ u64::from(b)).wrapping_mul(K);
        }
    }

    #[inline]
    fn write_u8(&mut self, b: u8) {
        const K: u64 = 0x51_7c_c1_b7_27_22_0a_95;
        self.0 = (self.0.rotate_left(5) ^ u64::from(b)).wrapping_mul(K);
    }

    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
}

type HashMap<K, V> = std::collections::HashMap<K, V, BuildHasherDefault<HizliHasher>>;
use std::fmt;
use std::path::{Path, PathBuf};
use std::rc::Rc;

pub use bicim::bicimle;
pub use cozumle::anlamsal_denetle;
use nesne::Nesne;
use tip::Tip;
pub use uyari::uyarilar;
#[cfg(not(target_arch = "wasm32"))]
pub use yigin::genis_yiginda;

mod ayristirici;
mod bicim;
mod cozumle;
mod modul;
mod nesne;
mod sozcuk;
mod tip;
mod tipdenetim;
mod uyari;
mod yigin;

/// En fazla iç içe işlev çağrısı (sonsuz özyinelemeye karşı).
const AZAMI_DERINLIK: usize = 200;

/// Model komutları: bu adlarla yapılan çağrılar [`TurkDil`]'e iletilir.
pub const DSL_KOMUTLARI: &[&str] = &[
    "model_olustur",
    "katman_ekle",
    "derle",
    "egit",
    "veri_yukle",
    "kaydet",
    "yukle",
    "modeli_ikili_kaydet",
    "ikili_kaydet",
    "modeli_ikili_yukle",
    "ikili_yukle",
    "onnx_disa_aktar",
    "onnx_ice_aktar",
    "tohum",
    "tahmin",
    "tahmin_et",
    "tahmin_metin",
    "metin_veri_yukle",
    "dil_verisi_yukle",
    "metin_uret",
    "sozluk_kaydet",
    "sozluk_yukle",
    "degerlendir",
    "dogruluk",
    "model_bilgisi",
    "cihaz_bilgisi",
    "cihazlar",
    "model_zoo",
    "model_indir",
    "model_calistir",
];

/// Yerleşik işlevler.
pub const YERLESIK_ISLEVLER: &[&str] = &[
    "yazdir", "uzunluk", "aralik", "yuvarla", "mutlak", "karekok", "us", "metin", "sayi", "min",
    "maks", "ekle", "toplam", "ortalama",
];

/// Yerleşik işlevlerin kabul ettiği argüman sayısı: (ad, en az, en çok).
pub(crate) const YERLESIK_IMZALAR: &[(&str, usize, Option<usize>)] = &[
    ("yazdir", 0, None),
    ("uzunluk", 1, Some(1)),
    ("aralik", 1, Some(3)),
    ("yuvarla", 1, Some(2)),
    ("mutlak", 1, Some(1)),
    ("karekok", 1, Some(1)),
    ("us", 2, Some(2)),
    ("metin", 1, Some(1)),
    ("sayi", 1, Some(1)),
    ("min", 1, None),
    ("maks", 1, None),
    ("ekle", 2, Some(2)),
    ("toplam", 0, None),
    ("ortalama", 1, None),
];

// ─── Değerler ───────────────────────────────────────────────────────────────

/// Betik değişkenlerinin değeri.
#[derive(Debug, Clone, PartialEq)]
pub enum Deger {
    Sayi(f64),
    Metin(String),
    Mantiksal(bool),
    Liste(Vec<Deger>),
    /// Anahtarı metin olan, ekleme sırasını koruyan sözlük: `{"oran": 0.01}`
    Sozluk(Vec<(String, Deger)>),
    /// Değişmez demet: `(28, 28)`
    Demet(Vec<Deger>),
    /// `Model(...)`
    Model(Nesne<nesne::ModelNesnesi>),
    /// `Katman.Yogun(64, aktivasyon="relu")`
    Katman(Nesne<nesne::KatmanTarifi>),
    /// `veri_yukle(...)` sonucu
    Veri(Nesne<nesne::VeriNesnesi>),
    /// `Adam(0.001)`
    Optimizer(Nesne<nesne::OptimizerTarifi>),
    /// `kullan matematik` ile tanımlanan standart kütüphane modülü
    Modul(&'static str),
    /// `yapı` örneği: `Nokta(3, 4)`
    Yapi(YapiNesnesi),
    Yok,
}

impl Deger {
    fn tur_adi(&self) -> &'static str {
        match self {
            Deger::Sayi(_) => "sayı",
            Deger::Metin(_) => "metin",
            Deger::Mantiksal(_) => "mantıksal",
            Deger::Liste(_) => "liste",
            Deger::Sozluk(_) => "sözlük",
            Deger::Demet(_) => "demet",
            Deger::Model(_) => "model",
            Deger::Katman(_) => "katman",
            Deger::Veri(_) => "veri",
            Deger::Optimizer(_) => "optimizer",
            Deger::Modul(_) => "modül",
            Deger::Yapi(_) => "yapı",
            Deger::Yok => "yok",
        }
    }

    /// Koşullarda doğru sayılır mı?
    pub fn dogru_mu(&self) -> bool {
        match self {
            Deger::Sayi(n) => *n != 0.0,
            Deger::Metin(m) => !m.is_empty(),
            Deger::Mantiksal(b) => *b,
            Deger::Liste(l) | Deger::Demet(l) => !l.is_empty(),
            Deger::Sozluk(s) => !s.is_empty(),
            Deger::Model(_) | Deger::Katman(_) | Deger::Veri(_) | Deger::Optimizer(_) => true,
            Deger::Modul(_) | Deger::Yapi(_) => true,
            Deger::Yok => false,
        }
    }

    fn sayi(&self, baglam: &str) -> Result<f64> {
        match self {
            Deger::Sayi(n) => Ok(*n),
            Deger::Mantiksal(b) => Ok(if *b { 1.0 } else { 0.0 }),
            diger => Err(TurkError::TypeError(format!(
                "{baglam}: sayı bekleniyordu, {} geldi ({diger})",
                diger.tur_adi()
            ))),
        }
    }

    /// Model komutuna yerleştirilecek metin biçimi.
    fn dsl_metni(&self) -> String {
        match self {
            Deger::Sayi(n) => sayi_yaz(*n),
            Deger::Metin(m) => format!("\"{}\"", m.replace('"', "\\\"")),
            Deger::Mantiksal(b) => if *b { "evet" } else { "hayir" }.to_string(),
            Deger::Liste(l) | Deger::Demet(l) => format!(
                "[{}]",
                l.iter()
                    .map(Deger::dsl_metni)
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            Deger::Sozluk(_)
            | Deger::Model(_)
            | Deger::Veri(_)
            | Deger::Modul(_)
            | Deger::Yapi(_) => {
                format!("\"{}\"", self.to_string().replace('"', "\\\""))
            }
            Deger::Katman(k) => format!("{}({})", katla(&k.ad), k.argumanlar.kaynak()),
            Deger::Optimizer(o) => format!("{}({})", katla(&o.ad), o.argumanlar.kaynak()),
            Deger::Yok => "yok".to_string(),
        }
    }
}

impl fmt::Display for Deger {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Deger::Sayi(n) => write!(f, "{}", sayi_yaz(*n)),
            Deger::Metin(m) => write!(f, "{m}"),
            Deger::Mantiksal(b) => write!(f, "{}", if *b { "doğru" } else { "yanlış" }),
            Deger::Liste(l) => {
                write!(f, "[")?;
                ogeleri_yaz(f, l)?;
                write!(f, "]")
            }
            Deger::Demet(l) => {
                write!(f, "(")?;
                ogeleri_yaz(f, l)?;
                if l.len() == 1 {
                    write!(f, ",")?;
                }
                write!(f, ")")
            }
            Deger::Sozluk(s) => {
                write!(f, "{{")?;
                for (i, (k, d)) in s.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{}: ", tirnakla(k))?;
                    oge_yaz(f, d)?;
                }
                write!(f, "}}")
            }
            Deger::Model(m) => write!(f, "{}", nesne::model_metni(m)),
            Deger::Katman(k) => write!(f, "{}", nesne::katman_metni(k)),
            Deger::Veri(v) => write!(f, "{}", nesne::veri_metni(v)),
            Deger::Optimizer(o) => write!(f, "{}", nesne::optimizer_metni(o)),
            Deger::Modul(m) => write!(f, "<modül {m}>"),
            Deger::Yapi(y) => {
                let derinlik = YAZIM_DERINLIGI.with(|d| {
                    d.set(d.get() + 1);
                    d.get()
                });
                let sonuc = if derinlik > 8 {
                    write!(f, "{}(...)", y.ad())
                } else {
                    (|| {
                        write!(f, "{}(", y.ad())?;
                        // Yöntem içinde değer değişirken yazılırsa ödünç hatası olmasın
                        let degerler = y.0.degerler.try_borrow().map(|d| d.clone());
                        match degerler {
                            Ok(degerler) => {
                                for (i, (a, d)) in
                                    y.0.tanim.alanlar.iter().zip(&degerler).enumerate()
                                {
                                    if i > 0 {
                                        write!(f, ", ")?;
                                    }
                                    write!(f, "{}=", a.ad)?;
                                    oge_yaz(f, d)?;
                                }
                            }
                            Err(_) => write!(f, "...")?,
                        }
                        write!(f, ")")
                    })()
                };
                YAZIM_DERINLIGI.with(|d| d.set(d.get() - 1));
                sonuc
            }
            Deger::Yok => write!(f, "yok"),
        }
    }
}

/// Bir topluluğun içindeki öğe: metinler tırnaklı yazılır.
fn oge_yaz(f: &mut fmt::Formatter<'_>, d: &Deger) -> fmt::Result {
    match d {
        Deger::Metin(m) => write!(f, "{}", tirnakla(m)),
        diger => write!(f, "{diger}"),
    }
}

/// Metni, betikte yeniden yazılabilecek biçimde tırnak içine alır:
/// `"` ve `\` kaçışlanır, satır sonu ve sekme `\n`/`\t` olur.
fn tirnakla(m: &str) -> String {
    let mut s = String::with_capacity(m.len() + 2);
    s.push('"');
    for c in m.chars() {
        match c {
            '"' => s.push_str("\\\""),
            '\\' => s.push_str("\\\\"),
            '\n' => s.push_str("\\n"),
            '\t' => s.push_str("\\t"),
            c => s.push(c),
        }
    }
    s.push('"');
    s
}

fn ogeleri_yaz(f: &mut fmt::Formatter<'_>, l: &[Deger]) -> fmt::Result {
    for (i, d) in l.iter().enumerate() {
        if i > 0 {
            write!(f, ", ")?;
        }
        oge_yaz(f, d)?;
    }
    Ok(())
}

impl From<&Value> for Deger {
    fn from(v: &Value) -> Self {
        match v {
            Value::Number(n) => Deger::Sayi(*n),
            Value::Text(t) => Deger::Metin(t.clone()),
            Value::Boolean(b) => Deger::Mantiksal(*b),
            Value::None => Deger::Yok,
            Value::Model(_) => Deger::Metin("<model>".into()),
        }
    }
}

fn sayi_yaz(n: f64) -> String {
    if n.fract() == 0.0 && n.abs() < 1e15 {
        format!("{n:.0}")
    } else {
        format!("{n}")
    }
}

// ─── Sözdizimi ağacı ────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq)]
enum Islec {
    Topla,
    Cikar,
    Carp,
    Bol,
    Mod,
    Esit,
    EsitDegil,
    Kucuk,
    KucukEsit,
    Buyuk,
    BuyukEsit,
    Ve,
    Veya,
}

#[derive(Debug, Clone)]
enum Ifade {
    Sabit(Deger),
    Liste(Vec<Ifade>),
    Degisken(String),
    Degil(Box<Ifade>),
    Eksi(Box<Ifade>),
    Ikili(Islec, Box<Ifade>, Box<Ifade>),
    Cagri {
        ad: String,
        argumanlar: Vec<Ifade>,
        /// `ad=değer` biçimindeki argümanlar, yazıldıkları sırayla
        adlandirilmis: Vec<(String, Ifade)>,
    },
    /// `{"a": 1, "b": x}`
    Sozluk(Vec<(Ifade, Ifade)>),
    /// `(a, b)`
    Demet(Vec<Ifade>),
    /// `nesne.ad`
    Uye(Box<Ifade>, String),
    /// `nesne.ad(argümanlar)`
    Yontem {
        nesne: Box<Ifade>,
        ad: String,
        argumanlar: Vec<Ifade>,
        adlandirilmis: Vec<(String, Ifade)>,
    },
    /// Model komutu. `argumanlar`: ifade olarak ayrıştırılmış argümanlar;
    /// ifadeye uymayan eski biçimlerde (`veri_yukle(veri/x.csv)`) `None`
    /// olur ve `ham` metin kullanılır.
    Dsl {
        ad: String,
        ham: String,
        argumanlar: Option<Box<DslArgumanlari>>,
    },
    Indeks(Box<Ifade>, Box<Ifade>),
}

/// Konumsal ve `ad=değer` argümanları.
type DslArgumanlari = (Vec<Ifade>, Vec<(String, Ifade)>);

#[derive(Debug, Clone)]
enum Deyim {
    Atama {
        ad: String,
        /// `x: Sayı = 1`
        tip: Option<Tip>,
        ifade: Ifade,
        satir: usize,
    },
    Ifade {
        ifade: Ifade,
        satir: usize,
        kaynak: String,
    },
    /// Eski biçimli model komutu (`VERI_YUKLE: (...)`) — olduğu gibi iletilir.
    HamDsl {
        satir: usize,
        kaynak: String,
    },
    Eger {
        dallar: Vec<(Ifade, Vec<Deyim>)>,
        degilse: Option<Vec<Deyim>>,
    },
    Her {
        degisken: String,
        kaynak: Ifade,
        govde: Vec<Deyim>,
        satir: usize,
    },
    Tekrarla {
        sayi: Ifade,
        govde: Vec<Deyim>,
        satir: usize,
    },
    Islev(Rc<Islev>),
    /// `yapı Ad { alan: Tip ... işlev yontem() { ... } }`
    Yapi(Rc<YapiTanimi>),
    /// `nesne.alan = ifade`
    AlanAtama {
        nesne: Ifade,
        alan: String,
        ifade: Ifade,
        satir: usize,
    },
    Dondur {
        ifade: Option<Ifade>,
        satir: usize,
    },
    Kir {
        satir: usize,
    },
    Devam {
        satir: usize,
    },
    /// `kullan matematik` ya da `kullan "yardimci.turk"`
    Kullan {
        hedef: Kullanim,
        satir: usize,
    },
    /// `dene { … } yakala hata { … }`
    Dene {
        govde: Vec<Deyim>,
        degisken: Option<String>,
        yakala: Vec<Deyim>,
        satir: usize,
    },
}

#[derive(Debug, Clone)]
enum Kullanim {
    /// Standart kütüphane modülü (yazıldığı gibi)
    Modul(String),
    /// Başka bir `.turk` dosyası
    Dosya(String),
}

/// `yapı` tanımı: alanlar sırayla, yöntemler `bu` ile çağrılır.
#[derive(Debug)]
struct YapiTanimi {
    ad: String,
    alanlar: Vec<Alan>,
    yontemler: Vec<Rc<Islev>>,
    satir: usize,
}

#[derive(Debug)]
struct Alan {
    ad: String,
    tip: Option<Tip>,
    /// Kurulurken verilmezse kullanılır (her kurulumda yeniden hesaplanır)
    varsayilan: Option<Ifade>,
}

impl YapiTanimi {
    fn alan_sirasi(&self, ad: &str) -> Option<usize> {
        let k = katla(ad);
        self.alanlar.iter().position(|a| katla(&a.ad) == k)
    }

    fn yontem(&self, ad: &str) -> Option<&Rc<Islev>> {
        let k = katla(ad);
        self.yontemler.iter().find(|y| katla(&y.ad) == k)
    }

    /// Öneri için alan ve yöntem adları
    fn uye_adlari(&self) -> impl Iterator<Item = &str> {
        self.alanlar
            .iter()
            .map(|a| a.ad.as_str())
            .chain(self.yontemler.iter().map(|y| y.ad.as_str()))
    }
}

/// Bir `yapı`nın örneği. Kopyalanınca aynı nesneyi gösterir (model gibi);
/// eşitlik kimlik eşitliğidir.
#[derive(Clone)]
pub struct YapiNesnesi(Rc<YapiIci>);

struct YapiIci {
    tanim: Rc<YapiTanimi>,
    /// `tanim.alanlar` sırasıyla
    degerler: std::cell::RefCell<Vec<Deger>>,
}

impl YapiNesnesi {
    fn ad(&self) -> &str {
        &self.0.tanim.ad
    }
}

impl PartialEq for YapiNesnesi {
    fn eq(&self, diger: &Self) -> bool {
        Rc::ptr_eq(&self.0, &diger.0)
    }
}

impl fmt::Debug for YapiNesnesi {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<yapı {}>", self.ad())
    }
}

thread_local! {
    /// İç içe yazılan yapı derinliği: kendini içeren nesne sonsuz döngüye girmesin
    static YAZIM_DERINLIGI: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[derive(Debug)]
struct Islev {
    ad: String,
    parametreler: Vec<String>,
    /// Parametrelerin yazılan tipleri (`a: Sayı`); yazılmayanlar `None`
    parametre_tipleri: Vec<Option<Tip>>,
    /// `-> Sayı`
    donus: Option<Tip>,
    govde: Vec<Deyim>,
    /// `işlev` sözcüğünün satırı
    satir: usize,
}

// ─── Yardımcılar ────────────────────────────────────────────────────────────

/// Türkçe karakterleri katlayıp küçük harfe çevirir: `Eğer` → `eger`.
fn katla(s: &str) -> String {
    // Sık yol: zaten küçük harfli ASCII ad (değişken ve işlev adlarının çoğu)
    if s.bytes().all(|b| !b.is_ascii_uppercase() && b.is_ascii()) {
        return s.to_owned();
    }
    s.chars()
        .flat_map(|c| c.to_lowercase())
        .map(|c| match c {
            'ğ' => 'g',
            'ı' => 'i',
            'ş' => 's',
            'ç' => 'c',
            'ö' => 'o',
            'ü' => 'u',
            '\u{307}' => '\0', // İ → i + birleşik nokta
            c => c,
        })
        .filter(|&c| c != '\0')
        .collect()
}

fn hata(satir: usize, mesaj: impl fmt::Display) -> TurkError {
    TurkError::SyntaxError(format!("Satır {satir}: {mesaj}"))
}

/// Çalışma sırasında oluşan, sözdizimiyle ilgisi olmayan hata (özyineleme, tanımsız ad).
fn calisma_hatasi(satir: usize, mesaj: impl fmt::Display) -> TurkError {
    TurkError::RuntimeError(format!("Satır {satir}: {mesaj}"))
}

/// Geçersiz değer (sınır dışı indeks, sıfır adım, negatif karekök...).
fn deger_hatasi(satir: usize, mesaj: impl fmt::Display) -> TurkError {
    TurkError::ValueError(format!("Satır {satir}: {mesaj}"))
}

/// Yanlış türde ya da sayıda argüman.
fn tip_hatasi(satir: usize, mesaj: impl fmt::Display) -> TurkError {
    TurkError::TypeError(format!("Satır {satir}: {mesaj}"))
}

fn ad_karakteri_mi(c: char, ilk: bool) -> bool {
    c == '_' || c.is_alphabetic() || (!ilk && c.is_numeric())
}

/// Satır başındaki tanımlayıcıyı ve kalan metni döndürür.
fn bastaki_ad(s: &str) -> Option<(&str, &str)> {
    let mut son = 0;
    for (i, c) in s.char_indices() {
        if ad_karakteri_mi(c, i == 0) {
            son = i + c.len_utf8();
        } else {
            break;
        }
    }
    if son == 0 {
        None
    } else {
        Some((&s[..son], &s[son..]))
    }
}

/// Tırnak dışındaki `#` ya da `//` yorumunu siler.
fn yorumu_sil(satir: &str) -> &str {
    let bayt = satir.as_bytes();
    // Açık tırnağın türü: lexer gibi hem `"` hem `'` metin açar.
    let mut tirnak: Option<u8> = None;
    let mut kacis = false;
    for (i, &b) in bayt.iter().enumerate() {
        if kacis {
            kacis = false;
            continue;
        }
        match (tirnak, b) {
            (Some(_), b'\\') => kacis = true,
            (Some(t), _) if b == t => tirnak = None,
            (Some(_), _) => {}
            (None, b'"' | b'\'') => tirnak = Some(b),
            (None, b'#') => return &satir[..i],
            (None, b'/') if bayt.get(i + 1) == Some(&b'/') => return &satir[..i],
            _ => {}
        }
    }
    satir
}

/// İki metin arasındaki düzenleme uzaklığı (öneri için).
fn uzaklik(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut onceki: Vec<usize> = (0..=b.len()).collect();
    for i in 1..=a.len() {
        let mut simdiki = vec![i; b.len() + 1];
        for j in 1..=b.len() {
            let maliyet = usize::from(a[i - 1] != b[j - 1]);
            simdiki[j] = (onceki[j] + 1)
                .min(simdiki[j - 1] + 1)
                .min(onceki[j - 1] + maliyet);
        }
        onceki = simdiki;
    }
    onceki[b.len()]
}

/// `ad`a en yakın bilinen adı önerir.
fn oneri<'a>(ad: &str, adaylar: impl Iterator<Item = &'a str>) -> Option<&'a str> {
    let hedef = katla(ad);
    adaylar
        .map(|a| (uzaklik(&hedef, &katla(a)), a))
        .filter(|(d, a)| *d > 0 && *d <= 2.max(a.chars().count() / 4))
        .min_by_key(|(d, _)| *d)
        .map(|(_, a)| a)
}

// ─── Ayrıştırma ────────────────────────────────────────────────────────────

/// Kaynağı ayrıştırır: tüm sözdizimi hataları çalıştırmadan önce bulunur.
fn ayristir(kaynak: &str) -> Result<Vec<Deyim>> {
    ayristirici::ayristir(kaynak)
}

// ─── Yorumlayıcı ────────────────────────────────────────────────────────────

/// Betik çalışırken gözlemciye bildirilen olaylar.
pub enum BetikOlay<'a> {
    /// Bir model komutu çalışmak üzere.
    KomutBasliyor { satir: usize, kaynak: &'a str },
    /// Bir model komutu bitti; satır başındaki komutların sonucu.
    KomutSonucu { satir: usize, deger: &'a Value },
    /// `yazdir(...)` çıktısı.
    Yazdir(&'a str),
}

/// Çalıştırma özeti.
#[derive(Debug, Default, Clone, Copy)]
pub struct BetikOzeti {
    /// Çalıştırılan (ya da denetlenen) model komutu sayısı
    pub komut_sayisi: usize,
}

enum Akis {
    Normal,
    Dondur(Deger),
    Kir,
    Devam,
}

struct Yorumlayici<'d, 'g> {
    dil: &'d mut TurkDil,
    kontrol: bool,
    kapsamlar: Vec<HashMap<String, Deger>>,
    /// Her kapsamda tipi yazılarak tanımlanan değişkenler (`x: Sayı = 1`);
    /// `kapsamlar` ile aynı uzunlukta
    tipler: Vec<HashMap<String, Tip>>,
    islevler: HashMap<String, Rc<Islev>>,
    /// Katlanmış ad → `yapı` tanımı
    yapilar: HashMap<String, Rc<YapiTanimi>>,
    gozlemci: &'g mut dyn FnMut(BetikOlay),
    ozet: BetikOzeti,
    derinlik: usize,
    dongu_derinligi: usize,
    /// `kullan "x.turk"` yollarının göreli olduğu dizin (çalışan dosyanınki)
    dizin: Option<PathBuf>,
    /// Şu anda yüklenmekte olan dosyalar (döngüsel içe aktarmayı bulmak için)
    yigin: Vec<PathBuf>,
    /// Daha önce yüklenmiş dosyalar: ikinci `kullan` bir şey yapmaz
    yuklenenler: HashSet<PathBuf>,
}

/// Değişkenleri ve işlevleri birden çok çalıştırma arasında tutar (REPL için).
#[derive(Default)]
pub struct Oturum {
    kapsamlar: Vec<HashMap<String, Deger>>,
    tipler: HashMap<String, Tip>,
    islevler: HashMap<String, Rc<Islev>>,
    yapilar: HashMap<String, Rc<YapiTanimi>>,
    yuklenenler: HashSet<PathBuf>,
}

impl Oturum {
    /// Tanımlı bir değişkenin değeri.
    pub fn degisken(&self, ad: &str) -> Option<&Deger> {
        self.kapsamlar.first().and_then(|k| k.get(ad))
    }
}

/// `.turk` kaynağını çalıştırır.
///
/// `kontrol` doğruysa model komutları eğitim yapmadan denetlenir (`turk check`);
/// koşullar ve döngüler yine de işletilir.
pub fn calistir(
    dil: &mut TurkDil,
    kaynak: &str,
    kontrol: bool,
    gozlemci: &mut dyn FnMut(BetikOlay),
) -> Result<BetikOzeti> {
    oturumda_calistir(dil, &mut Oturum::default(), kaynak, kontrol, gozlemci)
}

/// `yol`daki dosyadan okunmuş `kaynak`ı çalıştırır. [`calistir`]dan farkı:
/// `kullan "x.turk"` yolları bu dosyanın dizinine göre çözülür ve dosyanın
/// kendisini içe aktarmak döngüsel içe aktarma hatası verir.
pub fn dosya_calistir(
    dil: &mut TurkDil,
    yol: &Path,
    kaynak: &str,
    kontrol: bool,
    gozlemci: &mut dyn FnMut(BetikOlay),
) -> Result<BetikOzeti> {
    calistir_ic(
        dil,
        &mut Oturum::default(),
        kaynak,
        Some(yol),
        kontrol,
        gozlemci,
    )
}

/// [`calistir`] gibi, ama değişkenler ve işlevler `oturum`da kalır.
pub fn oturumda_calistir(
    dil: &mut TurkDil,
    oturum: &mut Oturum,
    kaynak: &str,
    kontrol: bool,
    gozlemci: &mut dyn FnMut(BetikOlay),
) -> Result<BetikOzeti> {
    calistir_ic(dil, oturum, kaynak, None, kontrol, gozlemci)
}

fn calistir_ic(
    dil: &mut TurkDil,
    oturum: &mut Oturum,
    kaynak: &str,
    yol: Option<&Path>,
    kontrol: bool,
    gozlemci: &mut dyn FnMut(BetikOlay),
) -> Result<BetikOzeti> {
    let deyimler = ayristir(kaynak)?;
    let tam_yol = yol.map(|y| std::fs::canonicalize(y).unwrap_or_else(|_| y.to_path_buf()));
    let mut kapsamlar = std::mem::take(&mut oturum.kapsamlar);
    if kapsamlar.is_empty() {
        kapsamlar.push(HashMap::default());
    }
    let mut y = Yorumlayici {
        dil,
        kontrol,
        kapsamlar,
        tipler: vec![std::mem::take(&mut oturum.tipler)],
        islevler: std::mem::take(&mut oturum.islevler),
        yapilar: std::mem::take(&mut oturum.yapilar),
        gozlemci,
        ozet: BetikOzeti::default(),
        derinlik: 0,
        dongu_derinligi: 0,
        dizin: tam_yol
            .as_deref()
            .and_then(Path::parent)
            .map(Path::to_path_buf),
        yigin: tam_yol.into_iter().collect(),
        yuklenenler: std::mem::take(&mut oturum.yuklenenler),
    };
    // İşlevler tanımlandıkları satırdan önce de çağrılabilsin
    y.islevleri_kaydet(&deyimler);
    let sonuc = y.blok(&deyimler);
    // Hata olsa bile o ana kadarki değişkenler oturumda kalır
    y.kapsamlar.truncate(1);
    oturum.kapsamlar = std::mem::take(&mut y.kapsamlar);
    oturum.tipler = y.tipler.swap_remove(0);
    oturum.islevler = std::mem::take(&mut y.islevler);
    oturum.yapilar = std::mem::take(&mut y.yapilar);
    oturum.yuklenenler = std::mem::take(&mut y.yuklenenler);
    match sonuc? {
        Akis::Normal | Akis::Dondur(_) => Ok(y.ozet),
        Akis::Kir | Akis::Devam => unreachable!("döngü dışı kır/devam çalışırken yakalanır"),
    }
}

/// Yalnızca sözdizimini denetler (hiçbir komut çalıştırılmaz).
pub fn sozdizimi_denetle(kaynak: &str) -> Result<()> {
    ayristir(kaynak).map(|_| ())
}

/// Kaynakta kapanmamış `{`, `(` ya da `[` var mı? (REPL çok satırlı giriş için)
pub fn blok_acik_mi(kaynak: &str) -> bool {
    sozcuk::acik_mi(kaynak)
}

impl Yorumlayici<'_, '_> {
    /// İşlevler ve yapılar tanımlandıkları satırdan önce de kullanılabilsin.
    fn islevleri_kaydet(&mut self, deyimler: &[Deyim]) {
        for d in deyimler {
            match d {
                Deyim::Islev(islev) => {
                    self.islevler.insert(katla(&islev.ad), Rc::clone(islev));
                }
                Deyim::Yapi(y) => {
                    self.yapilar.insert(katla(&y.ad), Rc::clone(y));
                }
                _ => {}
            }
        }
    }

    fn tip_bilinmeyen(&self, tip: &Tip) -> Option<String> {
        tip.bilinmeyen(self.yapilar.values().map(|y| y.ad.as_str()))
    }

    /// Yığın dolmak üzereyse çökmek yerine açıklamalı hata verir.
    fn yigin_denetle(&self, satir: usize) -> Result<()> {
        if yigin::doldu_mu() {
            return Err(calisma_hatasi(
                satir,
                "Betik çok derin iç içe geçti ve ayrılan bellek doldu. \
                 İfadeyi ya da özyinelemeyi daha küçük parçalara bölün",
            ));
        }
        Ok(())
    }

    fn blok(&mut self, deyimler: &[Deyim]) -> Result<Akis> {
        self.yigin_denetle(ifade_satiri(deyimler).unwrap_or(0))?;
        for d in deyimler {
            match self.deyim(d)? {
                Akis::Normal => {}
                diger => return Ok(diger),
            }
        }
        Ok(Akis::Normal)
    }

    fn deyim(&mut self, d: &Deyim) -> Result<Akis> {
        match d {
            Deyim::Atama {
                ad,
                tip,
                ifade,
                satir,
            } => {
                if tip.is_none() && self.yerinde_ekle(ad, ifade, *satir)? {
                    return Ok(Akis::Normal);
                }
                let deger = self.degerlendir(ifade, *satir)?;
                if let Some(t) = tip {
                    self.tip_tanimla(ad, t, *satir)?;
                }
                self.ata_denetle(ad, deger, *satir)?;
            }
            Deyim::Ifade {
                ifade,
                satir,
                kaynak,
            } => {
                if let Ifade::Dsl {
                    ad,
                    ham,
                    argumanlar,
                } = ifade
                {
                    let deger =
                        self.dsl_calistir(ad, ham, argumanlar.as_deref(), *satir, Some(kaynak))?;
                    (self.gozlemci)(BetikOlay::KomutSonucu {
                        satir: *satir,
                        deger: &deger,
                    });
                } else {
                    self.degerlendir(ifade, *satir)?;
                }
            }
            Deyim::HamDsl { satir, kaynak } => {
                (self.gozlemci)(BetikOlay::KomutBasliyor {
                    satir: *satir,
                    kaynak,
                });
                self.ozet.komut_sayisi += 1;
                let deger = self.dil.komut_calistir(kaynak, *satir, self.kontrol)?;
                (self.gozlemci)(BetikOlay::KomutSonucu {
                    satir: *satir,
                    deger: &deger,
                });
            }
            Deyim::Eger { dallar, degilse } => {
                for (kosul, govde) in dallar {
                    let satir = ifade_satiri(govde).unwrap_or(0);
                    if self.degerlendir(kosul, satir)?.dogru_mu() {
                        return self.blok(govde);
                    }
                }
                if let Some(govde) = degilse {
                    return self.blok(govde);
                }
            }
            Deyim::Her {
                degisken,
                kaynak,
                govde,
                satir,
            } => {
                let ogeler = match self.degerlendir(kaynak, *satir)? {
                    Deger::Liste(l) | Deger::Demet(l) => l,
                    Deger::Sozluk(s) => s.into_iter().map(|(k, _)| Deger::Metin(k)).collect(),
                    Deger::Metin(m) => m.chars().map(|c| Deger::Metin(c.to_string())).collect(),
                    Deger::Sayi(n) if n >= 0.0 && n.fract() == 0.0 => {
                        (0..n as usize).map(|k| Deger::Sayi(k as f64)).collect()
                    }
                    diger => {
                        return Err(tip_hatasi(
                            *satir,
                            format!("'her' bir liste bekliyor, {} geldi", diger.tur_adi()),
                        ))
                    }
                };
                self.dongu_derinligi += 1;
                let sonuc = (|| {
                    for oge in ogeler {
                        self.ata_denetle(degisken, oge, *satir)?;
                        match self.blok(govde)? {
                            Akis::Kir => break,
                            Akis::Dondur(d) => return Ok(Akis::Dondur(d)),
                            Akis::Normal | Akis::Devam => {}
                        }
                    }
                    Ok(Akis::Normal)
                })();
                self.dongu_derinligi -= 1;
                return sonuc;
            }
            Deyim::Tekrarla { sayi, govde, satir } => {
                let n = self.degerlendir(sayi, *satir)?.sayi("tekrarla")?;
                if n < 0.0 || n.fract() != 0.0 {
                    return Err(deger_hatasi(
                        *satir,
                        "'tekrarla' negatif olmayan tam sayı bekliyor",
                    ));
                }
                self.dongu_derinligi += 1;
                let sonuc = (|| {
                    for _ in 0..n as usize {
                        match self.blok(govde)? {
                            Akis::Kir => break,
                            Akis::Dondur(d) => return Ok(Akis::Dondur(d)),
                            Akis::Normal | Akis::Devam => {}
                        }
                    }
                    Ok(Akis::Normal)
                })();
                self.dongu_derinligi -= 1;
                return sonuc;
            }
            Deyim::Islev(islev) => {
                self.islevler.insert(katla(&islev.ad), Rc::clone(islev));
            }
            Deyim::Yapi(y) => {
                self.yapilar.insert(katla(&y.ad), Rc::clone(y));
            }
            Deyim::AlanAtama {
                nesne,
                alan,
                ifade,
                satir,
            } => {
                let hedef = self.degerlendir(nesne, *satir)?;
                let deger = self.degerlendir(ifade, *satir)?;
                let Deger::Yapi(y) = hedef else {
                    return Err(tip_hatasi(
                        *satir,
                        format!(
                            "'{alan}' atanamaz: yalnızca yapı alanları değiştirilebilir, {} verildi",
                            hedef.tur_adi()
                        ),
                    ));
                };
                let tanim = &y.0.tanim;
                let Some(i) = tanim.alan_sirasi(alan) else {
                    return Err(bilinmeyen_uye(tanim, alan, *satir));
                };
                self.alan_denetle(tanim, i, &deger, *satir)?;
                y.0.degerler.borrow_mut()[i] = deger;
            }
            Deyim::Kullan { hedef, satir } => self.kullan(hedef, *satir)?,
            Deyim::Dene {
                govde,
                degisken,
                yakala,
                satir,
            } => {
                let derinlik = (self.derinlik, self.dongu_derinligi, self.kapsamlar.len());
                match self.blok(govde) {
                    Ok(akis) => return Ok(akis),
                    Err(e) => {
                        // Hata bir işlevin içinden gelmiş olabilir: yığını geri al
                        (self.derinlik, self.dongu_derinligi) = (derinlik.0, derinlik.1);
                        self.kapsamlar.truncate(derinlik.2);
                        self.tipler.truncate(derinlik.2);
                        if let Some(ad) = degisken {
                            self.ata_denetle(ad, hata_degeri(&e), *satir)?;
                        }
                        return self.blok(yakala);
                    }
                }
            }
            Deyim::Dondur { ifade, satir } => {
                if self.derinlik == 0 {
                    return Err(hata(
                        *satir,
                        "'döndür' yalnızca bir işlevin içinde kullanılabilir",
                    ));
                }
                let deger = match ifade {
                    Some(i) => self.degerlendir(i, *satir)?,
                    None => Deger::Yok,
                };
                return Ok(Akis::Dondur(deger));
            }
            Deyim::Kir { satir } => {
                if self.dongu_derinligi == 0 {
                    return Err(hata(
                        *satir,
                        "'kır' yalnızca bir döngünün içinde kullanılabilir",
                    ));
                }
                return Ok(Akis::Kir);
            }
            Deyim::Devam { satir } => {
                if self.dongu_derinligi == 0 {
                    return Err(hata(
                        *satir,
                        "'devam' yalnızca bir döngünün içinde kullanılabilir",
                    ));
                }
                return Ok(Akis::Devam);
            }
        }
        Ok(Akis::Normal)
    }

    fn kullan(&mut self, hedef: &Kullanim, satir: usize) -> Result<()> {
        if self.derinlik > 0 {
            return Err(hata(
                satir,
                "'kullan' işlev içinde kullanılamaz; dosyanın başına yazın",
            ));
        }
        match hedef {
            Kullanim::Modul(ad) => {
                let Some(modul) = modul::bul(&katla(ad)) else {
                    let mut mesaj = format!("Bilinmeyen modül '{ad}'");
                    match oneri(ad, modul::MODULLER.iter().copied()) {
                        Some(o) => mesaj.push_str(&format!(" — '{o}' mi demek istediniz?")),
                        None => mesaj.push_str(&format!(
                            " (modüller: {}; bir dosya için: kullan \"{ad}.turk\")",
                            modul::MODULLER.join(", ")
                        )),
                    }
                    return Err(calisma_hatasi(satir, mesaj));
                };
                self.ata_denetle(ad, Deger::Modul(modul), satir)?;
                Ok(())
            }
            Kullanim::Dosya(yol) => self.dosya_kullan(yol, satir),
        }
    }

    /// `kullan "x.turk"`: dosyanın işlevleri ve üst düzey değişkenleri bu
    /// betikte tanımlı olur. Her dosya bir kez yüklenir.
    fn dosya_kullan(&mut self, yol: &str, satir: usize) -> Result<()> {
        let tam = kullan_yolu(self.dizin.as_deref(), yol).ok_or_else(|| {
            TurkError::IOError(format!("Satır {satir}: kullan: '{yol}' bulunamadı"))
        })?;
        if let Some(i) = self.yigin.iter().position(|y| *y == tam) {
            let zincir: Vec<String> = self.yigin[i..]
                .iter()
                .chain(std::iter::once(&tam))
                .map(|y| dosya_adi(y))
                .collect();
            return Err(calisma_hatasi(
                satir,
                format!("Döngüsel içe aktarma: {}", zincir.join(" → ")),
            ));
        }
        if self.yuklenenler.contains(&tam) {
            return Ok(());
        }
        let goster = yol_gosterimi(&tam);
        let kaynak = std::fs::read_to_string(&tam).map_err(|e| {
            TurkError::IOError(format!("Satır {satir}: kullan: '{goster}' okunamadı: {e}"))
        })?;
        let deyimler = ayristir(&kaynak).map_err(|e| dosya_onekle(e, &goster))?;

        let dizin = std::mem::replace(&mut self.dizin, tam.parent().map(Path::to_path_buf));
        let dongu = std::mem::replace(&mut self.dongu_derinligi, 0);
        self.yigin.push(tam.clone());
        self.islevleri_kaydet(&deyimler);
        let sonuc = self.blok(&deyimler);
        self.yigin.pop();
        self.dongu_derinligi = dongu;
        self.dizin = dizin;
        match sonuc.map_err(|e| dosya_onekle(e, &goster))? {
            Akis::Normal | Akis::Dondur(_) => {}
            Akis::Kir | Akis::Devam => unreachable!("döngü dışı kır/devam çalışırken yakalanır"),
        }
        self.yuklenenler.insert(tam);
        Ok(())
    }

    /// `x: Tip = ...`: değişkenin bu kapsamdaki tipi. Aynı ad başka bir tiple
    /// yeniden tanımlanamaz.
    fn tip_tanimla(&mut self, ad: &str, tip: &Tip, satir: usize) -> Result<()> {
        if let Some(m) = self.tip_bilinmeyen(tip) {
            return Err(tip_hatasi(satir, m));
        }
        let tipler = self.tipler.last_mut().expect("en az bir kapsam");
        match tipler.get(ad) {
            Some(eski) if eski != tip => Err(tip_hatasi(
                satir,
                format!("'{ad}' zaten {eski} olarak tanımlı; {tip} olarak yeniden tanımlanamaz"),
            )),
            _ => {
                tipler.insert(ad.to_string(), tip.clone());
                Ok(())
            }
        }
    }

    /// Değişkene atar; tipi yazılarak tanımlandıysa değer o tipe uymalı.
    /// `l = l.ekle(x)`: liste yerel kapsamdaysa ve tipi yazılmamışsa kopyalamadan sonuna
    /// ekler. Sonuç normal yolla aynıdır; değerler değişmez olduğundan eski yol her
    /// eklemede bütün listeyi kopyalıyordu (döngüde O(n²)). Uygulanamazsa `false`.
    fn yerinde_ekle(&mut self, ad: &str, ifade: &Ifade, satir: usize) -> Result<bool> {
        let Ifade::Yontem {
            nesne,
            ad: yontem_adi,
            argumanlar,
            adlandirilmis,
        } = ifade
        else {
            return Ok(false);
        };
        let uygun = adlandirilmis.is_empty()
            && argumanlar.len() == 1
            && matches!(nesne.as_ref(), Ifade::Degisken(n) if n == ad)
            && katla(yontem_adi) == "ekle"
            && !self.tipler.last().is_some_and(|k| k.contains_key(ad))
            && matches!(
                self.kapsamlar.last().and_then(|k| k.get(ad)),
                Some(Deger::Liste(_))
            );
        if !uygun {
            return Ok(false);
        }
        let deger = self.degerlendir(&argumanlar[0], satir)?;
        match self.kapsamlar.last_mut().and_then(|k| k.get_mut(ad)) {
            Some(Deger::Liste(l)) => {
                l.push(deger);
                Ok(true)
            }
            // Argüman değerlendirilirken değişken değiştiyse normal yöntem çağrısı
            // (argümanı ikinci kez değerlendirmeden)
            _ => {
                let nesne_degeri = self.degerlendir(nesne, satir)?;
                let sonuc = yontem(nesne_degeri, yontem_adi, vec![deger], satir)?;
                self.ata_denetle(ad, sonuc, satir)?;
                Ok(true)
            }
        }
    }

    fn ata_denetle(&mut self, ad: &str, deger: Deger, satir: usize) -> Result<()> {
        if let Some(t) = self.tipler.last().and_then(|k| k.get(ad)) {
            if !t.uyar(&deger) {
                return Err(tip_hatasi(
                    satir,
                    format!(
                        "'{ad}' {t} tipinde; {} değeri atanamaz ({})",
                        Tip::degerin(&deger),
                        kisa(&deger)
                    ),
                ));
            }
        }
        self.ata(ad, deger);
        Ok(())
    }

    fn ata(&mut self, ad: &str, deger: Deger) {
        // İşlev içindeysek yerel kapsam; değişken dış kapsamda zaten varsa ona yazılmaz
        // (işlevler yalnızca kendi yerel değişkenlerini değiştirir).
        self.kapsamlar
            .last_mut()
            .expect("en az bir kapsam")
            .insert(ad.to_string(), deger);
    }

    fn oku(&self, ad: &str) -> Option<&Deger> {
        let yerel = self.kapsamlar.last().and_then(|k| k.get(ad));
        yerel.or_else(|| self.kapsamlar.first().and_then(|k| k.get(ad)))
    }

    fn bilinen_adlar(&self) -> Vec<String> {
        let mut adlar: Vec<String> = self
            .kapsamlar
            .iter()
            .flat_map(|k| k.keys().cloned())
            .collect();
        adlar.extend(self.islevler.values().map(|i| i.ad.clone()));
        adlar.extend(YERLESIK_ISLEVLER.iter().map(|s| s.to_string()));
        adlar.extend(DSL_KOMUTLARI.iter().map(|s| s.to_string()));
        adlar
    }

    fn degerlendir(&mut self, ifade: &Ifade, satir: usize) -> Result<Deger> {
        self.yigin_denetle(satir)?;
        Ok(match ifade {
            Ifade::Sabit(d) => d.clone(),
            Ifade::Liste(ogeler) => Deger::Liste(
                ogeler
                    .iter()
                    .map(|o| self.degerlendir(o, satir))
                    .collect::<Result<_>>()?,
            ),
            Ifade::Degisken(ad) => match self.oku(ad) {
                Some(d) => d.clone(),
                None => {
                    let adlar = self.bilinen_adlar();
                    let mut mesaj = format!("Tanımsız değişken '{ad}'");
                    if let Some(m) = modul::bul(&katla(ad)) {
                        mesaj.push_str(&format!(" — modül için önce 'kullan {m}' yazın"));
                    } else if let Some(o) = oneri(ad, adlar.iter().map(String::as_str)) {
                        mesaj.push_str(&format!(" — '{o}' mi demek istediniz?"));
                    }
                    return Err(calisma_hatasi(satir, mesaj));
                }
            },
            Ifade::Degil(i) => Deger::Mantiksal(!self.degerlendir(i, satir)?.dogru_mu()),
            Ifade::Eksi(i) => Deger::Sayi(-self.degerlendir(i, satir)?.sayi("eksi")?),
            Ifade::Ikili(Islec::Ve, a, b) => {
                let sol = self.degerlendir(a, satir)?;
                if !sol.dogru_mu() {
                    Deger::Mantiksal(false)
                } else {
                    Deger::Mantiksal(self.degerlendir(b, satir)?.dogru_mu())
                }
            }
            Ifade::Ikili(Islec::Veya, a, b) => {
                let sol = self.degerlendir(a, satir)?;
                if sol.dogru_mu() {
                    Deger::Mantiksal(true)
                } else {
                    Deger::Mantiksal(self.degerlendir(b, satir)?.dogru_mu())
                }
            }
            Ifade::Ikili(islec, a, b) => {
                let sol = self.degerlendir(a, satir)?;
                let sag = self.degerlendir(b, satir)?;
                ikili_islem(*islec, sol, sag).map_err(|e| satirla(satir, e))?
            }
            Ifade::Sozluk(ciftler) => {
                let mut sozluk: Vec<(String, Deger)> = Vec::with_capacity(ciftler.len());
                for (a, d) in ciftler {
                    let anahtar = match self.degerlendir(a, satir)? {
                        Deger::Metin(m) => m,
                        diger => {
                            return Err(tip_hatasi(
                                satir,
                                format!(
                                    "Sözlük anahtarı metin olmalı, {} geldi ({diger})",
                                    diger.tur_adi()
                                ),
                            ))
                        }
                    };
                    let deger = self.degerlendir(d, satir)?;
                    match sozluk.iter_mut().find(|(k, _)| *k == anahtar) {
                        Some(cift) => cift.1 = deger,
                        None => sozluk.push((anahtar, deger)),
                    }
                }
                Deger::Sozluk(sozluk)
            }
            Ifade::Demet(ogeler) => Deger::Demet(
                ogeler
                    .iter()
                    .map(|o| self.degerlendir(o, satir))
                    .collect::<Result<_>>()?,
            ),
            Ifade::Uye(n, ad) => {
                if self.katman_ad_alani_mi(n) {
                    return Err(tip_hatasi(
                        satir,
                        format!("Katman.{ad} bir katman kurucusu; Katman.{ad}(...) yazın"),
                    ));
                }
                // Değişkendeki değeri kopyalamadan oku (`ayar.epoch` bütün sözlüğü kopyalıyordu).
                let hesaplanan;
                let n: &Deger = match n.as_ref() {
                    Ifade::Degisken(a) if self.oku(a).is_some() => {
                        self.oku(a).expect("değişken az önce bulundu")
                    }
                    _ => {
                        hesaplanan = self.degerlendir(n, satir)?;
                        &hesaplanan
                    }
                };
                if let Deger::Modul(m) = n {
                    return modul::sabit(m, ad, satir);
                }
                if let Deger::Yapi(y) = n {
                    let tanim = &y.0.tanim;
                    return match tanim.alan_sirasi(ad) {
                        Some(i) => Ok(y.0.degerler.borrow()[i].clone()),
                        None if tanim.yontem(ad).is_some() => Err(tip_hatasi(
                            satir,
                            format!("'{ad}' bir yöntem; çağırmak için {ad}(...) yazın"),
                        )),
                        None => Err(bilinmeyen_uye(tanim, ad, satir)),
                    };
                }
                match nesne::uye(n, ad, satir) {
                    Some(sonuc) => sonuc?,
                    None => uye(n, ad, satir)?,
                }
            }
            Ifade::Yontem {
                nesne,
                ad,
                argumanlar,
                adlandirilmis,
            } => {
                if self.katman_ad_alani_mi(nesne) {
                    let a = self.argumanlari_hesapla(argumanlar, adlandirilmis, satir)?;
                    return Ok(nesne::katman_kur(ad, a));
                }
                let nesne = self.degerlendir(nesne, satir)?;
                let degerler = argumanlar
                    .iter()
                    .map(|a| self.degerlendir(a, satir))
                    .collect::<Result<Vec<_>>>()?;
                if let Deger::Model(m) = &nesne {
                    let adli = adlandirilmis
                        .iter()
                        .map(|(k, i)| Ok((k.clone(), self.degerlendir(i, satir)?)))
                        .collect::<Result<Vec<_>>>()?;
                    let kontrol = self.kontrol;
                    (self.gozlemci)(BetikOlay::KomutBasliyor {
                        satir,
                        kaynak: &format!("model.{ad}(...)"),
                    });
                    self.ozet.komut_sayisi += 1;
                    return nesne::model_yontemi(self.dil, m, ad, &degerler, &adli, satir, kontrol);
                }
                if let Some((a, _)) = adlandirilmis.first() {
                    return Err(tip_hatasi(
                        satir,
                        format!("'{ad}' yöntemi adlandırılmış argüman almaz ('{a}')"),
                    ));
                }
                if let Deger::Yapi(y) = &nesne {
                    let tanim = Rc::clone(&y.0.tanim);
                    let Some(islev) = tanim.yontem(ad).cloned() else {
                        if tanim.alan_sirasi(ad).is_some() {
                            return Err(tip_hatasi(
                                satir,
                                format!("'{ad}' bir alan, yöntem değil; {}.{ad} yazın", tanim.ad),
                            ));
                        }
                        return Err(bilinmeyen_uye(&tanim, ad, satir));
                    };
                    let gorunen = format!("{}.{}", tanim.ad, islev.ad);
                    return self.islev_cagir(&islev, &gorunen, degerler, Some(nesne), satir);
                }
                if let Deger::Modul(m) = nesne {
                    return modul::cagir(m, ad, degerler, satir, self.kontrol);
                }
                yontem(nesne, ad, degerler, satir)?
            }
            Ifade::Indeks(liste, indeks) => {
                // Değişkendeki listeyi kopyalamadan indeksle: `l[i]` eskiden bütün
                // listeyi kopyalıyordu (döngüde O(n²)).
                if let Ifade::Degisken(ad) = liste.as_ref() {
                    if self.oku(ad).is_some() {
                        let indeks = self.degerlendir(indeks, satir)?;
                        let liste = self.oku(ad).expect("değişken az önce bulundu");
                        return indeksle(liste, &indeks, satir);
                    }
                }
                let liste = self.degerlendir(liste, satir)?;
                let indeks = self.degerlendir(indeks, satir)?;
                indeksle(&liste, &indeks, satir)?
            }
            Ifade::Dsl {
                ad,
                ham,
                argumanlar,
            } => {
                let deger = self.dsl_calistir(ad, ham, argumanlar.as_deref(), satir, None)?;
                if ad == "veri_yukle" {
                    // `veri = veri_yukle(...)`: yüklenen veri bir değer olur
                    return Ok(nesne::veri_degeri(self.dil, Some(&Arg::Metin(ham.clone()))));
                }
                Deger::from(&deger)
            }
            Ifade::Cagri {
                ad,
                argumanlar,
                adlandirilmis,
            } => {
                let katli = katla(ad);
                if let Some(tanim) = self.yapilar.get(&katli).cloned() {
                    return self.yapi_kur(&tanim, argumanlar, adlandirilmis, satir);
                }
                if !self.islevler.contains_key(&katli) {
                    if katli == "model" {
                        if let Some((a, _)) = adlandirilmis.first() {
                            return Err(tip_hatasi(
                                satir,
                                format!("Model(...) adlandırılmış argüman almaz ('{a}')"),
                            ));
                        }
                        let katmanlar = argumanlar
                            .iter()
                            .map(|a| self.degerlendir(a, satir))
                            .collect::<Result<Vec<_>>>()?;
                        return nesne::model_kur(&katmanlar, satir);
                    }
                    if nesne::OPTIMIZERLER.contains(&katli.as_str()) {
                        let a = self.argumanlari_hesapla(argumanlar, adlandirilmis, satir)?;
                        return Ok(nesne::optimizer_kur(ad, a).expect("optimizer adı"));
                    }
                }
                let degerler = argumanlar
                    .iter()
                    .map(|a| self.degerlendir(a, satir))
                    .collect::<Result<Vec<_>>>()?;
                if let Some((a, _)) = adlandirilmis.first() {
                    return Err(tip_hatasi(
                        satir,
                        format!("'{ad}' adlandırılmış argüman almaz ('{a}')"),
                    ));
                }
                self.cagir(ad, degerler, satir)?
            }
        })
    }

    /// `Katman` tanımsız bir ad olarak mı kullanılıyor (`Katman.Yogun(...)`)?
    fn katman_ad_alani_mi(&self, ifade: &Ifade) -> bool {
        matches!(ifade, Ifade::Degisken(ad) if katla(ad) == "katman" && self.oku(ad).is_none())
    }

    /// Kurucu argümanları (`Katman.Yogun(64, aktivasyon="relu")`, `Adam(0.001)`).
    fn argumanlari_hesapla(
        &mut self,
        konumsal: &[Ifade],
        adlandirilmis: &[(String, Ifade)],
        satir: usize,
    ) -> Result<Argumanlar> {
        let mut a = Argumanlar::default();
        for i in konumsal {
            a.konumsal.push(self.arg_degerlendir(i, satir)?);
        }
        for (k, i) in adlandirilmis {
            a.adlandirilmis
                .push((katla(k), self.arg_degerlendir(i, satir)?));
        }
        Ok(a)
    }

    fn cagir(&mut self, ad: &str, argumanlar: Vec<Deger>, satir: usize) -> Result<Deger> {
        let katli = katla(ad);
        if let Some(islev) = self.islevler.get(&katli).cloned() {
            return self.islev_cagir(&islev, &islev.ad, argumanlar, None, satir);
        }
        yerlesik(&katli, argumanlar, satir, &mut *self.gozlemci).unwrap_or_else(|| {
            let adlar = self.bilinen_adlar();
            let mut mesaj = format!("Bilinmeyen işlev '{ad}'");
            if let Some(o) = oneri(ad, adlar.iter().map(String::as_str)) {
                mesaj.push_str(&format!(" — '{o}' mi demek istediniz?"));
            }
            Err(calisma_hatasi(satir, mesaj))
        })
    }

    /// Kullanıcı işlevini (ya da `bu` ile bir yapı yöntemini) çağırır.
    /// `gorunen`: mesajlardaki adı (`f`, `Nokta.tasi`).
    fn islev_cagir(
        &mut self,
        islev: &Islev,
        gorunen: &str,
        argumanlar: Vec<Deger>,
        bu: Option<Deger>,
        satir: usize,
    ) -> Result<Deger> {
        if islev.parametreler.len() != argumanlar.len() {
            return Err(tip_hatasi(
                satir,
                format!(
                    "'{}' {} argüman bekliyor, {} verildi",
                    gorunen,
                    islev.parametreler.len(),
                    argumanlar.len()
                ),
            ));
        }
        if self.derinlik >= AZAMI_DERINLIK {
            return Err(calisma_hatasi(
                satir,
                format!("Çok derin işlev çağrısı (>{AZAMI_DERINLIK}) — sonsuz özyineleme?"),
            ));
        }
        let mut yerel_tipler = HashMap::default();
        for ((p, t), d) in islev
            .parametreler
            .iter()
            .zip(&islev.parametre_tipleri)
            .zip(&argumanlar)
        {
            let Some(t) = t else { continue };
            if let Some(m) = self.tip_bilinmeyen(t) {
                return Err(tip_hatasi(satir, m));
            }
            if !t.uyar(d) {
                return Err(tip_hatasi(
                    satir,
                    format!(
                        "'{}' işlevinin '{p}' parametresi {t} bekliyor, {} verildi ({})",
                        gorunen,
                        Tip::degerin(d),
                        kisa(d)
                    ),
                ));
            }
            yerel_tipler.insert(p.clone(), t.clone());
        }
        let mut yerel: HashMap<String, Deger> =
            islev.parametreler.iter().cloned().zip(argumanlar).collect();
        if let Some(bu) = bu {
            yerel.insert("bu".to_string(), bu);
        }
        self.kapsamlar.push(yerel);
        self.tipler.push(yerel_tipler);
        self.derinlik += 1;
        let dongu = std::mem::replace(&mut self.dongu_derinligi, 0);
        let sonuc = self.blok(&islev.govde);
        self.dongu_derinligi = dongu;
        self.derinlik -= 1;
        self.kapsamlar.pop();
        self.tipler.pop();
        let deger = match sonuc? {
            Akis::Dondur(d) => d,
            _ => Deger::Yok,
        };
        if let Some(t) = &islev.donus {
            if let Some(m) = self.tip_bilinmeyen(t) {
                return Err(tip_hatasi(satir, m));
            }
            if !t.uyar(&deger) {
                return Err(tip_hatasi(
                    satir,
                    format!(
                        "'{}' işlevi {t} döndürmeli, {} döndürdü ({})",
                        gorunen,
                        Tip::degerin(&deger),
                        kisa(&deger)
                    ),
                ));
            }
        }
        Ok(deger)
    }

    /// `Nokta(3, 4)` ya da `Nokta(x=3, y=4)`: alanlar sırayla ya da adıyla,
    /// verilmeyenler varsayılan değerinden.
    fn yapi_kur(
        &mut self,
        tanim: &Rc<YapiTanimi>,
        argumanlar: &[Ifade],
        adlandirilmis: &[(String, Ifade)],
        satir: usize,
    ) -> Result<Deger> {
        let n = tanim.alanlar.len();
        if argumanlar.len() > n {
            return Err(tip_hatasi(
                satir,
                format!(
                    "'{}' en çok {n} alan alır, {} verildi",
                    tanim.ad,
                    argumanlar.len()
                ),
            ));
        }
        let mut degerler: Vec<Option<Deger>> = vec![None; n];
        for (i, a) in argumanlar.iter().enumerate() {
            degerler[i] = Some(self.degerlendir(a, satir)?);
        }
        for (ad, a) in adlandirilmis {
            let Some(i) = tanim.alan_sirasi(ad) else {
                return Err(bilinmeyen_uye(tanim, ad, satir));
            };
            if degerler[i].is_some() {
                return Err(tip_hatasi(
                    satir,
                    format!(
                        "'{}' yapısının '{}' alanı iki kez verildi",
                        tanim.ad, tanim.alanlar[i].ad
                    ),
                ));
            }
            degerler[i] = Some(self.degerlendir(a, satir)?);
        }
        let mut sonuc = Vec::with_capacity(n);
        for (i, d) in degerler.into_iter().enumerate() {
            let alan = &tanim.alanlar[i];
            let d = match (d, &alan.varsayilan) {
                (Some(d), _) => d,
                (None, Some(v)) => {
                    // Varsayılan bir kurucuyu yeniden çağırabilir (`yapı A { b = A() }`):
                    // işlev çağrısı gibi derinliği sayılır
                    if self.derinlik >= AZAMI_DERINLIK {
                        return Err(calisma_hatasi(
                            satir,
                            format!(
                                "Çok derin yapı kurulumu (>{AZAMI_DERINLIK}) — '{}' varsayılanı kendini mi kuruyor?",
                                tanim.ad
                            ),
                        ));
                    }
                    // Varsayılan, işlev gövdesi gibi yeni bir kapsamda hesaplanır
                    self.kapsamlar.push(HashMap::default());
                    self.tipler.push(HashMap::default());
                    self.derinlik += 1;
                    let d = self.degerlendir(v, satir);
                    self.derinlik -= 1;
                    self.kapsamlar.pop();
                    self.tipler.pop();
                    d?
                }
                (None, None) => {
                    return Err(tip_hatasi(
                        satir,
                        format!("'{}' yapısının '{}' alanı verilmedi", tanim.ad, alan.ad),
                    ))
                }
            };
            self.alan_denetle(tanim, i, &d, satir)?;
            sonuc.push(d);
        }
        Ok(Deger::Yapi(YapiNesnesi(Rc::new(YapiIci {
            tanim: Rc::clone(tanim),
            degerler: std::cell::RefCell::new(sonuc),
        }))))
    }

    /// Alana verilen değer alanın yazılan tipine uyuyor mu?
    fn alan_denetle(&self, tanim: &YapiTanimi, i: usize, d: &Deger, satir: usize) -> Result<()> {
        let alan = &tanim.alanlar[i];
        let Some(t) = &alan.tip else { return Ok(()) };
        if let Some(m) = self.tip_bilinmeyen(t) {
            return Err(tip_hatasi(
                satir,
                format!("'{}.{}': {m}", tanim.ad, alan.ad),
            ));
        }
        if t.uyar(d) {
            return Ok(());
        }
        Err(tip_hatasi(
            satir,
            format!(
                "'{}.{}' {t} tipinde; {} değeri atanamaz ({})",
                tanim.ad,
                alan.ad,
                Tip::degerin(d),
                kisa(d)
            ),
        ))
    }

    /// Model komutunu çalıştırır: argümanlar betik değerleri olarak hesaplanır
    /// ve metne çevrilmeden [`TurkDil::argumanli_komut`]'a iletilir.
    fn dsl_calistir(
        &mut self,
        ad: &str,
        ham: &str,
        ayrik: Option<&DslArgumanlari>,
        satir: usize,
        kaynak: Option<&str>,
    ) -> Result<Value> {
        // Değer olarak hesaplanamayan bir argüman varsa (`kaydet(model.json)` gibi
        // tırnaksız yol) eski metin yolu kullanılır.
        let ayrik = ayrik.filter(|(konumsal, adlandirilmis)| {
            konumsal
                .iter()
                .chain(adlandirilmis.iter().map(|(_, i)| i))
                .all(|i| self.arg_uygun(i))
        });
        let argumanlar = match ayrik {
            Some((konumsal, adlandirilmis)) => {
                let mut a = Argumanlar::default();
                for i in konumsal {
                    a.konumsal.push(self.arg_degerlendir(i, satir)?);
                }
                for (k, i) in adlandirilmis {
                    a.adlandirilmis
                        .push((k.to_lowercase(), self.arg_degerlendir(i, satir)?));
                }
                a
            }
            // İfadeye uymayan eski biçim: değişkenler metnin içine yerleştirilir
            None => Argumanlar::metinden(&self.argumanlari_yerlestir(ham, satir)?),
        };
        let komut;
        let kaynak = match kaynak {
            Some(k) => k,
            None => {
                komut = format!("{ad}({})", argumanlar.kaynak());
                &komut
            }
        };
        (self.gozlemci)(BetikOlay::KomutBasliyor { satir, kaynak });
        self.ozet.komut_sayisi += 1;
        self.dil
            .argumanli_komut(ad, &argumanlar, satir, self.kontrol)
    }

    /// [`Self::arg_degerlendir`] bu ifadeyi hata vermeden çevirebilir mi?
    fn arg_uygun(&self, ifade: &Ifade) -> bool {
        match ifade {
            Ifade::Degisken(_) => true,
            Ifade::Cagri {
                ad,
                argumanlar,
                adlandirilmis,
            } if !self.islevler.contains_key(&katla(ad))
                && !YERLESIK_ISLEVLER.contains(&katla(ad).as_str()) =>
            {
                argumanlar
                    .iter()
                    .chain(adlandirilmis.iter().map(|(_, i)| i))
                    .all(|i| self.arg_uygun(i))
            }
            Ifade::Liste(l) => l.iter().all(|i| self.arg_uygun(i)),
            diger => self.tanimli(diger),
        }
    }

    /// İfadedeki bütün değişkenler tanımlı mı? (Çağrılar ve yöntemler dahil.)
    fn tanimli(&self, ifade: &Ifade) -> bool {
        match ifade {
            Ifade::Sabit(_) => true,
            Ifade::Degisken(ad) => self.oku(ad).is_some(),
            Ifade::Liste(l) | Ifade::Demet(l) => l.iter().all(|o| self.tanimli(o)),
            Ifade::Sozluk(c) => c.iter().all(|(a, d)| self.tanimli(a) && self.tanimli(d)),
            Ifade::Degil(i) | Ifade::Eksi(i) => self.tanimli(i),
            Ifade::Ikili(_, a, b) | Ifade::Indeks(a, b) => self.tanimli(a) && self.tanimli(b),
            Ifade::Uye(n, _) => self.katman_ad_alani_mi(n) || self.tanimli(n),
            Ifade::Cagri {
                argumanlar,
                adlandirilmis,
                ..
            }
            | Ifade::Yontem {
                argumanlar,
                adlandirilmis,
                ..
            } => {
                let nesne_tamam = match ifade {
                    Ifade::Yontem { nesne, .. } => {
                        self.katman_ad_alani_mi(nesne) || self.tanimli(nesne)
                    }
                    _ => true,
                };
                nesne_tamam
                    && argumanlar
                        .iter()
                        .chain(adlandirilmis.iter().map(|(_, i)| i))
                        .all(|i| self.tanimli(i))
            }
            Ifade::Dsl { .. } => true,
        }
    }

    /// Model komutu argümanı: tanımsız adlar (`relu`, `mse`) ve tanınmayan
    /// çağrılar (`yogun(2, n, "relu")`, `adam(oran)`) olduğu gibi kalır;
    /// geri kalanı betik değeri olarak hesaplanır.
    fn arg_degerlendir(&mut self, ifade: &Ifade, satir: usize) -> Result<Arg> {
        match ifade {
            Ifade::Degisken(ad) if self.oku(ad).is_none() => Ok(Arg::Ad(ad.clone())),
            Ifade::Cagri {
                ad,
                argumanlar,
                adlandirilmis,
            } if !self.islevler.contains_key(&katla(ad))
                && !YERLESIK_ISLEVLER.contains(&katla(ad).as_str()) =>
            {
                let mut a = Argumanlar::default();
                for i in argumanlar {
                    a.konumsal.push(self.arg_degerlendir(i, satir)?);
                }
                for (k, i) in adlandirilmis {
                    a.adlandirilmis
                        .push((k.to_lowercase(), self.arg_degerlendir(i, satir)?));
                }
                Ok(Arg::Cagri(ad.to_lowercase(), a))
            }
            Ifade::Liste(l) => Ok(Arg::Liste(
                l.iter()
                    .map(|o| self.arg_degerlendir(o, satir))
                    .collect::<Result<_>>()?,
            )),
            diger => {
                let d = self.degerlendir(diger, satir)?;
                deger_arg(&d).map_err(|m| tip_hatasi(satir, m))
            }
        }
    }

    /// Her üst düzey argüman için: bir betik ifadesi olarak hesaplanabiliyorsa
    /// (`epoch * 2`, `oran`, `[[x, 1]]`) değeriyle değiştirilir; değilse
    /// (`yogun(2, n, "relu")`, `adam(oran)`) içindeki tanımlı değişken adları
    /// yerine konur.
    fn argumanlari_yerlestir(&mut self, ham: &str, satir: usize) -> Result<String> {
        let mut parcalar = Vec::new();
        for parca in ust_duzey_parcalar(ham) {
            let parca = parca.trim();
            let (anahtar, deger) = match anahtar_deger(parca) {
                Some((a, d)) => (Some(a), d),
                None => (None, parca),
            };
            let yeni = match ayristirici::ifade_ayristir(deger) {
                Ok(ifade) if self.hesaplanabilir(&ifade) => {
                    self.degerlendir(&ifade, satir)?.dsl_metni()
                }
                _ => self.adlari_yerlestir(deger),
            };
            parcalar.push(match anahtar {
                Some(a) => format!("{a}={yeni}"),
                None => yeni,
            });
        }
        Ok(parcalar.join(", "))
    }

    /// İfade yalnızca sabitlerden ve tanımlı değişkenlerden mi oluşuyor?
    fn hesaplanabilir(&self, ifade: &Ifade) -> bool {
        match ifade {
            Ifade::Sabit(_) => true,
            Ifade::Degisken(ad) => self.oku(ad).is_some(),
            Ifade::Liste(l) | Ifade::Demet(l) => l.iter().all(|o| self.hesaplanabilir(o)),
            Ifade::Sozluk(c) => c
                .iter()
                .all(|(a, d)| self.hesaplanabilir(a) && self.hesaplanabilir(d)),
            Ifade::Uye(n, _) => self.hesaplanabilir(n),
            Ifade::Degil(i) | Ifade::Eksi(i) => self.hesaplanabilir(i),
            Ifade::Ikili(_, a, b) | Ifade::Indeks(a, b) => {
                self.hesaplanabilir(a) && self.hesaplanabilir(b)
            }
            Ifade::Cagri { .. } | Ifade::Dsl { .. } | Ifade::Yontem { .. } => false,
        }
    }

    /// Tırnak dışındaki, işlev adı ya da anahtar olmayan tanımlı değişken adlarını
    /// değerleriyle değiştirir.
    fn adlari_yerlestir(&self, metin: &str) -> String {
        let mut sonuc = String::with_capacity(metin.len());
        let mut kalan = metin;
        let mut tirnak: Option<char> = None;
        while let Some(c) = kalan.chars().next() {
            if let Some(t) = tirnak {
                sonuc.push(c);
                kalan = &kalan[c.len_utf8()..];
                if c == '\\' {
                    if let Some(n) = kalan.chars().next() {
                        sonuc.push(n);
                        kalan = &kalan[n.len_utf8()..];
                    }
                } else if c == t {
                    tirnak = None;
                }
                continue;
            }
            if c == '"' || c == '\'' {
                tirnak = Some(c);
                sonuc.push(c);
                kalan = &kalan[1..];
                continue;
            }
            if ad_karakteri_mi(c, true) {
                let (ad, sonra) = bastaki_ad(kalan).expect("ad karakteri");
                let sonra_ilk = sonra.trim_start();
                let islev_adi = sonra_ilk.starts_with('(');
                let anahtar = (sonra_ilk.starts_with('=') && !sonra_ilk.starts_with("=="))
                    || sonra_ilk.starts_with(':');
                match self.oku(ad) {
                    Some(d) if !islev_adi && !anahtar => sonuc.push_str(&d.dsl_metni()),
                    _ => sonuc.push_str(ad),
                }
                kalan = sonra;
                continue;
            }
            if c.is_ascii_digit() {
                // `1e5` gibi sayıların içindeki harfleri ad sanma
                let son = kalan
                    .char_indices()
                    .find(|&(_, ch)| !(ch.is_ascii_alphanumeric() || ch == '.'))
                    .map(|(i, _)| i)
                    .unwrap_or(kalan.len());
                sonuc.push_str(&kalan[..son]);
                kalan = &kalan[son..];
                continue;
            }
            sonuc.push(c);
            kalan = &kalan[c.len_utf8()..];
        }
        sonuc
    }
}

/// `kullan "yol"` hangi dosyayı gösteriyor? Göreli yol `dizin`e göredir;
/// uzantısız yazıldıysa `.turk` / `.türk` denenir. Bulunamazsa `None`.
fn kullan_yolu(dizin: Option<&Path>, yol: &str) -> Option<PathBuf> {
    let goreli = Path::new(yol);
    let aday = match dizin {
        Some(d) if goreli.is_relative() => d.join(goreli),
        _ => goreli.to_path_buf(),
    };
    let uzantisiz = aday.extension().is_none();
    let bulunan = std::iter::once(aday.clone())
        .chain(
            uzantisiz
                .then(|| ["turk", "türk"].map(|u| aday.with_extension(u)))
                .into_iter()
                .flatten(),
        )
        .find(|y| y.is_file())?;
    Some(std::fs::canonicalize(&bulunan).unwrap_or(bulunan))
}

/// Mesajlarda gösterilecek yol: mümkünse çalışma dizinine göre.
fn yol_gosterimi(tam: &Path) -> String {
    std::env::current_dir()
        .ok()
        .and_then(|c| tam.strip_prefix(c).ok().map(Path::to_path_buf))
        .unwrap_or_else(|| tam.to_path_buf())
        .display()
        .to_string()
}

fn dosya_adi(yol: &Path) -> String {
    yol.file_name()
        .map(|a| a.to_string_lossy().into_owned())
        .unwrap_or_else(|| yol.display().to_string())
}

/// İçe aktarılan dosyadaki hata: hangi dosyada olduğu, konum içeren her satırın
/// başına yazılır (`[yol/x.turk] Satır 3: ...`). İç içe içe aktarmada en içteki
/// dosya kalır.
fn dosya_onekle(e: TurkError, yol: &str) -> TurkError {
    e.mesaji_degistir(|m| satirlara_onekle(&m, yol))
}

fn satirlara_onekle(m: &str, yol: &str) -> String {
    m.lines()
        .map(|s| {
            let govde = s.trim_start();
            if govde.starts_with("Satır ") {
                format!("{}[{yol}] {govde}", &s[..s.len() - govde.len()])
            } else {
                s.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Betik değeri → model komutu argümanı.
fn deger_arg(d: &Deger) -> std::result::Result<Arg, String> {
    Ok(match d {
        Deger::Sayi(n) => Arg::Sayi(*n),
        Deger::Metin(m) => Arg::Metin(m.clone()),
        Deger::Mantiksal(b) => Arg::Mantiksal(*b),
        Deger::Liste(l) | Deger::Demet(l) => Arg::Liste(
            l.iter()
                .map(deger_arg)
                .collect::<std::result::Result<_, _>>()?,
        ),
        Deger::Yok => Arg::Yok,
        Deger::Katman(k) => Arg::Cagri(katla(&k.ad), k.argumanlar.clone()),
        Deger::Optimizer(o) => Arg::Cagri(katla(&o.ad), o.argumanlar.clone()),
        Deger::Sozluk(_) => return Err("Model komutuna sözlük verilemez".into()),
        Deger::Yapi(y) => return Err(format!("Model komutuna {} yapısı verilemez", y.ad())),
        Deger::Model(_) | Deger::Veri(_) | Deger::Modul(_) => {
            return Err(format!(
                "Bu komuta {} değeri verilemez; yöntemini kullanın (ör. model.egit(veri))",
                d.tur_adi()
            ))
        }
    })
}

/// `p.z`: yapıda olmayan alan ya da yöntem (öneriyle).
fn bilinmeyen_uye(tanim: &YapiTanimi, ad: &str, satir: usize) -> TurkError {
    tip_hatasi(satir, bilinmeyen_uye_metni(tanim, ad))
}

fn bilinmeyen_uye_metni(tanim: &YapiTanimi, ad: &str) -> String {
    let mut m = format!("'{}' yapısında '{ad}' adlı alan ya da yöntem yok", tanim.ad);
    if let Some(o) = oneri(ad, tanim.uye_adlari()) {
        m.push_str(&format!(" — '{o}' mi demek istediniz?"));
    }
    m
}

/// Hata mesajları için değerin kısa gösterimi.
fn kisa(d: &Deger) -> String {
    let m = match d {
        Deger::Metin(m) => tirnakla(m),
        diger => diger.to_string(),
    };
    if m.chars().count() > 40 {
        format!("{}…", m.chars().take(40).collect::<String>())
    } else {
        m
    }
}

fn ifade_satiri(govde: &[Deyim]) -> Option<usize> {
    govde.iter().find_map(|d| match d {
        Deyim::Atama { satir, .. }
        | Deyim::Ifade { satir, .. }
        | Deyim::HamDsl { satir, .. }
        | Deyim::Her { satir, .. }
        | Deyim::Tekrarla { satir, .. }
        | Deyim::Dondur { satir, .. }
        | Deyim::Kir { satir }
        | Deyim::Devam { satir }
        | Deyim::Dene { satir, .. }
        | Deyim::Kullan { satir, .. } => Some(*satir),
        _ => None,
    })
}

fn satirla(satir: usize, e: TurkError) -> TurkError {
    match e {
        TurkError::TypeError(m) => TurkError::TypeError(format!("Satır {satir}: {m}")),
        TurkError::ValueError(m) => TurkError::ValueError(format!("Satır {satir}: {m}")),
        diger => diger,
    }
}

/// Parantez/köşeli parantez/tırnak dışındaki virgüllerden böler.
fn ust_duzey_parcalar(metin: &str) -> Vec<&str> {
    if metin.trim().is_empty() {
        return Vec::new();
    }
    let mut parcalar = Vec::new();
    let mut derinlik = 0i32;
    let mut tirnak: Option<char> = None;
    let mut bas = 0;
    for (i, c) in metin.char_indices() {
        match (tirnak, c) {
            (Some(t), _) if c == t => tirnak = None,
            (Some(_), _) => {}
            (None, '"') | (None, '\'') => tirnak = Some(c),
            (None, '(') | (None, '[') => derinlik += 1,
            (None, ')') | (None, ']') => derinlik -= 1,
            (None, ',') if derinlik == 0 => {
                parcalar.push(&metin[bas..i]);
                bas = i + 1;
            }
            _ => {}
        }
    }
    parcalar.push(&metin[bas..]);
    parcalar
}

/// `anahtar=deger` ya da `anahtar: deger` (anahtar bir ad olmalı).
fn anahtar_deger(parca: &str) -> Option<(&str, &str)> {
    let (ad, sonra) = bastaki_ad(parca)?;
    let sonra = sonra.trim_start();
    if (sonra.starts_with('=') && !sonra.starts_with("==")) || sonra.starts_with(':') {
        Some((ad, sonra[1..].trim()))
    } else {
        None
    }
}

fn ikili_islem(islec: Islec, sol: Deger, sag: Deger) -> Result<Deger> {
    use Deger::*;
    Ok(match (islec, sol, sag) {
        (Islec::Topla, Sayi(a), Sayi(b)) => Sayi(a + b),
        (Islec::Topla, Metin(a), b) => Metin(format!("{a}{b}")),
        (Islec::Topla, a, Metin(b)) => Metin(format!("{a}{b}")),
        (Islec::Topla, Liste(mut a), Liste(b)) => {
            a.extend(b);
            Liste(a)
        }
        (Islec::Esit, a, b) => Mantiksal(a == b),
        (Islec::EsitDegil, a, b) => Mantiksal(a != b),
        (islec, Metin(a), Metin(b))
            if matches!(
                islec,
                Islec::Kucuk | Islec::KucukEsit | Islec::Buyuk | Islec::BuyukEsit
            ) =>
        {
            Mantiksal(match islec {
                Islec::Kucuk => a < b,
                Islec::KucukEsit => a <= b,
                Islec::Buyuk => a > b,
                _ => a >= b,
            })
        }
        (islec, a, b) => {
            let x = a.sayi("işlem")?;
            let y = b.sayi("işlem")?;
            match islec {
                Islec::Topla => sonlu_sayi(x + y)?,
                Islec::Cikar => sonlu_sayi(x - y)?,
                Islec::Carp => sonlu_sayi(x * y)?,
                Islec::Bol | Islec::Mod if y == 0.0 => {
                    return Err(TurkError::ValueError("Sıfıra bölme".into()))
                }
                Islec::Bol => sonlu_sayi(x / y)?,
                Islec::Mod => sonlu_sayi(x % y)?,
                Islec::Kucuk => Mantiksal(x < y),
                Islec::KucukEsit => Mantiksal(x <= y),
                Islec::Buyuk => Mantiksal(x > y),
                Islec::BuyukEsit => Mantiksal(x >= y),
                Islec::Esit | Islec::EsitDegil | Islec::Ve | Islec::Veya => {
                    unreachable!("yukarıda işlendi")
                }
            }
        }
    })
}

/// Aritmetik sonucu sonlu değilse (taşma, NaN) açıklayıcı hata verir;
/// aksi halde "inf" / "NaN" sessizce sonraki hesaplara yayılırdı.
fn sonlu_sayi(x: f64) -> Result<Deger> {
    if x.is_finite() {
        Ok(Deger::Sayi(x))
    } else {
        Err(TurkError::ValueError(format!(
            "Sayı taşması: sonuç {x} (çok büyük ya da tanımsız)"
        )))
    }
}

/// `yakala hata { … }` içinde `hata`nın değeri: `hata.mesaj`, `hata.tur`.
fn hata_degeri(e: &TurkError) -> Deger {
    let metin = e.to_string();
    let (tur, mesaj) = metin
        .split_once(": ")
        .map(|(t, m)| (t.to_string(), m.to_string()))
        .unwrap_or_else(|| ("Hata".to_string(), metin.clone()));
    Deger::Sozluk(vec![
        ("mesaj".into(), Deger::Metin(mesaj)),
        ("tur".into(), Deger::Metin(tur)),
    ])
}

/// `liste[indeks]`: liste, demet, metin ya da sözlük indeksleme (negatif indeks sondan).
fn indeksle(liste: &Deger, indeks: &Deger, satir: usize) -> Result<Deger> {
    if let Deger::Sozluk(s) = liste {
        let Deger::Metin(anahtar) = indeks else {
            return Err(tip_hatasi(
                satir,
                format!("Sözlük anahtarı metin olmalı, {} geldi", indeks.tur_adi()),
            ));
        };
        return sozlukten_al(s, anahtar, satir);
    }
    let indeks = indeks.sayi("indeks")?;
    let karakterler: Vec<Deger>;
    let ogeler: &[Deger] = match liste {
        Deger::Liste(l) | Deger::Demet(l) => l,
        Deger::Metin(m) => {
            karakterler = m.chars().map(|c| Deger::Metin(c.to_string())).collect();
            &karakterler
        }
        diger => {
            return Err(tip_hatasi(
                satir,
                format!("{} indekslenemez", diger.tur_adi()),
            ))
        }
    };
    if indeks.fract() != 0.0 {
        return Err(deger_hatasi(
            satir,
            format!("İndeks tam sayı olmalı, gelen {}", sayi_yaz(indeks)),
        ));
    }
    let n = ogeler.len() as i64;
    let k = indeks as i64;
    let gercek = if k < 0 { n + k } else { k };
    if gercek < 0 || gercek >= n {
        return Err(deger_hatasi(
            satir,
            format!("İndeks {} sınır dışında (uzunluk {n})", sayi_yaz(indeks)),
        ));
    }
    Ok(ogeler[gercek as usize].clone())
}

fn sozlukten_al(s: &[(String, Deger)], anahtar: &str, satir: usize) -> Result<Deger> {
    if let Some((_, d)) = s.iter().find(|(k, _)| k == anahtar) {
        return Ok(d.clone());
    }
    let mut mesaj = format!("Sözlükte '{anahtar}' anahtarı yok");
    if let Some(o) = oneri(anahtar, s.iter().map(|(k, _)| k.as_str())) {
        mesaj.push_str(&format!(" — '{o}' mi demek istediniz?"));
    }
    Err(deger_hatasi(satir, mesaj))
}

/// `nesne.ad`: sözlükte anahtar.
fn uye(nesne: &Deger, ad: &str, satir: usize) -> Result<Deger> {
    match nesne {
        Deger::Sozluk(s) => sozlukten_al(s, ad, satir),
        diger => Err(tip_hatasi(
            satir,
            format!(
                "{} değerinin '{ad}' özelliği yok (yöntemse '{ad}(...)' yazın)",
                diger.tur_adi()
            ),
        )),
    }
}

/// Türkçe büyük harf: `i` → `İ`, `ı` → `I`.
fn buyuk_harf(m: &str) -> String {
    m.chars()
        .flat_map(|c| match c {
            'i' => vec!['İ'],
            'ı' => vec!['I'],
            c => c.to_uppercase().collect(),
        })
        .collect()
}

/// Türkçe küçük harf: `I` → `ı`, `İ` → `i`.
fn kucuk_harf(m: &str) -> String {
    m.chars()
        .flat_map(|c| match c {
            'I' => vec!['ı'],
            'İ' => vec!['i'],
            c => c.to_lowercase().collect(),
        })
        .collect()
}

/// Metin, liste, demet ve sözlük yöntemleri. Değerler değişmez: yöntemler
/// yeni bir değer döndürür (`l = l.ekle(3)`).
fn yontem(nesne: Deger, ad: &str, a: Vec<Deger>, satir: usize) -> Result<Deger> {
    let katli = katla(ad);
    let arg_sayisi = |beklenen: &str, uygun: bool| -> Result<()> {
        if uygun {
            Ok(())
        } else {
            Err(tip_hatasi(
                satir,
                format!("'{ad}' {beklenen} argüman bekliyor, {} verildi", a.len()),
            ))
        }
    };
    let metin_arg = |i: usize| -> Result<&str> {
        match &a[i] {
            Deger::Metin(m) => Ok(m),
            d => Err(tip_hatasi(
                satir,
                format!("'{ad}': metin bekleniyordu, {} geldi", d.tur_adi()),
            )),
        }
    };
    let bulunamadi = |tur: &str, adlar: &[&str]| -> TurkError {
        let mut mesaj = format!("{tur} değerinin '{ad}' yöntemi yok");
        if let Some(o) = oneri(&katli, adlar.iter().copied()) {
            mesaj.push_str(&format!(" — '{o}' mi demek istediniz?"));
        }
        tip_hatasi(satir, mesaj)
    };
    Ok(match nesne {
        Deger::Metin(m) => {
            const ADLAR: &[&str] = &[
                "buyuk", "kucuk", "kirp", "bol", "degistir", "icerir", "baslar", "biter", "bul",
                "uzunluk",
            ];
            match katli.as_str() {
                "buyuk" | "kucuk" | "kirp" | "uzunluk" => {
                    arg_sayisi("0", a.is_empty())?;
                    match katli.as_str() {
                        "buyuk" => Deger::Metin(buyuk_harf(&m)),
                        "kucuk" => Deger::Metin(kucuk_harf(&m)),
                        "kirp" => Deger::Metin(m.trim().to_string()),
                        _ => Deger::Sayi(m.chars().count() as f64),
                    }
                }
                "bol" => {
                    arg_sayisi("0-1", a.len() <= 1)?;
                    let parcalar: Vec<Deger> = if a.is_empty() {
                        m.split_whitespace()
                            .map(|p| Deger::Metin(p.to_string()))
                            .collect()
                    } else {
                        let ayirici = metin_arg(0)?;
                        if ayirici.is_empty() {
                            return Err(deger_hatasi(satir, "'bol': ayırıcı boş olamaz"));
                        }
                        m.split(ayirici)
                            .map(|p| Deger::Metin(p.to_string()))
                            .collect()
                    };
                    Deger::Liste(parcalar)
                }
                "degistir" => {
                    arg_sayisi("2", a.len() == 2)?;
                    let eski = metin_arg(0)?;
                    if eski.is_empty() {
                        return Err(deger_hatasi(satir, "'degistir': aranan metin boş olamaz"));
                    }
                    Deger::Metin(m.replace(eski, metin_arg(1)?))
                }
                "icerir" | "baslar" | "biter" | "bul" => {
                    arg_sayisi("1", a.len() == 1)?;
                    let x = metin_arg(0)?;
                    match katli.as_str() {
                        "icerir" => Deger::Mantiksal(m.contains(x)),
                        "baslar" => Deger::Mantiksal(m.starts_with(x)),
                        "biter" => Deger::Mantiksal(m.ends_with(x)),
                        _ => Deger::Sayi(m.find(x).map_or(-1.0, |b| m[..b].chars().count() as f64)),
                    }
                }
                _ => return Err(bulunamadi("metin", ADLAR)),
            }
        }
        Deger::Liste(l) | Deger::Demet(l) if katli == "uzunluk" => {
            arg_sayisi("0", a.is_empty())?;
            Deger::Sayi(l.len() as f64)
        }
        Deger::Liste(l) | Deger::Demet(l) if katli == "icerir" => {
            arg_sayisi("1", a.len() == 1)?;
            Deger::Mantiksal(l.contains(&a[0]))
        }
        Deger::Liste(l) | Deger::Demet(l) if katli == "bul" => {
            arg_sayisi("1", a.len() == 1)?;
            Deger::Sayi(l.iter().position(|d| *d == a[0]).map_or(-1.0, |i| i as f64))
        }
        Deger::Demet(l) => {
            if katli == "liste" {
                arg_sayisi("0", a.is_empty())?;
                Deger::Liste(l)
            } else {
                return Err(bulunamadi("demet", &["uzunluk", "icerir", "bul", "liste"]));
            }
        }
        Deger::Liste(mut l) => match katli.as_str() {
            "ekle" => {
                arg_sayisi("1", a.len() == 1)?;
                l.extend(a);
                Deger::Liste(l)
            }
            "ters" => {
                arg_sayisi("0", a.is_empty())?;
                l.reverse();
                Deger::Liste(l)
            }
            "sirala" => {
                arg_sayisi("0", a.is_empty())?;
                if l.iter().all(|d| matches!(d, Deger::Sayi(_))) {
                    l.sort_by(|x, y| match (x, y) {
                        (Deger::Sayi(x), Deger::Sayi(y)) => x.total_cmp(y),
                        _ => unreachable!(),
                    });
                } else if l.iter().all(|d| matches!(d, Deger::Metin(_))) {
                    l.sort_by_key(|x| x.to_string());
                } else {
                    return Err(tip_hatasi(
                        satir,
                        "'sirala' yalnızca hepsi sayı ya da hepsi metin olan listeyi sıralar",
                    ));
                }
                Deger::Liste(l)
            }
            "birlestir" => {
                arg_sayisi("0-1", a.len() <= 1)?;
                let ayirici = if a.is_empty() { "" } else { metin_arg(0)? };
                Deger::Metin(
                    l.iter()
                        .map(ToString::to_string)
                        .collect::<Vec<_>>()
                        .join(ayirici),
                )
            }
            _ => {
                return Err(bulunamadi(
                    "liste",
                    &[
                        "uzunluk",
                        "icerir",
                        "bul",
                        "ekle",
                        "ters",
                        "sirala",
                        "birlestir",
                    ],
                ))
            }
        },
        Deger::Sozluk(s) => match katli.as_str() {
            "uzunluk" => {
                arg_sayisi("0", a.is_empty())?;
                Deger::Sayi(s.len() as f64)
            }
            "anahtarlar" => {
                arg_sayisi("0", a.is_empty())?;
                Deger::Liste(s.into_iter().map(|(k, _)| Deger::Metin(k)).collect())
            }
            "degerler" => {
                arg_sayisi("0", a.is_empty())?;
                Deger::Liste(s.into_iter().map(|(_, d)| d).collect())
            }
            "ogeler" => {
                arg_sayisi("0", a.is_empty())?;
                Deger::Liste(
                    s.into_iter()
                        .map(|(k, d)| Deger::Demet(vec![Deger::Metin(k), d]))
                        .collect(),
                )
            }
            "icerir" => {
                arg_sayisi("1", a.len() == 1)?;
                let k = metin_arg(0)?;
                Deger::Mantiksal(s.iter().any(|(a, _)| a == k))
            }
            "al" => {
                arg_sayisi("1-2", (1..=2).contains(&a.len()))?;
                let k = metin_arg(0)?;
                match s.iter().find(|(a, _)| a == k) {
                    Some((_, d)) => d.clone(),
                    None => a.get(1).cloned().unwrap_or(Deger::Yok),
                }
            }
            "ekle" => {
                arg_sayisi("2", a.len() == 2)?;
                let k = metin_arg(0)?.to_string();
                let mut s = s;
                match s.iter_mut().find(|(a, _)| *a == k) {
                    Some(c) => c.1 = a[1].clone(),
                    None => s.push((k, a[1].clone())),
                }
                Deger::Sozluk(s)
            }
            _ => {
                return Err(bulunamadi(
                    "sözlük",
                    &[
                        "uzunluk",
                        "anahtarlar",
                        "degerler",
                        "ogeler",
                        "icerir",
                        "al",
                        "ekle",
                    ],
                ))
            }
        },
        diger => {
            return Err(tip_hatasi(
                satir,
                format!("{} değerinin yöntemi yok ('{ad}')", diger.tur_adi()),
            ))
        }
    })
}

/// Yerleşik işlevler. Ad tanınmazsa `None` döner.
fn yerlesik(
    ad: &str,
    a: Vec<Deger>,
    satir: usize,
    gozlemci: &mut dyn FnMut(BetikOlay),
) -> Option<Result<Deger>> {
    let arg_sayisi = |beklenen: &str, uygun: bool| -> Result<()> {
        if uygun {
            Ok(())
        } else {
            Err(tip_hatasi(
                satir,
                format!("'{ad}' {beklenen} argüman bekliyor, {} verildi", a.len()),
            ))
        }
    };
    let sayi_listesi = |a: &[Deger]| -> Result<Vec<f64>> {
        let ogeler: Vec<Deger> = match a {
            [Deger::Liste(l)] => l.clone(),
            diger => diger.to_vec(),
        };
        ogeler.iter().map(|d| d.sayi(ad)).collect()
    };
    let sonuc = (|| -> Result<Deger> {
        Ok(match ad {
            "yazdir" => {
                let metin = a
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(" ");
                gozlemci(BetikOlay::Yazdir(&metin));
                Deger::Yok
            }
            "uzunluk" => {
                arg_sayisi("1", a.len() == 1)?;
                Deger::Sayi(match &a[0] {
                    Deger::Liste(l) | Deger::Demet(l) => l.len() as f64,
                    Deger::Sozluk(s) => s.len() as f64,
                    Deger::Metin(m) => m.chars().count() as f64,
                    d => {
                        return Err(tip_hatasi(
                            satir,
                            format!("{} için uzunluk yok", d.tur_adi()),
                        ))
                    }
                })
            }
            "aralik" => {
                arg_sayisi("1-3", (1..=3).contains(&a.len()))?;
                let s: Vec<f64> = a.iter().map(|d| d.sayi("aralik")).collect::<Result<_>>()?;
                let (bas, son, adim) = match s.as_slice() {
                    [n] => (0.0, *n, 1.0),
                    [b, e] => (*b, *e, 1.0),
                    [b, e, d] => (*b, *e, *d),
                    _ => unreachable!(),
                };
                if adim == 0.0 {
                    return Err(deger_hatasi(satir, "aralik: adım 0 olamaz"));
                }
                let adet = ((son - bas) / adim).ceil().max(0.0);
                if adet > 1e6 {
                    return Err(deger_hatasi(satir, "aralik: en fazla 1.000.000 öğe"));
                }
                Deger::Liste(
                    (0..adet as usize)
                        .map(|k| Deger::Sayi(bas + adim * k as f64))
                        .collect(),
                )
            }
            "yuvarla" => {
                arg_sayisi("1-2", (1..=2).contains(&a.len()))?;
                let x = a[0].sayi("yuvarla")?;
                let basamak = a
                    .get(1)
                    .map(|d| d.sayi("yuvarla"))
                    .transpose()?
                    .unwrap_or(0.0);
                // basamak ondalık basamaktır (anlamlı basamak değil). Çarpan ya da
                // x * çarpan taşarsa x o basamakta zaten tam temsil edilir: aynen döner
                // (önceden 10^400 = inf olup sonuç NaN çıkıyordu).
                let basamak = basamak.clamp(-400.0, 400.0) as i32;
                let carpan = 10f64.powi(basamak);
                let olcekli = x * carpan;
                if !carpan.is_finite() || !olcekli.is_finite() {
                    Deger::Sayi(x)
                } else if carpan == 0.0 {
                    Deger::Sayi(0.0)
                } else {
                    Deger::Sayi(olcekli.round() / carpan)
                }
            }
            "mutlak" => {
                arg_sayisi("1", a.len() == 1)?;
                Deger::Sayi(a[0].sayi("mutlak")?.abs())
            }
            "karekok" => {
                arg_sayisi("1", a.len() == 1)?;
                let x = a[0].sayi("karekok")?;
                if x < 0.0 {
                    return Err(deger_hatasi(satir, "karekok: negatif sayı"));
                }
                Deger::Sayi(x.sqrt())
            }
            "us" => {
                arg_sayisi("2", a.len() == 2)?;
                let y = a[0].sayi("us")?.powf(a[1].sayi("us")?);
                if !y.is_finite() {
                    return Err(deger_hatasi(
                        satir,
                        format!("us: sonuç {y} (çok büyük ya da tanımsız, ör. negatif tabanın kesirli üssü)"),
                    ));
                }
                Deger::Sayi(y)
            }
            "metin" => {
                arg_sayisi("1", a.len() == 1)?;
                Deger::Metin(a[0].to_string())
            }
            "sayi" => {
                arg_sayisi("1", a.len() == 1)?;
                match &a[0] {
                    Deger::Metin(m) => {
                        Deger::Sayi(m.trim().replace(',', ".").parse().map_err(|_| {
                            deger_hatasi(satir, format!("'{m}' sayıya çevrilemedi"))
                        })?)
                    }
                    d => Deger::Sayi(d.sayi("sayi")?),
                }
            }
            "min" | "maks" => {
                let s = sayi_listesi(&a)?;
                if s.is_empty() {
                    return Err(deger_hatasi(
                        satir,
                        format!("'{ad}' en az bir sayı bekliyor"),
                    ));
                }
                let f = if ad == "min" { f64::min } else { f64::max };
                Deger::Sayi(s.into_iter().reduce(f).expect("boş değil"))
            }
            "toplam" => Deger::Sayi(sayi_listesi(&a)?.iter().sum()),
            "ortalama" => {
                let s = sayi_listesi(&a)?;
                if s.is_empty() {
                    return Err(deger_hatasi(satir, "'ortalama' en az bir sayı bekliyor"));
                }
                Deger::Sayi(s.iter().sum::<f64>() / s.len() as f64)
            }
            "ekle" => {
                arg_sayisi("2", a.len() == 2)?;
                match &a[0] {
                    Deger::Liste(l) => {
                        let mut yeni = l.clone();
                        yeni.push(a[1].clone());
                        Deger::Liste(yeni)
                    }
                    d => {
                        return Err(tip_hatasi(
                            satir,
                            format!("'ekle' liste bekliyor, {} geldi", d.tur_adi()),
                        ))
                    }
                }
            }
            _ => return Err(TurkError::RuntimeError(String::new())),
        })
    })();
    match sonuc {
        Err(TurkError::RuntimeError(m)) if m.is_empty() => None,
        diger => Some(diger),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn calistir_yakala(kaynak: &str) -> Result<Vec<String>> {
        let mut dil = TurkDil::new();
        let mut cikti = Vec::new();
        calistir(&mut dil, kaynak, false, &mut |olay| {
            if let BetikOlay::Yazdir(m) = olay {
                cikti.push(m.to_string());
            }
        })?;
        // Hatasız çalışan hiçbir betikte anlamsal denetim hata bulmamalı
        let bulgular = cozumle::bulgular(kaynak, None).unwrap();
        assert!(bulgular.is_empty(), "yanlış alarm: {bulgular:?}\n{kaynak}");
        Ok(cikti)
    }

    #[test]
    fn kesirli_indeks_acik_hata() {
        let hata = calistir_yakala("x = [1, 2]\nyazdir(x[1.5])")
            .unwrap_err()
            .to_string();
        assert!(hata.contains("tam sayı"), "{hata}");
    }

    #[test]
    fn sayi_tasmasi_hata_verir() {
        for kaynak in [
            "yazdir(us(10, 400))",
            "yazdir(1e308 * 10)",
            "yazdir(us(-8, 0.5))",
        ] {
            let hata = calistir_yakala(kaynak).unwrap_err().to_string();
            assert!(
                hata.contains("taşma") || hata.contains("tanımsız"),
                "{kaynak}: {hata}"
            );
        }
        assert_eq!(
            calistir_yakala(
                "yazdir(yuvarla(1.23, 400), yuvarla(0.125, 2), yuvarla(1234, -2), yuvarla(1.23e-15, 15) == 1e-15)"
            )
            .unwrap(),
            vec!["1.23 0.13 1200 doğru"]
        );
    }

    #[test]
    fn degisken_ve_ifade() {
        let c = calistir_yakala("x = 2 + 3 * 4\nyazdir(x, x / 2, \"a\" + 1)").unwrap();
        assert_eq!(c, vec!["14 7 a1"]);
    }

    /// Derin betikler süreci çökertmez, Türkçe hata verir (küçük yığında bile).
    #[test]
    fn derin_betikler_cokmez_hata_verir() {
        let dene = |k: String| match calistir_yakala(&k) {
            Ok(_) => String::new(),
            Err(e) => e.to_string(),
        };
        let n = 50_000;
        let vakalar = [
            format!("x = {}1{}", "(".repeat(n), ")".repeat(n)),
            format!("x = {}1{}", "[".repeat(n), "]".repeat(n)),
            format!("x = {}1", "-".repeat(n)),
            format!("x = {}doğru", "değil ".repeat(n)),
            format!("x = 1{}", " + 1".repeat(n)),
            format!("x = [0]\ny = x{}", "[0]".repeat(n)),
            format!("x = doğru{}", " ve doğru".repeat(n)),
            format!("1{}", " + 1".repeat(n)),
            format!("tahmin({}1{})", "[".repeat(n), "]".repeat(n)),
            format!("tahmin(1{})", " + 1".repeat(n)),
            format!("{}{}", "eğer doğru {\n".repeat(n), "}\n".repeat(n)),
            format!("x: {}Sayı{} = 1", "Liste[".repeat(n), "]".repeat(n)),
        ];
        for k in vakalar {
            let bas: String = k.chars().take(30).collect();
            let h = dene(k);
            assert!(
                h.contains("iç içe") || h.contains("İfade çok uzun"),
                "{bas}: {h}"
            );
            assert_eq!(h.lines().count(), 1, "{bas}: tek hata beklenir: {h}");
        }
    }

    #[test]
    fn olagan_uzunluktaki_ifadeler_calisir() {
        let k = format!("yazdir(1{})", " + 1".repeat(99));
        assert_eq!(calistir_yakala(&k).unwrap(), ["100"]);
        let k = format!("yazdir({}1{})", "(".repeat(50), ")".repeat(50));
        assert_eq!(calistir_yakala(&k).unwrap(), ["1"]);
        // Yüksekliği düz listeler değil, iç içelik belirler
        let k = format!("x = [{}]\nyazdir(uzunluk(x))", "1 + 1, ".repeat(5000) + "1");
        assert_eq!(calistir_yakala(&k).unwrap(), ["5001"]);
    }

    #[test]
    fn iki_yuz_cagri_derinligi_genis_yiginda_calisir() {
        let k = "işlev f(n) {\n eğer n > 0 {\n eğer doğru {\n eğer doğru {\n \
                 döndür 1 + f(n - 1)\n }\n }\n }\n döndür 0\n}\nyazdir(f(199))";
        assert_eq!(genis_yiginda(|| calistir_yakala(k)).unwrap(), ["199"]);
        let h = genis_yiginda(|| calistir_yakala(&k.replace("199", "200")))
            .unwrap_err()
            .to_string();
        assert!(h.contains("Çok derin işlev çağrısı"), "{h}");
        // Dar yığında da çökmez
        if let Err(e) = calistir_yakala(k) {
            assert!(e.to_string().contains("çok derin iç içe"), "{e}");
        }
    }

    #[test]
    fn bom_ile_baslayan_betik_calisir() {
        assert_eq!(
            calistir_yakala("\u{feff}yazdir(\"merhaba\")").unwrap(),
            ["merhaba"]
        );
        let h = calistir_yakala("\u{feff}x = )").unwrap_err().to_string();
        assert!(h.contains("Satır 1, sütun 5"), "{h}");
        assert_eq!(bicimle("\u{feff}x=1\n").unwrap(), "x = 1\n");
    }

    #[test]
    fn eger_degilse_zinciri() {
        let kaynak = r#"
x = 5
eğer x > 10 {
    yazdir("büyük")
} değilse eğer x > 3 {
    yazdir("orta")
}
değilse {
    yazdir("küçük")
}
"#;
        assert_eq!(calistir_yakala(kaynak).unwrap(), vec!["orta"]);
    }

    #[test]
    fn her_dongusu_kir_devam() {
        let kaynak = r#"
toplam_ = 0
her i icin aralik(10) {
    eger i % 2 == 1 {
        devam
    }
    eger i > 6 {
        kir
    }
    toplam_ = toplam_ + i
}
yazdir(toplam_)
"#;
        // 0 + 2 + 4 + 6
        assert_eq!(calistir_yakala(kaynak).unwrap(), vec!["12"]);
    }

    #[test]
    fn tekrarla_ve_liste() {
        let kaynak = "l = []\ntekrarla 3 {\n l = ekle(l, uzunluk(l))\n}\nyazdir(l, l[-1])";
        assert_eq!(calistir_yakala(kaynak).unwrap(), vec!["[0, 1, 2] 2"]);
    }

    #[test]
    fn islev_ozyineleme_ve_tanimdan_once_cagri() {
        let kaynak = r#"
yazdir(faktoriyel(5))
işlev faktoriyel(n) {
    eğer n <= 1 {
        döndür 1
    }
    döndür n * faktoriyel(n - 1)
}
"#;
        assert_eq!(calistir_yakala(kaynak).unwrap(), vec!["120"]);
    }

    #[test]
    fn islev_yerel_kapsam() {
        let kaynak = "x = 1\nislev f() {\n x = 99\n dondur x\n}\nyazdir(f(), x)";
        assert_eq!(calistir_yakala(kaynak).unwrap(), vec!["99 1"]);
    }

    #[test]
    fn mantiksal_islecler() {
        let kaynak = "yazdir(dogru ve degil yanlis, yanlis veya 0, 1 < 2 && 2 <= 2)";
        assert_eq!(calistir_yakala(kaynak).unwrap(), vec!["doğru yanlış doğru"]);
    }

    /// Eğitim en iyi modeli `<kaydet yolu>_en_iyi.json`'a yazar; paralel testler
    /// aynı dosyaya yazmasın diye her test kendi geçici yolunu kullanır.
    fn gecici_kayit(dizin: &tempfile::TempDir) -> String {
        let yol = dizin.path().join("model.json");
        format!(
            "kaydet(\"{}\")",
            yol.display().to_string().replace('\\', "/")
        )
    }

    #[test]
    fn model_komutlarinda_degisken() {
        let dizin = tempfile::tempdir().unwrap();
        let kaynak = r#"
gizli = 8
oran = 0.05
model_olustur()
katman_ekle(yogun(2, gizli, "relu"))
katman_ekle(yogun(gizli, 1, "sigmoid"))
derle(adam(oran), ikili_capraz_entropi())
veri_yukle("xor")
KAYIT
kayip = egit(gizli * 5, 4)
yazdir(kayip > 0)
"#
        .replace("KAYIT", &gecici_kayit(&dizin));
        assert_eq!(calistir_yakala(&kaynak).unwrap(), vec!["doğru"]);
    }

    #[test]
    fn degerlendir_ve_dogruluk() {
        let dizin = tempfile::tempdir().unwrap();
        let kaynak = r#"
veri_yukle("kume", bolme=0.25)
model_olustur()
katman_ekle(yogun(2, 4, "relu"))
katman_ekle(yogun(4, 1, "sigmoid"))
derle(adam(0.05), ikili_capraz_entropi())
KAYIT
egit(30, 16)
d = dogruluk()
k = degerlendir()
yazdir(d > 0.9, k < 0.1)
"#
        .replace("KAYIT", &gecici_kayit(&dizin));
        assert_eq!(calistir_yakala(&kaynak).unwrap(), vec!["doğru doğru"]);
    }

    #[test]
    fn tanimsiz_degisken_oneri() {
        let e = calistir_yakala("oran = 1\nyazdir(orn)")
            .unwrap_err()
            .to_string();
        assert!(e.contains("Satır 2"), "{e}");
        assert!(e.contains("'oran' mi demek istediniz"), "{e}");
    }

    #[test]
    fn bilinmeyen_komut_oneri() {
        let e = calistir_yakala("model_olsutur()").unwrap_err().to_string();
        assert!(e.contains("'model_olustur' mi demek istediniz"), "{e}");
    }

    #[test]
    fn kapanmayan_blok_calistirmadan_once_yakalanir() {
        let e = calistir_yakala("yazdir(1)\neger dogru {\n yazdir(2)").unwrap_err();
        assert!(e.to_string().contains("'}' eksik"), "{e}");
    }

    #[test]
    fn calisma_hatalari_dogru_turde() {
        use crate::error::TurkError;
        assert!(matches!(
            calistir_yakala("l = [1, 2]\nyazdir(l[5])"),
            Err(TurkError::ValueError(_))
        ));
        assert!(matches!(
            calistir_yakala("yazdir(aralik(0, 5, 0))"),
            Err(TurkError::ValueError(_))
        ));
        // Derin özyineleme: hata ayıklama derlemesinde test iş parçacığının 2 MB
        // yığını yetmez; ana iş parçacığı (8 MB) gibi geniş yığınla çalıştır.
        let ozyineleme = std::thread::Builder::new()
            .stack_size(32 * 1024 * 1024)
            .spawn(|| {
                matches!(
                    calistir_yakala("işlev f(n) {\n  döndür f(n + 1)\n}\nf(1)"),
                    Err(TurkError::RuntimeError(_))
                )
            })
            .unwrap()
            .join()
            .unwrap();
        assert!(ozyineleme);
        assert!(matches!(
            calistir_yakala("yazdir(("),
            Err(TurkError::SyntaxError(_))
        ));
    }

    #[test]
    fn dongu_disi_kir_hata() {
        assert!(calistir_yakala("kir").is_err());
        assert!(calistir_yakala("dondur 1").is_err());
    }

    #[test]
    fn sozluk_degeri() {
        let c = calistir_yakala(
            "ayar = {\"oran\": 0.01, \"epoch\": 20}\n\
             yazdir(ayar)\n\
             yazdir(ayar[\"epoch\"], ayar.oran, uzunluk(ayar))\n\
             ayar = ayar.ekle(\"epoch\", 30).ekle(\"ad\", \"deneme\")\n\
             yazdir(ayar.anahtarlar(), ayar.al(\"yok\", -1), ayar.icerir(\"ad\"))\n\
             her k için ayar { yazdir(k) }\n\
             bos = {}\n\
             yazdir(bos, uzunluk(bos), bos == {})",
        )
        .unwrap();
        assert_eq!(
            c,
            vec![
                "{\"oran\": 0.01, \"epoch\": 20}",
                "20 0.01 2",
                "[\"oran\", \"epoch\", \"ad\"] -1 doğru",
                "oran",
                "epoch",
                "ad",
                "{} 0 doğru",
            ]
        );
    }

    #[test]
    fn topluluk_icindeki_metinler_kacislanir() {
        let c = calistir_yakala("d = {\"a\\\"b\": \"c\\\\d\", \"x\\ny\": [\"t\\tu\"]}\nyazdir(d)")
            .unwrap();
        assert_eq!(c, vec![r#"{"a\"b": "c\\d", "x\ny": ["t\tu"]}"#]);
    }

    #[test]
    fn cok_satirli_sozluk() {
        let c = calistir_yakala(
            "ayar = {\n    \"a\": 1,   # yorum\n    \"b\": [1,\n 2],\n}\nyazdir(ayar.b[1] + ayar.a)",
        )
        .unwrap();
        assert_eq!(c, vec!["3"]);
    }

    #[test]
    fn sozluk_hatalari() {
        let e = calistir_yakala("d = {\"oran\": 1}\nyazdir(d.orn)")
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("Satır 2") && e.contains("'orn' anahtarı yok"),
            "{e}"
        );
        assert!(e.contains("'oran' mi demek istediniz?"), "{e}");
        let e = calistir_yakala("d = {1: 2}").unwrap_err().to_string();
        assert!(e.contains("anahtarı metin olmalı"), "{e}");
        let e = sozdizimi_denetle("d = {\"a\" 1}").unwrap_err().to_string();
        assert!(e.contains("':' bekleniyordu"), "{e}");
    }

    #[test]
    fn demet_degeri() {
        let c = calistir_yakala(
            "boyut = (28, 28)\n\
             yazdir(boyut, boyut[0] * boyut[1], uzunluk(boyut))\n\
             yazdir((1,), (), (2 + 3), (1, 2) == (1, 2), boyut.liste())\n\
             her x için (\"a\", \"b\") { yazdir(x) }",
        )
        .unwrap();
        assert_eq!(
            c,
            vec!["(28, 28) 784 2", "(1,) () 5 doğru [28, 28]", "a", "b"]
        );
    }

    #[test]
    fn metin_yontemleri() {
        let c = calistir_yakala(
            "m = \"  Iğdır ili  \"\n\
             yazdir(m.kirp().buyuk(), m.kirp().kucuk())\n\
             yazdir(\"istanbul\".buyuk(), \"a,b,,c\".bol(\",\"), \"bir iki  üç\".bol())\n\
             yazdir(\"merhaba\".degistir(\"a\", \"e\"), \"çiçek\".bul(\"ek\"), \"x\".bul(\"y\"))\n\
             yazdir(\"model.turk\".biter(\".turk\"), \"model\".baslar(\"mo\"), \"abc\".icerir(\"d\"))\n\
             yazdir([\"a\", \"b\"].birlestir(\", \"), [3, 1, 2].sirala(), [1, 2].ters().ekle(0))",
        )
        .unwrap();
        assert_eq!(
            c,
            vec![
                "IĞDIR İLİ ığdır ili",
                "İSTANBUL [\"a\", \"b\", \"\", \"c\"] [\"bir\", \"iki\", \"üç\"]",
                "merhebe 3 -1",
                "doğru doğru yanlış",
                "a, b [1, 2, 3] [2, 1, 0]",
            ]
        );
    }

    #[test]
    fn yontem_hatalari() {
        let e = calistir_yakala("\"a\".buyk()").unwrap_err().to_string();
        assert!(
            e.contains("'buyk' yöntemi yok") && e.contains("'buyuk' mi"),
            "{e}"
        );
        let e = calistir_yakala("x = 3\nx.uzunluk()")
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("Satır 2") && e.contains("sayı değerinin yöntemi yok"),
            "{e}"
        );
        let e = calistir_yakala("[1, \"a\"].sirala()")
            .unwrap_err()
            .to_string();
        assert!(e.contains("hepsi sayı"), "{e}");
        let e = calistir_yakala("yazdir(\"a\".uzunluk)")
            .unwrap_err()
            .to_string();
        assert!(e.contains("'uzunluk(...)'"), "{e}");
    }

    #[test]
    fn adlandirilmis_arguman() {
        // Söz dizimi kabul edilir; adlandırılmış argüman almayan işlev açık hata verir
        sozdizimi_denetle("f(1, b=2, c=[3])").unwrap();
        let e = sozdizimi_denetle("f(a=1, 2)").unwrap_err().to_string();
        assert!(e.contains("Konumsal argüman"), "{e}");
        let e = sozdizimi_denetle("f(a=1, a=2)").unwrap_err().to_string();
        assert!(e.contains("iki kez"), "{e}");
        let e = calistir_yakala("yazdir(1, son=2)").unwrap_err().to_string();
        assert!(e.contains("adlandırılmış argüman almaz"), "{e}");
    }

    #[test]
    fn matematik_modulu() {
        let c = calistir_yakala(
            "kullan matematik\n\
             yazdir(yuvarla(matematik.pi, 4), yuvarla(matematik.e, 3))\n\
             yazdir(matematik.sin(0), matematik.cos(0), matematik.taban(-1.5), matematik.tavan(1.2))\n\
             yazdir(matematik.ln(matematik.e), matematik.log(8, 2), matematik.log10(1000))\n\
             yazdir(matematik.ustel(0), matematik.us(2, 10), matematik.isaret(-3), matematik.mutlak(-2))\n\
             yazdir(matematik)",
        )
        .unwrap();
        assert_eq!(
            c,
            vec![
                "3.1416 2.718",
                "0 1 -2 2",
                "1 3 3",
                "1 1024 -1 2",
                "<modül matematik>",
            ]
        );
    }

    #[test]
    fn metin_modulu_yerlesik_metin_islevini_bozmaz() {
        let c = calistir_yakala(
            "kullan metin\n\
             yazdir(metin(5) + \"!\", metin.bicimle(\"{} / {}\", 3, \"a\"))\n\
             yazdir(metin.birlestir([1, 2, 3], \"-\"), metin.birlestir([\"a\", \"b\"]))\n\
             yazdir(metin.tekrarla(\"ab\", 3), metin.ters(\"çay\"), metin.sayi_mi(\" 2,5 \"), metin.sayi_mi(\"x\"))",
        )
        .unwrap();
        assert_eq!(c, vec!["5! 3 / a", "1-2-3 ab", "ababab yaç doğru yanlış"]);
    }

    #[test]
    fn dosya_modulu() {
        let dizin = tempfile::tempdir().unwrap();
        let yol = dizin.path().join("not.txt");
        let yol = yol.display().to_string().replace('\\', "/");
        let c = calistir_yakala(&format!(
            "kullan dosya\n\
             yazdir(dosya.var_mi(\"{yol}\"))\n\
             dosya.yaz(\"{yol}\", \"bir\\n\")\n\
             dosya.ekle(\"{yol}\", \"iki\")\n\
             yazdir(dosya.var_mi(\"{yol}\"), dosya.satirlar(\"{yol}\"), uzunluk(dosya.oku(\"{yol}\")))"
        ))
        .unwrap();
        assert_eq!(c, vec!["yanlış", "doğru [\"bir\", \"iki\"] 7"]);
        let e = calistir_yakala("kullan dosya\ndosya.oku(\"/yok/boyle/bir/dosya.txt\")")
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("Satır 2: dosya.oku('/yok/boyle/bir/dosya.txt')"),
            "{e}"
        );
    }

    #[test]
    fn denetim_modunda_dosyaya_yazilmaz() {
        let dizin = tempfile::tempdir().unwrap();
        let yol = dizin.path().join("x.txt");
        let yol_m = yol.display().to_string().replace('\\', "/");
        let mut dil = TurkDil::new();
        let mut cikti = Vec::new();
        calistir(
            &mut dil,
            &format!(
                "kullan dosya\ndosya.yaz(\"{yol_m}\", 1)\nyazdir(dosya.oku(\"{yol_m}\") == \"\")"
            ),
            true,
            &mut |olay| {
                if let BetikOlay::Yazdir(m) = olay {
                    cikti.push(m.to_string());
                }
            },
        )
        .unwrap();
        assert!(!yol.exists());
        assert_eq!(cikti, vec!["doğru"]);
    }

    #[test]
    fn zaman_modulu() {
        let c = calistir_yakala(
            "kullan zaman\n\
             bas = zaman.sayac()\n\
             zaman.bekle(0.01)\n\
             yazdir(zaman.sayac() - bas >= 0.01, zaman.simdi() > 1700000000, uzunluk(zaman.tarih()))",
        )
        .unwrap();
        assert_eq!(c, vec!["doğru doğru 19"]);
    }

    #[test]
    fn modul_hatalari() {
        let hata = |k: &str| calistir_yakala(k).unwrap_err().to_string();
        let e = hata("yazdir(matematik.pi)");
        assert!(e.contains("önce 'kullan matematik' yazın"), "{e}");
        let e = hata("kullan matematk");
        assert!(
            e.contains("Bilinmeyen modül 'matematk'") && e.contains("'matematik'"),
            "{e}"
        );
        let e = hata("kullan grafik");
        assert!(e.contains("kullan \"grafik.turk\""), "{e}");
        let e = hata("kullan matematik\nmatematik.sinn(1)");
        assert!(
            e.contains("'matematik' modülünde 'sinn' yok") && e.contains("'sin'"),
            "{e}"
        );
        let e = hata("kullan matematik\nmatematik.sin(1, 2)");
        assert!(
            e.contains("Satır 2: 'matematik.sin' 1 argüman bekliyor, 2 verildi"),
            "{e}"
        );
        let e = hata("kullan matematik\nx = matematik.sin");
        assert!(e.contains("bir işlev; matematik.sin(...) yazın"), "{e}");
        let e = hata("kullan matematik\nx = matematik.pi()");
        assert!(e.contains("bir sabit"), "{e}");
        let e = hata("kullan matematik\nmatematik.ln(0)");
        assert!(e.contains("pozitif sayı bekleniyordu"), "{e}");
        let e = hata("kullan metin\nmetin.bicimle(\"{} {}\", 1)");
        assert!(e.contains("şablonda 2 '{}' var, 1 değer verildi"), "{e}");
        let e = hata("kullan matematik\nmatematik.sin(x=1)");
        assert!(e.contains("adlandırılmış argüman almaz"), "{e}");
        let e = hata("islev f() {\n    kullan matematik\n}\nf()");
        assert!(e.contains("'kullan' işlev içinde kullanılamaz"), "{e}");
        let e = hata("kullan matematik\negit(matematik, 4)");
        assert!(e.contains("modül değeri verilemez"), "{e}");
        // `kullan` tek başına ya da atama hedefi olarak bir değişken adıdır
        assert_eq!(
            calistir_yakala("kullan = 3\nyazdir(kullan)").unwrap(),
            vec!["3"]
        );
        let e = hata("kullan matematik metin");
        assert!(e.contains("Kullanım: kullan modul_adi"), "{e}");
    }

    #[test]
    fn tipli_degiskenler_ve_islevler() {
        let c = calistir_yakala(
            "x: Sayı = 1\n\
             x = x + 2\n\
             islev ort(l: Liste[Sayı]) -> Sayı {\n    dondur toplam(l) / uzunluk(l)\n}\n\
             d: Sözlük[Metin, Sayı] = {\"a\": 1}\n\
             ad: metin = \"ascii yazım da olur\"\n\
             islev hic() -> Yok { dondur }\n\
             yazdir(x, ort([1, 2, 3]), d, hic())",
        )
        .unwrap();
        assert_eq!(c, vec!["3 2 {\"a\": 1} yok"]);
    }

    #[test]
    fn tip_hatalari_calisirken() {
        let hata = |k: &str| calistir_yakala(k).unwrap_err().to_string();
        let e = hata("x: Sayı = 1\nx = \"iki\"");
        assert!(
            e.contains("Satır 2: 'x' Sayı tipinde; Metin değeri atanamaz (\"iki\")"),
            "{e}"
        );
        let e = hata("islev ort(l: Liste[Sayı]) { dondur 0 }\nort([1, \"a\"])");
        assert!(
            e.contains("'ort' işlevinin 'l' parametresi Liste[Sayı] bekliyor, Liste verildi"),
            "{e}"
        );
        let e = hata("islev f() -> Sayı { dondur \"a\" }\nf()");
        assert!(
            e.contains("'f' işlevi Sayı döndürmeli, Metin döndürdü"),
            "{e}"
        );
        let e = hata("y: Sayı = 1\ny: Metin = \"a\"");
        assert!(e.contains("zaten Sayı olarak tanımlı"), "{e}");
        let e = hata("z: Sayy = 1");
        assert!(
            e.contains("Bilinmeyen tip 'Sayy' — 'Sayı' mi demek istediniz?"),
            "{e}"
        );
        let e = hata("x: Sayı = 1\nher x icin [\"a\"] { }");
        assert!(e.contains("'x' Sayı tipinde"), "{e}");
        // Tip hatası da yakalanabilir
        let c = calistir_yakala(
            "x: Sayı = 1\nislev f() { dondur \"a\" }\ndene { x = f() } yakala h { yazdir(h.tur) }\nyazdir(x)",
        )
            .unwrap();
        assert_eq!(c, vec!["Tip hatası", "1"]);
        // İşlevin yerel değişkeni dışarıdaki tipten bağımsız
        let c = calistir_yakala(
            "x: Sayı = 1\nislev f() {\n    x = \"yerel\"\n    dondur x\n}\nyazdir(f(), x)",
        )
        .unwrap();
        assert_eq!(c, vec!["yerel 1"]);
    }

    const NOKTA: &str = "yapı Nokta {\n\
        x: Sayı\n\
        y: Sayı = 0\n\
        etiket = \"n\"\n\
        \n\
        işlev uzaklik() -> Sayı {\n\
            döndür karekok(bu.x * bu.x + bu.y * bu.y)\n\
        }\n\
        işlev tasi(dx: Sayı, dy) {\n\
            bu.x = bu.x + dx\n\
            bu.y = bu.y + dy\n\
        }\n\
        işlev ikiye() {\n\
            bu.tasi(bu.x, bu.y)\n\
            döndür bu\n\
        }\n\
    }\n";

    #[test]
    fn yapi_kurma_alanlar_ve_yontemler() {
        let c = calistir_yakala(&format!(
            "a = Nokta(3, 4)\n\
             {NOKTA}\
             yazdir(a, a.uzaklik())\n\
             b = Nokta(x=1, etiket=\"b\")\n\
             yazdir(b, b.etiket)\n\
             a.tasi(1, 1)\n\
             yazdir(a.x, a.y, a.ikiye().x)\n\
             c = a\n\
             c.y = 0\n\
             yazdir(a.y, a == c, a == Nokta(8, 0))\n\
             l: Liste[Nokta] = [a, b]\n\
             islev toplam_x(l: Liste[Nokta]) -> Sayı {{\n\
                 t = 0\n\
                 her n için l {{ t = t + n.x }}\n\
                 döndür t\n\
             }}\n\
             yazdir(toplam_x(l), \"nokta: \" + b)\n\
             eger a {{ yazdir(\"doğru sayılır\") }}"
        ))
        .unwrap();
        assert_eq!(
            c,
            vec![
                "Nokta(x=3, y=4, etiket=\"n\") 5",
                "Nokta(x=1, y=0, etiket=\"b\") b",
                "4 5 8",
                "0 doğru yanlış",
                "9 nokta: Nokta(x=1, y=0, etiket=\"b\")",
                "doğru sayılır",
            ]
        );
    }

    #[test]
    fn yapi_ic_ice_ve_kendini_iceren() {
        let c = calistir_yakala(
            "yapı Dugum {\n    deger: Sayı\n    sonraki = yok\n}\n\
             yapı Deney {\n    ad: Metin\n    ayar: Sözlük[Sayı] = {\"oran\": 0.01}\n    kok: Dugum = Dugum(1)\n}\n\
             d = Deney(\"ilk\")\n\
             d.kok.sonraki = Dugum(2)\n\
             yazdir(d)\n\
             e = Deney(\"iki\")\n\
             e.ayar = {\"oran\": 0.1}\n\
             yazdir(d.ayar, e.ayar)\n\
             n = Dugum(0)\n\
             n.sonraki = n\n\
             yazdir(n)",
        )
        .unwrap();
        assert_eq!(c[0], "Deney(ad=\"ilk\", ayar={\"oran\": 0.01}, kok=Dugum(deger=1, sonraki=Dugum(deger=2, sonraki=yok)))");
        // Varsayılan her kurulumda yeniden hesaplanır: e.ayar d'yi etkilemez
        assert_eq!(c[1], "{\"oran\": 0.01} {\"oran\": 0.1}");
        // Kendini içeren nesne sonsuza gitmez
        assert!(
            c[2].starts_with("Dugum(deger=0, sonraki=Dugum(") && c[2].contains("Dugum(...)"),
            "{}",
            c[2]
        );
    }

    #[test]
    fn yapi_hatalari_calisirken() {
        let hata = |k: &str| {
            calistir_yakala(&format!("{NOKTA}{k}"))
                .unwrap_err()
                .to_string()
        };
        for (kaynak, beklenen) in [
            ("Nokta()", "'Nokta' yapısının 'x' alanı verilmedi"),
            ("Nokta(1, 2, 3, 4)", "'Nokta' en çok 3 alan alır, 4 verildi"),
            (
                "Nokta(1, z=2)",
                "'Nokta' yapısında 'z' adlı alan ya da yöntem yok",
            ),
            (
                "Nokta(1, x=2)",
                "'Nokta' yapısının 'x' alanı iki kez verildi",
            ),
            (
                "Nokta(\"a\")",
                "'Nokta.x' Sayı tipinde; Metin değeri atanamaz (\"a\")",
            ),
            (
                "p = Nokta(1)\np.y = \"a\"",
                "'Nokta.y' Sayı tipinde; Metin değeri atanamaz",
            ),
            (
                "p = Nokta(1)\np.tasi(1)",
                "'Nokta.tasi' 2 argüman bekliyor, 1 verildi",
            ),
            (
                "p = Nokta(1)\np.tasi(\"a\", 1)",
                "'Nokta.tasi' işlevinin 'dx' parametresi Sayı bekliyor, Metin verildi",
            ),
            (
                "p = Nokta(1)\nyazdir(p.uzaklk())",
                "'uzaklk' adlı alan ya da yöntem yok — 'uzaklik' mi demek istediniz?",
            ),
            (
                "p = Nokta(1)\nyazdir(p.uzaklik)",
                "'uzaklik' bir yöntem; çağırmak için uzaklik(...) yazın",
            ),
            (
                "p = Nokta(1)\nyazdir(p.x())",
                "'x' bir alan, yöntem değil; Nokta.x yazın",
            ),
            (
                "p = Nokta(1)\np.z = 1",
                "'Nokta' yapısında 'z' adlı alan ya da yöntem yok",
            ),
            (
                "l = [1]\nl.x = 1",
                "'x' atanamaz: yalnızca yapı alanları değiştirilebilir, liste verildi",
            ),
            ("p: Nokta = 1", "'p' Nokta tipinde; Sayı değeri atanamaz"),
            (
                "islev f(n: Nokta) { }\nf(Nokta)",
                "Tanımsız değişken 'Nokta'",
            ),
            (
                "p: Nokt = Nokta(1)",
                "Bilinmeyen tip 'Nokt' — 'Nokta' mi demek istediniz?",
            ),
        ] {
            let e = hata(kaynak);
            assert!(e.contains(beklenen), "{kaynak}: {e}");
        }
        let e = calistir_yakala("yapı A {\n    b: Bilinmez\n}\nA(1)")
            .unwrap_err()
            .to_string();
        assert!(e.contains("'A.b': Bilinmeyen tip 'Bilinmez'"), "{e}");
    }

    #[test]
    fn kendini_kuran_yapi_hata_verir() {
        // Derin kurulum: hata ayıklama derlemesinde test iş parçacığının 2 MB
        // yığını yetmez; ana iş parçacığı gibi geniş yığınla çalıştır.
        std::thread::Builder::new()
            .stack_size(32 * 1024 * 1024)
            .spawn(|| {
                for k in [
                    "yapı A {\n    b = A()\n}\nA()",
                    "yapı A {\n    b = B()\n}\nyapı B {\n    a = A()\n}\nA()",
                ] {
                    let e = calistir_yakala(k).unwrap_err().to_string();
                    assert!(e.contains("Çok derin yapı kurulumu"), "{e}");
                }
                // Derinlik sayacı kurulumdan sonra geri alınır
                let c = calistir_yakala(
                    "yapı A {\n    x = 1\n}\nislev f(n) {\n    eger n == 0 { dondur A().x }\n    dondur f(n - 1)\n}\nyazdir(f(150))",
                )
                .unwrap();
                assert_eq!(c, vec!["1"]);
            })
            .unwrap()
            .join()
            .unwrap();
    }

    #[test]
    fn yapi_sozdizimi_hatalari() {
        for (kaynak, beklenen) in [
            (
                "yapı A {\n    x\n    x: Sayı\n}",
                "'A' yapısında 'x' iki kez tanımlı",
            ),
            (
                "yapı A {\n    x\n    işlev X() { }\n}",
                "'A' yapısında 'X' iki kez tanımlı",
            ),
            (
                "yapı A {\n    x = 1\n    y\n}",
                "varsayılan değeri olmayan 'y' alanı, varsayılanı olan 'x' alanından sonra gelemez",
            ),
            ("yapı yazdir {\n    x\n}", "'yazdir' yerleşik bir ad"),
            ("yapı Sayı {\n    x\n}", "'Sayı' yerleşik bir ad"),
            (
                "yapı A {\n    1\n}",
                "yapı içinde alan (ad: Tip) ya da yöntem",
            ),
            ("yapı A {\n    x y\n}", "Beklenmeyen ifade devamı"),
            (
                "yapı A {\n    işlev f(bu) { }\n}",
                "'bu' parametre adı olamaz",
            ),
            ("yapı A {\n    x", "Blok kapanmadı"),
        ] {
            let e = calistir_yakala(kaynak).unwrap_err().to_string();
            assert!(e.contains(beklenen), "{kaynak}: {e}");
        }
        // `yapı` tek başına bir değişken adı olarak kullanılabilir (eski kod)
        assert_eq!(
            calistir_yakala("yapi = 3\nyazdir(yapi)").unwrap(),
            vec!["3"]
        );
    }

    #[test]
    fn tip_sozdizimi_hatalari() {
        for (kaynak, beklenen) in [
            ("x: Sayı 1", "Kullanım: x: Sayı = değer"),
            ("x: Liste[Sayı, Metin] = []", "Liste tek öğe tipi alır"),
            (
                "x: Sözlük[Sayı, Sayı] = {}",
                "Sözlük anahtarları her zaman Metin",
            ),
            ("x: Sayı[Metin] = 1", "'Sayı' tipi parametre almaz"),
            ("islev f(a:) { }", "Tip adı bekleniyordu"),
            ("islev f() -> { }", "Tip adı bekleniyordu"),
        ] {
            let e = calistir_yakala(kaynak).unwrap_err().to_string();
            assert!(e.contains(beklenen), "{kaynak}: {e}");
        }
    }

    #[test]
    fn dene_yakala() {
        let c = calistir_yakala(
            "dene {\n    x = 1 / 0\n    yazdir(\"buraya gelmez\")\n} yakala hata {\n    yazdir(hata.tur, \"|\", hata.mesaj)\n}\n\
             dene { yazdir(\"sorunsuz\") }\nyakala { yazdir(\"gelmez\") }\n\
             işlev boluver(a) { döndür 1 / a }\n\
             her i için [1, 0, 2] {\n    dene { yazdir(boluver(i)) } yakala h {\n        yazdir(\"atlandı\")\n        devam\n    }\n    yazdir(\"sonra\")\n}\n\
             yazdir(boluver(4))",
        )
        .unwrap();
        assert_eq!(
            c,
            vec![
                "Değer hatası | Satır 2: Sıfıra bölme",
                "sorunsuz",
                "1",
                "sonra",
                "atlandı",
                "0.5",
                "sonra",
                "0.25",
            ]
        );
    }

    #[test]
    fn dene_sozdizimi_hatalari() {
        let e = sozdizimi_denetle("dene {\n  x = 1\n}\ny = 2")
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("Satır 1, sütun 1") && e.contains("'yakala' gelmeli"),
            "{e}"
        );
        let e = sozdizimi_denetle("yakala {\n}").unwrap_err().to_string();
        assert!(e.contains("'dene' bloğu olmalı"), "{e}");
        // `dene` bir değişken adı olarak kullanılabilir
        assert_eq!(
            calistir_yakala("dene = 3\nyazdir(dene)").unwrap(),
            vec!["3"]
        );
    }

    #[test]
    fn model_komutlari_yapilandirilmis_arguman_alir() {
        // Değerler metne çevrilmeden iletilir: liste değişkeni, adlandırılmış
        // argümanda değişken, `:` ile anahtar, iç çağrıda değişken aktivasyon.
        let kaynak = r#"
tohum(3)
akt = "tanh"
model_olustur()
katman_ekle(yogun(2, 4, akt))
katman_ekle(yogun(4, 1, aktivasyon_yok))
"#;
        let e = calistir_yakala(kaynak).unwrap_err().to_string();
        assert!(e.contains("aktivasyon_yok"), "{e}");

        let kaynak = r#"
tohum(3)
akt = "tanh"
oran = 0.1
model_olustur()
katman_ekle(yogun(2, 4, akt))
katman_ekle(yogun(4, 1, "sigmoid"))
derle(optimizer: adam(oran), kayip=ikili_capraz_entropi())
veri_yukle("xor")
egit(epoch: 2, batch_boyutu=4)
girdiler = [[0, 1], [1, 1]]
yazdir(uzunluk(tahmin(girdiler)) > 0)
"#;
        assert_eq!(calistir_yakala(kaynak).unwrap(), vec!["doğru"]);

        let e = calistir_yakala("model_olustur()\nayar = {\"a\": 1}\negit(ayar, 4)")
            .unwrap_err()
            .to_string();
        assert!(e.contains("sözlük verilemez"), "{e}");
        let e = calistir_yakala("model_bilgisi(1)").unwrap_err().to_string();
        assert!(e.contains("argüman almaz"), "{e}");
    }

    #[test]
    fn eski_metin_bicimi_ayni_argumanlari_uretir() {
        // Metin yolu (`TurkDil::calistir`) ile betik yolu aynı argümanları kurar
        let (ad, metinden) =
            crate::dsl_parser::komut_ayristir("derle(adam(lr=0.01), kayip=mse, cihaz=\"cpu\")", 1)
                .unwrap()
                .ad_ve_argumanlar();
        assert_eq!(ad, "derle");
        let ifadeler =
            ayristirici::dsl_argumanlari("adam(lr=0.01), kayip=mse, cihaz=\"cpu\"").unwrap();
        let mut dil = TurkDil::new();
        let mut gozlemci = |_: BetikOlay| {};
        let mut y = Yorumlayici {
            dil: &mut dil,
            kontrol: true,
            kapsamlar: vec![HashMap::default()],
            tipler: vec![HashMap::default()],
            islevler: HashMap::default(),
            yapilar: HashMap::default(),
            gozlemci: &mut gozlemci,
            ozet: BetikOzeti::default(),
            derinlik: 0,
            dongu_derinligi: 0,
            dizin: None,
            yigin: Vec::new(),
            yuklenenler: HashSet::new(),
        };
        let betikten = Argumanlar {
            konumsal: ifadeler
                .0
                .iter()
                .map(|i| y.arg_degerlendir(i, 1).unwrap())
                .collect(),
            adlandirilmis: ifadeler
                .1
                .iter()
                .map(|(k, i)| (k.clone(), y.arg_degerlendir(i, 1).unwrap()))
                .collect(),
        };
        assert_eq!(metinden, betikten);
    }

    #[test]
    fn model_ve_katman_degerleri() {
        let c = calistir_yakala(
            "k = Katman.Yogun(8, aktivasyon=\"relu\")\n\
             yazdir(k)\n\
             m = Model(Katman.Giris(4), k, Katman.Dropout(0.5), Katman.Yogun(2))\n\
             yazdir(m, m.katman_sayisi, m.parametre_sayisi)\n\
             yazdir(Adam(0.01), Adam(ogrenme_orani=0.1))\n\
             yazdir(m == m, Model(Katman.Giris(1), Katman.Yogun(1)) == m)",
        )
        .unwrap();
        assert_eq!(
            c,
            vec![
                "Katman.Yogun(8, aktivasyon=\"relu\")",
                "<Model: 3 katman, 58 parametre> 3 58",
                "Adam(0.01) Adam(ogrenme_orani=0.1)",
                "doğru yanlış",
            ]
        );
    }

    #[test]
    fn model_degeri_hatalari() {
        let hata = |k: &str| calistir_yakala(k).unwrap_err().to_string();
        let e = hata("m = Model(Katman.Yogun(4))");
        assert!(e.contains("Katman.Giris(n)"), "{e}");
        let e = hata("m = Model(Katman.Giris(4), 3)");
        assert!(
            e.contains("yalnızca katman alır") && e.contains("sayı"),
            "{e}"
        );
        let e = hata("m = Model(Katman.Giris(4), Katman.Yogn(2))");
        assert!(
            e.contains("Bilinmeyen katman 'Katman.Yogn'") && e.contains("'yogun'"),
            "{e}"
        );
        let e = hata("m = Model(Katman.Giris(4), Katman.Yogun(2, renk=1))");
        assert!(e.contains("bilinmeyen parametre 'renk'"), "{e}");
        let e = hata("m = Model(Katman.Giris(4), Katman.Yogun(2))\nm.egit(3)");
        assert!(e.contains("veri bekleniyordu"), "{e}");
        let e = hata("m = Model(Katman.Giris(4), Katman.Yogun(2))\nm.egt()");
        assert!(
            e.contains("'egt' yöntemi yok") && e.contains("'egit'"),
            "{e}"
        );
        let e = hata("yazdir(Katman.Yogun)");
        assert!(e.contains("Katman.Yogun(...)"), "{e}");
        let e = hata("m = Model(Katman.Giris(4), Katman.Yogun(2))\negit(m, 4)");
        assert!(e.contains("model.egit(veri)"), "{e}");
        let e = hata("m = Model(Katman.Giris(2), Katman.Yogun(1))\nveri = veri_yukle(\"xor\")\nyazdir(veri.dogrulama)");
        assert!(e.contains("doğrulama kümesi yok"), "{e}");
    }

    #[test]
    fn eski_katman_ekle_katman_degeri_alir() {
        // Bütün boyutları verilmiş bir Katman değeri eski komutla da eklenebilir
        let c = calistir_yakala(
            "model_olustur()\nk = Katman.Yogun(2, 3, \"relu\")\nkatman_ekle(k)\nyazdir(\"tamam\")",
        )
        .unwrap();
        assert_eq!(c, vec!["tamam"]);
    }

    #[test]
    fn tirnaksiz_dosya_yolu_eski_yoldan_gecer() {
        // `kaydet(model.json)` bir ifade gibi ayrıştırılır ama `model` tanımsız:
        // argüman eski biçimdeki gibi metin olarak iletilir (statik analizde
        // dosya yazılmaz).
        let mut dil = TurkDil::new();
        let mut komutlar = Vec::new();
        calistir(
            &mut dil,
            "model_olustur()\nkatman_ekle(yogun(2, 1))\nkaydet(model.json)\n\
             yukle(veri/m.json)\nn = 2\negit(n * 2, uzunluk([1, 2]))",
            true,
            &mut |olay| {
                if let BetikOlay::KomutBasliyor { kaynak, .. } = olay {
                    komutlar.push(kaynak.to_string());
                }
            },
        )
        .unwrap_err();
        // egit derlenmemiş model için hata verir; ondan önceki komutlar geçti
        assert_eq!(komutlar.len(), 5, "{komutlar:?}");
    }

    #[test]
    fn yorumlar_ve_tirnak_ici_diyez() {
        let c = calistir_yakala("yazdir(\"#etiket // değil\") # yorum").unwrap();
        assert_eq!(c, vec!["#etiket // değil"]);
    }

    #[test]
    fn kontrol_modunda_egitim_yapilmaz() {
        let mut dil = TurkDil::new();
        let kaynak = "model_olustur()\nkatman_ekle(yogun(2, 1, \"sigmoid\"))\nderle(adam)\nveri_yukle(\"xor\")\nk = egit(100000, 4)\nyazdir(k)";
        let ozet = calistir(&mut dil, kaynak, true, &mut |_| {}).unwrap();
        assert_eq!(ozet.komut_sayisi, 5);
    }

    #[test]
    fn eski_buyuk_harf_veri_yukle() {
        let mut dil = TurkDil::new();
        let ozet = calistir(&mut dil, "VERI_YUKLE: (\"xor\")", false, &mut |_| {}).unwrap();
        assert_eq!(ozet.komut_sayisi, 1);
    }

    #[test]
    fn oturum_degiskenleri_korur() {
        let mut dil = TurkDil::new();
        let mut oturum = Oturum::default();
        oturumda_calistir(&mut dil, &mut oturum, "x = 41", false, &mut |_| {}).unwrap();
        oturumda_calistir(
            &mut dil,
            &mut oturum,
            "islev f(a) {\n dondur a + 1\n}",
            false,
            &mut |_| {},
        )
        .unwrap();
        oturumda_calistir(&mut dil, &mut oturum, "y = f(x)", false, &mut |_| {}).unwrap();
        assert_eq!(oturum.degisken("y"), Some(&Deger::Sayi(42.0)));
    }

    #[test]
    fn oturum_yapilari_korur() {
        let mut dil = TurkDil::new();
        let mut oturum = Oturum::default();
        oturumda_calistir(
            &mut dil,
            &mut oturum,
            "yapı A {\n x: Sayı\n}",
            false,
            &mut |_| {},
        )
        .unwrap();
        oturumda_calistir(
            &mut dil,
            &mut oturum,
            "a = A(2)\nb = a.x",
            false,
            &mut |_| {},
        )
        .unwrap();
        assert_eq!(oturum.degisken("b"), Some(&Deger::Sayi(2.0)));
    }

    #[test]
    fn oturum_tipleri_korur() {
        let mut dil = TurkDil::new();
        let mut oturum = Oturum::default();
        oturumda_calistir(&mut dil, &mut oturum, "x: Sayı = 1", false, &mut |_| {}).unwrap();
        let e = oturumda_calistir(&mut dil, &mut oturum, "x = \"a\"", false, &mut |_| {})
            .unwrap_err()
            .to_string();
        assert!(e.contains("'x' Sayı tipinde"), "{e}");
        oturumda_calistir(&mut dil, &mut oturum, "x = 2", false, &mut |_| {}).unwrap();
        assert_eq!(oturum.degisken("x"), Some(&Deger::Sayi(2.0)));
    }

    #[test]
    fn blok_acik_mi_sayar() {
        assert!(blok_acik_mi("eger x {"));
        assert!(!blok_acik_mi("eger x {\n}"));
        assert!(!blok_acik_mi("yazdir(\"{\")"));
    }

    #[test]
    fn liste_ekle_yerinde_ayni_sonucu_verir() {
        let mut dil = TurkDil::new();
        let kaynak = r#"
l = [1]
her i için aralik(3) { l = l.ekle(l[-1] * 2) }
d = l
d = d.ekle(99)
işlev yerel() {
    l = l.ekle(5)
    döndür uzunluk(l)
}
n = yerel()
s: Liste[Sayı] = [1]
s = s.ekle(2)
"#;
        calistir(&mut dil, kaynak, false, &mut |_| {}).unwrap();
        let mut oturum = Oturum::default();
        oturumda_calistir(&mut dil, &mut oturum, kaynak, false, &mut |_| {}).unwrap();
        let sayilar = |d: &Deger| match d {
            Deger::Liste(l) => l
                .iter()
                .map(|x| match x {
                    Deger::Sayi(v) => *v,
                    _ => f64::NAN,
                })
                .collect::<Vec<_>>(),
            _ => panic!("liste bekleniyordu"),
        };
        assert_eq!(
            sayilar(oturum.degisken("l").unwrap()),
            vec![1.0, 2.0, 4.0, 8.0]
        );
        // `d = l` kopyası `d.ekle` ile değişir, `l` değişmez
        assert_eq!(
            sayilar(oturum.degisken("d").unwrap()),
            vec![1.0, 2.0, 4.0, 8.0, 99.0]
        );
        // İşlev içindeki ekleme yerel bir kopyaya yapılır; dıştaki `l` aynı kalır
        assert_eq!(oturum.degisken("n"), Some(&Deger::Sayi(5.0)));
        assert_eq!(sayilar(oturum.degisken("s").unwrap()), vec![1.0, 2.0]);
        // Tipli listeye yanlış tip eklemek yine tip hatası verir
        let hata = calistir(
            &mut TurkDil::new(),
            "s: Liste[Sayı] = [1]\ns = s.ekle(\"a\")",
            false,
            &mut |_| {},
        );
        assert!(hata.is_err());
    }

    #[test]
    fn katla_turkce() {
        assert_eq!(katla("Eğer"), "eger");
        assert_eq!(katla("İŞLEV"), "islev");
        assert_eq!(katla("döndür"), "dondur");
    }

    // ── 0.7.0 ayrıştırıcı ────────────────────────────────────────────────

    #[test]
    fn cok_satirli_deyimler() {
        let kaynak = r#"
liste = [
    1,
    2,   # yorum
    3
]
toplam_ = topla_(
    liste,
    10
)
yazdir(
    "toplam:",
    toplam_
)
işlev topla_(l, ek) {
    dondur toplam(l) + ek
}
"#;
        assert_eq!(calistir_yakala(kaynak).unwrap(), vec!["toplam: 16"]);
    }

    #[test]
    fn tek_satirlik_bloklar() {
        let kaynak = "x = 5\neğer x > 3 { yazdir(\"büyük\") } değilse { yazdir(\"küçük\") }\nher i için [1, 2] { yazdir(i) }";
        assert_eq!(calistir_yakala(kaynak).unwrap(), vec!["büyük", "1", "2"]);
    }

    #[test]
    fn cok_satirli_model_komutu_tek_satira_iner() {
        let mut komutlar = Vec::new();
        let kaynak =
            "gizli = 4\nkatman_ekle(yogun(\n    2, gizli,   # gizli katman\n    \"relu\"))";
        let mut dil = TurkDil::new();
        let _ = calistir(&mut dil, kaynak, true, &mut |olay| {
            if let BetikOlay::KomutBasliyor { kaynak, .. } = olay {
                komutlar.push(kaynak.to_string());
            }
        });
        assert_eq!(
            komutlar,
            vec!["katman_ekle(yogun( 2, gizli, \"relu\"))".to_string()]
        );
    }

    #[test]
    fn sozdizimi_hatasi_satir_ve_sutun_verir() {
        let e = sozdizimi_denetle("x = 1\ny = (2 + \n\n")
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("Satır 2, sütun 5") && e.contains("Kapanmayan '('"),
            "{e}"
        );
        let e = sozdizimi_denetle("x = 1\nyazdir(x y)")
            .unwrap_err()
            .to_string();
        assert!(e.contains("Satır 2, sütun 10"), "{e}");
        let e = sozdizimi_denetle("eğer x > 1 {\n yazdir(1)\n")
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("Satır 1, sütun 1") && e.contains("kapanmadı"),
            "{e}"
        );
    }

    #[test]
    fn birden_cok_hata_birlikte_bildirilir() {
        let e = sozdizimi_denetle("x = )\ny = 2\nyazdir(1 +)\n}")
            .unwrap_err()
            .to_string();
        // Hepsi tek seferde: 1. satır, 3. satır ve fazladan '}'
        assert!(e.contains("3 hata bulundu"), "{e}");
        assert!(e.contains("Satır 1, sütun 5"), "{e}");
        assert!(e.contains("Satır 3, sütun 11"), "{e}");
        assert!(e.contains("Satır 4, sütun 1: Eşleşmeyen '}'"), "{e}");
    }

    #[test]
    fn repl_cok_satirli_girdi() {
        assert!(blok_acik_mi("eğer x {"));
        assert!(blok_acik_mi("yazdir(1,"));
        assert!(blok_acik_mi("l = [1,\n2,"));
        assert!(!blok_acik_mi("l = [1,\n2]"));
    }

    /// Bulanık test: rastgele ve bozulmuş kaynaklarda ayrıştırıcı paniklemez.
    /// Biçimlendirici geçerli her kaynakta anlamı korur (iç doğrulaması hiç
    /// başarısız olmaz) ve ikinci kez çalıştırıldığında bir şey değiştirmez.
    fn bicim_bulanik_denetle(kaynak: &str) {
        match bicimle(kaynak) {
            Ok(bicimli) => assert_eq!(
                bicimle(&bicimli).expect("biçimli çıktı yeniden biçimlenmeli"),
                bicimli,
                "biçimlendirici kararlı değil:\n{kaynak}"
            ),
            Err(e) => assert!(
                !e.to_string().contains("iç hatası"),
                "biçimlendirici anlamı değiştirdi ({e}):\n{kaynak}"
            ),
        }
    }

    fn bulanik(tekrar: usize, tohum: u64) {
        use rand::{Rng, SeedableRng};
        let mut g = rand::rngs::StdRng::seed_from_u64(tohum);
        let parcalar = [
            "eğer",
            "değilse",
            "her",
            "için",
            "tekrarla",
            "işlev",
            "döndür",
            "kır",
            "devam",
            "dene",
            "yakala",
            "kullan",
            "kullan \"x\"",
            "kullan matematik",
            "x: Sayı = ",
            ": Liste[",
            "-> Metin",
            "->",
            "yapı A {",
            "bu.",
            ".x = ",
            ".",
            ".buyuk(",
            "a=",
            "{\"k\": ",
            "(1,)",
            "ve",
            "veya",
            "değil",
            "doğru",
            "yok",
            "x",
            "ğüşİı",
            "egit",
            "katman_ekle",
            "yazdir",
            "VERI_YUKLE",
            "1",
            "2.5",
            ".5",
            "1e",
            "1e-3",
            "\"a\"",
            "'b",
            "\"ç\\\"",
            "(",
            ")",
            "[",
            "]",
            "{",
            "}",
            ",",
            "=",
            "==",
            "!=",
            "<",
            ">=",
            "+",
            "-",
            "*",
            "/",
            "%",
            "!",
            ":",
            ".",
            "&&",
            "||",
            "#",
            "//",
            "@",
            "\n",
            "\n",
            " ",
            "\t",
            "\\",
        ];
        let mut ornekler: Vec<String> = Vec::new();
        for g_ in std::fs::read_dir("examples").unwrap().flatten() {
            if g_.path().extension().is_some_and(|e| e == "turk") {
                ornekler.push(std::fs::read_to_string(g_.path()).unwrap());
            }
        }
        for _ in 0..tekrar {
            let kaynak = if g.gen_bool(0.5) {
                (0..g.gen_range(0..60))
                    .map(|_| parcalar[g.gen_range(0..parcalar.len())])
                    .collect::<Vec<_>>()
                    .join(if g.gen_bool(0.5) { " " } else { "" })
            } else {
                // Bir örneği karakter düzeyinde boz
                let mut k: Vec<char> = ornekler[g.gen_range(0..ornekler.len())].chars().collect();
                for _ in 0..g.gen_range(1..8) {
                    if k.is_empty() {
                        break;
                    }
                    let i = g.gen_range(0..k.len());
                    match g.gen_range(0..3) {
                        0 => {
                            k.remove(i);
                        }
                        1 => {
                            let ekler: Vec<char> = "(){}[]\"'#,=\nğ".chars().collect();
                            k.insert(i, ekler[g.gen_range(0..ekler.len())]);
                        }
                        _ => {
                            let j = g.gen_range(0..k.len());
                            k.swap(i, j);
                        }
                    }
                }
                k.into_iter().collect()
            };
            let sonuc = std::panic::catch_unwind(|| {
                let _ = sozdizimi_denetle(&kaynak);
                let _ = blok_acik_mi(&kaynak);
                let _ = anlamsal_denetle(&kaynak, None);
                let _ = uyarilar(&kaynak);
                bicim_bulanik_denetle(&kaynak);
            });
            assert!(
                sonuc.is_ok(),
                "ayrıştırıcı, denetim ya da biçimlendirici paniğe girdi:\n{kaynak}"
            );
        }
    }

    #[test]
    fn bulanik_test_panik_yok() {
        bulanik(20_000, 1);
    }

    /// Uzun süreli bulanık test: `TURK_BULANIK_SN` saniye (varsayılan 600).
    #[test]
    #[ignore = "uzun: cargo test --lib bulanik_uzun -- --ignored"]
    fn bulanik_uzun() {
        let sure: u64 = std::env::var("TURK_BULANIK_SN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(600);
        let bas = std::time::Instant::now();
        let mut tohum = 100;
        while bas.elapsed().as_secs() < sure {
            bulanik(10_000, tohum);
            tohum += 1;
        }
        eprintln!("{} tohum, {} s", tohum - 100, bas.elapsed().as_secs());
    }
}
