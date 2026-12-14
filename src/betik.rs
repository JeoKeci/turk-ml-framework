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

use crate::dil::{TurkDil, Value};
use crate::error::{Result, TurkError};
use std::collections::HashMap;
use std::fmt;
use std::rc::Rc;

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

// ─── Değerler ───────────────────────────────────────────────────────────────

/// Betik değişkenlerinin değeri.
#[derive(Debug, Clone, PartialEq)]
pub enum Deger {
    Sayi(f64),
    Metin(String),
    Mantiksal(bool),
    Liste(Vec<Deger>),
    Yok,
}

impl Deger {
    fn tur_adi(&self) -> &'static str {
        match self {
            Deger::Sayi(_) => "sayı",
            Deger::Metin(_) => "metin",
            Deger::Mantiksal(_) => "mantıksal",
            Deger::Liste(_) => "liste",
            Deger::Yok => "yok",
        }
    }

    /// Koşullarda doğru sayılır mı?
    pub fn dogru_mu(&self) -> bool {
        match self {
            Deger::Sayi(n) => *n != 0.0,
            Deger::Metin(m) => !m.is_empty(),
            Deger::Mantiksal(b) => *b,
            Deger::Liste(l) => !l.is_empty(),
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
            Deger::Liste(l) => format!(
                "[{}]",
                l.iter()
                    .map(Deger::dsl_metni)
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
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
                for (i, d) in l.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    match d {
                        Deger::Metin(m) => write!(f, "\"{m}\"")?,
                        diger => write!(f, "{diger}")?,
                    }
                }
                write!(f, "]")
            }
            Deger::Yok => write!(f, "yok"),
        }
    }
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
    },
    /// Model komutu: argümanlar ham metin olarak tutulur, çalışırken
    /// değişkenler yerine konur.
    Dsl {
        ad: String,
        ham: String,
    },
    Indeks(Box<Ifade>, Box<Ifade>),
}

#[derive(Debug, Clone)]
enum Deyim {
    Atama {
        ad: String,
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
}

#[derive(Debug)]
struct Islev {
    ad: String,
    parametreler: Vec<String>,
    govde: Vec<Deyim>,
}

// ─── Yardımcılar ────────────────────────────────────────────────────────────

/// Türkçe karakterleri katlayıp küçük harfe çevirir: `Eğer` → `eger`.
fn katla(s: &str) -> String {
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
    let mut tirnak = false;
    let mut kacis = false;
    for (i, &b) in bayt.iter().enumerate() {
        if kacis {
            kacis = false;
            continue;
        }
        match b {
            b'\\' if tirnak => kacis = true,
            b'"' => tirnak = !tirnak,
            b'#' if !tirnak => return &satir[..i],
            b'/' if !tirnak && bayt.get(i + 1) == Some(&b'/') => return &satir[..i],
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

// ─── İfade ayrıştırıcı ──────────────────────────────────────────────────────

struct IfadeAyristirici<'a> {
    kaynak: &'a str,
    konum: usize,
    satir: usize,
}

impl<'a> IfadeAyristirici<'a> {
    fn yeni(kaynak: &'a str, satir: usize) -> Self {
        Self {
            kaynak,
            konum: 0,
            satir,
        }
    }

    fn kalan(&self) -> &'a str {
        &self.kaynak[self.konum..]
    }

    fn bosluk_atla(&mut self) {
        let kalan = self.kalan();
        self.konum += kalan.len() - kalan.trim_start().len();
    }

    fn bak(&mut self) -> Option<char> {
        self.bosluk_atla();
        self.kalan().chars().next()
    }

    fn bekle(&mut self, c: char) -> Result<()> {
        if self.bak() == Some(c) {
            self.konum += c.len_utf8();
            Ok(())
        } else {
            Err(self.hata(format!("'{c}' bekleniyordu")))
        }
    }

    fn hata(&self, mesaj: impl fmt::Display) -> TurkError {
        let yakin: String = self.kalan().chars().take(20).collect();
        if yakin.is_empty() {
            hata(self.satir, format!("{mesaj} (satır sonunda)"))
        } else {
            hata(self.satir, format!("{mesaj} — '{yakin}' yakınında"))
        }
    }

    /// Önündeki kelime `kelime` ise (katlanmış karşılaştırma) tüketir.
    fn kelime_mi(&mut self, kelime: &str) -> bool {
        self.bosluk_atla();
        if let Some((ad, _)) = bastaki_ad(self.kalan()) {
            if katla(ad) == kelime {
                self.konum += ad.len();
                return true;
            }
        }
        false
    }

    fn sembol_mu(&mut self, sembol: &str) -> bool {
        self.bosluk_atla();
        if self.kalan().starts_with(sembol) {
            self.konum += sembol.len();
            true
        } else {
            false
        }
    }

    fn tamami(mut self) -> Result<Ifade> {
        let ifade = self.ifade()?;
        self.bosluk_atla();
        if !self.kalan().is_empty() {
            return Err(self.hata("Beklenmeyen ifade devamı"));
        }
        Ok(ifade)
    }

    fn ifade(&mut self) -> Result<Ifade> {
        self.veya()
    }

    fn veya(&mut self) -> Result<Ifade> {
        let mut sol = self.ve()?;
        while self.kelime_mi("veya") || self.sembol_mu("||") {
            let sag = self.ve()?;
            sol = Ifade::Ikili(Islec::Veya, Box::new(sol), Box::new(sag));
        }
        Ok(sol)
    }

    fn ve(&mut self) -> Result<Ifade> {
        let mut sol = self.degil()?;
        while self.kelime_mi("ve") || self.sembol_mu("&&") {
            let sag = self.degil()?;
            sol = Ifade::Ikili(Islec::Ve, Box::new(sol), Box::new(sag));
        }
        Ok(sol)
    }

    fn degil(&mut self) -> Result<Ifade> {
        if self.kelime_mi("degil") {
            return Ok(Ifade::Degil(Box::new(self.degil()?)));
        }
        self.bosluk_atla();
        if self.kalan().starts_with('!') && !self.kalan().starts_with("!=") {
            self.konum += 1;
            return Ok(Ifade::Degil(Box::new(self.degil()?)));
        }
        self.karsilastirma()
    }

    fn karsilastirma(&mut self) -> Result<Ifade> {
        let sol = self.toplama()?;
        let islec = if self.sembol_mu("==") {
            Islec::Esit
        } else if self.sembol_mu("!=") {
            Islec::EsitDegil
        } else if self.sembol_mu("<=") {
            Islec::KucukEsit
        } else if self.sembol_mu(">=") {
            Islec::BuyukEsit
        } else if self.sembol_mu("<") {
            Islec::Kucuk
        } else if self.sembol_mu(">") {
            Islec::Buyuk
        } else {
            return Ok(sol);
        };
        let sag = self.toplama()?;
        Ok(Ifade::Ikili(islec, Box::new(sol), Box::new(sag)))
    }

    fn toplama(&mut self) -> Result<Ifade> {
        let mut sol = self.carpma()?;
        loop {
            let islec = if self.sembol_mu("+") {
                Islec::Topla
            } else if self.sembol_mu("-") {
                Islec::Cikar
            } else {
                return Ok(sol);
            };
            let sag = self.carpma()?;
            sol = Ifade::Ikili(islec, Box::new(sol), Box::new(sag));
        }
    }

    fn carpma(&mut self) -> Result<Ifade> {
        let mut sol = self.tekli()?;
        loop {
            let islec = if self.sembol_mu("*") {
                Islec::Carp
            } else if self.sembol_mu("/") {
                Islec::Bol
            } else if self.sembol_mu("%") {
                Islec::Mod
            } else {
                return Ok(sol);
            };
            let sag = self.tekli()?;
            sol = Ifade::Ikili(islec, Box::new(sol), Box::new(sag));
        }
    }

    fn tekli(&mut self) -> Result<Ifade> {
        if self.sembol_mu("-") {
            return Ok(Ifade::Eksi(Box::new(self.tekli()?)));
        }
        let mut ifade = self.birincil()?;
        while self.bak() == Some('[') {
            self.konum += 1;
            let indeks = self.ifade()?;
            self.bekle(']')?;
            ifade = Ifade::Indeks(Box::new(ifade), Box::new(indeks));
        }
        Ok(ifade)
    }

    fn birincil(&mut self) -> Result<Ifade> {
        let c = self.bak().ok_or_else(|| self.hata("İfade bekleniyordu"))?;
        if c == '(' {
            self.konum += 1;
            let ic = self.ifade()?;
            self.bekle(')')?;
            return Ok(ic);
        }
        if c == '[' {
            self.konum += 1;
            let mut ogeler = Vec::new();
            if self.bak() != Some(']') {
                loop {
                    ogeler.push(self.ifade()?);
                    if self.bak() == Some(',') {
                        self.konum += 1;
                        continue;
                    }
                    break;
                }
            }
            self.bekle(']')?;
            return Ok(Ifade::Liste(ogeler));
        }
        if c == '"' || c == '\'' {
            return self.metin(c);
        }
        if c.is_ascii_digit() || c == '.' {
            return self.sayi();
        }
        if ad_karakteri_mi(c, true) {
            let (ad, _) = bastaki_ad(self.kalan()).expect("ad karakteri");
            self.konum += ad.len();
            match katla(ad).as_str() {
                "dogru" => return Ok(Ifade::Sabit(Deger::Mantiksal(true))),
                "yanlis" => return Ok(Ifade::Sabit(Deger::Mantiksal(false))),
                "yok" => return Ok(Ifade::Sabit(Deger::Yok)),
                _ => {}
            }
            if self.bak() == Some('(') {
                let katli = katla(ad);
                if DSL_KOMUTLARI.contains(&katli.as_str()) {
                    let ham = self.ham_argumanlar()?;
                    return Ok(Ifade::Dsl { ad: katli, ham });
                }
                self.konum += 1;
                let mut argumanlar = Vec::new();
                if self.bak() != Some(')') {
                    loop {
                        argumanlar.push(self.ifade()?);
                        if self.bak() == Some(',') {
                            self.konum += 1;
                            continue;
                        }
                        break;
                    }
                }
                self.bekle(')')?;
                return Ok(Ifade::Cagri {
                    ad: ad.to_string(),
                    argumanlar,
                });
            }
            return Ok(Ifade::Degisken(ad.to_string()));
        }
        Err(self.hata(format!("Beklenmeyen karakter '{c}'")))
    }

    /// `(` … `)` arasındaki metni olduğu gibi alır (tırnak ve iç parantezler korunur).
    fn ham_argumanlar(&mut self) -> Result<String> {
        self.bekle('(')?;
        let bas = self.konum;
        let mut derinlik = 1i32;
        let mut tirnak: Option<char> = None;
        let mut kacis = false;
        for (i, c) in self.kalan().char_indices() {
            if kacis {
                kacis = false;
                continue;
            }
            match (tirnak, c) {
                (Some(_), '\\') => kacis = true,
                (Some(t), _) if c == t => tirnak = None,
                (Some(_), _) => {}
                (None, '"') | (None, '\'') => tirnak = Some(c),
                (None, '(') | (None, '[') => derinlik += 1,
                (None, ')') | (None, ']') => {
                    derinlik -= 1;
                    if derinlik == 0 {
                        let ham = self.kaynak[bas..bas + i].to_string();
                        self.konum = bas + i + 1;
                        return Ok(ham);
                    }
                }
                _ => {}
            }
        }
        Err(self.hata("Kapanmayan parantez"))
    }

    fn metin(&mut self, tirnak: char) -> Result<Ifade> {
        self.konum += 1;
        let mut sonuc = String::new();
        let mut kacis = false;
        for (i, c) in self.kalan().char_indices() {
            if kacis {
                sonuc.push(match c {
                    'n' => '\n',
                    't' => '\t',
                    c => c,
                });
                kacis = false;
            } else if c == '\\' {
                kacis = true;
            } else if c == tirnak {
                self.konum += i + 1;
                return Ok(Ifade::Sabit(Deger::Metin(sonuc)));
            } else {
                sonuc.push(c);
            }
        }
        Err(self.hata("Kapanmayan tırnak"))
    }

    fn sayi(&mut self) -> Result<Ifade> {
        let kalan = self.kalan();
        let mut son = 0;
        let mut onceki_e = false;
        for (i, c) in kalan.char_indices() {
            let uygun = c.is_ascii_digit()
                || c == '.'
                || c == 'e'
                || c == 'E'
                || ((c == '-' || c == '+') && onceki_e);
            if !uygun {
                break;
            }
            onceki_e = c == 'e' || c == 'E';
            son = i + 1;
        }
        let metin = &kalan[..son];
        let n = metin
            .parse::<f64>()
            .map_err(|_| self.hata(format!("Geçersiz sayı '{metin}'")))?;
        self.konum += son;
        Ok(Ifade::Sabit(Deger::Sayi(n)))
    }
}

// ─── Deyim ayrıştırıcı ──────────────────────────────────────────────────────

struct Satir {
    no: usize,
    metin: String,
}

fn satirlara_bol(kaynak: &str) -> Vec<Satir> {
    kaynak
        .lines()
        .enumerate()
        .filter_map(|(i, s)| {
            let metin = yorumu_sil(s).trim();
            (!metin.is_empty()).then(|| Satir {
                no: i + 1,
                metin: metin.to_string(),
            })
        })
        .collect()
}

/// Kaynağı ayrıştırır: tüm sözdizimi hataları çalıştırmadan önce bulunur.
fn ayristir(kaynak: &str) -> Result<Vec<Deyim>> {
    let satirlar = satirlara_bol(kaynak);
    let mut i = 0;
    let govde = blok_ayristir(&satirlar, &mut i)?;
    if let Some(s) = satirlar.get(i) {
        return Err(hata(s.no, "Eşleşmeyen '}'"));
    }
    Ok(govde)
}

fn blok_ayristir(satirlar: &[Satir], i: &mut usize) -> Result<Vec<Deyim>> {
    let mut deyimler = Vec::new();
    while let Some(s) = satirlar.get(*i) {
        if s.metin.starts_with('}') {
            return Ok(deyimler);
        }
        deyimler.push(deyim_ayristir(satirlar, i)?);
    }
    Ok(deyimler)
}

/// Başlık satırı `{` ile bitmeli; gövdeyi ve kapanan `}` satırını okur.
/// Dönüş: (gövde, `}`'den sonra aynı satırda kalan metin).
fn govde_oku(satirlar: &[Satir], i: &mut usize, bas_no: usize) -> Result<(Vec<Deyim>, String)> {
    *i += 1;
    let govde = blok_ayristir(satirlar, i)?;
    let kapanis = satirlar
        .get(*i)
        .ok_or_else(|| hata(bas_no, "Blok kapanmadı: '}' eksik"))?;
    let kalan = kapanis.metin[1..].trim().to_string();
    Ok((govde, kalan))
}

fn baslik_kosulu(metin: &str, no: usize, anahtar: &str) -> Result<String> {
    let metin = metin.trim_end();
    let ic = metin
        .strip_suffix('{')
        .ok_or_else(|| hata(no, format!("'{anahtar}' satırı '{{' ile bitmeli")))?;
    Ok(ic.trim().to_string())
}

fn deyim_ayristir(satirlar: &[Satir], i: &mut usize) -> Result<Deyim> {
    let s = &satirlar[*i];
    let no = s.no;
    let metin = s.metin.as_str();
    let (ilk_ad, sonrasi) = bastaki_ad(metin).unwrap_or(("", metin));
    let anahtar = katla(ilk_ad);

    match anahtar.as_str() {
        "eger" => {
            let mut dallar = Vec::new();
            let mut degilse = None;
            let mut kosul_metni = baslik_kosulu(sonrasi, no, "eğer")?;
            let mut kosul_no = no;
            loop {
                let kosul = IfadeAyristirici::yeni(&kosul_metni, kosul_no).tamami()?;
                let (govde, mut kalan) = govde_oku(satirlar, i, kosul_no)?;
                *i += 1;
                dallar.push((kosul, govde));
                // `}` satırında devam yoksa bir sonraki satır `degilse` olabilir
                if kalan.is_empty() {
                    match satirlar.get(*i) {
                        Some(sonraki)
                            if bastaki_ad(&sonraki.metin)
                                .map(|(a, _)| katla(a) == "degilse")
                                .unwrap_or(false) =>
                        {
                            kalan = sonraki.metin.clone();
                            kosul_no = sonraki.no;
                            *i += 1;
                            // `govde_oku` başlık satırından bir sonrakini okur
                            *i -= 1;
                        }
                        _ => break,
                    }
                } else {
                    kosul_no = satirlar[*i - 1].no;
                    *i -= 1;
                }
                let (a, sonra) = bastaki_ad(&kalan)
                    .ok_or_else(|| hata(kosul_no, "'}' sonrasında yalnızca 'değilse' gelebilir"))?;
                if katla(a) != "degilse" {
                    return Err(hata(
                        kosul_no,
                        "'}' sonrasında yalnızca 'değilse' gelebilir",
                    ));
                }
                let sonra = sonra.trim();
                if let Some((a2, sonra2)) = bastaki_ad(sonra) {
                    if katla(a2) == "eger" {
                        kosul_metni = baslik_kosulu(sonra2, kosul_no, "değilse eğer")?;
                        continue;
                    }
                }
                if sonra != "{" {
                    return Err(hata(kosul_no, "'değilse' satırı '{' ile bitmeli"));
                }
                let (govde, kalan) = govde_oku(satirlar, i, kosul_no)?;
                if !kalan.is_empty() {
                    return Err(hata(
                        satirlar[*i].no,
                        "'değilse' bloğundan sonra '}' yalnız olmalı",
                    ));
                }
                *i += 1;
                degilse = Some(govde);
                break;
            }
            Ok(Deyim::Eger { dallar, degilse })
        }
        "her" => {
            let govde_metni = baslik_kosulu(sonrasi, no, "her")?;
            let (degisken, kalan) = bastaki_ad(govde_metni.trim())
                .ok_or_else(|| hata(no, "Kullanım: her <değişken> için <liste> {"))?;
            let kalan = kalan.trim_start();
            let (icin, kaynak_metni) = bastaki_ad(kalan)
                .filter(|(a, _)| katla(a) == "icin")
                .ok_or_else(|| hata(no, "Kullanım: her <değişken> için <liste> {"))?;
            let _ = icin;
            let kaynak = IfadeAyristirici::yeni(kaynak_metni.trim(), no).tamami()?;
            let degisken = degisken.to_string();
            let (govde, kalan) = govde_oku(satirlar, i, no)?;
            if !kalan.is_empty() {
                return Err(hata(satirlar[*i].no, "'}' satırında fazladan metin"));
            }
            *i += 1;
            Ok(Deyim::Her {
                degisken,
                kaynak,
                govde,
                satir: no,
            })
        }
        "tekrarla" => {
            let sayi_metni = baslik_kosulu(sonrasi, no, "tekrarla")?;
            let sayi = IfadeAyristirici::yeni(&sayi_metni, no).tamami()?;
            let (govde, kalan) = govde_oku(satirlar, i, no)?;
            if !kalan.is_empty() {
                return Err(hata(satirlar[*i].no, "'}' satırında fazladan metin"));
            }
            *i += 1;
            Ok(Deyim::Tekrarla {
                sayi,
                govde,
                satir: no,
            })
        }
        "islev" => {
            let baslik = baslik_kosulu(sonrasi, no, "işlev")?;
            let (ad, kalan) =
                bastaki_ad(baslik.trim()).ok_or_else(|| hata(no, "Kullanım: işlev ad(a, b) {"))?;
            let kalan = kalan.trim();
            let params = kalan
                .strip_prefix('(')
                .and_then(|k| k.strip_suffix(')'))
                .ok_or_else(|| hata(no, "Kullanım: işlev ad(a, b) {"))?;
            let mut parametreler = Vec::new();
            for p in params.split(',').map(str::trim).filter(|p| !p.is_empty()) {
                match bastaki_ad(p) {
                    Some((a, "")) => parametreler.push(a.to_string()),
                    _ => return Err(hata(no, format!("Geçersiz parametre adı '{p}'"))),
                }
            }
            let katli = katla(ad);
            if DSL_KOMUTLARI.contains(&katli.as_str())
                || YERLESIK_ISLEVLER.contains(&katli.as_str())
            {
                return Err(hata(
                    no,
                    format!("'{ad}' yerleşik bir ad; başka bir ad seçin"),
                ));
            }
            let ad = ad.to_string();
            let (govde, kalan) = govde_oku(satirlar, i, no)?;
            if !kalan.is_empty() {
                return Err(hata(satirlar[*i].no, "'}' satırında fazladan metin"));
            }
            *i += 1;
            Ok(Deyim::Islev(Rc::new(Islev {
                ad,
                parametreler,
                govde,
            })))
        }
        "dondur" => {
            *i += 1;
            let ifade = if sonrasi.trim().is_empty() {
                None
            } else {
                Some(IfadeAyristirici::yeni(sonrasi.trim(), no).tamami()?)
            };
            Ok(Deyim::Dondur { ifade, satir: no })
        }
        "kir" if sonrasi.trim().is_empty() => {
            *i += 1;
            Ok(Deyim::Kir { satir: no })
        }
        "devam" if sonrasi.trim().is_empty() => {
            *i += 1;
            Ok(Deyim::Devam { satir: no })
        }
        "degilse" => Err(hata(no, "'değilse' öncesinde bir 'eğer' bloğu olmalı")),
        _ => {
            *i += 1;
            // Atama: `ad = ifade` (ama `==` değil)
            let sonra = sonrasi.trim_start();
            if !ilk_ad.is_empty() && sonra.starts_with('=') && !sonra.starts_with("==") {
                if DSL_KOMUTLARI.contains(&anahtar.as_str()) {
                    return Err(hata(
                        no,
                        format!("'{ilk_ad}' bir komut adı; değişken olamaz"),
                    ));
                }
                let ifade = IfadeAyristirici::yeni(&sonra[1..], no).tamami()?;
                return Ok(Deyim::Atama {
                    ad: ilk_ad.to_string(),
                    ifade,
                    satir: no,
                });
            }
            // Eski biçim: `VERI_YUKLE: (...)`
            if DSL_KOMUTLARI.contains(&anahtar.as_str()) && sonra.starts_with(':') {
                return Ok(Deyim::HamDsl {
                    satir: no,
                    kaynak: metin.to_string(),
                });
            }
            let ifade = IfadeAyristirici::yeni(metin, no)
                .tamami()
                .map_err(|e| bilinmeyen_komut_hatasi(metin, no, e))?;
            Ok(Deyim::Ifade {
                ifade,
                satir: no,
                kaynak: metin.to_string(),
            })
        }
    }
}

/// Bir satır hiçbir yapıya uymuyorsa kullanıcıya anlaşılır bir mesaj üretir.
fn bilinmeyen_komut_hatasi(metin: &str, no: usize, ozgun: TurkError) -> TurkError {
    if let Some((ad, sonra)) = bastaki_ad(metin) {
        let sonra = sonra.trim_start();
        if !sonra.starts_with('(') && !sonra.is_empty() {
            let mut mesaj = format!("Desteklenmeyen komut: {metin}");
            if let Some(o) = oneri(ad, DSL_KOMUTLARI.iter().copied()) {
                mesaj.push_str(&format!(" — '{o}' mi demek istediniz?"));
            }
            return hata(no, mesaj);
        }
    }
    ozgun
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
    islevler: HashMap<String, Rc<Islev>>,
    gozlemci: &'g mut dyn FnMut(BetikOlay),
    ozet: BetikOzeti,
    derinlik: usize,
    dongu_derinligi: usize,
}

/// Değişkenleri ve işlevleri birden çok çalıştırma arasında tutar (REPL için).
#[derive(Default)]
pub struct Oturum {
    kapsamlar: Vec<HashMap<String, Deger>>,
    islevler: HashMap<String, Rc<Islev>>,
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

/// [`calistir`] gibi, ama değişkenler ve işlevler `oturum`da kalır.
pub fn oturumda_calistir(
    dil: &mut TurkDil,
    oturum: &mut Oturum,
    kaynak: &str,
    kontrol: bool,
    gozlemci: &mut dyn FnMut(BetikOlay),
) -> Result<BetikOzeti> {
    let deyimler = ayristir(kaynak)?;
    let mut kapsamlar = std::mem::take(&mut oturum.kapsamlar);
    if kapsamlar.is_empty() {
        kapsamlar.push(HashMap::new());
    }
    let mut y = Yorumlayici {
        dil,
        kontrol,
        kapsamlar,
        islevler: std::mem::take(&mut oturum.islevler),
        gozlemci,
        ozet: BetikOzeti::default(),
        derinlik: 0,
        dongu_derinligi: 0,
    };
    // İşlevler tanımlandıkları satırdan önce de çağrılabilsin
    y.islevleri_kaydet(&deyimler);
    let sonuc = y.blok(&deyimler);
    // Hata olsa bile o ana kadarki değişkenler oturumda kalır
    y.kapsamlar.truncate(1);
    oturum.kapsamlar = std::mem::take(&mut y.kapsamlar);
    oturum.islevler = std::mem::take(&mut y.islevler);
    match sonuc? {
        Akis::Normal | Akis::Dondur(_) => Ok(y.ozet),
        Akis::Kir | Akis::Devam => unreachable!("döngü dışı kır/devam çalışırken yakalanır"),
    }
}

/// Yalnızca sözdizimini denetler (hiçbir komut çalıştırılmaz).
pub fn sozdizimi_denetle(kaynak: &str) -> Result<()> {
    ayristir(kaynak).map(|_| ())
}

/// Kaynakta kapanmamış `{` var mı? (REPL çok satırlı giriş için)
pub fn blok_acik_mi(kaynak: &str) -> bool {
    let mut derinlik = 0i32;
    for satir in kaynak.lines() {
        let mut tirnak = false;
        let mut kacis = false;
        for c in yorumu_sil(satir).chars() {
            if kacis {
                kacis = false;
                continue;
            }
            match c {
                '\\' if tirnak => kacis = true,
                '"' => tirnak = !tirnak,
                '{' if !tirnak => derinlik += 1,
                '}' if !tirnak => derinlik -= 1,
                _ => {}
            }
        }
    }
    derinlik > 0
}

impl Yorumlayici<'_, '_> {
    fn islevleri_kaydet(&mut self, deyimler: &[Deyim]) {
        for d in deyimler {
            if let Deyim::Islev(islev) = d {
                self.islevler.insert(katla(&islev.ad), Rc::clone(islev));
            }
        }
    }

    fn blok(&mut self, deyimler: &[Deyim]) -> Result<Akis> {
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
            Deyim::Atama { ad, ifade, satir } => {
                let deger = self.degerlendir(ifade, *satir)?;
                self.ata(ad, deger);
            }
            Deyim::Ifade {
                ifade,
                satir,
                kaynak,
            } => {
                if let Ifade::Dsl { ad, ham } = ifade {
                    let deger = self.dsl_calistir(ad, ham, *satir, Some(kaynak))?;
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
                    Deger::Liste(l) => l,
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
                        self.ata(degisken, oge);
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
                    if let Some(o) = oneri(ad, adlar.iter().map(String::as_str)) {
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
            Ifade::Indeks(liste, indeks) => {
                let liste = self.degerlendir(liste, satir)?;
                let indeks = self.degerlendir(indeks, satir)?.sayi("indeks")?;
                let ogeler = match liste {
                    Deger::Liste(l) => l,
                    Deger::Metin(m) => m.chars().map(|c| Deger::Metin(c.to_string())).collect(),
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
                ogeler[gercek as usize].clone()
            }
            Ifade::Dsl { ad, ham } => {
                let deger = self.dsl_calistir(ad, ham, satir, None)?;
                Deger::from(&deger)
            }
            Ifade::Cagri { ad, argumanlar } => {
                let degerler = argumanlar
                    .iter()
                    .map(|a| self.degerlendir(a, satir))
                    .collect::<Result<Vec<_>>>()?;
                self.cagir(ad, degerler, satir)?
            }
        })
    }

    fn cagir(&mut self, ad: &str, argumanlar: Vec<Deger>, satir: usize) -> Result<Deger> {
        let katli = katla(ad);
        if let Some(islev) = self.islevler.get(&katli).cloned() {
            if islev.parametreler.len() != argumanlar.len() {
                return Err(tip_hatasi(
                    satir,
                    format!(
                        "'{}' {} argüman bekliyor, {} verildi",
                        islev.ad,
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
            let yerel: HashMap<String, Deger> =
                islev.parametreler.iter().cloned().zip(argumanlar).collect();
            self.kapsamlar.push(yerel);
            self.derinlik += 1;
            let dongu = std::mem::replace(&mut self.dongu_derinligi, 0);
            let sonuc = self.blok(&islev.govde);
            self.dongu_derinligi = dongu;
            self.derinlik -= 1;
            self.kapsamlar.pop();
            return Ok(match sonuc? {
                Akis::Dondur(d) => d,
                _ => Deger::Yok,
            });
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

    /// Model komutunu, argümanlarındaki betik değişkenlerini yerine koyarak çalıştırır.
    fn dsl_calistir(
        &mut self,
        ad: &str,
        ham: &str,
        satir: usize,
        kaynak: Option<&str>,
    ) -> Result<Value> {
        let argumanlar = self.argumanlari_yerlestir(ham, satir)?;
        let komut = format!("{ad}({argumanlar})");
        (self.gozlemci)(BetikOlay::KomutBasliyor {
            satir,
            kaynak: kaynak.unwrap_or(&komut),
        });
        self.ozet.komut_sayisi += 1;
        self.dil.komut_calistir(&komut, satir, self.kontrol)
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
            let yeni = match IfadeAyristirici::yeni(deger, satir).tamami() {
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
            Ifade::Liste(l) => l.iter().all(|o| self.hesaplanabilir(o)),
            Ifade::Degil(i) | Ifade::Eksi(i) => self.hesaplanabilir(i),
            Ifade::Ikili(_, a, b) | Ifade::Indeks(a, b) => {
                self.hesaplanabilir(a) && self.hesaplanabilir(b)
            }
            Ifade::Cagri { .. } | Ifade::Dsl { .. } => false,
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

fn ifade_satiri(govde: &[Deyim]) -> Option<usize> {
    govde.iter().find_map(|d| match d {
        Deyim::Atama { satir, .. }
        | Deyim::Ifade { satir, .. }
        | Deyim::HamDsl { satir, .. }
        | Deyim::Her { satir, .. }
        | Deyim::Tekrarla { satir, .. }
        | Deyim::Dondur { satir, .. }
        | Deyim::Kir { satir }
        | Deyim::Devam { satir } => Some(*satir),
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
                    Deger::Liste(l) => l.len() as f64,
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
    fn blok_acik_mi_sayar() {
        assert!(blok_acik_mi("eger x {"));
        assert!(!blok_acik_mi("eger x {\n}"));
        assert!(!blok_acik_mi("yazdir(\"{\")"));
    }

    #[test]
    fn katla_turkce() {
        assert_eq!(katla("Eğer"), "eger");
        assert_eq!(katla("İŞLEV"), "islev");
        assert_eq!(katla("döndür"), "dondur");
    }
}
