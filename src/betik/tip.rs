//! İsteğe bağlı (kademeli) tipler: `x: Sayı = 1`, `işlev f(a: Liste[Sayı]) -> Sayı`.
//!
//! Tip yazılmayan yerler `Herhangi` sayılır ve hiçbir denetime girmez. Tip
//! yazılan değişken, parametre ve dönüş değerleri hem çalışırken hem de
//! `turk denetle`de (çalıştırmadan) denetlenir.

use std::fmt;

use super::{katla, oneri, Deger};

/// Betikte yazılabilen tip.
#[derive(Debug, Clone, PartialEq)]
pub(super) enum Tip {
    /// Tip yazılmamış ya da bilinmiyor: her değer uyar
    Herhangi,
    Sayi,
    Metin,
    Mantiksal,
    /// `Liste` (öğe tipi `Herhangi`) ya da `Liste[Sayı]`
    Liste(Box<Tip>),
    /// `Sözlük` ya da `Sözlük[Sayı]` / `Sözlük[Metin, Sayı]` (değer tipi;
    /// anahtarlar her zaman metindir)
    Sozluk(Box<Tip>),
    Demet,
    Model,
    Katman,
    Veri,
    Optimizer,
    Modul,
    Yok,
    /// `yapı` adı (ya da tanınmayan bir ad)
    Ad(String),
}

/// Tip adları (katlanmış yazılış → gösterim).
pub(super) const TIP_ADLARI: &[&str] = &[
    "Sayı",
    "Metin",
    "Mantıksal",
    "Liste",
    "Sözlük",
    "Demet",
    "Model",
    "Katman",
    "Veri",
    "Optimizer",
    "Yok",
    "Herhangi",
];

impl Tip {
    /// Parametresiz tip adı (`Sayı`, `sayi`, `Liste`).
    pub(super) fn addan(ad: &str) -> Tip {
        match katla(ad).as_str() {
            "sayi" => Tip::Sayi,
            "metin" => Tip::Metin,
            "mantiksal" => Tip::Mantiksal,
            "liste" => Tip::Liste(Box::new(Tip::Herhangi)),
            "sozluk" => Tip::Sozluk(Box::new(Tip::Herhangi)),
            "demet" => Tip::Demet,
            "model" => Tip::Model,
            "katman" => Tip::Katman,
            "veri" => Tip::Veri,
            "optimizer" => Tip::Optimizer,
            "yok" => Tip::Yok,
            "herhangi" => Tip::Herhangi,
            _ => Tip::Ad(ad.to_string()),
        }
    }

    /// Tanınmayan ad varsa hata metni (öneriyle). `yapilar`: tanımlı yapı
    /// adları (yazıldıkları gibi).
    pub(super) fn bilinmeyen<'a>(
        &self,
        yapilar: impl Iterator<Item = &'a str> + Clone,
    ) -> Option<String> {
        match self {
            Tip::Ad(ad) => {
                if yapilar.clone().any(|y| katla(y) == katla(ad)) {
                    return None;
                }
                let mut m = format!("Bilinmeyen tip '{ad}'");
                if let Some(o) = oneri(ad, TIP_ADLARI.iter().copied().chain(yapilar)) {
                    m.push_str(&format!(" — '{o}' mi demek istediniz?"));
                }
                Some(m)
            }
            Tip::Liste(t) | Tip::Sozluk(t) => t.bilinmeyen(yapilar),
            _ => None,
        }
    }

    /// Değer bu tipe uyuyor mu? (Listelerde ve sözlüklerde her öğe denetlenir.)
    pub(super) fn uyar(&self, d: &Deger) -> bool {
        match (self, d) {
            (Tip::Herhangi, _) => true,
            (Tip::Sayi, Deger::Sayi(_))
            | (Tip::Metin, Deger::Metin(_))
            | (Tip::Mantiksal, Deger::Mantiksal(_))
            | (Tip::Demet, Deger::Demet(_))
            | (Tip::Model, Deger::Model(_))
            | (Tip::Katman, Deger::Katman(_))
            | (Tip::Veri, Deger::Veri(_))
            | (Tip::Optimizer, Deger::Optimizer(_))
            | (Tip::Modul, Deger::Modul(_))
            | (Tip::Yok, Deger::Yok) => true,
            (Tip::Liste(t), Deger::Liste(l)) => l.iter().all(|o| t.uyar(o)),
            (Tip::Sozluk(t), Deger::Sozluk(s)) => s.iter().all(|(_, o)| t.uyar(o)),
            (Tip::Ad(a), Deger::Yapi(y)) => katla(a) == katla(y.ad()),
            _ => false,
        }
    }

    /// Statik denetim: `gelen` tipindeki bir ifade bu tipe verilebilir mi?
    /// Bilinmeyen (`Herhangi`) her iki yönde de uyar.
    pub(super) fn kabul_eder(&self, gelen: &Tip) -> bool {
        match (self, gelen) {
            (Tip::Herhangi, _) | (_, Tip::Herhangi) => true,
            (Tip::Liste(a), Tip::Liste(b)) | (Tip::Sozluk(a), Tip::Sozluk(b)) => a.kabul_eder(b),
            (Tip::Ad(a), Tip::Ad(b)) => katla(a) == katla(b),
            (a, b) => a == b,
        }
    }

    /// Bir değerin tipi (mesajlar ve çıkarım için).
    pub(super) fn degerin(d: &Deger) -> Tip {
        match d {
            Deger::Sayi(_) => Tip::Sayi,
            Deger::Metin(_) => Tip::Metin,
            Deger::Mantiksal(_) => Tip::Mantiksal,
            Deger::Liste(l) => Tip::Liste(Box::new(ortak(l.iter().map(Tip::degerin)))),
            Deger::Sozluk(s) => {
                Tip::Sozluk(Box::new(ortak(s.iter().map(|(_, d)| Tip::degerin(d)))))
            }
            Deger::Demet(_) => Tip::Demet,
            Deger::Model(_) => Tip::Model,
            Deger::Katman(_) => Tip::Katman,
            Deger::Veri(_) => Tip::Veri,
            Deger::Optimizer(_) => Tip::Optimizer,
            Deger::Modul(_) => Tip::Modul,
            Deger::Yapi(y) => Tip::Ad(y.ad().to_string()),
            Deger::Yok => Tip::Yok,
        }
    }

    /// Aritmetikte sayı gibi davranır mı? (`doğru + 1` → 2)
    pub(super) fn sayisal_olabilir(&self) -> bool {
        matches!(self, Tip::Sayi | Tip::Mantiksal | Tip::Herhangi)
    }
}

/// Öğe tiplerinin ortağı: hepsi aynıysa o, değilse (ya da boşsa) `Herhangi`.
pub(super) fn ortak(mut tipler: impl Iterator<Item = Tip>) -> Tip {
    let Some(ilk) = tipler.next() else {
        return Tip::Herhangi;
    };
    if tipler.all(|t| t == ilk) {
        ilk
    } else {
        Tip::Herhangi
    }
}

impl fmt::Display for Tip {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Tip::Herhangi => write!(f, "Herhangi"),
            Tip::Sayi => write!(f, "Sayı"),
            Tip::Metin => write!(f, "Metin"),
            Tip::Mantiksal => write!(f, "Mantıksal"),
            Tip::Liste(t) if **t == Tip::Herhangi => write!(f, "Liste"),
            Tip::Liste(t) => write!(f, "Liste[{t}]"),
            Tip::Sozluk(t) if **t == Tip::Herhangi => write!(f, "Sözlük"),
            Tip::Sozluk(t) => write!(f, "Sözlük[{t}]"),
            Tip::Demet => write!(f, "Demet"),
            Tip::Model => write!(f, "Model"),
            Tip::Katman => write!(f, "Katman"),
            Tip::Veri => write!(f, "Veri"),
            Tip::Optimizer => write!(f, "Optimizer"),
            Tip::Modul => write!(f, "Modül"),
            Tip::Yok => write!(f, "Yok"),
            Tip::Ad(a) => write!(f, "{a}"),
        }
    }
}
