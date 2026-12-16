//! Model komutlarının ve katmanların yapılandırılmış argümanları.
//!
//! Betik dili (`.turk`) argümanları değer olarak hesaplayıp doğrudan
//! [`Argumanlar`] kurar; katmanlar ve komutlar yalnızca bu yapıyı okur.
//! Metin olarak gelen eski biçimli komutlar (`TurkDil::calistir("egit(10, 4)")`,
//! `VERI_YUKLE: (...)`) tek bir yerde, [`Argumanlar::metinden`] ile çevrilir.

use crate::error::{Result, TurkError};

/// Tek bir argüman değeri.
#[derive(Debug, Clone, PartialEq)]
pub enum Arg {
    Sayi(f64),
    /// Tırnaklı metin
    Metin(String),
    /// Tırnaksız ad: `relu`, `mse`, `devam`
    Ad(String),
    Mantiksal(bool),
    Liste(Vec<Arg>),
    /// İç çağrı: `adam(0.01)`, `yogun(2, 8, relu)`
    Cagri(String, Argumanlar),
    /// Başka bir biçime uymayan eski metin parçası (ör. tırnaksız dosya yolu)
    Ham(String),
    Yok,
}

/// Konumsal ve adlandırılmış argümanlar. Adlar küçük harfe çevrilmiştir.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Argumanlar {
    pub konumsal: Vec<Arg>,
    pub adlandirilmis: Vec<(String, Arg)>,
}

fn sayi_yaz(n: f64) -> String {
    if n.fract() == 0.0 && n.abs() < 1e15 {
        format!("{n:.0}")
    } else {
        format!("{n}")
    }
}

impl Arg {
    /// Metin biçimi: metin ve adlar olduğu gibi, sayılar yazıldığı gibi.
    pub fn metin(&self) -> String {
        match self {
            Arg::Sayi(n) => sayi_yaz(*n),
            Arg::Metin(m) | Arg::Ad(m) | Arg::Ham(m) => m.clone(),
            Arg::Mantiksal(b) => if *b { "true" } else { "false" }.to_string(),
            Arg::Liste(l) => format!(
                "[{}]",
                l.iter().map(Arg::kaynak).collect::<Vec<_>>().join(", ")
            ),
            Arg::Cagri(..) => self.kaynak(),
            Arg::Yok => "yok".to_string(),
        }
    }

    /// Hata mesajları için kaynak biçimi (metinler tırnaklı).
    pub fn kaynak(&self) -> String {
        match self {
            Arg::Metin(m) => format!("\"{m}\""),
            Arg::Cagri(ad, a) => format!("{ad}({})", a.kaynak()),
            diger => diger.metin(),
        }
    }

    /// Sayı; metin ya da ad ise sayıya çevrilmeyi dener.
    pub fn sayi(&self) -> Option<f64> {
        match self {
            Arg::Sayi(n) => Some(*n),
            Arg::Metin(m) | Arg::Ad(m) | Arg::Ham(m) => m.trim().parse().ok(),
            _ => None,
        }
    }

    /// Negatif olmayan tam sayı.
    pub fn tamsayi(&self) -> Option<usize> {
        match self {
            Arg::Sayi(n) if *n >= 0.0 && n.fract() == 0.0 && *n < 1e15 => Some(*n as usize),
            Arg::Sayi(_) => None,
            Arg::Metin(m) | Arg::Ad(m) | Arg::Ham(m) => m.trim().parse().ok(),
            _ => None,
        }
    }

    /// `true`, `1`, `evet`, `doğru` → doğru.
    pub fn mantiksal(&self) -> bool {
        match self {
            Arg::Mantiksal(b) => *b,
            Arg::Sayi(n) => *n == 1.0,
            Arg::Metin(m) | Arg::Ad(m) | Arg::Ham(m) => matches!(
                m.trim().to_lowercase().as_str(),
                "true" | "1" | "evet" | "dogru" | "doğru"
            ),
            _ => false,
        }
    }

    /// Ad ve argümanlar: `adam(0.01)` → (`adam`, [0.01]); `adam` → (`adam`, []).
    pub fn cagri(&self) -> (String, Argumanlar) {
        match self {
            Arg::Cagri(ad, a) => (ad.to_lowercase(), a.clone()),
            diger => (diger.metin().to_lowercase(), Argumanlar::default()),
        }
    }
}

impl Argumanlar {
    /// Hiç argüman yok mu?
    pub fn bos_mu(&self) -> bool {
        self.konumsal.is_empty() && self.adlandirilmis.is_empty()
    }

    /// `i`. konumsal argüman.
    pub fn konum(&self, i: usize) -> Option<&Arg> {
        self.konumsal.get(i)
    }

    /// Verilen adlardan ilk bulunanın değeri.
    pub fn ad(&self, adlar: &[&str]) -> Option<&Arg> {
        adlar.iter().find_map(|a| {
            self.adlandirilmis
                .iter()
                .find(|(k, _)| k == a)
                .map(|(_, d)| d)
        })
    }

    /// Adlandırılmış ya da `konum`daki konumsal argüman.
    pub fn al(&self, adlar: &[&str], konum: usize) -> Option<&Arg> {
        self.ad(adlar).or_else(|| self.konum(konum))
    }

    /// Yalnızca `izinli` adlara ve en çok `azami_konumsal` konumsal değere izin verir.
    /// Yazım hatalı parametreler (`egit(10, 4, sabirr=3)`) sessizce yok sayılmaz.
    pub fn denetle(&self, komut: &str, izinli: &[&str], azami_konumsal: usize) -> Result<()> {
        for (anahtar, _) in &self.adlandirilmis {
            if !izinli.contains(&anahtar.as_str()) {
                let gecerli = if izinli.is_empty() {
                    "bu katman yalnızca konumsal parametre alır".to_string()
                } else {
                    format!("geçerli adlar: {}", izinli.join(", "))
                };
                return Err(TurkError::SyntaxError(format!(
                    "{komut}: bilinmeyen parametre '{anahtar}' ({gecerli})"
                )));
            }
        }
        if self.konumsal.len() > azami_konumsal {
            return Err(TurkError::SyntaxError(format!(
                "{komut}: en fazla {azami_konumsal} konumsal parametre alır, {} verildi",
                self.konumsal.len()
            )));
        }
        Ok(())
    }

    /// Kaynak biçimi: `2, 8, "relu"`.
    pub fn kaynak(&self) -> String {
        self.konumsal
            .iter()
            .map(Arg::kaynak)
            .chain(
                self.adlandirilmis
                    .iter()
                    .map(|(k, d)| format!("{k}={}", d.kaynak())),
            )
            .collect::<Vec<_>>()
            .join(", ")
    }

    /// Eski metin biçimini çevirir: `2, 8, relu`, `adam(0.01), loss=mse`,
    /// `"veri.csv", bolme: 0.2`.
    pub fn metinden(metin: &str) -> Argumanlar {
        let mut a = Argumanlar::default();
        if metin.trim().is_empty() {
            return a;
        }
        for parca in ust_duzey_bol(metin) {
            let parca = parca.trim();
            if parca.is_empty() {
                continue;
            }
            match anahtar_ayirici(parca) {
                Some(i) => a.adlandirilmis.push((
                    parca[..i].trim().trim_matches('"').to_lowercase(),
                    tek_arg(&parca[i + 1..]),
                )),
                None => a.konumsal.push(tek_arg(parca)),
            }
        }
        a
    }
}

/// Tek bir argümanın metin biçimini çevirir.
fn tek_arg(s: &str) -> Arg {
    let s = s.trim();
    if let Some(ic) = tirnak_ici(s) {
        return Arg::Metin(ic.to_string());
    }
    if let Ok(n) = s.parse::<f64>() {
        if n.is_finite() {
            return Arg::Sayi(n);
        }
    }
    if let Some(ic) = s.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
        if ic.trim().is_empty() {
            return Arg::Liste(Vec::new());
        }
        return Arg::Liste(ust_duzey_bol(ic).into_iter().map(tek_arg).collect());
    }
    if let (Some(ac), true) = (s.find('('), s.ends_with(')')) {
        let ad = s[..ac].trim();
        if ad_mi(ad) {
            return Arg::Cagri(
                ad.to_lowercase(),
                Argumanlar::metinden(&s[ac + 1..s.len() - 1]),
            );
        }
    }
    if ad_mi(s) {
        return Arg::Ad(s.to_string());
    }
    Arg::Ham(s.trim_matches('"').to_string())
}

fn ad_mi(s: &str) -> bool {
    let mut k = s.chars();
    matches!(k.next(), Some(c) if c == '_' || c.is_alphabetic())
        && k.all(|c| c == '_' || c.is_alphanumeric())
}

/// `"metin"` ya da `'metin'` içindeki değer (bütün parça tırnaklı olmalı).
fn tirnak_ici(s: &str) -> Option<&str> {
    let s = s.trim();
    if s.len() >= 2
        && ((s.starts_with('"') && s.ends_with('"')) || (s.starts_with('\'') && s.ends_with('\'')))
    {
        Some(&s[1..s.len() - 1])
    } else {
        None
    }
}

/// Virgülleri yalnızca en üst düzeyde böler: parantez, köşeli parantez ve
/// tırnak içindeki virgüller korunur.
pub(crate) fn ust_duzey_bol(icerik: &str) -> Vec<&str> {
    let mut parcalar = Vec::new();
    let mut derinlik = 0i32;
    let mut tirnak: Option<char> = None;
    let mut bas = 0;
    for (i, c) in icerik.char_indices() {
        match (tirnak, c) {
            (Some(t), _) if c == t => tirnak = None,
            (Some(_), _) => {}
            (None, '"') | (None, '\'') => tirnak = Some(c),
            (None, '(') | (None, '[') => derinlik += 1,
            (None, ')') | (None, ']') => derinlik -= 1,
            (None, ',') if derinlik == 0 => {
                parcalar.push(&icerik[bas..i]);
                bas = i + 1;
            }
            _ => {}
        }
    }
    parcalar.push(&icerik[bas..]);
    parcalar
}

/// `anahtar=deger` / `anahtar: deger` parçasında ayırıcının konumu. Ayırıcı
/// bir parantezden sonra geliyorsa (`adam(lr=0.01)`) ya da parça tırnaklıysa
/// anahtar-değer sayılmaz. `==` karşılaştırmadır, ayırıcı değil.
fn anahtar_ayirici(kisim: &str) -> Option<usize> {
    if tirnak_ici(kisim).is_some() {
        return None;
    }
    let sinir = kisim.find('(').unwrap_or(usize::MAX);
    let (i, c) = kisim.char_indices().find(|&(_, c)| c == ':' || c == '=')?;
    if i >= sinir || (c == '=' && kisim[i + 1..].starts_with('=')) {
        return None;
    }
    ad_mi(kisim[..i].trim().trim_matches('"')).then_some(i)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metinden_cevirme() {
        let a =
            Argumanlar::metinden(r#"2, 8, relu, "x, y", [1, [2, 3]], adam(lr=0.01), Kayip: mse"#);
        assert_eq!(
            a.konumsal,
            vec![
                Arg::Sayi(2.0),
                Arg::Sayi(8.0),
                Arg::Ad("relu".into()),
                Arg::Metin("x, y".into()),
                Arg::Liste(vec![
                    Arg::Sayi(1.0),
                    Arg::Liste(vec![Arg::Sayi(2.0), Arg::Sayi(3.0)])
                ]),
                Arg::Cagri(
                    "adam".into(),
                    Argumanlar {
                        konumsal: vec![],
                        adlandirilmis: vec![("lr".into(), Arg::Sayi(0.01))]
                    }
                ),
            ]
        );
        assert_eq!(
            a.adlandirilmis,
            vec![("kayip".into(), Arg::Ad("mse".into()))]
        );
        assert_eq!(
            Argumanlar::metinden("veri/x.csv").konumsal,
            vec![Arg::Ham("veri/x.csv".into())]
        );
        assert!(Argumanlar::metinden("  ").bos_mu());
    }

    #[test]
    fn erisim_ve_denetim() {
        let a = Argumanlar::metinden("10, 4, sabir=3, devam_et=evet");
        assert_eq!(a.al(&["epoch"], 0).and_then(Arg::tamsayi), Some(10));
        assert_eq!(
            a.al(&["sabir", "patience"], 9).and_then(Arg::tamsayi),
            Some(3)
        );
        assert!(a.ad(&["devam_et"]).unwrap().mantiksal());
        assert!(a.denetle("egit", &["sabir", "devam_et"], 2).is_ok());
        let e = a.denetle("egit", &["sabir"], 2).unwrap_err().to_string();
        assert!(e.contains("bilinmeyen parametre 'devam_et'"), "{e}");
        let e = a
            .denetle("egit", &["sabir", "devam_et"], 1)
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("en fazla 1 konumsal parametre alır, 2 verildi"),
            "{e}"
        );
        assert_eq!(Arg::Sayi(2.5).tamsayi(), None);
        assert_eq!(Arg::Sayi(-1.0).tamsayi(), None);
        assert_eq!(a.kaynak(), "10, 4, sabir=3, devam_et=evet");
    }
}
