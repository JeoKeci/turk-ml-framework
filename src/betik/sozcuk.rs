//! TÜRK betik dilinin sözcük çözümleyicisi (lexer).
//!
//! Kaynağı konumlu sözcüklere (token) böler: adlar, sayılar, metinler,
//! işleçler ve satır sonları. Anahtar sözcükler ayrı tür değildir; ayrıştırıcı
//! bir adı bağlamına göre (`eğer`, `her`, `ve`, …) Türkçe karakterleri
//! katlayarak tanır, böylece `eğer` ile `eger` aynıdır.
//!
//! Açık bir `(` ya da `[` içindeki satır sonları sözcük üretmez: bir deyim
//! parantez kapanana kadar birden çok satıra yayılabilir. `{` satır sonlarını
//! etkilemez; blokların içindeki deyimler yine satır sonuyla ayrılır.

use crate::error::{Result, TurkError};

/// Sözcük türü.
#[derive(Debug, Clone, PartialEq)]
pub(super) enum Tur {
    /// Tanımlayıcı ya da anahtar sözcük (yazıldığı gibi).
    Ad(String),
    Sayi(f64),
    Metin(String),
    /// İşleç ya da ayraç: `==`, `(`, `,`, …
    Sembol(&'static str),
    /// Dilde anlamı olmayan karakter. Yalnızca ham model komutu
    /// argümanlarında geçerlidir; ifadede ayrıştırıcı hata verir.
    Bilinmeyen(char),
    /// Deyim sonu (parantez dışındaki satır sonu).
    YeniSatir,
    Son,
}

/// Konumlu sözcük.
#[derive(Debug, Clone)]
pub(super) struct Sozcuk {
    pub tur: Tur,
    /// 1'den başlayan satır
    pub satir: usize,
    /// 1'den başlayan sütun (karakter olarak)
    pub sutun: usize,
    /// Kaynaktaki bayt aralığı
    pub bas: usize,
    pub son: usize,
}

/// Yorum: `#` ya da `//` ile başlayıp satır sonuna kadar süren metin.
/// Yorumlar sözcük üretmez; biçimlendirici ([`super::bicim`]) korumak için
/// kaynaktaki yerlerini ayrıca alır.
#[derive(Debug, Clone)]
pub(super) struct Yorum {
    /// 1'den başlayan satır
    pub satir: usize,
    /// Kaynaktaki bayt aralığı (`#` ya da `//` dahil, satır sonu hariç)
    pub bas: usize,
    pub son: usize,
}

/// Sözcüklere bölmenin bütün çıktısı.
struct Bolum {
    sozcukler: Vec<Sozcuk>,
    /// Dosya sonunda kapanmamış kalan ayraçlar: (ayraç, satır, sütun)
    acik: Vec<(char, usize, usize)>,
    yorumlar: Vec<Yorum>,
}

/// İki karakterli semboller önce denenir.
const SEMBOLLER: &[&str] = &[
    "==", "!=", "<=", ">=", "&&", "||", "->", "(", ")", "[", "]", "{", "}", ",", "=", "<", ">",
    "+", "-", "*", "/", "%", "!", ":", ".",
];

pub(super) fn ad_karakteri_mi(c: char, ilk: bool) -> bool {
    c == '_' || c.is_alphabetic() || (!ilk && c.is_numeric())
}

/// Sözdizimi hatası: `Satır N, sütun M: mesaj`.
pub(super) fn konumlu_hata(satir: usize, sutun: usize, mesaj: impl std::fmt::Display) -> TurkError {
    TurkError::SyntaxError(format!("Satır {satir}, sütun {sutun}: {mesaj}"))
}

struct Cozumleyici<'a> {
    kaynak: &'a str,
    i: usize,
    satir: usize,
    satir_bas: usize,
    /// Açık `(` ve `[` ayraçları: (ayraç, satır, sütun)
    acik: Vec<(char, usize, usize)>,
    sozcukler: Vec<Sozcuk>,
    yorumlar: Vec<Yorum>,
}

impl Cozumleyici<'_> {
    fn sutun(&self, bayt: usize) -> usize {
        self.kaynak[self.satir_bas..bayt].chars().count() + 1
    }

    fn ekle(&mut self, tur: Tur, bas: usize, son: usize) {
        let sutun = self.sutun(bas);
        self.sozcukler.push(Sozcuk {
            tur,
            satir: self.satir,
            sutun,
            bas,
            son,
        });
    }

    fn hata(&self, bayt: usize, mesaj: impl std::fmt::Display) -> TurkError {
        konumlu_hata(self.satir, self.sutun(bayt), mesaj)
    }

    fn calis(mut self) -> Result<Bolum> {
        let bayt = self.kaynak.as_bytes();
        while let Some(c) = self.kaynak[self.i..].chars().next() {
            let bas = self.i;
            match c {
                '\n' => {
                    if self.acik.is_empty()
                        && !matches!(
                            self.sozcukler.last().map(|s| &s.tur),
                            None | Some(Tur::YeniSatir)
                        )
                    {
                        self.ekle(Tur::YeniSatir, bas, bas + 1);
                    }
                    self.i += 1;
                    self.satir += 1;
                    self.satir_bas = self.i;
                }
                // Bazı Windows düzenleyicileri dosyanın başına BOM koyar
                '\u{feff}' if bas == 0 => {
                    self.i += c.len_utf8();
                    self.satir_bas = self.i;
                }
                c if c.is_whitespace() => self.i += c.len_utf8(),
                '#' => self.yorum(),
                '/' if bayt.get(self.i + 1) == Some(&b'/') => self.yorum(),
                '"' | '\'' => self.metin(c)?,
                c if c.is_ascii_digit()
                    || (c == '.' && bayt.get(self.i + 1).is_some_and(u8::is_ascii_digit)) =>
                {
                    self.sayi()?
                }
                c if ad_karakteri_mi(c, true) => {
                    let son = self.kaynak[bas..]
                        .char_indices()
                        .find(|&(j, ch)| !ad_karakteri_mi(ch, j == 0))
                        .map_or(self.kaynak.len(), |(j, _)| bas + j);
                    self.ekle(Tur::Ad(self.kaynak[bas..son].to_string()), bas, son);
                    self.i = son;
                }
                _ => {
                    let kalan = &self.kaynak[bas..];
                    if let Some(&s) = SEMBOLLER.iter().find(|s| kalan.starts_with(**s)) {
                        match s {
                            "(" | "[" => {
                                let sutun = self.sutun(bas);
                                self.acik.push((c, self.satir, sutun));
                            }
                            ")" | "]" => {
                                self.acik.pop();
                            }
                            _ => {}
                        }
                        self.ekle(Tur::Sembol(s), bas, bas + s.len());
                        self.i += s.len();
                    } else {
                        self.ekle(Tur::Bilinmeyen(c), bas, bas + c.len_utf8());
                        self.i += c.len_utf8();
                    }
                }
            }
        }
        let son = self.kaynak.len();
        if !matches!(
            self.sozcukler.last().map(|s| &s.tur),
            None | Some(Tur::YeniSatir)
        ) {
            self.ekle(Tur::YeniSatir, son, son);
        }
        self.ekle(Tur::Son, son, son);
        Ok(Bolum {
            sozcukler: self.sozcukler,
            acik: self.acik,
            yorumlar: self.yorumlar,
        })
    }

    /// Yorumu satır sonuna kadar atlar ve yerini kaydeder.
    fn yorum(&mut self) {
        let bas = self.i;
        self.i = self.kaynak[self.i..]
            .find('\n')
            .map_or(self.kaynak.len(), |j| self.i + j);
        self.yorumlar.push(Yorum {
            satir: self.satir,
            bas,
            son: self.i,
        });
    }

    fn metin(&mut self, tirnak: char) -> Result<()> {
        let bas = self.i;
        let mut sonuc = String::new();
        let mut kacis = false;
        for (j, c) in self.kaynak[bas + 1..].char_indices() {
            if c == '\n' {
                break;
            }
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
                let son = bas + 1 + j + 1;
                self.ekle(Tur::Metin(sonuc), bas, son);
                self.i = son;
                return Ok(());
            } else {
                sonuc.push(c);
            }
        }
        Err(self.hata(bas, "Kapanmayan tırnak"))
    }

    fn sayi(&mut self) -> Result<()> {
        let bas = self.i;
        let mut son = bas;
        let mut onceki_e = false;
        for (j, c) in self.kaynak[bas..].char_indices() {
            let uygun = c.is_ascii_digit()
                || c == '.'
                || c == 'e'
                || c == 'E'
                || ((c == '-' || c == '+') && onceki_e);
            if !uygun {
                break;
            }
            onceki_e = c == 'e' || c == 'E';
            son = bas + j + 1;
        }
        let metin = &self.kaynak[bas..son];
        let n = metin
            .parse::<f64>()
            .map_err(|_| self.hata(bas, format!("Geçersiz sayı '{metin}'")))?;
        self.ekle(Tur::Sayi(n), bas, son);
        self.i = son;
        Ok(())
    }
}

/// Kaynağı sözcüklere böler. Sonuç her zaman `YeniSatir`, `Son` ile biter.
pub(super) fn sozcuklere_bol(kaynak: &str) -> Result<Vec<Sozcuk>> {
    yorumlarla_bol(kaynak).map(|(sozcukler, _)| sozcukler)
}

/// [`sozcuklere_bol`] gibi; yorumların yerlerini de döndürür.
pub(super) fn yorumlarla_bol(kaynak: &str) -> Result<(Vec<Sozcuk>, Vec<Yorum>)> {
    let bolum = cozumle(kaynak)?;
    match bolum.acik.last() {
        Some(&(c, satir, sutun)) => Err(konumlu_hata(satir, sutun, format!("Kapanmayan '{c}'"))),
        None => Ok((bolum.sozcukler, bolum.yorumlar)),
    }
}

fn cozumle(kaynak: &str) -> Result<Bolum> {
    Cozumleyici {
        kaynak,
        i: 0,
        satir: 1,
        satir_bas: 0,
        acik: Vec::new(),
        sozcukler: Vec::new(),
        yorumlar: Vec::new(),
    }
    .calis()
}

/// Kaynak bir blok ya da parantez açık bırakıyor mu? (REPL'de çok satırlı
/// giriş için.) Sözcüklere bölünemeyen kaynak açık sayılmaz: hata hemen
/// gösterilsin.
pub(super) fn acik_mi(kaynak: &str) -> bool {
    let Ok(bolum) = cozumle(kaynak) else {
        return false;
    };
    let mut blok = 0i64;
    let mut parantez = 0i64;
    for s in &bolum.sozcukler {
        match s.tur {
            Tur::Sembol("{") => blok += 1,
            Tur::Sembol("}") => blok -= 1,
            Tur::Sembol("(") | Tur::Sembol("[") => parantez += 1,
            Tur::Sembol(")") | Tur::Sembol("]") => parantez -= 1,
            _ => {}
        }
    }
    blok > 0 || parantez > 0
}

/// Kaynak parçasını tek satırlık metne çevirir: her satırın yorumu silinir,
/// satırlar kırpılıp tek boşlukla birleştirilir. Tek satırlık parça olduğu
/// gibi kalır (kırpılmış olarak).
pub(super) fn tek_satir(parca: &str) -> String {
    if !parca.contains('\n') {
        return parca.trim().to_string();
    }
    parca
        .lines()
        .map(|s| super::yorumu_sil(s).trim())
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tek_satir_tirnak_icindeki_yorum_isaretini_korur() {
        let parca = "(\n  'a // b # c', # yorum\n  \"d # e\", 'it\\'s // x'\n)";
        assert_eq!(
            tek_satir(parca),
            "( 'a // b # c', \"d # e\", 'it\\'s // x' )"
        );
    }

    fn turler(k: &str) -> Vec<Tur> {
        sozcuklere_bol(k)
            .unwrap()
            .into_iter()
            .map(|s| s.tur)
            .collect()
    }

    #[test]
    fn temel_sozcukler_ve_konumlar() {
        let s = sozcuklere_bol("eğer x >= 1.5 {\n  yazdır(\"a\\n\")  # yorum\n}").unwrap();
        let t: Vec<_> = s.iter().map(|s| s.tur.clone()).collect();
        assert_eq!(
            t,
            vec![
                Tur::Ad("eğer".into()),
                Tur::Ad("x".into()),
                Tur::Sembol(">="),
                Tur::Sayi(1.5),
                Tur::Sembol("{"),
                Tur::YeniSatir,
                Tur::Ad("yazdır".into()),
                Tur::Sembol("("),
                Tur::Metin("a\n".into()),
                Tur::Sembol(")"),
                Tur::YeniSatir,
                Tur::Sembol("}"),
                Tur::YeniSatir,
                Tur::Son,
            ]
        );
        // Sütunlar karakter olarak sayılır (ğ iki bayt)
        assert_eq!((s[1].satir, s[1].sutun), (1, 6));
        assert_eq!((s[6].satir, s[6].sutun), (2, 3));
    }

    #[test]
    fn parantez_icinde_satir_sonu_yok() {
        assert_eq!(
            turler("f(1,\n  2)\n\n\ng"),
            vec![
                Tur::Ad("f".into()),
                Tur::Sembol("("),
                Tur::Sayi(1.0),
                Tur::Sembol(","),
                Tur::Sayi(2.0),
                Tur::Sembol(")"),
                Tur::YeniSatir,
                Tur::Ad("g".into()),
                Tur::YeniSatir,
                Tur::Son,
            ]
        );
    }

    #[test]
    fn hatalar_konumlu() {
        let e = sozcuklere_bol("x = 1\ny = \"açık").unwrap_err().to_string();
        assert!(
            e.contains("Satır 2, sütun 5") && e.contains("tırnak"),
            "{e}"
        );
        let e = sozcuklere_bol("x = (1 +\n  [2,\n").unwrap_err().to_string();
        assert!(
            e.contains("Satır 2, sütun 3") && e.contains("Kapanmayan '['"),
            "{e}"
        );
        let e = sozcuklere_bol("x = 1.2.3").unwrap_err().to_string();
        assert!(e.contains("Satır 1, sütun 5") && e.contains("1.2.3"), "{e}");
    }

    #[test]
    fn acik_blok_ve_parantez() {
        assert!(acik_mi("eğer x {\n yazdir(1)"));
        assert!(acik_mi("f(1,"));
        assert!(!acik_mi("f(1)\n{\n}"));
        assert!(!acik_mi("yazdir(\"{\")"));
    }
}
