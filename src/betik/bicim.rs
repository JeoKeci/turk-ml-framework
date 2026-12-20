//! `turk bicimle`: TÜRK betiklerinin biçimlendiricisi.
//!
//! Sözcük tabanlı çalışır: kaynağı [`super::sozcuk`] ile sözcüklere böler,
//! sözcükleri ve satır yapısını olduğu gibi bırakır; yalnızca şunları düzenler:
//!
//! - girinti: her açık `{`, `(` ya da `[` düzeyi için 4 boşluk,
//! - sözcükler arasındaki boşluklar (`a=1` → `a = 1`, `f( x ,y )` → `f(x, y)`),
//! - boş satırlar: art arda olanlar teke iner; dosya başında, sonunda, `{`
//!   sonrasında ve `}` öncesinde silinir,
//! - satır sonundaki boşluklar; dosya tek bir satır sonuyla biter.
//!
//! Yorumlar korunur. Model komutlarının argümanları (`katman_ekle(...)`,
//! `VERI_YUKLE: ...`) eski ayrıştırıcıya ham metin olarak gittiği için
//! içlerindeki boşluklara dokunulmaz.
//!
//! Her biçimlendirmenin sonunda çıktı yeniden sözcüklere bölünür ve sözcük
//! dizisinin, yorumların ve model komutu argümanlarının değişmediği denetlenir;
//! değiştiyse çıktı verilmez, hata döner. Sözdizimi hatası olan kaynak
//! biçimlendirilmez.

use super::ayristirici::ayristir;
use super::sozcuk::{tek_satir, yorumlarla_bol, Sozcuk, Tur, Yorum};
use super::{katla, DSL_KOMUTLARI};
use crate::error::{Result, TurkError};

/// Bir girinti düzeyi.
const GIRINTI: &str = "    ";

/// Kaynağı biçimlendirir. Kaynak zaten biçimliyse aynı metin döner.
///
/// Sözdizimi hatası varsa hata döner ve hiçbir şey üretilmez.
pub fn bicimle(kaynak: &str) -> Result<String> {
    ayristir(kaynak)?;
    let (sozcukler, yorumlar) = yorumlarla_bol(kaynak)?;
    let cikti = Bicimleyici::yeni(kaynak, &sozcukler, &yorumlar).calis();
    dogrula(kaynak, &sozcukler, &yorumlar, &cikti)?;
    Ok(cikti)
}

/// Satırdaki bir öğe: sözcük ya da yorum (dizindeki sırasıyla).
#[derive(Clone, Copy)]
enum Oge {
    Sozcuk(usize),
    Yorum(usize),
}

struct Bicimleyici<'a> {
    kaynak: &'a str,
    s: &'a [Sozcuk],
    yorumlar: &'a [Yorum],
    /// `ham[i]`: `i`. sözcükten önceki boşluk kaynaktaki gibi kalır
    /// (model komutu argümanlarının içi).
    ham: Vec<bool>,
}

impl<'a> Bicimleyici<'a> {
    fn yeni(kaynak: &'a str, s: &'a [Sozcuk], yorumlar: &'a [Yorum]) -> Self {
        let mut ham = vec![false; s.len()];
        for (bas, son) in ham_bolgeler(s) {
            for h in &mut ham[bas..=son] {
                *h = true;
            }
        }
        Self {
            kaynak,
            s,
            yorumlar,
            ham,
        }
    }

    /// Sözcükleri ve yorumları özgün satırlarına göre gruplar.
    fn satirlar(&self) -> Vec<(usize, Vec<Oge>)> {
        let mut ogeler: Vec<(usize, usize, Oge)> = self
            .s
            .iter()
            .enumerate()
            .filter(|(_, s)| !matches!(s.tur, Tur::YeniSatir | Tur::Son))
            .map(|(i, s)| (s.satir, s.bas, Oge::Sozcuk(i)))
            .chain(
                self.yorumlar
                    .iter()
                    .enumerate()
                    .map(|(i, y)| (y.satir, y.bas, Oge::Yorum(i))),
            )
            .collect();
        ogeler.sort_by_key(|&(_, bas, _)| bas);
        let mut satirlar: Vec<(usize, Vec<Oge>)> = Vec::new();
        for (satir, _, oge) in ogeler {
            match satirlar.last_mut() {
                Some((s, v)) if *s == satir => v.push(oge),
                _ => satirlar.push((satir, vec![oge])),
            }
        }
        satirlar
    }

    fn calis(&self) -> String {
        let satir_sonu = if self.kaynak.contains("\r\n") {
            "\r\n"
        } else {
            "\n"
        };
        // Açık ayraçlar: (ayraç, içindeki satırların girinti düzeyi)
        let mut yigin: Vec<(&str, usize)> = Vec::new();
        let mut cikti: Vec<String> = Vec::new();
        let mut onceki_satir: Option<usize> = None;
        let mut onceki_acilis = false;

        for (satir, ogeler) in self.satirlar() {
            // Satır başındaki kapanışlar satırın kendisini de geri çeker
            let mut k = 0;
            while let Some(Oge::Sozcuk(i)) = ogeler.get(k) {
                if !kapanis_mi(&self.s[*i].tur) {
                    break;
                }
                yigin.pop();
                k += 1;
            }
            let duzey = yigin.last().map_or(0, |&(_, d)| d);

            let kapanisla_basliyor = k > 0;
            if let Some(o) = onceki_satir {
                if satir > o + 1 && !onceki_acilis && !kapanisla_basliyor {
                    cikti.push(String::new());
                }
            }

            let mut metin = GIRINTI.repeat(duzey);
            let mut onceki: Option<usize> = None;
            for (j, oge) in ogeler.iter().enumerate() {
                match *oge {
                    Oge::Sozcuk(i) => {
                        if let Some(p) = onceki {
                            metin.push_str(&self.bosluk(p, i, &yigin));
                        }
                        let s = &self.s[i];
                        metin.push_str(&self.kaynak[s.bas..s.son]);
                        if j >= k {
                            match s.tur {
                                Tur::Sembol(a @ ("(" | "[" | "{")) => yigin.push((a, duzey + 1)),
                                Tur::Sembol(")" | "]" | "}") => {
                                    yigin.pop();
                                }
                                _ => {}
                            }
                        }
                        onceki = Some(i);
                    }
                    Oge::Yorum(y) => {
                        let y = &self.yorumlar[y];
                        if let Some(p) = onceki {
                            let ara = &self.kaynak[self.s[p].son..y.bas];
                            metin.push_str(&" ".repeat(ara.chars().count().max(1)));
                        }
                        metin.push_str(self.kaynak[y.bas..y.son].trim_end());
                    }
                }
            }
            onceki_acilis = onceki.is_some_and(|i| acilis_mi(&self.s[i].tur));
            cikti.push(metin);
            onceki_satir = Some(satir);
        }

        if cikti.is_empty() {
            return String::new();
        }
        let mut sonuc = cikti.join(satir_sonu);
        sonuc.push_str(satir_sonu);
        sonuc
    }

    /// Önceki sözcüğe göre sözcükten önce yazılacak boşluk (aynı satırda).
    fn bosluk(&self, p: usize, i: usize, yigin: &[(&str, usize)]) -> String {
        let (onceki, simdiki) = (&self.s[p], &self.s[i]);
        let ozgun = &self.kaynak[onceki.son..simdiki.bas];
        if self.ham[i] {
            return ozgun.to_string();
        }
        let tek = |b: bool| if b { " " } else { "" }.to_string();
        let ozgunde_var = !ozgun.is_empty();
        let ic_ayrac = yigin.last().map(|&(a, _)| a);
        match (&onceki.tur, &simdiki.tur) {
            // `2.5 .x` bitişik yazılırsa `2.5.` tek (geçersiz) sayı olarak okunur
            (Tur::Sayi(_), Tur::Sembol(".")) => tek(true),
            (_, Tur::Sembol(")" | "]" | "," | "." | ":")) => tek(false),
            (Tur::Sembol("(" | "[" | "."), _) => tek(false),
            (Tur::Sembol("{"), Tur::Sembol("}")) => tek(false),
            (Tur::Sembol("{"), _) | (_, Tur::Sembol("}")) => tek(ozgunde_var),
            (_, Tur::Sembol("(" | "[")) => tek(match &onceki.tur {
                Tur::Ad(_) => self.anahtar_mi(p),
                Tur::Sembol(")" | "]") => false,
                Tur::Metin(_) => simdiki.tur == Tur::Sembol("("),
                Tur::Sembol("-" | "!") => !self.tekli_mi(p),
                _ => true,
            }),
            (_, Tur::Sembol("=")) if ic_ayrac == Some("(") => tek(false),
            (Tur::Sembol("="), _) if ic_ayrac == Some("(") => tek(false),
            (Tur::Sembol("-" | "!"), _) if self.tekli_mi(p) => tek(false),
            (Tur::Bilinmeyen(_), _) | (_, Tur::Bilinmeyen(_)) => tek(ozgunde_var),
            _ => tek(true),
        }
    }

    /// Kaynakta `i`. sözcükten önceki gerçek sözcük (satır sonları hariç).
    fn oncesi(&self, i: usize) -> Option<&Tur> {
        self.s[..i]
            .iter()
            .rev()
            .map(|s| &s.tur)
            .find(|t| !matches!(t, Tur::YeniSatir))
    }

    /// `-` ya da `!` tekli işleç mi (`-1`, `!x`)?
    fn tekli_mi(&self, i: usize) -> bool {
        match self.s[i].tur {
            Tur::Sembol("!") => true,
            Tur::Sembol("-") => match self.oncesi(i) {
                None => true,
                Some(Tur::Sembol(")" | "]" | "}")) => false,
                Some(Tur::Sembol(_)) | Some(Tur::Bilinmeyen(_)) => true,
                Some(Tur::Ad(_)) => self.anahtar_mi(i - 1) || self.s[i - 1].tur == Tur::YeniSatir,
                Some(_) => false,
            },
            _ => false,
        }
    }

    /// `i`. sözcük bu bağlamda anahtar sözcük mü (`eğer`, `ve`, `döndür`, …)?
    /// Anahtar sözcükten sonra `(` ve `[` bitişik yazılmaz; `-` tekli sayılır.
    fn anahtar_mi(&self, i: usize) -> bool {
        let Tur::Ad(ad) = &self.s[i].tur else {
            return false;
        };
        let katli = katla(ad);
        match katli.as_str() {
            "ve" | "veya" | "degil" | "icin" => true,
            "eger" | "her" | "tekrarla" | "dondur" => match self.oncesi(i) {
                None | Some(Tur::Sembol("{" | "}")) => true,
                Some(Tur::Ad(a)) => katla(a) == "degilse",
                _ => i > 0 && self.s[i - 1].tur == Tur::YeniSatir,
            },
            _ => false,
        }
    }
}

fn acilis_mi(t: &Tur) -> bool {
    matches!(t, Tur::Sembol("(" | "[" | "{"))
}

fn kapanis_mi(t: &Tur) -> bool {
    matches!(t, Tur::Sembol(")" | "]" | "}"))
}

/// Boşlukları kaynaktaki gibi kalması gereken sözcük aralıkları (iki uç
/// dahil). Model komutunun `(` … `)` içi ham metin olarak eski ayrıştırıcıya
/// gider; ilk sözcükten önceki ve `)` önceki boşluk kırpıldığı için serbesttir.
/// Eski biçimli `VERI_YUKLE: ...` satırının ise ad sonrası tamamı hamdır.
fn ham_bolgeler(s: &[Sozcuk]) -> Vec<(usize, usize)> {
    let mut bolgeler = Vec::new();
    let mut i = 0;
    while i + 1 < s.len() {
        let dsl = matches!(&s[i].tur, Tur::Ad(a) if DSL_KOMUTLARI.contains(&katla(a).as_str()))
            && !(i > 0 && s[i - 1].tur == Tur::Sembol("."));
        if !dsl {
            i += 1;
            continue;
        }
        match s[i + 1].tur {
            Tur::Sembol("(") => {
                let mut derinlik = 0usize;
                let mut j = i + 1;
                while j < s.len() {
                    match s[j].tur {
                        Tur::Sembol("(" | "[") => derinlik += 1,
                        Tur::Sembol(")" | "]") => {
                            derinlik -= 1;
                            if derinlik == 0 {
                                break;
                            }
                        }
                        _ => {}
                    }
                    j += 1;
                }
                // `(` sonrasındaki ilk sözcük ve `)` serbest; arası ham
                if i + 3 < j {
                    bolgeler.push((i + 3, j - 1));
                }
                i = j;
            }
            Tur::Sembol(":") => {
                let mut j = i + 1;
                while j < s.len() && !matches!(s[j].tur, Tur::YeniSatir | Tur::Son) {
                    j += 1;
                }
                bolgeler.push((i + 1, j - 1));
                i = j;
            }
            _ => i += 1,
        }
    }
    bolgeler
}

/// Model komutlarının ayrıştırıcıya gidecek ham metinleri, sırayla.
fn ham_metinler(kaynak: &str, s: &[Sozcuk]) -> Vec<String> {
    ham_bolgeler(s)
        .into_iter()
        .map(|(a, b)| tek_satir(&kaynak[s[a - 1].son..s[b].son]))
        .collect()
}

fn yorum_metinleri<'k>(kaynak: &'k str, yorumlar: &[Yorum]) -> Vec<&'k str> {
    yorumlar
        .iter()
        .map(|y| kaynak[y.bas..y.son].trim_end())
        .collect()
}

/// Biçimlendirmenin anlamı değiştirmediğini denetler: aynı sözcükler, aynı
/// yorumlar, aynı model komutu argümanları.
fn dogrula(kaynak: &str, sozcukler: &[Sozcuk], yorumlar: &[Yorum], cikti: &str) -> Result<()> {
    let ic_hata = |neden: &str| {
        TurkError::RuntimeError(format!(
            "Biçimlendirici iç hatası: {neden}. Dosya değiştirilmedi; lütfen bu dosyayla bir hata kaydı açın."
        ))
    };
    let (yeni, yeni_yorumlar) =
        yorumlarla_bol(cikti).map_err(|_| ic_hata("çıktı sözcüklere bölünemedi"))?;
    let turler = |s: &[Sozcuk]| s.iter().map(|s| s.tur.clone()).collect::<Vec<_>>();
    if turler(sozcukler) != turler(&yeni) {
        return Err(ic_hata("sözcük dizisi değişti"));
    }
    if yorum_metinleri(kaynak, yorumlar) != yorum_metinleri(cikti, &yeni_yorumlar) {
        return Err(ic_hata("yorumlar değişti"));
    }
    if ham_metinler(kaynak, sozcukler) != ham_metinler(cikti, &yeni) {
        return Err(ic_hata("model komutu argümanları değişti"));
    }
    ayristir(cikti).map_err(|_| ic_hata("çıktı ayrıştırılamadı"))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn b(k: &str) -> String {
        bicimle(k).unwrap_or_else(|e| panic!("{e}\n{k}"))
    }

    #[test]
    fn girinti_bosluk_ve_bos_satirlar() {
        let k = "\n\n# baş\nx=1+2*-3   # yorum\ny = [ 1,2 , 3 ]\nislev  topla( a:Sayı ,b ) ->Sayı {\n\n        döndür a+b\n}\neğer x>=1&&!yanlis {\n\tyazdir( \"b\" , x )   // sekme\n\n\n} değilse eğer(x == 2) {\n  yazdir(-x , y[ 0 ])\n}\n\n\n\nmodel = Model(\n  Katman.Giris( 2 ),\n      Katman.Yogun(1,aktivasyon = \"sigmoid\")\n)\ns = {\"a\":1, \"b\" : 2}\ndene { z = 1 } yakala h { yazdir(h) }\nher d için [1,2] {\nyazdir(d.ozet( ), -1, d-1)\n}\n\n\n";
        let beklenen = "# baş\nx = 1 + 2 * -3   # yorum\ny = [1, 2, 3]\nislev topla(a: Sayı, b) -> Sayı {\n    döndür a + b\n}\neğer x >= 1 && !yanlis {\n    yazdir(\"b\", x)   // sekme\n} değilse eğer (x == 2) {\n    yazdir(-x, y[0])\n}\n\nmodel = Model(\n    Katman.Giris(2),\n    Katman.Yogun(1, aktivasyon=\"sigmoid\")\n)\ns = {\"a\": 1, \"b\": 2}\ndene { z = 1 } yakala h { yazdir(h) }\nher d için [1, 2] {\n    yazdir(d.ozet(), -1, d - 1)\n}\n";
        assert_eq!(b(k), beklenen);
        assert_eq!(
            b(beklenen),
            beklenen,
            "ikinci çalıştırma bir şey değiştirmemeli"
        );
    }

    #[test]
    fn yapi_ve_tipli_atama() {
        let k = "yapı Nokta {\nx:Sayı=0\n  y: Sayı = 0\nişlev uzunluk()->Sayı {\ndöndür karekok(bu.x*bu.x+bu.y*bu.y)\n}\n}\nl:Liste[Sayı]=[1]\n";
        let beklenen = "yapı Nokta {\n    x: Sayı = 0\n    y: Sayı = 0\n    işlev uzunluk() -> Sayı {\n        döndür karekok(bu.x * bu.x + bu.y * bu.y)\n    }\n}\nl: Liste[Sayı] = [1]\n";
        assert_eq!(b(k), beklenen);
    }

    #[test]
    fn tekli_eksi_baglama_gore() {
        assert_eq!(
            b("x = 1\ny = x-1\nz = -x\nyazdir(x - -1, [-1], (-x))\n"),
            "x = 1\ny = x - 1\nz = -x\nyazdir(x - -1, [-1], (-x))\n"
        );
        assert_eq!(
            b("islev f(x) {\ndöndür -x\n}\neğer değil -1 > 0 ve -2<0 {\n}\n"),
            "islev f(x) {\n    döndür -x\n}\neğer değil -1 > 0 ve -2 < 0 {\n}\n"
        );
    }

    #[test]
    fn model_komutu_argumanlari_ham_kalir() {
        // Eski ayrıştırıcıya giden metin değişmemeli; yalnızca uçlar kırpılır
        let k = "katman_ekle (  yogun(2,8,  \"relu\") )\nVERI_YUKLE:  ( x.csv ,  bolme=0.2 )\n";
        assert_eq!(
            b(k),
            "katman_ekle(yogun(2,8,  \"relu\"))\nVERI_YUKLE:  ( x.csv ,  bolme=0.2 )\n"
        );
        // Yöntem olarak çağrılan aynı ad model komutu değildir
        assert_eq!(b("m.tahmin( 1,2 )\n"), "m.tahmin(1, 2)\n");
    }

    #[test]
    fn sayidan_sonra_nokta_bitismez() {
        // Bulanık testin bulduğu: `2.5.x` yeniden okunduğunda tek sayı olur
        assert_eq!(b("2.5 . x\nyazdir(1 .x)\n"), "2.5 .x\nyazdir(1 .x)\n");
    }

    #[test]
    fn cok_satirli_model_komutu_yeniden_girintilenir() {
        let k = "tahmin([\n[0.0, 1.0],\n        [1.0,0.0]\n])\n";
        assert_eq!(b(k), "tahmin([\n    [0.0, 1.0],\n    [1.0,0.0]\n])\n");
    }

    #[test]
    fn yorumlar_korunur() {
        let k = "f(1, # bir\n  2) // iki\n  # girintili yorum\neğer 1 {\n# içeride\n  yazdir(\"# yorum değil\")\n}\n";
        assert_eq!(
            b(k),
            "f(1, # bir\n    2) // iki\n# girintili yorum\neğer 1 {\n    # içeride\n    yazdir(\"# yorum değil\")\n}\n"
        );
    }

    #[test]
    fn satir_sonu_bicimi_korunur() {
        assert_eq!(b("x=1\r\ny=2\r\n"), "x = 1\r\ny = 2\r\n");
        assert_eq!(b("x=1  # y  \r\n"), "x = 1  # y\r\n");
    }

    #[test]
    fn bos_ve_yalniz_bosluk() {
        assert_eq!(b(""), "");
        assert_eq!(b("\n \n\t\n"), "");
        assert_eq!(b("# yalnız yorum"), "# yalnız yorum\n");
    }

    #[test]
    fn sozdizimi_hatasinda_bicimlemez() {
        let e = bicimle("x = (1 +\n").unwrap_err().to_string();
        assert!(e.contains("Kapanmayan"), "{e}");
        let e = bicimle("eğer x {\n").unwrap_err().to_string();
        assert!(e.contains("kapanmadı"), "{e}");
    }

    #[test]
    fn dogrulama_anlam_degisikligini_yakalar() {
        let k = "x = a - b\nkatman_ekle(yogun(2,8))\n# not\n";
        let (s, y) = yorumlarla_bol(k).unwrap();
        assert!(dogrula(k, &s, &y, k).is_ok());
        for bozuk in [
            "x = a + b\nkatman_ekle(yogun(2,8))\n# not\n",
            "x = a - b katman_ekle(yogun(2,8))\n# not\n",
            "x = a - b\nkatman_ekle(yogun(2, 8))\n# not\n",
            "x = a - b\nkatman_ekle(yogun(2,8))\n# başka\n",
        ] {
            let e = dogrula(k, &s, &y, bozuk).unwrap_err().to_string();
            assert!(e.contains("iç hatası"), "{bozuk}: {e}");
        }
    }

    /// Depodaki geçerli bütün örnekler: biçimlendirme kararlı ve anlamı korur.
    #[test]
    fn ornekler_kararli() {
        let mut yigin = vec![std::path::PathBuf::from("examples")];
        let mut sayi = 0;
        while let Some(yol) = yigin.pop() {
            for g in std::fs::read_dir(&yol).unwrap().flatten() {
                let p = g.path();
                if p.is_dir() {
                    yigin.push(p);
                } else if p.extension().is_some_and(|u| u == "turk") {
                    let k = std::fs::read_to_string(&p).unwrap();
                    let Ok(bicimli) = bicimle(&k) else {
                        // Taslaklar henüz desteklenmeyen sözdizimi içerir
                        assert!(p.starts_with("examples/taslak"), "{}", p.display());
                        continue;
                    };
                    assert_eq!(b(&bicimli), bicimli, "{}", p.display());
                    sayi += 1;
                }
            }
        }
        assert!(sayi >= 15, "yalnızca {sayi} örnek bulundu");
    }
}
