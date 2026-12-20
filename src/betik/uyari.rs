//! Linter: `turk denetle`in hata olmayan bulguları (uyarılar).
//!
//! Uyarılar betiğin çalışmasını engellemez; büyük olasılıkla istenmeyen kodu
//! gösterir. Kurallar yalnızca kesin bilinen durumları bildirir:
//!
//! - **Kullanılmayan yerel değişken**: bir işlevin içinde atanıp o işlevde hiç
//!   okunmayan ad. İşlev içinde atanan ad yereldir; aynı adlı globali
//!   değiştirmez, bu yüzden uyarı bu yanılgıyı da yakalar.
//! - **Kullanılmayan parametre**.
//! - **Ulaşılamayan kod**: aynı blokta `döndür`, `kır` ya da `devam` sonrasındaki
//!   deyimler.
//! - **Kendine atama**: `x = x`, `nokta.x = nokta.x`.
//!
//! Adı `_` ile başlayan değişken ve parametreler bilerek kullanılmıyor sayılır.
//! Üst düzeydeki değişken ve işlevler denetlenmez: `kullan "dosya.turk"` ile
//! bu dosyayı alan başka bir dosya onları kullanıyor olabilir.

use std::collections::{HashMap, HashSet};

use super::{ad_karakteri_mi, ayristir, Deyim, Ifade, Islev};
use crate::error::Result;

/// Kaynağın uyarıları, satır sırasıyla (`Satır N: ...`). Sözdizimi hatası
/// varsa o döner. Yalnızca bu kaynak denetlenir, `kullan` ile alınanlar değil.
pub fn uyarilar(kaynak: &str) -> Result<Vec<String>> {
    let deyimler = ayristir(kaynak)?;
    let mut u = Uyarici::default();
    u.blok(&deyimler, None);
    u.bulgular.sort_by_key(|(satir, _)| *satir);
    Ok(u.bulgular
        .into_iter()
        .map(|(satir, m)| format!("Satır {satir}: {m}"))
        .collect())
}

#[derive(Default)]
struct Uyarici {
    bulgular: Vec<(usize, String)>,
}

/// Uyarı dışı tutulan ad: `_` ile başlayan ya da `bu`.
fn bilerek_mi(ad: &str) -> bool {
    ad.starts_with('_') || ad == "bu"
}

impl Uyarici {
    fn bildir(&mut self, satir: usize, mesaj: String) {
        self.bulgular.push((satir, mesaj));
    }

    /// `islev`: içinde bulunulan işlev (yoksa üst düzey).
    fn blok(&mut self, deyimler: &[Deyim], islev: Option<&Islev>) {
        let mut bitti: Option<(usize, &str)> = None;
        for d in deyimler {
            if let Some((satir, neden)) = bitti.take() {
                self.bildir(
                    satir,
                    format!("'{neden}' sonrasındaki kod hiç çalışmaz (ulaşılamayan kod)"),
                );
                break;
            }
            match d {
                Deyim::Dondur { satir, .. } => bitti = Some((*satir, "döndür")),
                Deyim::Kir { satir } => bitti = Some((*satir, "kır")),
                Deyim::Devam { satir } => bitti = Some((*satir, "devam")),
                _ => {}
            }
            self.deyim(d, islev);
        }
        // `bitti` son deyimdeyse ulaşılamayan kod yok
    }

    fn deyim(&mut self, d: &Deyim, islev: Option<&Islev>) {
        match d {
            Deyim::Atama {
                ad,
                tip: None,
                ifade: Ifade::Degisken(sag),
                satir,
            } if ad == sag => {
                // İşlevde `x = x` globali yerel bir kopyaya alır; yalnızca
                // parametre için anlamsızdır
                if islev.is_none_or(|i| i.parametreler.contains(ad)) {
                    self.bildir(*satir, format!("'{ad}' kendisine atanıyor (etkisiz)"));
                }
            }
            Deyim::AlanAtama {
                nesne,
                alan,
                ifade: Ifade::Uye(sag_nesne, sag_alan),
                satir,
            } if alan == sag_alan
                && uye_yolu(nesne).is_some_and(|y| Some(y) == uye_yolu(sag_nesne)) =>
            {
                let yol = uye_yolu(nesne).unwrap_or_default();
                self.bildir(
                    *satir,
                    format!("'{yol}.{alan}' kendisine atanıyor (etkisiz)"),
                );
            }
            Deyim::Eger { dallar, degilse } => {
                for (_, govde) in dallar {
                    self.blok(govde, islev);
                }
                if let Some(g) = degilse {
                    self.blok(g, islev);
                }
            }
            Deyim::Her { govde, .. } | Deyim::Tekrarla { govde, .. } => self.blok(govde, islev),
            Deyim::Dene { govde, yakala, .. } => {
                self.blok(govde, islev);
                self.blok(yakala, islev);
            }
            Deyim::Islev(i) => self.islev(i),
            Deyim::Yapi(y) => {
                for i in &y.yontemler {
                    self.islev(i);
                }
            }
            _ => {}
        }
    }

    fn islev(&mut self, islev: &Islev) {
        let mut okunan = HashSet::new();
        let mut atanan: HashMap<&str, usize> = HashMap::new();
        govde_adlari(&islev.govde, &mut okunan, &mut atanan);

        for p in &islev.parametreler {
            if !okunan.contains(p.as_str()) && !bilerek_mi(p) {
                self.bildir(
                    islev.satir,
                    format!(
                        "'{}' işlevinin '{p}' parametresi hiç kullanılmıyor \
                         (bilerekse adını '_{p}' yapın)",
                        islev.ad
                    ),
                );
            }
        }
        let mut yereller: Vec<(&str, usize)> = atanan
            .into_iter()
            .filter(|(ad, _)| {
                !okunan.contains(*ad)
                    && !bilerek_mi(ad)
                    && !islev.parametreler.iter().any(|p| p == ad)
            })
            .collect();
        yereller.sort_by_key(|&(ad, satir)| (satir, ad));
        for (ad, satir) in yereller {
            self.bildir(
                satir,
                format!(
                    "'{ad}' değişkenine değer atanıyor ama '{}' işlevinde hiç okunmuyor \
                     (işlev içinde atanan ad yereldir; aynı adlı globali değiştirmez)",
                    islev.ad
                ),
            );
        }
        self.blok(&islev.govde, Some(islev));
    }
}

/// `a`, `a.b.c` gibi yalnızca adlardan oluşan bir üye yolu.
fn uye_yolu(ifade: &Ifade) -> Option<String> {
    match ifade {
        Ifade::Degisken(a) => Some(a.clone()),
        Ifade::Uye(n, a) => Some(format!("{}.{a}", uye_yolu(n)?)),
        _ => None,
    }
}

/// Bir işlev gövdesinde okunan adlar ve atanan adlar (ilk atama satırıyla).
/// İç içe işlev gövdelerine girilmez: onlar dış işlevin yerellerini göremez.
fn govde_adlari<'a>(
    deyimler: &'a [Deyim],
    okunan: &mut HashSet<String>,
    atanan: &mut HashMap<&'a str, usize>,
) {
    for d in deyimler {
        match d {
            Deyim::Atama {
                ad, ifade, satir, ..
            } => {
                atanan.entry(ad.as_str()).or_insert(*satir);
                ifade_adlari(ifade, okunan);
            }
            Deyim::Ifade { ifade, .. } => ifade_adlari(ifade, okunan),
            Deyim::HamDsl { kaynak, .. } => metin_adlari(kaynak, okunan),
            Deyim::AlanAtama { nesne, ifade, .. } => {
                ifade_adlari(nesne, okunan);
                ifade_adlari(ifade, okunan);
            }
            Deyim::Dondur { ifade, .. } => {
                if let Some(i) = ifade {
                    ifade_adlari(i, okunan);
                }
            }
            Deyim::Eger { dallar, degilse } => {
                for (kosul, govde) in dallar {
                    ifade_adlari(kosul, okunan);
                    govde_adlari(govde, okunan, atanan);
                }
                if let Some(g) = degilse {
                    govde_adlari(g, okunan, atanan);
                }
            }
            Deyim::Her { kaynak, govde, .. } => {
                ifade_adlari(kaynak, okunan);
                govde_adlari(govde, okunan, atanan);
            }
            Deyim::Tekrarla { sayi, govde, .. } => {
                ifade_adlari(sayi, okunan);
                govde_adlari(govde, okunan, atanan);
            }
            Deyim::Dene { govde, yakala, .. } => {
                govde_adlari(govde, okunan, atanan);
                govde_adlari(yakala, okunan, atanan);
            }
            Deyim::Islev(_)
            | Deyim::Yapi(_)
            | Deyim::Kir { .. }
            | Deyim::Devam { .. }
            | Deyim::Kullan { .. } => {}
        }
    }
}

/// İfadede okunan adlar. Çağrılan ad okunmuş sayılmaz: çağrı değişkene değil
/// işlev adına gider (`yazdir = 1` sonrası `yazdir(2)` yerleşik işlevi çağırır).
fn ifade_adlari(ifade: &Ifade, okunan: &mut HashSet<String>) {
    match ifade {
        Ifade::Sabit(_) => {}
        Ifade::Degisken(a) => {
            okunan.insert(a.clone());
        }
        Ifade::Liste(l) | Ifade::Demet(l) => l.iter().for_each(|i| ifade_adlari(i, okunan)),
        Ifade::Degil(i) | Ifade::Eksi(i) | Ifade::Uye(i, _) => ifade_adlari(i, okunan),
        Ifade::Ikili(_, a, b) | Ifade::Indeks(a, b) => {
            ifade_adlari(a, okunan);
            ifade_adlari(b, okunan);
        }
        Ifade::Cagri {
            argumanlar,
            adlandirilmis,
            ..
        } => {
            argumanlar.iter().for_each(|i| ifade_adlari(i, okunan));
            adlandirilmis
                .iter()
                .for_each(|(_, i)| ifade_adlari(i, okunan));
        }
        Ifade::Yontem {
            nesne,
            argumanlar,
            adlandirilmis,
            ..
        } => {
            ifade_adlari(nesne, okunan);
            argumanlar.iter().for_each(|i| ifade_adlari(i, okunan));
            adlandirilmis
                .iter()
                .for_each(|(_, i)| ifade_adlari(i, okunan));
        }
        Ifade::Sozluk(c) => c.iter().for_each(|(a, b)| {
            ifade_adlari(a, okunan);
            ifade_adlari(b, okunan);
        }),
        // Eski metin yolu değişkenleri metnin içine yerleştirebilir: metindeki
        // her ad okunmuş sayılır
        Ifade::Dsl { ham, .. } => metin_adlari(ham, okunan),
    }
}

/// Ham model komutu metnindeki ad gibi görünen her parça.
fn metin_adlari(metin: &str, okunan: &mut HashSet<String>) {
    let mut bas: Option<usize> = None;
    for (i, c) in metin
        .char_indices()
        .chain(std::iter::once((metin.len(), ' ')))
    {
        match bas {
            Some(b) if !ad_karakteri_mi(c, false) => {
                okunan.insert(metin[b..i].to_string());
                bas = None;
            }
            None if ad_karakteri_mi(c, true) => bas = Some(i),
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn u(k: &str) -> Vec<String> {
        uyarilar(k).unwrap_or_else(|e| panic!("{e}\n{k}"))
    }

    #[test]
    fn kullanilmayan_yerel_ve_parametre() {
        assert_eq!(
            u("islev f(a, b, _c) {\n    x = a\n    y = 2\n    dondur y\n}\nyazdir(f(1, 2, 3))"),
            vec![
                "Satır 1: 'f' işlevinin 'b' parametresi hiç kullanılmıyor (bilerekse adını '_b' yapın)",
                "Satır 2: 'x' değişkenine değer atanıyor ama 'f' işlevinde hiç okunmuyor (işlev içinde atanan ad yereldir; aynı adlı globali değiştirmez)",
            ]
        );
    }

    #[test]
    fn globali_degistirdigini_sanan_islev() {
        let b = u("sayac = 0\nislev artir() {\n    sayac = sayac + 1\n}\nislev sifirla() {\n    sayac = 0\n}\nartir()\nsifirla()\nyazdir(sayac)");
        // `sayac = sayac + 1` yereli okuduğu için uyarı yok; `sayac = 0` uyarılır
        assert_eq!(b.len(), 1, "{b:?}");
        assert!(
            b[0].starts_with("Satır 6: 'sayac'") && b[0].contains("globali"),
            "{b:?}"
        );
    }

    #[test]
    fn okunmus_sayilanlar_uyarilmaz() {
        let temiz = [
            // Üst düzey adlar denetlenmez (başka dosya kullanabilir)
            "x = 1\nislev kullanilmayan() { dondur 1 }",
            // Döngü ve koşul içinde okunan, alanı atanan, yöntemi çağrılan
            "islev f(l) {\n t = 0\n her o icin l { t = t + o }\n dondur t\n}\nyazdir(f([1]))",
            "islev f(n) {\n n.x = 1\n}\nf(yok)",
            "islev f(m) {\n m.egit(1)\n}\nf(yok)",
            "islev f(d) {\n eger d > 0 { dondur 1 }\n dondur 0\n}\nyazdir(f(1))",
            // Model komutunun ham metnindeki ad okunmuş sayılır
            "islev f(dosya) {\n veri_yukle(dosya, bolme=0.2)\n}\nf(\"x.csv\")",
            "islev f(epoch) {\n egit(epoch, 4)\n}\nf(1)",
            // Yapı yönteminde `bu`
            "yapı A {\n x: Sayı = 0\n işlev al() -> Sayı {\n  döndür bu.x\n }\n}\nyazdir(A().al())",
            // Bilerek kullanılmayan
            "islev f(_a) {\n _gecici = 1\n}\nf(1)",
        ];
        for k in temiz {
            assert_eq!(u(k), Vec::<String>::new(), "{k}");
        }
    }

    #[test]
    fn cagri_adi_degiskeni_okumaz() {
        let b = u("islev f() {\n    yazdir = 1\n    yazdir(2)\n}\nf()");
        assert_eq!(b.len(), 1, "{b:?}");
        assert!(b[0].starts_with("Satır 2: 'yazdir'"), "{b:?}");
    }

    #[test]
    fn ic_ice_islev_dis_yereli_goremez() {
        // İç işlev dıştaki `a`yı değil globali okur: dıştaki `a` kullanılmıyor
        let b = u("islev dis() {\n    a = 1\n    islev ic() { dondur a }\n    dondur ic()\n}\na = 0\nyazdir(dis())");
        assert_eq!(b.len(), 1, "{b:?}");
        assert!(b[0].starts_with("Satır 2: 'a'"), "{b:?}");
    }

    #[test]
    fn ulasilamayan_kod() {
        assert_eq!(
            u("islev f() {\n    dondur 1\n    yazdir(2)\n    yazdir(3)\n}\nyazdir(f())"),
            vec!["Satır 2: 'döndür' sonrasındaki kod hiç çalışmaz (ulaşılamayan kod)"]
        );
        assert_eq!(
            u("her i icin [1, 2] {\n    eger i > 1 {\n        kir\n        yazdir(i)\n    }\n    devam\n}"),
            vec!["Satır 3: 'kır' sonrasındaki kod hiç çalışmaz (ulaşılamayan kod)"]
        );
        assert_eq!(
            u("islev f() {\n    dondur 1\n}\nyazdir(f())"),
            Vec::<String>::new()
        );
    }

    #[test]
    fn kendine_atama() {
        assert_eq!(
            u("x = 1\nx = x\nn = {\"a\": 1}\nyazdir(x, n)"),
            vec!["Satır 2: 'x' kendisine atanıyor (etkisiz)"]
        );
        assert_eq!(
            u("yapı N {\n x: Sayı = 0\n}\nn = N()\nn.x = n.x\nn.x = n.y"),
            vec!["Satır 5: 'n.x' kendisine atanıyor (etkisiz)"]
        );
        // Parametreye kendini atamak etkisiz; globali yerele kopyalamak değil
        let b = u("g = 1\nislev f(p) {\n    p = p\n    g = g\n    dondur p + g\n}\nyazdir(f(1))");
        assert_eq!(b, vec!["Satır 3: 'p' kendisine atanıyor (etkisiz)"]);
    }

    #[test]
    fn sozdizimi_hatasi_doner() {
        assert!(uyarilar("x = (").is_err());
    }

    /// Depodaki örnekler bilinen uyarı sayısını aşmaz (yanlış alarm denetimi).
    #[test]
    fn orneklerde_uyari_yok() {
        let mut yigin = vec![std::path::PathBuf::from("examples")];
        while let Some(yol) = yigin.pop() {
            for g in std::fs::read_dir(&yol).unwrap().flatten() {
                let p = g.path();
                if p.is_dir() {
                    if !p.ends_with("taslak") {
                        yigin.push(p);
                    }
                } else if p.extension().is_some_and(|e| e == "turk") {
                    let k = std::fs::read_to_string(&p).unwrap();
                    assert_eq!(
                        uyarilar(&k).unwrap(),
                        Vec::<String>::new(),
                        "{}",
                        p.display()
                    );
                }
            }
        }
    }
}
