//! Eski, satır tabanlı ayrıştırıcı (0.7.0 öncesi). Yalnızca testlerde,
//! yeni ayrıştırıcının bütün örneklerde aynı sözdizimi ağacını kurduğunu
//! doğrulamak için tutulur; 0.7.1'de silinir.
#![allow(dead_code)]

use super::*;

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
                    let argumanlar = super::ayristirici::dsl_argumanlari(&ham).map(Box::new);
                    return Ok(Ifade::Dsl {
                        ad: katli,
                        ham,
                        argumanlar,
                    });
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
                    adlandirilmis: Vec::new(),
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
pub(super) fn ayristir(kaynak: &str) -> Result<Vec<Deyim>> {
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

/// Yeni ayrıştırıcı, eski ayrıştırıcının kabul ettiği her programda aynı
/// sözdizimi ağacını kurmalı.
#[cfg(test)]
mod esdegerlik {
    fn ayni(ad: &str, kaynak: &str) {
        let eski = super::ayristir(kaynak);
        let yeni = super::super::ayristir(kaynak);
        match (eski, yeni) {
            (Ok(e), Ok(y)) => assert_eq!(format!("{e:#?}"), format!("{y:#?}"), "{ad}"),
            (Ok(_), Err(y)) => panic!("{ad}: yeni ayrıştırıcı reddetti: {y}"),
            (Err(_), _) => {}
        }
    }

    #[test]
    fn ornek_dosyalarda_ayni_agac() {
        let mut sayi = 0;
        for klasor in ["examples", "examples/egitim", "docs/egitim", "model_zoo"] {
            let Ok(okuyucu) = std::fs::read_dir(klasor) else {
                continue;
            };
            for g in okuyucu.flatten() {
                let yol = g.path();
                if yol.extension().is_some_and(|e| e == "turk") {
                    let kaynak = std::fs::read_to_string(&yol).unwrap();
                    assert!(
                        super::ayristir(&kaynak).is_ok(),
                        "{}: eski ayrıştırıcı da kabul etmeli",
                        yol.display()
                    );
                    ayni(&yol.display().to_string(), &kaynak);
                    sayi += 1;
                }
            }
        }
        assert!(sayi >= 10, "yalnızca {sayi} örnek bulundu");
    }

    #[test]
    fn kenar_durumlarda_ayni_agac() {
        for k in [
            "x = 1",
            "x = -2 * (3 + 4) % 5 / 6 - 7",
            "yazdir(dogru ve degil yanlis, yanlis veya 0, 1 < 2 && 2 <= 2, !x, a != b)",
            "l = [1, [2, 3], []]\nyazdir(l[1][0], l[-1])",
            "yazdir('tek', \"çift \\\"kaçış\\\"\\n\")   # yorum\n// yorum\n",
            "eğer x > 10 {\n yazdir(1)\n} değilse eğer x > 3 {\n yazdir(2)\n}\ndeğilse {\n yazdir(3)\n}",
            "eger x {\n}\nyazdir(2)",
            "her i için aralik(5) {\n eğer i == 3 {\n  kır\n }\n devam\n}",
            "tekrarla 2 * n {\n egit(10, 4)\n}",
            "işlev kare(n) {\n döndür n * n\n}\nişlev bos() {\n dondur\n}",
            "model_olustur()\nkatman_ekle(yogun(2, gizli, \"relu\"))\nderle(adam(oran), ikili_capraz_entropi())",
            "k = egit(epoch * 2, 4, sabir=10, plan: \"kosinus\")",
            "VERI_YUKLE: (\"xor\")",
            "tahmin([[0, 1], [1, 0]])",
            "kir = 3\ndevam = kir + 1",
            "yazdir(1e-3, .5, 2E5)",
            "f (1, 2)",
        ] {
            ayni(k, k);
        }
    }
}
