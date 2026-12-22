//! TÜRK betik dilinin ayrıştırıcısı (parser).
//!
//! Sözcüklerden ([`super::sozcuk`]) sözdizimi ağacı kurar. Deyimler için
//! özyinelemeli iniş, ifadeler için öncelik sırasıyla iniş kullanılır.
//! İlk hatada durmaz: hatalı deyimi satır sonuna kadar atlar ve sonraki
//! hataları da toplar (en çok [`AZAMI_HATA`]).

use std::rc::Rc;

use super::sozcuk::{konumlu_hata, sozcuklere_bol, tek_satir, Sozcuk, Tur};
use super::tip::Tip;
use super::{
    katla, nesne, oneri, yigin, Alan, Deger, Deyim, DslArgumanlari, Ifade, Islec, Islev, Kullanim,
    YapiTanimi, DSL_KOMUTLARI, YERLESIK_ISLEVLER,
};
use crate::error::{Result, TurkError};

/// Bir ayrıştırmada bildirilen en çok hata.
const AZAMI_HATA: usize = 10;

/// İç içe parantez, blok, liste ve tekli işleçlerin toplam derinlik sınırı.
const AZAMI_IC_ICE: usize = 200;

/// Bir ifadenin ağaç yüksekliği sınırı: `a + b + c + …` zinciri her terimde
/// ağacı bir düzey derinleştirir ve sonraki aşamalar ağacı özyineleyerek gezer.
const AZAMI_YUKSEKLIK: usize = 500;

struct Ayristirici<'a> {
    kaynak: &'a str,
    s: Vec<Sozcuk>,
    i: usize,
    /// Şu anki iç içelik (bkz. [`AZAMI_IC_ICE`])
    ic_ice: usize,
    /// Son ayrıştırılan ifadenin ağaç yüksekliği
    yukseklik: usize,
    /// İç içelik ya da uzunluk sınırı aşıldı; kalan kaynak denenmez
    sinir_asildi: bool,
}

/// Hata ile birlikte hatalı deyimin başlangıcı (kurtarma için).
type Sonuc<T> = std::result::Result<T, TurkError>;

impl<'a> Ayristirici<'a> {
    fn yeni(kaynak: &'a str) -> Result<Self> {
        Ok(Self {
            kaynak,
            s: sozcuklere_bol(kaynak)?,
            i: 0,
            ic_ice: 0,
            yukseklik: 0,
            sinir_asildi: false,
        })
    }

    /// `is`i bir düzey daha derinde çalıştırır; sınır aşılırsa hata verir.
    fn derinde<T>(&mut self, is: impl FnOnce(&mut Self) -> Sonuc<T>) -> Sonuc<T> {
        if self.ic_ice >= AZAMI_IC_ICE || yigin::doldu_mu() {
            self.sinir_asildi = true;
            let s = self.su_an();
            return Err(konumlu_hata(
                s.satir,
                s.sutun,
                format!(
                    "Çok fazla iç içe parantez ya da blok (en çok {AZAMI_IC_ICE}); \
                     ara sonuçları değişkenlere, blokları işlevlere ayırın"
                ),
            ));
        }
        self.ic_ice += 1;
        let sonuc = is(self);
        self.ic_ice -= 1;
        sonuc
    }

    /// `alt` yüksekliğindeki ifadelerin üstüne bir düğüm eklendiğini kaydeder.
    fn dugum(&mut self, alt: usize) -> Sonuc<()> {
        self.yukseklik = alt + 1;
        if self.yukseklik > AZAMI_YUKSEKLIK {
            self.sinir_asildi = true;
            let s = self.su_an();
            return Err(konumlu_hata(
                s.satir,
                s.sutun,
                format!(
                    "İfade çok uzun (en çok {AZAMI_YUKSEKLIK} ardışık işlem); \
                     ara sonuçları değişkenlere bölün ya da bir liste ve döngü kullanın"
                ),
            ));
        }
        Ok(())
    }

    fn bak(&self) -> &Tur {
        &self.s[self.i].tur
    }

    fn bak_n(&self, n: usize) -> &Tur {
        &self.s[(self.i + n).min(self.s.len() - 1)].tur
    }

    fn su_an(&self) -> &Sozcuk {
        &self.s[self.i]
    }

    fn ilerle(&mut self) -> &Sozcuk {
        let s = &self.s[self.i];
        if self.i + 1 < self.s.len() {
            self.i += 1;
        }
        s
    }

    fn hata_burada(&self, mesaj: impl std::fmt::Display) -> TurkError {
        let s = self.su_an();
        let yakin = match &s.tur {
            Tur::YeniSatir | Tur::Son => " (satır sonunda)".to_string(),
            _ => {
                let parca: String = self.kaynak[s.bas..]
                    .lines()
                    .next()
                    .unwrap_or("")
                    .chars()
                    .take(20)
                    .collect();
                format!(" — '{parca}' yakınında")
            }
        };
        konumlu_hata(s.satir, s.sutun, format!("{mesaj}{yakin}"))
    }

    fn hata_at(&self, s: &Sozcuk, mesaj: impl std::fmt::Display) -> TurkError {
        konumlu_hata(s.satir, s.sutun, mesaj)
    }

    fn sembol_mu(&mut self, sembol: &str) -> bool {
        if matches!(self.bak(), Tur::Sembol(s) if *s == sembol) {
            self.ilerle();
            true
        } else {
            false
        }
    }

    fn bekle(&mut self, sembol: &str) -> Sonuc<()> {
        if self.sembol_mu(sembol) {
            Ok(())
        } else {
            Err(self.hata_burada(format!("'{sembol}' bekleniyordu")))
        }
    }

    /// Önündeki ad, katlanmış hâliyle `kelime` mi?
    fn kelime(&self, kelime: &str) -> bool {
        matches!(self.bak(), Tur::Ad(a) if katla(a) == kelime)
    }

    fn kelime_mi(&mut self, kelime: &str) -> bool {
        if self.kelime(kelime) {
            self.ilerle();
            true
        } else {
            false
        }
    }

    fn deyim_sonu_mu(&self) -> bool {
        matches!(self.bak(), Tur::YeniSatir | Tur::Son | Tur::Sembol("}"))
    }

    fn satir_sonlarini_atla(&mut self) {
        while matches!(self.bak(), Tur::YeniSatir) {
            self.ilerle();
        }
    }

    /// Bir deyimden sonra satır sonu, `}` ya da dosya sonu gelmeli.
    fn deyim_bitir(&mut self) -> Sonuc<()> {
        if self.deyim_sonu_mu() {
            Ok(())
        } else {
            Err(self.hata_burada("Beklenmeyen ifade devamı"))
        }
    }

    /// Hatadan sonra: satır sonuna kadar atla (`}` ve `{` dengesini koruyarak).
    fn kurtar(&mut self) {
        let mut derinlik = 0usize;
        loop {
            match self.bak() {
                Tur::Son => return,
                Tur::YeniSatir if derinlik == 0 => return,
                Tur::Sembol("}") if derinlik == 0 => return,
                Tur::Sembol("{") => derinlik += 1,
                Tur::Sembol("}") => derinlik -= 1,
                _ => {}
            }
            self.ilerle();
        }
    }

    /// Kaynak parçası, sözcük `a`nın başından `b`nin sonuna.
    fn parca(&self, a: usize, b: usize) -> String {
        tek_satir(&self.kaynak[self.s[a].bas..self.s[b].son])
    }

    // ── Deyimler ──────────────────────────────────────────────────────────

    /// Program ya da `{ … }` gövdesi. `ust`: dosyanın en üst düzeyi.
    fn blok(&mut self, ust: bool, hatalar: &mut Vec<TurkError>) -> Vec<Deyim> {
        let mut deyimler = Vec::new();
        loop {
            self.satir_sonlarini_atla();
            match self.bak() {
                Tur::Son => return deyimler,
                Tur::Sembol("}") if !ust => return deyimler,
                Tur::Sembol("}") => {
                    hatalar.push(self.hata_at(self.su_an(), "Eşleşmeyen '}'"));
                    self.ilerle();
                    continue;
                }
                _ => {}
            }
            match self.deyim(hatalar).and_then(|d| {
                self.deyim_bitir()?;
                Ok(d)
            }) {
                Ok(d) => deyimler.push(d),
                Err(e) => {
                    hatalar.push(e);
                    if hatalar.len() >= AZAMI_HATA || self.sinir_asildi {
                        // Kalanı atla
                        while !matches!(self.bak(), Tur::Son) {
                            self.ilerle();
                        }
                        return deyimler;
                    }
                    self.kurtar();
                }
            }
        }
    }

    /// `{` gövde `}`. Başlık sözcüğü `bas`: blok kapanmazsa hata oraya.
    fn govde(
        &mut self,
        bas: &Sozcuk,
        anahtar: &str,
        hatalar: &mut Vec<TurkError>,
    ) -> Sonuc<Vec<Deyim>> {
        if !self.sembol_mu("{") {
            return Err(self.hata_burada(format!("'{anahtar}' başlığı '{{' ile bitmeli")));
        }
        let govde = self.derinde(|a| Ok(a.blok(false, hatalar)))?;
        if self.sinir_asildi {
            // Asıl hata listede; 'Blok kapanmadı' gibi yan hatalar eklenmesin
            return Err(hatalar.pop().expect("sınır hatası kaydedildi"));
        }
        if !self.sembol_mu("}") {
            return Err(self.hata_at(bas, "Blok kapanmadı: '}' eksik"));
        }
        Ok(govde)
    }

    fn deyim(&mut self, hatalar: &mut Vec<TurkError>) -> Sonuc<Deyim> {
        let bas_i = self.i;
        let bas = self.su_an().clone();
        let satir = bas.satir;
        let anahtar = match &bas.tur {
            Tur::Ad(a) => katla(a),
            _ => String::new(),
        };
        match anahtar.as_str() {
            "eger" => {
                self.ilerle();
                let mut dallar = Vec::new();
                let mut degilse = None;
                let mut baslik = bas.clone();
                loop {
                    let kosul = self.ifade()?;
                    let govde = self.govde(&baslik, "eğer", hatalar)?;
                    dallar.push((kosul, govde));
                    // `}` ile aynı satırda ya da sonraki satırda `değilse`
                    let mut j = self.i;
                    while matches!(self.s[j].tur, Tur::YeniSatir) {
                        j += 1;
                    }
                    if !matches!(&self.s[j].tur, Tur::Ad(a) if katla(a) == "degilse") {
                        if !self.deyim_sonu_mu() {
                            return Err(
                                self.hata_burada("'}' sonrasında yalnızca 'değilse' gelebilir")
                            );
                        }
                        break;
                    }
                    self.i = j;
                    baslik = self.ilerle().clone();
                    if self.kelime_mi("eger") {
                        continue;
                    }
                    degilse = Some(self.govde(&baslik, "değilse", hatalar)?);
                    break;
                }
                Ok(Deyim::Eger { dallar, degilse })
            }
            "her" => {
                self.ilerle();
                let kullanim = "Kullanım: her <değişken> için <liste> {";
                let degisken = match self.bak() {
                    Tur::Ad(a) => a.clone(),
                    _ => return Err(self.hata_burada(kullanim)),
                };
                self.ilerle();
                if !self.kelime_mi("icin") {
                    return Err(self.hata_burada(kullanim));
                }
                let kaynak = self.ifade()?;
                let govde = self.govde(&bas, "her", hatalar)?;
                Ok(Deyim::Her {
                    degisken,
                    kaynak,
                    govde,
                    satir,
                })
            }
            "tekrarla" => {
                self.ilerle();
                let sayi = self.ifade()?;
                let govde = self.govde(&bas, "tekrarla", hatalar)?;
                Ok(Deyim::Tekrarla { sayi, govde, satir })
            }
            "islev" => {
                self.ilerle();
                Ok(Deyim::Islev(Rc::new(
                    self.islev_tanimi(&bas, false, hatalar)?,
                )))
            }
            "yapi"
                if matches!(self.bak_n(1), Tur::Ad(_))
                    && matches!(self.bak_n(2), Tur::Sembol("{")) =>
            {
                self.ilerle();
                Ok(Deyim::Yapi(Rc::new(self.yapi_tanimi(&bas, hatalar)?)))
            }
            "dondur" => {
                self.ilerle();
                let ifade = if self.deyim_sonu_mu() {
                    None
                } else {
                    Some(self.ifade()?)
                };
                Ok(Deyim::Dondur { ifade, satir })
            }
            "kir" if matches!(self.bak_n(1), Tur::YeniSatir | Tur::Son | Tur::Sembol("}")) => {
                self.ilerle();
                Ok(Deyim::Kir { satir })
            }
            "devam" if matches!(self.bak_n(1), Tur::YeniSatir | Tur::Son | Tur::Sembol("}")) => {
                self.ilerle();
                Ok(Deyim::Devam { satir })
            }
            "dene" if matches!(self.bak_n(1), Tur::Sembol("{")) => {
                self.ilerle();
                let govde = self.govde(&bas, "dene", hatalar)?;
                // `}` ile aynı satırda ya da sonraki satırda `yakala`
                let mut j = self.i;
                while matches!(self.s[j].tur, Tur::YeniSatir) {
                    j += 1;
                }
                if !matches!(&self.s[j].tur, Tur::Ad(a) if katla(a) == "yakala") {
                    return Err(self.hata_at(&bas, "'dene' bloğundan sonra 'yakala' gelmeli"));
                }
                self.i = j;
                let baslik = self.ilerle().clone();
                let degisken = match self.bak() {
                    Tur::Ad(a) => {
                        let a = a.clone();
                        self.ilerle();
                        Some(a)
                    }
                    _ => None,
                };
                let yakala = self.govde(&baslik, "yakala", hatalar)?;
                Ok(Deyim::Dene {
                    govde,
                    degisken,
                    yakala,
                    satir,
                })
            }
            // `kullan matematik` / `kullan "yardimci.turk"`; `kullan = 1` atamadır
            "kullan" if matches!(self.bak_n(1), Tur::Ad(_) | Tur::Metin(_)) => {
                self.ilerle();
                let hedef = match self.bak() {
                    Tur::Ad(a) => Kullanim::Modul(a.clone()),
                    Tur::Metin(m) => Kullanim::Dosya(m.clone()),
                    _ => unreachable!("yukarıda denetlendi"),
                };
                self.ilerle();
                if !self.deyim_sonu_mu() {
                    return Err(self
                        .hata_burada("Kullanım: kullan modul_adi  ya da  kullan \"dosya.turk\""));
                }
                Ok(Deyim::Kullan { hedef, satir })
            }
            "yakala" => Err(self.hata_at(&bas, "'yakala' öncesinde bir 'dene' bloğu olmalı")),
            "degilse" => Err(self.hata_at(&bas, "'değilse' öncesinde bir 'eğer' bloğu olmalı")),
            _ => {
                // Atama: `ad = ifade`
                if let (Tur::Ad(ad), Tur::Sembol("=")) = (&bas.tur, self.bak_n(1)) {
                    let ad = ad.clone();
                    if DSL_KOMUTLARI.contains(&anahtar.as_str()) {
                        return Err(
                            self.hata_at(&bas, format!("'{ad}' bir komut adı; değişken olamaz"))
                        );
                    }
                    self.ilerle();
                    self.ilerle();
                    let ifade = self.ifade()?;
                    return Ok(Deyim::Atama {
                        ad,
                        tip: None,
                        ifade,
                        satir,
                    });
                }
                // Tipli atama: `x: Sayı = 1` (`VERI_YUKLE: (...)` eski biçimi hariç)
                if let (Tur::Ad(ad), Tur::Sembol(":"), Tur::Ad(_)) =
                    (&bas.tur, self.bak_n(1), self.bak_n(2))
                {
                    if !DSL_KOMUTLARI.contains(&anahtar.as_str()) {
                        let ad = ad.clone();
                        self.ilerle();
                        self.ilerle();
                        let tip = self.tip()?;
                        if !self.sembol_mu("=") {
                            return Err(self.hata_burada(format!("Kullanım: {ad}: {tip} = değer")));
                        }
                        let ifade = self.ifade()?;
                        return Ok(Deyim::Atama {
                            ad,
                            tip: Some(tip),
                            ifade,
                            satir,
                        });
                    }
                }
                // Eski biçim: `VERI_YUKLE: (...)` — satır olduğu gibi iletilir
                if DSL_KOMUTLARI.contains(&anahtar.as_str())
                    && matches!(self.bak_n(1), Tur::Sembol(":"))
                {
                    while !matches!(self.bak(), Tur::YeniSatir | Tur::Son) {
                        self.ilerle();
                    }
                    return Ok(Deyim::HamDsl {
                        satir,
                        kaynak: self.parca(bas_i, self.i - 1),
                    });
                }
                let ifade = match self.ifade() {
                    Ok(i) => i,
                    Err(e) => return Err(self.bilinmeyen_komut(bas_i, e)),
                };
                // Alan ataması: `nokta.x = 5`
                let ifade = match ifade {
                    Ifade::Uye(nesne, alan) if matches!(self.bak(), Tur::Sembol("=")) => {
                        self.ilerle();
                        let ifade = self.ifade()?;
                        return Ok(Deyim::AlanAtama {
                            nesne: *nesne,
                            alan,
                            ifade,
                            satir,
                        });
                    }
                    diger => diger,
                };
                if !self.deyim_sonu_mu() {
                    let e = self.hata_burada("Beklenmeyen ifade devamı");
                    return Err(self.bilinmeyen_komut(bas_i, e));
                }
                Ok(Deyim::Ifade {
                    ifade,
                    satir,
                    kaynak: self.parca(bas_i, self.i - 1),
                })
            }
        }
    }

    /// `işlev` sözcüğünden sonrası: `ad(a: Tip, b) -> Tip { ... }`.
    /// `yontem`: bir `yapı`nın yöntemi (adı yerleşik adlarla çakışabilir).
    fn islev_tanimi(
        &mut self,
        bas: &Sozcuk,
        yontem: bool,
        hatalar: &mut Vec<TurkError>,
    ) -> Sonuc<Islev> {
        let kullanim = "Kullanım: işlev ad(a, b) {";
        let (ad, ad_s) = match self.bak() {
            Tur::Ad(a) => (a.clone(), self.su_an().clone()),
            _ => return Err(self.hata_burada(kullanim)),
        };
        self.ilerle();
        if !self.sembol_mu("(") {
            return Err(self.hata_burada(kullanim));
        }
        let mut parametreler = Vec::new();
        let mut parametre_tipleri = Vec::new();
        if !self.sembol_mu(")") {
            loop {
                match self.bak() {
                    Tur::Ad(p) => {
                        parametreler.push(p.clone());
                        self.ilerle();
                    }
                    _ => return Err(self.hata_burada("Geçersiz parametre adı")),
                }
                parametre_tipleri.push(if self.sembol_mu(":") {
                    Some(self.tip()?)
                } else {
                    None
                });
                if self.sembol_mu(",") {
                    continue;
                }
                self.bekle(")")?;
                break;
            }
        }
        let katli = katla(&ad);
        if !yontem
            && (DSL_KOMUTLARI.contains(&katli.as_str())
                || YERLESIK_ISLEVLER.contains(&katli.as_str()))
        {
            return Err(self.hata_at(&ad_s, format!("'{ad}' yerleşik bir ad; başka bir ad seçin")));
        }
        let donus = if self.sembol_mu("->") {
            Some(self.tip()?)
        } else {
            None
        };
        let govde = self.govde(bas, "işlev", hatalar)?;
        Ok(Islev {
            ad,
            parametreler,
            parametre_tipleri,
            donus,
            govde,
            satir: bas.satir,
        })
    }

    /// `yapı` sözcüğünden sonrası:
    /// `Ad { alan: Tip = varsayılan  ...  işlev yontem() { ... } }`.
    fn yapi_tanimi(&mut self, bas: &Sozcuk, hatalar: &mut Vec<TurkError>) -> Sonuc<YapiTanimi> {
        let ad_s = self.su_an().clone();
        let Tur::Ad(ad) = &ad_s.tur else {
            unreachable!("çağıran denetledi")
        };
        let ad = ad.clone();
        self.ilerle();
        let katli = katla(&ad);
        if DSL_KOMUTLARI.contains(&katli.as_str())
            || YERLESIK_ISLEVLER.contains(&katli.as_str())
            || !matches!(Tip::addan(&ad), Tip::Ad(_))
            || katli == "katman"
            || nesne::OPTIMIZERLER.contains(&katli.as_str())
        {
            return Err(self.hata_at(&ad_s, format!("'{ad}' yerleşik bir ad; başka bir ad seçin")));
        }
        self.bekle("{")?;
        let mut alanlar: Vec<Alan> = Vec::new();
        let mut yontemler: Vec<Rc<Islev>> = Vec::new();
        let mut adlar: Vec<String> = Vec::new();
        loop {
            self.satir_sonlarini_atla();
            if self.sembol_mu("}") {
                break;
            }
            let oge = self.su_an().clone();
            let oge_adi =
                match &oge.tur {
                    Tur::Son => return Err(self.hata_at(bas, "Blok kapanmadı: '}' eksik")),
                    Tur::Ad(a) => a.clone(),
                    _ => return Err(self.hata_burada(
                        "yapı içinde alan (ad: Tip) ya da yöntem (işlev ad() { ... }) bekleniyordu",
                    )),
                };
            self.ilerle();
            let (yeni_ad, konum) = if katla(&oge_adi) == "islev" {
                let islev = self.islev_tanimi(&oge, true, hatalar)?;
                if islev.parametreler.iter().any(|p| katla(p) == "bu") {
                    return Err(self.hata_at(
                        &oge,
                        format!(
                            "'{}' yönteminde 'bu' parametre adı olamaz; nesnenin kendisidir",
                            islev.ad
                        ),
                    ));
                }
                let ad = islev.ad.clone();
                yontemler.push(Rc::new(islev));
                (ad, self.s[self.i - 1].clone())
            } else {
                let tip = if self.sembol_mu(":") {
                    Some(self.tip()?)
                } else {
                    None
                };
                let varsayilan = if self.sembol_mu("=") {
                    Some(self.ifade()?)
                } else {
                    None
                };
                alanlar.push(Alan {
                    ad: oge_adi.clone(),
                    tip,
                    varsayilan,
                });
                (oge_adi, oge.clone())
            };
            if adlar.iter().any(|a| katla(a) == katla(&yeni_ad)) {
                return Err(self.hata_at(
                    &konum,
                    format!("'{ad}' yapısında '{yeni_ad}' iki kez tanımlı"),
                ));
            }
            adlar.push(yeni_ad);
            if !matches!(self.bak(), Tur::YeniSatir | Tur::Sembol("}")) {
                return Err(self.hata_burada("Beklenmeyen ifade devamı"));
            }
        }
        if let Some(i) = alanlar.iter().position(|a| a.varsayilan.is_some()) {
            if let Some(a) = alanlar[i..].iter().find(|a| a.varsayilan.is_none()) {
                return Err(self.hata_at(
                    &ad_s,
                    format!(
                        "'{ad}' yapısında varsayılan değeri olmayan '{}' alanı, varsayılanı olan '{}' alanından sonra gelemez",
                        a.ad, alanlar[i].ad
                    ),
                ));
            }
        }
        Ok(YapiTanimi {
            ad,
            alanlar,
            yontemler,
            satir: bas.satir,
        })
    }

    /// Tip: `Sayı`, `Liste[Sayı]`, `Sözlük[Metin, Sayı]`.
    fn tip(&mut self) -> Sonuc<Tip> {
        let ad = match self.bak() {
            Tur::Ad(a) => a.clone(),
            _ => {
                return Err(self.hata_burada("Tip adı bekleniyordu (ör. Sayı, Metin, Liste[Sayı])"))
            }
        };
        let bas = self.su_an().clone();
        self.ilerle();
        let tip = Tip::addan(&ad);
        if !self.sembol_mu("[") {
            return Ok(tip);
        }
        let mut ic = vec![self.derinde(Self::tip)?];
        while self.sembol_mu(",") {
            ic.push(self.derinde(Self::tip)?);
        }
        self.bekle("]")?;
        match (tip, ic.len()) {
            (Tip::Liste(_), 1) => Ok(Tip::Liste(Box::new(ic.remove(0)))),
            (Tip::Sozluk(_), 1) => Ok(Tip::Sozluk(Box::new(ic.remove(0)))),
            (Tip::Sozluk(_), 2) if ic[0] == Tip::Metin => Ok(Tip::Sozluk(Box::new(ic.remove(1)))),
            (Tip::Sozluk(_), 2) => Err(self.hata_at(
                &bas,
                "Sözlük anahtarları her zaman Metin: Sözlük[Metin, Sayı]",
            )),
            (Tip::Liste(_), _) => Err(self.hata_at(&bas, "Liste tek öğe tipi alır: Liste[Sayı]")),
            (Tip::Sozluk(_), _) => {
                Err(self.hata_at(&bas, "Kullanım: Sözlük[Sayı] ya da Sözlük[Metin, Sayı]"))
            }
            (diger, _) => Err(self.hata_at(&bas, format!("'{diger}' tipi parametre almaz"))),
        }
    }

    /// `egitt 10` gibi tanınmayan bir satır için anlaşılır mesaj.
    fn bilinmeyen_komut(&self, bas_i: usize, ozgun: TurkError) -> TurkError {
        if self.sinir_asildi {
            return ozgun;
        }
        if let Tur::Ad(ad) = &self.s[bas_i].tur {
            if !matches!(
                self.s[bas_i + 1].tur,
                Tur::Sembol("(") | Tur::YeniSatir | Tur::Son
            ) {
                let mut son = bas_i;
                while !matches!(self.s[son + 1].tur, Tur::YeniSatir | Tur::Son) {
                    son += 1;
                }
                let mut mesaj = format!("Desteklenmeyen komut: {}", self.parca(bas_i, son));
                if let Some(o) = oneri(ad, DSL_KOMUTLARI.iter().copied()) {
                    mesaj.push_str(&format!(" — '{o}' mi demek istediniz?"));
                }
                return self.hata_at(&self.s[bas_i], mesaj);
            }
        }
        ozgun
    }

    // ── İfadeler ──────────────────────────────────────────────────────────

    fn ifade(&mut self) -> Sonuc<Ifade> {
        self.derinde(Self::veya)
    }

    fn veya(&mut self) -> Sonuc<Ifade> {
        let mut sol = self.ve()?;
        while self.kelime_mi("veya") || self.sembol_mu("||") {
            let y = self.yukseklik;
            let sag = self.ve()?;
            self.dugum(y.max(self.yukseklik))?;
            sol = Ifade::Ikili(Islec::Veya, Box::new(sol), Box::new(sag));
        }
        Ok(sol)
    }

    fn ve(&mut self) -> Sonuc<Ifade> {
        let mut sol = self.degil()?;
        while self.kelime_mi("ve") || self.sembol_mu("&&") {
            let y = self.yukseklik;
            let sag = self.degil()?;
            self.dugum(y.max(self.yukseklik))?;
            sol = Ifade::Ikili(Islec::Ve, Box::new(sol), Box::new(sag));
        }
        Ok(sol)
    }

    fn degil(&mut self) -> Sonuc<Ifade> {
        if self.kelime_mi("degil") || self.sembol_mu("!") {
            let ic = self.derinde(Self::degil)?;
            self.dugum(self.yukseklik)?;
            return Ok(Ifade::Degil(Box::new(ic)));
        }
        self.karsilastirma()
    }

    fn karsilastirma(&mut self) -> Sonuc<Ifade> {
        let sol = self.toplama()?;
        let islec = match self.bak() {
            Tur::Sembol("==") => Islec::Esit,
            Tur::Sembol("!=") => Islec::EsitDegil,
            Tur::Sembol("<=") => Islec::KucukEsit,
            Tur::Sembol(">=") => Islec::BuyukEsit,
            Tur::Sembol("<") => Islec::Kucuk,
            Tur::Sembol(">") => Islec::Buyuk,
            _ => return Ok(sol),
        };
        self.ilerle();
        let y = self.yukseklik;
        let sag = self.toplama()?;
        self.dugum(y.max(self.yukseklik))?;
        Ok(Ifade::Ikili(islec, Box::new(sol), Box::new(sag)))
    }

    fn toplama(&mut self) -> Sonuc<Ifade> {
        let mut sol = self.carpma()?;
        loop {
            let islec = match self.bak() {
                Tur::Sembol("+") => Islec::Topla,
                Tur::Sembol("-") => Islec::Cikar,
                _ => return Ok(sol),
            };
            self.ilerle();
            let y = self.yukseklik;
            let sag = self.carpma()?;
            self.dugum(y.max(self.yukseklik))?;
            sol = Ifade::Ikili(islec, Box::new(sol), Box::new(sag));
        }
    }

    fn carpma(&mut self) -> Sonuc<Ifade> {
        let mut sol = self.tekli()?;
        loop {
            let islec = match self.bak() {
                Tur::Sembol("*") => Islec::Carp,
                Tur::Sembol("/") => Islec::Bol,
                Tur::Sembol("%") => Islec::Mod,
                _ => return Ok(sol),
            };
            self.ilerle();
            let y = self.yukseklik;
            let sag = self.tekli()?;
            self.dugum(y.max(self.yukseklik))?;
            sol = Ifade::Ikili(islec, Box::new(sol), Box::new(sag));
        }
    }

    fn tekli(&mut self) -> Sonuc<Ifade> {
        if self.sembol_mu("-") {
            let ic = self.derinde(Self::tekli)?;
            self.dugum(self.yukseklik)?;
            return Ok(Ifade::Eksi(Box::new(ic)));
        }
        let mut ifade = self.birincil()?;
        loop {
            let y = self.yukseklik;
            if self.sembol_mu("[") {
                let indeks = self.ifade()?;
                self.dugum(y.max(self.yukseklik))?;
                self.bekle("]")?;
                ifade = Ifade::Indeks(Box::new(ifade), Box::new(indeks));
            } else if self.sembol_mu(".") {
                let ad = match self.bak() {
                    Tur::Ad(a) => a.clone(),
                    _ => return Err(self.hata_burada("'.' sonrasında bir ad bekleniyordu")),
                };
                self.ilerle();
                if self.sembol_mu("(") {
                    let (argumanlar, adlandirilmis) = self.argumanlar()?;
                    self.dugum(y.max(self.yukseklik))?;
                    ifade = Ifade::Yontem {
                        nesne: Box::new(ifade),
                        ad,
                        argumanlar,
                        adlandirilmis,
                    };
                } else {
                    self.dugum(y)?;
                    ifade = Ifade::Uye(Box::new(ifade), ad);
                }
            } else {
                return Ok(ifade);
            }
        }
    }

    /// Çağrı argümanları, `(` sonrasından `)` dahil: önce konumsal, sonra
    /// `ad=değer` biçiminde adlandırılmış argümanlar.
    #[allow(clippy::type_complexity)]
    fn argumanlar(&mut self) -> Sonuc<(Vec<Ifade>, Vec<(String, Ifade)>)> {
        let mut konumsal = Vec::new();
        let mut adlandirilmis: Vec<(String, Ifade)> = Vec::new();
        let mut en_yuksek = 0;
        self.yukseklik = 0;
        if self.sembol_mu(")") {
            return Ok((konumsal, adlandirilmis));
        }
        loop {
            if let (Tur::Ad(ad), Tur::Sembol("=" | ":")) = (self.bak(), self.bak_n(1)) {
                let ad = ad.clone();
                let ad_s = self.su_an().clone();
                if adlandirilmis.iter().any(|(a, _)| katla(a) == katla(&ad)) {
                    return Err(self.hata_at(&ad_s, format!("'{ad}' argümanı iki kez verildi")));
                }
                self.ilerle();
                self.ilerle();
                adlandirilmis.push((ad, self.ifade()?));
            } else {
                if !adlandirilmis.is_empty() {
                    return Err(self
                        .hata_burada("Konumsal argüman, adlandırılmış argümandan sonra gelemez"));
                }
                konumsal.push(self.ifade()?);
            }
            en_yuksek = en_yuksek.max(self.yukseklik);
            self.yukseklik = en_yuksek;
            if self.sembol_mu(",") {
                continue;
            }
            self.bekle(")")?;
            return Ok((konumsal, adlandirilmis));
        }
    }

    /// `{` sonrasından `}` dahil: `anahtar: değer` çiftleri. Satır sonları yok sayılır.
    fn sozluk(&mut self) -> Sonuc<Ifade> {
        let mut ciftler = Vec::new();
        let mut en_yuksek = 0;
        loop {
            self.satir_sonlarini_atla();
            if self.sembol_mu("}") {
                self.dugum(en_yuksek)?;
                return Ok(Ifade::Sozluk(ciftler));
            }
            let anahtar = self.ifade()?;
            en_yuksek = en_yuksek.max(self.yukseklik);
            self.satir_sonlarini_atla();
            self.bekle(":")?;
            self.satir_sonlarini_atla();
            let deger = self.ifade()?;
            en_yuksek = en_yuksek.max(self.yukseklik);
            ciftler.push((anahtar, deger));
            self.satir_sonlarini_atla();
            if self.sembol_mu(",") {
                continue;
            }
            self.satir_sonlarini_atla();
            if self.sembol_mu("}") {
                self.dugum(en_yuksek)?;
                return Ok(Ifade::Sozluk(ciftler));
            }
            return Err(self.hata_burada("Sözlükte ',' ya da '}' bekleniyordu"));
        }
    }

    /// Virgülle ayrılmış ifadeler, `kapanis`a kadar.
    fn liste(&mut self, kapanis: &str) -> Sonuc<Vec<Ifade>> {
        let mut ogeler = Vec::new();
        let mut en_yuksek = 0;
        self.yukseklik = 0;
        if self.sembol_mu(kapanis) {
            return Ok(ogeler);
        }
        loop {
            ogeler.push(self.ifade()?);
            en_yuksek = en_yuksek.max(self.yukseklik);
            self.yukseklik = en_yuksek;
            if self.sembol_mu(",") {
                continue;
            }
            self.bekle(kapanis)?;
            return Ok(ogeler);
        }
    }

    fn birincil(&mut self) -> Sonuc<Ifade> {
        let s = self.su_an().clone();
        self.yukseklik = 0;
        match &s.tur {
            Tur::Sembol("(") => {
                self.ilerle();
                if self.sembol_mu(")") {
                    return Ok(Ifade::Demet(Vec::new()));
                }
                let ic = self.ifade()?;
                if !self.sembol_mu(",") {
                    self.bekle(")")?;
                    return Ok(ic);
                }
                // Demet: `(a,)`, `(a, b)`
                let mut ogeler = vec![ic];
                let y = self.yukseklik;
                if !self.sembol_mu(")") {
                    ogeler.extend(self.liste(")")?);
                }
                self.dugum(y.max(self.yukseklik))?;
                Ok(Ifade::Demet(ogeler))
            }
            Tur::Sembol("{") => {
                self.ilerle();
                self.sozluk()
            }
            Tur::Sembol("[") => {
                self.ilerle();
                let ogeler = self.liste("]")?;
                self.dugum(self.yukseklik)?;
                Ok(Ifade::Liste(ogeler))
            }
            Tur::Metin(m) => {
                self.ilerle();
                Ok(Ifade::Sabit(Deger::Metin(m.clone())))
            }
            Tur::Sayi(n) => {
                self.ilerle();
                Ok(Ifade::Sabit(Deger::Sayi(*n)))
            }
            Tur::Ad(ad) => {
                self.ilerle();
                let katli = katla(ad);
                match katli.as_str() {
                    "dogru" => return Ok(Ifade::Sabit(Deger::Mantiksal(true))),
                    "yanlis" => return Ok(Ifade::Sabit(Deger::Mantiksal(false))),
                    "yok" => return Ok(Ifade::Sabit(Deger::Yok)),
                    _ => {}
                }
                if !matches!(self.bak(), Tur::Sembol("(")) {
                    return Ok(Ifade::Degisken(ad.clone()));
                }
                if DSL_KOMUTLARI.contains(&katli.as_str()) {
                    let ham = self.ham_argumanlar()?;
                    // Argümanlar ayrı ayrıştırılır; iç içelik oradan sürer
                    let sonuc = self.derinde(|a| Ok(dsl_argumanlari_derinde(&ham, a.ic_ice)))?;
                    let (argumanlar, yukseklik) = match sonuc {
                        Ok(Some((argumanlar, y))) => (Some(Box::new(argumanlar)), y),
                        Ok(None) => (None, 0),
                        Err(mesaj) => {
                            self.sinir_asildi = true;
                            return Err(self.hata_at(&s, mesaj));
                        }
                    };
                    self.dugum(yukseklik)?;
                    return Ok(Ifade::Dsl {
                        ad: katli,
                        ham,
                        argumanlar,
                    });
                }
                self.ilerle();
                let (argumanlar, adlandirilmis) = self.argumanlar()?;
                self.dugum(self.yukseklik)?;
                Ok(Ifade::Cagri {
                    ad: ad.clone(),
                    argumanlar,
                    adlandirilmis,
                })
            }
            Tur::YeniSatir | Tur::Son => Err(self.hata_burada("İfade bekleniyordu")),
            Tur::Sembol(c) => Err(self.hata_burada(format!("Beklenmeyen karakter '{c}'"))),
            Tur::Bilinmeyen(c) => Err(self.hata_burada(format!("Beklenmeyen karakter '{c}'"))),
        }
    }

    /// Model komutunun `(` … `)` arasındaki kaynağını olduğu gibi alır.
    fn ham_argumanlar(&mut self) -> Sonuc<String> {
        let acilis = self.i;
        self.bekle("(")?;
        let mut derinlik = 1usize;
        loop {
            match self.bak() {
                Tur::Sembol("(") | Tur::Sembol("[") => derinlik += 1,
                Tur::Sembol(")") | Tur::Sembol("]") => {
                    derinlik -= 1;
                    if derinlik == 0 {
                        let bas = self.s[acilis].son;
                        let son = self.su_an().bas;
                        self.ilerle();
                        return Ok(tek_satir(&self.kaynak[bas..son]));
                    }
                }
                Tur::Son | Tur::YeniSatir => {
                    return Err(self.hata_at(&self.s[acilis], "Kapanmayan parantez"));
                }
                _ => {}
            }
            self.ilerle();
        }
    }
}

/// Kaynağı ayrıştırır: bütün sözdizimi hataları çalıştırmadan önce bulunur.
pub(super) fn ayristir(kaynak: &str) -> Result<Vec<Deyim>> {
    let mut a = Ayristirici::yeni(kaynak)?;
    let mut hatalar = Vec::new();
    let deyimler = a.blok(true, &mut hatalar);
    match hatalar.len() {
        0 => Ok(deyimler),
        1 => Err(hatalar.pop().expect("bir hata")),
        n => {
            let metinler: Vec<String> = hatalar
                .iter()
                .map(|e| match e {
                    TurkError::SyntaxError(m) => m.clone(),
                    diger => diger.to_string(),
                })
                .collect();
            let ek = if n >= AZAMI_HATA {
                " (ilk 10'u gösteriliyor)"
            } else {
                ""
            };
            Err(TurkError::SyntaxError(format!(
                "{n} hata bulundu{ek}\n  {}",
                metinler.join("\n  ")
            )))
        }
    }
}

/// Model komutunun argümanlarını ifade olarak ayrıştırır. Eski, ifadeye
/// uymayan biçimlerde (`veri_yukle(veri/x.csv)`) `None` döner.
#[cfg(test)]
pub(super) fn dsl_argumanlari(ham: &str) -> Option<DslArgumanlari> {
    let (argumanlar, _) = dsl_argumanlari_derinde(ham, 0).ok()??;
    Some(argumanlar)
}

/// `dsl_argumanlari`, `ic_ice` düzeyinden başlayarak; ağaç yüksekliğini de
/// döndürür. İç içelik ya da uzunluk sınırı aşılırsa `Err(mesaj)`.
fn dsl_argumanlari_derinde(
    ham: &str,
    ic_ice: usize,
) -> std::result::Result<Option<(DslArgumanlari, usize)>, &'static str> {
    let kaynak = format!("({ham})");
    let Ok(mut a) = Ayristirici::yeni(&kaynak) else {
        return Ok(None);
    };
    a.ic_ice = ic_ice;
    let sonuc = a.bekle("(").and_then(|()| a.argumanlar());
    if a.sinir_asildi {
        return Err("Komutun argümanları çok derin iç içe ya da çok uzun; \
                    ara sonuçları değişkenlere ayırın");
    }
    a.satir_sonlarini_atla();
    let tam = matches!(a.bak(), Tur::Son);
    Ok(sonuc.ok().filter(|_| tam).map(|s| (s, a.yukseklik)))
}

/// Tek bir ifadeyi ayrıştırır (model komutu argümanları için).
pub(super) fn ifade_ayristir(metin: &str) -> Result<Ifade> {
    let mut a = Ayristirici::yeni(metin)?;
    a.satir_sonlarini_atla();
    let ifade = a.ifade()?;
    a.satir_sonlarini_atla();
    if !matches!(a.bak(), Tur::Son) {
        return Err(a.hata_burada("Beklenmeyen ifade devamı"));
    }
    Ok(ifade)
}
