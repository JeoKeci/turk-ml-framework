//! Tip denetimi (`turk denetle`, çalıştırmadan).
//!
//! Tip yazılan değişkenler, parametreler ve dönüş değerleri ile yerleşik ve
//! modül işlevlerinin imzaları denetlenir. Tip yazılmayan değişkenlerin tipi
//! atamalarından çıkarılır: bir kapsamdaki bütün atamaları aynı tipteyse o
//! tiptir, değilse `Herhangi`. `Herhangi` hiçbir denetime girmez; böylece tip
//! yazılmamış kod yalnızca kesin hatalarda (ör. `"a" - 1`) uyarı alır.

use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use super::tip::{ortak, Tip};
use super::{
    bilinmeyen_uye_metni, katla, modul, nesne, Deyim, Ifade, Islec, Islev, Kullanim, YapiTanimi,
};

/// Bir parametrenin kabul ettiği değerler (yerleşik ve modül işlevleri).
#[derive(Clone, Copy)]
enum Beklenen {
    /// Sayı ya da mantıksal (`doğru` 1 sayılır)
    Sayisal,
    Metin,
    Liste,
    /// Liste ya da demet
    Dizi,
    /// Liste, demet, sözlük ya da metin
    Topluluk,
    Herhangi,
}

impl Beklenen {
    fn kabul(self, t: &Tip) -> bool {
        matches!(t, Tip::Herhangi)
            || match self {
                Beklenen::Sayisal => matches!(t, Tip::Sayi | Tip::Mantiksal),
                Beklenen::Metin => matches!(t, Tip::Metin),
                Beklenen::Liste => matches!(t, Tip::Liste(_)),
                Beklenen::Dizi => matches!(t, Tip::Liste(_) | Tip::Demet),
                Beklenen::Topluluk => {
                    matches!(t, Tip::Liste(_) | Tip::Demet | Tip::Sozluk(_) | Tip::Metin)
                }
                Beklenen::Herhangi => true,
            }
    }

    fn ad(self) -> &'static str {
        match self {
            Beklenen::Sayisal => "Sayı",
            Beklenen::Metin => "Metin",
            Beklenen::Liste => "Liste",
            Beklenen::Dizi => "Liste ya da Demet",
            Beklenen::Topluluk => "Liste, Demet, Sözlük ya da Metin",
            Beklenen::Herhangi => "Herhangi",
        }
    }
}

/// İmza: parametreler (sonuncusu `degisken` ise tekrarlanır) ve dönüş tipi.
struct Imza {
    parametreler: &'static [Beklenen],
    degisken: bool,
    donus: Tip,
}

fn imza(parametreler: &'static [Beklenen], donus: Tip) -> Imza {
    Imza {
        parametreler,
        degisken: false,
        donus,
    }
}

fn liste(t: Tip) -> Tip {
    Tip::Liste(Box::new(t))
}

use Beklenen::*;

/// Yerleşik işlevlerin imzaları.
fn yerlesik_imza(ad: &str) -> Option<Imza> {
    Some(match ad {
        "yazdir" => Imza {
            parametreler: &[Herhangi],
            degisken: true,
            donus: Tip::Yok,
        },
        "uzunluk" => imza(&[Topluluk], Tip::Sayi),
        "aralik" => imza(&[Sayisal, Sayisal, Sayisal], liste(Tip::Sayi)),
        "yuvarla" => imza(&[Sayisal, Sayisal], Tip::Sayi),
        "mutlak" | "karekok" => imza(&[Sayisal], Tip::Sayi),
        "us" => imza(&[Sayisal, Sayisal], Tip::Sayi),
        "metin" => imza(&[Herhangi], Tip::Metin),
        "sayi" => imza(&[Herhangi], Tip::Sayi),
        // Tek bir liste ya da sayılar
        "min" | "maks" | "toplam" | "ortalama" => Imza {
            parametreler: &[Herhangi],
            degisken: true,
            donus: Tip::Sayi,
        },
        "ekle" => imza(&[Liste, Herhangi], liste(Tip::Herhangi)),
        _ => return None,
    })
}

/// Standart kütüphane işlevlerinin imzaları.
fn modul_imza(modul: &str, ad: &str) -> Option<Imza> {
    Some(match (modul, ad) {
        ("matematik", "log" | "us") => imza(&[Sayisal, Sayisal], Tip::Sayi),
        ("matematik", _) => imza(&[Sayisal], Tip::Sayi),
        ("metin", "birlestir") => imza(&[Dizi, Metin], Tip::Metin),
        ("metin", "tekrarla") => imza(&[Metin, Sayisal], Tip::Metin),
        ("metin", "bicimle") => Imza {
            parametreler: &[Metin, Herhangi],
            degisken: true,
            donus: Tip::Metin,
        },
        ("metin", "sayi_mi") => imza(&[Metin], Tip::Mantiksal),
        ("metin", "ters") => imza(&[Metin], Tip::Metin),
        ("dosya", "oku") => imza(&[Metin], Tip::Metin),
        ("dosya", "satirlar") => imza(&[Metin], liste(Tip::Metin)),
        ("dosya", "yaz" | "ekle") => imza(&[Metin, Herhangi], Tip::Yok),
        ("dosya", "var_mi") => imza(&[Metin], Tip::Mantiksal),
        ("zaman", "simdi" | "sayac") => imza(&[], Tip::Sayi),
        ("zaman", "tarih") => imza(&[], Tip::Metin),
        ("zaman", "bekle") => imza(&[Sayisal], Tip::Yok),
        _ => return None,
    })
}

impl Imza {
    fn parametre(&self, i: usize) -> Option<Beklenen> {
        self.parametreler.get(i).copied().or_else(|| {
            self.degisken
                .then(|| self.parametreler.last().copied())
                .flatten()
        })
    }
}

/// Bir değişkenin değerinin geldiği yer.
enum Kaynak<'a> {
    Ifade(&'a Ifade),
    /// `her x için liste`: listenin öğesi
    Oge(&'a Ifade),
    Sabit(Tip),
}

/// Üst düzey ya da bir işlevin kapsamı.
#[derive(Default)]
struct Kapsam {
    /// Bu kapsamda tanımlanan adlar
    adlar: HashSet<String>,
    /// Tipi yazılarak tanımlananlar
    bildirilen: HashMap<String, Tip>,
    /// Henüz tipli tanımı görülmemiş adların tipsiz atamaları (kaynak sırasıyla)
    tipsiz: HashMap<String, Vec<*const Deyim>>,
    /// Tipli tanımından önce gelen atamalar: çalışırken tip henüz yokken
    /// yapıldıkları için denetlenmez; tanımdan sonrakiler denetlenir.
    serbest: HashSet<*const Deyim>,
    /// Tanımından önce başka tipte değer almış olabilecek adlar: tip çıkarımında
    /// yazılan tip kesin sayılmaz.
    karisik: HashSet<String>,
    /// Yazılan ya da çıkarılan tipler
    tipler: HashMap<String, Tip>,
    /// İşlev kapsamında: işlevin adı ve yazılan dönüş tipi
    donus: Option<(String, Tip)>,
}

pub(super) struct TipDenetci {
    islevler: HashMap<String, Rc<Islev>>,
    /// Katlanmış ad → `yapı` tanımı
    yapilar: HashMap<String, Rc<YapiTanimi>>,
    moduller: HashMap<String, &'static str>,
    global: Kapsam,
    pub(super) bulgular: Vec<String>,
}

impl Kapsam {
    fn tipsiz_ata(&mut self, ad: &str, deyim: Option<&Deyim>) {
        self.adlar.insert(ad.to_string());
        if !self.bildirilen.contains_key(ad) {
            let l = self.tipsiz.entry(ad.to_string()).or_default();
            l.extend(deyim.map(|d| d as *const Deyim));
        }
    }

    fn tipli_tanim(&mut self, ad: &str, tip: &Tip) {
        self.adlar.insert(ad.to_string());
        if let Some(once) = self.tipsiz.remove(ad) {
            self.serbest.extend(once);
            self.karisik.insert(ad.to_string());
        }
        self.bildirilen
            .entry(ad.to_string())
            .or_insert_with(|| tip.clone());
    }

    /// Çıkarımda kesin sayılan yazılı tipler
    fn kesin_tipler(&self) -> HashMap<String, Tip> {
        self.bildirilen
            .iter()
            .filter(|(ad, _)| !self.karisik.contains(*ad))
            .map(|(a, t)| (a.clone(), t.clone()))
            .collect()
    }

    /// Bu deyimde `ad` için beklenen yazılı tip (tanımdan önceki atamalarda yok)
    fn beklenen(&self, ad: &str, deyim: &Deyim) -> Option<Tip> {
        if self.serbest.contains(&(deyim as *const Deyim)) {
            return None;
        }
        self.bildirilen.get(ad).cloned()
    }
}

impl TipDenetci {
    /// Bütün dosyaların üst düzey deyimlerinden genel kapsamı kurar.
    pub(super) fn yeni<'a>(dosyalar: impl Iterator<Item = &'a [Deyim]> + Clone) -> Self {
        let mut d = TipDenetci {
            islevler: HashMap::new(),
            yapilar: HashMap::new(),
            moduller: HashMap::new(),
            global: Kapsam::default(),
            bulgular: Vec::new(),
        };
        let mut kaynaklar: HashMap<String, Vec<Kaynak>> = HashMap::new();
        for deyimler in dosyalar.clone() {
            d.islevleri_topla(deyimler);
            kapsam_topla(deyimler, &mut d.global, &mut kaynaklar, &mut d.moduller);
        }
        d.global.tipler = d.global.kesin_tipler();
        // Çıkarım: bir adın tipi başka adlara bağlı olabilir; birkaç tur yeterli
        for _ in 0..3 {
            let yeni = d.cikar(&kaynaklar, &d.global, None);
            d.global.tipler = yeni;
        }
        d
    }

    fn islevleri_topla(&mut self, deyimler: &[Deyim]) {
        for d in deyimler {
            match d {
                Deyim::Islev(i) => {
                    self.islevler.insert(katla(&i.ad), Rc::clone(i));
                }
                Deyim::Yapi(y) => {
                    self.yapilar.insert(katla(&y.ad), Rc::clone(y));
                }
                Deyim::Eger { dallar, degilse } => {
                    for (_, g) in dallar {
                        self.islevleri_topla(g);
                    }
                    if let Some(g) = degilse {
                        self.islevleri_topla(g);
                    }
                }
                Deyim::Her { govde, .. } | Deyim::Tekrarla { govde, .. } => {
                    self.islevleri_topla(govde)
                }
                Deyim::Dene { govde, yakala, .. } => {
                    self.islevleri_topla(govde);
                    self.islevleri_topla(yakala);
                }
                _ => {}
            }
        }
    }

    /// Kaynaklardan tipleri çıkarır (yazılan tipler önceliklidir).
    fn cikar(
        &self,
        kaynaklar: &HashMap<String, Vec<Kaynak>>,
        kapsam: &Kapsam,
        yerel: Option<&Kapsam>,
    ) -> HashMap<String, Tip> {
        let mut tipler = kapsam.kesin_tipler();
        for (ad, k) in kaynaklar {
            if tipler.contains_key(ad) {
                continue;
            }
            let t = ortak(k.iter().map(|k| match k {
                Kaynak::Ifade(i) => self.tip(i, yerel),
                Kaynak::Oge(i) => oge_tipi(&self.tip(i, yerel)),
                Kaynak::Sabit(t) => t.clone(),
            }));
            tipler.insert(ad.clone(), t);
        }
        tipler
    }

    fn bildir(&mut self, satir: usize, mesaj: impl std::fmt::Display) {
        self.bulgular.push(format!("Satır {satir}: {mesaj}"));
    }

    fn bilinmeyen_tip(&self, t: &Tip) -> Option<String> {
        t.bilinmeyen(self.yapilar.values().map(|y| y.ad.as_str()))
    }

    /// Tipi bir `yapı` ise tanımı.
    fn yapi(&self, t: &Tip) -> Option<Rc<YapiTanimi>> {
        match t {
            Tip::Ad(a) => self.yapilar.get(&katla(a)).cloned(),
            _ => None,
        }
    }

    /// Bir dosyanın deyimlerini denetler.
    pub(super) fn denetle(&mut self, deyimler: &[Deyim]) {
        self.blok(deyimler, None);
    }

    fn kapsam<'k>(&'k self, yerel: Option<&'k Kapsam>) -> &'k Kapsam {
        yerel.unwrap_or(&self.global)
    }

    fn degisken_tipi(&self, ad: &str, yerel: Option<&Kapsam>) -> Tip {
        if let Some(y) = yerel.filter(|y| y.adlar.contains(ad)) {
            return y.tipler.get(ad).cloned().unwrap_or(Tip::Herhangi);
        }
        if self.moduller.contains_key(ad) {
            return Tip::Modul;
        }
        self.global.tipler.get(ad).cloned().unwrap_or(Tip::Herhangi)
    }

    fn modul_adi(&self, ifade: &Ifade, yerel: Option<&Kapsam>) -> Option<&'static str> {
        match ifade {
            Ifade::Degisken(ad) if !yerel.is_some_and(|y| y.adlar.contains(ad)) => {
                self.moduller.get(ad).copied()
            }
            _ => None,
        }
    }

    /// İfadenin tipi (bilinmiyorsa `Herhangi`).
    fn tip(&self, ifade: &Ifade, yerel: Option<&Kapsam>) -> Tip {
        match ifade {
            Ifade::Sabit(d) => Tip::degerin(d),
            Ifade::Liste(l) => liste(ortak(l.iter().map(|i| self.tip(i, yerel)))),
            Ifade::Sozluk(c) => {
                Tip::Sozluk(Box::new(ortak(c.iter().map(|(_, d)| self.tip(d, yerel)))))
            }
            Ifade::Demet(_) => Tip::Demet,
            Ifade::Degisken(ad) => self.degisken_tipi(ad, yerel),
            Ifade::Degil(_) => Tip::Mantiksal,
            Ifade::Eksi(_) => Tip::Sayi,
            Ifade::Ikili(islec, a, b) => {
                let (ta, tb) = (self.tip(a, yerel), self.tip(b, yerel));
                match islec {
                    Islec::Topla => match (&ta, &tb) {
                        (Tip::Metin, _) | (_, Tip::Metin) => Tip::Metin,
                        (Tip::Sayi | Tip::Mantiksal, Tip::Sayi | Tip::Mantiksal) => Tip::Sayi,
                        (Tip::Liste(x), Tip::Liste(y)) if x == y => ta.clone(),
                        (Tip::Liste(_), Tip::Liste(_)) => liste(Tip::Herhangi),
                        _ => Tip::Herhangi,
                    },
                    Islec::Cikar | Islec::Carp | Islec::Bol | Islec::Mod => Tip::Sayi,
                    _ => Tip::Mantiksal,
                }
            }
            Ifade::Indeks(a, _) => match self.tip(a, yerel) {
                Tip::Liste(t) | Tip::Sozluk(t) => *t,
                Tip::Metin => Tip::Metin,
                _ => Tip::Herhangi,
            },
            Ifade::Uye(n, ad) => match self.modul_adi(n, yerel) {
                Some(m) if modul::sabitler(m).contains(&katla(ad).as_str()) => Tip::Sayi,
                Some(_) => Tip::Herhangi,
                None => self
                    .yapi(&self.tip(n, yerel))
                    .and_then(|y| y.alan_sirasi(ad).and_then(|i| y.alanlar[i].tip.clone()))
                    .unwrap_or(Tip::Herhangi),
            },
            Ifade::Cagri { ad, argumanlar, .. } => {
                let katli = katla(ad);
                if let Some(y) = self.yapilar.get(&katli) {
                    return Tip::Ad(y.ad.clone());
                }
                if let Some(i) = self.islevler.get(&katli) {
                    return i.donus.clone().unwrap_or(Tip::Herhangi);
                }
                if katli == "model" {
                    return Tip::Model;
                }
                if nesne::OPTIMIZERLER.contains(&katli.as_str()) {
                    return Tip::Optimizer;
                }
                if katli == "ekle" {
                    // `ekle(liste, x)`: öğe tipi korunursa liste tipi korunur
                    if let [l, x] = argumanlar.as_slice() {
                        if let Tip::Liste(t) = self.tip(l, yerel) {
                            return liste(ortak([*t, self.tip(x, yerel)].into_iter()));
                        }
                    }
                }
                yerlesik_imza(&katli).map_or(Tip::Herhangi, |i| i.donus)
            }
            Ifade::Yontem { nesne, ad, .. } => {
                if let Ifade::Degisken(k) = &**nesne {
                    let tanimli =
                        yerel.is_some_and(|y| y.adlar.contains(k)) || self.global.adlar.contains(k);
                    if katla(k) == "katman" && !tanimli {
                        return Tip::Katman;
                    }
                }
                match self.modul_adi(nesne, yerel) {
                    Some(m) => modul_imza(m, &katla(ad)).map_or(Tip::Herhangi, |i| i.donus),
                    None => self
                        .yapi(&self.tip(nesne, yerel))
                        .and_then(|y| y.yontem(ad).and_then(|i| i.donus.clone()))
                        .unwrap_or(Tip::Herhangi),
                }
            }
            Ifade::Dsl { ad, .. } if ad == "veri_yukle" => Tip::Veri,
            Ifade::Dsl { .. } => Tip::Herhangi,
        }
    }

    /// `ifade` `t` tipine verilebilir mi? Liste ve sözlük yazımlarında öğeler
    /// tek tek denetlenir (`[1, "a"]` bir `Liste[Sayı]` değildir).
    fn uyar(&self, t: &Tip, ifade: &Ifade, yerel: Option<&Kapsam>) -> bool {
        match (t, ifade) {
            (Tip::Liste(e), Ifade::Liste(l)) => l.iter().all(|i| self.uyar(e, i, yerel)),
            (Tip::Sozluk(e), Ifade::Sozluk(c)) => c.iter().all(|(_, d)| self.uyar(e, d, yerel)),
            _ => t.kabul_eder(&self.tip(ifade, yerel)),
        }
    }

    fn blok(&mut self, deyimler: &[Deyim], yerel: Option<&Kapsam>) {
        for d in deyimler {
            self.deyim(d, yerel);
        }
    }

    fn deyim(&mut self, d: &Deyim, yerel: Option<&Kapsam>) {
        match d {
            Deyim::Atama {
                ad,
                tip,
                ifade,
                satir,
            } => {
                self.ifade(ifade, *satir, yerel);
                if let Some(m) = tip.as_ref().and_then(|t| self.bilinmeyen_tip(t)) {
                    self.bildir(*satir, m);
                    return;
                }
                let beklenen = tip.clone().or_else(|| self.kapsam(yerel).beklenen(ad, d));
                if let Some(t) = beklenen {
                    let gelen = self.tip(ifade, yerel);
                    if !self.uyar(&t, ifade, yerel) {
                        self.bildir(
                            *satir,
                            format!("'{ad}' {t} tipinde; {gelen} değeri atanamaz"),
                        );
                    }
                }
            }
            Deyim::Ifade { ifade, satir, .. } => self.ifade(ifade, *satir, yerel),
            Deyim::HamDsl { .. }
            | Deyim::Kir { .. }
            | Deyim::Devam { .. }
            | Deyim::Kullan { .. } => {}
            Deyim::Eger { dallar, degilse } => {
                for (kosul, govde) in dallar {
                    let satir = super::ifade_satiri(govde).unwrap_or(0);
                    self.ifade(kosul, satir, yerel);
                    self.blok(govde, yerel);
                }
                if let Some(g) = degilse {
                    self.blok(g, yerel);
                }
            }
            Deyim::Her {
                degisken,
                kaynak,
                govde,
                satir,
            } => {
                self.ifade(kaynak, *satir, yerel);
                if let Some(t) = self.kapsam(yerel).beklenen(degisken, d) {
                    let gelen = oge_tipi(&self.tip(kaynak, yerel));
                    if !t.kabul_eder(&gelen) {
                        self.bildir(
                            *satir,
                            format!("'{degisken}' {t} tipinde; öğeleri {gelen} olan bir döngüde kullanılamaz"),
                        );
                    }
                }
                self.blok(govde, yerel);
            }
            Deyim::Tekrarla { sayi, govde, satir } => {
                self.ifade(sayi, *satir, yerel);
                let t = self.tip(sayi, yerel);
                if !Beklenen::Sayisal.kabul(&t) {
                    self.bildir(*satir, format!("'tekrarla' Sayı bekliyor, {t} verildi"));
                }
                self.blok(govde, yerel);
            }
            Deyim::Islev(islev) => self.islev(islev, None),
            Deyim::Yapi(y) => self.yapi_tanimi(y),
            Deyim::AlanAtama {
                nesne,
                alan,
                ifade,
                satir,
            } => {
                self.ifade(nesne, *satir, yerel);
                self.ifade(ifade, *satir, yerel);
                if let Some(y) = self.yapi(&self.tip(nesne, yerel)) {
                    match y.alan_sirasi(alan) {
                        Some(i) => self.alan_denetle(&y, i, ifade, *satir, yerel),
                        None => self.bildir(*satir, bilinmeyen_uye_metni(&y, alan)),
                    }
                }
            }
            Deyim::Dondur { ifade, satir } => {
                if let Some(i) = ifade {
                    self.ifade(i, *satir, yerel);
                }
                if let Some((ad, t)) = yerel.and_then(|y| y.donus.as_ref()) {
                    let gelen = ifade.as_ref().map_or(Tip::Yok, |i| self.tip(i, yerel));
                    if !ifade
                        .as_ref()
                        .map_or(t.kabul_eder(&Tip::Yok), |i| self.uyar(t, i, yerel))
                    {
                        self.bildir(
                            *satir,
                            format!("'{ad}' işlevi {t} döndürmeli, {gelen} döndürüyor"),
                        );
                    }
                }
            }
            Deyim::Dene { govde, yakala, .. } => {
                self.blok(govde, yerel);
                self.blok(yakala, yerel);
            }
        }
    }

    /// `bu`: yapı yöntemiyse yapının tanımı.
    fn islev(&mut self, islev: &Islev, bu: Option<&YapiTanimi>) {
        let gorunen = match bu {
            Some(y) => format!("{}.{}", y.ad, islev.ad),
            None => islev.ad.clone(),
        };
        let mut yerel = Kapsam::default();
        let mut kaynaklar: HashMap<String, Vec<Kaynak>> = HashMap::new();
        if let Some(y) = bu {
            yerel.adlar.insert("bu".into());
            yerel.bildirilen.insert("bu".into(), Tip::Ad(y.ad.clone()));
        }
        for (p, t) in islev.parametreler.iter().zip(&islev.parametre_tipleri) {
            yerel.adlar.insert(p.clone());
            match t {
                Some(t) => {
                    yerel.bildirilen.insert(p.clone(), t.clone());
                }
                None => {
                    yerel.tipsiz_ata(p, None);
                    kaynaklar
                        .entry(p.clone())
                        .or_default()
                        .push(Kaynak::Sabit(Tip::Herhangi))
                }
            }
        }
        let satir = islev.satir;
        for t in islev.parametre_tipleri.iter().flatten().chain(&islev.donus) {
            if let Some(m) = self.bilinmeyen_tip(t) {
                self.bildir(satir, format!("'{gorunen}' işlevi: {m}"));
            }
        }
        let mut moduller = HashMap::new();
        kapsam_topla(&islev.govde, &mut yerel, &mut kaynaklar, &mut moduller);
        if let Some(t) = &islev.donus {
            if !t.kabul_eder(&Tip::Yok) && donus_durumu(&islev.govde) == Donus::Duser {
                self.bildir(
                    satir,
                    format!(
                        "'{gorunen}' işlevi {t} döndürmeli, ama 'dondur' olmadan bitebiliyor (yok döndürür)"
                    ),
                );
            }
        }
        yerel.donus = islev.donus.clone().map(|t| (gorunen.clone(), t));
        yerel.tipler = yerel.kesin_tipler();
        for _ in 0..3 {
            let yeni = self.cikar(&kaynaklar, &yerel, Some(&yerel));
            yerel.tipler = yeni;
        }
        self.blok(&islev.govde, Some(&yerel));
    }

    /// İşleçler ve çağrılar; alt ifadeler de gezilir.
    fn ifade(&mut self, ifade: &Ifade, satir: usize, yerel: Option<&Kapsam>) {
        match ifade {
            Ifade::Sabit(_) | Ifade::Degisken(_) => {}
            Ifade::Liste(l) | Ifade::Demet(l) => {
                for i in l {
                    self.ifade(i, satir, yerel);
                }
            }
            Ifade::Sozluk(c) => {
                for (a, d) in c {
                    self.ifade(a, satir, yerel);
                    self.ifade(d, satir, yerel);
                }
            }
            Ifade::Degil(i) => self.ifade(i, satir, yerel),
            Ifade::Eksi(i) => {
                self.ifade(i, satir, yerel);
                let t = self.tip(i, yerel);
                if !t.sayisal_olabilir() {
                    self.bildir(satir, format!("'-' işareti {t} ile kullanılamaz"));
                }
            }
            Ifade::Ikili(islec, a, b) => {
                self.ifade(a, satir, yerel);
                self.ifade(b, satir, yerel);
                let (ta, tb) = (self.tip(a, yerel), self.tip(b, yerel));
                if let Some(m) = islem_hatasi(*islec, &ta, &tb) {
                    self.bildir(satir, m);
                }
            }
            Ifade::Indeks(a, b) => {
                self.ifade(a, satir, yerel);
                self.ifade(b, satir, yerel);
            }
            Ifade::Uye(n, ad) => {
                self.ifade(n, satir, yerel);
                if let Some(y) = self.yapi(&self.tip(n, yerel)) {
                    if y.alan_sirasi(ad).is_none() {
                        let m = if y.yontem(ad).is_some() {
                            format!("'{ad}' bir yöntem; çağırmak için {ad}(...) yazın")
                        } else {
                            bilinmeyen_uye_metni(&y, ad)
                        };
                        self.bildir(satir, m);
                    }
                }
            }
            Ifade::Yontem {
                nesne,
                ad,
                argumanlar,
                adlandirilmis,
            } => {
                self.ifade(nesne, satir, yerel);
                for i in argumanlar
                    .iter()
                    .chain(adlandirilmis.iter().map(|(_, i)| i))
                {
                    self.ifade(i, satir, yerel);
                }
                if let Some(y) = self.yapi(&self.tip(nesne, yerel)) {
                    if let Some((a, _)) = adlandirilmis.first() {
                        self.bildir(
                            satir,
                            format!("'{ad}' yöntemi adlandırılmış argüman almaz ('{a}')"),
                        );
                    }
                    match y.yontem(ad).cloned() {
                        Some(islev) => {
                            let gorunen = format!("{}.{}", y.ad, islev.ad);
                            if islev.parametreler.len() != argumanlar.len() {
                                self.bildir(
                                    satir,
                                    format!(
                                        "'{gorunen}' {} argüman bekliyor, {} verildi",
                                        islev.parametreler.len(),
                                        argumanlar.len()
                                    ),
                                );
                            }
                            self.parametreleri_denetle(&islev, &gorunen, argumanlar, satir, yerel);
                        }
                        None if y.alan_sirasi(ad).is_some() => self.bildir(
                            satir,
                            format!("'{ad}' bir alan, yöntem değil; {}.{ad} yazın", y.ad),
                        ),
                        None => self.bildir(satir, bilinmeyen_uye_metni(&y, ad)),
                    }
                    return;
                }
                if let Some(m) = self.modul_adi(nesne, yerel) {
                    if let Some(imza) = modul_imza(m, &katla(ad)) {
                        self.argumanlari_denetle(
                            &format!("{m}.{ad}"),
                            &imza,
                            argumanlar,
                            satir,
                            yerel,
                        );
                    }
                }
            }
            Ifade::Dsl { argumanlar, .. } => {
                if let Some(a) = argumanlar {
                    for i in a.0.iter().chain(a.1.iter().map(|(_, i)| i)) {
                        self.ifade(i, satir, yerel);
                    }
                }
            }
            Ifade::Cagri {
                ad,
                argumanlar,
                adlandirilmis,
            } => {
                for i in argumanlar
                    .iter()
                    .chain(adlandirilmis.iter().map(|(_, i)| i))
                {
                    self.ifade(i, satir, yerel);
                }
                let katli = katla(ad);
                if let Some(y) = self.yapilar.get(&katli).cloned() {
                    for (i, a) in argumanlar.iter().enumerate().take(y.alanlar.len()) {
                        self.alan_denetle(&y, i, a, satir, yerel);
                    }
                    for (k, a) in adlandirilmis {
                        if let Some(i) = y.alan_sirasi(k) {
                            self.alan_denetle(&y, i, a, satir, yerel);
                        }
                    }
                } else if let Some(islev) = self.islevler.get(&katli).cloned() {
                    self.parametreleri_denetle(&islev, &islev.ad, argumanlar, satir, yerel);
                } else if let Some(imza) = yerlesik_imza(&katli) {
                    self.argumanlari_denetle(&katli, &imza, argumanlar, satir, yerel);
                }
            }
        }
    }

    fn parametreleri_denetle(
        &mut self,
        islev: &Islev,
        gorunen: &str,
        argumanlar: &[Ifade],
        satir: usize,
        yerel: Option<&Kapsam>,
    ) {
        for ((p, t), a) in islev
            .parametreler
            .iter()
            .zip(&islev.parametre_tipleri)
            .zip(argumanlar)
        {
            let Some(t) = t else { continue };
            let gelen = self.tip(a, yerel);
            if !self.uyar(t, a, yerel) {
                self.bildir(
                    satir,
                    format!(
                        "'{gorunen}' işlevinin '{p}' parametresi {t} bekliyor, {gelen} verildi"
                    ),
                );
            }
        }
    }

    /// Yapının `i`. alanına `ifade` verilebilir mi?
    fn alan_denetle(
        &mut self,
        y: &YapiTanimi,
        i: usize,
        ifade: &Ifade,
        satir: usize,
        yerel: Option<&Kapsam>,
    ) {
        let alan = &y.alanlar[i];
        let Some(t) = &alan.tip else { return };
        if !self.uyar(t, ifade, yerel) {
            let gelen = self.tip(ifade, yerel);
            self.bildir(
                satir,
                format!(
                    "'{}.{}' {t} tipinde; {gelen} değeri atanamaz",
                    y.ad, alan.ad
                ),
            );
        }
    }

    /// Alan tipleri bilinen tipler mi, varsayılanlar uyuyor mu; yöntem gövdeleri.
    fn yapi_tanimi(&mut self, y: &Rc<YapiTanimi>) {
        for (i, alan) in y.alanlar.iter().enumerate() {
            if let Some(m) = alan.tip.as_ref().and_then(|t| self.bilinmeyen_tip(t)) {
                self.bildir(y.satir, format!("'{}.{}': {m}", y.ad, alan.ad));
                continue;
            }
            if let Some(v) = &alan.varsayilan {
                self.ifade(v, y.satir, None);
                self.alan_denetle(y, i, v, y.satir, None);
            }
        }
        for islev in &y.yontemler {
            self.islev(islev, Some(y));
        }
    }

    fn argumanlari_denetle(
        &mut self,
        ad: &str,
        imza: &Imza,
        argumanlar: &[Ifade],
        satir: usize,
        yerel: Option<&Kapsam>,
    ) {
        for (i, a) in argumanlar.iter().enumerate() {
            let Some(beklenen) = imza.parametre(i) else {
                break;
            };
            let gelen = self.tip(a, yerel);
            if !beklenen.kabul(&gelen) {
                self.bildir(
                    satir,
                    format!(
                        "'{ad}' {}. argüman olarak {} bekliyor, {gelen} verildi",
                        i + 1,
                        beklenen.ad()
                    ),
                );
            }
        }
    }
}

/// `her x için kaynak`: `x`in tipi.
fn oge_tipi(kaynak: &Tip) -> Tip {
    match kaynak {
        Tip::Liste(t) => (**t).clone(),
        Tip::Metin | Tip::Sozluk(_) => Tip::Metin,
        Tip::Sayi => Tip::Sayi,
        _ => Tip::Herhangi,
    }
}

/// İki tipi bilinen işlenenle işlem yapılamıyorsa hata metni.
fn islem_hatasi(islec: Islec, a: &Tip, b: &Tip) -> Option<String> {
    let sayisal = |t: &Tip| matches!(t, Tip::Sayi | Tip::Mantiksal);
    // Sayıya çevrilemeyeceği kesin olan tip
    let sayisal_degil = |t: &Tip| !t.sayisal_olabilir();
    let bilinen = |t: &Tip| *t != Tip::Herhangi;
    let simge = match islec {
        Islec::Topla => "+",
        Islec::Cikar => "-",
        Islec::Carp => "*",
        Islec::Bol => "/",
        Islec::Mod => "%",
        Islec::Kucuk => "<",
        Islec::KucukEsit => "<=",
        Islec::Buyuk => ">",
        Islec::BuyukEsit => ">=",
        Islec::Esit | Islec::EsitDegil | Islec::Ve | Islec::Veya => return None,
    };
    let hatali = match islec {
        Islec::Topla => {
            bilinen(a)
                && bilinen(b)
                && !matches!(a, Tip::Metin)
                && !matches!(b, Tip::Metin)
                && !(sayisal(a) && sayisal(b))
                && !(matches!(a, Tip::Liste(_)) && matches!(b, Tip::Liste(_)))
        }
        Islec::Cikar | Islec::Carp | Islec::Bol | Islec::Mod => {
            sayisal_degil(a) || sayisal_degil(b)
        }
        _ => {
            // Karşılaştırma yalnızca iki metin ya da iki sayı arasında
            let kotu = |t: &Tip| bilinen(t) && !matches!(t, Tip::Metin) && !sayisal(t);
            let metin_sayi =
                (matches!(a, Tip::Metin) && sayisal(b)) || (matches!(b, Tip::Metin) && sayisal(a));
            kotu(a) || kotu(b) || metin_sayi
        }
    };
    hatali.then(|| format!("'{simge}' işlemi {a} ve {b} ile yapılamaz"))
}

/// Bir kapsamın (iç bloklar dahil, işlev gövdeleri hariç) adlarını, yazılan
/// tiplerini ve değer kaynaklarını toplar.
fn kapsam_topla<'a>(
    deyimler: &'a [Deyim],
    kapsam: &mut Kapsam,
    kaynaklar: &mut HashMap<String, Vec<Kaynak<'a>>>,
    moduller: &mut HashMap<String, &'static str>,
) {
    for d in deyimler {
        match d {
            Deyim::Atama { ad, tip, ifade, .. } => {
                match tip {
                    Some(t) => kapsam.tipli_tanim(ad, t),
                    None => kapsam.tipsiz_ata(ad, Some(d)),
                }
                kaynaklar
                    .entry(ad.clone())
                    .or_default()
                    .push(Kaynak::Ifade(ifade));
            }
            Deyim::Her {
                degisken,
                kaynak,
                govde,
                ..
            } => {
                kapsam.tipsiz_ata(degisken, Some(d));
                kaynaklar
                    .entry(degisken.clone())
                    .or_default()
                    .push(Kaynak::Oge(kaynak));
                kapsam_topla(govde, kapsam, kaynaklar, moduller);
            }
            Deyim::Kullan {
                hedef: Kullanim::Modul(ad),
                ..
            } => {
                kapsam.tipsiz_ata(ad, None);
                kaynaklar
                    .entry(ad.clone())
                    .or_default()
                    .push(Kaynak::Sabit(Tip::Modul));
                if let Some(m) = modul::bul(&katla(ad)) {
                    moduller.insert(ad.clone(), m);
                }
            }
            Deyim::Eger { dallar, degilse } => {
                for (_, g) in dallar {
                    kapsam_topla(g, kapsam, kaynaklar, moduller);
                }
                if let Some(g) = degilse {
                    kapsam_topla(g, kapsam, kaynaklar, moduller);
                }
            }
            Deyim::Tekrarla { govde, .. } => kapsam_topla(govde, kapsam, kaynaklar, moduller),
            Deyim::Dene {
                govde,
                degisken,
                yakala,
                ..
            } => {
                kapsam_topla(govde, kapsam, kaynaklar, moduller);
                if let Some(a) = degisken {
                    kapsam.tipsiz_ata(a, None);
                    kaynaklar
                        .entry(a.clone())
                        .or_default()
                        .push(Kaynak::Sabit(Tip::Sozluk(Box::new(Tip::Metin))));
                }
                kapsam_topla(yakala, kapsam, kaynaklar, moduller);
            }
            _ => {}
        }
    }
}

/// Bir bloğun sonuna 'dondur' olmadan varılabilir mi?
#[derive(Clone, Copy, PartialEq, Debug)]
enum Donus {
    /// Her yol 'dondur' ile biter
    Doner,
    /// Bazı yollar döngü ya da hata yakalama içinden döner; kesin değil
    Belirsiz,
    /// 'dondur' olmadan biten bir yol kesin var
    Duser,
}

fn donus_durumu(blok: &[Deyim]) -> Donus {
    let mut belirsiz = false;
    for d in blok {
        let durum = match d {
            Deyim::Dondur { .. } => Donus::Doner,
            Deyim::Eger { dallar, degilse } => {
                let mut durumlar: Vec<Donus> =
                    dallar.iter().map(|(_, g)| donus_durumu(g)).collect();
                durumlar.push(degilse.as_deref().map_or(Donus::Duser, donus_durumu));
                if durumlar.iter().all(|d| *d == Donus::Doner) {
                    Donus::Doner
                } else if durumlar.contains(&Donus::Doner) || durumlar.contains(&Donus::Belirsiz) {
                    // Koşulun her zaman doğru olup olmadığı bilinemez
                    Donus::Belirsiz
                } else {
                    Donus::Duser
                }
            }
            Deyim::Her { govde, .. } | Deyim::Tekrarla { govde, .. } => match donus_durumu(govde) {
                Donus::Duser => Donus::Duser,
                _ => Donus::Belirsiz,
            },
            Deyim::Dene { govde, yakala, .. } => {
                match (donus_durumu(govde), donus_durumu(yakala)) {
                    (Donus::Doner, Donus::Doner) => Donus::Doner,
                    (Donus::Duser, Donus::Duser) => Donus::Duser,
                    _ => Donus::Belirsiz,
                }
            }
            _ => Donus::Duser,
        };
        match durum {
            Donus::Doner => return Donus::Doner,
            Donus::Belirsiz => belirsiz = true,
            Donus::Duser => {}
        }
    }
    if belirsiz {
        Donus::Belirsiz
    } else {
        Donus::Duser
    }
}

#[cfg(test)]
mod tests {
    use super::super::cozumle::bulgular;
    use super::*;

    fn bul(kaynak: &str) -> Vec<String> {
        bulgular(kaynak, None).unwrap()
    }

    fn tek(kaynak: &str) -> String {
        let b = bul(kaynak);
        assert_eq!(b.len(), 1, "{b:?}");
        b.into_iter().next().unwrap()
    }

    const NOKTA: &str = "yapı Nokta {\n    x: Sayı\n    y: Sayı = 0\n    \n    işlev uzaklik() -> Sayı {\n        döndür karekok(bu.x * bu.x + bu.y * bu.y)\n    }\n    işlev tasi(dx: Sayı) {\n        bu.x = bu.x + dx\n    }\n}\n";

    #[test]
    fn yapi_hatalari_calistirmadan_bulunur_ve_calisirken_de_hata() {
        // NOKTA 11 satır; denenen satır 12
        for (kaynak, beklenen) in [
            ("Nokta()", "'Nokta' yapısının 'x' alanı verilmedi"),
            ("Nokta(1, 2, 3)", "'Nokta' en çok 2 alan alır, 3 verildi"),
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
                "'Nokta.x' Sayı tipinde; Metin değeri atanamaz",
            ),
            (
                "Nokta(1, y=\"a\")",
                "'Nokta.y' Sayı tipinde; Metin değeri atanamaz",
            ),
            (
                "p = Nokta(1)\np.y = \"a\"",
                "'Nokta.y' Sayı tipinde; Metin değeri atanamaz",
            ),
            (
                "p = Nokta(1)\np.tasi()",
                "'Nokta.tasi' 1 argüman bekliyor, 0 verildi",
            ),
            (
                "p = Nokta(1)\np.tasi(dx=1)",
                "'tasi' yöntemi adlandırılmış argüman almaz ('dx')",
            ),
            (
                "p = Nokta(1)\np.tasi(\"a\")",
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
            ("p: Nokta = 1", "'p' Nokta tipinde; Sayı değeri atanamaz"),
            (
                "islev f(n: Nokta) { }\nf(1)",
                "'f' işlevinin 'n' parametresi Nokta bekliyor, Sayı verildi",
            ),
            (
                "p = Nokta(1)\nyazdir(p.uzaklik() - \"a\")",
                "'-' işlemi Sayı ve Metin ile yapılamaz",
            ),
            (
                "p = Nokta(1)\nyazdir(karekok(p))",
                "'karekok' 1. argüman olarak Sayı bekliyor, Nokta verildi",
            ),
            (
                "islev f() -> Nokta { dondur 1 }\nf()",
                "'f' işlevi Nokta döndürmeli, Sayı döndür",
            ),
        ] {
            let tam = format!("{NOKTA}{kaynak}");
            let b = bul(&tam);
            assert!(b.iter().any(|m| m.contains(beklenen)), "{kaynak}: {b:?}");
            let mut dil = crate::dil::TurkDil::new();
            let e = super::super::calistir(&mut dil, &tam, false, &mut |_| {});
            let e = e.expect_err(kaynak).to_string();
            // İşleç ve yerleşik işlev hataları çalışırken kendi mesajlarıyla gelir
            let ayni_mesaj = !beklenen.starts_with("'-'") && !beklenen.starts_with("'karekok'");
            assert!(
                !ayni_mesaj || e.contains(beklenen),
                "çalışırken {kaynak}: {e}"
            );
        }
    }

    #[test]
    fn yapi_tanimi_denetlenir() {
        assert_eq!(
            tek("yapı A {\n    b: Bilinmez\n}"),
            "Satır 1: 'A.b': Bilinmeyen tip 'Bilinmez'"
        );
        assert_eq!(
            tek("yapı A {\n    b: Sayı = \"a\"\n}"),
            "Satır 1: 'A.b' Sayı tipinde; Metin değeri atanamaz"
        );
        assert!(tek("yapı A {\n    işlev f() -> Sayı { }\n}")
            .contains("'A.f' işlevi Sayı döndürmeli, ama 'dondur' olmadan bitebiliyor"));
        assert!(
            tek("yapı A {\n    x\n    işlev f() -> Sayı { dondur \"a\" }\n}")
                .contains("'A.f' işlevi Sayı döndürmeli, Metin döndürüyor")
        );
        assert!(tek("yapı A {\n    x\n    işlev f() { dondur bu.y }\n}")
            .contains("'A' yapısında 'y' adlı alan ya da yöntem yok"));
        assert!(tek("yapı A {\n    x\n}\nislev A() { }")
            .contains("'A' hem yapı hem işlev olarak tanımlı"));
        // `bu` yalnızca yöntem içinde tanımlı
        assert!(tek("yazdir(bu)").contains("Tanımsız değişken 'bu'"));
        // Yapı adı tip olarak tanınır, tanımdan önce de
        assert!(bul("p: Nokta = Nokta(1)\nyapı Nokta {\n    x\n}").is_empty());
    }

    #[test]
    fn yapilarda_yanlis_alarm_yok() {
        for kaynak in [
            // Tipsiz alanlar her değeri alır
            "yapı A {\n    x\n}\na = A(1)\na.x = \"metin\"\nyazdir(a.x - 1)",
            // Tipi bilinmeyen nesnede üye denetlenmez
            "islev f(o) { dondur o.olmayan }",
            "yapı A {\n    x\n}\nyapı B {\n    y\n}\nl = [A(1), B(2)]\nher o için l { yazdir(o) }",
            // Yöntem kendi yapısını döndürebilir, zincirlenebilir
            "yapı A {\n    x: Sayı\n    işlev arttir() -> A {\n        bu.x = bu.x + 1\n        dondur bu\n    }\n}\nyazdir(A(1).arttir().arttir().x + 1)",
            // Yöntem adı yerleşik adla aynı olabilir
            "yapı A {\n    l = []\n    işlev uzunluk() -> Sayı { dondur uzunluk(bu.l) }\n}\nyazdir(A().uzunluk())",
            // Varsayılan başka bir yapı olabilir
            "yapı A {\n    x = 1\n}\nyapı B {\n    a: A = A()\n}\nyazdir(B().a.x + 1)",
        ] {
            assert!(bul(kaynak).is_empty(), "{kaynak}: {:?}", bul(kaynak));
        }
    }

    #[test]
    fn yazilan_tipler_calistirmadan_denetlenir() {
        assert_eq!(
            tek("x: Sayı = \"bir\""),
            "Satır 1: 'x' Sayı tipinde; Metin değeri atanamaz"
        );
        // Sonraki tipsiz atama da denetlenir; çalışmayan dalda bile
        assert_eq!(
            tek("x: Sayı = 1\neger yanlış {\n    x = [1]\n}"),
            "Satır 3: 'x' Sayı tipinde; Liste[Sayı] değeri atanamaz"
        );
        assert_eq!(
            tek("l: Liste[Sayı] = [1, \"a\"]"),
            "Satır 1: 'l' Liste[Sayı] tipinde; Liste değeri atanamaz"
        );
        assert_eq!(
            tek("islev ort(l: Liste[Sayı]) -> Sayı {\n    dondur toplam(l) / uzunluk(l)\n}\nyazdir(ort(\"abc\"))"),
            "Satır 4: 'ort' işlevinin 'l' parametresi Liste[Sayı] bekliyor, Metin verildi"
        );
        assert_eq!(
            tek("islev ad() -> Metin {\n    dondur 3\n}"),
            "Satır 2: 'ad' işlevi Metin döndürmeli, Sayı döndürüyor"
        );
        // Dönüş tipi çağıranda kullanılır
        assert_eq!(
            tek("islev ad() -> Metin { dondur \"a\" }\nn: Sayı = ad()"),
            "Satır 2: 'n' Sayı tipinde; Metin değeri atanamaz"
        );
        assert_eq!(
            tek("x: Sayy = 1"),
            "Satır 1: Bilinmeyen tip 'Sayy' — 'Sayı' mi demek istediniz?"
        );
    }

    #[test]
    fn tip_cikarimi_ve_imzalar() {
        // Tip yazılmamış değişkenin tipi atamalarından çıkarılır
        assert_eq!(
            tek("ad = \"model\"\nsonuc = ad - 1"),
            "Satır 2: '-' işlemi Metin ve Sayı ile yapılamaz"
        );
        assert_eq!(
            tek("l = [1, 2]\nyazdir(karekok(l))"),
            "Satır 2: 'karekok' 1. argüman olarak Sayı bekliyor, Liste[Sayı] verildi"
        );
        assert_eq!(
            tek("yazdir(uzunluk(3))"),
            "Satır 1: 'uzunluk' 1. argüman olarak Liste, Demet, Sözlük ya da Metin bekliyor, Sayı verildi"
        );
        assert_eq!(
            tek("kullan matematik\nyazdir(matematik.sin(\"x\"))"),
            "Satır 2: 'matematik.sin' 1. argüman olarak Sayı bekliyor, Metin verildi"
        );
        assert_eq!(
            tek("x = [1] < 2"),
            "Satır 1: '<' işlemi Liste[Sayı] ve Sayı ile yapılamaz"
        );
        assert_eq!(
            tek("x = 1 + [2]"),
            "Satır 1: '+' işlemi Sayı ve Liste[Sayı] ile yapılamaz"
        );
        // `her` döngü değişkeni listenin öğe tipini alır
        assert_eq!(
            tek("her s icin [\"a\", \"b\"] {\n    yazdir(s * 2)\n}"),
            "Satır 2: '*' işlemi Metin ve Sayı ile yapılamaz"
        );
    }

    #[test]
    fn tanimdan_once_serbest_sonra_denetlenir() {
        assert_eq!(
            tek("x = \"a\"\nx: Sayı = 1\nx = \"kötü\""),
            "Satır 3: 'x' Sayı tipinde; Metin değeri atanamaz"
        );
        assert!(
            tek("her i icin [\"a\"] { }\ni: Sayı = 1\nher i icin [\"b\"] { }")
                .starts_with("Satır 3: 'i' Sayı tipinde")
        );
        // Çalışırken de aynı: tanımdan önceki serbest, sonraki hata
        let mut dil = crate::dil::TurkDil::new();
        let e = super::super::calistir(
            &mut dil,
            "x = \"a\"\nx: Sayı = 1\nx = \"kötü\"",
            false,
            &mut |_| {},
        )
        .unwrap_err()
        .to_string();
        assert!(e.contains("Satır 3: 'x' Sayı tipinde"), "{e}");
    }

    #[test]
    fn donus_tipli_islev_dondur_olmadan_bitemez() {
        assert_eq!(
            tek("islev f() -> Sayı { }"),
            "Satır 1: 'f' işlevi Sayı döndürmeli, ama 'dondur' olmadan bitebiliyor (yok döndürür)"
        );
        assert!(tek("\nislev f(a) -> Metin {\n    yazdir(a)\n}").starts_with("Satır 2: 'f'"));
        // Döngü gövdesinde hiç dondur yok: kesin düşer
        assert!(
            tek("islev f(l) -> Sayı {\n    her x icin l { yazdir(x) }\n}").contains("bitebiliyor")
        );
        // Çalışırken de aynı hata
        let mut dil = crate::dil::TurkDil::new();
        let e = super::super::calistir(&mut dil, "islev f() -> Sayı { }\nf()", false, &mut |_| {})
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("'f' işlevi Sayı döndürmeli, Yok döndürdü"),
            "{e}"
        );
    }

    #[test]
    fn tipsiz_kod_ve_belirsiz_tipler_hata_vermez() {
        let temiz = [
            // Farklı tipte atamalar: Herhangi
            "x = 1\nx = \"a\"\nyazdir(x - 1)",
            // Tipli tanımdan önceki tipsiz atama çalışırken serbest
            "x = \"a\"\nx: Sayı = 1",
            "x = \"a\"\nyazdir(uzunluk(x))\nx: Sayı = 1\nx = 2",
            "her i icin [\"a\"] { }\ni: Sayı = 1",
            "islev f(a) {\n    a: Metin = \"b\"\n    dondur a\n}\nf(1)",
            // Dönüşü döngü ya da dene içinden: kesin değil
            "islev f(l) -> Sayı {\n    her x icin l { dondur x }\n}",
            "islev f() -> Sayı {\n    dene { dondur 1 } yakala { }\n}",
            "islev f(a) -> Sayı {\n    eger a { dondur 1 }\n}",
            "islev f(a) -> Sayı {\n    eger a { dondur 1 } degilse { dondur 2 }\n}",
            "islev f() -> Yok { }\nislev g() { }\nislev h() -> Herhangi { }",
            // Metin + her şey birleştirme
            "yazdir(\"sonuç: \" + 1, 1 + \"a\", doğru + 1)",
            "yazdir([1] + [\"a\"], \"a\" < \"b\", doğru < 2)",
            // Parametre tipi yazılmamış
            "islev f(a) { dondur a * 2 }\nyazdir(f(\"x\"))",
            // Yerel ad dışarıdakini gölgeler
            "x: Metin = \"a\"\nislev f() {\n    x = 1\n    dondur x - 1\n}",
            "d: Sözlük[Metin, Sayı] = {\"a\": 1}\ny: Sayı = d[\"a\"] + 1",
            "l: Liste = [1, \"a\"]\nl = ekle(l, yok)",
            "k: Katman = Katman.Yogun(4)\nm: Model = Model(Katman.Giris(2), k)",
            "islev f() -> Yok { dondur }\nf()",
            "dene { x = 1 / 0 } yakala h { m: Metin = h.mesaj + \"\" }",
        ];
        for k in temiz {
            assert_eq!(bul(k), Vec::<String>::new(), "{k}");
        }
    }

    /// Statik denetimin reddettiği her argüman tipi çalışırken de hata vermeli
    /// (yanlış alarm olmasın diye imza tabloları yorumlayıcıya karşı sınanır).
    #[test]
    fn imzalar_calisma_zamaniyla_tutarli() {
        let ornekler: &[(&str, Tip)] = &[
            ("1", Tip::Sayi),
            ("\"x\"", Tip::Metin),
            ("doğru", Tip::Mantiksal),
            ("[1]", liste(Tip::Sayi)),
            ("{\"a\": 1}", Tip::Sozluk(Box::new(Tip::Sayi))),
            ("(1, 2)", Tip::Demet),
        ];
        // Her parametre için uygun bir değer
        let uygun = |b: Beklenen| match b {
            Sayisal => "1",
            Metin => "\"x.txt\"",
            Liste | Dizi | Topluluk => "[1]",
            Herhangi => "1",
        };
        let mut cagrilar: Vec<(String, Imza)> = super::super::YERLESIK_IMZALAR
            .iter()
            .filter(|(ad, ..)| *ad != "yazdir")
            .map(|(ad, ..)| {
                (
                    ad.to_string(),
                    yerlesik_imza(ad).expect("her yerleşiğin imzası var"),
                )
            })
            .collect();
        for m in modul::MODULLER {
            for i in modul::islevler(m) {
                if *m == "zaman" && i.ad == "bekle" || *m == "dosya" && i.ad != "var_mi" {
                    continue; // bekler / diske yazar
                }
                let imza = modul_imza(m, i.ad).expect("her modül işlevinin imzası var");
                cagrilar.push((format!("{m}.{}", i.ad), imza));
            }
        }
        for (ad, imza) in &cagrilar {
            let n = imza.parametreler.len().max(1);
            for konum in 0..n {
                let Some(beklenen) = imza.parametre(konum) else {
                    continue;
                };
                for (ornek, tip) in ornekler {
                    if beklenen.kabul(tip) {
                        continue;
                    }
                    let args: Vec<&str> = (0..n)
                        .map(|i| {
                            if i == konum {
                                ornek
                            } else {
                                uygun(imza.parametre(i).unwrap())
                            }
                        })
                        .collect();
                    let modul = ad.split_once('.').map(|(m, _)| format!("kullan {m}\n"));
                    let kaynak =
                        format!("{}x = {ad}({})", modul.unwrap_or_default(), args.join(", "));
                    let mut dil = crate::dil::TurkDil::new();
                    let sonuc = super::super::calistir(&mut dil, &kaynak, true, &mut |_| {});
                    assert!(
                        sonuc.is_err(),
                        "statik denetim reddediyor ama çalışıyor: {kaynak}"
                    );
                    assert!(!bul(&kaynak).is_empty(), "{kaynak}");
                }
            }
        }
    }
}
