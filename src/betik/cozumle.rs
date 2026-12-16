//! Anlamsal denetim: `turk denetle` betiği çalıştırmadan önce adları ve
//! çağrıları denetler.
//!
//! Bulunanlar:
//! - tanımsız değişken ve bilinmeyen işlev (yakın bir ad varsa öneriyle),
//! - kullanıcı işlevlerinde, yerleşik işlevlerde, modül işlevlerinde, model
//!   yöntemlerinde ve model komutlarında yanlış argüman sayısı,
//! - model komutlarında (`egit`, `derle`, `veri_yukle`, …), model yöntemlerinde
//!   ve `Katman.*` kurucularında bilinmeyen anahtar argüman,
//! - bilinmeyen modül, modül üyesi, katman ve model yöntemi,
//! - `kullan "x.turk"` ile alınan dosyalardaki aynı hatalar ve bulunamayan ya da
//!   döngüsel içe aktarılan dosyalar.
//!
//! Denetim akıştan bağımsızdır: bir dosyanın (ve aldığı dosyaların) üst
//! düzeyinde herhangi bir yerde atanan ad, o dosyaların her yerinde tanımlı
//! sayılır; bir işlevin içinde ayrıca parametreleri ve gövdesinde atanan adlar
//! tanımlıdır. Böylece çalışan bir betik hiçbir zaman hatalı bulunmaz; yalnızca
//! hiçbir yolda tanımlanmayan adlar bildirilir.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::rc::Rc;

use super::{
    ayristir, katla, modul, nesne, oneri, Deyim, Ifade, Islev, Kullanim, YapiTanimi, DSL_KOMUTLARI,
    YERLESIK_IMZALAR, YERLESIK_ISLEVLER,
};
use crate::dil::{komut_en_az, komut_imzasi};
use crate::error::{Result, TurkError};

/// Bir dosyada bildirilen en çok anlamsal hata.
const AZAMI_BULGU: usize = 20;

/// Denetlenecek bir dosya: ağacı ve mesajlarda gösterilecek yolu
/// (ana dosya için `None`).
struct Dosya {
    gosterim: Option<String>,
    deyimler: Vec<Deyim>,
}

struct Denetci {
    /// Katlanmış ad → (yazıldığı ad, parametre sayısı)
    islevler: HashMap<String, (String, usize)>,
    /// Katlanmış ad → `yapı` tanımı
    yapilar: HashMap<String, Rc<YapiTanimi>>,
    /// Bütün dosyaların üst düzeyinde tanımlanan adlar
    globaller: HashSet<String>,
    /// `kullan matematik` ile tanımlanan adlar
    moduller: HashMap<String, &'static str>,
    /// Her ataması `Model(...)` olan üst düzey adlar
    modeller: HashSet<String>,
    bulgular: Vec<String>,
}

/// `kaynak`ı (ve `kullan` ile aldığı dosyaları) çalıştırmadan denetler.
/// `yol`: kaynağın dosyası; `kullan "x.turk"` yolları onun dizinine göredir.
pub fn anlamsal_denetle(kaynak: &str, yol: Option<&Path>) -> Result<()> {
    let bulgular = bulgular(kaynak, yol)?;
    if bulgular.is_empty() {
        return Ok(());
    }
    let mut mesaj = match bulgular.len() {
        1 => String::new(),
        n => format!("{n} hata bulundu\n"),
    };
    mesaj.push_str(&bulgular.join("\n"));
    Err(TurkError::SemanticError(mesaj))
}

/// Bulunan hatalar (`Satır N: ...`, içe aktarılan dosyada `[yol] Satır N: ...`).
/// Sözdizimi hatası varsa o döner.
pub(super) fn bulgular(kaynak: &str, yol: Option<&Path>) -> Result<Vec<String>> {
    let deyimler = ayristir(kaynak)?;
    let tam = yol.map(|y| std::fs::canonicalize(y).unwrap_or_else(|_| y.to_path_buf()));
    let mut dosyalar = vec![Dosya {
        gosterim: None,
        deyimler,
    }];
    let mut bulgular = Vec::new();
    let mut yuklenen: HashSet<PathBuf> = tam.iter().cloned().collect();
    dosyalari_topla(
        0,
        tam.as_deref().and_then(Path::parent),
        &mut tam.iter().cloned().collect(),
        &mut yuklenen,
        &mut dosyalar,
        &mut bulgular,
    );

    let mut d = Denetci {
        islevler: HashMap::new(),
        yapilar: HashMap::new(),
        globaller: HashSet::new(),
        moduller: HashMap::new(),
        modeller: HashSet::new(),
        bulgular: Vec::new(),
    };
    let mut model_atamalari: HashMap<String, bool> = HashMap::new();
    for dosya in &dosyalar {
        d.ust_duzey_topla(&dosya.deyimler, &mut model_atamalari);
    }
    d.modeller = model_atamalari
        .into_iter()
        .filter(|(ad, hep_model)| *hep_model && !d.moduller.contains_key(ad))
        .map(|(ad, _)| ad)
        .collect();

    for dosya in &dosyalar {
        let once = d.bulgular.len();
        d.blok(&dosya.deyimler, None);
        if let Some(g) = &dosya.gosterim {
            for b in &mut d.bulgular[once..] {
                *b = format!("[{g}] {b}");
            }
        }
    }
    bulgular.extend(d.bulgular);

    // Tip denetimi (0.7.3)
    let mut t = super::tipdenetim::TipDenetci::yeni(dosyalar.iter().map(|d| d.deyimler.as_slice()));
    for dosya in &dosyalar {
        let once = t.bulgular.len();
        t.denetle(&dosya.deyimler);
        if let Some(g) = &dosya.gosterim {
            for b in &mut t.bulgular[once..] {
                *b = format!("[{g}] {b}");
            }
        }
    }
    bulgular.extend(t.bulgular);
    bulgular.truncate(AZAMI_BULGU);
    Ok(bulgular)
}

/// `kullan "x.turk"` ile alınan dosyaları (iç içe) ayrıştırıp `dosyalar`a ekler.
fn dosyalari_topla(
    i: usize,
    dizin: Option<&Path>,
    yigin: &mut Vec<PathBuf>,
    yuklenen: &mut HashSet<PathBuf>,
    dosyalar: &mut Vec<Dosya>,
    bulgular: &mut Vec<String>,
) {
    let mut kullanimlar = Vec::new();
    deyimleri_gez(&dosyalar[i].deyimler, &mut |d| {
        if let Deyim::Kullan {
            hedef: Kullanim::Dosya(yol),
            satir,
        } = d
        {
            kullanimlar.push((yol.clone(), *satir));
        }
    });
    let onek = dosyalar[i]
        .gosterim
        .as_ref()
        .map(|g| format!("[{g}] "))
        .unwrap_or_default();
    for (yol, satir) in kullanimlar {
        let Some(tam) = super::kullan_yolu(dizin, &yol) else {
            bulgular.push(format!("{onek}Satır {satir}: kullan: '{yol}' bulunamadı"));
            continue;
        };
        if let Some(k) = yigin.iter().position(|y| *y == tam) {
            let zincir: Vec<String> = yigin[k..]
                .iter()
                .chain(std::iter::once(&tam))
                .map(|y| super::dosya_adi(y))
                .collect();
            bulgular.push(format!(
                "{onek}Satır {satir}: Döngüsel içe aktarma: {}",
                zincir.join(" → ")
            ));
            continue;
        }
        if !yuklenen.insert(tam.clone()) {
            continue;
        }
        let gosterim = super::yol_gosterimi(&tam);
        let deyimler = match std::fs::read_to_string(&tam)
            .map_err(|e| TurkError::IOError(e.to_string()))
            .and_then(|k| ayristir(&k))
        {
            Ok(d) => d,
            Err(e) => {
                bulgular.extend(
                    super::satirlara_onekle(&hata_metni(&e), &gosterim)
                        .lines()
                        .map(str::to_string),
                );
                continue;
            }
        };
        dosyalar.push(Dosya {
            gosterim: Some(gosterim),
            deyimler,
        });
        let yeni = dosyalar.len() - 1;
        yigin.push(tam.clone());
        dosyalari_topla(yeni, tam.parent(), yigin, yuklenen, dosyalar, bulgular);
        yigin.pop();
    }
}

/// Hata türü öneki olmadan mesaj (`Satır 2, sütun 8: ...`).
fn hata_metni(e: &TurkError) -> String {
    let m = e.to_string();
    match m.split_once(": ") {
        Some((_, sonra)) => sonra.to_string(),
        None => m,
    }
}

/// Her deyimi (iç bloklar ve işlev gövdeleri dahil) gezer.
fn deyimleri_gez(deyimler: &[Deyim], f: &mut dyn FnMut(&Deyim)) {
    for d in deyimler {
        f(d);
        match d {
            Deyim::Eger { dallar, degilse } => {
                for (_, govde) in dallar {
                    deyimleri_gez(govde, f);
                }
                if let Some(g) = degilse {
                    deyimleri_gez(g, f);
                }
            }
            Deyim::Her { govde, .. } | Deyim::Tekrarla { govde, .. } => deyimleri_gez(govde, f),
            Deyim::Islev(islev) => deyimleri_gez(&islev.govde, f),
            Deyim::Yapi(y) => {
                for islev in &y.yontemler {
                    deyimleri_gez(&islev.govde, f);
                }
            }
            Deyim::Dene { govde, yakala, .. } => {
                deyimleri_gez(govde, f);
                deyimleri_gez(yakala, f);
            }
            _ => {}
        }
    }
}

/// Bir bloğun (iç bloklar dahil, işlev gövdeleri hariç) tanımladığı adlar.
fn tanimlanan_adlar(deyimler: &[Deyim], adlar: &mut HashSet<String>) {
    for d in deyimler {
        match d {
            Deyim::Atama { ad, .. } => {
                adlar.insert(ad.clone());
            }
            Deyim::Her {
                degisken, govde, ..
            } => {
                adlar.insert(degisken.clone());
                tanimlanan_adlar(govde, adlar);
            }
            Deyim::Kullan {
                hedef: Kullanim::Modul(ad),
                ..
            } => {
                adlar.insert(ad.clone());
            }
            Deyim::Eger { dallar, degilse } => {
                for (_, govde) in dallar {
                    tanimlanan_adlar(govde, adlar);
                }
                if let Some(g) = degilse {
                    tanimlanan_adlar(g, adlar);
                }
            }
            Deyim::Tekrarla { govde, .. } => tanimlanan_adlar(govde, adlar),
            Deyim::Dene {
                govde,
                degisken,
                yakala,
                ..
            } => {
                tanimlanan_adlar(govde, adlar);
                if let Some(a) = degisken {
                    adlar.insert(a.clone());
                }
                tanimlanan_adlar(yakala, adlar);
            }
            _ => {}
        }
    }
}

fn model_cagrisi_mi(i: &Ifade) -> bool {
    matches!(i, Ifade::Cagri { ad, .. } if katla(ad) == "model")
}

impl Denetci {
    fn ust_duzey_topla(&mut self, deyimler: &[Deyim], model_atamalari: &mut HashMap<String, bool>) {
        tanimlanan_adlar(deyimler, &mut self.globaller);
        deyimleri_gez(deyimler, &mut |d| match d {
            Deyim::Islev(islev) => {
                self.islevler.insert(
                    katla(&islev.ad),
                    (islev.ad.clone(), islev.parametreler.len()),
                );
            }
            Deyim::Yapi(y) => {
                self.yapilar.insert(katla(&y.ad), Rc::clone(y));
            }
            _ => {}
        });
        self.ust_duzey_gez(deyimler, model_atamalari);
    }

    /// Üst düzey (işlev dışı) atamalar: modül adları ve model değişkenleri.
    fn ust_duzey_gez(&mut self, deyimler: &[Deyim], model_atamalari: &mut HashMap<String, bool>) {
        for d in deyimler {
            match d {
                Deyim::Atama { ad, ifade, .. } => {
                    let hep = model_atamalari.entry(ad.clone()).or_insert(true);
                    *hep &= model_cagrisi_mi(ifade);
                }
                Deyim::Her {
                    degisken, govde, ..
                } => {
                    model_atamalari.insert(degisken.clone(), false);
                    self.ust_duzey_gez(govde, model_atamalari);
                }
                Deyim::Kullan {
                    hedef: Kullanim::Modul(ad),
                    ..
                } => {
                    if let Some(m) = modul::bul(&katla(ad)) {
                        self.moduller.insert(ad.clone(), m);
                    }
                }
                Deyim::Eger { dallar, degilse } => {
                    for (_, g) in dallar {
                        self.ust_duzey_gez(g, model_atamalari);
                    }
                    if let Some(g) = degilse {
                        self.ust_duzey_gez(g, model_atamalari);
                    }
                }
                Deyim::Tekrarla { govde, .. } => self.ust_duzey_gez(govde, model_atamalari),
                Deyim::Dene {
                    govde,
                    degisken,
                    yakala,
                    ..
                } => {
                    if let Some(a) = degisken {
                        model_atamalari.insert(a.clone(), false);
                    }
                    self.ust_duzey_gez(govde, model_atamalari);
                    self.ust_duzey_gez(yakala, model_atamalari);
                }
                _ => {}
            }
        }
    }

    fn bildir(&mut self, satir: usize, mesaj: impl std::fmt::Display) {
        self.bulgular.push(format!("Satır {satir}: {mesaj}"));
    }

    fn tanimli(&self, ad: &str, yerel: Option<&HashSet<String>>) -> bool {
        yerel.is_some_and(|y| y.contains(ad)) || self.globaller.contains(ad)
    }

    /// Yerel olarak gölgelenmemiş bir modül adı mı?
    fn modul(&self, ifade: &Ifade, yerel: Option<&HashSet<String>>) -> Option<&'static str> {
        match ifade {
            Ifade::Degisken(ad) if !yerel.is_some_and(|y| y.contains(ad)) => {
                self.moduller.get(ad).copied()
            }
            _ => None,
        }
    }

    fn model_mi(&self, ifade: &Ifade, yerel: Option<&HashSet<String>>) -> bool {
        matches!(ifade, Ifade::Degisken(ad)
            if self.modeller.contains(ad) && !yerel.is_some_and(|y| y.contains(ad)))
    }

    /// `Katman` tanımsız bir ad olarak (ad alanı) mı kullanılıyor?
    fn katman_ad_alani_mi(&self, ifade: &Ifade, yerel: Option<&HashSet<String>>) -> bool {
        matches!(ifade, Ifade::Degisken(ad) if katla(ad) == "katman" && !self.tanimli(ad, yerel))
    }

    fn blok(&mut self, deyimler: &[Deyim], yerel: Option<&HashSet<String>>) {
        for d in deyimler {
            self.deyim(d, yerel);
        }
    }

    fn deyim(&mut self, d: &Deyim, yerel: Option<&HashSet<String>>) {
        match d {
            Deyim::Atama { ifade, satir, .. } => self.ifade(ifade, *satir, yerel),
            Deyim::Ifade { ifade, satir, .. } => self.ifade(ifade, *satir, yerel),
            Deyim::HamDsl { .. } | Deyim::Kir { .. } | Deyim::Devam { .. } => {}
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
                kaynak,
                govde,
                satir,
                ..
            } => {
                self.ifade(kaynak, *satir, yerel);
                self.blok(govde, yerel);
            }
            Deyim::Tekrarla { sayi, govde, satir } => {
                self.ifade(sayi, *satir, yerel);
                self.blok(govde, yerel);
            }
            Deyim::Islev(islev) => self.islev(islev, false),
            Deyim::Yapi(y) => {
                if let Some((a, _)) = self.islevler.get(&katla(&y.ad)) {
                    let a = a.clone();
                    self.bildir(
                        y.satir,
                        format!("'{}' hem yapı hem işlev olarak tanımlı ('{a}')", y.ad),
                    );
                }
                let bos = HashSet::new();
                for alan in &y.alanlar {
                    if let Some(v) = &alan.varsayilan {
                        self.ifade(v, y.satir, Some(&bos));
                    }
                }
                for islev in &y.yontemler {
                    self.islev(islev, true);
                }
            }
            Deyim::AlanAtama {
                nesne,
                ifade,
                satir,
                ..
            } => {
                self.ifade(nesne, *satir, yerel);
                self.ifade(ifade, *satir, yerel);
            }
            Deyim::Dondur { ifade, satir } => {
                if let Some(i) = ifade {
                    self.ifade(i, *satir, yerel);
                }
            }
            Deyim::Dene { govde, yakala, .. } => {
                self.blok(govde, yerel);
                self.blok(yakala, yerel);
            }
            Deyim::Kullan { hedef, satir } => {
                if yerel.is_some() {
                    self.bildir(
                        *satir,
                        "'kullan' işlev içinde kullanılamaz; dosyanın başına yazın",
                    );
                } else if let Kullanim::Modul(ad) = hedef {
                    if modul::bul(&katla(ad)).is_none() {
                        let mut m = format!("Bilinmeyen modül '{ad}'");
                        match oneri(ad, modul::MODULLER.iter().copied()) {
                            Some(o) => m.push_str(&format!(" — '{o}' mi demek istediniz?")),
                            None => m.push_str(&format!(
                                " (modüller: {}; bir dosya için: kullan \"{ad}.turk\")",
                                modul::MODULLER.join(", ")
                            )),
                        }
                        self.bildir(*satir, m);
                    }
                }
            }
        }
    }

    /// `yontem`: bir yapının yöntemi (`bu` tanımlı).
    fn islev(&mut self, islev: &Islev, yontem: bool) {
        let mut yerel: HashSet<String> = islev.parametreler.iter().cloned().collect();
        if yontem {
            yerel.insert("bu".into());
        }
        tanimlanan_adlar(&islev.govde, &mut yerel);
        self.blok(&islev.govde, Some(&yerel));
    }

    fn tanimsiz(&mut self, ad: &str, satir: usize, yerel: Option<&HashSet<String>>) {
        let mut mesaj = format!("Tanımsız değişken '{ad}'");
        if let Some(m) = modul::bul(&katla(ad)) {
            mesaj.push_str(&format!(" — modül için önce 'kullan {m}' yazın"));
        } else {
            let adaylar: Vec<&str> = self
                .globaller
                .iter()
                .chain(yerel.into_iter().flatten())
                .map(String::as_str)
                .chain(self.islevler.values().map(|(a, _)| a.as_str()))
                .chain(YERLESIK_ISLEVLER.iter().copied())
                .collect();
            if let Some(o) = oneri(ad, adaylar.into_iter()) {
                mesaj.push_str(&format!(" — '{o}' mi demek istediniz?"));
            }
        }
        self.bildir(satir, mesaj);
    }

    fn ifadeler<'a>(
        &mut self,
        ifadeler: impl IntoIterator<Item = &'a Ifade>,
        satir: usize,
        yerel: Option<&HashSet<String>>,
    ) {
        for i in ifadeler {
            self.ifade(i, satir, yerel);
        }
    }

    fn ifade(&mut self, ifade: &Ifade, satir: usize, yerel: Option<&HashSet<String>>) {
        match ifade {
            Ifade::Sabit(_) => {}
            Ifade::Degisken(ad) => {
                if !self.tanimli(ad, yerel) {
                    self.tanimsiz(ad, satir, yerel);
                }
            }
            Ifade::Liste(l) | Ifade::Demet(l) => self.ifadeler(l, satir, yerel),
            Ifade::Sozluk(c) => {
                for (a, d) in c {
                    self.ifade(a, satir, yerel);
                    self.ifade(d, satir, yerel);
                }
            }
            Ifade::Degil(i) | Ifade::Eksi(i) => self.ifade(i, satir, yerel),
            Ifade::Ikili(_, a, b) | Ifade::Indeks(a, b) => {
                self.ifade(a, satir, yerel);
                self.ifade(b, satir, yerel);
            }
            Ifade::Uye(n, ad) => {
                if self.katman_ad_alani_mi(n, yerel) {
                    self.bildir(
                        satir,
                        format!("Katman.{ad} bir katman kurucusu; Katman.{ad}(...) yazın"),
                    );
                } else if let Some(m) = self.modul(n, yerel) {
                    if let Err(e) = modul::sabit(m, ad, satir) {
                        self.bulgular.push(hata_metni(&e));
                    }
                } else {
                    self.ifade(n, satir, yerel);
                }
            }
            Ifade::Yontem {
                nesne,
                ad,
                argumanlar,
                adlandirilmis,
            } => self.yontem(nesne, ad, argumanlar, adlandirilmis, satir, yerel),
            Ifade::Dsl { ad, argumanlar, .. } => {
                // İfadeye uymayan eski biçimler (`veri_yukle(veri/x.csv)`) denetlenmez
                let Some(a) = argumanlar else { return };
                let (konumsal, adlandirilmis) = a.as_ref();
                self.anahtarlar(ad, adlandirilmis, satir);
                if let Some((_, azami)) = komut_imzasi(ad) {
                    self.konumsal_sayisi(ad, konumsal.len(), azami, satir);
                }
                let en_az = komut_en_az(ad);
                if konumsal.len() < en_az {
                    self.bildir(
                        satir,
                        format!(
                            "{ad}: en az {en_az} konumsal argüman bekliyor, {} verildi",
                            konumsal.len()
                        ),
                    );
                }
                self.arg_ifadeleri(konumsal, adlandirilmis, satir, yerel);
            }
            Ifade::Cagri {
                ad,
                argumanlar,
                adlandirilmis,
            } => self.cagri(ad, argumanlar, adlandirilmis, satir, yerel),
        }
    }

    fn anahtarlar(&mut self, komut: &str, adlandirilmis: &[(String, Ifade)], satir: usize) {
        let Some((izinli, _)) = komut_imzasi(komut) else {
            return;
        };
        self.bilinmeyen_anahtar(komut, izinli, adlandirilmis, satir);
    }

    fn bilinmeyen_anahtar(
        &mut self,
        komut: &str,
        izinli: &[&str],
        adlandirilmis: &[(String, Ifade)],
        satir: usize,
    ) {
        for (anahtar, _) in adlandirilmis {
            let katli = katla(anahtar);
            if izinli.contains(&katli.as_str()) {
                continue;
            }
            let mut m = format!("{komut}: bilinmeyen anahtar argüman '{anahtar}'");
            if izinli.is_empty() {
                m.push_str(" (adlandırılmış argüman almaz)");
            } else if let Some(o) = oneri(anahtar, izinli.iter().copied()) {
                m.push_str(&format!(" — '{o}' mi demek istediniz?"));
            } else {
                m.push_str(&format!(" (geçerli adlar: {})", izinli.join(", ")));
            }
            self.bildir(satir, m);
        }
    }

    fn konumsal_sayisi(&mut self, komut: &str, verilen: usize, azami: usize, satir: usize) {
        if verilen > azami {
            let m = if azami == 0 {
                format!("{komut}() argüman almaz, {verilen} verildi")
            } else {
                format!("{komut}: en fazla {azami} konumsal argüman alır, {verilen} verildi")
            };
            self.bildir(satir, m);
        }
    }

    fn adlandirilmis_yok(&mut self, ne: &str, adlandirilmis: &[(String, Ifade)], satir: usize) {
        if let Some((a, _)) = adlandirilmis.first() {
            self.bildir(satir, format!("{ne} adlandırılmış argüman almaz ('{a}')"));
        }
    }

    /// Model komutu ve kurucu argümanları: çıplak adlar (`relu`, `mse`) ve
    /// tanınmayan çağrılar (`adam(0.01)`) model komutuna olduğu gibi gider.
    fn arg_ifadeleri(
        &mut self,
        konumsal: &[Ifade],
        adlandirilmis: &[(String, Ifade)],
        satir: usize,
        yerel: Option<&HashSet<String>>,
    ) {
        for i in konumsal.iter().chain(adlandirilmis.iter().map(|(_, i)| i)) {
            self.arg_ifadesi(i, satir, yerel);
        }
    }

    fn arg_ifadesi(&mut self, ifade: &Ifade, satir: usize, yerel: Option<&HashSet<String>>) {
        match ifade {
            Ifade::Degisken(_) => {}
            Ifade::Liste(l) => {
                for i in l {
                    self.arg_ifadesi(i, satir, yerel);
                }
            }
            Ifade::Cagri {
                ad,
                argumanlar,
                adlandirilmis,
            } if !self.islevler.contains_key(&katla(ad))
                && !self.yapilar.contains_key(&katla(ad))
                && !YERLESIK_ISLEVLER.contains(&katla(ad).as_str()) =>
            {
                self.arg_ifadeleri(argumanlar, adlandirilmis, satir, yerel);
            }
            diger => self.ifade(diger, satir, yerel),
        }
    }

    fn cagri(
        &mut self,
        ad: &str,
        argumanlar: &[Ifade],
        adlandirilmis: &[(String, Ifade)],
        satir: usize,
        yerel: Option<&HashSet<String>>,
    ) {
        let katli = katla(ad);
        if let Some(y) = self.yapilar.get(&katli).cloned() {
            self.yapi_kurucu(&y, argumanlar, adlandirilmis, satir);
            self.ifadeler(argumanlar, satir, yerel);
            self.ifadeler(adlandirilmis.iter().map(|(_, i)| i), satir, yerel);
            return;
        }
        if let Some((yazilis, n)) = self.islevler.get(&katli).cloned() {
            if n != argumanlar.len() {
                self.bildir(
                    satir,
                    format!(
                        "'{yazilis}' {n} argüman bekliyor, {} verildi",
                        argumanlar.len()
                    ),
                );
            }
            self.adlandirilmis_yok(&format!("'{ad}'"), adlandirilmis, satir);
            self.ifadeler(argumanlar, satir, yerel);
            return;
        }
        if katli == "model" {
            self.adlandirilmis_yok("Model(...)", adlandirilmis, satir);
            self.ifadeler(argumanlar, satir, yerel);
            return;
        }
        if nesne::OPTIMIZERLER.contains(&katli.as_str()) {
            self.arg_ifadeleri(argumanlar, adlandirilmis, satir, yerel);
            return;
        }
        if let Some((_, en_az, en_cok)) = YERLESIK_IMZALAR.iter().find(|(a, ..)| *a == katli) {
            let n = argumanlar.len();
            if n < *en_az || en_cok.is_some_and(|e| n > e) {
                let beklenen = match en_cok {
                    Some(e) if e == en_az => format!("{e}"),
                    Some(e) => format!("{en_az}-{e}"),
                    None => format!("en az {en_az}"),
                };
                self.bildir(
                    satir,
                    format!("'{katli}' {beklenen} argüman bekliyor, {n} verildi"),
                );
            }
            self.adlandirilmis_yok(&format!("'{ad}'"), adlandirilmis, satir);
            self.ifadeler(argumanlar, satir, yerel);
            return;
        }
        let adaylar: Vec<&str> = self
            .islevler
            .values()
            .map(|(a, _)| a.as_str())
            .chain(YERLESIK_ISLEVLER.iter().copied())
            .chain(DSL_KOMUTLARI.iter().copied())
            .collect();
        let mut mesaj = format!("Bilinmeyen işlev '{ad}'");
        if let Some(o) = oneri(ad, adaylar.into_iter()) {
            mesaj.push_str(&format!(" — '{o}' mi demek istediniz?"));
        }
        self.bildir(satir, mesaj);
        self.ifadeler(argumanlar, satir, yerel);
        self.ifadeler(adlandirilmis.iter().map(|(_, i)| i), satir, yerel);
    }

    /// `Nokta(3, y=4)`: alan sayısı, bilinmeyen ya da iki kez verilen alan,
    /// verilmeyen zorunlu alan.
    fn yapi_kurucu(
        &mut self,
        y: &YapiTanimi,
        argumanlar: &[Ifade],
        adlandirilmis: &[(String, Ifade)],
        satir: usize,
    ) {
        let n = y.alanlar.len();
        if argumanlar.len() > n {
            self.bildir(
                satir,
                format!(
                    "'{}' en çok {n} alan alır, {} verildi",
                    y.ad,
                    argumanlar.len()
                ),
            );
        }
        let mut verilen = vec![false; n];
        for v in verilen.iter_mut().take(argumanlar.len()) {
            *v = true;
        }
        for (k, _) in adlandirilmis {
            match y.alan_sirasi(k) {
                Some(i) if verilen[i] => self.bildir(
                    satir,
                    format!(
                        "'{}' yapısının '{}' alanı iki kez verildi",
                        y.ad, y.alanlar[i].ad
                    ),
                ),
                Some(i) => verilen[i] = true,
                None => self.bildir(satir, super::bilinmeyen_uye_metni(y, k)),
            }
        }
        for (alan, v) in y.alanlar.iter().zip(verilen) {
            if !v && alan.varsayilan.is_none() {
                self.bildir(
                    satir,
                    format!("'{}' yapısının '{}' alanı verilmedi", y.ad, alan.ad),
                );
            }
        }
    }

    fn yontem(
        &mut self,
        nesne: &Ifade,
        ad: &str,
        argumanlar: &[Ifade],
        adlandirilmis: &[(String, Ifade)],
        satir: usize,
        yerel: Option<&HashSet<String>>,
    ) {
        let katli = katla(ad);
        if self.katman_ad_alani_mi(nesne, yerel) {
            if !nesne::katman_var_mi(&katli) {
                let mut m = format!("Bilinmeyen katman 'Katman.{ad}'");
                if let Some(o) = oneri(&katli, nesne::KATMAN_ADLARI.iter().copied()) {
                    m.push_str(&format!(" — '{o}' mi demek istediniz?"));
                }
                self.bildir(satir, m);
            } else if let Some((izinli, _)) = nesne::katman_imzasi(&katli) {
                // Konumsal sayı denetlenmez: `katman_ekle(Katman.Yogun(2, 8, "relu"))`
                // eski biçimde giriş boyutunu da alır
                self.bilinmeyen_anahtar(&format!("Katman.{ad}"), izinli, adlandirilmis, satir);
            }
            self.arg_ifadeleri(argumanlar, adlandirilmis, satir, yerel);
            return;
        }
        if let Some(m) = self.modul(nesne, yerel) {
            match modul::islevler(m).iter().find(|i| i.ad == katli) {
                Some(i) => {
                    if let Some(h) = modul::arguman_sayisi_hatasi(m, i, argumanlar.len()) {
                        self.bildir(satir, h);
                    }
                }
                None => {
                    // Sabit ya da bilinmeyen üye: hata metni modülden gelir
                    if let Err(e) = modul::cagir(m, ad, Vec::new(), satir, true) {
                        self.bulgular.push(hata_metni(&e));
                    }
                }
            }
            self.adlandirilmis_yok(&format!("'{m}.{ad}'"), adlandirilmis, satir);
            self.ifadeler(argumanlar, satir, yerel);
            return;
        }
        if self.model_mi(nesne, yerel) {
            self.model_yontemi(ad, &katli, argumanlar, adlandirilmis, satir);
            self.ifadeler(argumanlar, satir, yerel);
            self.ifadeler(adlandirilmis.iter().map(|(_, i)| i), satir, yerel);
            return;
        }
        self.ifade(nesne, satir, yerel);
        self.ifadeler(argumanlar, satir, yerel);
        self.ifadeler(adlandirilmis.iter().map(|(_, i)| i), satir, yerel);
    }

    fn model_yontemi(
        &mut self,
        ad: &str,
        katli: &str,
        argumanlar: &[Ifade],
        adlandirilmis: &[(String, Ifade)],
        satir: usize,
    ) {
        let gosterim = format!("model.{ad}");
        let n = argumanlar.len();
        match katli {
            "derle" => {
                self.bilinmeyen_anahtar(
                    &gosterim,
                    crate::dil::DERLE_ANAHTARLARI,
                    adlandirilmis,
                    satir,
                );
                self.konumsal_sayisi(&gosterim, n, 1, satir);
            }
            "egit" => {
                self.bilinmeyen_anahtar(
                    &gosterim,
                    crate::dil::EGIT_ANAHTARLARI,
                    adlandirilmis,
                    satir,
                );
                if n != 1 {
                    self.bildir(
                        satir,
                        format!("{gosterim}(veri, ...) 1 konumsal argüman bekliyor, {n} verildi"),
                    );
                }
            }
            "dogruluk" | "degerlendir" | "tahmin" | "kaydet" | "ozet" => {
                let beklenen = usize::from(katli != "ozet");
                if n != beklenen {
                    self.bildir(
                        satir,
                        format!("{gosterim} {beklenen} argüman bekliyor, {n} verildi"),
                    );
                }
                self.adlandirilmis_yok(&gosterim, adlandirilmis, satir);
            }
            _ => {
                let mut m = format!("model değerinin '{ad}' yöntemi yok");
                if let Some(o) = oneri(katli, nesne::MODEL_YONTEMLERI.iter().copied()) {
                    m.push_str(&format!(" — '{o}' mi demek istediniz?"));
                }
                self.bildir(satir, m);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bul(kaynak: &str) -> Vec<String> {
        bulgular(kaynak, None).unwrap()
    }

    fn tek(kaynak: &str) -> String {
        let b = bul(kaynak);
        assert_eq!(b.len(), 1, "{b:?}");
        b.into_iter().next().unwrap()
    }

    #[test]
    fn tanimsiz_ad_calistirmadan_bulunur() {
        // Hiç çalışmayan dalda bile
        assert_eq!(
            tek("oran = 0.1\neger yanlış {\n    yazdir(orn)\n}"),
            "Satır 3: Tanımsız değişken 'orn' — 'oran' mi demek istediniz?"
        );
        assert_eq!(
            tek("x = 1\nyazdr(x)"),
            "Satır 2: Bilinmeyen işlev 'yazdr' — 'yazdir' mi demek istediniz?"
        );
        assert!(tek("yazdir(matematik.pi)").contains("önce 'kullan matematik' yazın"));
        // İşlevin yerel adı dışarıda tanımlı değil
        assert_eq!(
            tek("islev f(a) {\n    b = a\n    dondur b\n}\nyazdir(f(1), b)"),
            "Satır 5: Tanımsız değişken 'b' — 'f' mi demek istediniz?"
        );
        // Birden çok hata birlikte
        assert_eq!(bul("yazdir(a)\nyazdir(b)\nyazdir(c)").len(), 3);
    }

    #[test]
    fn tanimli_sayilanlar_hata_vermez() {
        let temiz = [
            // Sonra tanımlanan işlev, iç içe bloklarda tanımlanan adlar
            "yazdir(kare(2))\nislev kare(x) { dondur x * x }",
            "eger dogru { a = 1 } degilse { a = 2 }\nyazdir(a)",
            "her i icin [1] { son = i }\nyazdir(i, son)",
            "dene { x = 1 / 0 } yakala h { yazdir(h.mesaj) }",
            // İşlev, sonra tanımlanan global değişkeni okuyabilir
            "islev f() { dondur ORAN }\nORAN = 2\nyazdir(f())",
            // Model komutlarında çıplak adlar ve tanınmayan çağrılar
            "model_olustur()\nkatman_ekle(yogun(2, 4, relu))\nderle(adam(0.01), mse)",
            "m = Model(Katman.Giris(2), Katman.Yogun(1, aktivasyon=sigmoid))\n\
             m.derle(Adam(ogrenme_orani=0.1), kayip=\"mse\")",
            "kullan metin\nyazdir(metin(1), metin.ters(\"ab\"))",
            "Katman = 3\nyazdir(Katman)",
            "VERI_YUKLE: (veri.csv)",
            "egit(10, 4, sabir=3, min_delta=0.01, plan=\"kosinus\")",
        ];
        for k in temiz {
            assert_eq!(bul(k), Vec::<String>::new(), "{k}");
        }
    }

    #[test]
    fn yanlis_arguman_sayisi() {
        assert_eq!(
            tek("islev f(a, b) { dondur a }\nf(1)"),
            "Satır 2: 'f' 2 argüman bekliyor, 1 verildi"
        );
        assert_eq!(
            tek("yazdir(uzunluk([1], 2))"),
            "Satır 1: 'uzunluk' 1 argüman bekliyor, 2 verildi"
        );
        assert_eq!(
            tek("x = aralik()"),
            "Satır 1: 'aralik' 1-3 argüman bekliyor, 0 verildi"
        );
        assert_eq!(
            tek("kullan matematik\nx = matematik.log(8)"),
            "Satır 2: 'matematik.log' 2 argüman bekliyor, 1 verildi"
        );
        assert_eq!(
            tek("m = Model(Katman.Giris(2), Katman.Yogun(1))\nm.dogruluk()"),
            "Satır 2: model.dogruluk 1 argüman bekliyor, 0 verildi"
        );
        assert_eq!(
            tek("egit(10, 4, 1, 2)"),
            "Satır 1: egit: en fazla 3 konumsal argüman alır, 4 verildi"
        );
        // Çalışmayan dalda eksik argüman
        assert_eq!(
            tek("eger yanlış {\n    model_indir()\n}"),
            "Satır 2: model_indir: en az 1 konumsal argüman bekliyor, 0 verildi"
        );
        assert_eq!(bul("model_calistir(\"xor\")"), Vec::<String>::new());
        assert_eq!(
            tek("model_bilgisi(1)"),
            "Satır 1: model_bilgisi() argüman almaz, 1 verildi"
        );
    }

    #[test]
    fn bilinmeyen_anahtar_arguman() {
        assert_eq!(
            tek("egit(10, 4, sabr=3)"),
            "Satır 1: egit: bilinmeyen anahtar argüman 'sabr' — 'sabir' mi demek istediniz?"
        );
        assert!(tek("veri_yukle(\"x.csv\", renk=1)").starts_with(
            "Satır 1: veri_yukle: bilinmeyen anahtar argüman 'renk' (geçerli adlar: kaynak,"
        ));
        assert_eq!(
            tek("v = 1\nm = Model(Katman.Giris(2), Katman.Yogun(1))\nm.egit(v, epok=3)"),
            "Satır 3: model.egit: bilinmeyen anahtar argüman 'epok' — 'epoch' mi demek istediniz?"
        );
        assert_eq!(
            tek("k = Katman.Yogun(4, aktivsyon=\"relu\")"),
            "Satır 1: Katman.Yogun: bilinmeyen anahtar argüman 'aktivsyon' — 'aktivasyon' mi demek istediniz?"
        );
        assert_eq!(
            tek("k = Katman.Duzlestir(boyut=3)"),
            "Satır 1: Katman.Duzlestir: bilinmeyen anahtar argüman 'boyut' (adlandırılmış argüman almaz)"
        );
        assert_eq!(
            tek("islev f(a) { dondur a }\nf(1, a=1)"),
            "Satır 2: 'f' adlandırılmış argüman almaz ('a')"
        );
        assert_eq!(
            tek("kullan matematik\nmatematik.sin(1, x=1)"),
            "Satır 2: 'matematik.sin' adlandırılmış argüman almaz ('x')"
        );
    }

    #[test]
    fn bilinmeyen_modul_katman_ve_yontem() {
        assert!(tek("kullan matematk").contains("'matematik' mi demek istediniz?"));
        assert_eq!(
            tek("kullan matematik\nx = matematik.sinn(1)"),
            "Satır 2: 'matematik' modülünde 'sinn' yok — 'sin' mi demek istediniz?"
        );
        assert_eq!(
            tek("kullan matematik\nx = matematik.p"),
            "Satır 2: 'matematik' modülünde 'p' yok — 'pi' mi demek istediniz?"
        );
        assert_eq!(
            tek("k = Katman.Yogn(2)"),
            "Satır 1: Bilinmeyen katman 'Katman.Yogn' — 'yogun' mi demek istediniz?"
        );
        assert_eq!(
            tek("m = Model(Katman.Giris(2), Katman.Yogun(1))\nm.egt(m)"),
            "Satır 2: model değerinin 'egt' yöntemi yok — 'egit' mi demek istediniz?"
        );
        assert_eq!(
            tek("islev f() {\n    kullan matematik\n}"),
            "Satır 2: 'kullan' işlev içinde kullanılamaz; dosyanın başına yazın"
        );
    }

    #[test]
    fn yerlesik_imzalari_calisma_zamaniyla_ayni() {
        // Tablo ile yorumlayıcının argüman sayısı denetimi ayrışmasın
        for &(ad, en_az, en_cok) in YERLESIK_IMZALAR {
            assert!(YERLESIK_ISLEVLER.contains(&ad), "{ad}");
            for n in 0..5 {
                let args = vec!["1"; n].join(", ");
                let kaynak = format!("x = {ad}({args})");
                let mut dil = crate::dil::TurkDil::new();
                let calisma = super::super::calistir(&mut dil, &kaynak, true, &mut |_| {});
                let sayi_hatasi = calisma
                    .as_ref()
                    .err()
                    .is_some_and(|e| e.to_string().contains("argüman bekliyor"));
                let tablo_uygun = n >= en_az && en_cok.is_none_or(|e| n <= e);
                assert_eq!(
                    sayi_hatasi,
                    !tablo_uygun && ad != "min" && ad != "maks" && ad != "ortalama",
                    "{kaynak}: {calisma:?}"
                );
                let sayi_bulgusu = bul(&kaynak).iter().any(|b| b.contains("argüman bekliyor"));
                assert_eq!(sayi_bulgusu, !tablo_uygun, "{kaynak}");
            }
        }
        for ad in YERLESIK_ISLEVLER {
            assert!(YERLESIK_IMZALAR.iter().any(|(a, ..)| a == ad), "{ad}");
        }
    }
}
