//! Eğitim Stüdyosu'nun çizimden bağımsız parçaları: betik denetimi ve hata
//! konumları, sözdizimi renklendirmesi, CSV önizleme, tahmin girdisi ve
//! eğitim geçmişi.
//!
//! Çizim `ekranlar.rs`'te, çalıştırma `main.rs`'tedir; buradaki her şey birim
//! testleriyle denetlenir.

use crate::otomasyon::guvenlik::{arama_katla, atomik_yaz};
use serde::{Deserialize, Serialize};
use std::io::{BufRead, BufReader, Read};
use std::ops::Range;
use std::path::{Path, PathBuf};

/// Yeni betik açıldığında editöre konan şablon.
pub const YENI_BETIK: &str = "\
# Yeni TÜRK betiği
# Satır başındaki # ve // yorumdur. ▶ Çalıştır ile eğitim başlar.

tohum(42)  # her çalıştırmada aynı sonuç
veri_yukle(\"xor\")

model_olustur()
katman_ekle(yogun(2, 8, \"tanh\"))
katman_ekle(yogun(8, 1, \"sigmoid\"))
derle(adam(0.05), ikili_capraz_entropi())

egit(200, 4)
tahmin([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
";

/// Stüdyoya gömülü örnek betik.
#[derive(Debug, Clone, Copy)]
pub struct OrnekBetik {
    pub baslik: &'static str,
    pub aciklama: &'static str,
    pub kaynak: &'static str,
}

/// Veri dosyası gerektirmeyen, saniyeler içinde biten örnekler.
pub const ORNEKLER: &[OrnekBetik] = &[
    OrnekBetik {
        baslik: "XOR",
        aciklama: "İki girişten XOR'u öğrenen en küçük ağ.",
        kaynak: include_str!("../../../../examples/xor.turk"),
    },
    OrnekBetik {
        baslik: "İki küme",
        aciklama: "Yerleşik «kume» verisinde iki sınıfı ayıran ağ, doğrulama kaybıyla.",
        kaynak: include_str!("../../../../examples/basit_model.turk"),
    },
];

// ---------------------------------------------------------------------------
// Hata konumları
// ---------------------------------------------------------------------------

/// Betikteki bir sorun: hangi satırda (1'den başlar; 0 = konumsuz) ve ne.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tani {
    pub satir: usize,
    pub sutun: Option<usize>,
    pub mesaj: String,
    /// `kullan` ile yüklenen başka bir dosyadaysa o dosyanın yolu.
    pub dosya: Option<String>,
}

impl Tani {
    /// Editörde bu betiğin satırına mı işaret ediyor?
    pub fn bu_dosyada(&self) -> bool {
        self.dosya.is_none() && self.satir > 0
    }
}

/// `[yol] Satır N, sütun M: mesaj` biçimindeki tek satırı çözer
/// (`turk check`'in kullandığı biçim).
fn konum_satiri(satir: &str) -> Option<Tani> {
    let bas = satir.find("Satır ")?;
    let dosya = satir[..bas]
        .strip_suffix("] ")
        .and_then(|o| o.rfind('[').map(|i| o[i + 1..].to_string()));
    let sonra = &satir[bas + "Satır ".len()..];
    let rakam = sonra
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(sonra.len());
    let no: usize = sonra[..rakam].parse().ok()?;
    let sonra = &sonra[rakam..];
    let (sutun, mesaj) = match sonra.strip_prefix(", sütun ") {
        Some(s) => {
            let (sutun, mesaj) = s.split_once(": ")?;
            (Some(sutun.trim().parse().ok()?), mesaj)
        }
        None => (None, sonra.strip_prefix(": ").unwrap_or(sonra)),
    };
    Some(Tani {
        satir: no,
        sutun,
        mesaj: mesaj.trim().to_string(),
        dosya,
    })
}

/// Bir hata metnini satır satır sorunlara ayırır. Hiçbir satırda konum yoksa
/// bütün metin tek, konumsuz bir sorun olur.
pub fn tanilari_ayikla(hata: &str) -> Vec<Tani> {
    let konumlu: Vec<Tani> = hata.lines().filter_map(konum_satiri).collect();
    if konumlu.is_empty() {
        let mesaj = hata.trim();
        if mesaj.is_empty() {
            return Vec::new();
        }
        return vec![Tani {
            satir: 0,
            sutun: None,
            mesaj: mesaj.to_string(),
            dosya: None,
        }];
    }
    konumlu
}

/// Çalıştırmadan yapılan denetim: sözdizimi, sonra ad ve argüman denetimi
/// (`turk check`'in ilk adımı). Hızlıdır; yazarken her değişiklikte çağrılabilir.
pub fn statik_denetle(kaynak: &str, yol: Option<&Path>) -> Vec<Tani> {
    match turk::betik::genis_yiginda(|| turk::betik::anlamsal_denetle(kaynak, yol)) {
        Ok(()) => Vec::new(),
        Err(e) => tanilari_ayikla(&e.to_string()),
    }
}

// ---------------------------------------------------------------------------
// Renklendirme
// ---------------------------------------------------------------------------

/// Renklendirilecek parça türü.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParcaTuru {
    Duz,
    Yorum,
    Metin,
    Sayi,
    /// Model komutu (`egit`, `katman_ekle` …)
    Komut,
    /// Dil anahtar sözcüğü (`eğer`, `her`, `işlev` …)
    Anahtar,
}

/// Dilin anahtar sözcükleri (katlanmış biçimde).
const ANAHTARLAR: &[&str] = &[
    "eger", "degilse", "her", "icin", "tekrarla", "islev", "dondur", "dene", "yakala", "kir",
    "devam", "kullan", "yapi", "dogru", "yanlis", "ve", "veya", "degil", "iken", "olarak",
];

fn ad_turu(ad: &str) -> ParcaTuru {
    let k = arama_katla(ad);
    if turk::betik::DSL_KOMUTLARI.contains(&k.as_str())
        || turk::betik::YERLESIK_ISLEVLER.contains(&k.as_str())
    {
        ParcaTuru::Komut
    } else if ANAHTARLAR.contains(&k.as_str()) {
        ParcaTuru::Anahtar
    } else {
        ParcaTuru::Duz
    }
}

/// Kaynağı renklendirme parçalarına böler. Parçalar art arda gelir ve bütün
/// kaynağı kaplar (bayt aralıkları, karakter sınırlarında).
pub fn renklendir(kaynak: &str) -> Vec<(Range<usize>, ParcaTuru)> {
    let mut parcalar: Vec<(Range<usize>, ParcaTuru)> = Vec::new();
    let mut ekle = |r: Range<usize>, t: ParcaTuru| {
        if r.is_empty() {
            return;
        }
        if let Some(son) = parcalar.last_mut() {
            if son.1 == t && son.0.end == r.start {
                son.0.end = r.end;
                return;
            }
        }
        parcalar.push((r, t));
    };
    let karakterler: Vec<(usize, char)> = kaynak.char_indices().collect();
    let son_bayt = |i: usize| karakterler.get(i).map_or(kaynak.len(), |(b, _)| *b);
    let mut i = 0;
    while i < karakterler.len() {
        let (bas, c) = karakterler[i];
        let sonraki = karakterler.get(i + 1).map(|(_, c)| *c);
        if c == '#' || (c == '/' && sonraki == Some('/')) {
            let mut j = i;
            while j < karakterler.len() && karakterler[j].1 != '\n' {
                j += 1;
            }
            ekle(bas..son_bayt(j), ParcaTuru::Yorum);
            i = j;
        } else if c == '"' {
            let mut j = i + 1;
            while j < karakterler.len() && karakterler[j].1 != '"' && karakterler[j].1 != '\n' {
                if karakterler[j].1 == '\\' {
                    j += 1;
                }
                j += 1;
            }
            if j < karakterler.len() && karakterler[j].1 == '"' {
                j += 1;
            }
            let j = j.min(karakterler.len());
            ekle(bas..son_bayt(j), ParcaTuru::Metin);
            i = j;
        } else if c.is_ascii_digit() {
            let mut j = i;
            while j < karakterler.len()
                && (karakterler[j].1.is_ascii_alphanumeric() || karakterler[j].1 == '.')
            {
                j += 1;
            }
            ekle(bas..son_bayt(j), ParcaTuru::Sayi);
            i = j;
        } else if c.is_alphabetic() || c == '_' {
            let mut j = i;
            while j < karakterler.len()
                && (karakterler[j].1.is_alphanumeric() || karakterler[j].1 == '_')
            {
                j += 1;
            }
            let son = son_bayt(j);
            ekle(bas..son, ad_turu(&kaynak[bas..son]));
            i = j;
        } else {
            ekle(bas..son_bayt(i + 1), ParcaTuru::Duz);
            i += 1;
        }
    }
    parcalar
}

// ---------------------------------------------------------------------------
// Veri yolları ve CSV önizleme
// ---------------------------------------------------------------------------

/// Betikteki `veri_yukle("…")` çağrıları: (satır no, ilk metin argümanı, argümanın
/// satır içindeki bayt aralığı). Yalnızca sabit metin argümanları bulunur.
pub fn veri_cagrilari(kaynak: &str) -> Vec<(usize, String, Range<usize>)> {
    let mut sonuc = Vec::new();
    for (i, satir) in kaynak.lines().enumerate() {
        let kod = satir.trim_start();
        if kod.starts_with('#') || kod.starts_with("//") {
            continue;
        }
        let Some(bas) = satir.find("veri_yukle(") else {
            continue;
        };
        let arg = &satir[bas + "veri_yukle(".len()..];
        let bosluk = arg.len() - arg.trim_start().len();
        let arg_t = arg.trim_start();
        if !arg_t.starts_with('"') {
            continue;
        }
        let Some(son) = arg_t[1..].find('"') else {
            continue;
        };
        let baslangic = bas + "veri_yukle(".len() + bosluk + 1;
        sonuc.push((
            i + 1,
            arg_t[1..1 + son].to_string(),
            baslangic..baslangic + son,
        ));
    }
    sonuc
}

/// İlk `veri_yukle("…")` çağrısının yolunu `yeni` ile değiştirir; çağrı yoksa
/// `None`. Satırların geri kalanı (satır sonları dahil) olduğu gibi kalır.
pub fn veri_yolunu_degistir(kaynak: &str, yeni: &str) -> Option<String> {
    let (satir_no, _, aralik) = veri_cagrilari(kaynak).into_iter().next()?;
    let yeni = yeni.replace('\\', "/");
    let mut cikti = String::with_capacity(kaynak.len() + yeni.len());
    for (i, satir) in kaynak.split_inclusive('\n').enumerate() {
        if i + 1 == satir_no {
            cikti.push_str(&satir[..aralik.start]);
            cikti.push_str(&yeni);
            cikti.push_str(&satir[aralik.end..]);
        } else {
            cikti.push_str(satir);
        }
    }
    Some(cikti)
}

/// Bir CSV dosyasının ilk satırları.
#[derive(Debug, Clone, PartialEq)]
pub struct CsvOnizleme {
    pub yol: PathBuf,
    /// Dosyada başlık satırı yoksa `s1, s2, …` üretilir.
    pub basliklar: Vec<String>,
    pub baslik_var: bool,
    pub satirlar: Vec<Vec<String>>,
    pub ayrac: char,
    pub boyut_bayt: u64,
    /// Gösterilenlerden sonra başka satır var mı?
    pub devami_var: bool,
}

/// Satırdaki en sık ayracı seçer: `,` `;` ya da sekme.
pub fn ayrac_bul(satir: &str) -> char {
    [',', ';', '\t']
        .into_iter()
        .max_by_key(|a| satir.matches(*a).count())
        .filter(|a| satir.contains(*a))
        .unwrap_or(',')
}

/// Tek CSV satırını hücrelere böler; çift tırnaklı hücreleri ve `""` kaçışını tanır.
pub fn csv_satiri_ayir(satir: &str, ayrac: char) -> Vec<String> {
    let mut hucreler = Vec::new();
    let mut hucre = String::new();
    let mut tirnakta = false;
    let mut karakterler = satir.trim_end_matches(['\r', '\n']).chars().peekable();
    while let Some(c) = karakterler.next() {
        match c {
            '"' if tirnakta && karakterler.peek() == Some(&'"') => {
                hucre.push('"');
                karakterler.next();
            }
            '"' => tirnakta = !tirnakta,
            c if c == ayrac && !tirnakta => hucreler.push(std::mem::take(&mut hucre)),
            c => hucre.push(c),
        }
    }
    hucreler.push(hucre);
    hucreler
}

/// `metin` sayı gibi mi okunuyor?
fn sayi_mi(metin: &str) -> bool {
    let t = metin.trim();
    !t.is_empty() && t.replace(',', ".").parse::<f64>().is_ok()
}

/// Bir CSV dosyasının ilk `n` veri satırını okur. Büyük dosyalarda da yalnızca
/// baştaki birkaç satır okunur.
pub fn csv_onizle(yol: &Path, n: usize) -> Result<CsvOnizleme, String> {
    let dosya =
        std::fs::File::open(yol).map_err(|e| format!("'{}' açılamadı: {e}", yol.display()))?;
    let boyut_bayt = dosya.metadata().map(|m| m.len()).unwrap_or(0);
    // Tek satırı aşırı uzun (bozuk ya da ikili) dosyada belleği korumak için üst sınır
    let mut okuyucu = BufReader::new(dosya.take(16 * 1024 * 1024));
    let mut satirlar_ham = Vec::new();
    let mut satir = String::new();
    let mut devami_var = false;
    loop {
        satir.clear();
        match okuyucu.read_line(&mut satir) {
            Ok(0) => break,
            Ok(_) => {
                if satir.trim().is_empty() {
                    continue;
                }
                if satirlar_ham.len() > n {
                    devami_var = true;
                    break;
                }
                satirlar_ham.push(satir.clone());
            }
            Err(e) => return Err(format!("'{}' okunamadı: {e}", yol.display())),
        }
    }
    let Some(ilk) = satirlar_ham.first() else {
        return Err("Dosya boş.".into());
    };
    let ayrac = ayrac_bul(ilk);
    let mut satirlar: Vec<Vec<String>> = satirlar_ham
        .iter()
        .map(|s| csv_satiri_ayir(s, ayrac))
        .collect();
    let baslik_var = satirlar[0].iter().any(|h| !sayi_mi(h));
    let basliklar = if baslik_var {
        satirlar.remove(0)
    } else {
        (1..=satirlar[0].len()).map(|i| format!("s{i}")).collect()
    };
    if satirlar.len() > n {
        satirlar.truncate(n);
        devami_var = true;
    }
    Ok(CsvOnizleme {
        yol: yol.to_path_buf(),
        basliklar,
        baslik_var,
        satirlar,
        ayrac,
        boyut_bayt,
        devami_var,
    })
}

/// Bayt sayısını okunur biçimde yazar.
pub fn boyut_metni(bayt: u64) -> String {
    const KB: f64 = 1024.0;
    let b = bayt as f64;
    if b < KB {
        format!("{bayt} B")
    } else if b < KB * KB {
        format!("{:.1} KB", b / KB)
    } else if b < KB * KB * KB {
        format!("{:.1} MB", b / KB / KB)
    } else {
        format!("{:.2} GB", b / KB / KB / KB)
    }
}

// ---------------------------------------------------------------------------
// Tahmin girdisi
// ---------------------------------------------------------------------------

/// Tahmin kutusuna yazılanı örnek satırlarına çevirir.
///
/// Kabul edilenler: `[[0, 1], [1, 0]]`, `0 1; 1 0`, ya da her satıra bir örnek
/// (`0, 1` ↵ `1, 0`). Bütün örneklerde aynı sayıda değer olmalıdır.
pub fn tahmin_girdisi_ayristir(metin: &str) -> Result<Vec<Vec<f64>>, String> {
    let t = metin.trim();
    if t.is_empty() {
        return Err("Önce bir örnek yaz, ör. 0 1".into());
    }
    let govde = t
        .strip_prefix("[[")
        .and_then(|s| s.strip_suffix("]]"))
        .map(|s| s.replace("],", ";").replace([']', '['], ""));
    let govde = govde.as_deref().unwrap_or(t);
    let mut ornekler = Vec::new();
    for parca in govde.split([';', '\n']) {
        let parca = parca.trim().trim_start_matches('[').trim_end_matches(']');
        if parca.trim().is_empty() {
            continue;
        }
        let mut degerler = Vec::new();
        for s in parca.split([',', ' ', '\t']).filter(|s| !s.is_empty()) {
            let d: f64 = s
                .parse()
                .map_err(|_| format!("'{s}' bir sayı değil (ondalık için nokta kullan: 0.5)"))?;
            if !d.is_finite() {
                return Err(format!("'{s}' sonlu bir sayı değil"));
            }
            degerler.push(d);
        }
        ornekler.push(degerler);
    }
    let Some(genislik) = ornekler.first().map(Vec::len) else {
        return Err("Örnek bulunamadı.".into());
    };
    if let Some((i, o)) = ornekler
        .iter()
        .enumerate()
        .find(|(_, o)| o.len() != genislik)
    {
        return Err(format!(
            "{}. örnekte {} değer var, ilk örnekte {genislik}",
            i + 1,
            o.len()
        ));
    }
    Ok(ornekler)
}

/// Örnekleri dilin `tahmin([[…]])` komutuna çevirir.
pub fn tahmin_komutu(ornekler: &[Vec<f64>]) -> String {
    let satirlar: Vec<String> = ornekler
        .iter()
        .map(|o| {
            let d: Vec<String> = o.iter().map(|v| format!("{v:?}")).collect();
            format!("[{}]", d.join(", "))
        })
        .collect();
    format!("tahmin([{}])", satirlar.join(", "))
}

// ---------------------------------------------------------------------------
// Eğitim geçmişi
// ---------------------------------------------------------------------------

/// En çok kaç çalıştırma saklanır (eskiler silinir).
pub const GECMIS_SINIRI: usize = 50;

/// Bir betik çalıştırmasının özeti.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct EgitimKaydi {
    /// Yerel saat, `2026-12-17 08:15`
    pub zaman: String,
    /// Betik dosyasının adı (kaydedilmemişse «adsız»)
    pub betik: String,
    pub epoch: usize,
    pub son_kayip: Option<f64>,
    pub en_iyi_kayip: Option<f64>,
    pub en_iyi_dogrulama: Option<f64>,
    pub sure_sn: f64,
    pub basarili: bool,
    pub hata: Option<String>,
}

impl Default for EgitimKaydi {
    fn default() -> Self {
        Self {
            zaman: String::new(),
            betik: String::new(),
            epoch: 0,
            son_kayip: None,
            en_iyi_kayip: None,
            en_iyi_dogrulama: None,
            sure_sn: 0.0,
            basarili: true,
            hata: None,
        }
    }
}

/// `~/.turk/sistem/egitim_gecmisi.json`: en yenisi başta.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct EgitimGecmisi {
    pub kayitlar: Vec<EgitimKaydi>,
}

impl EgitimGecmisi {
    pub fn dosya_yolu() -> PathBuf {
        crate::otomasyon::turk_sistem_veri_dizini().join("egitim_gecmisi.json")
    }

    pub fn yukle() -> Self {
        Self::yoldan_yukle(&Self::dosya_yolu())
    }

    pub fn kaydet(&self) -> Result<(), String> {
        self.yola_kaydet(&Self::dosya_yolu())
    }

    /// Dosya yoksa ya da bozuksa boş geçmiş.
    pub fn yoldan_yukle(yol: &Path) -> Self {
        std::fs::read_to_string(yol)
            .ok()
            .and_then(|s| serde_json::from_str::<Self>(&s).ok())
            .map(|mut g| {
                g.kayitlar.truncate(GECMIS_SINIRI);
                g
            })
            .unwrap_or_default()
    }

    pub fn yola_kaydet(&self, yol: &Path) -> Result<(), String> {
        if let Some(d) = yol.parent() {
            std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?;
        }
        let json = serde_json::to_vec_pretty(self).map_err(|e| e.to_string())?;
        atomik_yaz(yol, &json).map_err(|e| format!("{}: {e}", yol.display()))
    }

    /// Yeni kaydı başa ekler, sınırı aşanları atar.
    pub fn ekle(&mut self, kayit: EgitimKaydi) {
        self.kayitlar.insert(0, kayit);
        self.kayitlar.truncate(GECMIS_SINIRI);
    }
}

/// Kayıp dizisinden son ve en iyi (en küçük sonlu) değer.
pub fn kayip_ozeti(kayiplar: &[f64]) -> (Option<f64>, Option<f64>) {
    let son = kayiplar.last().copied();
    let en_iyi = kayiplar
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .min_by(f64::total_cmp);
    (son, en_iyi)
}

/// Dosya yolundan editör sekmesinde gösterilecek ad.
pub fn betik_adi(yol: Option<&Path>) -> String {
    yol.and_then(Path::file_name)
        .map(|a| a.to_string_lossy().into_owned())
        .unwrap_or_else(|| "adsız.turk".into())
}

/// Okunacak bir betik dosyası için üst sınır (yanlışlıkla seçilen dev dosyaya karşı).
pub const AZAMI_BETIK_BAYT: u64 = 2 * 1024 * 1024;

/// Bir betik dosyasını okur; çok büyük ya da UTF-8 olmayan dosyayı reddeder.
pub fn betik_oku(yol: &Path) -> Result<String, String> {
    let boyut = std::fs::metadata(yol)
        .map_err(|e| format!("'{}' okunamadı: {e}", yol.display()))?
        .len();
    if boyut > AZAMI_BETIK_BAYT {
        return Err(format!(
            "'{}' çok büyük ({}); betik dosyası olmayabilir.",
            yol.display(),
            boyut_metni(boyut)
        ));
    }
    let bayt = std::fs::read(yol).map_err(|e| format!("'{}' okunamadı: {e}", yol.display()))?;
    String::from_utf8(bayt).map_err(|_| format!("'{}' UTF-8 metin değil.", yol.display()))
}

/// Betiği diske yazar (yarım yazılmış dosya bırakmaz).
pub fn betik_yaz(yol: &Path, kaynak: &str) -> Result<(), String> {
    atomik_yaz(yol, kaynak.as_bytes()).map_err(|e| format!("'{}' yazılamadı: {e}", yol.display()))
}

// ---------------------------------------------------------------------------
// İşçi süreç protokolü
// ---------------------------------------------------------------------------

/// Stüdyo betikleri ayrı bir süreçte (aynı programın `--studyo-isci` kipi) çalışır:
/// böylece betiğin çalışma dizini Kokpit'in geri kalanını etkilemez ve çalışan bir
/// eğitim durdurulabilir. İşçi her olayı standart çıktıya bu önekle başlayan tek
/// bir JSON satırı olarak yazar; öneksiz satırlar düz metin çıktıdır.
pub const ISCI_ONEKI: &str = "\u{1e}turk-studyo ";

/// Sonlu olmayan kayıp (NaN, ∞) JSON'da `null` olur, geri okununca NaN.
mod sonlu_olmayan {
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(v: &f64, s: S) -> Result<S::Ok, S::Error> {
        if v.is_finite() {
            s.serialize_f64(*v)
        } else {
            s.serialize_none()
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<f64, D::Error> {
        Ok(Option::<f64>::deserialize(d)?.unwrap_or(f64::NAN))
    }
}

/// İşçi süreçten gelen olay.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "tur", rename_all = "snake_case")]
pub enum IsciOlay {
    /// Bir model komutu çalışmak üzere.
    Komut {
        satir: usize,
        kaynak: String,
    },
    /// Komutun sonucu (tahmin çıktısı, model özeti …).
    Sonuc {
        metin: String,
    },
    Yazdir {
        metin: String,
    },
    Indeksleme {
        satir: usize,
    },
    Durum {
        mesaj: String,
    },
    Epoch {
        epoch: usize,
        toplam: usize,
        #[serde(with = "sonlu_olmayan")]
        kayip: f64,
        dogrulama: Option<f64>,
    },
    Tamamlandi {
        epoch_sayisi: usize,
        #[serde(with = "sonlu_olmayan")]
        en_iyi: f64,
        en_iyi_dogrulama: Option<f64>,
    },
    EgitimHatasi {
        mesaj: String,
    },
    /// Betik bitti; model varsa `--model` dosyasına yazıldı.
    Bitti {
        komut_sayisi: usize,
        model_yazildi: bool,
    },
    /// Betik hatayla durdu.
    Hata {
        mesaj: String,
        model_yazildi: bool,
    },
}

impl IsciOlay {
    /// Protokol satırı (sonunda satır sonu yok).
    pub fn satira(&self) -> String {
        let json = serde_json::to_string(self).unwrap_or_else(|e| {
            format!("{{\"tur\":\"yazdir\",\"metin\":\"olay yazılamadı: {e}\"}}")
        });
        format!("{ISCI_ONEKI}{json}")
    }

    /// Protokol satırını çözer; öneksiz ya da bozuk satırda `None`.
    pub fn coz(satir: &str) -> Option<Self> {
        serde_json::from_str(satir.trim_end().strip_prefix(ISCI_ONEKI)?).ok()
    }

    pub fn ilerlemeden(i: turk::EgitimIlerleme) -> Self {
        use turk::EgitimIlerleme as E;
        match i {
            E::Indeksleme { satir } => Self::Indeksleme { satir },
            E::Durum { mesaj } => Self::Durum { mesaj },
            E::Epoch {
                epoch,
                toplam,
                train_loss,
                val_loss,
            } => Self::Epoch {
                epoch,
                toplam,
                kayip: train_loss,
                dogrulama: val_loss.filter(|v| v.is_finite()),
            },
            E::Tamamlandi {
                epoch_sayisi,
                en_iyi_train,
                en_iyi_val,
            } => Self::Tamamlandi {
                epoch_sayisi,
                en_iyi: en_iyi_train,
                en_iyi_dogrulama: en_iyi_val.filter(|v| v.is_finite()),
            },
            E::Hata(mesaj) => Self::EgitimHatasi { mesaj },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gecici_dizin(ad: &str) -> PathBuf {
        let d =
            std::env::temp_dir().join(format!("turk_studyo_test_{}_{}", std::process::id(), ad));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn konumlu_hatalar_ayrisir() {
        let t = tanilari_ayikla("Sözdizimi hatası: Satır 3, sütun 7: ')' bekleniyordu");
        assert_eq!(t.len(), 1);
        assert_eq!(t[0].satir, 3);
        assert_eq!(t[0].sutun, Some(7));
        assert_eq!(t[0].mesaj, "')' bekleniyordu");
        assert!(t[0].bu_dosyada());

        let t = tanilari_ayikla(
            "Anlamsal hata: 2 hata bulundu\nSatır 1: 'egt' tanımlı değil\n[lib.turk] Satır 4: fazla argüman",
        );
        assert_eq!(t.len(), 2);
        assert_eq!((t[0].satir, t[0].sutun), (1, None));
        assert_eq!(t[1].dosya.as_deref(), Some("lib.turk"));
        assert!(!t[1].bu_dosyada());
    }

    #[test]
    fn konumsuz_hata_tek_tani() {
        let t = tanilari_ayikla("Model bulunamadı");
        assert_eq!(t.len(), 1);
        assert_eq!(t[0].satir, 0);
        assert!(!t[0].bu_dosyada());
        assert!(tanilari_ayikla("  ").is_empty());
    }

    #[test]
    fn statik_denetim_ornekleri_gecer_hatayi_satirinda_bulur() {
        for o in ORNEKLER {
            assert!(statik_denetle(o.kaynak, None).is_empty(), "{}", o.baslik);
        }
        assert!(statik_denetle(YENI_BETIK, None).is_empty());
        let t = statik_denetle("model_olustur()\negit(10, 4\n", None);
        assert!(!t.is_empty());
        assert!(t.iter().all(|t| t.satir >= 2), "{t:?}");
        let t = statik_denetle("model_olustur()\n\negiit(10, 4)\n", None);
        assert_eq!(t.first().map(|t| t.satir), Some(3), "{t:?}");
    }

    #[test]
    fn renklendirme_kaynagi_eksiksiz_kaplar() {
        let k = "# yorum\nkatman_ekle(yogun(2, 8, \"relu\")) // son\neğer x { yazdir(1.5) }";
        let p = renklendir(k);
        let mut konum = 0;
        for (r, _) in &p {
            assert_eq!(r.start, konum);
            konum = r.end;
        }
        assert_eq!(konum, k.len());
        let tur = |metin: &str| {
            let bas = k.find(metin).unwrap();
            p.iter().find(|(r, _)| r.contains(&bas)).unwrap().1
        };
        assert_eq!(tur("# yorum"), ParcaTuru::Yorum);
        assert_eq!(tur("katman_ekle"), ParcaTuru::Komut);
        assert_eq!(tur("\"relu\""), ParcaTuru::Metin);
        assert_eq!(tur("8,"), ParcaTuru::Sayi);
        assert_eq!(tur("// son"), ParcaTuru::Yorum);
        assert_eq!(tur("eğer"), ParcaTuru::Anahtar);
        assert_eq!(tur("yazdir"), ParcaTuru::Komut);
        assert_eq!(tur("x {"), ParcaTuru::Duz);
    }

    #[test]
    fn kapanmamis_metin_satir_sonunda_biter() {
        let k = "yazdir(\"açık\nmodel_olustur()";
        let p = renklendir(k);
        let ikinci = k.find("model").unwrap();
        let t = p.iter().find(|(r, _)| r.contains(&ikinci)).unwrap().1;
        assert_eq!(t, ParcaTuru::Komut);
    }

    #[test]
    fn veri_yolu_bulunur_ve_degisir() {
        let k = "# veri_yukle(\"yorum.csv\")\nmodel_olustur()\nveri_yukle( \"mnist_train.csv\", bolme=0.1)\r\negit(1, 2)";
        let c = veri_cagrilari(k);
        assert_eq!(c.len(), 1);
        assert_eq!(c[0].0, 3);
        assert_eq!(c[0].1, "mnist_train.csv");
        let y = veri_yolunu_degistir(k, r"C:\veri\mnist.csv").unwrap();
        assert!(y.contains("veri_yukle( \"C:/veri/mnist.csv\", bolme=0.1)\r\n"));
        assert!(y.starts_with("# veri_yukle(\"yorum.csv\")\n"));
        assert!(y.ends_with("egit(1, 2)"));
        assert!(veri_yolunu_degistir("model_olustur()", "a.csv").is_none());
    }

    #[test]
    fn csv_satiri_tirnaklari_tanir() {
        assert_eq!(csv_satiri_ayir("a,b,c\n", ','), ["a", "b", "c"]);
        assert_eq!(
            csv_satiri_ayir("\"x, y\",\"o \"\"güzel\"\"\",3\r\n", ','),
            ["x, y", "o \"güzel\"", "3"]
        );
        assert_eq!(ayrac_bul("a;b;c"), ';');
        assert_eq!(ayrac_bul("a\tb"), '\t');
        assert_eq!(ayrac_bul("tek"), ',');
    }

    #[test]
    fn csv_onizleme_baslik_ve_sinir() {
        let d = gecici_dizin("csv");
        let yol = d.join("v.csv");
        let mut icerik = String::from("etiket,x1,x2\n");
        for i in 0..30 {
            icerik.push_str(&format!("{},{}.5,{}\n", i % 2, i, i * 2));
        }
        std::fs::write(&yol, &icerik).unwrap();
        let o = csv_onizle(&yol, 10).unwrap();
        assert!(o.baslik_var);
        assert_eq!(o.basliklar, ["etiket", "x1", "x2"]);
        assert_eq!(o.satirlar.len(), 10);
        assert!(o.devami_var);
        assert_eq!(o.boyut_bayt, icerik.len() as u64);

        let yol2 = d.join("baslıksız.csv");
        std::fs::write(&yol2, "1;2\n3;4\n").unwrap();
        let o = csv_onizle(&yol2, 10).unwrap();
        assert!(!o.baslik_var);
        assert_eq!(o.basliklar, ["s1", "s2"]);
        assert_eq!(o.satirlar, [["1", "2"], ["3", "4"]]);
        assert!(!o.devami_var);

        assert!(csv_onizle(&d.join("yok.csv"), 5).is_err());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn tahmin_girdisi_bicimleri() {
        let beklenen = vec![vec![0.0, 1.0], vec![1.0, 0.0]];
        assert_eq!(
            tahmin_girdisi_ayristir("[[0, 1], [1, 0]]").unwrap(),
            beklenen
        );
        assert_eq!(tahmin_girdisi_ayristir("0 1; 1 0").unwrap(), beklenen);
        assert_eq!(tahmin_girdisi_ayristir("0, 1\n1, 0\n").unwrap(), beklenen);
        assert_eq!(tahmin_girdisi_ayristir("[0.5, -2]").unwrap(), [[0.5, -2.0]]);
        assert!(tahmin_girdisi_ayristir("").is_err());
        assert!(tahmin_girdisi_ayristir("0 1; 1")
            .unwrap_err()
            .contains("2. örnek"));
        assert!(tahmin_girdisi_ayristir("0,5 x").is_err());
        assert!(tahmin_girdisi_ayristir("inf 1").is_err());
        assert_eq!(tahmin_komutu(&beklenen), "tahmin([[0.0, 1.0], [1.0, 0.0]])");
    }

    #[test]
    fn tahmin_komutu_dilde_calisir() {
        let mut dil = turk::TurkDil::new();
        for satir in [
            "model_olustur()",
            "katman_ekle(yogun(2, 1, \"sigmoid\"))",
            "derle(adam(0.01), ikili_capraz_entropi())",
        ] {
            dil.calistir(satir).unwrap();
        }
        let k = tahmin_komutu(&tahmin_girdisi_ayristir("0 1; 1 1").unwrap());
        match dil.calistir(&k).unwrap() {
            turk::Value::Text(t) => assert_eq!(t.lines().count(), 2, "{t}"),
            v => panic!("beklenmeyen: {v:?}"),
        }
    }

    #[test]
    fn gecmis_yaz_oku_ve_sinir() {
        let d = gecici_dizin("gecmis");
        let yol = d.join("egitim_gecmisi.json");
        assert_eq!(EgitimGecmisi::yoldan_yukle(&yol), EgitimGecmisi::default());
        let mut g = EgitimGecmisi::default();
        for i in 0..(GECMIS_SINIRI + 5) {
            g.ekle(EgitimKaydi {
                betik: format!("b{i}.turk"),
                epoch: i,
                ..Default::default()
            });
        }
        assert_eq!(g.kayitlar.len(), GECMIS_SINIRI);
        assert_eq!(g.kayitlar[0].betik, format!("b{}.turk", GECMIS_SINIRI + 4));
        g.yola_kaydet(&yol).unwrap();
        assert_eq!(EgitimGecmisi::yoldan_yukle(&yol), g);
        std::fs::write(&yol, "bozuk").unwrap();
        assert_eq!(EgitimGecmisi::yoldan_yukle(&yol), EgitimGecmisi::default());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn isci_protokolu_gidis_donus() {
        let olaylar = [
            IsciOlay::Komut {
                satir: 3,
                kaynak: "egit(10, 4)  # \"yorum\"\n".into(),
            },
            IsciOlay::Epoch {
                epoch: 1,
                toplam: 10,
                kayip: 0.25,
                dogrulama: Some(0.3),
            },
            IsciOlay::Bitti {
                komut_sayisi: 7,
                model_yazildi: true,
            },
            IsciOlay::Hata {
                mesaj: "Satır 4: hata".into(),
                model_yazildi: false,
            },
        ];
        for o in olaylar {
            let satir = o.satira();
            assert!(!satir.contains('\n'), "{satir}");
            assert_eq!(IsciOlay::coz(&format!("{satir}\r\n")), Some(o));
        }
        assert_eq!(IsciOlay::coz("düz çıktı"), None);
        assert_eq!(IsciOlay::coz(&format!("{ISCI_ONEKI}{{bozuk")), None);
    }

    #[test]
    fn isci_protokolu_nan_kaybi_tasir() {
        let o = IsciOlay::ilerlemeden(turk::EgitimIlerleme::Epoch {
            epoch: 2,
            toplam: 5,
            train_loss: f64::NAN,
            val_loss: Some(f64::INFINITY),
        });
        match IsciOlay::coz(&o.satira()) {
            Some(IsciOlay::Epoch {
                kayip, dogrulama, ..
            }) => {
                assert!(kayip.is_nan());
                assert_eq!(dogrulama, None);
            }
            d => panic!("{d:?}"),
        }
    }

    #[test]
    fn kayip_ozeti_nan_atlar() {
        assert_eq!(kayip_ozeti(&[]), (None, None));
        assert_eq!(
            kayip_ozeti(&[0.9, f64::NAN, 0.2, 0.4]),
            (Some(0.4), Some(0.2))
        );
    }

    #[test]
    fn betik_okuma_yazma() {
        let d = gecici_dizin("betik");
        let yol = d.join("deneme.turk");
        betik_yaz(&yol, "model_olustur()\n").unwrap();
        assert_eq!(betik_oku(&yol).unwrap(), "model_olustur()\n");
        std::fs::write(d.join("ikili.turk"), [0xff, 0xfe, 0x00]).unwrap();
        assert!(betik_oku(&d.join("ikili.turk")).is_err());
        assert_eq!(betik_adi(Some(&yol)), "deneme.turk");
        assert_eq!(betik_adi(None), "adsız.turk");
        assert_eq!(boyut_metni(512), "512 B");
        assert_eq!(boyut_metni(110 * 1024 * 1024), "110.0 MB");
        let _ = std::fs::remove_dir_all(&d);
    }
}
