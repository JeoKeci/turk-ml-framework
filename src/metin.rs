//! Türkçe metin işleme: Türkçe'ye uygun küçük harfe çevirme, sözcüklere ayırma ve
//! alt-sözcük (BPE) tokenizer.
//!
//! Türkçe eklemeli bir dildir: "evlerimizden" tek sözcükte kök + 4 ek taşır.
//! Sözcük düzeyinde bir sözlük her çekimi ayrı kelime sayar ve küçük veri
//! setlerinde çoğu sözcük "bilinmeyen" olur. Bayt-çifti kodlaması (BPE) sık
//! geçen harf dizilerini birleştirerek kökleri ve ekleri ayrı birimler olarak
//! öğrenir: `ev ler imiz den` gibi.
//!
//! ```
//! use turk::metin::AltSozcukTokenizer;
//! let metinler = ["evlerimizden geldik", "evlerden çıktık", "evimiz güzel"];
//! let tok = AltSozcukTokenizer::egit(metinler.iter().copied(), 60).unwrap();
//! let kimlikler = tok.kodla("evlerimiz");
//! assert_eq!(tok.coz(&kimlikler), "evlerimiz");
//! ```

use crate::error::{Result, TurkError};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Sözcük başı işareti (SentencePiece geleneği).
pub const SOZCUK_BASI: char = '▁';
/// Dolgu belirteci; kimliği her zaman 0'dır.
pub const DOLGU: &str = "<dolgu>";
/// Bilinmeyen belirteci; kimliği her zaman 1'dir.
pub const BILINMEYEN: &str = "<bilinmeyen>";

/// Türkçe kurallarıyla küçük harfe çevirir: `I → ı`, `İ → i`.
///
/// Rust'ın `to_lowercase()` fonksiyonu `I`'yı `i`'ye, `İ`'yi `i̇` (i + birleşik
/// nokta) dizisine çevirir; ikisi de Türkçe için yanlıştır.
pub fn turkce_kucuk_harf(metin: &str) -> String {
    let mut sonuc = String::with_capacity(metin.len());
    for c in metin.chars() {
        match c {
            'I' => sonuc.push('ı'),
            'İ' => sonuc.push('i'),
            _ => sonuc.extend(c.to_lowercase()),
        }
    }
    sonuc
}

/// Metni küçük harfe çevirip sözcüklere ve noktalama işaretlerine ayırır.
///
/// Harf/rakam dizileri bir sözcük, diğer görünür karakterlerin her biri ayrı
/// bir parça olur: `"Harika, değil mi?"` → `["harika", ",", "değil", "mi", "?"]`.
pub fn sozcuklere_ayir(metin: &str) -> Vec<String> {
    let kucuk = turkce_kucuk_harf(metin);
    let mut parcalar = Vec::new();
    let mut gecerli = String::new();
    for c in kucuk.chars() {
        if c.is_alphanumeric() {
            gecerli.push(c);
            continue;
        }
        if !gecerli.is_empty() {
            parcalar.push(std::mem::take(&mut gecerli));
        }
        if !c.is_whitespace() && !c.is_control() {
            parcalar.push(c.to_string());
        }
    }
    if !gecerli.is_empty() {
        parcalar.push(gecerli);
    }
    parcalar
}

/// Bayt-çifti kodlaması (BPE) ile eğitilen alt-sözcük tokenizer.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AltSozcukTokenizer {
    /// Öğrenilen birleştirmeler, öğrenilme sırasıyla (sıra = öncelik).
    pub birlesmeler: Vec<(String, String)>,
    /// Kimlik → birim.
    pub birimler: Vec<String>,
    #[serde(skip)]
    kimlik: HashMap<String, usize>,
    #[serde(skip)]
    oncelik: HashMap<(String, String), usize>,
}

impl AltSozcukTokenizer {
    /// Metinlerden en fazla `sozluk_boyutu` birimlik bir sözlük öğrenir.
    ///
    /// Sözlük; iki özel belirteç, eğitim metnindeki tüm karakterler ve
    /// birleştirmelerden oluşur. Karakter sayısı `sozluk_boyutu`'nu aşarsa
    /// sözlük karakter sayısı kadar olur (birleştirme öğrenilmez).
    pub fn egit<'a, I>(metinler: I, sozluk_boyutu: usize) -> Result<Self>
    where
        I: IntoIterator<Item = &'a str>,
    {
        // Sözcük sıklıkları
        let mut siklik: HashMap<String, usize> = HashMap::new();
        for metin in metinler {
            for s in sozcuklere_ayir(metin) {
                *siklik.entry(s).or_insert(0) += 1;
            }
        }
        if siklik.is_empty() {
            return Err(TurkError::DataError(
                "Tokenizer eğitimi için metin bulunamadı".into(),
            ));
        }

        // Her sözcük: [▁ilk, ikinci, ...] parçaları. Deterministik sıra için sıralı.
        let mut sozcukler: Vec<(Vec<String>, usize)> = siklik
            .into_iter()
            .map(|(s, n)| (Self::karakterler(&s), n))
            .collect();
        sozcukler.sort();

        let mut birimler = vec![DOLGU.to_string(), BILINMEYEN.to_string()];
        let mut karakterler: Vec<String> = sozcukler
            .iter()
            .flat_map(|(p, _)| p.iter().cloned())
            .collect();
        karakterler.sort();
        karakterler.dedup();
        birimler.extend(karakterler);

        let birlesmeler = Self::birlesmeleri_ogren(&sozcukler, &mut birimler, sozluk_boyutu);

        let mut tok = Self {
            birlesmeler,
            birimler,
            kimlik: HashMap::new(),
            oncelik: HashMap::new(),
        };
        tok.dizinleri_kur();
        Ok(tok)
    }

    /// En sık çiftleri sırayla birleştirir; yeni birimleri `birimler`'e ekler.
    ///
    /// Çift sayıları her adımda baştan sayılmaz: yalnız birleşen çifti içeren
    /// sözcüklerin katkısı güncellenir. Sonuç baştan saymakla aynıdır.
    fn birlesmeleri_ogren(
        sozcukler: &[(Vec<String>, usize)],
        birimler: &mut Vec<String>,
        sozluk_boyutu: usize,
    ) -> Vec<(String, String)> {
        // Aynı metin farklı çiftlerden oluşabilir ("ab"+"c", "a"+"bc"): tek numara alır.
        fn numara(
            ad: &str,
            adlar: &mut Vec<String>,
            numaralar: &mut HashMap<String, usize>,
        ) -> usize {
            if let Some(&no) = numaralar.get(ad) {
                return no;
            }
            adlar.push(ad.to_string());
            numaralar.insert(ad.to_string(), adlar.len() - 1);
            adlar.len() - 1
        }
        let mut adlar: Vec<String> = Vec::new();
        let mut numaralar: HashMap<String, usize> = HashMap::new();
        let mut diziler: Vec<Vec<usize>> = sozcukler
            .iter()
            .map(|(parcalar, _)| {
                parcalar
                    .iter()
                    .map(|p| numara(p, &mut adlar, &mut numaralar))
                    .collect()
            })
            .collect();

        // Çift → toplam sıklık ve çifti içeren (ya da bir ara içermiş) sözcükler
        let mut ciftler: HashMap<(usize, usize), usize> = HashMap::new();
        let mut yerler: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
        for (si, dizi) in diziler.iter().enumerate() {
            for w in dizi.windows(2) {
                *ciftler.entry((w[0], w[1])).or_insert(0) += sozcukler[si].1;
                yerler.entry((w[0], w[1])).or_default().push(si);
            }
        }

        let mut birlesmeler = Vec::new();
        while birimler.len() < sozluk_boyutu {
            // En sık çift; eşitlikte sözlük sırası (deterministik)
            let Some((&(a, b), &n)) = ciftler.iter().max_by(|(c1, n1), (c2, n2)| {
                n1.cmp(n2)
                    .then_with(|| (&adlar[c2.0], &adlar[c2.1]).cmp(&(&adlar[c1.0], &adlar[c1.1])))
            }) else {
                break;
            };
            if n < 2 {
                break; // tek seferlik birleştirmeler genellemez
            }
            let yeni_ad = format!("{}{}", adlar[a], adlar[b]);
            birlesmeler.push((adlar[a].clone(), adlar[b].clone()));
            let yeni = numara(&yeni_ad, &mut adlar, &mut numaralar);
            birimler.push(yeni_ad);

            let mut etkilenen = yerler.remove(&(a, b)).unwrap_or_default();
            etkilenen.sort_unstable();
            etkilenen.dedup();
            for si in etkilenen {
                let eski = &diziler[si];
                let mut dizi = Vec::with_capacity(eski.len());
                let mut i = 0;
                while i < eski.len() {
                    if i + 1 < eski.len() && eski[i] == a && eski[i + 1] == b {
                        dizi.push(yeni);
                        i += 2;
                    } else {
                        dizi.push(eski[i]);
                        i += 1;
                    }
                }
                if dizi.len() == eski.len() {
                    continue; // çift bu sözcükte daha önceki bir birleşmeyle kaybolmuş
                }
                let siklik = sozcukler[si].1;
                for w in eski.windows(2) {
                    let cift = (w[0], w[1]);
                    if let Some(sayi) = ciftler.get_mut(&cift) {
                        *sayi -= siklik;
                        if *sayi == 0 {
                            ciftler.remove(&cift);
                        }
                    }
                }
                for w in dizi.windows(2) {
                    *ciftler.entry((w[0], w[1])).or_insert(0) += siklik;
                    if w[0] == yeni || w[1] == yeni {
                        yerler.entry((w[0], w[1])).or_default().push(si);
                    }
                }
                diziler[si] = dizi;
            }
        }
        birlesmeler
    }

    /// JSON'dan yüklendikten sonra arama tablolarını yeniden kurar.
    fn dizinleri_kur(&mut self) {
        self.kimlik = self
            .birimler
            .iter()
            .enumerate()
            .map(|(i, b)| (b.clone(), i))
            .collect();
        self.oncelik = self
            .birlesmeler
            .iter()
            .enumerate()
            .map(|(i, c)| (c.clone(), i))
            .collect();
    }

    fn karakterler(sozcuk: &str) -> Vec<String> {
        sozcuk
            .chars()
            .enumerate()
            .map(|(i, c)| {
                if i == 0 {
                    format!("{SOZCUK_BASI}{c}")
                } else {
                    c.to_string()
                }
            })
            .collect()
    }

    fn birlestir(parcalar: &mut Vec<String>, a: &str, b: &str, yeni: &str) {
        let mut i = 0;
        while i + 1 < parcalar.len() {
            if parcalar[i] == a && parcalar[i + 1] == b {
                parcalar[i] = yeni.to_string();
                parcalar.remove(i + 1);
            } else {
                i += 1;
            }
        }
    }

    /// Sözlükteki birim sayısı (gömme katmanının `kelime` parametresi).
    pub fn sozluk_boyutu(&self) -> usize {
        self.birimler.len()
    }

    /// Metni alt-sözcük birimlerine böler.
    pub fn parcala(&self, metin: &str) -> Vec<String> {
        let mut sonuc = Vec::new();
        for sozcuk in sozcuklere_ayir(metin) {
            let mut parcalar = Self::karakterler(&sozcuk);
            // En yüksek öncelikli (en erken öğrenilen) çifti tekrar tekrar birleştir
            loop {
                let en_iyi = parcalar
                    .windows(2)
                    .enumerate()
                    .filter_map(|(i, w)| {
                        self.oncelik
                            .get(&(w[0].clone(), w[1].clone()))
                            .map(|&r| (r, i))
                    })
                    .min();
                let Some((sira, _)) = en_iyi else { break };
                let (a, b) = self.birlesmeler[sira].clone();
                let yeni = format!("{a}{b}");
                Self::birlestir(&mut parcalar, &a, &b, &yeni);
            }
            sonuc.extend(parcalar);
        }
        sonuc
    }

    /// Metni kimlik dizisine çevirir. Sözlükte olmayan karakterler `1` olur.
    pub fn kodla(&self, metin: &str) -> Vec<usize> {
        self.parcala(metin)
            .iter()
            .map(|p| self.kimlik.get(p).copied().unwrap_or(1))
            .collect()
    }

    /// Kodlar; `uzunluk`'tan uzunsa sondan keser, kısaysa **soldan** `0` ile
    /// doldurur. Soldan dolgu, son gizli durumu kullanan RNN/LSTM katmanlarında
    /// gerçek belirteçlerin sona yakın kalmasını sağlar (dolgu adımları bilgiyi
    /// silmez).
    pub fn kodla_sabit(&self, metin: &str, uzunluk: usize) -> Vec<usize> {
        let mut k = self.kodla(metin);
        k.truncate(uzunluk);
        let mut sonuc = vec![0; uzunluk - k.len()];
        sonuc.extend(k);
        sonuc
    }

    /// Kimlik dizisini metne geri çevirir (dolgu atlanır).
    pub fn coz(&self, kimlikler: &[usize]) -> String {
        let mut s = String::new();
        for &k in kimlikler {
            if k == 0 {
                continue;
            }
            match self.birimler.get(k) {
                Some(b) => s.push_str(b),
                None => s.push_str(BILINMEYEN),
            }
        }
        s.replace(SOZCUK_BASI, " ").trim_start().to_string()
    }

    pub fn json(&self) -> Result<String> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    pub fn json_den(icerik: &str) -> Result<Self> {
        let mut tok: Self = serde_json::from_str(icerik)?;
        if tok.birimler.first().map(String::as_str) != Some(DOLGU)
            || tok.birimler.get(1).map(String::as_str) != Some(BILINMEYEN)
        {
            return Err(TurkError::DeserializationError(
                "Tokenizer sözlüğü <dolgu> ve <bilinmeyen> ile başlamalı".into(),
            ));
        }
        tok.dizinleri_kur();
        Ok(tok)
    }
}

/// Basit CSV ayrıştırıcı: virgülle ayrılmış, çift tırnaklı alanları ve `""`
/// kaçışını destekler. Tırnak içindeki satır sonlarına izin verir.
pub fn csv_ayristir(icerik: &str) -> Vec<Vec<String>> {
    csv_ayristir_ic(icerik).0
}

/// [`csv_ayristir`] gibi, ama dosya sonuna kadar kapanmayan bir tırnağı
/// başladığı satır numarasıyla (1 tabanlı) hata olarak bildirir. Aksi halde
/// dosyanın geri kalanı tek alana yutulur ve hata yanlış yerde, "sütun eksik"
/// diye çıkar.
pub fn csv_ayristir_denetli(icerik: &str) -> crate::error::Result<Vec<Vec<String>>> {
    match csv_ayristir_ic(icerik) {
        (satirlar, None) => Ok(satirlar),
        (_, Some(satir_no)) => Err(crate::error::TurkError::DataError(format!(
            "{satir_no}. satırda açılan çift tırnak (\") kapanmamış"
        ))),
    }
}

fn csv_ayristir_ic(icerik: &str) -> (Vec<Vec<String>>, Option<usize>) {
    let mut satirlar = Vec::new();
    let mut satir = Vec::new();
    let mut alan = String::new();
    let mut tirnakta = false;
    let mut satir_no = 1usize;
    let mut tirnak_satiri = 0usize;
    let mut chars = icerik.trim_start_matches('\u{feff}').chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\n' {
            satir_no += 1;
        }
        if tirnakta {
            if c == '"' {
                if chars.peek() == Some(&'"') {
                    alan.push('"');
                    chars.next();
                } else {
                    tirnakta = false;
                }
            } else {
                alan.push(c);
            }
            continue;
        }
        match c {
            '"' => {
                tirnakta = true;
                tirnak_satiri = satir_no;
            }
            ',' => satir.push(std::mem::take(&mut alan)),
            '\r' => {}
            '\n' => {
                satir.push(std::mem::take(&mut alan));
                if !(satir.len() == 1 && satir[0].trim().is_empty()) {
                    satirlar.push(std::mem::take(&mut satir));
                } else {
                    satir.clear();
                }
            }
            _ => alan.push(c),
        }
    }
    if !alan.is_empty() || !satir.is_empty() {
        satir.push(alan);
        satirlar.push(satir);
    }
    (satirlar, tirnakta.then_some(tirnak_satiri))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn turkce_kucuk_harf_dogru() {
        assert_eq!(turkce_kucuk_harf("IŞIK İSTANBUL"), "ışık istanbul");
        assert_eq!(turkce_kucuk_harf("Çağrı ÖĞÜŞ"), "çağrı öğüş");
    }

    #[test]
    fn sozcuklere_ayirir() {
        assert_eq!(
            sozcuklere_ayir("Harika, değil mi?  3 kez!"),
            vec!["harika", ",", "değil", "mi", "?", "3", "kez", "!"]
        );
    }

    #[test]
    fn bpe_ekleri_ogrenir_ve_geri_cozer() {
        let metinler = [
            "evlerimizden geldik",
            "evlerden çıktık",
            "evlerimiz güzel",
            "okullarımızdan geldik",
            "okullardan çıktık",
            "okullarımız güzel",
        ];
        let tok = AltSozcukTokenizer::egit(metinler.iter().copied(), 80).unwrap();
        // Sık geçen kök ve ek birimleri öğrenilmeli
        for ek in ["ler", "imiz", "den", "dan"] {
            assert!(tok.birimler.iter().any(|b| b == ek), "'{ek}' öğrenilmedi");
        }
        for m in metinler {
            assert_eq!(tok.coz(&tok.kodla(m)), m);
        }
        // Görülmemiş çekim de parçalanabilmeli (bilinmeyen yok)
        let k = tok.kodla("evlerimizde");
        assert!(!k.contains(&1));
        assert!(k.len() < "evlerimizde".chars().count());
    }

    #[test]
    fn bilinmeyen_ve_dolgu() {
        let tok = AltSozcukTokenizer::egit(["abc abc"].iter().copied(), 20).unwrap();
        let k = tok.kodla_sabit("abc xyz", 6);
        assert_eq!(k.len(), 6);
        assert!(k.contains(&1));
        assert_eq!(k[0], 0, "soldan dolgu");
        assert_ne!(k[5], 0);
        assert_eq!(tok.kodla_sabit("abc abc abc", 2).len(), 2);
    }

    #[test]
    fn json_gidis_donus() {
        let tok = AltSozcukTokenizer::egit(["merhaba dünya merhaba"].iter().copied(), 30).unwrap();
        let geri = AltSozcukTokenizer::json_den(&tok.json().unwrap()).unwrap();
        assert_eq!(geri.kodla("merhaba"), tok.kodla("merhaba"));
    }

    /// Her adımda bütün çiftleri baştan sayan yalın BPE; hızlı sürümün ölçütü.
    fn yalin_bpe(metinler: &[&str], sozluk_boyutu: usize) -> Vec<(String, String)> {
        let mut siklik: HashMap<String, usize> = HashMap::new();
        for s in metinler.iter().flat_map(|m| sozcuklere_ayir(m)) {
            *siklik.entry(s).or_insert(0) += 1;
        }
        let mut sozcukler: Vec<(Vec<String>, usize)> = siklik
            .iter()
            .map(|(s, n)| (AltSozcukTokenizer::karakterler(s), *n))
            .collect();
        let harfler: std::collections::HashSet<String> =
            sozcukler.iter().flat_map(|(p, _)| p.clone()).collect();
        let mut birlesmeler: Vec<(String, String)> = Vec::new();
        while 2 + harfler.len() + birlesmeler.len() < sozluk_boyutu {
            let mut ciftler: HashMap<(String, String), usize> = HashMap::new();
            for (p, n) in &sozcukler {
                for w in p.windows(2) {
                    *ciftler.entry((w[0].clone(), w[1].clone())).or_insert(0) += n;
                }
            }
            let en_iyi = ciftler
                .into_iter()
                .max_by(|(c1, n1), (c2, n2)| n1.cmp(n2).then_with(|| c2.cmp(c1)));
            let Some(((a, b), 2..)) = en_iyi else { break };
            for (p, _) in &mut sozcukler {
                AltSozcukTokenizer::birlestir(p, &a, &b, &format!("{a}{b}"));
            }
            birlesmeler.push((a, b));
        }
        birlesmeler
    }

    #[test]
    fn hizli_egitim_yalin_bpe_ile_ayni() {
        let csv = include_str!("../model_zoo/duygu_lstm/duygu.csv");
        let yorumlar: Vec<&str> = csv.lines().skip(1).collect();
        // Tekrarlı harfler ve aynı metni veren farklı çiftler
        let tekrarli = [
            "aaaa aaa aa aaaaa",
            "abab ababab babab",
            "abcabc bcabca cabcab",
        ];
        for (metinler, boyut) in [(&yorumlar[..], 600), (&tekrarli[..], 60)] {
            let tok = AltSozcukTokenizer::egit(metinler.iter().copied(), boyut).unwrap();
            assert_eq!(tok.birlesmeler, yalin_bpe(metinler, boyut));
        }
    }

    #[test]
    fn egitim_deterministik() {
        let m = ["kitaplar kitaplık kitapçı", "kalemler kalemlik"];
        let a = AltSozcukTokenizer::egit(m.iter().copied(), 40).unwrap();
        let b = AltSozcukTokenizer::egit(m.iter().copied(), 40).unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn kapanmayan_tirnak_satiriyla_bildirilir() {
        let hata = csv_ayristir_denetli("metin,etiket\niyi,1\n\"kapanmayan,0\nkötü,1\n")
            .unwrap_err()
            .to_string();
        assert!(hata.contains("3. satırda"), "{hata}");
        assert!(csv_ayristir_denetli("a,b\n\"x\ny\",1\n").is_ok());
    }

    #[test]
    fn csv_tirnakli_alanlar() {
        let s = "metin,etiket\n\"Güzel, çok güzel\",1\n\"Dedi ki \"\"kötü\"\"\",0\n\n";
        let r = csv_ayristir(s);
        assert_eq!(r.len(), 3);
        assert_eq!(r[1], vec!["Güzel, çok güzel", "1"]);
        assert_eq!(r[2], vec!["Dedi ki \"kötü\"", "0"]);
    }
}
