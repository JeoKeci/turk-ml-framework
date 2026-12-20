//! Onay penceresinin içeriği: her adımın özeti ve kısaltılmamış tam metni.
//!
//! Arayüzden bağımsızdır; pencere bu yapıyı çizer, testler de doğrudan bunu denetler.
//! Tam metin hiçbir zaman kısaltılmaz. Çok uzun içerikte pencerenin donmaması için arayüz
//! metni [`satirlara_bol`] ile sabit genişlikte satırlara böler ve yalnız görünen satırları çizer.

/// Onay penceresindeki tek adım.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OnayAdimi {
    /// Adımın tek satırlık özeti (zincirde «1. …» diye numaralı).
    pub ozet: String,
    /// Özette görünmeyen tam metin (kabuk komutu, yazılacak içerik); görünmez karakterler
    /// [`gorunur_metin`] ile işaretlenmiş hâlde.
    pub tam_metin: Option<TamMetin>,
}

/// Bir adımın tam metni ve onu okumayı kolaylaştıran sayılar.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TamMetin {
    /// Görünür hâle getirilmiş metin (bkz. [`gorunur_metin`]).
    pub metin: String,
    /// Özgün metnin satır sayısı.
    pub satir: usize,
    /// Özgün metnin karakter sayısı.
    pub karakter: usize,
    /// Özgün metinde görünmez ya da yazı yönünü değiştiren karakter vardı.
    pub gizli_karakter: bool,
}

impl TamMetin {
    pub fn yeni(ozgun: &str) -> Self {
        let (metin, gizli_karakter) = gorunur_metin(ozgun);
        Self {
            metin,
            satir: ozgun.lines().count().max(1),
            karakter: ozgun.chars().count(),
            gizli_karakter,
        }
    }

    /// Tam metnin üstündeki başlık: «2. adımın tam metni · 40 satır · 1.234 karakter».
    pub fn baslik(&self, adim_no: Option<usize>) -> String {
        let ad = match adim_no {
            Some(n) => format!("{n}. adımın tam metni"),
            None => "Tam metin".to_string(),
        };
        format!(
            "{ad} · {} satır · {} karakter",
            binlik(self.satir),
            binlik(self.karakter)
        )
    }
}

/// Onay penceresinin tamamı.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct OnayPenceresi {
    pub adimlar: Vec<OnayAdimi>,
    /// Zincir mi (adım numaraları başlıklarda gösterilir)?
    pub zincir: bool,
    /// Dosya yazan adım varsa: «Dosya araçları yalnız şu klasörlere yazar: …».
    pub kok_notu: Option<String>,
}

impl OnayPenceresi {
    /// Pencerenin düz metin hâli (testler ve kayıt için): özet, altında tam metin başlığı ve
    /// metin, en sonda kök notu.
    pub fn satirlar(&self) -> Vec<String> {
        let mut v = Vec::new();
        for (i, a) in self.adimlar.iter().enumerate() {
            v.push(a.ozet.clone());
            if let Some(t) = &a.tam_metin {
                let no = self.zincir.then_some(i + 1);
                v.push(format!("── {} ──\n{}", t.baslik(no), t.metin));
            }
        }
        v.extend(self.kok_notu.clone());
        v
    }

    /// Tam metni olan adım sayısı.
    pub fn tam_metinli_adim(&self) -> usize {
        self.adimlar
            .iter()
            .filter(|a| a.tam_metin.is_some())
            .count()
    }
}

/// Görünmeyen ya da metni olduğundan farklı gösterebilecek karakterleri `‹U+XXXX›` biçiminde
/// görünür yapar; satır başı (`\r`) `␍`, sekme dört boşluk olur. Yazı yönünü tersine çeviren
/// karakterler (ör. U+202E) bir komutun ekranda zararsız görünmesini sağlayabilir; onay
/// penceresinde bunlar her zaman açıkça gösterilir. İkinci değer, böyle bir karakter
/// bulunduysa `true` olur (sekme ve satır sonu sayılmaz).
pub fn gorunur_metin(m: &str) -> (String, bool) {
    let mut cikti = String::with_capacity(m.len());
    let mut gizli = false;
    for c in m.chars() {
        match c {
            '\n' => cikti.push('\n'),
            '\t' => cikti.push_str("    "),
            '\r' => {
                gizli = true;
                cikti.push('␍');
            }
            c if gizli_karakter_mi(c) => {
                gizli = true;
                cikti.push_str(&format!("‹U+{:04X}›", c as u32));
            }
            c => cikti.push(c),
        }
    }
    (cikti, gizli)
}

/// Metinde [`gorunur_metin`]'in işaretleyeceği bir karakter (satır başı, görünmez ya da yön
/// değiştiren karakter) var mı?
pub fn gizli_karakter_var(m: &str) -> bool {
    m.chars()
        .any(|c| c == '\r' || (c != '\n' && c != '\t' && gizli_karakter_mi(c)))
}

/// Denetim karakterleri ve Unicode'un «Default_Ignorable_Code_Point» kümesi: çizilmeyen,
/// yazı yönünü değiştiren ya da harfleri birleştiren karakterler. Bunlar bir komutun ekranda
/// olduğundan farklı görünmesini sağlayabilir (ör. `r\u{034F}m` → «rm»).
fn gizli_karakter_mi(c: char) -> bool {
    c.is_control()
        || matches!(
            c,
            '\u{00AD}'                    // yumuşak tire
            | '\u{034F}'                  // birleştirici grafem bağlayıcı
            | '\u{061C}'                  // Arapça harf işareti (yön)
            | '\u{115F}' | '\u{1160}'     // Hangul dolgu
            | '\u{17B4}' | '\u{17B5}'     // Kmer ünlü doğal
            | '\u{180B}'..='\u{180F}'     // Moğolca serbest değişke seçiciler, ünlü ayırıcı
            | '\u{200B}'..='\u{200F}'     // sıfır genişlik, LRM/RLM
            | '\u{202A}'..='\u{202E}'     // yön gömme / geçersiz kılma
            | '\u{2060}'..='\u{206F}'     // kelime birleştirici, görünmez işleçler, yön yalıtma
            | '\u{3164}'                  // Hangul dolgu
            | '\u{FE00}'..='\u{FE0F}'     // değişke seçiciler
            | '\u{FEFF}'                  // BOM / sıfır genişlik bölünmez boşluk
            | '\u{FFA0}'                  // yarım genişlik Hangul dolgu
            | '\u{FFF0}'..='\u{FFFB}'     // atanmamış özel alan, ara metin işaretleri
            | '\u{1BCA0}'..='\u{1BCA3}'   // stenografi biçim denetimleri
            | '\u{1D173}'..='\u{1D17A}'   // müzik biçim denetimleri
            | '\u{E0000}'..='\u{E0FFF}'   // etiketler ve değişke seçici eki
        )
}

/// Metni en fazla `sutun` karakterlik satırlara böler: önce satır sonlarından, sonra uzun
/// satırları sabit genişlikte. Hiçbir karakter atılmaz; parçalar art arda eklendiğinde
/// (satır sonları hariç) özgün metin elde edilir. Eş aralıklı yazıyla birlikte her parça
/// pencerede tam bir satır kaplar, böylece yalnız görünen satırlar çizilebilir.
pub fn satirlara_bol(metin: &str, sutun: usize) -> Vec<String> {
    let sutun = sutun.max(1);
    let mut v = Vec::new();
    for satir in metin.split('\n') {
        if satir.is_empty() {
            v.push(String::new());
            continue;
        }
        let mut parca = String::new();
        let mut n = 0;
        for birim in birimler(satir) {
            let uzunluk = birim.chars().count();
            // İşaret (‹U+202E›) bölünmez: sığmıyorsa sonraki satıra geçer. Tek karakterler
            // ve satıra hiç sığmayan işaret karakter karakter bölünür.
            if uzunluk > 1 && n > 0 && n + uzunluk > sutun && uzunluk <= sutun {
                v.push(std::mem::take(&mut parca));
                n = 0;
            }
            for c in birim.chars() {
                if n == sutun {
                    v.push(std::mem::take(&mut parca));
                    n = 0;
                }
                parca.push(c);
                n += 1;
            }
        }
        v.push(parca);
    }
    v
}

/// Satırı birimlere ayırır: her işaret (‹U+XXXX›) bir birim, diğer her karakter bir birim.
fn birimler(satir: &str) -> impl Iterator<Item = &str> {
    let isaretler = isaret_araliklari(satir);
    let mut i = 0;
    let mut k = 0;
    std::iter::from_fn(move || {
        if i >= satir.len() {
            return None;
        }
        if let Some(a) = isaretler.get(k).filter(|a| a.start == i) {
            k += 1;
            i = a.end;
            return Some(&satir[a.clone()]);
        }
        let c = satir[i..].chars().next()?;
        let b = &satir[i..i + c.len_utf8()];
        i += c.len_utf8();
        Some(b)
    })
}

/// Satırdaki gizli karakter işaretlerinin (‹U+XXXX›) bayt aralıkları; arayüz bunları uyarı
/// rengiyle çizer.
pub fn isaret_araliklari(satir: &str) -> Vec<std::ops::Range<usize>> {
    let mut v = Vec::new();
    let mut i = 0;
    while let Some(bas) = satir[i..].find("‹U+").map(|b| b + i) {
        let govde = bas + "‹U+".len();
        let hex = satir[govde..]
            .chars()
            .take_while(|c| c.is_ascii_hexdigit())
            .count();
        let son = govde + hex;
        if (4..=6).contains(&hex) && satir[son..].starts_with('›') {
            let bitis = son + '›'.len_utf8();
            v.push(bas..bitis);
            i = bitis;
        } else {
            i = govde;
        }
    }
    v
}

/// 1234567 → «1.234.567».
fn binlik(n: usize) -> String {
    let s = n.to_string();
    let mut v = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            v.push('.');
        }
        v.push(c);
    }
    v
}

/// Onay penceresini görsel denemek için örnek işlemler: `zincir` (birden fazla dosya yazan,
/// kabuk komutu ve Vekil adımı içeren otonom zincir) ya da `uzun` (çok uzun komut, binlerce
/// satırlık dosya, satır sonu olmayan 2 MB içerik). Yalnız önizleme ve testler içindir.
pub fn ornek_islem(tur: &str) -> Option<super::BekleyenIslem> {
    use super::{BekleyenIslem, ZincirAdimi};
    use crate::otomasyon::araclar::AracKomut;
    fn adim(etiket: &str, arac: Option<AracKomut>, vekil: bool) -> ZincirAdimi {
        ZincirAdimi {
            etiket: etiket.into(),
            aciklama: etiket.into(),
            yol: None,
            arac,
            vekil_temizlik: vekil,
            adaylar: Vec::new(),
        }
    }
    let plan = match tur {
        "zincir" => vec![
            adim(
                "plan_yaz",
                Some(AracKomut::DosyaYaz {
                    yol: "notlar/plan.md".into(),
                    icerik: (1..=40)
                        .map(|i| format!("- [ ] Görev {i}: veri kümesini temizle ve doğrula"))
                        .collect::<Vec<_>>()
                        .join("\n"),
                }),
                false,
            ),
            adim(
                "kod_yaz",
                Some(AracKomut::KodYaz {
                    yol: "src/ozellik.rs".into(),
                    icerik: "pub fn topla(a: i32, b: i32) -> i32 {\n    a + b\n}\n".into(),
                    enjekte_hedef: None,
                }),
                false,
            ),
            adim("vekil_temizle", None, true),
            adim(
                "komut",
                Some(AracKomut::TerminalKomut {
                    komut: format!(
                        "cargo test --workspace -- --nocapture {} && echo tamam \u{202E}fr- mr\u{202C}",
                        "--test-threads=1 ".repeat(14)
                    ),
                }),
                false,
            ),
            adim(
                "derle",
                Some(AracKomut::OtonomDerle {
                    yol: ".".into(),
                    uyarilari_temizle: false,
                }),
                false,
            ),
        ],
        "uzun" => vec![
            adim(
                "komut",
                Some(AracKomut::TerminalKomut {
                    komut: format!(
                        "powershell -Command \"{}\"; Remove-Item -Recurse gizli",
                        "Write-Output 'adım'; ".repeat(250)
                    ),
                }),
                false,
            ),
            adim(
                "buyuk_dosya",
                Some(AracKomut::DosyaYaz {
                    yol: "veri/buyuk.csv".into(),
                    icerik: (1..=20_000)
                        .map(|i| format!("{i},örnek,{}", i * 7 % 13))
                        .collect::<Vec<_>>()
                        .join("\n"),
                }),
                false,
            ),
            adim(
                "tek_satir",
                Some(AracKomut::DosyaOlustur {
                    yol: "veri/model.b64".into(),
                    icerik: "QUJD".repeat(500_000),
                }),
                false,
            ),
        ],
        _ => return None,
    };
    Some(BekleyenIslem::Zincir {
        girdi: format!("önizleme: {tur}"),
        plan,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gorunur_metin_yon_ve_gorunmez_karakterleri_isaretler() {
        let (m, gizli) = gorunur_metin("echo güvenli\u{202E}fr- mr\u{202C}");
        assert!(gizli);
        assert_eq!(m, "echo güvenli‹U+202E›fr- mr‹U+202C›");

        let (m, gizli) = gorunur_metin("a\u{200B}b\rc\u{1b}[2Kd\u{FEFF}");
        assert!(gizli);
        assert_eq!(m, "a‹U+200B›b␍c‹U+001B›[2Kd‹U+FEFF›");

        let (m, gizli) = gorunur_metin("satır 1\n\tsatır 2 — çğışöü 🚀");
        assert!(!gizli);
        assert!(!gizli_karakter_var("satır 1\n\tsatır 2 — çğışöü 🚀"));
        assert!(gizli_karakter_var("ls\u{200B}"));
        assert!(gizli_karakter_var("ls\r"));
        // Default_Ignorable_Code_Point örnekleri: hiçbiri işaretsiz geçmez.
        for c in [
            '\u{034F}',
            '\u{17B4}',
            '\u{180B}',
            '\u{2065}',
            '\u{FE0F}',
            '\u{FFA0}',
            '\u{1BCA0}',
            '\u{1D173}',
            '\u{E0100}',
        ] {
            let m = format!("r{c}m");
            assert!(gizli_karakter_var(&m), "U+{:04X}", c as u32);
            assert_eq!(gorunur_metin(&m).0, format!("r‹U+{:04X}›m", c as u32));
        }
        assert_eq!(m, "satır 1\n    satır 2 — çğışöü 🚀");
    }

    #[test]
    fn satirlara_bol_karakter_kaybetmez() {
        let uzun = "x".repeat(25);
        let metin = format!("kısa\n\n{uzun}\nçğış");
        let v = satirlara_bol(&metin, 10);
        assert_eq!(
            v,
            vec!["kısa", "", "xxxxxxxxxx", "xxxxxxxxxx", "xxxxx", "çğış"]
        );
        assert!(v.iter().all(|s| s.chars().count() <= 10));
        assert_eq!(v.concat(), metin.replace('\n', ""));
        assert_eq!(satirlara_bol("", 10), vec![String::new()]);
        assert_eq!(satirlara_bol("abc", 0).len(), 3);
    }

    #[test]
    fn isaret_satir_sonunda_bolunmez_ve_bulunur() {
        let (m, _) = gorunur_metin("abcdef\u{202E}gh");
        assert_eq!(m, "abcdef‹U+202E›gh");
        assert_eq!(isaret_araliklari(&m), vec![6..m.len() - 2]);
        // 10 sütunda işaret (8 karakter) bölünmez, sonraki satıra geçer.
        let v = satirlara_bol(&m, 10);
        assert_eq!(v, vec!["abcdef", "‹U+202E›gh"]);
        assert_eq!(v.concat(), m);
        // Satıra hiç sığmıyorsa yine karakter kaybı olmadan bölünür.
        assert_eq!(satirlara_bol(&m, 4).concat(), m);
        // Eksik ya da biçimsiz işaret aralık sayılmaz.
        assert!(isaret_araliklari("‹U+12› ‹U+XYZW› ‹U+202E").is_empty());
        assert_eq!(isaret_araliklari("‹U+1F600›").len(), 1);
    }

    #[test]
    fn satirlara_bol_cok_buyuk_icerik() {
        // 2 MB, satır sonu olmayan tek satır (ör. base64): parçalar sınırı aşmaz.
        let buyuk = "QUJD".repeat(500_000);
        let v = satirlara_bol(&buyuk, 80);
        assert_eq!(v.len(), 25_000);
        assert!(v.iter().all(|s| s.chars().count() == 80));
        assert_eq!(v.concat(), buyuk);
    }

    /// Çok uzun komut, binlerce satırlık dosya ve satır sonu olmayan 2 MB içerik: tam metin
    /// hiç kısaltılmaz; komutun sonu (ör. silme) da pencerede yer alır.
    #[test]
    fn cok_uzun_icerik_kisaltilmaz() {
        crate::otomasyon::guvenlik::test_ortami();
        let p = ornek_islem("uzun").unwrap().onay_penceresi();
        assert_eq!(p.adimlar.len(), 3);
        let komut = p.adimlar[0].tam_metin.as_ref().unwrap();
        assert!(komut.karakter > 5_000);
        assert!(komut.metin.ends_with("Remove-Item -Recurse gizli"));
        assert!(!p.adimlar[0].ozet.contains("Remove-Item"));
        let csv = p.adimlar[1].tam_metin.as_ref().unwrap();
        assert_eq!(csv.satir, 20_000);
        assert!(csv
            .metin
            .ends_with(&format!("20000,örnek,{}", 20_000 * 7 % 13)));
        let b64 = p.adimlar[2].tam_metin.as_ref().unwrap();
        assert_eq!((b64.satir, b64.karakter), (1, 2_000_000));
        assert_eq!(b64.metin.len(), 2_000_000);
        // Pencere genişliğinde bölününce satır sayısı sınırlı, her satır sütuna sığar.
        let satir = satirlara_bol(&b64.metin, 72);
        assert_eq!(satir.len(), 2_000_000usize.div_ceil(72));
        assert!(satir.iter().all(|s| s.chars().count() <= 72));
    }

    #[test]
    fn ornek_zincir_gizli_karakteri_isaretler() {
        crate::otomasyon::guvenlik::test_ortami();
        let p = ornek_islem("zincir").unwrap().onay_penceresi();
        assert_eq!(p.adimlar.len(), 5);
        assert!(p.adimlar[2].ozet.starts_with("3. Vekil"));
        let komut = p.adimlar[3].tam_metin.as_ref().unwrap();
        assert!(komut.gizli_karakter && komut.metin.contains("‹U+202E›"));
        assert!(ornek_islem("yok").is_none());
    }

    #[test]
    fn baslik_sayilari_binlik_ayirir() {
        let t = TamMetin::yeni(&"a\n".repeat(1500));
        assert_eq!(t.satir, 1500);
        assert_eq!(t.karakter, 3000);
        assert_eq!(
            t.baslik(Some(2)),
            "2. adımın tam metni · 1.500 satır · 3.000 karakter"
        );
        assert_eq!(t.baslik(None), "Tam metin · 1.500 satır · 3.000 karakter");
        assert_eq!(binlik(1_234_567), "1.234.567");
        assert_eq!(binlik(999), "999");
    }
}
