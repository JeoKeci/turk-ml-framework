//! TÜRK otonom kod düzenleme — proje dosyalarını okuma, yazma ve enjeksiyon.

use super::guvenlik;
use super::sistem::proje_kok_dizini;
use std::path::{Path, PathBuf};

pub const MERHABA_DUNYA_RS: &str = r#"fn main() {
    println!("Merhaba dünya!");
}
"#;

/// Proje köküne göre dosya yolunu çözümler.
pub fn cozumle_yol(yol: &str) -> Result<PathBuf, String> {
    let yol = yol.trim().trim_matches('"');
    if yol.is_empty() {
        return Err("Dosya yolu boş.".into());
    }
    let kok = proje_kok_dizini();
    let hedef = Path::new(yol);
    let tam = if hedef.is_absolute() {
        hedef.to_path_buf()
    } else {
        kok.join(hedef)
    };
    Ok(tam)
}

/// Kaynak dosyasını okur.
pub fn dosya_oku(yol: &str) -> Result<String, String> {
    let path = cozumle_yol(yol)?;
    if !path.is_file() {
        return Err(format!("Dosya bulunamadı: {}", path.display()));
    }
    std::fs::read_to_string(&path).map_err(|e| format!("Okuma hatası ({}): {e}", path.display()))
}

/// Dosyaya yazar (üst dizinleri oluşturur).
///
/// Hedef çalışma kökü dışındaysa yazmaz. Var olan dosyanın önce yedeği alınır
/// (`guvenlik::yedek_al`), sonra içerik geçici dosya + `rename` ile yerine konur.
pub(crate) fn dosya_yaz(yol: &str, icerik: &str) -> Result<(), String> {
    let path = guvenlik::yazma_yolu_dogrula(&cozumle_yol(yol)?)?;
    guvenlik::yedek_al(&path)?;
    if let Some(ust) = path.parent() {
        if !ust.as_os_str().is_empty() {
            std::fs::create_dir_all(ust)
                .map_err(|e| format!("Dizin oluşturulamadı ({}): {e}", ust.display()))?;
        }
    }
    guvenlik::atomik_yaz(&path, icerik.as_bytes())
        .map_err(|e| format!("Yazma hatası ({}): {e}", path.display()))?;
    guvenlik::denetim_kaydet("yazildi", "kod_ustasi", &path.display().to_string());
    Ok(())
}

/// Çok adımlı bir işlemin (ör. refaktör) değiştirdiği dosyaların özgün hâli.
///
/// İşlem her dosyaya ilk kez yazmadan önce `kaydet` çağrılır; işlem başarısız olursa
/// `geri_al` bütün dosyaları işlem öncesi hâline döndürür (işlemin oluşturduğu dosyaları
/// siler). Geri yükleme de `dosya_yaz` gibi güvenlik katmanının yol sınırından geçer.
#[derive(Debug, Default)]
pub(crate) struct DegisiklikKaydi {
    ozgun: Vec<(PathBuf, Option<Vec<u8>>)>,
}

impl DegisiklikKaydi {
    /// Dosyanın şimdiki içeriğini (dosya yoksa yokluğunu) kaydeder. Aynı dosya ikinci kez
    /// kaydedilmez; ilk kayıt işlem öncesi hâldir.
    pub(crate) fn kaydet(&mut self, yol: &str) -> Result<(), String> {
        let tam = guvenlik::kanonik_hedef(&cozumle_yol(yol)?);
        if self.ozgun.iter().any(|(p, _)| *p == tam) {
            return Ok(());
        }
        let icerik = if tam.is_file() {
            Some(
                std::fs::read(&tam)
                    .map_err(|e| format!("Geri alma kaydı okunamadı ({}): {e}", tam.display()))?,
            )
        } else {
            None
        };
        self.ozgun.push((tam, icerik));
        Ok(())
    }

    /// Kayıtlı dosya yoksa `true`.
    pub(crate) fn bos_mu(&self) -> bool {
        self.ozgun.is_empty()
    }

    /// Kayıtlı dosyalardan biri kayıttan sonra değişti mi?
    pub(crate) fn degisti_mi(&self) -> bool {
        self.ozgun
            .iter()
            .any(|(yol, ozgun)| std::fs::read(yol).ok() != *ozgun)
    }

    /// Kaydedilen dosyaları ters sırayla işlem öncesi hâline döndürür ve geri yüklenen
    /// yolları döndürür. Bir dosya geri yüklenemezse ötekilerle devam eder; sonunda
    /// geri yüklenemeyenleri hata olarak bildirir.
    pub(crate) fn geri_al(&self) -> Result<Vec<String>, String> {
        let mut geri_yuklenen = Vec::new();
        let mut hatalar = Vec::new();
        for (yol, icerik) in self.ozgun.iter().rev() {
            let sonuc = match icerik {
                Some(bayt) => guvenlik::yazma_yolu_dogrula(yol).and_then(|p| {
                    guvenlik::atomik_yaz(&p, bayt).map_err(|e| format!("{}: {e}", p.display()))
                }),
                None if yol.exists() => guvenlik::yazma_yolu_dogrula(yol).and_then(|p| {
                    std::fs::remove_file(&p).map_err(|e| format!("{}: {e}", p.display()))
                }),
                None => Ok(()),
            };
            match sonuc {
                Ok(()) => {
                    guvenlik::denetim_kaydet(
                        "geri_alindi",
                        "kod_ustasi",
                        &yol.display().to_string(),
                    );
                    geri_yuklenen.push(yol.display().to_string());
                }
                Err(e) => {
                    guvenlik::denetim_kaydet("geri_alma_hatasi", "kod_ustasi", &e);
                    hatalar.push(e);
                }
            }
        }
        if hatalar.is_empty() {
            Ok(geri_yuklenen)
        } else {
            Err(format!(
                "{} dosya geri yüklenemedi ({}). Yedekler: {}",
                hatalar.len(),
                hatalar.join("; "),
                guvenlik::ayar().yedek_dizini.display()
            ))
        }
    }
}

/// Satır satır düzenlenen metin. Her satır kendi sonunu (`\n`, `\r\n`) korur; böylece
/// düzenleme dokunulmayan satırları değiştirmez. Eklenen satır dosyanın ilk satır sonunu alır.
pub(crate) struct SatirliMetin {
    satirlar: Vec<(String, String)>,
    satir_sonu: &'static str,
}

impl SatirliMetin {
    pub(crate) fn yeni(icerik: &str) -> Self {
        let satirlar: Vec<(String, String)> = icerik
            .split_inclusive('\n')
            .map(|s| {
                let govde = s.strip_suffix('\n').unwrap_or(s);
                let govde = if s.ends_with('\n') {
                    govde.strip_suffix('\r').unwrap_or(govde)
                } else {
                    govde
                };
                (govde.to_string(), s[govde.len()..].to_string())
            })
            .collect();
        let satir_sonu = match satirlar.first() {
            Some((_, son)) if son == "\r\n" => "\r\n",
            _ => "\n",
        };
        Self {
            satirlar,
            satir_sonu,
        }
    }

    pub(crate) fn sayi(&self) -> usize {
        self.satirlar.len()
    }

    pub(crate) fn satirlar(&self) -> impl Iterator<Item = &str> {
        self.satirlar.iter().map(|(g, _)| g.as_str())
    }

    pub(crate) fn satir_mut(&mut self, no: usize) -> Option<&mut String> {
        self.satirlar.get_mut(no).map(|(g, _)| g)
    }

    /// `no` konumuna satır ekler; sonunda satır sonu olmayan dosya öyle kalır.
    pub(crate) fn ekle(&mut self, no: usize, satir: &str) {
        let mut son = self.satir_sonu.to_string();
        if no == self.satirlar.len() {
            if let Some((_, onceki)) = self.satirlar.last_mut() {
                if onceki.is_empty() {
                    std::mem::swap(onceki, &mut son);
                }
            }
        }
        self.satirlar.insert(no, (satir.to_string(), son));
    }

    /// Koşulu sağlamayan satırları sonlarıyla birlikte siler.
    pub(crate) fn sakla(&mut self, kosul: impl Fn(&str) -> bool) {
        self.satirlar.retain(|(g, _)| kosul(g));
    }

    pub(crate) fn metin(&self) -> String {
        self.satirlar
            .iter()
            .flat_map(|(g, s)| [g.as_str(), s.as_str()])
            .collect()
    }
}

/// Hedef satır/fonksiyon bulunduktan sonra altına yeni kod enjekte eder.
pub(crate) fn kod_enjekte_et(
    yol: &str,
    hedef_satir: &str,
    yeni_kod: &str,
) -> Result<String, String> {
    let hedef_satir = hedef_satir.trim();
    if hedef_satir.is_empty() {
        return Err("Enjeksiyon hedefi boş.".into());
    }

    let icerik = dosya_oku(yol)?;
    let hedef_kucuk = hedef_satir.to_lowercase();
    let mut metin = SatirliMetin::yeni(&icerik);

    let idx = metin
        .satirlar()
        .position(|l| l.to_lowercase().contains(&hedef_kucuk))
        .ok_or_else(|| format!("Hedef bulunamadı: '{hedef_satir}'"))?;

    for (i, kod_satir) in yeni_kod.lines().enumerate() {
        metin.ekle(idx + 1 + i, kod_satir);
    }

    dosya_yaz(yol, &metin.metin())?;

    Ok(format!(
        "▸ [KOD] enjekte edildi: {yol} (satır {} sonrası, {} satır eklendi)",
        idx + 1,
        yeni_kod.lines().count()
    ))
}

/// Kod yazma aracı — dosya oluşturur veya üzerine yazar.
pub(crate) fn kod_yaz_uygula(
    yol: &str,
    icerik: &str,
    enjekte_hedef: Option<&str>,
) -> Result<String, String> {
    if let Some(hedef) = enjekte_hedef.filter(|h| !h.trim().is_empty()) {
        return kod_enjekte_et(yol, hedef, icerik);
    }

    let path = cozumle_yol(yol)?;
    let vardi = path.is_file();
    dosya_yaz(yol, icerik)?;
    let karakter = icerik.chars().count();
    if vardi {
        Ok(format!(
            "▸ [KOD] dosya güncellendi: {yol} ({karakter} karakter)\n\
             ✓ [KOD] kod_ustasi yazma tamamlandı"
        ))
    } else {
        Ok(format!(
            "▸ [KOD] yeni dosya oluşturuldu: {yol} ({karakter} karakter)\n\
             ✓ [KOD] kod_ustasi yazma tamamlandı"
        ))
    }
}

/// Doğal dil girdisinden Rust dosya yolu çıkarır.
pub fn rs_yol_ayikla(metin: &str) -> Option<String> {
    if let Some(start) = metin.find('"') {
        if let Some(end) = metin[start + 1..].find('"') {
            let y = &metin[start + 1..start + 1 + end];
            if y.contains(".rs") {
                return Some(y.to_string());
            }
        }
    }
    for parca in metin.split_whitespace() {
        let temiz = parca.trim_matches(|c: char| c == ',' || c == '.' || c == ';');
        if temiz.contains(".rs") {
            return Some(temiz.to_string());
        }
        if (temiz.contains('/') || temiz.contains('\\'))
            && (temiz.ends_with(".rs") || !temiz.contains('.'))
        {
            continue;
        }
    }
    None
}

/// Merhaba dünya veya benzeri istekler için varsayılan içerik.
pub fn varsayilan_rust_icerik(metin: &str) -> Option<String> {
    let k = crate::otomasyon::guvenlik::kucuk_harf(metin);
    if (k.contains("merhaba") && (k.contains("dünya") || k.contains("dunya")))
        || k.contains("hello world")
    {
        return Some(MERHABA_DUNYA_RS.to_string());
    }
    if k.contains("rust dosya") || k.contains(".rs") {
        return Some(MERHABA_DUNYA_RS.to_string());
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn test_kod_enjekte_et() {
        let tmp = guvenlik::test_ortami().join("turk_kod_test.rs");
        let _ = fs::write(&tmp, "fn main() {\n}\n");
        let yol = tmp.to_string_lossy();
        let sonuc = kod_enjekte_et(&yol, "fn main", "    println!(\"test\");");
        assert!(sonuc.is_ok(), "{sonuc:?}");
        let icerik = fs::read_to_string(&tmp).unwrap();
        assert!(icerik.contains("println!(\"test\")"));
        let _ = fs::remove_file(tmp);
    }

    #[test]
    fn enjeksiyon_satir_sonlarini_korur() {
        let tmp = guvenlik::test_ortami().join("turk_crlf_test.rs");
        let yol = tmp.to_string_lossy();
        for (once, sonra) in [
            ("fn a() {\r\n}\r\n", "fn a() {\r\n    x;\r\n    y;\r\n}\r\n"),
            // Karışık dosyada dokunulmayan satırlar olduğu gibi kalır
            (
                "fn a() {\r\n}\nson\r\n",
                "fn a() {\r\n    x;\r\n    y;\r\n}\nson\r\n",
            ),
            ("fn a() {", "fn a() {\n    x;\n    y;"),
        ] {
            fs::write(&tmp, once).unwrap();
            kod_enjekte_et(&yol, "fn a", "    x;\n    y;").unwrap();
            assert_eq!(fs::read_to_string(&tmp).unwrap(), sonra);
        }
    }

    #[test]
    fn kod_yazma_once_yedek_alir() {
        let kok = guvenlik::test_ortami();
        let tmp = kok.join("yedekli_kod.rs");
        fs::write(&tmp, "fn eski() {}\n").unwrap();
        kod_yaz_uygula(&tmp.to_string_lossy(), "fn yeni() {}\n", None).unwrap();
        assert_eq!(fs::read_to_string(&tmp).unwrap(), "fn yeni() {}\n");
        let yedek_var = fs::read_dir(guvenlik::ayar().yedek_dizini)
            .unwrap()
            .flatten()
            .any(|g| {
                g.file_name().to_string_lossy().ends_with("_yedekli_kod.rs")
                    && fs::read_to_string(g.path()).unwrap() == "fn eski() {}\n"
            });
        assert!(yedek_var);
    }

    #[test]
    fn degisiklik_kaydi_ozgun_hale_dondurur() {
        let kok = guvenlik::test_ortami();
        let var_olan = kok.join("kayit_var_olan.rs");
        let yeni = kok.join("kayit_yeni.rs");
        fs::write(&var_olan, "fn ozgun() {}\n").unwrap();
        let _ = fs::remove_file(&yeni);

        let mut kayit = DegisiklikKaydi::default();
        assert!(kayit.bos_mu());
        kayit.kaydet(&var_olan.to_string_lossy()).unwrap();
        dosya_yaz(&var_olan.to_string_lossy(), "fn ara() {}\n").unwrap();
        // İkinci kayıt ilk (özgün) hâli ezmez.
        kayit.kaydet(&var_olan.to_string_lossy()).unwrap();
        dosya_yaz(&var_olan.to_string_lossy(), "fn son() {}\n").unwrap();
        kayit.kaydet(&yeni.to_string_lossy()).unwrap();
        dosya_yaz(&yeni.to_string_lossy(), "fn yeni() {}\n").unwrap();

        let geri = kayit.geri_al().unwrap();
        assert_eq!(geri.len(), 2);
        assert_eq!(fs::read_to_string(&var_olan).unwrap(), "fn ozgun() {}\n");
        assert!(!yeni.exists(), "işlemin oluşturduğu dosya silinmeli");
    }

    #[test]
    fn kod_yazma_kok_disina_yazmaz() {
        guvenlik::test_ortami();
        let disari = guvenlik::test_ortami().join("../turk_kok_disi_deneme.rs");
        assert!(dosya_yaz(&disari.to_string_lossy(), "x").is_err());
        assert!(!disari.exists());
    }
}
