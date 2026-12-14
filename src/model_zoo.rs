//! TÜRK Model Zoo — hazır model şablonları ve indirme.
//!
//! `model_zoo/manifest.json` içindeki modeller depo kökünden veya
//! `TURK_ZOO_DIR` ortam değişkeninden okunur.

use crate::error::{Result, TurkError};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

const MANIFEST_JSON: &str = include_str!("../model_zoo/manifest.json");

/// Model Zoo dosyaları ikilinin içine gömülüdür: `pip install turk-ml` ya da
/// `cargo install turk-ml` ile kurulan `turk`, depo olmadan da modelleri indirebilir.
/// Manifest'teki her `turk_dosya`, `veri` ve `agirlik` burada olmalıdır
/// (`tests::manifest_gecerli` denetler).
const GOMULU_DOSYALAR: &[(&str, &[u8])] = &[
    (
        "xor/model.turk",
        include_bytes!("../model_zoo/xor/model.turk"),
    ),
    (
        "xor/xor_data.csv",
        include_bytes!("../model_zoo/xor/xor_data.csv"),
    ),
    (
        "mnist_mlp/model.turk",
        include_bytes!("../model_zoo/mnist_mlp/model.turk"),
    ),
    (
        "mnist_cnn/model.turk",
        include_bytes!("../model_zoo/mnist_cnn/model.turk"),
    ),
    (
        "duygu_lstm/model.turk",
        include_bytes!("../model_zoo/duygu_lstm/model.turk"),
    ),
    (
        "duygu_lstm/duygu.csv",
        include_bytes!("../model_zoo/duygu_lstm/duygu.csv"),
    ),
];

/// `metin`i en fazla `n` karaktere kısaltır (UTF-8 güvenli).
fn kisalt(metin: &str, n: usize) -> String {
    if metin.chars().count() <= n {
        metin.to_string()
    } else {
        let mut k: String = metin.chars().take(n.saturating_sub(1)).collect();
        k.push('…');
        k
    }
}

/// Model Zoo manifest kökü
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ZooManifest {
    pub version: String,
    pub models: Vec<ZooModelMeta>,
}

/// Tek model meta verisi
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ZooModelMeta {
    pub id: String,
    pub ad: String,
    pub aciklama: String,
    pub turk_dosya: String,
    pub agirlik: Option<String>,
    pub veri: Option<String>,
    #[serde(default)]
    pub etiketler: Vec<String>,
}

/// Gömülü manifest'i yükler
pub fn manifest_yukle() -> Result<ZooManifest> {
    serde_json::from_str(MANIFEST_JSON)
        .map_err(|e| TurkError::IOError(format!("Model Zoo manifest okunamadı: {e}")))
}

/// Kaynak model_zoo dizini (TURK_ZOO_DIR ya da derleme anındaki depo).
/// Yalnızca geliştirme ve manifest denetimi için; `model_indir` gömülü dosyaları kullanır.
pub fn zoo_kok() -> PathBuf {
    if let Ok(dir) = std::env::var("TURK_ZOO_DIR") {
        return PathBuf::from(dir);
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("model_zoo")
}

/// Kullanıcı önbellek dizini (~/.turk/zoo veya ./models)
pub fn kullanici_zoo_dizini() -> PathBuf {
    if let Ok(home) = std::env::var("USERPROFILE") {
        return PathBuf::from(home).join(".turk").join("zoo");
    }
    if let Ok(home) = std::env::var("HOME") {
        return PathBuf::from(home).join(".turk").join("zoo");
    }
    PathBuf::from("models")
}

/// Model meta bilgisini id ile bulur
pub fn model_bul(id: &str) -> Result<ZooModelMeta> {
    let manifest = manifest_yukle()?;
    manifest
        .models
        .into_iter()
        .find(|m| m.id.eq_ignore_ascii_case(id))
        .ok_or_else(|| {
            TurkError::RuntimeError(format!(
                "Model Zoo'da '{id}' bulunamadı. `model_zoo()` ile listeyi görün."
            ))
        })
}

/// Model dosyalarını hedef dizine kopyalar.
///
/// `TURK_ZOO_DIR` ayarlıysa dosyalar o dizinden, değilse ikiliye gömülü kopyadan alınır.
pub fn model_indir(id: &str, hedef_kok: Option<&Path>) -> Result<PathBuf> {
    let meta = model_bul(id)?;
    let hedef = hedef_kok
        .map(Path::to_path_buf)
        .unwrap_or_else(kullanici_zoo_dizini)
        .join(&meta.id);

    // Kaynak önce doğrulanır: geçersizse önbellekteki eski kopya silinmeden hata verilir.
    let disk_kaynagi = match std::env::var("TURK_ZOO_DIR") {
        Ok(dizin) => {
            let kaynak = PathBuf::from(dizin).join(&meta.id);
            if !kaynak.is_dir() {
                return Err(TurkError::IOError(format!(
                    "Kaynak dizin yok: {}",
                    kaynak.display()
                )));
            }
            Some(kaynak)
        }
        Err(_) => None,
    };
    let onek = format!("{}/", meta.id);
    let gomulu: Vec<(&str, &[u8])> = GOMULU_DOSYALAR
        .iter()
        .filter_map(|(yol, icerik)| yol.strip_prefix(&onek).map(|ad| (ad, *icerik)))
        .collect();
    if disk_kaynagi.is_none() && gomulu.is_empty() {
        return Err(TurkError::IOError(format!(
            "'{}' için gömülü dosya yok (TURK_ZOO_DIR ile bir model_zoo dizini verin)",
            meta.id
        )));
    }

    if hedef.exists() {
        fs::remove_dir_all(&hedef)
            .map_err(|e| TurkError::IOError(format!("Eski model dizini silinemedi: {e}")))?;
    }
    fs::create_dir_all(&hedef)
        .map_err(|e| TurkError::IOError(format!("Hedef dizin oluşturulamadı: {e}")))?;

    match disk_kaynagi {
        Some(kaynak) => dizin_kopyala(&kaynak, &hedef)?,
        None => {
            for (ad, icerik) in gomulu {
                let hedef_yol = hedef.join(ad);
                fs::write(&hedef_yol, icerik).map_err(|e| {
                    TurkError::IOError(format!("Yazılamadı {}: {e}", hedef_yol.display()))
                })?;
            }
        }
    }
    Ok(hedef)
}

/// İndirilmiş modelin .turk betik yolunu döndürür (yoksa indirir)
pub fn model_script_yolu(id: &str) -> Result<PathBuf> {
    let meta = model_bul(id)?;
    let kok = kullanici_zoo_dizini().join(&meta.id);
    let script = kok.join("model.turk");
    if script.is_file() {
        return Ok(script);
    }
    let indirilen = model_indir(id, None)?;
    Ok(indirilen.join("model.turk"))
}

/// Manifesti `model_zoo/manifest.schema.json` kurallarına ve diskteki dosyalara göre
/// denetler. Dönen liste boşsa manifest geçerlidir; her öğe bir sorunu Türkçe anlatır.
///
/// CI bu denetimi testlerle çalıştırır; Model Zoo'ya model ekleyen her katkı buradan geçer.
pub fn manifest_dogrula(manifest: &ZooManifest, kok: &Path) -> Vec<String> {
    let mut sorunlar = Vec::new();
    let mut gorulen = std::collections::HashSet::new();
    let gecerli_id = |id: &str| {
        let mut c = id.chars();
        matches!(c.next(), Some('a'..='z'))
            && (2..=40).contains(&id.len())
            && id
                .chars()
                .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
    };
    for m in &manifest.models {
        let id = m.id.as_str();
        if !gecerli_id(id) {
            sorunlar.push(format!(
                "'{id}': id küçük harfle başlamalı, yalnızca a-z, 0-9 ve _ içermeli (2–40 karakter)"
            ));
        }
        if !gorulen.insert(id.to_string()) {
            sorunlar.push(format!("'{id}': aynı id birden fazla kez kullanılmış"));
        }
        if m.ad.trim().chars().count() < 3 {
            sorunlar.push(format!("'{id}': ad en az 3 karakter olmalı"));
        }
        if m.aciklama.trim().chars().count() < 10 {
            sorunlar.push(format!("'{id}': aciklama en az 10 karakter olmalı"));
        }
        if m.etiketler.is_empty() {
            sorunlar.push(format!("'{id}': en az bir etiket gerekli"));
        }
        for e in &m.etiketler {
            if e.is_empty()
                || !e
                    .chars()
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
            {
                sorunlar.push(format!(
                    "'{id}': etiket '{e}' yalnızca a-z, 0-9 ve _ içermeli"
                ));
            }
        }
        let beklenen = format!("{id}/model.turk");
        if m.turk_dosya != beklenen {
            sorunlar.push(format!(
                "'{id}': turk_dosya '{beklenen}' olmalı, '{}' yazılmış",
                m.turk_dosya
            ));
        }
        let betik = kok.join(&beklenen);
        match fs::read_to_string(&betik) {
            Ok(icerik) => {
                if let Err(e) = crate::betik::sozdizimi_denetle(&icerik) {
                    sorunlar.push(format!("'{id}': {beklenen} sözdizimi hatası: {e}"));
                }
            }
            Err(_) => sorunlar.push(format!("'{id}': {beklenen} bulunamadı")),
        }
        for (alan, yol) in [("veri", &m.veri), ("agirlik", &m.agirlik)] {
            if let Some(yol) = yol {
                let kacak = Path::new(yol)
                    .components()
                    .any(|c| !matches!(c, std::path::Component::Normal(_)));
                if !yol.starts_with(&format!("{id}/")) || kacak {
                    sorunlar.push(format!(
                        "'{id}': {alan} '{yol}' model klasörünün ({id}/) içinde olmalı"
                    ));
                } else if !kok.join(yol).is_file() {
                    sorunlar.push(format!("'{id}': {alan} dosyası '{yol}' bulunamadı"));
                }
            }
        }
    }
    sorunlar
}

/// Model listesini metin tablosu olarak formatlar
pub fn zoo_listesi_metin() -> String {
    let manifest = manifest_yukle().unwrap_or_else(|_| ZooManifest {
        version: "?".into(),
        models: vec![],
    });

    let mut out =
        String::from("╔══════════════════════════════════════════════════════════════╗\n");
    out.push_str("║                    TÜRK Model Zoo                            ║\n");
    out.push_str("╠══════════════════════════════════════════════════════════════╣\n");

    if manifest.models.is_empty() {
        out.push_str(&kutu_satiri("  (Model bulunamadı)"));
    } else {
        for m in &manifest.models {
            out.push_str(&kutu_satiri(&format!("  {:<12} — {}", m.id, m.ad)));
            for parca in sar(&m.aciklama, KUTU_GENISLIK - 16) {
                out.push_str(&kutu_satiri(&format!("               {parca}")));
            }
            if !m.etiketler.is_empty() {
                out.push_str(&kutu_satiri(&format!(
                    "               etiketler: {}",
                    m.etiketler.join(", ")
                )));
            }
        }
    }

    out.push_str("╠══════════════════════════════════════════════════════════════╣\n");
    out.push_str("║  model_indir(\"id\")  |  turk zoo indir <id>                   ║\n");
    out.push_str("╚══════════════════════════════════════════════════════════════╝\n");
    out
}

/// Zoo listesi kutusunun iç genişliği (karakter).
const KUTU_GENISLIK: usize = 62;

/// Metni kutu genişliğine (karakter sayısıyla) kısaltıp doldurur: `║…║`.
fn kutu_satiri(icerik: &str) -> String {
    let metin = kisalt(icerik, KUTU_GENISLIK - 1);
    let bosluk = KUTU_GENISLIK - metin.chars().count();
    format!("║{metin}{}║\n", " ".repeat(bosluk))
}

/// Metni sözcük sınırlarından `genislik` karakterlik satırlara böler.
fn sar(metin: &str, genislik: usize) -> Vec<String> {
    let mut satirlar = Vec::new();
    let mut satir = String::new();
    for sozcuk in metin.split_whitespace() {
        let ek = usize::from(!satir.is_empty());
        if !satir.is_empty() && satir.chars().count() + ek + sozcuk.chars().count() > genislik {
            satirlar.push(std::mem::take(&mut satir));
        }
        if !satir.is_empty() {
            satir.push(' ');
        }
        satir.push_str(sozcuk);
    }
    if !satir.is_empty() {
        satirlar.push(satir);
    }
    satirlar
}

/// Tek model detay metni
pub fn model_bilgi_metin(id: &str) -> Result<String> {
    let meta = model_bul(id)?;
    let mut out = String::from("╔══════════════════════════════════════════════════╗\n");
    out.push_str(&format!("║  Model: {:<40} ║\n", meta.id));
    out.push_str("╠══════════════════════════════════════════════════╣\n");
    out.push_str(&format!("║  Ad        : {:<34} ║\n", meta.ad));
    out.push_str(&format!("║  Betik     : {:<34} ║\n", meta.turk_dosya));
    if let Some(v) = &meta.veri {
        out.push_str(&format!("║  Veri      : {:<34} ║\n", v));
    }
    out.push_str(&format!("║  Açıklama  : {:<34} ║\n", meta.aciklama));
    if !meta.etiketler.is_empty() {
        out.push_str(&format!(
            "║  Etiketler : {:<34} ║\n",
            meta.etiketler.join(", ")
        ));
    }
    out.push_str("╚══════════════════════════════════════════════════╝\n");
    Ok(out)
}

fn dizin_kopyala(kaynak: &Path, hedef: &Path) -> Result<()> {
    for entry in fs::read_dir(kaynak)
        .map_err(|e| TurkError::IOError(format!("Dizin okunamadı {}: {e}", kaynak.display())))?
    {
        let entry = entry.map_err(|e| TurkError::IOError(e.to_string()))?;
        let tur = entry.path();
        let ad = tur
            .file_name()
            .ok_or_else(|| TurkError::IOError("Geçersiz dosya adı".into()))?;
        let hedef_yol = hedef.join(ad);
        if tur.is_dir() {
            fs::create_dir_all(&hedef_yol).map_err(|e| TurkError::IOError(e.to_string()))?;
            dizin_kopyala(&tur, &hedef_yol)?;
        } else {
            fs::copy(&tur, &hedef_yol).map_err(|e| {
                TurkError::IOError(format!(
                    "Kopyalanamadı {} → {}: {e}",
                    tur.display(),
                    hedef_yol.display()
                ))
            })?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_manifest_yukle() {
        let m = manifest_yukle().unwrap();
        assert!(!m.models.is_empty());
        assert!(m.models.iter().any(|x| x.id == "xor"));
    }

    #[test]
    fn manifest_gecerli() {
        let kok = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("model_zoo");
        let sorunlar = manifest_dogrula(&manifest_yukle().unwrap(), &kok);
        assert!(
            sorunlar.is_empty(),
            "Model Zoo manifest sorunları:\n{}",
            sorunlar.join("\n")
        );
    }

    #[test]
    fn gomulu_dosyalar_manifestle_uyumlu() {
        let kok = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("model_zoo");
        let gomulu: std::collections::HashSet<&str> =
            GOMULU_DOSYALAR.iter().map(|(y, _)| *y).collect();
        for m in manifest_yukle().unwrap().models {
            let mut gerekli = vec![m.turk_dosya.clone()];
            gerekli.extend(m.veri.clone());
            gerekli.extend(m.agirlik.clone());
            for y in gerekli {
                assert!(
                    gomulu.contains(y.as_str()),
                    "'{y}' GOMULU_DOSYALAR listesinde yok (src/model_zoo.rs)"
                );
            }
        }
        for (y, icerik) in GOMULU_DOSYALAR {
            assert_eq!(&fs::read(kok.join(y)).unwrap(), icerik, "{y}");
        }
    }

    #[test]
    fn zoo_listesi_hizali() {
        let metin = zoo_listesi_metin();
        for satir in metin.lines() {
            assert_eq!(
                satir.chars().count(),
                KUTU_GENISLIK + 2,
                "kutu satırı hizasız: {satir:?}"
            );
        }
    }

    #[test]
    fn kisalt_utf8_guvenli() {
        assert_eq!(kisalt("çğışöü", 3), "çğ…");
        assert_eq!(kisalt("kısa", 10), "kısa");
    }

    #[test]
    fn manifest_dogrula_hatalari_bulur() {
        let kok = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("model_zoo");
        let mut m = manifest_yukle().unwrap();
        let mut kopya = m.models[0].clone();
        kopya.turk_dosya = "baska/model.turk".into();
        kopya.veri = Some("../disarida.csv".into());
        let mut kacak = m.models[0].clone();
        kacak.id = "kacak_yol".into();
        kacak.turk_dosya = "kacak_yol/model.turk".into();
        kacak.veri = Some("kacak_yol/../xor/xor_data.csv".into());
        m.models.push(kopya);
        m.models.push(kacak);
        m.models.push(ZooModelMeta {
            id: "Kotu-Id".into(),
            ad: "x".into(),
            aciklama: "kısa".into(),
            turk_dosya: "Kotu-Id/model.turk".into(),
            agirlik: None,
            veri: None,
            etiketler: vec![],
        });
        let s = manifest_dogrula(&m, &kok).join("\n");
        assert!(
            s.contains("'kacak_yol': veri"),
            "klasör dışına çıkan yol yakalanmalı:\n{s}"
        );
        for beklenen in [
            "birden fazla",
            "turk_dosya",
            "model klasörünün",
            "küçük harfle",
            "en az bir etiket",
            "bulunamadı",
        ] {
            assert!(s.contains(beklenen), "'{beklenen}' bulunamadı:\n{s}");
        }
    }

    #[test]
    fn test_zoo_listesi() {
        let t = zoo_listesi_metin();
        assert!(t.contains("xor"));
    }

    #[test]
    fn test_model_indir_xor() {
        let tmp = tempfile::tempdir().unwrap();
        let yol = model_indir("xor", Some(tmp.path())).unwrap();
        // TURK_ZOO_DIR ayarlı değilken dosyalar ikiliye gömülü kopyadan yazılır:
        // depo olmadan (pip/cargo install) da çalışır.
        assert!(yol.join("model.turk").is_file());
        assert!(yol.join("xor_data.csv").is_file());
        assert_eq!(
            fs::read(yol.join("model.turk")).unwrap(),
            fs::read(zoo_kok().join("xor/model.turk")).unwrap()
        );
    }
}
