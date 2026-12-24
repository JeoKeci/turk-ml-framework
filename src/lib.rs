// TÜRK dili projesi
// Türkçe yapay sinir ağı kütüphanesi

#![allow(
    clippy::new_without_default,
    clippy::too_many_arguments,
    clippy::type_complexity,
    clippy::should_implement_trait
)]

#[cfg(not(target_arch = "wasm32"))]
use std::fs::File;
#[cfg(not(target_arch = "wasm32"))]
use std::io::{Read, Write};
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

// Standart modüller
pub mod aktivasyon;
pub mod arguman;
pub mod dtype;
pub mod error;
pub mod ikili;
pub mod initializers;
pub mod layer;
pub mod loss;
pub mod metrics;
pub mod model;
pub mod optimizer;
pub mod preprocessing;
pub mod rastgele;
pub mod utils;
pub mod zamanlayici;

// TÜRK DSL modülü
pub mod dil;

// Betik katmanı: değişken, koşul, döngü, işlev
pub mod betik;

// Katman kayıt sistemi (Katman trait + KatmanKayit fabrikası)
pub mod katman_kayit;

// Veri yükleme / lazy CSV akışı
pub mod veri;

// Evrişimli katmanlar
pub mod cnn;
pub mod hesap;

// Tekrarlayan katmanlar (RNN / LSTM / GRU)
pub mod rnn;

// Öz-dikkat (self-attention) katmanı
pub mod dikkat;

// Türkçe metin işleme ve alt-sözcük (BPE) tokenizer
pub mod metin;

// Metin üreten dil modeli: eğitim örnekleri ve sonraki birimin seçimi
pub mod dil_modeli;

// Kaynak konumu ve resmi DSL ayrıştırıcı
pub mod dsl_parser;
pub mod source_position;

// ONNX dışa aktarma (disk I/O — WASM'da yok)
#[cfg(not(target_arch = "wasm32"))]
pub mod onnx;
#[cfg(not(target_arch = "wasm32"))]
pub mod onnx_proto;

// Hesaplama cihazı (CPU / paralel CPU / gerçek GPU: --features cuda)
pub mod cihaz;

// Model Zoo (disk — WASM'da yok)
#[cfg(not(target_arch = "wasm32"))]
pub mod model_zoo;

// ALPER yerli niyet asistanı (masaüstü Sequential + ikili önbellek)
#[cfg(not(target_arch = "wasm32"))]
pub mod alper;

// WASM Browser Playground köprüsü
#[cfg(feature = "wasm")]
pub mod wasm;

// Sistem otomasyonu, asistan ve ses modülleri ayrı crate'e taşındı:
// crates/turk-sistem (Göktürk Kokpit masaüstü uygulaması).

// Re-export
pub use aktivasyon::Activation;
#[cfg(not(target_arch = "wasm32"))]
pub use alper::{AlperBeyin, AlperYanit, IntentSonuc, UserProfile, ALPER_VERSION, INTENTS};
pub use cihaz::{cihaz_listesi_metin, mevcut_cihazlar, Cihaz};
pub use cnn::{Conv1D, Conv2D, Flatten, MaxPool2D};
pub use dil::TurkDil;
pub use dil::{EgitimIlerleme, Value};
pub use dsl_parser::{hata_satirini_goster, komut_ayristir, DslKomut};
pub use dtype::Float;
pub use error::{Result, TurkError};
pub use initializers::{GlorotNormal, GlorotUniform, HeNormal, HeUniform, Initializer};
pub use katman_kayit::{Katman, KatmanKayit, KatmanYukleVerisi};
pub use layer::{BatchNormalization, Dense, Dropout, Embedding, Layer, PReLU};
pub use loss::{CrossEntropy, Loss, MAE, MSE};
pub use metrics::{Accuracy, Metric, Precision, Recall, F1};
pub use model::{EarlyStopping, EpochCallback, History, Sequential};
#[cfg(not(target_arch = "wasm32"))]
pub use model_zoo::{
    kullanici_zoo_dizini, manifest_yukle, model_bilgi_metin, model_bul, model_indir,
    model_script_yolu, zoo_kok, zoo_listesi_metin, ZooManifest, ZooModelMeta,
};
#[cfg(not(target_arch = "wasm32"))]
pub use onnx::{export_onnx, import_onnx};
pub use optimizer::{
    optimizer_kayittan, AdaGrad, Adam, AdamW, KatmanDurumu, Nadam, Optimizer, OptimizerKaydi,
    RMSProp, SGD,
};
pub use preprocessing::{MinMaxScaler, StandardScaler};
#[allow(deprecated)]
pub use source_position::SourcePosition;
pub use veri::{CsvEpochOkuyucu, CsvVeriAkisi};
#[cfg(feature = "wasm")]
pub use wasm::TurkWasmRunner;
pub use zamanlayici::{Azalma, EgitimDurumu, OgrenmePlani};

// Kütüphane sürümü
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

// Dosya açma yardımcı fonksiyonu
#[deprecated(
    since = "0.5.1",
    note = "TÜRK içinde kullanılmıyor; 1.0.0'da kaldırılacak. Yerine std::fs::File::open kullanın."
)]
#[cfg(not(target_arch = "wasm32"))]
pub fn open_file<P: AsRef<Path>>(path: P) -> Result<File> {
    File::open(path.as_ref()).map_err(|e| {
        TurkError::IOError(format!(
            "{} dosyası açılamadı: {}",
            path.as_ref().display(),
            e
        ))
    })
}

// Dosya okuma yardımcı fonksiyonu
#[deprecated(
    since = "0.5.1",
    note = "TÜRK içinde kullanılmıyor; 1.0.0'da kaldırılacak. Yerine std::fs::read_to_string kullanın."
)]
#[allow(deprecated)]
#[cfg(not(target_arch = "wasm32"))]
pub fn read_file<P: AsRef<Path>>(path: P) -> Result<String> {
    let mut file = open_file(path.as_ref())?;
    let mut contents = String::new();
    file.read_to_string(&mut contents).map_err(|e| {
        TurkError::IOError(format!(
            "{} dosyası okunamadı: {}",
            path.as_ref().display(),
            e
        ))
    })?;
    Ok(contents)
}

// Dosya oluşturma yardımcı fonksiyonu
#[deprecated(
    since = "0.5.1",
    note = "TÜRK içinde kullanılmıyor; 1.0.0'da kaldırılacak. Yerine std::fs::File::create kullanın."
)]
#[cfg(not(target_arch = "wasm32"))]
pub fn create_file<P: AsRef<Path>>(path: P) -> Result<File> {
    File::create(path.as_ref()).map_err(|e| {
        TurkError::IOError(format!(
            "{} dosyası oluşturulamadı: {}",
            path.as_ref().display(),
            e
        ))
    })
}

// Dosyaya yazma yardımcı fonksiyonu
#[deprecated(
    since = "0.5.1",
    note = "TÜRK içinde kullanılmıyor; 1.0.0'da kaldırılacak. Yerine std::fs::write kullanın."
)]
#[allow(deprecated)]
#[cfg(not(target_arch = "wasm32"))]
pub fn write_file<P: AsRef<Path>>(path: P, contents: &str) -> Result<()> {
    let mut file = create_file(path.as_ref())?;
    file.write_all(contents.as_bytes()).map_err(|e| {
        TurkError::IOError(format!(
            "{} dosyasına yazılamadı: {}",
            path.as_ref().display(),
            e
        ))
    })?;
    Ok(())
}

/// TÜRK bilgisi
#[deprecated(
    since = "0.5.1",
    note = "TÜRK içinde kullanılmıyor; 1.0.0'da kaldırılacak. Sürüm için turk::VERSION kullanın."
)]
pub struct TurkLang;

#[allow(deprecated)]
impl TurkLang {
    /// Versiyon bilgisini döndürür
    pub fn version() -> &'static str {
        VERSION
    }

    /// Kütüphane bilgilerini döndürür
    pub fn info() -> String {
        format!("TÜRK Dil Modeli ve Yapay Zeka Kütüphanesi v{}", VERSION)
    }
}

/// Ana TÜRK yapısı - Tüm TÜRK fonksiyonlarını içerir
#[deprecated(
    since = "0.5.1",
    note = "TÜRK içinde kullanılmıyor; 1.0.0'da kaldırılacak. Yerine turk::Sequential kullanın."
)]
#[derive(Debug)]
pub struct Turk {
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    model: Option<Box<dyn model::Model>>,
}

#[allow(deprecated)]
impl Turk {
    /// Yeni bir TÜRK nesnesi oluşturur
    pub fn new() -> Self {
        Self { model: None }
    }

    /// Modeli dosyadan yükle
    #[cfg(not(target_arch = "wasm32"))]
    pub fn model_yukle(&mut self, path: &Path) -> Result<()> {
        let yol = path
            .to_str()
            .ok_or_else(|| TurkError::IOError(format!("Geçersiz UTF-8 yol: {}", path.display())))?;
        let mut model = model::Sequential::new();
        model.load(yol)?;
        self.model = Some(Box::new(model));
        Ok(())
    }

    /// Modeli dosyaya kaydet
    #[cfg(not(target_arch = "wasm32"))]
    pub fn model_kaydet(&self, path: &Path) -> Result<()> {
        let yol = path
            .to_str()
            .ok_or_else(|| TurkError::IOError(format!("Geçersiz UTF-8 yol: {}", path.display())))?;
        if let Some(model) = &self.model {
            model.save(yol)?;
            Ok(())
        } else {
            Err(TurkError::ModelError("Model tanımlanmamış".to_string()))
        }
    }
}

#[allow(deprecated)]
impl Default for Turk {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_version() {
        println!("TÜRK dili sürümü: {VERSION}");
        assert_eq!(VERSION, env!("CARGO_PKG_VERSION"));
    }
}
