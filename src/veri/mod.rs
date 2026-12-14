//! Veri yükleme ve akış modülleri — RAM dostu CSV okuma.

mod csv_akisi;
/// MNIST indirici — `turk veri mnist` (özellik: `indir`, varsayılan açık)
#[cfg(all(feature = "indir", not(target_arch = "wasm32")))]
pub mod mnist;

pub use csv_akisi::{csv_semasi_oku, CsvEpochOkuyucu, CsvSemasi, CsvVeriAkisi};

/// MNIST eğitim kümesini indirip `cikti` CSV'sine ilk `satir` örneği yazar.
/// `indir` özelliği kapalı derlemelerde açıklayıcı bir hata döndürür.
#[cfg(not(target_arch = "wasm32"))]
pub fn mnist_csv_indir(cikti: &std::path::Path, satir: usize) -> crate::error::Result<usize> {
    #[cfg(feature = "indir")]
    {
        mnist::mnist_csv_indir(cikti, satir)
    }
    #[cfg(not(feature = "indir"))]
    {
        let _ = (cikti, satir);
        Err(crate::error::TurkError::RuntimeError(
            "Bu turk derlemesi indirme desteği içermiyor (`indir` özelliği kapalı).".into(),
        ))
    }
}
