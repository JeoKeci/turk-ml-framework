//! Veri yükleme ve akış modülleri — RAM dostu CSV okuma.

mod csv_akisi;
/// MNIST indirici — `turk veri mnist` (özellik: `indir`, varsayılan açık)
#[cfg(all(feature = "indir", not(target_arch = "wasm32")))]
pub mod mnist;

#[cfg(not(target_arch = "wasm32"))]
pub(crate) use csv_akisi::bellek_bol;
pub use csv_akisi::{csv_semasi_oku, CsvEpochOkuyucu, CsvSemasi, CsvVeriAkisi};

/// TÜRK'ün okuyamadığı yaygın veri biçimleri için açıklayıcı hata.
///
/// `veri_yukle` yalnızca CSV (ve yerleşik `xor` / `kume`) okur. NumPy, IDX ya da
/// sıkıştırılmış bir dosya CSV sanılıp anlamsız bir ayrıştırma hatası vermesin diye
/// uzantıya bakılır.
pub fn bicim_denetle(yol: &str) -> crate::error::Result<()> {
    let kucuk = yol.to_lowercase();
    let oneri = if kucuk.ends_with(".npz") || kucuk.ends_with(".npy") {
        Some("NumPy dosyası: Python'da `numpy.savetxt(\"veri.csv\", dizi, delimiter=\",\")` ile CSV'ye çevirin")
    } else if kucuk.contains("-ubyte") || kucuk.ends_with(".idx") {
        Some("IDX (MNIST) dosyası: `turk veri mnist mnist.csv` ile CSV olarak indirin")
    } else if kucuk.ends_with(".gz") || kucuk.ends_with(".zip") {
        Some("sıkıştırılmış dosya: önce açın; içindeki CSV dosyasını verin")
    } else if kucuk.ends_with(".parquet") || kucuk.ends_with(".xlsx") || kucuk.ends_with(".xls") {
        Some("tablo dosyası: CSV olarak dışa aktarın")
    } else {
        None
    };
    match oneri {
        Some(o) => Err(crate::error::TurkError::DataError(format!(
            "veri_yukle: '{yol}' desteklenmeyen bir veri biçimi; TÜRK CSV okur. {o}."
        ))),
        None => Ok(()),
    }
}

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
