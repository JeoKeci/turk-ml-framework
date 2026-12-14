//! MNIST veri setini indirip CSV formatina aktarir (784 piksel + label).
//!
//! `turk veri mnist` komutuyla aynidir; kutuphane islevini kullanir.
//!
//! Kullanim:
//!   cargo run --example mnist_csv_export -- mnist_train.csv
//!   cargo run --example mnist_csv_export -- mnist_train.csv 5000

use std::env;
use std::path::Path;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    let cikti = args.get(1).map(String::as_str).unwrap_or("mnist_train.csv");
    let limit: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(10_000);

    let n = turk::veri::mnist_csv_indir(Path::new(cikti), limit)?;
    eprintln!("Tamamlandi: {cikti} ({n} satir, 784 ozellik + label)");
    Ok(())
}
