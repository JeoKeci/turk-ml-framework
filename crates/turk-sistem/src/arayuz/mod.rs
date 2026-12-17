//! Kokpit arayüzünün çizimden bağımsız parçaları: çalışma alanları, tasarım dili,
//! kalıcı ayarlar ve komut paleti.
//!
//! Çizim kodu `main.rs`'tedir; buradaki her şey birim testleriyle denetlenir
//! (renk karşıtlığı, palet araması, ayar dosyasının okunup yazılması).

pub mod alan;
pub mod ayarlar;
pub mod palet;
pub mod studyo;
pub mod tasarim;

pub use alan::Alan;
pub use ayarlar::Ayarlar;
pub use palet::{PaletEylemi, PaletOgesi};
pub use tasarim::{Renkler, TemaTuru};
