//! TÜRK sistem otomasyonu — dosya, süreç ve sistem izleme araçları.

pub mod araclar;
pub mod derleyici;
pub mod guvenlik;
pub mod kod_ustasi;
pub mod notlar;
pub mod onay;
pub mod refaktor;
pub mod sistem;
pub mod vekil;
pub mod web;

#[cfg(windows)]
mod win_cpu;

pub use araclar::{
    arac_calistir, json_veya_metin_arac, metin_arac_niyeti, AracCagrisiJson, AracKomut,
};
pub use derleyici::{CargoCheckSonuc, DerlemeHatasi};
pub use guvenlik::Onay;
pub use kod_ustasi::{dosya_oku as kod_dosya_oku, MERHABA_DUNYA_RS};
pub use notlar::{hafiza_tara, hafiza_tara_ozet, notlari_listele, HafizaEslesme, HafizaMerkezi};
pub use onay::{
    sohbet_onay_karari, OnayIstegi, OnayKaynagi, OnayKimligi, OnaylanmisIstek, SohbetKarari,
};
pub use refaktor::{
    proje_geneli_tara, REFAKTOR_BAGIMLI_TARAMA, REFAKTOR_BASARI, REFAKTOR_BASLANGIC,
};
pub use sistem::{
    cpu_kullanim_guncelle, cpu_kullanim_oku, dosya_listele, dosyalari_listele, proje_kok_dizini,
    sistem_durumu, turk_sistem_veri_dizini, SistemDurumu,
};
pub use vekil::{
    surec_adaylari, vekil_metin_karari, SistemVekili, SurecKimligi, VekilKomut, VekilMetinKarari,
    VekilOlay, TURK_VEKIL_ADAYSIZ_MESAJ, TURK_VEKIL_OPTIMIZE_MESAJ,
};
pub use web::{canli_hava_durumu_cek, hava_sorgusu_mu, sehir_ayikla};
