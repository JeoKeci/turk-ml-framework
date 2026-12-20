//! TÜRK Sistem — Göktürk Kokpit masaüstü uygulamasının sistem otomasyonu,
//! yerel asistan ve ses modülleri.
//!
//! Eskiden `turk` crate'inin `turk_sistem` / `turk_ses` özellikleriydi; Windows'a
//! özgü ve ağır bağımlılıkları (sysinfo, tokio, reqwest, cpal, windows-sys) çekirdek
//! kütüphaneden ayırmak için ayrı bir crate oldu. Yayınlanmaz (`publish = false`).

pub mod arayuz;
pub mod asistan;
pub mod otomasyon;
pub mod rehber;
pub mod ses;

pub use asistan::{
    cok_adimli_mi, hafiza_tara, hafiza_tara_ozet, otonom_zincir_planla_ve_yurut, plan_olustur,
    zincir_yurut, AsistanBeyni, AsistanYanit, BekleyenIslem, Beyin, BeyinTuru, Hafiza,
    HafizaHavuzu, HafizaMerkezi, SemantikKayit, TurkSistem, ZincirAdimi, ZincirSonuc,
    SISTEM_PROMPT,
};
pub use otomasyon::{
    arac_calistir, canli_hava_durumu_cek, cpu_kullanim_guncelle, cpu_kullanim_oku, dosya_olustur,
    dosya_yaz, dosyalari_listele, proje_derle, proje_kontrol, sistem_durumu,
    terminal_komutu_calistir, AracCagrisiJson, AracKomut, SistemDurumu, SistemVekili, VekilKomut,
    VekilOlay, TURK_VEKIL_ADAYSIZ_MESAJ, TURK_VEKIL_OPTIMIZE_MESAJ, TURK_VEKIL_UYARI_MESAJ,
};

pub use ses::{
    konusmayi_metne_cevir, whisper_cli_yolu, whisper_hazir_mi, whisper_model_yolu, KayitSonucu,
    Kulak, SesSinyal,
};

/// Geriye uyumluluk alias'i
pub type TurkCekirdek = TurkSistem;
