//! Kokpit Rehberi — uygulamayı ilk kez açan birine neler yapabildiğini gösteren içerik.
//!
//! Arayüz (`ekranlar.rs`) bu tabloları çizer. Testler iki şeyi garanti eder:
//! her aracın bir kartı vardır ve karttaki örnek komut gerçekten o araca gider.
//! Yeni bir araç eklenip kartı yazılmazsa testler kırılır.

use crate::otomasyon::araclar::{json_veya_metin_arac, AracKomut};
use std::path::PathBuf;

/// Bir aracın rehber kartı.
#[derive(Debug, Clone, Copy)]
pub struct Yetenek {
    /// `AracKomut::etiket()` ile aynı ad.
    pub arac: &'static str,
    pub baslik: &'static str,
    pub aciklama: &'static str,
    /// Komut satırına yazılabilecek, çalıştığı test edilen örnek.
    pub ornek: &'static str,
    pub kategori: &'static str,
}

/// Kokpit'in 12 aracı; sıra rehberde gösterilen sıradır.
pub const ARAC_YETENEKLERI: &[Yetenek] = &[
    Yetenek {
        arac: "sistem_durumu",
        baslik: "Sistem durumu",
        aciklama: "İşlemci, bellek ve disk kullanımını özetler.",
        ornek: "sistem durumu",
        kategori: "Sistem",
    },
    Yetenek {
        arac: "dosya_listele",
        baslik: "Dosya listele",
        aciklama: "Bir klasördeki dosya ve alt klasörleri listeler.",
        ornek: "dosya listele .",
        kategori: "Dosya",
    },
    Yetenek {
        arac: "dosya_olustur",
        baslik: "Not al",
        aciklama: "Yazdığın metni ~/.turk/sistem/notlar altına not olarak kaydeder.",
        ornek: "not al yarın veri setini hazırla",
        kategori: "Dosya",
    },
    Yetenek {
        arac: "dosya_yaz",
        baslik: "Dosya yaz",
        aciklama: "Bir dosyaya içerik yazar; eski hâli önce yedeklenir. JSON biçimiyle çağrılır.",
        ornek: r#"{"arac":"dosya_yaz","parametre":"notlar/deneme.txt","parametre2":"merhaba"}"#,
        kategori: "Dosya",
    },
    Yetenek {
        arac: "hafiza_tara",
        baslik: "Notlarda ara",
        aciklama: "Eski notlarında bir kelimeyi arar ve eşleşenleri getirir.",
        ornek: "geçen haftaki notumu bul veri seti",
        kategori: "Hafıza",
    },
    Yetenek {
        arac: "proje_kontrol",
        baslik: "Hata var mı? (cargo check)",
        aciklama: "Projeyi derlemeden denetler; hataları dosya ve satırıyla listeler.",
        ornek: "cargo check",
        kategori: "Proje",
    },
    Yetenek {
        arac: "proje_derle",
        baslik: "Projeyi derle",
        aciklama: "Projeyi derler ve sonucun özetini verir.",
        ornek: "projeyi derle",
        kategori: "Proje",
    },
    Yetenek {
        arac: "otonom_derle",
        baslik: "Kendi kendini onar",
        aciklama: "Derler, bulduğu uyarı ve hataları düzeltmeyi dener, yeniden derler.",
        ornek: "otonom derle",
        kategori: "Proje",
    },
    Yetenek {
        arac: "proje_refaktor",
        baslik: "Kodu incele ve iyileştir",
        aciklama: "Bir dosyayı inceler, iyileştirme ekler ve projenin hâlâ derlendiğini doğrular.",
        ornek: "TÜRK, src/lib.rs dosyasını incele ve optimize et",
        kategori: "Kod",
    },
    Yetenek {
        arac: "kod_yaz",
        baslik: "Kod dosyası yaz",
        aciklama: "İstediğin içerikle yeni bir Rust dosyası oluşturur.",
        ornek: "TÜRK, src/bin/deneme.rs adında yeni bir Rust dosyası aç ve içine merhaba dünya kodu yaz",
        kategori: "Kod",
    },
    Yetenek {
        arac: "terminal_komutu_calistir",
        baslik: "Komut çalıştır",
        aciklama: "Proje klasöründe tek bir terminal komutu çalıştırır ve çıktısını gösterir.",
        ornek: "çalıştır: cargo --version",
        kategori: "Sistem",
    },
    Yetenek {
        arac: "web_arama",
        baslik: "Hava durumu",
        aciklama: "Bir şehrin güncel hava durumunu internetten getirir.",
        ornek: "izmirde hava durumu kaç derece",
        kategori: "Web",
    },
];

/// Araç olmayan özellikler: paneller, eğitim, ses, Vekil.
#[derive(Debug, Clone, Copy)]
pub struct Ozellik {
    pub baslik: &'static str,
    pub aciklama: &'static str,
    pub nasil: &'static str,
}

pub const OZELLIKLER: &[Ozellik] = &[
    Ozellik {
        baslik: "Eğitim Stüdyosu",
        aciklama: "TÜRK betiklerini yazdığın, denetlediğin ve çalıştırdığın editör. Hatalar kendi satırında gösterilir; eğitim sürerken kayıp (loss) eğrisi canlı çizilir. CSV önizleme, model kaydet/yükle, tahmin deneme ve eğitim geçmişi de burada.",
        nasil: "Eğitim Stüdyosu'nda «Örnekler»den XOR'u aç, ▶ Çalıştır'a (Ctrl+Enter) bas. Ctrl+S kaydeder, Shift+F5 eğitim yapmadan denetler.",
    },
    Ozellik {
        baslik: "Onay pencereleri",
        aciklama: "Dosya yazan, komut çalıştıran ya da kodu değiştiren her işlem önce senin onayını ister.",
        nasil: "Açılan pencerede «Onayla» ya da «Reddet».",
    },
    Ozellik {
        baslik: "Vekil (yük izleme)",
        aciklama: "Sistem çok yüklenince en çok kaynak tüketen süreçleri listeler. Otonom modu açmadıkça sen onaylamadan hiçbirini kapatmaz.",
        nasil: "Sistem ekranındaki Vekil kartı; «vekil otonom aç / kapat» komutları.",
    },
    Ozellik {
        baslik: "Sesli komut",
        aciklama: "Konuştuğunu Whisper ile yazıya çevirip komut olarak gönderir (internet gerekmez).",
        nasil: "Komut kutusunun altındaki 🎤 düğmesi. Whisper kurulu değilse: .\\scripts\\whisper-kur.ps1",
    },
    Ozellik {
        baslik: "Semantik bellek",
        aciklama: "Önceki konuşmalardan bu mesajla ilgili olanları hatırlar.",
        nasil: "Kendiliğinden çalışır; hatırlananlar Notlar ve hafıza ekranında görünür.",
    },
    Ozellik {
        baslik: "Komut geçmişi",
        aciklama: "Daha önce yazdığın komutlara geri dönebilirsin.",
        nasil: "Komut kutusunda ↑ / ↓ tuşları.",
    },
    Ozellik {
        baslik: "Komut paleti",
        aciklama: "Her ekrandan tek arama kutusu: ekranlara gider, örnek komutları hazırlar, model seçer, temayı değiştirir.",
        nasil: "Ctrl+K ya da üst çubuktaki arama kutusu. Ekranlar arasında Ctrl+1 … Ctrl+7.",
    },
    Ozellik {
        baslik: "Görünüm ve ölçek",
        aciklama: "Açık ya da koyu tema ve yazı büyüklüğü; seçimler bir sonraki açılışta da geçerli.",
        nasil: "Ayarlar ekranı. Asistan panelini gizlemek için Ctrl+J.",
    },
];

/// Kokpit'in hazır modelleri (`TurkDil::zoo_betik_calistir`).
#[derive(Debug, Clone, Copy)]
pub struct ZooModeli {
    pub id: &'static str,
    pub baslik: &'static str,
    pub aciklama: &'static str,
    pub veri: &'static str,
}

pub const ZOO_MODELLERI: &[ZooModeli] = &[
    ZooModeli {
        id: "xor",
        baslik: "XOR",
        aciklama:
            "En küçük örnek: iki girişten XOR'u öğrenen küçük bir ağ. Saniyeler içinde biter.",
        veri: "Veri gerekmez, kendi verisini üretir.",
    },
    ZooModeli {
        id: "mnist_mlp",
        baslik: "MNIST — çok katmanlı ağ",
        aciklama: "El yazısı rakamları (0–9) tanıyan klasik bir sinir ağı.",
        veri: "mnist_train.csv gerekir (785 sütun: etiket + 784 piksel).",
    },
    ZooModeli {
        id: "mnist_cnn",
        baslik: "MNIST — evrişimli ağ (CNN)",
        aciklama: "Aynı rakam tanıma işi, görüntüye daha uygun evrişimli katmanlarla.",
        veri: "mnist_train.csv gerekir (785 sütun: etiket + 784 piksel).",
    },
];

/// İlk açılış turunda vurgulanacak bölge.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TurHedefi {
    Ust,
    Sol,
    Orta,
    Sag,
    Komut,
}

#[derive(Debug, Clone, Copy)]
pub struct TurAdimi {
    pub hedef: TurHedefi,
    pub baslik: &'static str,
    pub metin: &'static str,
}

pub const TUR: &[TurAdimi] = &[
    TurAdimi {
        hedef: TurHedefi::Ust,
        baslik: "Hoş geldin!",
        metin: "Bu, TÜRK'ün kontrol paneli. Her şey bilgisayarında çalışır; harici bir yapay zekâ hizmeti kullanılmaz. Üstteki arama kutusu (Ctrl+K) her ekrana, komuta ve modele tek yerden ulaştırır.",
    },
    TurAdimi {
        hedef: TurHedefi::Sol,
        baslik: "Çalışma alanları",
        metin: "Solda ekranlar var: Ana sayfa, Eğitim Stüdyosu, Asistan, Sistem, Notlar, Rehber ve Ayarlar. Ctrl+1 … Ctrl+7 ile de geçebilirsin. Altta işlemci ve bellek kullanımı görünür.",
    },
    TurAdimi {
        hedef: TurHedefi::Orta,
        baslik: "Çalışma alanı",
        metin: "Seçtiğin ekran burada açılır. İlk deneme için Eğitim Stüdyosu'nda «Örnekler»den XOR'u açıp ▶ Çalıştır'a bas: veri gerektirmez, saniyeler içinde biter.",
    },
    TurAdimi {
        hedef: TurHedefi::Sag,
        baslik: "Asistan",
        metin: "Sağda TÜRK'le konuşman ve araçların sonuçları görünür. Dosya yazan ya da komut çalıştıran her işlem önce onayını ister. Paneli Ctrl+J ile gizleyip açabilirsin.",
    },
    TurAdimi {
        hedef: TurHedefi::Komut,
        baslik: "Komut kutusu",
        metin: "Buraya Türkçe yaz: «sistem durumu», «not al ...», «cargo check» gibi. Tüm yetenekleri örnekleriyle görmek için Rehber ekranını aç ya da «rehber» yaz.",
    },
];

/// Komut satırına yazılan metin rehberi açmak için mi?
pub fn rehber_komutu_mu(metin: &str) -> bool {
    let k = crate::otomasyon::guvenlik::kucuk_harf(metin.trim());
    let k = k.trim_end_matches(['?', '!', '.']).trim();
    matches!(
        k,
        "rehber"
            | "rehberi aç"
            | "rehberi ac"
            | "yardım"
            | "yardim"
            | "ne yapabilirsin"
            | "neler yapabilirsin"
            | "nasıl kullanılır"
            | "nasil kullanilir"
    )
}

fn tur_isaret_dosyasi() -> PathBuf {
    crate::otomasyon::turk_sistem_veri_dizini().join("rehber_turu_goruldu")
}

/// Tanıtım turu daha önce tamamlandı ya da geçildi mi?
pub fn tur_goruldu_mu() -> bool {
    tur_isaret_dosyasi().is_file()
}

/// Turu bir daha kendiliğinden açılmayacak şekilde işaretler.
pub fn tur_goruldu_isaretle() {
    let yol = tur_isaret_dosyasi();
    if let Some(ust) = yol.parent() {
        let _ = std::fs::create_dir_all(ust);
    }
    let _ = std::fs::write(&yol, b"1\n");
}

/// Örnek komutun ayrıştırılınca hangi araca gittiği (testler ve tanılama için).
pub fn ornek_arac_etiketi(ornek: &str) -> Option<&'static str> {
    json_veya_metin_arac(ornek).map(|a: AracKomut| a.etiket())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    /// Her `AracKomut` türünden bir örnek. Yeni bir tür eklenince bu `match`
    /// derlenmez ve kartının yazılması hatırlatılır.
    fn tum_araclar() -> Vec<AracKomut> {
        let s = String::new;
        let ornekler = vec![
            AracKomut::DosyaListele { yol: s() },
            AracKomut::TerminalKomut { komut: s() },
            AracKomut::SistemDurumu,
            AracKomut::ProjeDerle { yol: s() },
            AracKomut::ProjeKontrol { yol: s() },
            AracKomut::DosyaYaz {
                yol: s(),
                icerik: s(),
            },
            AracKomut::DosyaOlustur {
                yol: s(),
                icerik: s(),
            },
            AracKomut::HafizaTara {
                anahtar_kelime: s(),
            },
            AracKomut::WebArama { sorgu: s() },
            AracKomut::KodYaz {
                yol: s(),
                icerik: s(),
                enjekte_hedef: None,
            },
            AracKomut::OtonomDerle {
                yol: s(),
                uyarilari_temizle: false,
            },
            AracKomut::ProjeRefaktor {
                yol: s(),
                istek: s(),
            },
        ];
        for a in &ornekler {
            match a {
                AracKomut::DosyaListele { .. }
                | AracKomut::TerminalKomut { .. }
                | AracKomut::SistemDurumu
                | AracKomut::ProjeDerle { .. }
                | AracKomut::ProjeKontrol { .. }
                | AracKomut::DosyaYaz { .. }
                | AracKomut::DosyaOlustur { .. }
                | AracKomut::HafizaTara { .. }
                | AracKomut::WebArama { .. }
                | AracKomut::KodYaz { .. }
                | AracKomut::OtonomDerle { .. }
                | AracKomut::ProjeRefaktor { .. } => {}
            }
        }
        ornekler
    }

    #[test]
    fn her_aracin_tek_karti_var() {
        let kartlar: Vec<&str> = ARAC_YETENEKLERI.iter().map(|y| y.arac).collect();
        let benzersiz: HashSet<&str> = kartlar.iter().copied().collect();
        assert_eq!(kartlar.len(), benzersiz.len(), "aynı araca iki kart");
        let araclar: HashSet<&str> = tum_araclar().iter().map(|a| a.etiket()).collect();
        assert_eq!(benzersiz, araclar, "kartı olmayan ya da fazla kart");
    }

    #[test]
    fn ornek_komutlar_dogru_araca_gider() {
        for y in ARAC_YETENEKLERI {
            assert_eq!(
                ornek_arac_etiketi(y.ornek),
                Some(y.arac),
                "«{}» örneği {} aracına gitmiyor",
                y.ornek,
                y.arac
            );
        }
    }

    #[test]
    fn rehber_komutlari() {
        for m in [
            "rehber",
            "Rehber",
            "yardım",
            "YARDIM",
            "ne yapabilirsin?",
            "  rehberi aç ",
        ] {
            assert!(rehber_komutu_mu(m), "{m}");
        }
        for m in [
            "sistem durumu",
            "yardım et bana dosya yaz",
            "rehber notu al",
        ] {
            assert!(!rehber_komutu_mu(m), "{m}");
        }
    }

    #[test]
    fn tur_her_bolgeyi_bir_kez_gosterir() {
        let hedefler: Vec<TurHedefi> = TUR.iter().map(|a| a.hedef).collect();
        for h in [
            TurHedefi::Ust,
            TurHedefi::Sol,
            TurHedefi::Orta,
            TurHedefi::Sag,
            TurHedefi::Komut,
        ] {
            assert_eq!(hedefler.iter().filter(|x| **x == h).count(), 1, "{h:?}");
        }
    }
}
