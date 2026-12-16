//! 0.7.1: model, katman ve veri birer değer.
//!
//! Yol haritasındaki örnek gerçek bir CSV ile uçtan uca çalışır ve aynı model
//! eski komutlarla ve yeni değerlerle kurulduğunda aynı tohumla aynı kaybı verir.

use turk::betik::{calistir, BetikOlay};
use turk::dil::TurkDil;

const VERI: &str = "examples/veri/yorumlar.csv";

/// `tohum(...)` süreç genelindeki üreteci ayarlar: aynı anda çalışan testler
/// birbirinin rastgele sayılarını tüketmesin diye betikler sırayla çalışır.
static SIRA: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn calistir_yakala(kaynak: &str) -> Vec<String> {
    let _sira = SIRA.lock().unwrap_or_else(|e| e.into_inner());
    let mut dil = TurkDil::new();
    let mut cikti = Vec::new();
    calistir(&mut dil, kaynak, false, &mut |olay| {
        if let BetikOlay::Yazdir(m) = olay {
            cikti.push(m.to_string());
        }
    })
    .unwrap_or_else(|e| panic!("betik çalışmadı: {e}"));
    // Hatasız çalışan betikte anlamsal denetim de hata bulmamalı
    turk::betik::anlamsal_denetle(kaynak, None).unwrap();
    cikti
}

fn sayi(satir: &str, onek: &str) -> f64 {
    satir
        .strip_prefix(onek)
        .unwrap_or_else(|| panic!("'{satir}' '{onek}' ile başlamıyor"))
        .trim()
        .parse()
        .unwrap()
}

#[test]
fn yol_haritasi_ornegi_uctan_uca() {
    let dizin = tempfile::tempdir().unwrap();
    let kayit = dizin.path().join("yorum_modeli.json");
    let kaynak = std::fs::read_to_string("examples/model_degeri.turk")
        .unwrap()
        .replace(
            "\"yorum_modeli.json\"",
            &format!("\"{}\"", kayit.display().to_string().replace('\\', "/")),
        );
    let cikti = calistir_yakala(&kaynak);
    assert_eq!(cikti.len(), 3, "{cikti:?}");
    let kayip = sayi(&cikti[0], "Son kayıp:");
    let dogruluk = sayi(&cikti[1], "Doğrulama doğruluğu:");
    // İki sınıf için öğrenmeden önceki çapraz entropi ln 2 ≈ 0.693
    assert!(kayip < 0.3, "model öğrenmedi: kayıp {kayip}");
    assert!(dogruluk > 0.75, "doğrulama doğruluğu düşük: {dogruluk}");
    assert!(cikti[2].starts_with("Küçük model: <Model: 1 katman, 202 parametre>"));
    assert!(kayit.exists(), "model.kaydet dosya yazmadı");
}

#[test]
fn eski_ve_yeni_bicim_ayni_kaybi_verir() {
    let eski = calistir_yakala(&format!(
        r#"
tohum(7)
veri_yukle("{VERI}", bolme=0.2)
model_olustur()
katman_ekle(yogun(100, 16, "relu"))
katman_ekle(yogun(16, 2, "softmax"))
derle(adam(0.01), kayip=capraz_entropi)
yazdir(egit(5, 32))
yazdir(dogruluk())
"#
    ));
    let yeni = calistir_yakala(&format!(
        r#"
tohum(7)
veri = veri_yukle("{VERI}", bolme=0.2)
model = Model(
    Katman.Giris(100),
    Katman.Yogun(16, aktivasyon="relu"),
    Katman.Yogun(2, aktivasyon="softmax")
)
model.derle(Adam(0.01), kayip="capraz_entropi")
yazdir(model.egit(veri, epoch=5, batch=32).son_kayip)
yazdir(model.dogruluk(veri.dogrulama))
"#
    ));
    assert_eq!(eski, yeni);
    assert_eq!(eski.len(), 2);
}

#[test]
fn iki_model_birbirinden_bagimsiz() {
    let cikti = calistir_yakala(&format!(
        r#"
tohum(1)
veri = veri_yukle("{VERI}", bolme=0.2)
a = Model(Katman.Giris(100), Katman.Yogun(2, aktivasyon="softmax"))
b = Model(Katman.Giris(100), Katman.Yogun(8, aktivasyon="relu"), Katman.Yogun(2, aktivasyon="softmax"))
a.derle(Adam(0.01), kayip="capraz_entropi")
b.derle(Adam(0.01), kayip="capraz_entropi")
ka = a.egit(veri, epoch=3).son_kayip
kb = b.egit(veri, epoch=3).son_kayip
yazdir(a.katman_sayisi, b.katman_sayisi, b.parametre_sayisi)
yazdir(ka != kb)
# eski komutlar kendi modelini kullanmaya devam eder
model_olustur()
katman_ekle(yogun(100, 2, "softmax"))
yazdir(a.katman_sayisi)
"#
    ));
    assert_eq!(cikti, vec!["1 2 826", "doğru", "1"]);
}

#[test]
fn erken_duran_egitim_calisan_epoch_sayisini_verir() {
    // Öğrenme oranı neredeyse sıfır: doğrulama kaybı iyileşmez, `sabir=2`
    // üçüncü epoch'ta eğitimi durdurur.
    let cikti = calistir_yakala(&format!(
        "tohum(1)\n\
         veri = veri_yukle(\"{VERI}\", bolme=0.2)\n\
         m = Model(Katman.Giris(100), Katman.Yogun(2, aktivasyon=\"softmax\"))\n\
         m.derle(Sgd(0.0000000001), kayip=\"capraz_entropi\")\n\
         yazdir(m.egit(veri, epoch=50, sabir=2).epoch)\n\
         yazdir(m.egit(veri, epoch=4).epoch)"
    ));
    assert_eq!(cikti, vec!["3", "4"]);
}

/// 0.7.3: `yapı` ile deneyler; her deney kendi modelini kurup eğitir.
#[test]
fn yapi_ornegi_uctan_uca() {
    let kaynak = std::fs::read_to_string("examples/deneyler.turk").unwrap();
    let cikti = calistir_yakala(&kaynak);
    assert_eq!(cikti.len(), 5, "{cikti:?}");
    for (satir, ad) in cikti.iter().zip(["küçük", "orta", "hızlı"]) {
        assert!(satir.starts_with(&format!("{ad} (gizli=")), "{satir}");
        let yuzde = sayi(satir.rsplit_once('%').map_or("", |(_, y)| y), "");
        assert!(yuzde >= 75.0, "XOR öğrenilmedi: {satir}");
    }
    assert!(cikti[3].starts_with("En iyi deney:"), "{}", cikti[3]);
    assert!(cikti[4].starts_with("Deney(ad="), "{}", cikti[4]);
}
