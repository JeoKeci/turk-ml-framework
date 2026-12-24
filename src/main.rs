//! TÜRK Programlama Dili — Ana CLI Giriş Noktası
//!
//! Kullanım:
//! - `turk run <dosya.turk>` — .turk dosyasını çalıştır
//! - `turk check <dosya.turk>` — statik analiz (eğitim başlatmadan)
//! - `turk bicimle [--denetle] <dosya|klasör>...` — betikleri biçimlendir
//! - `turk repl` — etkileşimli mod
//! - `turk --yardim | -y` — yardım ekranı

use turk::betik::{self, BetikOlay};
use turk::dil::Value;
use turk::error::{Result, TurkError};
use turk::model::Sequential;
use turk::onnx::export_onnx;
use turk::TurkDil;
use turk::{cihaz_listesi_metin, model_bilgi_metin, model_indir, zoo_listesi_metin};

use std::env;
use std::fs;
use std::io::{self, BufRead, IsTerminal, Write};
use std::path::Path;
use std::process;

use env_logger::Builder;
use log::{error, info, LevelFilter};

// ─── Renkli çıktı ──────────────────────────────────────────────────────────
/// `\x1b[...m` renk kodlarını siler.
fn renksiz(metin: &str) -> String {
    let mut parcalar = metin.split("\x1b[");
    let mut sonuc = parcalar.next().unwrap_or_default().to_string();
    for parca in parcalar {
        let kod = parca
            .find(|c: char| !c.is_ascii_digit() && c != ';')
            .filter(|&i| parca[i..].starts_with('m'));
        match kod {
            Some(i) => sonuc.push_str(&parca[i + 1..]),
            None => {
                sonuc.push_str("\x1b[");
                sonuc.push_str(parca);
            }
        }
    }
    sonuc
}

/// Çıktı terminale değil dosyaya ya da boruya gidiyorsa renk kodları yazılmaz.
fn renklendir(metin: String, akis: &impl IsTerminal) -> String {
    if akis.is_terminal() {
        metin
    } else {
        renksiz(&metin)
    }
}

// Bu dosyadaki bütün iletiler aynı kuraldan geçsin diye standart makroların yerini alır.
macro_rules! println {
    () => { std::println!() };
    ($($a:tt)*) => { std::println!("{}", renklendir(format!($($a)*), &io::stdout())) };
}
macro_rules! print {
    ($($a:tt)*) => { std::print!("{}", renklendir(format!($($a)*), &io::stdout())) };
}
macro_rules! eprintln {
    () => { std::eprintln!() };
    ($($a:tt)*) => { std::eprintln!("{}", renklendir(format!($($a)*), &io::stderr())) };
}

// ─── Sabitler ──────────────────────────────────────────────────────────────
const VERSIYON: &str = env!("CARGO_PKG_VERSION");

const BANNER: &str = r#"
  ╔════════════════════════════════════════════════════╗
  ║  ████████╗██╗   ██╗██████╗ ██╗  ██╗                ║
  ║     ██╔══╝██║   ██║██╔══██╗██║ ██╔╝                ║
  ║     ██║   ██║   ██║██████╔╝█████╔╝                 ║
  ║     ██║   ██║   ██║██╔══██╗██╔═██╗                 ║
  ║     ██║   ╚██████╔╝██║  ██║██║  ██╗                ║
  ║     ╚═╝    ╚═════╝ ╚═╝  ╚═╝╚═╝  ╚═╝                ║
  ║   Türkçe Yapay Zeka Programlama Dili               ║
  ╚════════════════════════════════════════════════════╝
"#;

const KULLANIM: &str = r#"
  Kullanım:
    turk run    <dosya.turk>              — .turk dosyasını çalıştır
    turk run    --sessiz <dosya.turk>     — ayrıntı günlüğünü gizle (uyarılar kalır)
    turk check  <dosya.turk>              — katman/veri uyumunu eğitimsiz doğrula
    turk check  --kati <dosya.turk>       — uyarılar da hata sayılsın (CI için)
    turk check  --json <dosya.turk>       — hata ve uyarıları JSON olarak ver (editörler için)
    turk bicimle <dosya|klasör>...        — .turk dosyalarını biçimlendir (yerinde)
    turk bicimle --denetle <yol>...       — yalnızca denetle; biçimsiz dosya varsa çıkış 1
    turk export <model.json> [cikti]      — ONNX JSON dışa aktar
    turk cihaz                            — hesaplama cihazlarını listele
    turk cihaz olc [boyut]                — cihazlarda matris çarpımı hızı ve doğruluğu
    turk zoo list                         — Model Zoo listesi
    turk zoo bilgi <id>                   — model detayı
    turk zoo indir <id> [hedef]           — model dosyalarını indir/kopyala
    turk zoo calistir <id>                — Model Zoo betiğini çalıştır
    turk veri mnist [csv] [n]             — MNIST'i CSV'ye çevir (varsayılan 10000)
    turk repl                             — etkileşimli REPL modu
    turk -y | --yardim                    — bu yardım ekranı
    turk -V | --surum                     — sürümü yazdır

  Örnekler:
    turk run examples/xor.turk
    turk check examples/proje.turk
    turk veri mnist mnist_train.csv && turk run examples/turk_mnist.turk
    turk repl

  Desteklenen Komutlar (.turk içinde):
    model_olustur()
    katman_ekle(yogun(girdi, cikti, "aktivasyon"))
    katman_ekle(gommeli(kelime=1000, boyut=32))
    katman_ekle(evrisim1d(giris=1, cikis=8, cekirdek=3))
    katman_ekle(dropout(oran))  |  katman_ekle(batch_norm(ozellik_sayisi))
    derle(adam)  |  derle(sgd)  |  derle(adamw, cihaz=paralel)
    tohum(42)                              — sonuçları tekrarlanabilir yap
    veri_yukle("veri.csv", bolme=0.2)  |  veri_yukle("xor")
    metin_veri_yukle("yorumlar.csv", metin="metin", etiket="etiket")
    dil_verisi_yukle("adlar.txt", bolme=0.1)  |  metin_uret("kara", sicaklik=0.8)
    egit(epoch, batch_boyutu)
    degerlendir()  |  dogruluk()
    tahmin([[0.0, 1.0]])  |  tahmin_metin("çok güzel")
    kaydet("model.json")  |  yukle("model.json")
    modeli_ikili_kaydet("model.bin")  |  modeli_ikili_yukle("model.bin")
    onnx_disa_aktar("model.onnx")  |  onnx_ice_aktar("model.onnx")
    sozluk_kaydet("sozluk.json")  |  sozluk_yukle("sozluk.json")
    model_bilgisi()  |  cihaz_bilgisi()
    model_zoo()  |  model_indir("xor")  |  model_calistir("xor")

  Ayrıntılı başvuru: docs/dil_referansi.md
"#;

// ─── Ana Giriş ─────────────────────────────────────────────────────────────
fn main() {
    Builder::new()
        .filter_module("turk", LevelFilter::Info)
        .filter_level(LevelFilter::Warn)
        .init();

    // Windows'ta ana iş parçacığının yığını 1 MB: betikler geniş yığında çalışır
    if let Err(e) = betik::genis_yiginda(run) {
        // Betik hataları kaynak satırıyla birlikte zaten gösterildi; ikinci kez basma
        if !HATA_GOSTERILDI.load(std::sync::atomic::Ordering::Relaxed) {
            eprintln!("\n  \x1b[31m✗ Hata:\x1b[0m {e}\n");
        }
        process::exit(1);
    }
}

/// `betik_hatasini_goster` çalıştıysa true olur.
static HATA_GOSTERILDI: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn run() -> Result<()> {
    let args: Vec<String> = env::args().collect();

    match args.get(1).map(String::as_str) {
        // ── turk run <dosya> ───────────────────────────────────────────────
        Some("run") | Some("calistir") => {
            let sessiz = |a: &String| a == "--sessiz";
            if args[2..].iter().any(sessiz) {
                // Yalnız betiğin çıktısı ve uyarılar kalır
                log::set_max_level(LevelFilter::Warn);
            }
            let dosya = args[2..].iter().find(|a| !sessiz(a)).ok_or_else(|| {
                TurkError::SyntaxError(
                    "Dosya yolu belirtilmedi. Örnek: turk run examples/proje.turk".into(),
                )
            })?;
            dosyayi_calistir(dosya)
        }

        // ── turk check <dosya> ─────────────────────────────────────────────
        Some("check") | Some("denetle") => {
            let kati = args[2..].iter().any(|a| a == "--kati" || a == "--katı");
            let json = args[2..].iter().any(|a| a == "--json");
            let dosya = args[2..]
                .iter()
                .find(|a| !a.starts_with("--"))
                .ok_or_else(|| {
                    TurkError::SyntaxError(
                        "Dosya yolu belirtilmedi. Örnek: turk check examples/proje.turk".into(),
                    )
                })?;
            if let Some(s) = args[2..].iter().find(|a| {
                a.starts_with("--") && !matches!(a.as_str(), "--kati" | "--katı" | "--json")
            }) {
                return Err(TurkError::SyntaxError(format!(
                    "Bilinmeyen 'turk denetle' seçeneği: '{s}'. Geçerli: --kati, --json"
                )));
            }
            if json {
                return dosyayi_kontrol_et_json(dosya, kati);
            }
            dosyayi_kontrol_et(dosya, kati)
        }

        // ── turk bicimle [--denetle] <yol>... ───────────────────────────────
        Some("bicimle") | Some("biçimle") | Some("fmt") => bicimle_komutu(&args[2..]),

        // ── turk export <model.json> [out.onnx | out.onnx.json] ─────────────────────
        Some("export") => {
            let json = args.get(2).ok_or_else(|| {
                TurkError::SyntaxError(
                    "Model JSON yolu belirtilmedi. Örnek: turk export model.json".into(),
                )
            })?;
            let out = args.get(3).map(String::as_str).unwrap_or("model.onnx.json");
            model_json_onnx_aktar(json, out)
        }

        // ── turk cihaz ─────────────────────────────────────────────────────
        Some("cihaz") => {
            // Eski bir sürüm yeni bir alt komutu sessizce yok saymasın
            if let Some(alt) = args
                .get(2)
                .filter(|a| !matches!(a.as_str(), "olc" | "cikarim" | "egitim"))
            {
                return Err(TurkError::SyntaxError(format!(
                    "Bilinmeyen 'turk cihaz' alt komutu: '{alt}'. Geçerli olanlar: \
                     olc [boyut], cikarim [örnek], egitim [cnn] [örnek]"
                )));
            }
            println!("{BANNER}");
            println!("{}", cihaz_listesi_metin());
            if args.get(2).map(String::as_str) == Some("olc") {
                let boyut = match args.get(3) {
                    Some(b) => b.parse::<usize>().map_err(|_| {
                        TurkError::SyntaxError(format!("Geçersiz boyut: '{b}' (ör. 1024)"))
                    })?,
                    None => 1024,
                };
                let satirlar = turk::hesap::cihaz_olcumu(boyut, 5)?;
                println!("{}", turk::hesap::olcum_metni(boyut, &satirlar));
            }
            if args.get(2).map(String::as_str) == Some("cikarim") {
                let ornek = match args.get(3) {
                    Some(b) => b.parse::<usize>().ok().filter(|&n| n > 0).ok_or_else(|| {
                        TurkError::SyntaxError(format!("Geçersiz örnek sayısı: '{b}' (ör. 256)"))
                    })?,
                    None => 256,
                };
                print!("{}", turk::model::cikarim_olcum_metni(ornek, 5)?);
            }
            if args.get(2).map(String::as_str) == Some("egitim") {
                // turk cihaz egitim [cnn] [örnek]
                let cnn = args.get(3).map(String::as_str) == Some("cnn");
                let ornek = match args.get(if cnn { 4 } else { 3 }) {
                    Some(b) => b.parse::<usize>().ok().filter(|&n| n > 0).ok_or_else(|| {
                        TurkError::SyntaxError(format!(
                            "Geçersiz örnek sayısı: '{b}' (ör. 8192; CNN için 'cnn 2048')"
                        ))
                    })?,
                    None if cnn => 2048,
                    None => 8192,
                };
                print!("{}", turk::model::egitim_olcum_metni(ornek, 3, cnn)?);
            }
            Ok(())
        }

        // ── turk veri mnist [cikti.csv] [satir] ──────────────────────────
        Some("veri") | Some("data") => match args.get(2).map(String::as_str) {
            Some("mnist") => {
                let cikti = args.get(3).map(String::as_str).unwrap_or("mnist_train.csv");
                let satir = match args.get(4) {
                    Some(s) => s.parse::<usize>().ok().filter(|&n| n > 0).ok_or_else(|| {
                        TurkError::SyntaxError(format!(
                            "Satır sayısı pozitif tamsayı olmalı, gelen: '{s}'"
                        ))
                    })?,
                    None => 10_000,
                };
                println!("  MNIST indiriliyor ({satir} örnek) → {cikti}");
                let n = turk::veri::mnist_csv_indir(std::path::Path::new(cikti), satir)?;
                println!("  \x1b[32m✓\x1b[0m {cikti} yazıldı: {n} satır, 784 piksel + label\n");
                Ok(())
            }
            diger => Err(TurkError::SyntaxError(format!(
                "Bilinmeyen veri alt komutu: '{}'. Geçerli: mnist \
                 (örnek: turk veri mnist mnist_train.csv 5000)",
                diger.unwrap_or("")
            ))),
        },

        // ── turk zoo list|bilgi|indir|calistir ────────────────────────────
        Some("zoo") => {
            let alt = args.get(2).map(String::as_str).unwrap_or("list");
            match alt {
                "list" | "liste" => {
                    println!("{BANNER}");
                    println!("{}", zoo_listesi_metin());
                    Ok(())
                }
                "bilgi" | "info" => {
                    let id = args.get(3).ok_or_else(|| {
                        TurkError::SyntaxError(
                            "Model id belirtilmedi. Örnek: turk zoo bilgi xor".into(),
                        )
                    })?;
                    println!("{}", model_bilgi_metin(id)?);
                    Ok(())
                }
                "indir" | "download" => {
                    let id = args.get(3).ok_or_else(|| {
                        TurkError::SyntaxError(
                            "Model id belirtilmedi. Örnek: turk zoo indir xor".into(),
                        )
                    })?;
                    let hedef = args.get(4).map(|s| s.as_str());
                    let yol = model_indir(id, hedef.map(std::path::Path::new))?;
                    println!("  \x1b[32m✓\x1b[0m Model indirildi: {}\n", yol.display());
                    Ok(())
                }
                "calistir" | "run" => {
                    let id = args.get(3).ok_or_else(|| {
                        TurkError::SyntaxError(
                            "Model id belirtilmedi. Örnek: turk zoo calistir xor".into(),
                        )
                    })?;
                    zoo_model_calistir(id)
                }
                other => Err(TurkError::SyntaxError(format!(
                    "Bilinmeyen zoo alt komutu: '{other}'. \
                     Geçerli: list, bilgi, indir, calistir"
                ))),
            }
        }

        // ── turk repl ─────────────────────────────────────────────────────
        Some("repl") => {
            println!("{BANNER}");
            println!("  Sürüm: {VERSIYON}  |  Etkileşimli Mod");
            println!("  Yardım: yardim   Çıkmak için: cikis  ya da  exit\n");
            etkisesimli_mod()
        }

        // ── sürüm ─────────────────────────────────────────────────────────
        Some("-V") | Some("--version") | Some("--surum") | Some("surum") => {
            println!("turk {VERSIYON}");
            Ok(())
        }

        // ── yardım ────────────────────────────────────────────────────────
        Some("-y") | Some("--yardim") | Some("help") | Some("-h") | Some("--help") => {
            println!("{BANNER}");
            println!("  Sürüm: {VERSIYON}");
            println!("{KULLANIM}");
            Ok(())
        }

        // ── tek argüman → doğrudan dosya yolu kabul et (backwards compat) ─
        Some(arg) if arg.ends_with(".turk") => dosyayi_calistir(arg),

        // ── bilinmeyen / argümansız ────────────────────────────────────────
        _ => {
            if args.len() <= 1 {
                println!("{BANNER}");
                println!("{KULLANIM}");
                // Argüman yoksa REPL'i aç
                println!("  (Argüman verilmedi — etkileşimli mod başlatılıyor)");
                println!("  Yardım: yardim   Çıkmak için: cikis  ya da  exit\n");
                etkisesimli_mod()
            } else {
                Err(TurkError::SyntaxError(format!(
                    "Bilinmeyen komut: '{}'. `turk --yardim` ile kullanımı görün.",
                    args[1]
                )))
            }
        }
    }
}

// ─── Dosya Çalıştırıcı ─────────────────────────────────────────────────────
/// Komut sonucunu yazdırır. Çok satırlı metinler (model özeti, tahminler)
/// ilk satır "→" ile, sonrakiler aynı girintiyle hizalı basılır; kutu
/// biçimli çıktılar okun önünde değil kendi satırlarında başlar.
fn deger_yazdir(deger: &Value) {
    let metin = match deger {
        Value::None => return,
        Value::Number(n) => n.to_string(),
        Value::Text(t) => t.clone(),
        diger => format!("{diger:?}"),
    };
    let mut satirlar = metin.lines();
    if metin.starts_with('╔') {
        for satir in satirlar {
            println!("  {satir}");
        }
        return;
    }
    if let Some(ilk) = satirlar.next() {
        println!("  \x1b[32m→\x1b[0m {ilk}");
    }
    for satir in satirlar {
        println!("    {satir}");
    }
}

fn dosyayi_calistir(dosya_yolu: &str) -> Result<()> {
    let yol = Path::new(dosya_yolu);

    // Uzantı kontrolü (uyarı, hata değil)
    if yol.extension().and_then(|e| e.to_str()) != Some("turk") {
        eprintln!(
            "  \x1b[33m⚠ Uyarı:\x1b[0m '{dosya_yolu}' .turk uzantılı değil, yine de çalıştırılıyor."
        );
    }

    let icerik = fs::read_to_string(yol)
        .map_err(|e| TurkError::IOError(format!("'{dosya_yolu}' okunamadı: {e}")))?;

    println!();
    println!("  \x1b[35m◈\x1b[0m \x1b[1mTÜRK\x1b[0m çalıştırılıyor: \x1b[36m{dosya_yolu}\x1b[0m");
    println!("  \x1b[90m{}\x1b[0m", "─".repeat(54));

    let mut dil = TurkDil::new();
    let sonuc = betik::dosya_calistir(&mut dil, yol, &icerik, false, &mut |olay| match olay {
        BetikOlay::KomutBasliyor { satir, kaynak } => info!("[{satir:>3}] {kaynak}"),
        BetikOlay::KomutSonucu { deger, .. } => deger_yazdir(deger),
        // Betiğin kendi çıktısı olduğu gibi yazılır
        BetikOlay::Yazdir(metin) => std::println!("  {metin}"),
    });

    match sonuc {
        Ok(ozet) => {
            println!("  \x1b[90m{}\x1b[0m", "─".repeat(54));
            println!(
                "  \x1b[32m✓\x1b[0m Tamamlandı — {} komut, {} satır.\n",
                ozet.komut_sayisi,
                icerik.lines().count()
            );
            Ok(())
        }
        Err(e) => {
            betik_hatasini_goster(&icerik, &e);
            Err(e)
        }
    }
}

/// Hata mesajındaki bir konum: `[yol] Satır N, sütun M: mesaj`. Yol (`kullan`
/// ile yüklenen dosya) ve sütun isteğe bağlıdır.
struct Konum<'a> {
    yol: Option<&'a str>,
    satir: usize,
    sutun: Option<usize>,
    mesaj: &'a str,
}

fn konum_ayikla(satir: &str) -> Option<Konum<'_>> {
    let bas = satir.find("Satır ")?;
    let yol = satir[..bas]
        .strip_suffix("] ")
        .and_then(|o| o.rfind('[').map(|i| &o[i + 1..]));
    let sonra = &satir[bas + "Satır ".len()..];
    let rakam = sonra.find(|c: char| !c.is_ascii_digit())?;
    let no = sonra[..rakam].parse().ok()?;
    let sonra = &sonra[rakam..];
    let (sutun, mesaj) = match sonra.strip_prefix(", sütun ") {
        Some(s) => {
            let (sutun, mesaj) = s.split_once(": ")?;
            (Some(sutun.trim().parse().ok()?), mesaj)
        }
        None => (None, sonra.strip_prefix(": ")?),
    };
    Some(Konum {
        yol,
        satir: no,
        sutun,
        mesaj,
    })
}

/// Hatayı kaynak satırıyla gösterir: her konum için satır ve sütun biliniyorsa
/// altında `^` işareti. `kullan` ile yüklenen dosyadaki hatada satır o dosyadan
/// okunur.
fn betik_hatasini_goster(kaynak: &str, e: &TurkError) {
    let mesaj = e.to_string();
    let mut dosyalar: std::collections::HashMap<String, Option<String>> = Default::default();
    let mut goster = |k: &Konum| {
        let icerik = match k.yol {
            Some(y) => dosyalar
                .entry(y.to_string())
                .or_insert_with(|| fs::read_to_string(y).ok())
                .as_deref(),
            None => Some(kaynak),
        };
        if let Some(s) = icerik.and_then(|i| i.lines().nth(k.satir.saturating_sub(1))) {
            let no = k.satir;
            eprintln!("  \x1b[90m{no:>4} │\x1b[0m {s}");
            if let Some(sutun) = k.sutun {
                eprintln!(
                    "  \x1b[90m     │\x1b[0m {}\x1b[31m^\x1b[0m",
                    " ".repeat(sutun.saturating_sub(1))
                );
            }
        }
    };
    let konumlular: Vec<Konum> = mesaj.lines().filter_map(konum_ayikla).collect();
    match konumlular.as_slice() {
        [] => eprintln!("  \x1b[31m✗\x1b[0m {e}"),
        // Tek hata: türüyle birlikte bütün mesaj
        [k] if mesaj.lines().count() == 1 => {
            eprintln!("  \x1b[31m✗\x1b[0m {e}");
            goster(k);
        }
        _ => {
            if konumlular.len() > 1 || konum_ayikla(mesaj.lines().next().unwrap_or("")).is_none() {
                eprintln!("  \x1b[31m✗\x1b[0m {}", mesaj.lines().next().unwrap_or(""));
            }
            for k in &konumlular {
                let sutun = k.sutun.map(|s| format!(", sütun {s}")).unwrap_or_default();
                let dosya = k.yol.map(|y| format!("[{y}] ")).unwrap_or_default();
                eprintln!(
                    "  \x1b[31m✗\x1b[0m {dosya}Satır {}{sutun}: {}",
                    k.satir, k.mesaj
                );
                goster(k);
            }
        }
    }
    eprintln!();
    HATA_GOSTERILDI.store(true, std::sync::atomic::Ordering::Relaxed);
}

// ─── Statik Analiz (check) ─────────────────────────────────────────────────
/// `kati`: uyarı varsa denetim başarısız sayılır.
fn dosyayi_kontrol_et(dosya_yolu: &str, kati: bool) -> Result<()> {
    let yol = Path::new(dosya_yolu);

    let icerik = fs::read_to_string(yol)
        .map_err(|e| TurkError::IOError(format!("'{dosya_yolu}' okunamadı: {e}")))?;

    println!();
    println!(
        "  \x1b[35m◈\x1b[0m \x1b[1mTÜRK CHECK\x1b[0m — statik analiz: \x1b[36m{dosya_yolu}\x1b[0m"
    );
    println!("  \x1b[90m{}\x1b[0m", "─".repeat(54));

    let (uyarilar, sonuc) = statik_analiz(yol, &icerik);
    for u in &uyarilar {
        eprintln!("  \x1b[33m⚠ Uyarı:\x1b[0m {u}");
        if let Some(k) = konum_ayikla(u) {
            if let Some(s) = icerik.lines().nth(k.satir.saturating_sub(1)) {
                eprintln!("  \x1b[90m{:>4} │\x1b[0m {s}", k.satir);
            }
        }
    }

    match sonuc {
        Ok(ozet) => {
            println!("  \x1b[90m{}\x1b[0m", "─".repeat(54));
            let uyari = match uyarilar.len() {
                0 => String::new(),
                n => format!(", {n} uyarı"),
            };
            if kati && !uyarilar.is_empty() {
                return Err(TurkError::SemanticError(format!(
                    "{} uyarı var (--kati: uyarılar hata sayılır)",
                    uyarilar.len()
                )));
            }
            println!(
                "  \x1b[32m✓\x1b[0m Statik analiz geçti — {} komut, {} satır{uyari}.\n",
                ozet.komut_sayisi,
                icerik.lines().count()
            );
            Ok(())
        }
        Err(e) => {
            eprintln!("  \x1b[31m✗ STATİK HATA\x1b[0m");
            betik_hatasini_goster(&icerik, &e);
            Err(e)
        }
    }
}

/// `turk denetle`in adımları: uyarılar (linter; çıkış kodunu değiştirmez,
/// sözdizimi hatasında boş), çalıştırmadan ad ve argüman denetimi, sonra model
/// komutlarının eğitimsiz işletilmesi.
fn statik_analiz(yol: &Path, icerik: &str) -> (Vec<String>, Result<betik::BetikOzeti>) {
    let uyarilar = betik::uyarilar(icerik).unwrap_or_default();
    let sonuc = betik::anlamsal_denetle(icerik, Some(yol)).and_then(|()| {
        let mut dil = TurkDil::new();
        betik::dosya_calistir(&mut dil, yol, icerik, true, &mut |olay| {
            if let BetikOlay::KomutBasliyor { satir, kaynak } = olay {
                info!("[{satir:>3}] ✓ {kaynak}");
            }
        })
    });
    (uyarilar, sonuc)
}

/// `turk denetle --json`: bulguları stdout'un son satırına tek satırlık JSON olarak yazar:
/// `{"bulgular":[{"tur":"hata"|"uyari","satir":N|null,"sutun":N|null,"dosya":yol|null,"mesaj":"..."}]}`.
/// `satir` 1'den başlar; `dosya` yalnızca `kullan` ile alınan dosyadaki bulguda doludur.
/// Hata varsa (ya da `--kati` ile uyarı varsa) çıkış kodu 1 olur.
fn dosyayi_kontrol_et_json(dosya_yolu: &str, kati: bool) -> Result<()> {
    let yol = Path::new(dosya_yolu);
    let icerik = fs::read_to_string(yol)
        .map_err(|e| TurkError::IOError(format!("'{dosya_yolu}' okunamadı: {e}")))?;
    let (uyarilar, sonuc) = statik_analiz(yol, &icerik);

    let mut bulgular: Vec<String> = uyarilar.iter().map(|u| bulgu_json("uyari", u)).collect();
    let hata_var = sonuc.is_err();
    if let Err(e) = &sonuc {
        let mesaj = e.to_string();
        let konumlu: Vec<&str> = mesaj
            .lines()
            .filter(|s| konum_ayikla(s).is_some())
            .collect();
        if konumlu.is_empty() {
            bulgular.push(bulgu_json("hata", &mesaj));
        } else {
            bulgular.extend(konumlu.into_iter().map(|s| bulgu_json("hata", s)));
        }
    }
    println!("{{\"bulgular\":[{}]}}", bulgular.join(","));

    if hata_var || (kati && !uyarilar.is_empty()) {
        // Bulgular JSON'da; insan için ikinci bir hata metni basılmasın
        HATA_GOSTERILDI.store(true, std::sync::atomic::Ordering::Relaxed);
        return Err(TurkError::SemanticError("denetim başarısız".into()));
    }
    Ok(())
}

/// Bir bulgu satırını (`[yol] Satır N, sütun M: mesaj`) JSON nesnesine çevirir.
fn bulgu_json(tur: &str, satir: &str) -> String {
    let sayi = |n: Option<usize>| n.map_or("null".to_string(), |n| n.to_string());
    match konum_ayikla(satir) {
        Some(k) => format!(
            "{{\"tur\":\"{tur}\",\"satir\":{},\"sutun\":{},\"dosya\":{},\"mesaj\":{}}}",
            k.satir,
            sayi(k.sutun),
            k.yol.map_or("null".to_string(), json_metin),
            json_metin(k.mesaj)
        ),
        None => format!(
            "{{\"tur\":\"{tur}\",\"satir\":null,\"sutun\":null,\"dosya\":null,\"mesaj\":{}}}",
            json_metin(satir)
        ),
    }
}

/// JSON metin değeri (tırnaklı, kaçışlı).
fn json_metin(s: &str) -> String {
    let mut j = String::with_capacity(s.len() + 2);
    j.push('"');
    for c in s.chars() {
        match c {
            '"' => j.push_str("\\\""),
            '\\' => j.push_str("\\\\"),
            '\n' => j.push_str("\\n"),
            '\r' => j.push_str("\\r"),
            '\t' => j.push_str("\\t"),
            c if (c as u32) < 0x20 || c == '\u{2028}' || c == '\u{2029}' => {
                j.push_str(&format!("\\u{:04x}", c as u32))
            }
            c => j.push(c),
        }
    }
    j.push('"');
    j
}

/// `turk bicimle`: dosyaları ve klasörlerdeki `.turk` / `.türk` dosyalarını biçimlendirir.
/// `--denetle` ile hiçbir dosyaya yazmaz; biçimsiz dosya varsa hata döner (CI için).
fn bicimle_komutu(argumanlar: &[String]) -> Result<()> {
    let mut denetle = false;
    let mut yollar = Vec::new();
    for a in argumanlar {
        match a.as_str() {
            "--denetle" | "--check" => denetle = true,
            s if s.starts_with('-') => {
                return Err(TurkError::SyntaxError(format!(
                    "Bilinmeyen 'turk bicimle' seçeneği: '{s}'. Geçerli: --denetle"
                )))
            }
            _ => yollar.push(std::path::PathBuf::from(a)),
        }
    }
    if yollar.is_empty() {
        return Err(TurkError::SyntaxError(
            "Dosya ya da klasör belirtilmedi. Örnek: turk bicimle examples/xor.turk".into(),
        ));
    }

    let mut dosyalar = Vec::new();
    for yol in &yollar {
        let bilgi = fs::metadata(yol)
            .map_err(|e| TurkError::IOError(format!("'{}' okunamadı: {e}", yol.display())))?;
        if bilgi.is_dir() {
            turk_dosyalarini_topla(yol, &mut dosyalar)?;
        } else {
            dosyalar.push(yol.clone());
        }
    }

    let (mut degisen, mut hatali) = (0usize, 0usize);
    for dosya in &dosyalar {
        let goster = dosya.display();
        let sonuc = fs::read_to_string(dosya)
            .map_err(|e| TurkError::IOError(format!("'{goster}' okunamadı: {e}")))
            .and_then(|icerik| Ok((betik::bicimle(&icerik)?, icerik)));
        let (bicimli, icerik) = match sonuc {
            Ok(v) => v,
            Err(e) => {
                hatali += 1;
                eprintln!("  \x1b[31m✗\x1b[0m {goster}: {e}");
                continue;
            }
        };
        if bicimli == icerik {
            continue;
        }
        degisen += 1;
        if denetle {
            println!("  \x1b[33m•\x1b[0m biçimsiz: {goster}");
        } else if let Err(e) = guvenli_yaz(dosya, &bicimli) {
            hatali += 1;
            eprintln!("  \x1b[31m✗\x1b[0m {goster}: {e}");
        } else {
            println!("  \x1b[32m✓\x1b[0m biçimlendirildi: {goster}");
        }
    }

    let toplam = dosyalar.len();
    if hatali > 0 {
        return Err(TurkError::SyntaxError(format!(
            "{hatali} dosya biçimlendirilemedi ({toplam} dosyadan); bu dosyalar değiştirilmedi"
        )));
    }
    if denetle && degisen > 0 {
        return Err(TurkError::SyntaxError(format!(
            "{degisen} dosya biçimsiz ({toplam} dosyadan). Düzeltmek için: turk bicimle <yol>"
        )));
    }
    let ozet = if denetle {
        "biçimli".to_string()
    } else {
        format!("biçimli, {degisen} dosya değişti")
    };
    println!("  \x1b[32m✓\x1b[0m {toplam} dosya {ozet}.");
    Ok(())
}

/// Klasördeki `.turk` / `.türk` dosyaları (alt klasörler dahil, sıralı).
/// Gizli klasörler, `target` ve sembolik bağlantılar atlanır.
fn turk_dosyalarini_topla(klasor: &Path, dosyalar: &mut Vec<std::path::PathBuf>) -> Result<()> {
    let oku = |e: io::Error| TurkError::IOError(format!("'{}' okunamadı: {e}", klasor.display()));
    let mut girdiler = fs::read_dir(klasor)
        .map_err(oku)?
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(oku)?;
    girdiler.sort_by_key(|g| g.file_name());
    for girdi in girdiler {
        let yol = girdi.path();
        let tur = girdi.file_type().map_err(oku)?;
        let ad = girdi.file_name();
        let ad = ad.to_string_lossy();
        if tur.is_dir() {
            if !ad.starts_with('.') && ad != "target" {
                turk_dosyalarini_topla(&yol, dosyalar)?;
            }
        } else if tur.is_file()
            && matches!(
                yol.extension().and_then(|u| u.to_str()),
                Some("turk" | "türk")
            )
        {
            dosyalar.push(yol);
        }
    }
    Ok(())
}

/// Dosyayı yarıda kalmayacak biçimde yazar: aynı klasörde yeni bir geçici dosyaya
/// yazıp özgün dosyanın yerine taşır. Hata olursa özgün dosya olduğu gibi kalır.
/// Sembolik bağlantı verilirse bağlantının gösterdiği dosya yazılır; salt okunur
/// dosyaya yazılmaz.
fn guvenli_yaz(yol: &Path, icerik: &str) -> Result<()> {
    let hata = |e: io::Error| TurkError::IOError(format!("yazılamadı: {e}"));
    let hedef = fs::canonicalize(yol).map_err(hata)?;
    let izinler = fs::metadata(&hedef).map_err(hata)?.permissions();
    if izinler.readonly() {
        return Err(TurkError::IOError(
            "dosya salt okunur; değiştirilmedi".into(),
        ));
    }
    let ad = hedef
        .file_name()
        .ok_or_else(|| TurkError::IOError("geçersiz dosya adı".into()))?;
    let gecici = hedef.with_file_name(format!(".{}.bicimle.tmp", ad.to_string_lossy()));
    // `create_new`: aynı adda dosya ya da bağlantı varsa onun üzerine yazılmaz
    let mut dosya = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&gecici)
        .map_err(|e| {
            TurkError::IOError(format!(
                "geçici dosya '{}' oluşturulamadı: {e}",
                gecici.display()
            ))
        })?;
    let sonuc = dosya
        .write_all(icerik.as_bytes())
        .and_then(|()| dosya.sync_all())
        .and_then(|()| {
            drop(dosya);
            fs::set_permissions(&gecici, izinler)?;
            fs::rename(&gecici, &hedef)
        });
    sonuc.map_err(|e| {
        let _ = fs::remove_file(&gecici);
        hata(e)
    })
}

fn model_json_onnx_aktar(json_yolu: &str, onnx_yolu: &str) -> Result<()> {
    println!();
    println!("  \x1b[35m◈\x1b[0m \x1b[1mTÜRK EXPORT\x1b[0m — {json_yolu} → {onnx_yolu}");
    let mut model = Sequential::new();
    model.load(json_yolu)?;
    export_onnx(&model, onnx_yolu)?;
    println!("  \x1b[32m✓\x1b[0m ONNX dışa aktarıldı: {onnx_yolu}\n");
    Ok(())
}

fn zoo_model_calistir(id: &str) -> Result<()> {
    println!();
    println!(
        "  \x1b[35m◈\x1b[0m \x1b[1mTÜRK ZOO\x1b[0m — model çalıştırılıyor: \x1b[36m{id}\x1b[0m"
    );
    println!("  \x1b[90m{}\x1b[0m", "─".repeat(54));

    let mut dil = TurkDil::new();
    dil.calistir(&format!("model_calistir(\"{id}\")"))?;

    println!("  \x1b[90m{}\x1b[0m", "─".repeat(54));
    println!("  \x1b[32m✓\x1b[0m Model Zoo tamamlandı.\n");
    Ok(())
}

// ─── REPL (Etkileşimli Mod) ────────────────────────────────────────────────
fn etkisesimli_mod() -> Result<()> {
    let mut dil = TurkDil::new();
    let mut oturum = betik::Oturum::default();
    let mut bekleyen = String::new();
    let stdin = io::stdin();
    let mut reader = stdin.lock();
    let mut giris = String::new();

    loop {
        if bekleyen.is_empty() {
            print!("\x1b[35m  turk>\x1b[0m ");
        } else {
            print!("\x1b[35m   ...>\x1b[0m ");
        }
        io::stdout().flush().ok();

        giris.clear();
        match reader.read_line(&mut giris) {
            Ok(0) => break, // EOF
            Err(e) => {
                eprintln!("  \x1b[31m✗\x1b[0m Okuma hatası: {e}");
                continue;
            }
            Ok(_) => {}
        }

        let komut = giris.trim();
        if bekleyen.is_empty()
            && (komut.is_empty() || komut.starts_with('#') || komut.starts_with("//"))
        {
            continue;
        }
        if bekleyen.is_empty() && matches!(komut, "yardim" | "yardım" | "help" | "?") {
            println!("{KULLANIM}");
            println!("  REPL: çıkmak için `cikis` (ya da `çıkış`, `exit`).\n");
            continue;
        }
        if bekleyen.is_empty()
            && matches!(
                komut,
                "çıkış" | "cikis" | "çık" | "cik" | "exit" | "quit" | "q"
            )
        {
            println!("\n  \x1b[35m◈\x1b[0m TÜRK kapanıyor. Görüşürüz!\n");
            break;
        }

        // "check <dosya>" komutunu REPL içinden de destekle
        if let Some(dosya) = komut.strip_prefix("check ") {
            if let Err(e) = dosyayi_kontrol_et(dosya.trim(), false) {
                error!("{e}");
            }
            continue;
        }

        // "run <dosya>" komutunu REPL içinden de destekle
        if let Some(dosya) = komut.strip_prefix("run ") {
            if let Err(e) = dosyayi_calistir(dosya.trim()) {
                error!("{e}");
            }
            continue;
        }

        // Çok satırlı blok: `{` kapanana kadar satır topla
        bekleyen.push_str(&giris);
        if betik::blok_acik_mi(&bekleyen) {
            continue;
        }
        let kaynak = std::mem::take(&mut bekleyen);

        let sonuc =
            betik::oturumda_calistir(
                &mut dil,
                &mut oturum,
                &kaynak,
                false,
                &mut |olay| match olay {
                    BetikOlay::KomutSonucu { deger, .. } => deger_yazdir(deger),
                    // Betiğin kendi çıktısı olduğu gibi yazılır
                    BetikOlay::Yazdir(metin) => std::println!("  {metin}"),
                    BetikOlay::KomutBasliyor { .. } => {}
                },
            );
        if let Err(e) = sonuc {
            eprintln!("  \x1b[31m✗\x1b[0m {e}");
        }
    }

    Ok(())
}

// ─── Testler ───────────────────────────────────────────────────────────────
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_metin_gecerli_kacislar() {
        assert_eq!(json_metin("a\"b\\c"), r#""a\"b\\c""#);
        assert_eq!(
            json_metin("x\ny\tz\u{1}\u{2028}ğ"),
            r#""x\ny\tz\u0001\u2028ğ""#
        );
    }

    #[test]
    fn bulgu_json_konumlu_ve_konumsuz() {
        assert_eq!(
            bulgu_json("hata", "[ayarlar.turk] Satır 3, sütun 7: 'x' yok"),
            r#"{"tur":"hata","satir":3,"sutun":7,"dosya":"ayarlar.turk","mesaj":"'x' yok"}"#
        );
        assert_eq!(
            bulgu_json("uyari", "Satır 2: u"),
            r#"{"tur":"uyari","satir":2,"sutun":null,"dosya":null,"mesaj":"u"}"#
        );
        assert_eq!(
            bulgu_json("hata", "G/Ç hatası: okunamadı"),
            r#"{"tur":"hata","satir":null,"sutun":null,"dosya":null,"mesaj":"G/Ç hatası: okunamadı"}"#
        );
    }

    #[test]
    fn test_model_olustur_komutu() {
        let mut dil = TurkDil::new();
        assert!(dil.calistir("model_olustur()").is_ok());
        assert!(dil.model.is_some());
    }

    #[test]
    fn test_dosya_bulunamadiysa_hata() {
        let sonuc = dosyayi_calistir("olmayan_dosya.turk");
        assert!(sonuc.is_err());
    }

    #[test]
    fn test_check_gecerli_script() {
        let gecici = tempfile::tempdir().unwrap();
        let dosya = gecici
            .path()
            .join("test_check_script.turk")
            .display()
            .to_string()
            .replace('\\', "/");
        let dosya = dosya.as_str();
        std::fs::write(
            dosya,
            "model_olustur()\n\
             katman_ekle(yogun(2, 4, \"relu\"))\n\
             katman_ekle(yogun(4, 1, \"sigmoid\"))\n\
             derle(adam)\n",
        )
        .unwrap();
        assert!(dosyayi_kontrol_et(dosya, false).is_ok());
    }

    #[test]
    fn test_check_boyut_uyumsuzlugu() {
        let gecici = tempfile::tempdir().unwrap();
        let dosya = gecici
            .path()
            .join("test_check_bad.turk")
            .display()
            .to_string()
            .replace('\\', "/");
        let dosya = dosya.as_str();
        std::fs::write(
            dosya,
            "model_olustur()\n\
             katman_ekle(yogun(2, 4, \"relu\"))\n\
             katman_ekle(yogun(8, 1, \"sigmoid\"))\n",
        )
        .unwrap();
        assert!(dosyayi_kontrol_et(dosya, false).is_err());
    }
}
