//! Lazy CSV veri akışı — yalnızca batch boyutu kadar satır bellekte tutulur.
//!
//! Satır ofset indeksi ile epoch başına karıştırma (shuffle) disk-dostu yapılır.
//! `bolme` parametresi ile doğrulama kümesi ayrılır (val set bellekte tutulur).

use std::fs::File;
use std::io::{BufRead, BufReader, Seek, SeekFrom};

use crate::rastgele::uretec;
use ndarray::Array2;
use rand::seq::SliceRandom;

use crate::dtype::Float;
use crate::error::{Result, TurkError};

/// Her veri satırının dosyadaki byte ofseti.
#[derive(Debug, Clone)]
pub struct CsvSatirIndeksi {
    pub satir_ofsetleri: Vec<u64>,
    pub toplam_satir: usize,
}

/// CSV dosyasının şeması (başlık analizi sonrası sabit metadata).
#[derive(Debug, Clone)]
pub struct CsvSemasi {
    pub kaynak: String,
    pub hedef_idx: usize,
    pub n_sutun: usize,
    pub ozellik_sayisi: usize,
    pub baslik_var: bool,
    /// Sütun ayırıcı: `,` (varsayılan), `;` ya da sekme. `;` ve sekmede
    /// ondalık virgül (`1,5`) de kabul edilir (Türkçe Excel CSV'leri).
    pub ayirici: char,
    pub indeks: CsvSatirIndeksi,
    /// Eğitimde kullanılacak satır indeksleri (0..toplam_satir aralığından).
    pub egitim_satirlari: Vec<usize>,
}

/// Diskten batch batch okuyan veri kaynağı.
#[derive(Debug, Clone)]
pub struct CsvVeriAkisi {
    sema: CsvSemasi,
    /// Doğrulama kümesi (bir kez yüklenir, epoch boyunca bellekte kalır).
    val_onbellek: Option<(Array2<Float>, Array2<Float>)>,
    pub bolme_orani: Option<Float>,
    /// Bellek içi eğitim verisi (WASM / sentetik). Set ise disk okunmaz.
    egitim_onbellek: Option<(Array2<Float>, Array2<Float>)>,
}

impl CsvVeriAkisi {
    /// Dosyayı açar, satır indeksini oluşturur; tüm satırlar RAM'e alınmaz.
    pub fn yeni(dosya_yolu: &str, hedef_kolon: Option<&str>) -> Result<Self> {
        Self::yeni_bolme(dosya_yolu, hedef_kolon, None)
    }

    /// `bolme_orani` verilirse (örn. 0.2) verinin %20'si doğrulama kümesine ayrılır.
    pub fn yeni_bolme(
        dosya_yolu: &str,
        hedef_kolon: Option<&str>,
        bolme_orani: Option<Float>,
    ) -> Result<Self> {
        Self::yeni_bolme_with_progress(dosya_yolu, hedef_kolon, bolme_orani, None::<fn(usize)>)
    }

    /// İndeksleme sırasında her N satırda bir `on_satir(satir_sayisi)` çağrılır (GUI ilerlemesi).
    pub fn yeni_bolme_with_progress<F>(
        dosya_yolu: &str,
        hedef_kolon: Option<&str>,
        bolme_orani: Option<Float>,
        mut on_satir: Option<F>,
    ) -> Result<Self>
    where
        F: FnMut(usize),
    {
        if let Some(orani) = bolme_orani {
            if !(0.0..1.0).contains(&orani) {
                return Err(TurkError::ValueError(format!(
                    "bolme oranı 0 ile 1 arasında olmalı, gelen: {orani}"
                )));
            }
        }

        let (mut sema, indeks) = csv_semasi_ve_indeks(dosya_yolu, hedef_kolon, &mut on_satir)?;

        let (egitim_satirlari, val_satirlari) = satir_bol(&indeks, bolme_orani);

        sema.indeks = indeks;
        sema.egitim_satirlari = egitim_satirlari.clone();

        let val_onbellek = if val_satirlari.is_empty() {
            None
        } else {
            if let Some(cb) = &mut on_satir {
                cb(0); // doğrulama kümesi okunuyor sinyali
            }
            Some(satirlari_oku(&sema, &val_satirlari)?)
        };

        Ok(Self {
            sema,
            val_onbellek,
            bolme_orani,
            egitim_onbellek: None,
        })
    }

    /// Bellek içi (disk kullanmayan) veri akışı — WASM / sentetik XOR vb.
    pub fn bellekten(
        kaynak: &str,
        x: Array2<Float>,
        y: Array2<Float>,
        bolme_orani: Option<Float>,
    ) -> Result<Self> {
        if x.nrows() == 0 {
            return Err(TurkError::DataError("Bellek verisi boş olamaz".into()));
        }
        if x.nrows() != y.nrows() {
            return Err(TurkError::DataError(format!(
                "X/Y satır sayısı uyumsuz: {} vs {}",
                x.nrows(),
                y.nrows()
            )));
        }
        if let Some(orani) = bolme_orani {
            if !(0.0..1.0).contains(&orani) {
                return Err(TurkError::ValueError(format!(
                    "bolme oranı 0 ile 1 arasında olmalı, gelen: {orani}"
                )));
            }
        }

        let ozellik_sayisi = x.ncols();
        let (egitim_idx, val_idx) = bellek_bol(x.nrows(), bolme_orani);

        let mut x_train = Array2::<Float>::zeros((egitim_idx.len(), ozellik_sayisi));
        let mut y_train = Array2::<Float>::zeros((egitim_idx.len(), y.ncols()));
        for (i, &src) in egitim_idx.iter().enumerate() {
            x_train.row_mut(i).assign(&x.row(src));
            y_train.row_mut(i).assign(&y.row(src));
        }

        let val_onbellek = if val_idx.is_empty() {
            None
        } else {
            let mut x_val = Array2::<Float>::zeros((val_idx.len(), ozellik_sayisi));
            let mut y_val = Array2::<Float>::zeros((val_idx.len(), y.ncols()));
            for (i, &src) in val_idx.iter().enumerate() {
                x_val.row_mut(i).assign(&x.row(src));
                y_val.row_mut(i).assign(&y.row(src));
            }
            Some((x_val, y_val))
        };

        Ok(Self::bellekten_ayrik(
            kaynak,
            (x_train, y_train),
            val_onbellek,
            bolme_orani,
        ))
    }

    /// Eğitim ve doğrulama kümeleri çağıran tarafından ayrılmış bellek içi veri.
    pub(crate) fn bellekten_ayrik(
        kaynak: &str,
        egitim: (Array2<Float>, Array2<Float>),
        dogrulama: Option<(Array2<Float>, Array2<Float>)>,
        bolme_orani: Option<Float>,
    ) -> Self {
        let egitim_sayisi = egitim.0.nrows();
        let n = egitim_sayisi + dogrulama.as_ref().map_or(0, |(x, _)| x.nrows());
        let ozellik_sayisi = egitim.0.ncols();
        let sema = CsvSemasi {
            kaynak: kaynak.to_string(),
            hedef_idx: ozellik_sayisi, // sentetik: hedef ayrı matriste
            n_sutun: ozellik_sayisi + egitim.1.ncols(),
            ozellik_sayisi,
            baslik_var: false,
            ayirici: ',',
            indeks: CsvSatirIndeksi {
                satir_ofsetleri: vec![0; n],
                toplam_satir: n,
            },
            egitim_satirlari: (0..egitim_sayisi).collect(),
        };
        Self {
            sema,
            val_onbellek: dogrulama,
            bolme_orani,
            egitim_onbellek: Some(egitim),
        }
    }

    /// Klasik XOR veri seti (4 örnek, 2 özellik).
    pub fn sentetik_xor(bolme_orani: Option<Float>) -> Result<Self> {
        let x = Array2::from_shape_vec((4, 2), vec![0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0])
            .map_err(|e| TurkError::DataError(format!("XOR X oluşturulamadı: {e}")))?;
        let y = Array2::from_shape_vec((4, 1), vec![0.0, 1.0, 1.0, 0.0])
            .map_err(|e| TurkError::DataError(format!("XOR Y oluşturulamadı: {e}")))?;
        Self::bellekten("sentetik:xor", x, y, bolme_orani)
    }

    /// İki ayrılabilir Gaussian küme — 240 örnek, 2 özellik, ikili sınıf.
    ///
    /// Deterministik (seed=42). `bolme=0.25` ile ~60 örnek doğrulama kümesi oluşur.
    pub fn sentetik_kume(bolme_orani: Option<Float>) -> Result<Self> {
        use rand::SeedableRng;
        use rand_distr::{Distribution, Normal};

        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        let n_per = 120usize;
        let sigma = 0.45;
        let c0 = Normal::new(-1.5, sigma)
            .map_err(|e| TurkError::DataError(format!("Normal dağılım: {e}")))?;
        let c1 = Normal::new(1.5, sigma)
            .map_err(|e| TurkError::DataError(format!("Normal dağılım: {e}")))?;

        let mut x = Array2::<Float>::zeros((n_per * 2, 2));
        let mut y = Array2::<Float>::zeros((n_per * 2, 1));

        for i in 0..n_per {
            x[[i, 0]] = crate::dtype::from_f64(c0.sample(&mut rng));
            x[[i, 1]] = crate::dtype::from_f64(c0.sample(&mut rng));
            y[[i, 0]] = 0.0;
            let j = i + n_per;
            x[[j, 0]] = crate::dtype::from_f64(c1.sample(&mut rng));
            x[[j, 1]] = crate::dtype::from_f64(c1.sample(&mut rng));
            y[[j, 0]] = 1.0;
        }

        Self::bellekten("sentetik:kume", x, y, bolme_orani)
    }

    /// Bellek içi eğitim matrisleri (WASM sentetik veri).
    pub fn egitim_matrisleri(&self) -> Option<(Array2<Float>, Array2<Float>)> {
        self.egitim_onbellek.clone()
    }

    pub fn kaynak(&self) -> &str {
        &self.sema.kaynak
    }

    pub fn ozellik_sayisi(&self) -> usize {
        self.sema.ozellik_sayisi
    }

    pub fn sema(&self) -> &CsvSemasi {
        &self.sema
    }

    pub fn egitim_satir_sayisi(&self) -> usize {
        self.sema.egitim_satirlari.len()
    }

    pub fn val_satir_sayisi(&self) -> usize {
        self.val_onbellek
            .as_ref()
            .map(|(x, _)| x.nrows())
            .unwrap_or(0)
    }

    /// Doğrulama tensörlerine erişim (varsa).
    /// Etiket matrisinin sütun sayısı: CSV için 1 (sınıf kimliği ya da değer),
    /// bellek içi veride (ör. çok sınıflı metin verisi, one-hot) matrisin genişliği.
    pub fn etiket_sutun_sayisi(&self) -> usize {
        self.egitim_onbellek
            .as_ref()
            .or(self.val_onbellek.as_ref())
            .map(|(_, y)| y.ncols())
            .unwrap_or(1)
    }

    pub fn val_veri(&self) -> Option<(&Array2<Float>, &Array2<Float>)> {
        self.val_onbellek.as_ref().map(|(x, y)| (x, y))
    }

    /// Bir epoch için batch iterator'ü döndürür (her çağrıda karıştırılmış okuma).
    pub fn epoch_batchleri(&self, batch_boyutu: usize) -> Result<CsvEpochOkuyucu> {
        let efektif = batch_boyutu.max(1);
        if efektif > self.sema.egitim_satirlari.len() {
            log::debug!(
                "batch_boyutu ({efektif}) egitim satir sayisindan ({}) buyuk — \
                 tek batch olarak okunacak",
                self.sema.egitim_satirlari.len()
            );
        }
        if let Some((x, y)) = &self.egitim_onbellek {
            CsvEpochOkuyucu::bellekten(x, y, efektif, true)
        } else {
            CsvEpochOkuyucu::ac(&self.sema, efektif, true)
        }
    }
}

/// Tek epoch boyunca diskten veya bellekten batch üreten iterator.
pub struct CsvEpochOkuyucu {
    file: Option<BufReader<File>>,
    sema: CsvSemasi,
    batch_boyutu: usize,
    okuma_sirasi: Vec<usize>,
    okuma_i: usize,
    bitti: bool,
    /// Bellek içi eğitim matrisleri (WASM / sentetik)
    bellek: Option<(Array2<Float>, Array2<Float>)>,
}

impl CsvEpochOkuyucu {
    pub fn ac(sema: &CsvSemasi, batch_boyutu: usize, karistir: bool) -> Result<Self> {
        if batch_boyutu == 0 {
            return Err(TurkError::ValueError("Batch boyutu sıfır olamaz.".into()));
        }
        if sema.egitim_satirlari.is_empty() {
            return Err(TurkError::DataError(
                "Eğitim satırı bulunamadı — CSV boş veya bolme=1.0 olabilir.".into(),
            ));
        }

        let mut okuma_sirasi = sema.egitim_satirlari.clone();
        if karistir {
            okuma_sirasi.shuffle(&mut uretec());
        }

        let file = File::open(&sema.kaynak)
            .map_err(|e| TurkError::IOError(format!("'{}' açılamadı: {e}", sema.kaynak)))?;

        Ok(Self {
            file: Some(BufReader::new(file)),
            sema: sema.clone(),
            batch_boyutu,
            okuma_sirasi,
            okuma_i: 0,
            bitti: false,
            bellek: None,
        })
    }

    /// Bellek içi matrislerden batch üretir (disk yok).
    pub fn bellekten(
        x: &Array2<Float>,
        y: &Array2<Float>,
        batch_boyutu: usize,
        karistir: bool,
    ) -> Result<Self> {
        if batch_boyutu == 0 {
            return Err(TurkError::ValueError("Batch boyutu sıfır olamaz.".into()));
        }
        if x.nrows() == 0 {
            return Err(TurkError::DataError("Eğitim satırı bulunamadı.".into()));
        }

        let mut okuma_sirasi: Vec<usize> = (0..x.nrows()).collect();
        if karistir {
            okuma_sirasi.shuffle(&mut uretec());
        }

        Ok(Self {
            file: None,
            sema: CsvSemasi {
                kaynak: "bellek".into(),
                hedef_idx: x.ncols(),
                n_sutun: x.ncols() + y.ncols(),
                ozellik_sayisi: x.ncols(),
                baslik_var: false,
                ayirici: ',',
                indeks: CsvSatirIndeksi {
                    satir_ofsetleri: vec![],
                    toplam_satir: x.nrows(),
                },
                egitim_satirlari: okuma_sirasi.clone(),
            },
            batch_boyutu,
            okuma_sirasi,
            okuma_i: 0,
            bitti: false,
            bellek: Some((x.clone(), y.clone())),
        })
    }

    fn satir_offsetten_oku(&mut self, satir_idx: usize) -> Result<String> {
        let file = self
            .file
            .as_mut()
            .ok_or_else(|| TurkError::IOError("Disk dosyası yok (bellek modu)".into()))?;
        let offset = self.sema.indeks.satir_ofsetleri[satir_idx];
        file.seek(SeekFrom::Start(offset))
            .map_err(|e| TurkError::IOError(format!("Seek hatası: {e}")))?;
        let mut satir = String::new();
        dosyadan_satir_oku(file, &mut satir)?;
        Ok(satir)
    }

    fn satir_isle(&self, ham: &str, satir_no: usize) -> Result<(Vec<Float>, Float)> {
        let degerler: Vec<Float> = ham
            .split(self.sema.ayirici)
            .enumerate()
            .map(|(sutun, s)| hucre_ayristir(s, satir_no, sutun, self.sema.ayirici))
            .collect::<Result<Vec<_>>>()?;

        if degerler.len() != self.sema.n_sutun {
            return Err(TurkError::DataError(format!(
                "{satir_no}. veri satırı: sütun sayısı uyumsuz: beklenen {}, gelen {}",
                self.sema.n_sutun,
                degerler.len()
            )));
        }

        let hedef = degerler[self.sema.hedef_idx];
        let ozellikler: Vec<Float> = degerler
            .into_iter()
            .enumerate()
            .filter(|(i, _)| *i != self.sema.hedef_idx)
            .map(|(_, v)| v)
            .collect();

        Ok((ozellikler, hedef))
    }

    fn matrise_cevir(
        &self,
        x_satirlar: Vec<Vec<Float>>,
        y_degerler: Vec<Float>,
    ) -> Result<(Array2<Float>, Array2<Float>)> {
        let n = x_satirlar.len();
        let d = self.sema.ozellik_sayisi;
        let mut x = Array2::<Float>::zeros((n, d));
        let mut y = Array2::<Float>::zeros((n, 1));

        for (i, (satir, etiket)) in x_satirlar.iter().zip(y_degerler.iter()).enumerate() {
            for (j, &v) in satir.iter().enumerate() {
                x[[i, j]] = v;
            }
            y[[i, 0]] = *etiket;
        }

        Ok((x, y))
    }

    fn sonraki_batch(&mut self) -> Result<Option<(Array2<Float>, Array2<Float>)>> {
        if self.okuma_i >= self.okuma_sirasi.len() {
            return Ok(None);
        }

        let bitis = (self.okuma_i + self.batch_boyutu).min(self.okuma_sirasi.len());
        let chunk: Vec<usize> = self.okuma_sirasi[self.okuma_i..bitis].to_vec();
        self.okuma_i = bitis;

        if let Some((x_all, y_all)) = &self.bellek {
            let n = chunk.len();
            let d = x_all.ncols();
            let c = y_all.ncols();
            let mut x = Array2::<Float>::zeros((n, d));
            let mut y = Array2::<Float>::zeros((n, c));
            for (i, &src) in chunk.iter().enumerate() {
                x.row_mut(i).assign(&x_all.row(src));
                y.row_mut(i).assign(&y_all.row(src));
            }
            return Ok(Some((x, y)));
        }

        let mut x_satirlar = Vec::with_capacity(chunk.len());
        let mut y_degerler = Vec::with_capacity(chunk.len());

        for satir_idx in chunk {
            let ham = self.satir_offsetten_oku(satir_idx)?;
            let satir = ham.trim();
            if satir.is_empty() {
                continue;
            }
            let (ozellikler, hedef) = self.satir_isle(satir, satir_idx + 1)?;
            x_satirlar.push(ozellikler);
            y_degerler.push(hedef);
        }

        if x_satirlar.is_empty() {
            Ok(None)
        } else {
            Ok(Some(self.matrise_cevir(x_satirlar, y_degerler)?))
        }
    }
}

impl Iterator for CsvEpochOkuyucu {
    type Item = Result<(Array2<Float>, Array2<Float>)>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.bitti {
            return None;
        }

        match self.sonraki_batch() {
            Ok(Some(batch)) => Some(Ok(batch)),
            Ok(None) => {
                self.bitti = true;
                None
            }
            Err(e) => {
                self.bitti = true;
                Some(Err(e))
            }
        }
    }
}

/// CSV başlığını okuyup şema metadata'sını döndürür.
pub fn csv_semasi_oku(dosya_yolu: &str, hedef_kolon: Option<&str>) -> Result<CsvSemasi> {
    let (sema, _) = csv_semasi_ve_indeks(dosya_yolu, hedef_kolon, &mut None::<fn(usize)>)?;
    Ok(sema)
}

fn csv_semasi_ve_indeks<F>(
    dosya_yolu: &str,
    hedef_kolon: Option<&str>,
    on_satir: &mut Option<F>,
) -> Result<(CsvSemasi, CsvSatirIndeksi)>
where
    F: FnMut(usize),
{
    let file = File::open(dosya_yolu).map_err(|e| {
        // MNIST dosyası yoksa nasıl elde edileceğini söyle
        let ipucu = if dosya_yolu.to_lowercase().contains("mnist") {
            format!("\n  İpucu: veriyi indirmek için `turk veri mnist {dosya_yolu}` çalıştırın.")
        } else if std::path::Path::new(dosya_yolu).is_relative() {
            // Göreli yollar .turk dosyasına değil, çalışma dizinine göre çözülür
            let dizin = std::env::current_dir()
                .map(|d| d.display().to_string())
                .unwrap_or_else(|_| "?".into());
            format!("\n  İpucu: göreli yollar çalışma dizinine göredir (şu an: {dizin}).")
        } else {
            String::new()
        };
        TurkError::IOError(format!("'{dosya_yolu}' açılamadı: {e}{ipucu}"))
    })?;
    let mut file = BufReader::new(file);

    let mut ilk_satir = String::new();
    // Bir sonraki satırın dosyadaki bayt ofseti (tamponlu okuyucuda elle izlenir)
    let mut ofset = dosyadan_satir_oku(&mut file, &mut ilk_satir)
        .map_err(|e| TurkError::IOError(format!("Okuma hatası: {e}")))? as u64;
    // UTF-8 BOM (Excel) ilk sütun adına yapışmasın
    let ilk_satir = ilk_satir.trim_start_matches('\u{feff}');

    if ilk_satir.trim().is_empty() {
        return Err(TurkError::DataError(format!("'{dosya_yolu}' boş dosya")));
    }

    let ayirici = ayirici_bul(ilk_satir);
    let basliklar: Vec<String> = ilk_satir
        .split(ayirici)
        .map(|s| s.trim().trim_matches('"').to_string())
        .collect();

    let n_sutun = basliklar.len();
    if n_sutun < 2 {
        return Err(TurkError::DataError(format!(
            "'{dosya_yolu}' en az 2 sütun içermeli (özellik + hedef). \
             Desteklenen ayırıcılar: virgül, noktalı virgül ve sekme."
        )));
    }

    let baslik_var = hucre_ayristir(&basliklar[0], 1, 0, ayirici).is_err();
    let hedef_idx = match (hedef_kolon, baslik_var) {
        (Some(ad), true) => basliklar
            .iter()
            .position(|b| {
                use crate::metin::turkce_kucuk_harf as kucuk;
                kucuk(b) == kucuk(ad.trim())
            })
            .ok_or_else(|| {
                TurkError::DataError(format!(
                    "'{dosya_yolu}' içinde '{ad}' adlı hedef sütun yok. Sütunlar: {}",
                    basliklar.join(", ")
                ))
            })?,
        (Some(ad), false) => {
            return Err(TurkError::DataError(format!(
                "'{dosya_yolu}' başlık satırı içermiyor; hedef_kolon=\"{ad}\" aranamaz \
                 (başlıksız dosyalarda hedef son sütundur)."
            )))
        }
        // Hedef belirtilmediyse son sütun
        (None, _) => n_sutun - 1,
    };

    let mut satir_ofsetleri = Vec::new();

    if !baslik_var {
        // İlk satır veri satırı — ofset 0
        satir_ofsetleri.push(0);
    }

    let mut satir = String::new();
    loop {
        let offset = ofset;
        let n = dosyadan_satir_oku(&mut file, &mut satir)
            .map_err(|e| TurkError::IOError(format!("Satır okunamadı: {e}")))?;
        if n == 0 {
            break;
        }
        ofset += n as u64;
        if satir.trim().is_empty() {
            continue;
        }
        satir_ofsetleri.push(offset);
        if let Some(cb) = on_satir {
            let n = satir_ofsetleri.len();
            if n == 1 || n % 250 == 0 {
                cb(n);
            }
        }
    }

    if let Some(cb) = on_satir {
        cb(satir_ofsetleri.len());
    }

    if satir_ofsetleri.is_empty() {
        return Err(TurkError::DataError(format!(
            "'{dosya_yolu}' veri satırı içermiyor."
        )));
    }

    let indeks = CsvSatirIndeksi {
        toplam_satir: satir_ofsetleri.len(),
        satir_ofsetleri,
    };

    let sema = CsvSemasi {
        kaynak: dosya_yolu.to_string(),
        hedef_idx,
        n_sutun,
        ozellik_sayisi: n_sutun - 1,
        baslik_var,
        ayirici,
        indeks: indeks.clone(),
        egitim_satirlari: (0..indeks.toplam_satir).collect(),
    };

    Ok((sema, indeks))
}

/// Eğitim/doğrulama bölmesi için sabit tohumlu üreteç. Aynı veri her
/// çalıştırmada aynı biçimde bölünür; böylece `yukle` + `veri_yukle(bolme=…)`
/// ile ölçülen doğruluk eğitimde görülmüş örnekleri içermez. Epoch karıştırması
/// ayrıca yapıldığı için eğitim sırası bundan etkilenmez.
fn bolme_ureteci() -> rand::rngs::StdRng {
    use rand::SeedableRng;
    rand::rngs::StdRng::seed_from_u64(0x7475_726b)
}

/// Bellekteki `n` örneği eğitim ve doğrulama sıralarına ayırır. Doğrulamaya hiç örnek
/// düşmüyorsa ya da hepsi düşüyorsa bölmez.
pub(crate) fn bellek_bol(n: usize, bolme_orani: Option<Float>) -> (Vec<usize>, Vec<usize>) {
    let mut egitim: Vec<usize> = (0..n).collect();
    let val_n = ((n as Float) * bolme_orani.unwrap_or(0.0)).round() as usize;
    if val_n == 0 || val_n >= n {
        return (egitim, Vec::new());
    }
    egitim.shuffle(&mut bolme_ureteci());
    let dogrulama = egitim.split_off(n - val_n);
    (egitim, dogrulama)
}

fn satir_bol(indeks: &CsvSatirIndeksi, bolme_orani: Option<Float>) -> (Vec<usize>, Vec<usize>) {
    let n = indeks.toplam_satir;
    let mut sirali: Vec<usize> = (0..n).collect();

    let bolme = bolme_orani.unwrap_or(0.0);
    if bolme <= 0.0 || n < 2 {
        return (sirali, Vec::new());
    }
    sirali.shuffle(&mut bolme_ureteci());

    let val_sayisi = ((n as Float) * bolme).round() as usize;
    let val_sayisi = val_sayisi.clamp(1, n - 1);
    let egitim_sayisi = n - val_sayisi;

    let egitim = sirali[..egitim_sayisi].to_vec();
    let val = sirali[egitim_sayisi..].to_vec();
    (egitim, val)
}

fn satirlari_oku(
    sema: &CsvSemasi,
    satir_indeksleri: &[usize],
) -> Result<(Array2<Float>, Array2<Float>)> {
    let mut file = BufReader::new(
        File::open(&sema.kaynak)
            .map_err(|e| TurkError::IOError(format!("'{}' açılamadı: {e}", sema.kaynak)))?,
    );

    let mut x_satirlar = Vec::with_capacity(satir_indeksleri.len());
    let mut y_degerler = Vec::with_capacity(satir_indeksleri.len());

    for &idx in satir_indeksleri {
        let satir_no = idx + 1;
        let offset = sema.indeks.satir_ofsetleri[idx];
        file.seek(SeekFrom::Start(offset))
            .map_err(|e| TurkError::IOError(format!("Seek hatası: {e}")))?;
        let mut ham = String::new();
        dosyadan_satir_oku(&mut file, &mut ham)
            .map_err(|e| TurkError::IOError(format!("Satır okunamadı: {e}")))?;

        let degerler: Vec<Float> = ham
            .trim()
            .split(sema.ayirici)
            .enumerate()
            .map(|(sutun, s)| hucre_ayristir(s, satir_no, sutun, sema.ayirici))
            .collect::<Result<Vec<_>>>()?;
        if degerler.len() != sema.n_sutun {
            return Err(TurkError::DataError(format!(
                "{satir_no}. veri satırı: sütun sayısı uyumsuz: beklenen {}, gelen {}",
                sema.n_sutun,
                degerler.len()
            )));
        }

        let hedef = degerler[sema.hedef_idx];
        let ozellikler: Vec<Float> = degerler
            .into_iter()
            .enumerate()
            .filter(|(i, _)| *i != sema.hedef_idx)
            .map(|(_, v)| v)
            .collect();

        x_satirlar.push(ozellikler);
        y_degerler.push(hedef);
    }

    let n = x_satirlar.len();
    let d = sema.ozellik_sayisi;
    let mut x = Array2::<Float>::zeros((n, d));
    let mut y = Array2::<Float>::zeros((n, 1));
    for (i, (satir, etiket)) in x_satirlar.iter().zip(y_degerler.iter()).enumerate() {
        for (j, &v) in satir.iter().enumerate() {
            x[[i, j]] = v;
        }
        y[[i, 0]] = *etiket;
    }

    Ok((x, y))
}

/// Dosyadan tek satır okur (newline hariç).
/// İlk satırdan sütun ayırıcıyı seçer: virgül (varsayılan), noktalı virgül
/// ya da sekme. Ondalık virgüllü satırlarda (`1,5;2,5;0`, `1,5\t2,5`) her
/// sayıda en fazla bir virgül bulunur; bu yüzden virgül sayısı sekme / noktalı
/// virgül sayısını en çok bir geçiyorsa o ayırıcı seçilir.
fn ayirici_bul(satir: &str) -> char {
    let say = |c: char| satir.matches(c).count();
    let (virgul, noktali, sekme) = (say(','), say(';'), say('\t'));
    if sekme > 0 && virgul <= sekme + 1 && sekme >= noktali {
        '\t'
    } else if noktali > 0 && virgul <= noktali + 1 {
        ';'
    } else {
        ','
    }
}

/// Tek bir CSV hücresini sayıya çevirir; sayı olmayan ve sonlu olmayan
/// (NaN, inf) değerleri satır/sütun bilgisiyle reddeder.
fn hucre_ayristir(ham: &str, satir_no: usize, sutun: usize, ayirici: char) -> Result<Float> {
    let temiz = ham.trim().trim_matches('"');
    // `;` / sekme ayırıcılı dosyalarda ondalık virgül: "1,5" → 1.5
    let normal;
    let temiz = if ayirici != ',' && temiz.contains(',') {
        normal = temiz.replace(',', ".");
        normal.as_str()
    } else {
        temiz
    };
    let deger = temiz.parse::<Float>().map_err(|_| {
        TurkError::DataError(format!(
            "{satir_no}. veri satırı, {}. sütun: sayısal olmayan hücre '{temiz}'",
            sutun + 1
        ))
    })?;
    if !deger.is_finite() {
        return Err(TurkError::DataError(format!(
            "{satir_no}. veri satırı, {}. sütun: sonlu olmayan değer '{temiz}' (NaN/inf kabul edilmez)",
            sutun + 1
        )));
    }
    Ok(deger)
}

fn dosyadan_satir_oku<R: BufRead>(okuyucu: &mut R, buf: &mut String) -> Result<usize> {
    // Tamponlu okuma (önceden bayt bayt okunuyordu: büyük dosyada saniyeler
    // süren sistem çağrısı) ve UTF-8 çözümleme (önceden her bayt ayrı bir
    // karaktere çevriliyor, Türkçe sütun adları bozuluyordu).
    buf.clear();
    let mut baytlar = Vec::new();
    let n = okuyucu
        .read_until(b'\n', &mut baytlar)
        .map_err(|e| TurkError::IOError(format!("Okuma hatası: {e}")))?;
    if baytlar.last() == Some(&b'\n') {
        baytlar.pop();
    }
    buf.push_str(&String::from_utf8_lossy(&baytlar));
    Ok(n)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Testler çalışma dizinine değil geçici dizine yazar (paralel ve çöken
    /// testler geride dosya bırakmasın).
    fn gecici_csv(icerik: &str) -> (tempfile::TempDir, String) {
        let dizin = tempfile::tempdir().unwrap();
        let yol = dizin.path().join("veri.csv");
        std::fs::write(&yol, icerik).unwrap();
        (dizin, yol.to_string_lossy().into_owned())
    }

    #[test]
    fn dogrulama_bolmesi_her_seferinde_ayni() {
        let mut icerik = String::from("a,y\n");
        for i in 0..50 {
            icerik.push_str(&format!("{i},{}\n", i % 2));
        }
        let (_dizin, dosya) = gecici_csv(&icerik);
        let val = || {
            let akis = CsvVeriAkisi::yeni_bolme(&dosya, Some("y"), Some(0.2)).unwrap();
            akis.val_veri().unwrap().0.clone()
        };
        let ilk = val();
        for _ in 0..5 {
            assert_eq!(ilk, val());
        }
    }

    #[test]
    fn sonlu_olmayan_deger_reddedilir() {
        let (_dizin, dosya) = gecici_csv("a,b,y\n1,2,0\n3,NaN,1\n5,6,0\n7,inf,1\n");
        let akis = CsvVeriAkisi::yeni(&dosya, Some("y")).unwrap();
        let hata = akis
            .epoch_batchleri(4)
            .unwrap()
            .collect::<Result<Vec<_>>>()
            .unwrap_err()
            .to_string();
        assert!(hata.contains("sonlu olmayan"), "{hata}");
        assert!(hata.contains("2. sütun"), "{hata}");
    }

    #[test]
    fn eksik_sutunlu_val_satiri_panik_vermez() {
        let (_dizin, dosya) = gecici_csv("a,b,y\n1,2,0\n3,4,1\n5,6,0\n7\n");
        // Kısa satır doğrulama kısmına düşse de hata dönmeli, panik değil
        let sonuc = std::panic::catch_unwind(|| {
            CsvVeriAkisi::yeni_bolme(&dosya, Some("y"), Some(0.5)).map(|_| ())
        });
        assert!(sonuc.is_ok());
    }

    #[test]
    fn noktali_virgul_ve_ondalik_virgul() {
        // Türkçe Excel: `;` ayırıcı, ondalık virgül, BOM ve Türkçe başlık
        let (_dizin, dosya) = gecici_csv("\u{feff}Yaş;Gelir;Işık\n1,5;2;0\n3;4,25;1\n");
        let sema = csv_semasi_oku(&dosya, Some("ışık")).unwrap();
        assert_eq!(sema.ayirici, ';');
        assert_eq!(sema.hedef_idx, 2);
        let (x, y) = satirlari_oku(&sema, &[0, 1]).unwrap();
        assert_eq!(x[[0, 0]], 1.5);
        assert_eq!(x[[1, 1]], 4.25);
        assert_eq!(y[[1, 0]], 1.0);

        // BOM'lu dosyada ilk sütun adıyla hedef seçilebilir
        let sema = csv_semasi_oku(&dosya, Some("yaş")).unwrap();
        assert_eq!(sema.hedef_idx, 0);

        let (_d2, sekmeli) = gecici_csv("a\tb\ty\n1\t2\t0\n");
        assert_eq!(csv_semasi_oku(&sekmeli, None).unwrap().ayirici, '\t');

        // Başlıksız, her hücresi ondalık virgüllü sekmeli dosya
        let (_d3, tsv) = gecici_csv("1,5\t2,5\n3,5\t4,5\n");
        let sema = csv_semasi_oku(&tsv, None).unwrap();
        assert_eq!(sema.ayirici, '\t');
        let (x, y) = satirlari_oku(&sema, &[0]).unwrap();
        assert_eq!((x[[0, 0]], y[[0, 0]]), (1.5, 2.5));
    }

    #[test]
    fn olmayan_hedef_sutun_hata_verir() {
        let (_dizin, dosya) = gecici_csv("a,b,c\n1,2,0\n");
        let hata = csv_semasi_oku(&dosya, Some("zz")).unwrap_err().to_string();
        assert!(hata.contains("'zz'") && hata.contains("a, b, c"), "{hata}");

        let (_d2, basliksiz) = gecici_csv("1,2,0\n3,4,1\n");
        assert!(csv_semasi_oku(&basliksiz, Some("c")).is_err());
        assert!(csv_semasi_oku(&basliksiz, None).is_ok());
    }

    #[test]
    fn test_csv_semasi_oku() {
        let (_dizin, dosya) = gecici_csv("x1,x2,label\n0,0,0\n0,1,1\n");
        let dosya = dosya.as_str();

        let sema = csv_semasi_oku(dosya, Some("label")).unwrap();
        assert_eq!(sema.ozellik_sayisi, 2);
        assert!(sema.baslik_var);
        assert_eq!(sema.indeks.toplam_satir, 2);
    }

    #[test]
    fn test_epoch_batchleri_lazy() {
        let (_dizin, dosya) = gecici_csv("x1,x2,y\n0,0,0\n0,1,1\n1,0,1\n1,1,0\n");
        let dosya = dosya.as_str();

        let akis = CsvVeriAkisi::yeni(dosya, Some("y")).unwrap();
        let batches: Vec<_> = akis
            .epoch_batchleri(2)
            .unwrap()
            .collect::<Result<Vec<_>>>()
            .unwrap();

        assert_eq!(batches.len(), 2);
        assert_eq!(batches[0].0.nrows(), 2);
        assert_eq!(batches[1].0.nrows(), 2);
    }

    #[test]
    fn test_bolme_ve_val() {
        let (_dizin, dosya) = gecici_csv("x1,x2,y\n0,0,0\n0,1,1\n1,0,1\n1,1,0\n");
        let dosya = dosya.as_str();

        let akis = CsvVeriAkisi::yeni_bolme(dosya, Some("y"), Some(0.25)).unwrap();
        assert_eq!(akis.egitim_satir_sayisi(), 3);
        assert_eq!(akis.val_satir_sayisi(), 1);
        assert!(akis.val_veri().is_some());
    }

    #[test]
    fn test_batch_buyuk_egitim_kucuk() {
        let (_dizin, dosya) = gecici_csv("x1,x2,y\n0,0,0\n0,1,1\n1,0,1\n");
        let dosya = dosya.as_str();

        let akis = CsvVeriAkisi::yeni_bolme(dosya, Some("y"), Some(0.0)).unwrap();
        assert_eq!(akis.egitim_satir_sayisi(), 3);

        // batch=4 > 3 satir: tek batch, ikinci epoch'ta yine calismali
        for _ in 0..2 {
            let batches: Vec<_> = akis
                .epoch_batchleri(4)
                .unwrap()
                .collect::<Result<Vec<_>>>()
                .unwrap();
            assert_eq!(batches.len(), 1);
            assert_eq!(batches[0].0.nrows(), 3);
        }
    }

    #[test]
    fn test_shuffle_farkli_epoch() {
        let (_dizin, dosya) = gecici_csv("x1,x2,y\n0,0,0\n0,1,1\n1,0,1\n1,1,0\n5,5,0\n6,6,1\n");
        let dosya = dosya.as_str();

        let akis = CsvVeriAkisi::yeni(dosya, Some("y")).unwrap();
        // Her epoch'un satır sırası (x1, x2 çiftleri; altı satır da farklı)
        let sira = || -> Vec<(Float, Float)> {
            akis.epoch_batchleri(1)
                .unwrap()
                .map(|b| {
                    let (x, _) = b.unwrap();
                    (x[[0, 0]], x[[0, 1]])
                })
                .collect()
        };
        let ilk = sira();
        assert_eq!(ilk.len(), 6);
        // Tek bir karşılaştırma 1/720 olasılıkla aynı sırayı görür; 5 epoch'un
        // hepsinin ilkiyle aynı olma olasılığı ~4e-12.
        let farkli = (0..5).any(|_| {
            let s = sira();
            assert_eq!(s.len(), 6);
            s != ilk
        });
        assert!(farkli, "Epoch'lar arası shuffle çalışmıyor olabilir");
    }
}
