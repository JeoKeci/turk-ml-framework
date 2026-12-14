# İyi ilk görevler

TÜRK'e katkıya başlamak için seçilmiş, kapsamı belli görevler. Her biri GitHub'da
`good first issue` (kolay) ya da `help wanted` (orta) etiketli bir issue olarak açılabilir.
Başlamadan önce issue'ya "üstleniyorum" yazın; takıldığınızda sorun.

## Kolay — Rust bilgisi az ya da hiç gerekmez

### 1. Duygu veri setine elle yazılmış yorum ekleyin
- **Dosya:** `examples/veri/elle_yazilmis.tsv` (sekmeyle ayrılmış: `metin<TAB>olumlu|olumsuz`)
- **Yapılacak:** 50+ yeni, doğal, kişisel veri içermeyen yorum ekleyin; olumlu ve olumsuz
  sayısını eşit tutun. Sonra `python3 examples/veri/duygu_uret.py` çalıştırın.
- **Kabul:** `turk run examples/duygu_analizi.turk` çalışır; README'deki sayılar güncellenir.

### 2. Model Zoo'ya dikkat tabanlı duygu modeli
- **Dosyalar:** `model_zoo/duygu_dikkat/`, `model_zoo/manifest.json`
- **Yapılacak:** `examples/duygu_dikkat.turk`'ü [Model Zoo kurallarına](../model_zoo/KATKI.md) göre ekleyin.
- **Kabul:** `cargo test manifest` ve `turk zoo calistir duygu_dikkat` geçer.

### 3. VS Code eklentisine kod parçacıkları
- **Dosya:** `editors/vscode-turk/`
- **Yapılacak:** `model_olustur` → `derle` → `egit` iskeleti, `eğer`, `her … için`, `işlev`
  için snippet'ler (`snippets/turk.json`, `package.json` → `contributes.snippets`).

### 4. Eğitim serisine "Deneyin" çözümleri
- **Dosya:** `docs/egitim/*.md`
- **Yapılacak:** Her dersin sonundaki "Deneyin" sorularına açılır (`<details>`) çözümler ekleyin.

## Kolay — biraz Rust

### 5. Betik diline metin işlevleri
- **Dosyalar:** `src/betik.rs` (`YERLESIK_ISLEVLER`), `src/metin.rs`, `docs/dil_referansi.md`
- **Yapılacak:** `kucuk_harf(metin)` (Türkçe kurallı, `metin::turkce_kucuk_harf`) ve
  `sozcukler(metin)` (`metin::sozcuklere_ayir`, liste döndürür) yerleşik işlevleri.
- **Kabul:** `kucuk_harf("IŞIK")` → `"ışık"`; testler ve referans tablosu güncel.

### 6. Sözlük dışı kimlik uyarısı
- **Dosya:** `src/layer.rs` (`Embedding::indeks_clamp`)
- **Sorun:** Gömme katmanı, `kelime` sayısından büyük kimlikleri sessizce son satıra sıkıştırıyor.
- **Yapılacak:** İlk karşılaşmada bir kez `warn!` ile uyarın (kaç kimlik, en büyüğü kaç).

### 7. Çok sınıflı metin örneği ve testi
- **Dosyalar:** `src/dil.rs` testleri, `examples/`
- **Yapılacak:** Üç sınıflı küçük bir CSV ile `metin_veri_yukle` + `softmax` + `capraz_entropi`
  + `tahmin_metin` uçtan uca testi (one-hot yolunu kapsar).

## Orta — `help wanted`

### 8. Eğitim çıktılarını çalışma dizinine yazmamak
- **Sorun:** `egit` her zaman `model_en_iyi.json` (kaydet yoksa) ve `egitim_gecmisi.json`
  dosyalarını çalışma dizinine yazıyor.
- **Yapılacak:** Geçmişi `kaydet` yolunun yanına yazın (`<ad>_gecmis.json`); kaydet yoksa
  checkpoint'i geçici dizine alın; `egit(..., gecmis="yol.json")` anahtarı.

### 9. Dikkat katmanına dolgu maskesi
- **Dosya:** `src/dikkat.rs`
- **Yapılacak:** Dolgu (kimlik 0) adımlarını softmax'ta `-∞` ile maskeleyin. Katman kimlikleri
  görmediği için gömme katmanının dolgu bilgisini iletmesi ya da `maske` girdisi gerekir —
  önce issue'da tasarımı tartışın. Gradyan testleri korunmalı.

### 10. `rand` 0.9 / `ndarray` 0.16 güncellemesi
- **Sorun:** Dependabot'un `rand` 0.9 PR'ı, `ndarray-rand` ile uyumsuz olduğu için derlenmiyor.
- **Yapılacak:** `ndarray` 0.16 + uyumlu `ndarray-rand`/`rand` sürümlerine geçiş; tüm testler geçmeli.

## Zor

- **`kullan "katmanlar.turk"`** ile dosya içe aktarma (`src/betik.rs`, döngüsel içe aktarma koruması).
- **Gerçek `.onnx` (protobuf) dışa aktarma** — şu an ONNX uyumlu JSON yazılıyor (`src/onnx.rs`).
- **Çok başlıklı dikkat** (`dikkat(..., baslik=4)`) ve öğrenilen konum gömmeleri.
