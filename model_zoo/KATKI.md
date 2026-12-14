# Model Zoo'ya model ekleme

Model Zoo, `turk zoo calistir <id>` ya da `.turk` içinde `model_calistir("<id>")` ile
tek komutla çalışan hazır modellerdir.

## Adımlar

1. **Klasör:** `model_zoo/<id>/` oluşturun. `id` küçük harfle başlar; yalnızca
   `a-z`, `0-9` ve `_` içerir (ör. `duygu_lstm`).
2. **Betik:** `model_zoo/<id>/model.turk`. Betik kendi klasöründe çalıştırılır;
   dosya yollarını klasöre göre yazın (`veri_yukle("veri.csv")`).
3. **Veri (isteğe bağlı):** Küçük ve lisansı uygun veriyi `model_zoo/<id>/` altına koyun.
   Büyük veri setlerini (ör. MNIST) eklemeyin; betikte dosya adını kullanın ve
   README'de nereden indirileceğini yazın. `turk check` eksik dosyada uyarı verip devam eder.
4. **Manifest:** `model_zoo/manifest.json` içine bir kayıt ekleyin:

   ```json
   {
     "id": "duygu_lstm",
     "ad": "Türkçe Duygu Analizi",
     "aciklama": "Alt-sözcük tokenizer + gömme + LSTM, 600 Türkçe yorumla olumlu/olumsuz",
     "turk_dosya": "duygu_lstm/model.turk",
     "agirlik": null,
     "veri": "duygu_lstm/duygu.csv",
     "etiketler": ["metin", "nlp", "lstm", "turkce"]
   }
   ```

   Alanların kuralları: [`manifest.schema.json`](manifest.schema.json).
5. **Denetleyin:**

   ```bash
   cargo test manifest           # manifest kuralları + betiklerin sözdizimi
   turk check model_zoo/<id>/model.turk
   turk zoo calistir <id>
   ```

6. Pull request açın. CI manifesti (`model_zoo::tests::manifest_gecerli`) ve tüm
   `model_zoo/*/model.turk` betiklerini `turk check` ile denetler.

## Kabul ölçütleri

- Betik `turk check` ve `turk run` ile hatasız çalışır; eğitim bir dizüstü
  bilgisayarda birkaç dakikayı geçmez.
- Veri setinin lisansı açıkça belirtilir; kişisel veri içermez.
- `aciklama` modelin ne yaptığını ve beklenen başarıyı (ör. doğrulama doğruluğu) söyler.
