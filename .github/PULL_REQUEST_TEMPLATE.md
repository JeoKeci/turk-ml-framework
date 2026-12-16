**İlgili öneri / issue / ADR:** <!-- ör. "Kapatır #123", docs/adr/0008-kademeli-tipleme.md. Büyük iş: docs/muhendislik/ENGINEERING_CHANGE_TEMPLATE.md; XS iş: docs/muhendislik/KUCUK_DEGISIKLIK_SABLONU.md -->

## Ne değişti?

<!-- Kısa açıklama; ilgili issue varsa: "Kapatır #123" -->

## Değişen dosyalar

<!-- Dosya ya da klasör listesi; neden değiştiği tek satırla -->

## Nasıl denendi?

**Çalıştırılan komutlar ve sonuçları:**

<!-- Komut → sonuç (ör. `cargo test` → 369 geçti). Gerçek donanımda denendiyse cihazı yazın. -->

**Ölçüm sonuçları (performans işi ise):**

<!-- Önce / sonra, komut ve cihaz. Ölçüm yoksa "yok". -->

- [ ] `cargo fmt --check`
- [ ] `cargo clippy --all-targets -- -D warnings`
- [ ] `cargo test`
- [ ] Değişen ya da yeni `.turk` dosyaları için `turk check`

## Kontrol listesi

- [ ] Yeni DSL komutu / katman / parametre → `docs/dil_referansi.md` güncellendi
- [ ] Kullanıcıya görünen değişiklik → `CHANGELOG.md` `[Unreleased]` bölümüne eklendi
- [ ] Yeni katman → sonlu fark gradyan testi ve kaydet/yükle testi eklendi

## Bilinen sınırlamalar ve geri alma

<!-- Neyi kapsamıyor, neyi bozabilir? Gerçek donanımda doğrulanmadıysa (GPU / CUDA) belirtin. Geri alma yolu. -->
