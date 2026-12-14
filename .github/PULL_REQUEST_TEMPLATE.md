## Ne değişti?

<!-- Kısa açıklama; ilgili issue varsa: "Kapatır #123" -->

## Nasıl denendi?

- [ ] `cargo fmt --check`
- [ ] `cargo clippy --all-targets -- -D warnings`
- [ ] `cargo test`
- [ ] Değişen ya da yeni `.turk` dosyaları için `turk check`

## Kontrol listesi

- [ ] Yeni DSL komutu / katman / parametre → `docs/dil_referansi.md` güncellendi
- [ ] Kullanıcıya görünen değişiklik → `CHANGELOG.md` `[Unreleased]` bölümüne eklendi
- [ ] Yeni katman → sonlu fark gradyan testi ve kaydet/yükle testi eklendi
