# TÜRK Dili — VS Code eklentisi

`.turk` dosyaları için sözdizimi renklendirme, parantez eşleştirme, `#` yorum
kısayolu ve `{ }` bloklarında otomatik girinti.

## Yerel kurulum

```bash
# Bu klasörü VS Code eklenti dizinine bağlayın
# Linux / macOS:
ln -s "$(pwd)/editors/vscode-turk" ~/.vscode/extensions/turk-dili
# Windows (PowerShell, yönetici):
New-Item -ItemType SymbolicLink -Path "$env:USERPROFILE\.vscode\extensions\turk-dili" -Target "$PWD\editors\vscode-turk"
```

VS Code'u yeniden başlatın; `.turk` dosyaları renklenir.

Paket olarak derlemek için: `npx @vscode/vsce package` (bu klasörde).

## Kapsam

- Anahtar kelimeler: `eğer`, `değilse`, `her … için`, `tekrarla`, `işlev`, `döndür`, `kır`, `devam`
  (Türkçe karakterli ve karaktersiz yazımlar)
- Model komutları (`model_olustur`, `katman_ekle`, `derle`, `egit`, …), katmanlar ve
  optimizer'lar, yerleşik işlevler (`yazdir`, `aralik`, …)
- Sayılar, metinler, `doğru` / `yanlış` / `yok`, işleçler

Anlık hata denetimi (`turk check` ile) sonraki adımdır.
