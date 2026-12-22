# TÜRK Dili — VS Code eklentisi

`.turk` dosyaları için sözdizimi renklendirme, parantez eşleştirme, `#` yorum
kısayolu, `{ }` bloklarında otomatik girinti ve **`turk denetle` hataları**: dosya
açılınca ve kaydedilince hatalar (kırmızı) ve uyarılar (sarı) satırların altında ve
Sorunlar panelinde (`Ctrl+Shift+M`) gösterilir.

## Kurulum

v0.5.0'dan sonraki sürümlerin [sürüm sayfasında](https://github.com/SphereXLabs/turk-ml-framework/releases)
`turk-dili.vsix` dosyası bulunur. İndirip kurun:

```bash
code --install-extension turk-dili.vsix
```

VS Code içinden de kurulur: Eklentiler paneli → `…` → «VSIX'ten Yükle».

## Kaynaktan kurulum

```bash
# Bu klasörü VS Code eklenti dizinine bağlayın
# Linux / macOS:
ln -s "$(pwd)/editors/vscode-turk" ~/.vscode/extensions/turk-dili
# Windows (PowerShell, yönetici):
New-Item -ItemType SymbolicLink -Path "$env:USERPROFILE\.vscode\extensions\turk-dili" -Target "$PWD\editors\vscode-turk"
```

VS Code'u yeniden başlatın; `.turk` dosyaları renklenir.

Hata gösterimi için `turk` komutu kurulu olmalı (`pip install turk-ml` ya da `cargo install turk-ml`).
`turk` PATH'te değilse kullanıcı ayarlarında `turk.yol` değerine tam yolunu yazın
(ör. `C:\Users\ad\.cargo\bin\turk.exe`).

Paket olarak derlemek için: `npx @vscode/vsce package` (bu klasörde).

## Kapsam

- Anahtar kelimeler: `eğer`, `değilse`, `her … için`, `tekrarla`, `işlev`, `döndür`, `kır`, `devam`
  (Türkçe karakterli ve karaktersiz yazımlar)
- Model komutları (`model_olustur`, `katman_ekle`, `derle`, `egit`, …), katmanlar ve
  optimizer'lar, yerleşik işlevler (`yazdir`, `aralik`, …)
- Sayılar, metinler, `doğru` / `yanlış` / `yok`, işleçler

## Hata gösterimi

- Dosya **açılınca ve kaydedilince** `turk denetle --json <dosya>` çalışır; yazarken değil.
  Gösterilen bulgular diskteki (kaydedilmiş) hâle aittir.
- Sözdizimi hataları sütunuyla, diğer hata ve uyarılar satırıyla işaretlenir. `kullan`
  ile alınan dosyadaki bir hata, açık dosyanın ilk satırında dosya adı ve satırıyla gösterilir.
- **Workspace Trust:** `turk denetle` betiğin model komutlarını eğitimsiz işletir; bu yüzden
  yalnızca güvenilen çalışma alanında çalışır. Güvenilmeyen klasörde yalnızca renklendirme
  vardır. `turk.yol` yalnızca kullanıcı ayarından okunur; bir deponun `.vscode/settings.json`
  dosyası onu değiştiremez. Program kabuk kullanılmadan çalıştırılır.
- Bir denetim 30 saniyeyi aşarsa durdurulur.

| Ayar | Varsayılan | Açıklama |
| --- | --- | --- |
| `turk.yol` | `turk` | turk programının yolu (yalnızca kullanıcı ayarı) |
| `turk.denetim.etkin` | `true` | Açınca / kaydedince denetim |

## Geliştirme

Eklenti derleme adımı olmadan düz JavaScript'tir (`extension.js`, `denetim.js`); npm
bağımlılığı yoktur. Testler sahte bir `vscode` modülüyle çalışır:

```bash
cd editors/vscode-turk
node --test                                   # birim ve bağlantı testleri
TURK_BIN=../../target/debug/turk node --test  # gerçek turk ile uçtan uca dahil
```
