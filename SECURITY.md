# Security Policy / Güvenlik Politikası

## Supported Versions / Desteklenen Sürümler

| Version / Sürüm | Supported / Destek |
|-----------------|--------------------|
| `v0.5.x`        | ✅ Yes / Evet      |
| `v0.4.x`        | ⚠️ Best effort / Mümkün olduğunda |
| `< v0.4`        | ❌ No / Hayır      |

We accept security fixes for the current **v0.5.x** line and backport to **v0.4.x** when feasible.

**v0.5.x** hattına güvenlik düzeltmeleri öncelikli olarak alınır; **v0.4.x** için mümkün olduğunda yama sağlanır.

---

## Reporting a Vulnerability / Güvenlik Açığı Bildirimi

**Please do not open a public GitHub Issue for security vulnerabilities.**

Please report vulnerabilities through one of the following private channels:

1. **[GitHub Private Vulnerability Reporting](https://github.com/SphereXLabs/turk-ml-framework/security/advisories/new)** (preferred / tercih edilen)
2. Email: **turkdilmodeli@gmail.com**

**Güvenlik açıklarını herkese açık Issue olarak açmayın.**

Bildirim için:

1. **[GitHub Private Vulnerability Reporting](https://github.com/SphereXLabs/turk-ml-framework/security/advisories/new)** (tercih edilen)
2. E-posta: **turkdilmodeli@gmail.com**

### What to include / Bildirimde bulunması gerekenler

- Affected version / component (`turk` crate, Kokpit, WASM, CI, …)
- Description and impact / Açıklama ve etki
- Steps to reproduce / Yeniden üretme adımları
- PoC or patch if available / Varsa PoC veya yama

### Response / Yanıt

We aim to acknowledge reports within **72 hours** and to share a remediation plan or status update within **7 days**. Please keep the issue private until a fix is released or we agree on disclosure.

Bildirimlere **72 saat** içinde dönüş yapmayı; **7 gün** içinde düzeltme planı veya durum güncellemesi paylaşmayı hedefleriz. Düzeltme yayınlanana veya açıklama konusunda anlaşılana kadar konuyu gizli tutun.

---

## Trust model / Güven modeli

- `.turk` scripts are programs: `dosya.oku` / `dosya.yaz`, `kullan "..."` and model
  save/load access any path the user can. Do not run untrusted scripts.
  `.turk` betikleri birer programdır: kullanıcının erişebildiği her dosyayı okuyup
  yazabilir. Güvenmediğiniz betiği çalıştırmayın.
- Model files (`.json`, `.bin`) are parsed without size limits; load only models you trust.
  Model dosyaları boyut sınırı olmadan çözülür; yalnızca güvendiğiniz modelleri yükleyin.
- The Göktürk Kokpit desktop app (`crates/turk-sistem`) includes automation tools that run
  shell commands, write files and end processes on the user's machine.
  Göktürk Kokpit masaüstü uygulamasındaki otomasyon araçları kabuk komutu çalıştırır,
  dosya yazar ve süreç sonlandırır.

## Scope / Kapsam

In scope: the `turk-ml-framework` repository, published crates/binaries from this project, and the GitHub Pages demos (`kokpit/`, `playground/`) when the issue stems from our code.

Out of scope: third-party dependencies without a clear path through this project, social-engineering against SphereX Labs staff, and denial-of-service against GitHub infrastructure.

Kapsam: bu depo, buradan yayımlanan paket/ikililer ve kodumuzdan kaynaklanan Pages demoları. Üçüncü taraf bağımlılıklar (projeden net yol yoksa), sosyal mühendislik ve GitHub altyapısına DoS kapsam dışıdır.

Thank you for helping keep TÜRK / SphereX Labs secure.  
Güvenliğe katkılarınız için teşekkürler.
