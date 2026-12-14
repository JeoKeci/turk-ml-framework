# Ders 2 — Betik dili: değişkenler, döngüler, koşullar, işlevler

**Hedef:** Aynı modeli farklı ayarlarla otomatik denemek.

İlk derste "gizli katman 2 nöron olursa ne olur?" sorusunu elle denediniz. TÜRK bir
programlama dilidir: bu denemeleri bir döngüyle yazabilirsiniz.

## Betik

[`examples/egitim/02_betik.turk`](../../examples/egitim/02_betik.turk):

```turk
işlev model_kur(gizli, oran) {
    model_olustur()
    katman_ekle(yogun(2, gizli, "relu"))
    katman_ekle(yogun(gizli, 1, "sigmoid"))
    derle(adam(oran), ikili_capraz_entropi())
}

veri_yukle("xor")
sonuclar = []

her gizli için [2, 4, 8] {
    model_kur(gizli, 0.05)
    kayip = egit(200, 4)
    d = dogruluk()
    sonuclar = ekle(sonuclar, d)
    yazdir("gizli =", gizli, "→ kayıp:", yuvarla(kayip, 4), "doğruluk:", d)
}

yazdir("Ortalama doğruluk:", yuvarla(ortalama(sonuclar), 2))

eğer maks(sonuclar) == 1 {
    yazdir("En az bir model XOR'u tam çözdü.")
} değilse {
    yazdir("Hiçbiri tam çözemedi; epoch sayısını artırmayı deneyin.")
}
```

## Neler yeni?

| Yapı | Anlamı |
|------|--------|
| `işlev ad(a, b) { ... }` | Tekrar kullanılabilir bir işlev tanımlar |
| `sonuclar = []` | Değişken; burada boş bir liste |
| `her x için liste { ... }` | Listenin her öğesi için gövdeyi çalıştırır |
| `kayip = egit(...)` | `egit` son eğitim kaybını döndürür |
| `dogruluk()` | Doğru tahmin oranı (0–1) |
| `ekle`, `ortalama`, `maks`, `yuvarla` | Yerleşik işlevler |
| `eğer ... { } değilse { }` | Koşul |

Model komutlarının içinde değişkenleri doğrudan kullanabilirsiniz:
`yogun(2, gizli, "relu")`. Anahtar kelimeler Türkçe karakterli ya da karaktersiz
yazılabilir (`eğer` / `eger`, `için` / `icin`).

Örnek çıktı:

```text
gizli = 2 → kayıp: 0.6931 doğruluk: 0.5
gizli = 4 → kayıp: 0.4776 doğruluk: 0.75
gizli = 8 → kayıp: 0.0013 doğruluk: 1
```

Az nöronlu ağlar bazen takılır kalır; daha geniş ağlar daha güvenilir öğrenir.

## Yazım hatası yaparsanız

```text
Bilinmeyen işlev 'yazdr' — 'yazdir' mi demek istediniz?
```

## Deneyin

1. Öğrenme oranını da bir döngüyle tarayın: `her oran için [0.1, 0.01] { ... }`.
2. Her ayarı 3 kez eğitip ortalama doğruluğu yazdırın (`tekrarla 3 { ... }`).
3. Daha kapsamlı bir tarama: [`examples/hiperparametre_taramasi.turk`](../../examples/hiperparametre_taramasi.turk).

Sonraki ders: [Veri ve doğrulama](03_veri.md)
