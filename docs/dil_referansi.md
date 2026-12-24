# TÜRK Dili Referansı

Bu belge, TÜRK yorumlayıcısının (`turk run` / `turk check`, `TurkDil::calistir`)
**bugün çalıştırdığı** dili tanımlar. Buradaki her örnek CI'da denetlenen
`examples/*.turk` dosyalarıyla aynı sözdizimini kullanır. Henüz çalışmayan,
planlanan yapılar en sonda ayrı bir bölümde listelenir.

## İçindekiler

- [Dosya yapısı](#dosya-yapısı)
- [Çalıştırma ve denetleme](#çalıştırma-ve-denetleme)
- [Değişkenler ve ifadeler](#değişkenler-ve-ifadeler)
- [Koşullar ve döngüler](#koşullar-ve-döngüler)
- [İşlevler](#işlevler)
- [Tipler](#tipler)
- [Yapılar](#yapılar)
- [Hata yakalama](#hata-yakalama)
- [Yerleşik işlevler](#yerleşik-işlevler)
- [Yöntemler](#yöntemler)
- [Modüller ve çok dosyalı betikler](#modüller-ve-çok-dosyalı-betikler)
- [Model, katman ve veri değerleri](#model-katman-ve-veri-değerleri)
- [Komutlar](#komutlar)
- [Katmanlar](#katmanlar)
- [Türkçe metin ve dizi modelleri](#türkçe-metin-ve-dizi-modelleri)
- [Aktivasyonlar](#aktivasyonlar)
- [Optimizer'lar](#optimizerlar)
- [Kayıp fonksiyonları](#kayıp-fonksiyonları)
- [Tam örnek](#tam-örnek)
- [Planlanan yapılar](#planlanan-yapılar)

## Dosya yapısı

- Bir `.turk` dosyası yukarıdan aşağı çalıştırılır; **bir deyim satır sonunda biter**.
  `(` ya da `[` açıkken satır sonu deyimi bitirmez; uzun bir çağrı birden çok satıra
  bölünebilir:

  ```turk
  katman_ekle(
      yogun(2, 8, "relu")
  )
  ```

- `#` ya da `//` ile başlayan satırlar yorumdur; boş satırlar atlanır.
- Komutlar `ad(argümanlar)` biçimindedir. Argümanlar virgülle ayrılır:
  - **konumsal**: `egit(200, 4)`
  - **adlandırılmış**: `egit(200, 4, sabir=15)` — `=` ya da `:` kullanılabilir
- Metinler çift tırnak içinde yazılır: `"relu"`, `"veri.csv"`. Aktivasyon adlarında
  tırnak isteğe bağlıdır (`yogun(2, 8, relu)` da geçerlidir).
- Sözdizimi hataları satır ve sütun numarası verir; `turk check` hatalı satırı gösterip
  yerin altını `^` ile işaretler. Bir dosyadaki en çok 10 sözdizimi hatası birlikte bildirilir.

## Çalıştırma ve denetleme

```bash
turk calistir dosya.turk   # ya da: turk run dosya.turk
turk calistir --sessiz dosya.turk   # ayrıntı günlüğü olmadan; betiğin çıktısı ve uyarılar kalır
turk denetle dosya.turk    # ya da: turk check dosya.turk — eğitmeden doğrular
```

`turk denetle` üç adımda denetler; eğitim yapmaz ve diske yazmaz:

1. **Sözdizimi**: tüm dosya (kapanmayan bloklar dahil).
2. **Adlar ve çağrılar** (çalıştırmadan, hiç çalışmayacak dallar ve `kullan` ile
   alınan dosyalar dahil):
   - tanımsız değişken ve bilinmeyen işlev (yakın bir ad varsa öneriyle),
   - kendi işlevlerinizde, yerleşik işlevlerde, modül işlevlerinde, model
     yöntemlerinde ve model komutlarında yanlış argüman sayısı,
   - `egit`, `derle`, `veri_yukle`, `metin_veri_yukle` komutlarında,
     `model.egit` / `model.derle` yöntemlerinde ve `Katman.Giris`, `Katman.Yogun`,
     `Katman.BatchNorm`, `Katman.Duzlestir`, `Katman.PReLU` kurucularında bilinmeyen
     anahtar argüman (`egit(10, 4, sabr=3)` → `'sabir' mi demek istediniz?`),
   - bilinmeyen modül, modül üyesi, katman ve model yöntemi; bulunamayan ya da
     döngüsel içe aktarılan dosya.
   - tip hataları: tip yazılmış değişkene, parametreye ya da dönüş değerine uymayan
     değer, yerleşik ve modül işlevlerine yanlış tipte argüman (`karekok("a")`),
     birbirine uymayan işlemler (`"a" - 1`). Ayrıntılar: [Tipler](#tipler).

   Bir ad, dosyanın (ya da aldığı dosyaların) üst düzeyinde herhangi bir yerde
   atanıyorsa her yerde tanımlı sayılır; işlev içinde ayrıca parametreler ve
   gövdede atanan adlar tanımlıdır. Model komutlarındaki çıplak adlar (`relu`,
   `mse`) ad olarak geçerlidir. Bütün hatalar (en çok 20) birlikte bildirilir.
3. **Model komutları**: katman zinciri ve veri ile modelin giriş boyutunun uyumu. Koşullar ve döngüler yine işletilir; `egit`,
`degerlendir` ve `dogruluk` bu modda `0` döndürür. Veri dosyası diskte yoksa
(ör. henüz indirilmemiş MNIST CSV'si) hata yerine uyarı verir ve boyut kontrolünü atlar.

Etkileşimli kabuk: `turk repl`. `{` ile açılan bloklar kapanana kadar satır toplanır;
değişkenler ve işlevler oturum boyunca kalır.


## Uyarılar

`turk denetle` hataların yanında **uyarılar** da gösterir. Uyarı, betiğin çalışmasını
engellemeyen ama büyük olasılıkla istenmeyen koddur; çıkış kodunu değiştirmez.
`turk denetle --kati dosya.turk` uyarı varsa da 1 ile çıkar (CI için; depodaki örnekler
böyle denetlenir).

Editörler için `turk denetle --json dosya.turk` hata ve uyarıları stdout'un son satırına
tek satırlık JSON olarak yazar (VS Code eklentisi bunu kullanır,
[editors/vscode-turk](../editors/vscode-turk/README.md)):

```json
{"bulgular":[{"tur":"hata","satir":1,"sutun":5,"dosya":null,"mesaj":"Kapanmayan '('"},
             {"tur":"uyari","satir":3,"sutun":null,"dosya":null,"mesaj":"..."}]}
```

`satir` ve `sutun` 1'den başlar (sütun karakter olarak sayılır); bilinmiyorsa `null`.
`dosya` yalnızca `kullan` ile alınan dosyadaki bulguda doludur. Çıkış kodu insan
çıktısındaki gibidir: hata varsa (ya da `--kati` ile uyarı varsa) 1.

| Uyarı | Örnek | Not |
| --- | --- | --- |
| Kullanılmayan yerel değişken | `işlev f() { x = 1 }` | İşlev içinde atanan ad yereldir, aynı adlı globali değiştirmez; uyarı bu yanılgıyı da yakalar. |
| Kullanılmayan parametre | `işlev f(a, b) { döndür a }` | |
| Ulaşılamayan kod | `döndür 1` sonrasında `yazdir(2)` | `döndür`, `kır` ve `devam` için, aynı blokta. |
| Kendine atama | `x = x`, `nokta.x = nokta.x` | İşlev içinde `x = x` globali yerele kopyaladığı için yalnızca parametrede uyarılır. |

Adı `_` ile başlayan değişken ve parametreler bilerek kullanılmıyor sayılır (`_gecici`).
Uyarılar yalnızca denetlenen dosyaya bakar, `kullan` ile alınan dosyalara bakmaz. Üst
düzeydeki değişken ve işlevler uyarılmaz: dosyayı `kullan` ile alan başka bir dosya onları
kullanıyor olabilir. Model komutlarının eski metin biçimindeki argümanlarında geçen her ad
okunmuş sayılır.

## Biçimlendirme

```bash
turk bicimle dosya.turk              # dosyayı yerinde biçimlendirir
turk bicimle examples/               # klasördeki bütün .turk / .türk dosyaları
turk bicimle --denetle examples/     # yazmaz; biçimsiz dosya varsa çıkış kodu 1 (CI için)
```

`turk bicimle` kodun sözcüklerine ve satır yapısına dokunmaz; yalnızca düzeni değiştirir:

- **Girinti**: her açık `{`, `(` ya da `[` için 4 boşluk; sekmeler boşluğa çevrilir.
- **Boşluklar**: işleçlerin iki yanında bir boşluk (`x = a + b`, `a >= 1 && b`), virgülden
  ve `:` işaretinden sonra bir boşluk, ayraçların içinde boşluk yok (`f(x, [1, 2])`).
  Tekli eksi ve `!` bitişik yazılır (`-x`, `!bitti`). Çağrı argümanlarındaki `=` bitişiktir
  (`Katman.Yogun(1, aktivasyon="sigmoid")`), atamada ve `yapı` alan varsayılanlarında değil.
- **Boş satırlar**: art arda boş satırlar teke iner; dosyanın başındaki ve sonundaki, `{`
  sonrasındaki ve `}` öncesindeki boş satırlar silinir. Dosya tek bir satır sonuyla biter;
  Windows satır sonu (`\r\n`) kullanan dosyada `\r\n` korunur.
- **Yorumlar** olduğu yerde kalır; satır sonundaki boşluklar silinir.

Uzun satırlar bölünmez, kısa satırlar birleştirilmez. Model komutlarının argümanlarının içi
(`katman_ekle(yogun(2,8, "relu"))`, `VERI_YUKLE: ...`) eski biçimde metin olarak okunabildiği
için olduğu gibi bırakılır; yalnızca parantezlerin hemen içindeki boşluklar kırpılır.

Sözdizimi hatası olan dosya biçimlendirilmez ve değiştirilmez (hata `turk denetle` gibi
satır ve sütunla gösterilir). Her biçimlendirmeden sonra sözcük dizisinin, yorumların ve
model komutu argümanlarının aynı kaldığı denetlenir; aynı değilse dosyaya yazılmaz. Dosya
önce aynı klasörde geçici bir dosyaya yazılıp sonra özgün dosyanın yerine taşınır.

## Değişkenler ve ifadeler

```turk
oran = 0.01
gizli = 8
ad = "deneme " + 1          # metin + sayı → "deneme 1"
liste = [1, 2, 3]
son = liste[-1]             # negatif indeks sondan sayar
hazir = dogru               # dogru / yanlış (Türkçe karakterli ya da karaktersiz)
```

| Tür | Örnek |
|-----|-------|
| Sayı | `42`, `0.001`, `1e-3` |
| Metin | `"merhaba"`, `'merhaba'` |
| Mantıksal | `dogru`, `yanlis` (`doğru`, `yanlış`) |
| Liste | `[1, 2, 3]`, `[[0, 1], [1, 0]]` |
| Sözlük | `{"oran": 0.01, "epoch": 20}` |
| Demet | `(28, 28)`, tek öğeli `(1,)`, boş `()` |
| Yok | `yok` |

**Sözlük** anahtarları metindir ve yazıldıkları sırayı korur. Bir öğeye
`ayar["oran"]` ya da kısaca `ayar.oran` ile ulaşılır; olmayan anahtar en yakın
anahtarı öneren bir hata verir. Sözlük birden çok satıra yazılabilir:

```turk
ayar = {
    "oran": 0.01,
    "epoch": 20,
}
yazdir(ayar.epoch * 2)        # 40
her anahtar için ayar { yazdir(anahtar, ayar[anahtar]) }
```

**Demet**, değiştirilmeyen sabit uzunluklu bir dizidir: `boyut = (28, 28)`,
`boyut[0]`. Parantez içinde virgül yoksa (`(2 + 3)`) yalnızca gruplamadır.

Değerler değişmez: `ekle` gibi yöntemler yeni bir değer döndürür, bu yüzden sonucu
yeniden atayın: `liste = liste.ekle(4)`.

İşleçler, öncelik sırasıyla:

| İşleç | Anlamı |
|-------|--------|
| `-x`, `degil x` (`!x`) | Eksi, değil |
| `*`, `/`, `%` | Çarpma, bölme, kalan |
| `+`, `-` | Toplama (metin ve liste birleştirme), çıkarma |
| `<`, `<=`, `>`, `>=`, `==`, `!=` | Karşılaştırma |
| `ve` (`&&`) | Mantıksal ve |
| `veya` (`\|\|`) | Mantıksal veya |

**Model komutlarında değişkenler.** Değişkenler model komutlarının argümanlarında
doğrudan kullanılabilir:

```turk
gizli = 16
katman_ekle(yogun(2, gizli, "relu"))
derle(adam(oran), ikili_capraz_entropi())
kayip = egit(epoch * 2, 4)       # egit son kaybı döndürür
```

Argümanlar betik değeri olarak hesaplanıp komuta doğrudan verilir (liste, sayı, metin,
mantıksal). Tanımlı olmayan adlar (`relu`, `mse`) ve katman / optimizer çağrıları
(`yogun(...)`, `adam(oran)`) olduğu gibi kalır. Sözlük bir komuta argüman olarak verilemez.

Değer döndüren komutlar: `egit` (son kayıp), `degerlendir()` (MSE kaybı),
`dogruluk()` (0–1 arası oran), `tahmin(...)` (metin), `model_bilgisi()` (metin).

## Koşullar ve döngüler

Bloklar `{` ile başlık satırının sonunda açılır ve `}` ile kapanır. Kısa bloklar tek
satırda yazılabilir: `eğer x > 0 { yazdir(x) }`. `değilse` kapanan `}` ile aynı satırda
ya da bir sonraki satırda gelebilir.
Anahtar kelimeler Türkçe karakterli ya da karaktersiz yazılabilir.

```turk
eğer kayip < 0.05 {
    yazdir("Çok iyi")
} değilse eğer kayip < 0.2 {
    yazdir("İdare eder")
} değilse {
    yazdir("Daha fazla eğitim gerekli")
}

her oran için [0.1, 0.01, 0.001] {
    yazdir("oran:", oran)
}

her i için aralik(5) {       # 0, 1, 2, 3, 4
    eğer i == 3 {
        kır                  # döngüden çık
    }
}

tekrarla 3 {
    egit(10, 4)
}
```

| Yapı | Anlamı |
|------|--------|
| `eğer k { } değilse eğer k { } değilse { }` | Koşul |
| `her x için liste { }` | Listenin, demetin, metnin karakterlerinin ya da sözlüğün anahtarlarının her biri için |
| `tekrarla n { }` | Gövdeyi `n` kez çalıştırır |
| `kır` / `devam` | Döngüden çık / sonraki tura geç |

## İşlevler

```turk
işlev model_kur(gizli, oran) {
    model_olustur()
    katman_ekle(yogun(2, gizli, "relu"))
    katman_ekle(yogun(gizli, 1, "sigmoid"))
    derle(adam(oran), ikili_capraz_entropi())
}

işlev kare(n) {
    döndür n * n
}

model_kur(8, 0.01)
yazdir(kare(4))   # 16
```

- İşlevler dosyanın herhangi bir yerinde tanımlanabilir; tanımdan önce çağrılabilir.
- Parametreler ve işlev içinde atanan değişkenler yereldir; dışarıdaki değişkenler
  okunabilir ama değiştirilmez.
- `döndür` değer döndürür; `döndür` olmayan işlev `yok` döndürür. Özyineleme
  desteklenir (en fazla 200 iç içe çağrı).

Parantezler ve bloklar en çok 200 kat iç içe geçebilir, tek ifade en çok 500 ardışık işlem
içerebilir. Aşılırsa program kapanmaz, satır numaralı bir sözdizimi hatası verilir.

## Tipler

Tip yazmak isteğe bağlıdır (kademeli tipleme). Tip yazılmamış kod eskisi gibi
çalışır; tip yazdığınız yerde hatalar `turk denetle` ile çalıştırmadan bulunur ve
çalışırken de denetlenir.

```turk
oran: Sayı = 0.01
adlar: Liste[Metin] = ["ali", "ayşe"]
ayar: Sözlük[Sayı] = {"epoch": 10, "parti": 32}

işlev ort(l: Liste[Sayı]) -> Sayı {
    döndür toplam(l) / uzunluk(l)
}

işlev selamla(ad: Metin, kez) {   # tipsiz parametre de olur
    tekrarla kez { yazdir("merhaba " + ad) }
}
```

| Tip | Değerler |
|-----|----------|
| `Sayı` | `1`, `0.5` |
| `Metin` | `"merhaba"` |
| `Mantıksal` | `doğru`, `yanlış` |
| `Liste[T]` | öğeleri `T` olan liste; `Liste` tek başına her listeyi kabul eder |
| `Sözlük[V]` ya da `Sözlük[Metin, V]` | değerleri `V` olan sözlük (anahtarlar hep `Metin`) |
| `Demet` | `boyut(...)` gibi işlevlerin döndürdüğü demet |
| `Model`, `Katman`, `Veri`, `Optimizer`, `Modül` | model, katman, veri, optimizer ve `kullan` ile açılan modül değerleri |
| `Yok` | `yok`; değer döndürmeyen işlevler için `-> Yok` |
| Yapı adı (`Nokta`) | o yapının nesneleri; bkz. [Yapılar](#yapılar) |
| `Herhangi` | her değer (tip yazılmamış gibi) |

Tip adları büyük harfle başlar; ASCII yazım da geçerlidir (`Sayi`, `Mantiksal`,
`Sozluk`). Bilinmeyen tip adı öneriyle hata verir (`Sayy` → `'Sayı' mi demek
istediniz?`).

Kurallar:

- `x: Sayı = 1` değişkene tipini verir; sonraki her atama (`x = ...`, `her x için`,
  `kullan` ile gelen ad) o tipe uymalıdır. Aynı ad başka bir tiple yeniden
  bildirilemez. Tip, tanımın yapıldığı yerden itibaren geçerlidir. İşlevin yerel
  değişkenleri dışarıdaki tipten bağımsızdır.
- Tip yazılmış parametreye uymayan argüman, `-> Tip` ile bildirilen dönüşe uymayan
  `döndür` hata verir; `-> Sayı` gibi bir dönüş tipi olan işlev `döndür` olmadan
  bitemez (`turk denetle` her yolu `döndür` ile bitmeyen işlevi bildirir). Listeler ve sözlükler öğe öğe denetlenir
  (`ort([1, "a"])` → `'ort' işlevinin 'l' parametresi Liste[Sayı]
  bekliyor, Liste verildi ([1, "a"])`).
- Çalışırken oluşan tip hatası `Tip hatası` türündedir ve `dene` / `yakala` ile
  yakalanabilir.

`turk denetle`, tip yazılmamış değişkenlerin tipini de değerlerinden çıkarır
(sabitler, işlemler, `-> Tip` bildirilmiş işlevlerin sonucu, modül sabitleri ve
işlevleri, `Model(...)`, `Katman.*`, optimizer'lar, `veri_yukle(...)`). Bir değişkene
farklı tiplerde değerler atanıyorsa tipi bilinmiyor sayılır ve hata verilmez:
denetleyici yalnızca kesin olan hataları bildirir. Her yerleşik ve modül işlevinin
bir imzası vardır (`karekok` sayı, `uzunluk` liste/metin/sözlük, `metin.bicimle`
ilk argüman olarak metin bekler); `tekrarla` sayı bekler.

## Yapılar

`yapı` ile kendi veri türünüzü tanımlarsınız: alanlar ve `bu` ile nesnenin
kendisine erişen yöntemler.

```turk
yapı Nokta {
    x: Sayı
    y: Sayı = 0           # varsayılan değer
    etiket = "nokta"      # tipsiz alan: her değeri alır

    işlev uzaklik() -> Sayı {
        döndür karekok(bu.x * bu.x + bu.y * bu.y)
    }

    işlev tasi(dx: Sayı, dy: Sayı) {
        bu.x = bu.x + dx
        bu.y = bu.y + dy
    }
}

p = Nokta(3, 4)                 # alanlar sırayla
q = Nokta(x=1, etiket="q")      # ya da adıyla; verilmeyen varsayılanından
yazdir(p, p.uzaklik())          # Nokta(x=3, y=4, etiket="nokta") 5
p.tasi(1, 1)
p.x = 10                        # alan ataması
noktalar: Liste[Nokta] = [p, q] # yapı adı bir tiptir
```

- Alanlar `ad`, `ad: Tip` ya da `ad: Tip = varsayılan` biçiminde, her biri ayrı
  satırda yazılır. Varsayılanı olan alanlar sonda gelir. Varsayılan her
  kurulumda yeniden hesaplanır (iki nesne aynı listeyi paylaşmaz).
- Kurarken eksik zorunlu alan, fazla argüman, bilinmeyen ya da iki kez verilen
  alan hata verir. Tip yazılmış alana uymayan değer, kurarken de atarken de
  `Tip hatası` verir.
- Yöntemler `işlev` ile yazılır, `nesne.yontem(...)` ile çağrılır; içinde `bu`
  nesnenin kendisidir. Yöntem adları yerleşik adlarla çakışabilir (`p.uzunluk()`).
- Yapı değerleri model gibi paylaşılır: `r = p` aynı nesneyi gösterir, `r.x = 1`
  `p.x`'i de değiştirir; `==` aynı nesne olup olmadığına bakar.
- Yapılar işlevler gibi dosyanın herhangi bir yerinde tanımlanabilir ve
  `kullan "dosya.turk"` ile başka dosyalardan alınır.
- `turk denetle` kurucuyu (eksik, fazla, bilinmeyen alan), tipi bilinen
  nesnelerde alan ve yöntem adlarını, alan ve parametre tiplerini, yöntemlerin
  dönüş tiplerini çalıştırmadan denetler.

Kalıtım ve arayüz yoktur (bilerek ertelendi). Tam örnek:
`examples/deneyler.turk`.

## Hata yakalama

`dene` bloğunda bir hata olursa blok orada durur ve `yakala` bloğu çalışır. `yakala`
sonrasına bir ad yazılırsa hata o ada atanır: `hata.mesaj` açıklama, `hata.tur`
hatanın türüdür (`Değer hatası`, `Çalıştırma hatası`, …).

```turk
dene {
    veri_yukle("yok.csv")
} yakala hata {
    yazdir("Veri yüklenemedi:", hata.mesaj)
}

her oran için [0.1, 0, 0.01] {
    dene { yazdir(1 / oran) } yakala { yazdir("atlandı") }
}
```

`yakala`, `}` ile aynı satırda ya da bir sonraki satırda gelebilir. Sözdizimi hataları
çalıştırmadan önce bildirildiği için yakalanmaz.

## Yerleşik işlevler

| İşlev | Ne yapar | Örnek |
|-------|----------|-------|
| `yazdir(a, b, ...)` | Değerleri boşlukla ayırarak yazdırır | `yazdir("kayıp:", k)` |
| `uzunluk(x)` | Liste, metin, sözlük ya da demet uzunluğu | `uzunluk([1, 2])` → `2` |
| `aralik(n)` / `aralik(a, b)` / `aralik(a, b, adim)` | Sayı listesi | `aralik(1, 4)` → `[1, 2, 3]` |
| `yuvarla(x [, basamak])` | Yuvarlar | `yuvarla(0.12345, 2)` → `0.12` |
| `mutlak(x)`, `karekok(x)`, `us(x, y)` | Matematik | `us(2, 10)` → `1024` |
| `min(...)`, `maks(...)`, `toplam(...)`, `ortalama(...)` | Sayılar ya da bir liste üzerinde | `ortalama([1, 2, 3])` → `2` |
| `metin(x)`, `sayi(x)` | Tür dönüşümü (`sayi("0,5")` de olur) | `sayi("12")` → `12` |
| `ekle(liste, x)` | Sonuna öğe eklenmiş yeni liste | `l = ekle(l, 4)` |

Bilinmeyen bir ad yazıldığında yorumlayıcı en yakın adı önerir:
`Bilinmeyen işlev 'yazdr' — 'yazdir' mi demek istediniz?`

Kendi işlevleriniz ve yerleşik işlevler yalnızca konumsal argüman alır. `ad=değer`
biçimi sözdiziminde vardır ve model değerleriyle birlikte kullanılacaktır.

## Yöntemler

Yöntemler `deger.yontem(...)` biçiminde çağrılır ve zincirlenebilir:
`"  Merhaba ".kirp().buyuk()`. Türkçe karakterli ya da karaktersiz yazılabilir.

| Tür | Yöntem | Ne yapar | Örnek |
|-----|--------|----------|-------|
| Metin | `buyuk()`, `kucuk()` | Türkçe kurallarıyla büyük / küçük harf (`i` ↔ `İ`, `ı` ↔ `I`) | `"istanbul".buyuk()` → `"İSTANBUL"` |
| Metin | `kirp()` | Baştaki ve sondaki boşlukları siler | `" a ".kirp()` → `"a"` |
| Metin | `bol([ayirici])` | Listeye böler; ayırıcı yoksa boşluklardan | `"a,b".bol(",")` → `["a", "b"]` |
| Metin | `degistir(eski, yeni)` | Bütün geçişleri değiştirir | `"aba".degistir("a", "e")` → `"ebe"` |
| Metin | `icerir(x)`, `baslar(x)`, `biter(x)` | Mantıksal sonuç | `"veri.csv".biter(".csv")` → `doğru` |
| Metin | `bul(x)` | İlk geçişin karakter konumu, yoksa `-1` | `"çiçek".bul("ek")` → `3` |
| Liste | `ekle(x)` | Sonuna `x` eklenmiş yeni liste | `[1].ekle(2)` → `[1, 2]` |
| Liste | `sirala()`, `ters()` | Sıralanmış / ters çevrilmiş yeni liste | `[3, 1].sirala()` → `[1, 3]` |
| Liste | `birlestir([ayirici])` | Öğeleri metin olarak birleştirir | `["a", "b"].birlestir("-")` → `"a-b"` |
| Liste, demet | `icerir(x)`, `bul(x)` | İçeriyor mu / konumu (`-1`) | `(1, 2).icerir(2)` → `doğru` |
| Demet | `liste()` | Listeye çevirir | `(1, 2).liste()` → `[1, 2]` |
| Sözlük | `anahtarlar()`, `degerler()`, `ogeler()` | Liste döndürür (`ogeler`: `(anahtar, değer)` demetleri) | |
| Sözlük | `icerir(anahtar)` | Anahtar var mı | `ayar.icerir("oran")` |
| Sözlük | `al(anahtar [, varsayilan])` | Değer; anahtar yoksa varsayılan ya da `yok` | `ayar.al("sabir", 10)` |
| Sözlük | `ekle(anahtar, deger)` | Anahtarı eklenmiş ya da güncellenmiş yeni sözlük | `ayar = ayar.ekle("epoch", 30)` |
| Hepsi | `uzunluk()` | Öğe ya da karakter sayısı | `"abc".uzunluk()` → `3` |

## Modüller ve çok dosyalı betikler

### Başka bir dosyayı kullanmak

`kullan "dosya.turk"` o dosyayı çalıştırır; dosyadaki işlevler ve üst düzey
değişkenler kullanan betikte tanımlı olur.

```turk
# ayarlar.turk
AYAR = {"epoch": 30, "oran": 0.002}

# ana.turk
kullan "ayarlar"          # uzantı yazılmazsa .turk (ya da .türk) denenir
yazdir(AYAR["epoch"])
```

- Yol, `kullan` yazan dosyanın dizinine göre çözülür (`turk calistir` ile
  çalıştırılan dosya için de). REPL'de çalışma dizinine göredir.
- Her dosya bir kez yüklenir: aynı dosyayı birden çok dosya `kullan`ırsa ikincisi
  bir şey yapmaz.
- Döngüsel içe aktarma hata verir:
  `Döngüsel içe aktarma: a.turk → b.turk → a.turk`.
- Yüklenen dosyadaki bir hata, hangi dosyada olduğunu söyler
  (`[ayarlar.turk] Satır 3: ...`); `turk calistir` o dosyanın satırını gösterir.
  Yarıda kalan bir dosya yüklenmiş sayılmaz.
- `kullan` işlev içinde yazılamaz; dosyanın başında olması önerilir.

Tam örnek: `examples/cok_dosyali/` (`ana.turk`, `modeller.turk`, `ayarlar.turk`).

### Standart kütüphane

`kullan modul` modülü aynı adla bir değer olarak tanımlar; işlevleri
`modul.islev(...)`, sabitleri `modul.sabit` ile kullanılır. Modül işlevleri yalnızca
konumsal argüman alır.

```turk
kullan matematik
kullan metin
yazdir(metin.bicimle("sin(pi/2) = {}", matematik.sin(matematik.pi / 2)))
```

Modül adları yerleşik işlevleri gölgelemez: `kullan metin` sonrasında da `metin(5)`
yerleşik işlevdir. `kullan` yazmadan `matematik.pi` kullanılırsa hata
`önce 'kullan matematik' yazın` der.

| Modül | Üye | Ne yapar | Örnek |
|-------|-----|----------|-------|
| `matematik` | `pi`, `e` | Sabitler | `matematik.pi` |
| `matematik` | `sin(x)`, `cos(x)`, `tan(x)`, `atan(x)` | Trigonometri (radyan) | `matematik.cos(0)` → `1` |
| `matematik` | `ln(x)`, `log10(x)`, `log(x, taban)` | Logaritma (`x` pozitif olmalı) | `matematik.log(8, 2)` → `3` |
| `matematik` | `ustel(x)`, `us(x, y)` | `e^x`, `x^y` | `matematik.ustel(0)` → `1` |
| `matematik` | `taban(x)`, `tavan(x)`, `mutlak(x)`, `isaret(x)`, `karekok(x)` | | `matematik.taban(-1.5)` → `-2` |
| `metin` | `bicimle(sablon, ...)` | Her `{}` yerine sıradaki değer | `metin.bicimle("{}/{}", 1, 2)` → `"1/2"` |
| `metin` | `birlestir(liste [, ayirici])` | Öğeleri metin olarak birleştirir | `metin.birlestir([1, 2], "-")` → `"1-2"` |
| `metin` | `tekrarla(m, n)`, `ters(m)` | | `metin.tekrarla("ab", 2)` → `"abab"` |
| `metin` | `sayi_mi(m)` | Sayıya çevrilebilir mi (`"2,5"` de olur) | `metin.sayi_mi("12")` → `doğru` |
| `dosya` | `oku(yol)`, `satirlar(yol)` | Metin ya da satır listesi | `dosya.satirlar("liste.txt")` |
| `dosya` | `yaz(yol, x)`, `ekle(yol, x)` | Dosyaya yazar / sonuna ekler | `dosya.ekle("log.txt", "bitti\n")` |
| `dosya` | `var_mi(yol)` | Dosya ya da dizin var mı | `dosya.var_mi("model.json")` |
| `zaman` | `simdi()` | Unix zamanı (saniye) | |
| `zaman` | `sayac()` | Program başından beri geçen süre (saniye, süre ölçmek için) | `bas = zaman.sayac()` |
| `zaman` | `tarih()` | `YYYY-AA-GG SS:DD:SS` (UTC) | `"2026-12-16 17:05:00"` |
| `zaman` | `bekle(saniye)` | Bekler (en çok 86400) | `zaman.bekle(0.5)` |

`dosya` yolları çalışma dizinine göredir. `turk denetle` dosyaya yazmaz ve
beklemez; henüz olmayan bir dosyayı okumak orada boş metin döndürür. `zaman`
modülü tarayıcıda (WASM) kullanılamaz.

## Model, katman ve veri değerleri

Model, katman, veri ve optimizer birer değerdir: değişkene atanır, işleve verilir,
aynı betikte birden çok model yan yana eğitilebilir.

```turk
veri = veri_yukle("examples/veri/yorumlar.csv", bolme=0.2)

model = Model(
    Katman.Giris(100),
    Katman.Yogun(64, aktivasyon="relu"),
    Katman.Yogun(2, aktivasyon="softmax")
)
model.derle(Adam(0.001), kayip="capraz_entropi")
gecmis = model.egit(veri, epoch=50)
yazdir(gecmis.son_kayip, model.dogruluk(veri.dogrulama))
model.kaydet("yorum_modeli.json")
```

Tam örnek: [`examples/model_degeri.turk`](../examples/model_degeri.turk).

**Katmanlar.** `Katman.Giris(n)` yalnızca giriş boyutunu verir ve modelin ilk öğesidir;
sonraki katmanlar giriş boyutunu öncekinden alır.

| Değer | Eski komut karşılığı |
|-------|----------------------|
| `Katman.Yogun(cikis, aktivasyon="relu")` | `yogun(giris, cikis, "relu")` |
| `Katman.Dropout(oran)` | `dropout(oran)` |
| `Katman.BatchNorm([epsilon, momentum])` | `batch_norm(giris, ...)` |
| `Katman.Duzlestir()` | `flatten(giris)` |
| `Katman.PReLU([alfa])` | `prelu(giris, ...)` |
| `Katman.Conv2D(...)`, `Katman.LSTM(...)`, … | Diğer katmanlar eski komuttaki argümanların tamamıyla yazılır |

**Optimizer'lar:** `Adam(oran)`, `AdamW`, `SGD`, `RMSProp`, `Nadam`, `AdaGrad`;
`Adam(ogrenme_orani=0.001)` de olur.

**Model yöntemleri ve özellikleri:**

| Yöntem | Ne yapar |
|--------|----------|
| `model.derle(optimizer, kayip="...", cihaz="...")` | `derle(...)` gibi; optimizer verilmezse `Adam` |
| `model.egit(veri, epoch=50, batch=32, ...)` | `egit(...)` gibi (`sabir`, `kirp`, `plan`, … aynı); `batch` verilmezse 32. Sözlük döndürür: `son_kayip` ve `epoch` (çalışan epoch sayısı; `sabir` ile erken durursa istenenden az olur) |
| `model.dogruluk(veri)`, `model.degerlendir(veri)` | Doğruluk / kayıp; verinin doğrulama kümesi varsa o kullanılır |
| `model.tahmin([[...]])` | `tahmin(...)` gibi |
| `model.kaydet("model.json")` | JSON olarak kaydeder |
| `model.ozet()` | Katman özeti (metin) |
| `model.katman_sayisi`, `model.parametre_sayisi` | Sayı |

**Veri:** `veri = veri_yukle(...)` yüklenen veri setini bir değer olarak verir.
`veri.dogrulama` doğrulama kümesidir (yalnızca `dogruluk` / `degerlendir` ile);
`veri.kaynak` dosya adı, `veri.ozellik_sayisi` özellik sayısıdır.

Bir modelin yöntemleri yalnızca kendi modelini kullanır: `model_olustur()` ile kurulan
etkin model ve `veri_yukle(...)` ile etkin olan veri değişmez. Eski komutlar 0.7.x
boyunca çalışmaya devam eder; aynı modeli iki biçimde kurmak aynı tohumla aynı kaybı
verir (`tests/dil_degerleri.rs`).

## Komutlar

| Komut | Ne yapar | Örnek |
|-------|----------|-------|
| `model_olustur()` | Boş bir sıralı (Sequential) model başlatır | `model_olustur()` |
| `katman_ekle(katman)` | Modele katman ekler — bkz. [Katmanlar](#katmanlar) | `katman_ekle(yogun(2, 8, "relu"))` |
| `derle(optimizer [, kayip] [, anahtarlar])` | Optimizer ve kayıp fonksiyonunu seçer | `derle(adam(0.01), ikili_capraz_entropi())` |
| `veri_yukle("kaynak" [, anahtarlar])` | CSV ya da yerleşik veri setini yükler (göreli yollar çalışma dizinine göredir; `NaN`/`inf` hücreler reddedilir) | `veri_yukle("veri.csv", bolme=0.2)` |
| `egit(epoch, batch [, anahtarlar])` | Modeli eğitir | `egit(200, 4, sabir=15)` |
| `tahmin([[...], ...])` | Her satırı bir örnek olarak tahmin eder (`tahmin_et` de olur) | `tahmin([[0.0, 1.0], [1.0, 1.0]])` |
| `degerlendir()` | Doğrulama (yoksa eğitim) kümesinde MSE kaybını döndürür | `k = degerlendir()` |
| `dogruluk()` | Doğrulama (yoksa eğitim) kümesinde doğruluk oranını döndürür | `d = dogruluk()` |
| `metin_veri_yukle("dosya.csv" [, anahtarlar])` | Metin sütunundan BPE sözlüğü eğitir, metinleri kimliklere kodlar — bkz. [Türkçe metin](#türkçe-metin-ve-dizi-modelleri) | `metin_veri_yukle("yorumlar.csv", uzunluk=16)` |
| `tahmin_metin("…" [, "…"])` | Metinleri sınıflandırır, sınıf adı ve olasılığı yazar | `tahmin_metin("çok güzeldi")` |
| `dil_verisi_yukle("dosya.txt" [, anahtarlar])` | Düz metinden (her satır bir metin) sözlük ve "önceki birimler → sonraki birim" örnekleri kurar — bkz. [Metin üretmek](#metin-üretmek) | `dil_verisi_yukle("adlar.txt", uzunluk=16)` |
| `metin_uret(["başlangıç"] [, anahtarlar])` | Başlangıcın devamını modele yazdırır, metni döndürür | `metin_uret("kara", sicaklik=0.8)` |
| `sozluk_kaydet("dosya.json")` / `sozluk_yukle("dosya.json")` | Tokenizer, dizi uzunluğu ve sınıf adlarını kaydeder / yükler | `sozluk_kaydet("sozluk.json")` |
| `model_bilgisi()` | Katman zinciri, parametre sayısı, optimizer ve kaybı yazdırır | `model_bilgisi()` |
| `kaydet("dosya.json")` / `yukle("dosya.json")` | Modeli JSON olarak kaydeder / yükler | `kaydet("xor_model.json")` |
| `ikili_kaydet("dosya.bin")` / `ikili_yukle("dosya.bin")` | İkili checkpoint, JSON'dan küçük (`modeli_ikili_kaydet/yukle` de olur). Eski sürümlerin `.bin` dosyalarını da okur | `ikili_kaydet("model.bin")` |
| `onnx_disa_aktar("dosya.onnx")` | Standart ONNX (protobuf) yazar; ONNX Runtime gibi araçlarda çalışır. Desteklenen katmanlar: `yogun` (bütün aktivasyonlar), `batch_norm`, `prelu`, `dropout`, `flatten`. Ağırlıklar float32 saklanır | `onnx_disa_aktar("model.onnx")` |
| `onnx_disa_aktar("dosya.onnx.json")` | TÜRK'e özgü ONNX JSON tanımı yazar (bütün katmanlar, ağırlıklarıyla); yalnız TÜRK geri okur | `onnx_disa_aktar("model.onnx.json")` |
| `onnx_ice_aktar("dosya")` | `onnx_disa_aktar` çıktısından (`.onnx` ya da `.onnx.json`) modeli geri yükler; varsayılan Adam + MSE ile derlenir, başka ayarla eğitmek için `derle(...)` çağırın. Başka araçların yazdığı ONNX dosyaları okunmaz | `onnx_ice_aktar("model.onnx")` |
| `tohum(sayi)` | Ağırlık başlatma, karıştırma ve dropout'u sabitler; aynı betik her çalıştırmada aynı sonucu verir | `tohum(42)` |
| `cihaz_bilgisi()` | Kullanılabilir hesaplama cihazlarını listeler (`cihazlar()` de olur) | `cihaz_bilgisi()` |
| `model_zoo()` | Model Zoo listesini gösterir | `model_zoo()` |
| `model_indir("id" [, "hedef"])` | Model Zoo'dan model betiğini indirir | `model_indir("xor")` |
| `model_calistir("id")` | İndirilen Zoo modelini çalıştırır | `model_calistir("xor")` |

### `derle` anahtarları

| Anahtar | Anlamı | Varsayılan |
|---------|--------|------------|
| 1. konumsal / `optimizer` | `adam`, `adam(0.01)`, `sgd(ogrenme_orani=0.1)` … | zorunlu |
| 2. konumsal / `loss` / `kayip` | Kayıp fonksiyonu adı, `()` isteğe bağlı | `mse` |
| `ogrenme_orani` / `lr` | Öğrenme oranı; optimizer içindeki değerden önceliklidir | `0.001` |
| `cihaz` | `cpu`, `paralel` (çok çekirdekli CPU, sonuç `cpu` ile bit bit aynı) ya da `gpu` (yalnızca `--features gpu` / `cuda` derlemesi ve gerçek GPU; yoksa hata verir). Bkz. `turk cihaz` ve [performans.md](performans.md) | `cpu` |

### `veri_yukle` anahtarları

| Anahtar | Anlamı |
|---------|--------|
| 1. tırnaklı değer / `kaynak` | CSV yolu ya da yerleşik veri seti adı |
| `hedef_kolon` / `etiket` | Etiket sütununun adı (varsayılan: son sütun) |
| `bolme` | Doğrulamaya ayrılacak oran, ör. `0.2` |

Yerleşik veri setleri (aynı adlı bir dosya yoksa bellekten üretilir):

| Ad | İçerik |
|----|--------|
| `"xor"` | Klasik XOR: 4 örnek, 2 özellik, ikili etiket |
| `"kume"` | İki Gauss kümesi: 240 örnek, 2 özellik, ikili etiket (merkezler yaklaşık −1.5 ve +1.5) |

`veri_yukle` yalnızca CSV okur. `.npz` / `.npy` (NumPy), IDX (`*-ubyte`), `.gz` / `.zip`,
`.parquet` ve `.xlsx` dosyaları hem çalıştırırken hem `turk check` ile denetlerken nasıl CSV'ye
çevrileceğini söyleyen bir hata verir. MNIST'i CSV olarak almak için: `turk veri mnist mnist.csv`.

### `egit` anahtarları

| Anahtar | Anlamı |
|---------|--------|
| 1. konumsal / `epoch` | Epoch sayısı |
| 2. konumsal / `batch_boyutu` / `batch` | Batch boyutu |
| `sabir` | Erken durdurma: iyileşme olmadan beklenecek epoch |
| `min_delta` | Erken durdurma: iyileşme sayılacak en küçük fark (varsayılan `0.0001`) |
| `devam_et` | `evet` ise son `kaydet` dosyasından eğitime devam eder. Dosya ağırlıklarla birlikte optimizer'ın ayarlarını ve birikmiş durumunu (Adam momentleri, SGD hızı, adım sayaçları) da taşır; devam, kesintisiz eğitimle aynı sonucu verir |
| `gecmis` | Eğitim geçmişinin (kayıplar) yazılacağı JSON dosyası, ör. `gecmis="gecmis.json"` |
| `kirp` | Gradyan kırpma: bütün gradyanların birlikte L2 normu bu değeri aşarsa ölçeklenir, ör. `kirp=1.0` |
| `plan` | Öğrenme oranı planı: `sabit`, `adim` ya da `kosinus` |
| `isinma` | Planın başında öğrenme oranının doğrusal arttığı epoch sayısı |
| `adim_her`, `adim_carpan` | `plan="adim"`: her `adim_her` epoch'ta oran `adim_carpan` ile çarpılır (varsayılan 10 ve 0.5) |
| `min_oran` | `plan="kosinus"`: oranın ineceği en düşük çarpan (varsayılan 0) |
| `plan_suresi` | Planın toplam süresi (epoch). Verilmezse o `egit` çağrısının epoch sayısıdır; eğitimi parça parça yapacaksanız bütün süreyi verin |

Öğrenme oranı planı ve tamamlanan epoch sayısı model dosyasına yazılır. `devam_et=evet` ile
aynı plan kaldığı epoch'tan sürer; farklı bir plan verilirse yeni plan o andan başlar.

```turk
egit(100, 32, plan="kosinus", isinma=5, min_oran=0.01, kirp=1.0)
```

`egit` çalışma dizinine kendiliğinden dosya yazmaz. `kaydet("model.json")` eğitimden önce
çağrılmışsa en iyi ağırlıklar `model_en_iyi.json`, geçmiş `model_gecmis.json` olarak onun
yanına yazılır; çağrılmamışsa en iyi ağırlıklar geçici dizinde tutulup eğitim sonunda silinir.

**Etiketler ve çıkış boyutu:** son katman 1 çıkışlıysa etiket tek sayıdır
(`ikili_capraz_entropi` için 0 ya da 1). Son katman `k` çıkışlıysa ve CSV'de tek etiket
sütunu varsa etiketler 0..k−1 arası sınıf kimliği sayılır ve otomatik one-hot'a çevrilir
(`seyrek_capraz_entropi` kimliği doğrudan kullanır). Uyuşmayan durumlar hem `turk check`
hem çalıştırma sırasında açıklayıcı bir hatayla durur.

## Katmanlar

| DSL adı (takma adlar) | Parametreler | Örnek |
|-----------------------|--------------|-------|
| `yogun` (`dense`) | girdi, çıktı, aktivasyon | `yogun(784, 128, "relu")` |
| `dropout` | oran | `dropout(0.3)` |
| `prelu` | özellik sayısı, [başlangıç α = 0.25] | `prelu(8)` — negatif eğimi özellik başına öğrenilen ReLU |
| `batch_norm` (`batchnorm`) | özellik sayısı [, epsilon, momentum] | `batch_norm(128)` |
| `conv2d` (`evrim`) | yükseklik, genişlik, kanal, filtre, çekirdek [, aktivasyon] | `conv2d(28, 28, 1, 8, 3, relu)` |
| `maxpool` (`havuz`) | yükseklik, genişlik, kanal, havuz boyutu | `maxpool(26, 26, 8, 2)` |
| `flatten` (`duzlestir`) | boyut | `flatten(400)` |
| `gommeli` (`embedding`, `gomme`) | `kelime`, `boyut`, `sekans` [, `dolgu`] | `gommeli(kelime=1000, boyut=32, sekans=20, dolgu=evet)` |
| `evrisim1d` (`conv1d`) | `giris`, `cikis`, `cekirdek`, `uzunluk` | `evrisim1d(giris=32, cikis=16, cekirdek=3, uzunluk=20)` |
| `rnn` (`basit_rnn`) | `giris`, `gizli`, `sekans` [, `dizi_dondur`] | `rnn(giris=16, gizli=32, sekans=20)` |
| `lstm` | `giris`, `gizli`, `sekans` [, `dizi_dondur`] | `lstm(giris=16, gizli=32, sekans=20)` |
| `gru` | `giris`, `gizli`, `sekans` [, `dizi_dondur`] | `gru(giris=16, gizli=32, sekans=20, dizi_dondur=evet)` |
| `dikkat` (`oz_dikkat`, `attention`) | `giris`, `sekans` [, `boyut`, `baslik`, `maske`, `dizi_dondur`, `konum`] | `dikkat(giris=16, sekans=20, boyut=16, baslik=4, maske=evet)` |

Dizi katmanları (`gommeli`, `evrisim1d`, `rnn`, `lstm`, `gru`, `dikkat`) girdiyi
`(örnek, sekans × özellik)` biçiminde düz bir satır olarak alır: `t` adımının
özellikleri `t·özellik … (t+1)·özellik` sütunlarındadır. `gommeli(kelime, boyut, sekans)`
çıktısı doğrudan `lstm(giris=boyut, sekans=sekans, …)` girdisidir.

- `rnn` / `lstm` / `gru`: `dizi_dondur=hayır` (varsayılan) son gizli durumu `(örnek, gizli)`,
  `dizi_dondur=evet` tüm adımları `(örnek, sekans × gizli)` verir; üst üste koymak için
  alttaki katmanda `evet` kullanın. LSTM'in unutma kapısı bias'ı 1 ile başlar.
- `dikkat`: ölçekli nokta çarpımı öz-dikkat. Varsayılan çıktı zaman
  ortalamasıdır `(örnek, boyut)`; `dizi_dondur=evet` ile `(örnek, sekans × boyut)`.
  Girdiye sinüs/kosinüs konum kodlaması eklenir, böylece sözcük sırası sonucu etkiler
  (`konum=hayır` ile kapatılır).
  - `baslik=H`: çok başlıklı dikkat; `boyut` H'ye tam bölünmeli, her başlık `boyut/H`
    sütunla ayrı dikkat hesaplar, çıktılar yan yana birleşir (ayrı çıkış projeksiyonu
    yoktur, sonraki `yogun` katmanı başlıkları karıştırır). Varsayılan 1.
  - `maske=evet`: dolgu maskesi. Girdisi tamamen sıfır olan adımlar dolgu sayılır: hiçbir
    adım onlara bakmaz, ortalama çıkışa katılmaz, `dizi_dondur=evet` çıktısında sıfır kalır
    (üstteki maskeli `dikkat` de onları tanır). Sıfır vektörü `gommeli(..., dolgu=evet)`
    üretir: `<dolgu>` belirteci (kimlik 0) sıfır vektör olur ve öğrenilmez.
  - Örnek: `examples/transformer_siniflandirici.turk` (iki katman, 4 başlık, maskeli).

## Türkçe metin ve dizi modelleri

`metin_veri_yukle` bir CSV'deki metin sütunundan **alt-sözcük (BPE) sözlüğü** öğrenir.
Türkçe eklemeli olduğu için sözcük düzeyinde sözlük her çekimi ayrı kelime sayar;
BPE ise sık geçen harf dizilerini birleştirerek kökleri ve ekleri ayrı birimler olarak
öğrenir; sık geçen sözcükler tek birim olur, görülmemiş çekimler parçalarına ayrılır (ekleri çok tekrarlanan bir metinde: `▁ev ler imiz den`). Küçük harfe çevirme Türkçe kurallarıyla yapılır (`I → ı`, `İ → i`).

| Anahtar | Anlamı | Varsayılan |
|---------|--------|------------|
| 1. tırnaklı değer / `dosya` | CSV yolu (ilk satır başlık, tırnaklı alanlar desteklenir) | zorunlu |
| `metin` | Metin sütununun adı | `metin` |
| `etiket` | Etiket sütununun adı | `etiket` |
| `sozluk` | En fazla kaç birim (dolgu ve bilinmeyen dahil) | `300` |
| `uzunluk` | Her metnin kodlanacağı kimlik sayısı; kısa metinler soldan `0` ile doldurulur | `20` |
| `bolme` | Doğrulamaya ayrılacak oran | yok |

Etiketler sınıf adlarına göre sıralanır: iki sınıf → tek sütun `0/1` (`sigmoid` +
`ikili_capraz_entropi`), daha fazlası → one-hot (`softmax` + `capraz_entropi`).
`turk check`, gömme katmanının `kelime` değeri sözlükten küçükse hata verir.

```turk
metin_veri_yukle("examples/veri/duygu.csv", sozluk=300, uzunluk=16, bolme=0.2)

model_olustur()
katman_ekle(gommeli(kelime=300, boyut=16, sekans=16))
katman_ekle(lstm(giris=16, gizli=16, sekans=16))
katman_ekle(yogun(16, 1, "sigmoid"))
derle(adam(0.01), ikili_capraz_entropi)
egit(12, 16)

tahmin_metin("Kitap hiç de kötü değildi")
sozluk_kaydet("duygu_sozluk.json")
```

Tam örnekler: [`examples/duygu_analizi.turk`](../examples/duygu_analizi.turk) (LSTM) ve
[`examples/duygu_dikkat.turk`](../examples/duygu_dikkat.turk) (öz-dikkat). Veri seti:
[`examples/veri/`](../examples/veri/README.md). Gerçek film yorumlarıyla:
[`examples/duygu_film.turk`](../examples/duygu_film.turk).

### Metin üretmek

`dil_verisi_yukle` düz bir metin dosyası okur; boş olmayan her satır ayrı bir metindir
(bir ad, bir cümle, bir dize). Sözlüğü `metin_veri_yukle` gibi öğrenir, etiket istemez:
hedef, metnin bir sonraki birimidir. Birimler harf ise `kara` satırından `∅ → k`, `k → a`, `ka → r`,
`kar → a` ve `kara → bitti` örnekleri çıkar.

| Anahtar | Anlamı | Varsayılan |
|---------|--------|------------|
| 1. tırnaklı değer / `dosya` | Metin dosyasının yolu (UTF-8) | zorunlu |
| `sozluk` | En fazla kaç birim (dolgu ve bilinmeyen dahil) | `300` |
| `uzunluk` | Tahmin ederken bakılan önceki birim sayısı | `20` |
| `bolme` | Doğrulamaya ayrılacak satırların oranı; bir satırın parçaları iki kümeye birden düşmez | yok |

Son katman sözlükteki her birim için bir olasılık verir: `yogun(..., sozluk, "softmax")` ve
`seyrek_capraz_entropi`. Bütün örnekler bellekte tutulur; örnek sayısı × `uzunluk` 64 milyonu
aşarsa komut hata verir.

`metin_uret` başlangıcın devamını birim birim yazar. Model metni bitirince ya da `uzunluk`
yeni birim yazılınca durur.

| Anahtar | Anlamı | Varsayılan |
|---------|--------|------------|
| 1. tırnaklı değer / `baslangic` | Tamamlanacak metin; verilmezse baştan yazar | boş |
| `uzunluk` | En fazla kaç yeni birim | `40` |
| `sicaklik` | `0`: hep en olası birim; `1`: modelin verdiği olasılıklar; büyüdükçe seçimler çeşitlenir | `0.8` |

```turk
tohum(42)
dil_verisi_yukle("examples/veri/ilceler.txt", sozluk=60, uzunluk=16, bolme=0.1)

model_olustur()
katman_ekle(gommeli(kelime=60, boyut=16, sekans=16))
katman_ekle(lstm(giris=16, gizli=64, sekans=16))
katman_ekle(yogun(64, 60, "softmax"))
derle(adam(0.003), seyrek_capraz_entropi)
egit(25, 64)

yazdir(metin_uret())                       # baştan bir ad
yazdir(metin_uret("kara", sicaklik=0.5))   # başlangıcı tamamla
```

Sonuç küçük harflidir ve noktalama işaretlerinden önce boşluk bulunur, çünkü sözlük metni
böyle parçalar. `sozluk_kaydet` / `sozluk_yukle` burada da çalışır. Adım adım anlatım:
[Ders 5](egitim/05_metin_uretme.md).

## Aktivasyonlar

`relu`, `leakyrelu`, `sigmoid`, `tanh`, `softmax`, `linear`, `elu`, `selu`, `swish` (`silu`),
`gelu` (tam tanım, erf ile), `mish`. Öğrenilebilir eğimli ReLU için `prelu(n)` katmanı kullanılır.

## Optimizer'lar

| Ad | Not |
|----|-----|
| `sgd` | Momentumsuz stokastik gradyan iniş |
| `adam` | β1=0.9, β2=0.999 |
| `adamw` | Adam + 0.01 ağırlık azaltma |
| `rmsprop` | ρ=0.9 |
| `nadam` | Nesterov momentumlu Adam, β1=0.9, β2=0.999 |
| `adagrad` | Kare gradyan toplamıyla ölçeklenen oran, ε=1e-10 |

Öğrenme oranı üç biçimde verilebilir: `adam(0.01)`, `adam(ogrenme_orani=0.01)`
ya da `derle(adam, ogrenme_orani=0.01)`.

## Kayıp fonksiyonları

| Türkçe ad | Diğer adlar | Kullanım |
|-----------|-------------|----------|
| `ortalama_kare_hata` | `mse` | Regresyon, basit sınıflandırma |
| `ortalama_mutlak_hata` | `mae` | Aykırı değerlere dayanıklı regresyon |
| — | `huber` | MSE ile MAE arası |
| `ikili_capraz_entropi` | `binary_crossentropy` | Tek çıkışlı `sigmoid` ile ikili sınıflandırma |
| `capraz_entropi` | `categorical_crossentropy`, `crossentropy` | `softmax` ile çok sınıflı, one-hot etiket |
| `seyrek_capraz_entropi` | `sparse_categorical_crossentropy` | `softmax` ile çok sınıflı, tamsayı etiket |
| `kl_iraksamasi` | `kl`, `kl_divergence` | `softmax` ile yumuşak (olasılık) etiketler |
| `mentese` | `hinge` | Doğrusal çıkış, −1/1 etiket (0/1 etiket −1/1'e çevrilir) |
| `odak_kaybi` | `odak`, `focal` | Dengesiz ikili sınıflandırma, `sigmoid` çıkış (γ=2, α yok; DSL'den henüz ayarlanamaz) |

## Tam örnek

```turk
# XOR — examples/xor.turk
tohum(42)  # her çalıştırmada aynı sonuç
model_olustur()
katman_ekle(yogun(2, 8, "tanh"))
katman_ekle(yogun(8, 1, "sigmoid"))
derle(adam(0.05), ikili_capraz_entropi())
veri_yukle("xor")
egit(200, 4)
model_bilgisi()
tahmin([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
```

Diğer çalışan örnekler: `examples/hiperparametre_taramasi.turk` (değişken, döngü,
koşul, işlev), `examples/basit_model.turk`, `examples/main.turk`, `examples/proje.turk`,
`examples/mnist_cnn.turk`, `examples/turk_mnist.turk`.

## Planlanan yapılar

Aşağıdakiler henüz **desteklenmez**; `examples/taslak/` altındaki dosyalar bu
yapılarla yazılmıştır ve yol haritasının hedefidir.

| Yapı | Örnek | Hedef |
|------|-------|-------|
| Blok model tanımı | `Model Ad { Katman(...) }` | Faz 2 sonrası |
| Öğrenilen konum gömmeleri, tam Transformer bloğu (katman normu, ileri besleme) | `TransformerEncoder(...)` | Sonraki sürüm |
