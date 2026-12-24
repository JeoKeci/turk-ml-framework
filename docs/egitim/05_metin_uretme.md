# Ders 5 — Metin üreten model

**Hedef:** İlçe adlarından öğrenip yeni yer adları uyduran küçük bir dil modeli eğitmek.

## Dil modeli ne yapar?

Dil modeli tek bir soruya cevap verir: **bundan sonra ne gelir?** Metnin başını görür,
sıradaki her birim için bir olasılık verir. Birini seçip metne ekleriz, sonra aynı soruyu
yeniden sorarız. Büyük dil modelleri de böyle yazar; bu dersteki model aynı işi 25.596
parametreyle, harf harf yapar.

Etiketli veri gerekmez, çünkü cevap metnin içindedir. `kara` adından beş örnek çıkar:

```text
(boş)  →  k
k      →  a
ka     →  r
kar    →  a
kara   →  bitti
```

"Bitti" de öğrenilen bir cevaptır; model adı nerede keseceğini böyle bilir.

## Betik

[`examples/egitim/05_metin_uretme.turk`](../../examples/egitim/05_metin_uretme.turk):

```turk
uzunluk = 16
sozluk = 60

tohum(42)

dil_verisi_yukle("examples/veri/ilceler.txt", sozluk=sozluk, uzunluk=uzunluk, bolme=0.1)

model_olustur()
katman_ekle(gommeli(kelime=sozluk, boyut=16, sekans=uzunluk))
katman_ekle(lstm(giris=16, gizli=64, sekans=uzunluk))
katman_ekle(yogun(64, sozluk, "softmax"))
derle(adam(0.003), seyrek_capraz_entropi)
egit(25, 64)

her i için aralik(1, 11) {
    yazdir(i, metin_uret(sicaklik=0.8))
}
her sicaklik için [0, 0.5, 1, 1.5] {
    yazdir("sıcaklık", sicaklik, "→", metin_uret("kara", sicaklik=sicaklik))
}

sozluk_kaydet("egitim_yer_adi_sozluk.json")
kaydet("egitim_yer_adi_model.json")
```

1. **`dil_verisi_yukle`** dosyadaki her satırı ayrı bir metin sayar, sözlüğü öğrenir ve
   yukarıdaki örnekleri kurar: 934 addan 7.189 örnek. Bu küçük sözlükte birimlerin neredeyse
   hepsi harftir (yalnız `ar`, `an` ve `li` birleşmiştir; sözcük başındaki harf ayrı birim sayılır). `uzunluk=16`, tahmin ederken en
   fazla son 16 birime bakılacağını söyler.
2. **`bolme=0.1`** adların onda birini doğrulamaya ayırır. Bölme satır satır yapılır; yoksa
   aynı adın başı eğitimde, sonu doğrulamada olur ve sonuç olduğundan iyi görünürdü.
3. **`lstm`** harfleri soldan sağa okur, **`yogun(..., "softmax")`** sözlükteki her birime bir
   olasılık verir. Hedef tek bir birim numarası olduğu için kayıp `seyrek_capraz_entropi`'dir.
4. **`metin_uret`** başlangıcın devamını yazar; başlangıç vermezseniz baştan başlar.
5. **`sozluk_kaydet`**: başka bir betikte `sozluk_yukle` + `yukle` ile üretmeye devam
   edebilirsiniz.

Örnek çıktı (adlar ve sayılar derlemeye ve makineye göre değişebilir; betik, `--release`
derlemesiyle bir CI makinesinde yarım dakikadan kısa sürdü):

```text
1 çanak
2 pilgey
3 akpalı
4 akçai
5 kozmal
6 pamakkılı
7 pahane
8 denkin
9 çirekdır
10 baatla
sıcaklık 0 → karak
sıcaklık 0.5 → karaçeli
sıcaklık 1 → karat
sıcaklık 1.5 → karabuz
```

Bazıları gerçek bir yer adı gibi durur, bazıları durmaz. Model ezberden de yazmıyor: beş
ayrı tohumla üretilen yaklaşık 200'er adın 195–199'u listede yoktu.

## Sıcaklık

`sicaklik`, olasılıkların seçime nasıl yansıyacağını belirler:

| Değer | Sonuç |
|-------|-------|
| `0` | Hep en olası birim; aynı başlangıç hep aynı metni verir |
| `0.5`–`0.8` | Olası birimler öne çıkar; düzgün ama çeşitli |
| `1` | Modelin verdiği olasılıklar olduğu gibi |
| `1.5` ve üstü | Beklenmedik harfler çoğalır, metin bozulmaya başlar |

## Model ne kadar iyi?

Üretilen adlara bakarak karar vermek yanıltıcıdır. Dil modellerinde alışılmış ölçü
**şaşkınlıktır** (perplexity): modelin her adımda ortalama kaç eşit seçenek arasında kalmış
gibi olduğunu söyler, küçük olan iyidir. Doğrulama kaybından hesaplanır:

```turk
kullan matematik
yazdir(matematik.ustel(2.384))   # val_loss = 2.384 → yaklaşık 10,85
```

Aynı 93 doğrulama adında, sinir ağı kullanmayan eski bir yöntemle karşılaştırdık. **n-gram**
yalnız sayar: "`ar` harflerinden sonra en çok ne gelmiş?"

| Model | Şaşkınlık (doğrulama) |
|-------|-----------------------|
| Hiçbir şey öğrenmemiş (60 birim eşit olasılıklı) | 60 |
| 2-gram: son 1 birime bakar | 14,24 |
| 3-gram: son 2 birime bakar | 11,89 |
| 4-gram: son 3 birime bakar | 11,06 |
| Bu dersteki LSTM (5 tohumun ortalaması) | 10,97 |

Sonuç: bu kadar az veride LSTM, iyi ayarlanmış bir sayma yöntemiyle **başa baştır**, onu
geçtiğini söyleyemeyiz. İki yöntemin ayarı da aynı doğrulama adlarına bakılarak seçildi, yani
sayılar ikisi için de biraz iyimserdir. n-gram sayılarını depoda olmayan ayrı bir betikle, aynı
birimler ve aynı bölmeyle ölçtük. Sinir ağlarının üstünlüğü genellikle daha çok veriyle ve uzak
bağlamın önemli olduğu metinlerde ortaya çıkar.

## Veri seti

`examples/veri/ilceler.txt`: Wikidata'dan alınmış 934 ilçe adı (CC0, resmî liste değildir).
Ayrıntı: [`examples/veri/README.md`](../../examples/veri/README.md).

Kendi verinizde bir düz metin dosyası yeterlidir: her satıra bir metin. Kısa ve birbirine
benzeyen metinler (adlar, başlıklar, maniler) bu boyuttaki bir modele uygundur. Anlamlı
cümleler için çok daha büyük veri ve model gerekir.

## Deneyin

1. Kendi listenizi yapın (kuş, yemek ya da takım adları) ve dosya adını değiştirin.
2. `gizli=64` yerine `16` ve `128` deneyin; `val_loss` nasıl değişiyor? Eğitim kaybı düşerken
   `val_loss` yükseliyorsa model ezberlemeye başlamıştır ([Ders 3](03_veri.md)).
3. `lstm` yerine `gru(giris=16, gizli=64, sekans=uzunluk)` kullanın.
4. `sozluk=200` verin (gömme ve son katmanla birlikte) ve kaydedilen sözlükteki birimlere
   bakın. Şaşkınlığı yukarıdakiyle karşılaştırmayın: birimler değişince ölçü de değişir.
