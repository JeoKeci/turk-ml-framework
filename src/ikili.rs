//! TÜRK ikili model biçimi (`modeli_ikili_kaydet` / `modeli_ikili_yukle`).
//!
//! Dosya düzeni:
//!
//! ```text
//! "TURKIKL\0"  8 bayt imza
//! u32 LE       biçim sürümü (şu an 1)
//! gövde        serde verisi, aşağıdaki kodlamayla
//! ```
//!
//! Gövde kodlaması, TÜRK'ün 0.7.x'e kadar kullandığı `bincode` 1.x varsayılan
//! düzeniyle bayt bayt aynıdır: tamsayılar ve kayan noktalılar sabit
//! genişlikte little-endian, metin / dizi / sözlük uzunlukları `u64`,
//! `Option` bir bayt etiket, enum varyantı `u32` sıra numarası, yapı alanları
//! sırayla ve adsız. Bu sayede imzasız eski `.bin` dosyaları da aynı kod
//! çözücüyle okunur; `bincode` bağımlılığına gerek kalmaz (RUSTSEC-2025-0141,
//! bincode bakım dışı).
//!
//! Biçim kendini tanımlamaz (`deserialize_any` yok); okuyucu hangi yapıyı
//! beklediğini bilmek zorundadır.

use serde::de::{self, DeserializeOwned, DeserializeSeed, IntoDeserializer, Visitor};
use serde::ser::{self, Serialize};
use std::fmt;

/// Dosya başındaki imza.
pub const IMZA: &[u8; 8] = b"TURKIKL\0";
/// Bu sürümün yazdığı biçim numarası.
pub const BICIM_SURUMU: u32 = 1;

/// Kodlama / çözme hatası.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IkiliHata(pub String);

impl fmt::Display for IkiliHata {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for IkiliHata {}

impl ser::Error for IkiliHata {
    fn custom<T: fmt::Display>(msg: T) -> Self {
        IkiliHata(msg.to_string())
    }
}

impl de::Error for IkiliHata {
    fn custom<T: fmt::Display>(msg: T) -> Self {
        IkiliHata(msg.to_string())
    }
}

type Sonuc<T> = std::result::Result<T, IkiliHata>;

fn hata<T>(m: impl Into<String>) -> Sonuc<T> {
    Err(IkiliHata(m.into()))
}

/// Değeri imza + sürüm başlığıyla birlikte kodlar.
pub fn kodla<T: Serialize + ?Sized>(deger: &T) -> Sonuc<Vec<u8>> {
    let mut cikti = Vec::with_capacity(4096);
    cikti.extend_from_slice(IMZA);
    cikti.extend_from_slice(&BICIM_SURUMU.to_le_bytes());
    govde_kodla(deger, &mut cikti)?;
    Ok(cikti)
}

/// Yalnız gövdeyi (başlıksız) kodlar. Eski `bincode::serialize` çıktısıyla aynıdır.
pub fn govde_kodla<T: Serialize + ?Sized>(deger: &T, cikti: &mut Vec<u8>) -> Sonuc<()> {
    deger.serialize(&mut Yazici { cikti })
}

/// Baytların başında TÜRK ikili imzası var mı?
pub fn imzali_mi(baytlar: &[u8]) -> bool {
    baytlar.starts_with(IMZA)
}

/// İmzalı bir dosyanın gövdesini döndürür; imza yoksa `None`.
///
/// Sürüm bu okuyucunun bildiğinden yeniyse açık bir hata verir.
pub fn govdeyi_ayir(baytlar: &[u8]) -> Sonuc<Option<&[u8]>> {
    if !imzali_mi(baytlar) {
        return Ok(None);
    }
    let Some(surum) = baytlar.get(8..12) else {
        return hata("ikili model başlığı kesik (sürüm alanı eksik)");
    };
    let surum = u32::from_le_bytes([surum[0], surum[1], surum[2], surum[3]]);
    if surum == 0 || surum > BICIM_SURUMU {
        return hata(format!(
            "ikili model biçim sürümü {surum} bu TÜRK sürümünce desteklenmiyor \
             (desteklenen: 1..={BICIM_SURUMU}); TÜRK'ü güncelleyin"
        ));
    }
    Ok(Some(&baytlar[12..]))
}

/// Başlıksız gövdeyi çözer. Fazladan bayt kalırsa hata verir.
pub fn govde_coz<T: DeserializeOwned>(govde: &[u8]) -> Sonuc<T> {
    let mut okuyucu = Okuyucu { girdi: govde };
    let deger = T::deserialize(&mut okuyucu)?;
    if !okuyucu.girdi.is_empty() {
        return hata(format!(
            "ikili verinin sonunda {} bayt fazladan veri var",
            okuyucu.girdi.len()
        ));
    }
    Ok(deger)
}

// ---------------------------------------------------------------- yazıcı

struct Yazici<'a> {
    cikti: &'a mut Vec<u8>,
}

impl Yazici<'_> {
    fn uzunluk(&mut self, n: usize) {
        self.cikti.extend_from_slice(&(n as u64).to_le_bytes());
    }
}

macro_rules! sabit_yaz {
    ($($ad:ident: $t:ty),*) => {$(
        fn $ad(self, v: $t) -> Sonuc<()> {
            self.cikti.extend_from_slice(&v.to_le_bytes());
            Ok(())
        }
    )*};
}

impl<'a, 'b> ser::Serializer for &'a mut Yazici<'b> {
    type Ok = ();
    type Error = IkiliHata;
    type SerializeSeq = Self;
    type SerializeTuple = Self;
    type SerializeTupleStruct = Self;
    type SerializeTupleVariant = Self;
    type SerializeMap = Self;
    type SerializeStruct = Self;
    type SerializeStructVariant = Self;

    sabit_yaz!(
        serialize_i8: i8, serialize_i16: i16, serialize_i32: i32, serialize_i64: i64,
        serialize_i128: i128, serialize_u16: u16, serialize_u32: u32, serialize_u64: u64,
        serialize_u128: u128, serialize_f32: f32, serialize_f64: f64
    );

    fn serialize_bool(self, v: bool) -> Sonuc<()> {
        self.cikti.push(v as u8);
        Ok(())
    }
    fn serialize_u8(self, v: u8) -> Sonuc<()> {
        self.cikti.push(v);
        Ok(())
    }
    fn serialize_char(self, v: char) -> Sonuc<()> {
        let mut tampon = [0u8; 4];
        self.cikti
            .extend_from_slice(v.encode_utf8(&mut tampon).as_bytes());
        Ok(())
    }
    fn serialize_str(self, v: &str) -> Sonuc<()> {
        self.serialize_bytes(v.as_bytes())
    }
    fn serialize_bytes(self, v: &[u8]) -> Sonuc<()> {
        self.uzunluk(v.len());
        self.cikti.extend_from_slice(v);
        Ok(())
    }
    fn serialize_none(self) -> Sonuc<()> {
        self.cikti.push(0);
        Ok(())
    }
    fn serialize_some<T: Serialize + ?Sized>(self, v: &T) -> Sonuc<()> {
        self.cikti.push(1);
        v.serialize(self)
    }
    fn serialize_unit(self) -> Sonuc<()> {
        Ok(())
    }
    fn serialize_unit_struct(self, _: &'static str) -> Sonuc<()> {
        Ok(())
    }
    fn serialize_unit_variant(self, _: &'static str, i: u32, _: &'static str) -> Sonuc<()> {
        self.serialize_u32(i)
    }
    fn serialize_newtype_struct<T: Serialize + ?Sized>(self, _: &'static str, v: &T) -> Sonuc<()> {
        v.serialize(self)
    }
    fn serialize_newtype_variant<T: Serialize + ?Sized>(
        self,
        _: &'static str,
        i: u32,
        _: &'static str,
        v: &T,
    ) -> Sonuc<()> {
        self.cikti.extend_from_slice(&i.to_le_bytes());
        v.serialize(self)
    }
    fn serialize_seq(self, n: Option<usize>) -> Sonuc<Self> {
        let Some(n) = n else {
            return hata("ikili biçim uzunluğu bilinmeyen diziyi kodlayamaz");
        };
        self.uzunluk(n);
        Ok(self)
    }
    fn serialize_tuple(self, _: usize) -> Sonuc<Self> {
        Ok(self)
    }
    fn serialize_tuple_struct(self, _: &'static str, _: usize) -> Sonuc<Self> {
        Ok(self)
    }
    fn serialize_tuple_variant(
        self,
        _: &'static str,
        i: u32,
        _: &'static str,
        _: usize,
    ) -> Sonuc<Self> {
        self.cikti.extend_from_slice(&i.to_le_bytes());
        Ok(self)
    }
    fn serialize_map(self, n: Option<usize>) -> Sonuc<Self> {
        let Some(n) = n else {
            return hata("ikili biçim uzunluğu bilinmeyen sözlüğü kodlayamaz");
        };
        self.uzunluk(n);
        Ok(self)
    }
    fn serialize_struct(self, _: &'static str, _: usize) -> Sonuc<Self> {
        Ok(self)
    }
    fn serialize_struct_variant(
        self,
        _: &'static str,
        i: u32,
        _: &'static str,
        _: usize,
    ) -> Sonuc<Self> {
        self.cikti.extend_from_slice(&i.to_le_bytes());
        Ok(self)
    }
    fn is_human_readable(&self) -> bool {
        false
    }
}

macro_rules! bilesik_yaz {
    ($($tr:ident :: $f:ident),*) => {$(
        impl ser::$tr for &mut Yazici<'_> {
            type Ok = ();
            type Error = IkiliHata;
            fn $f<T: Serialize + ?Sized>(&mut self, v: &T) -> Sonuc<()> {
                v.serialize(&mut **self)
            }
            fn end(self) -> Sonuc<()> {
                Ok(())
            }
        }
    )*};
}

bilesik_yaz!(
    SerializeSeq::serialize_element,
    SerializeTuple::serialize_element,
    SerializeTupleStruct::serialize_field,
    SerializeTupleVariant::serialize_field
);

impl ser::SerializeMap for &mut Yazici<'_> {
    type Ok = ();
    type Error = IkiliHata;
    fn serialize_key<T: Serialize + ?Sized>(&mut self, k: &T) -> Sonuc<()> {
        k.serialize(&mut **self)
    }
    fn serialize_value<T: Serialize + ?Sized>(&mut self, v: &T) -> Sonuc<()> {
        v.serialize(&mut **self)
    }
    fn end(self) -> Sonuc<()> {
        Ok(())
    }
}

impl ser::SerializeStruct for &mut Yazici<'_> {
    type Ok = ();
    type Error = IkiliHata;
    fn serialize_field<T: Serialize + ?Sized>(&mut self, _: &'static str, v: &T) -> Sonuc<()> {
        v.serialize(&mut **self)
    }
    fn end(self) -> Sonuc<()> {
        Ok(())
    }
}

impl ser::SerializeStructVariant for &mut Yazici<'_> {
    type Ok = ();
    type Error = IkiliHata;
    fn serialize_field<T: Serialize + ?Sized>(&mut self, _: &'static str, v: &T) -> Sonuc<()> {
        v.serialize(&mut **self)
    }
    fn end(self) -> Sonuc<()> {
        Ok(())
    }
}

// ---------------------------------------------------------------- okuyucu

struct Okuyucu<'de> {
    girdi: &'de [u8],
}

impl<'de> Okuyucu<'de> {
    fn al(&mut self, n: usize) -> Sonuc<&'de [u8]> {
        if self.girdi.len() < n {
            return hata(format!(
                "ikili veri beklenenden kısa ({} bayt gerekti, {} kaldı)",
                n,
                self.girdi.len()
            ));
        }
        let (bas, kalan) = self.girdi.split_at(n);
        self.girdi = kalan;
        Ok(bas)
    }

    fn dizi<const N: usize>(&mut self) -> Sonuc<[u8; N]> {
        let mut a = [0u8; N];
        a.copy_from_slice(self.al(N)?);
        Ok(a)
    }

    fn uzunluk(&mut self) -> Sonuc<usize> {
        let n = u64::from_le_bytes(self.dizi()?);
        let n = usize::try_from(n).map_err(|_| IkiliHata(format!("uzunluk çok büyük: {n}")))?;
        // Bozuk bir uzunluk dev bir ayırmaya yol açmasın: her öğe en az bir
        // bayt kaplamasa da (ör. birim tip) kalan veriden fazlası makul değil.
        if n > self.girdi.len().saturating_mul(8).max(1 << 16) {
            return hata(format!(
                "ikili veride geçersiz uzunluk {n} (kalan {} bayt)",
                self.girdi.len()
            ));
        }
        Ok(n)
    }

    fn metin(&mut self) -> Sonuc<&'de str> {
        let n = self.uzunluk()?;
        std::str::from_utf8(self.al(n)?).map_err(|e| IkiliHata(format!("geçersiz UTF-8: {e}")))
    }
}

macro_rules! sabit_oku {
    ($($ad:ident: $t:ty => $ziyaret:ident),*) => {$(
        fn $ad<V: Visitor<'de>>(self, v: V) -> Sonuc<V::Value> {
            v.$ziyaret(<$t>::from_le_bytes(self.dizi()?))
        }
    )*};
}

impl<'de> de::Deserializer<'de> for &mut Okuyucu<'de> {
    type Error = IkiliHata;

    fn deserialize_any<V: Visitor<'de>>(self, _: V) -> Sonuc<V::Value> {
        hata("ikili biçim kendini tanımlamaz; beklenen tip bilinmeli")
    }

    sabit_oku!(
        deserialize_i8: i8 => visit_i8, deserialize_i16: i16 => visit_i16,
        deserialize_i32: i32 => visit_i32, deserialize_i64: i64 => visit_i64,
        deserialize_i128: i128 => visit_i128, deserialize_u8: u8 => visit_u8,
        deserialize_u16: u16 => visit_u16, deserialize_u32: u32 => visit_u32,
        deserialize_u64: u64 => visit_u64, deserialize_u128: u128 => visit_u128,
        deserialize_f32: f32 => visit_f32, deserialize_f64: f64 => visit_f64
    );

    fn deserialize_bool<V: Visitor<'de>>(self, v: V) -> Sonuc<V::Value> {
        match self.dizi::<1>()?[0] {
            0 => v.visit_bool(false),
            1 => v.visit_bool(true),
            b => hata(format!("geçersiz mantıksal değer baytı: {b}")),
        }
    }

    fn deserialize_char<V: Visitor<'de>>(self, v: V) -> Sonuc<V::Value> {
        let ilk = *self
            .girdi
            .first()
            .ok_or_else(|| IkiliHata("karakter eksik".into()))?;
        let n = match ilk {
            0x00..=0x7F => 1,
            0xC0..=0xDF => 2,
            0xE0..=0xEF => 3,
            0xF0..=0xF7 => 4,
            _ => return hata("geçersiz karakter kodlaması"),
        };
        let s = std::str::from_utf8(self.al(n)?)
            .map_err(|_| IkiliHata("geçersiz karakter kodlaması".into()))?;
        v.visit_char(s.chars().next().unwrap_or_default())
    }

    fn deserialize_str<V: Visitor<'de>>(self, v: V) -> Sonuc<V::Value> {
        v.visit_borrowed_str(self.metin()?)
    }
    fn deserialize_string<V: Visitor<'de>>(self, v: V) -> Sonuc<V::Value> {
        self.deserialize_str(v)
    }
    fn deserialize_bytes<V: Visitor<'de>>(self, v: V) -> Sonuc<V::Value> {
        let n = self.uzunluk()?;
        v.visit_borrowed_bytes(self.al(n)?)
    }
    fn deserialize_byte_buf<V: Visitor<'de>>(self, v: V) -> Sonuc<V::Value> {
        self.deserialize_bytes(v)
    }
    fn deserialize_option<V: Visitor<'de>>(self, v: V) -> Sonuc<V::Value> {
        match self.dizi::<1>()?[0] {
            0 => v.visit_none(),
            1 => v.visit_some(self),
            b => hata(format!("geçersiz Option etiketi: {b}")),
        }
    }
    fn deserialize_unit<V: Visitor<'de>>(self, v: V) -> Sonuc<V::Value> {
        v.visit_unit()
    }
    fn deserialize_unit_struct<V: Visitor<'de>>(self, _: &'static str, v: V) -> Sonuc<V::Value> {
        v.visit_unit()
    }
    fn deserialize_newtype_struct<V: Visitor<'de>>(self, _: &'static str, v: V) -> Sonuc<V::Value> {
        v.visit_newtype_struct(self)
    }
    fn deserialize_seq<V: Visitor<'de>>(self, v: V) -> Sonuc<V::Value> {
        let n = self.uzunluk()?;
        v.visit_seq(Sayili { o: self, kalan: n })
    }
    fn deserialize_tuple<V: Visitor<'de>>(self, n: usize, v: V) -> Sonuc<V::Value> {
        v.visit_seq(Sayili { o: self, kalan: n })
    }
    fn deserialize_tuple_struct<V: Visitor<'de>>(
        self,
        _: &'static str,
        n: usize,
        v: V,
    ) -> Sonuc<V::Value> {
        self.deserialize_tuple(n, v)
    }
    fn deserialize_map<V: Visitor<'de>>(self, v: V) -> Sonuc<V::Value> {
        let n = self.uzunluk()?;
        v.visit_map(Sayili { o: self, kalan: n })
    }
    fn deserialize_struct<V: Visitor<'de>>(
        self,
        _: &'static str,
        alanlar: &'static [&'static str],
        v: V,
    ) -> Sonuc<V::Value> {
        self.deserialize_tuple(alanlar.len(), v)
    }
    fn deserialize_enum<V: Visitor<'de>>(
        self,
        _: &'static str,
        _: &'static [&'static str],
        v: V,
    ) -> Sonuc<V::Value> {
        v.visit_enum(self)
    }
    fn deserialize_identifier<V: Visitor<'de>>(self, _: V) -> Sonuc<V::Value> {
        hata("ikili biçimde alan adı yoktur")
    }
    fn deserialize_ignored_any<V: Visitor<'de>>(self, _: V) -> Sonuc<V::Value> {
        hata("ikili biçimde bilinmeyen alan atlanamaz")
    }
    fn is_human_readable(&self) -> bool {
        false
    }
}

struct Sayili<'a, 'de> {
    o: &'a mut Okuyucu<'de>,
    kalan: usize,
}

impl<'de> de::SeqAccess<'de> for Sayili<'_, 'de> {
    type Error = IkiliHata;
    fn next_element_seed<T: DeserializeSeed<'de>>(&mut self, s: T) -> Sonuc<Option<T::Value>> {
        if self.kalan == 0 {
            return Ok(None);
        }
        self.kalan -= 1;
        s.deserialize(&mut *self.o).map(Some)
    }
    fn size_hint(&self) -> Option<usize> {
        // Bozuk veride büyük ön ayırma yapılmasın.
        Some(self.kalan.min(4096))
    }
}

impl<'de> de::MapAccess<'de> for Sayili<'_, 'de> {
    type Error = IkiliHata;
    fn next_key_seed<K: DeserializeSeed<'de>>(&mut self, s: K) -> Sonuc<Option<K::Value>> {
        if self.kalan == 0 {
            return Ok(None);
        }
        self.kalan -= 1;
        s.deserialize(&mut *self.o).map(Some)
    }
    fn next_value_seed<V: DeserializeSeed<'de>>(&mut self, s: V) -> Sonuc<V::Value> {
        s.deserialize(&mut *self.o)
    }
    fn size_hint(&self) -> Option<usize> {
        Some(self.kalan.min(4096))
    }
}

impl<'de> de::EnumAccess<'de> for &mut Okuyucu<'de> {
    type Error = IkiliHata;
    type Variant = Self;
    fn variant_seed<V: DeserializeSeed<'de>>(self, s: V) -> Sonuc<(V::Value, Self)> {
        let i = u32::from_le_bytes(self.dizi()?);
        let deger = s.deserialize(i.into_deserializer())?;
        Ok((deger, self))
    }
}

impl<'de> de::VariantAccess<'de> for &mut Okuyucu<'de> {
    type Error = IkiliHata;
    fn unit_variant(self) -> Sonuc<()> {
        Ok(())
    }
    fn newtype_variant_seed<T: DeserializeSeed<'de>>(self, s: T) -> Sonuc<T::Value> {
        s.deserialize(self)
    }
    fn tuple_variant<V: Visitor<'de>>(self, n: usize, v: V) -> Sonuc<V::Value> {
        de::Deserializer::deserialize_tuple(self, n, v)
    }
    fn struct_variant<V: Visitor<'de>>(
        self,
        alanlar: &'static [&'static str],
        v: V,
    ) -> Sonuc<V::Value> {
        de::Deserializer::deserialize_tuple(self, alanlar.len(), v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::{Deserialize, Serialize};
    use std::collections::BTreeMap;

    #[derive(Debug, PartialEq, Serialize, Deserialize)]
    enum Tur {
        Bos,
        Sayi(i32),
        Cift(u8, f32),
        Yapi { a: String, b: Option<bool> },
    }

    #[derive(Debug, PartialEq, Serialize, Deserialize)]
    struct Ornek {
        ad: String,
        agirlik: Vec<f64>,
        turler: Vec<Tur>,
        harita: BTreeMap<String, f64>,
        ikili: (u16, i64, char),
        bos: Option<u128>,
    }

    fn ornek() -> Ornek {
        Ornek {
            ad: "çağrı ğüşıöç".into(),
            agirlik: vec![1.5, -0.25, f64::MAX],
            turler: vec![
                Tur::Bos,
                Tur::Sayi(-7),
                Tur::Cift(3, 0.5),
                Tur::Yapi {
                    a: "x".into(),
                    b: Some(true),
                },
            ],
            harita: [("a".to_string(), 1.0), ("ş".to_string(), 2.0)].into(),
            ikili: (65535, i64::MIN, 'ğ'),
            bos: None,
        }
    }

    #[test]
    fn gidis_donus() {
        let b = kodla(&ornek()).unwrap();
        assert!(imzali_mi(&b));
        let govde = govdeyi_ayir(&b).unwrap().unwrap();
        assert_eq!(govde_coz::<Ornek>(govde).unwrap(), ornek());
    }

    #[test]
    fn duzen_bincode1_ile_ayni() {
        // bincode 1.x varsayılan düzeninin elle yazılmış beklentisi.
        let mut g = Vec::new();
        govde_kodla(&("ab", Some(7u32), Tur::Sayi(-1), vec![true]), &mut g).unwrap();
        let mut beklenen = Vec::new();
        beklenen.extend_from_slice(&2u64.to_le_bytes());
        beklenen.extend_from_slice(b"ab");
        beklenen.push(1);
        beklenen.extend_from_slice(&7u32.to_le_bytes());
        beklenen.extend_from_slice(&1u32.to_le_bytes());
        beklenen.extend_from_slice(&(-1i32).to_le_bytes());
        beklenen.extend_from_slice(&1u64.to_le_bytes());
        beklenen.push(1);
        assert_eq!(g, beklenen);
    }

    #[test]
    fn bozuk_veri_hata_verir() {
        let b = kodla(&ornek()).unwrap();
        let govde = govdeyi_ayir(&b).unwrap().unwrap();
        for n in [0, 1, 7, 8, govde.len() / 2, govde.len() - 1] {
            assert!(govde_coz::<Ornek>(&govde[..n]).is_err(), "kesik {n}");
        }
        let mut fazla = govde.to_vec();
        fazla.push(0);
        assert!(govde_coz::<Ornek>(&fazla).is_err());
        // Dev uzunluk ayırmaya yol açmaz, hata verir.
        let mut dev = u64::MAX.to_le_bytes().to_vec();
        dev.push(0);
        assert!(govde_coz::<Vec<u8>>(&dev).is_err());
    }

    #[test]
    fn gelecek_surum_acik_hata() {
        let mut b = IMZA.to_vec();
        b.extend_from_slice(&99u32.to_le_bytes());
        let e = govdeyi_ayir(&b).unwrap_err();
        assert!(e.0.contains("99"), "{e}");
        assert!(govdeyi_ayir(&IMZA[..]).is_err());
        assert_eq!(govdeyi_ayir(b"eski").unwrap(), None);
    }
}
