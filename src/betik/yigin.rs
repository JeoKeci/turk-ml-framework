//! Çağrı yığını koruması.
//!
//! Ayrıştırıcı ve yorumlayıcı özyinelemelidir: çok derin bir betik iş
//! parçacığının yığınını doldurursa işletim sistemi süreci hata mesajı
//! göstermeden kapatır. Burada iki önlem var:
//!
//! - [`doldu_mu`]: yığının sonuna yaklaşıldıysa `true`; çağıran, çökmek yerine
//!   Türkçe bir hata döndürür.
//! - [`genis_yiginda`]: işi büyük yığınlı bir iş parçacığında çalıştırır.
//!   Windows'ta ana iş parçacığının yığını yalnızca 1 MB'tır.

/// Geniş yığının boyu. Bellek yalnızca kullanıldıkça ayrılır.
#[cfg(all(not(target_arch = "wasm32"), target_pointer_width = "64"))]
const GENIS_YIGIN: usize = 256 << 20;
#[cfg(all(not(target_arch = "wasm32"), not(target_pointer_width = "64")))]
const GENIS_YIGIN: usize = 32 << 20;

/// Yığının sonunda boş bırakılan pay: iki denetim arasındaki çağrılar ve hata
/// mesajının kurulması buna sığmalı.
#[cfg(not(target_arch = "wasm32"))]
const PAY: usize = 256 << 10;

/// `is`i büyük yığınlı bir iş parçacığında çalıştırır ve sonucunu bekler.
/// İş parçacığı açılamazsa iş, çağıran iş parçacığında çalışır.
#[cfg(not(target_arch = "wasm32"))]
pub fn genis_yiginda<T: Send>(is: impl FnOnce() -> T + Send) -> T {
    // İş parçacığı açılamazsa `is` geri alınabilsin diye paylaşılan yuvada durur
    let yuva = std::sync::Mutex::new(Some(is));
    let al = || yuva.lock().ok().and_then(|mut y| y.take());
    let sonuc = std::thread::scope(|k| {
        std::thread::Builder::new()
            .name("turk-betik".into())
            .stack_size(GENIS_YIGIN)
            .spawn_scoped(k, || al().map(|is| is()))
            .ok()
            .map(|i| i.join())
    });
    match sonuc {
        Some(Ok(Some(deger))) => deger,
        Some(Err(panik)) => std::panic::resume_unwind(panik),
        Some(Ok(None)) | None => al().expect("iş henüz çalışmadı")(),
    }
}

/// Bu iş parçacığının yığını dolmak üzere mi?
#[cfg(not(target_arch = "wasm32"))]
pub(super) fn doldu_mu() -> bool {
    thread_local! {
        static ALT_SINIR: usize = alt_sinir().map_or(0, |a| a.saturating_add(PAY));
    }
    let isaret = 0u8;
    let burasi = std::hint::black_box(&isaret) as *const u8 as usize;
    ALT_SINIR.with(|s| burasi < *s)
}

/// WASM'da yığının boyu öğrenilemez; ayrıştırıcının ve yorumlayıcının sabit
/// sınırları korur.
#[cfg(target_arch = "wasm32")]
pub(super) fn doldu_mu() -> bool {
    false
}

/// Yığının inebileceği en düşük adres (bilinmiyorsa `None`).
#[cfg(any(target_os = "linux", target_os = "android"))]
fn alt_sinir() -> Option<usize> {
    let mut nitelik = std::mem::MaybeUninit::<libc::pthread_attr_t>::uninit();
    let mut adres = std::ptr::null_mut();
    let mut boy = 0usize;
    // SAFETY: nitelik, pthread_getattr_np başarılı olunca doludur ve bir kez yok edilir.
    unsafe {
        if libc::pthread_getattr_np(libc::pthread_self(), nitelik.as_mut_ptr()) != 0 {
            return None;
        }
        let kod = libc::pthread_attr_getstack(nitelik.as_ptr(), &mut adres, &mut boy);
        libc::pthread_attr_destroy(nitelik.as_mut_ptr());
        (kod == 0).then_some(adres as usize)
    }
}

#[cfg(target_vendor = "apple")]
fn alt_sinir() -> Option<usize> {
    // SAFETY: çağıran iş parçacığının kendi yığın bilgisi okunur.
    unsafe {
        let ben = libc::pthread_self();
        let ust = libc::pthread_get_stackaddr_np(ben) as usize;
        ust.checked_sub(libc::pthread_get_stacksize_np(ben))
    }
}

#[cfg(windows)]
fn alt_sinir() -> Option<usize> {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentThreadStackLimits(alt: *mut usize, ust: *mut usize);
    }
    let (mut alt, mut ust) = (0usize, 0usize);
    // SAFETY: iki işaretçi de geçerli; işlev Windows 8'den beri vardır ve hata vermez.
    unsafe { GetCurrentThreadStackLimits(&mut alt, &mut ust) };
    (alt != 0).then_some(alt)
}

#[cfg(not(any(
    target_arch = "wasm32",
    target_os = "linux",
    target_os = "android",
    target_vendor = "apple",
    windows
)))]
fn alt_sinir() -> Option<usize> {
    None
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    #[test]
    fn yigin_siniri_biliniyor() {
        let burasi = 0u8;
        let adres = &burasi as *const u8 as usize;
        let alt = alt_sinir().expect("bu platformda sınır bilinmeli");
        assert!(alt < adres);
        assert!(!doldu_mu());
    }

    #[test]
    fn genis_yiginda_sonucu_dondurur() {
        let mut sayac = 1;
        let r = genis_yiginda(|| {
            sayac += 1;
            sayac * 2
        });
        assert_eq!((r, sayac), (4, 2));
    }

    #[test]
    fn genis_yiginda_panigi_iletir() {
        let r = std::panic::catch_unwind(|| genis_yiginda(|| panic!("deneme")));
        assert!(r.is_err());
    }
}
