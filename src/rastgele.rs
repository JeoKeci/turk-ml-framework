//! Paylaşılan rastgele sayı kaynağı.
//!
//! Varsayılan olarak her iş parçacığı işletim sisteminden tohumlanan bir
//! üreteç kullanır. [`tohum_ayarla`] çağrıldığında tüm iş parçacıkları aynı
//! tohumdan yeniden başlar; böylece ağırlık başlatma, karıştırma ve dropout
//! aynı sırayla çalıştırıldığında aynı sonuçları verir.

use rand::rngs::StdRng;
use rand::SeedableRng;
use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

/// Her `tohum_ayarla` çağrısında artar; iş parçacıkları üreteçlerini yeniler.
static NESIL: AtomicU64 = AtomicU64::new(0);
static TOHUM: Mutex<Option<u64>> = Mutex::new(None);

thread_local! {
    static URETEC: RefCell<(u64, StdRng)> = RefCell::new((0, StdRng::from_entropy()));
}

/// Tüm rastgele işlemler için tohumu ayarlar (`None`: tekrar rastgele).
pub fn tohum_ayarla(tohum: Option<u64>) {
    *TOHUM.lock().unwrap_or_else(|e| e.into_inner()) = tohum;
    NESIL.fetch_add(1, Ordering::SeqCst);
}

/// Ayarlanmış tohumu döndürür.
pub fn tohum() -> Option<u64> {
    *TOHUM.lock().unwrap_or_else(|e| e.into_inner())
}

/// Paylaşılan üreteci kullanarak bir işlem çalıştırır.
pub fn ile<T>(f: impl FnOnce(&mut StdRng) -> T) -> T {
    URETEC.with(|h| {
        let mut h = h.borrow_mut();
        let nesil = NESIL.load(Ordering::SeqCst);
        if h.0 != nesil {
            h.1 = match tohum() {
                Some(t) => StdRng::seed_from_u64(t),
                None => StdRng::from_entropy(),
            };
            h.0 = nesil;
        }
        f(&mut h.1)
    })
}

/// Paylaşılan üreteçten türetilmiş bağımsız bir üreteç döndürür.
/// Tohum ayarlıysa türetilen dizi de belirlenimlidir.
pub fn uretec() -> StdRng {
    ile(|r| StdRng::from_rng(r).expect("rastgele üreteç türetilemedi"))
}

/// Global tohumu değiştiren testler aynı anda çalışmasın diye.
#[cfg(test)]
pub(crate) static TEST_KILIDI: Mutex<()> = Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;
    use rand::Rng;

    #[test]
    fn ayni_tohum_ayni_dizi() {
        let _kilit = TEST_KILIDI.lock().unwrap_or_else(|e| e.into_inner());
        tohum_ayarla(Some(7));
        let a: Vec<u32> = ile(|r| (0..5).map(|_| r.gen()).collect());
        tohum_ayarla(Some(7));
        let b: Vec<u32> = ile(|r| (0..5).map(|_| r.gen()).collect());
        tohum_ayarla(None);
        assert_eq!(a, b);
    }
}
