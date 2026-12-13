//! Yerel duvar-saati ölçümleri (Criterion yerine / CI dışı smoke).
//!
//!   cargo run --release --example local_bench

use ndarray::Array2;
use std::time::Instant;
use turk::aktivasyon::Activation;
use turk::initializers::{GlorotUniform, Zeros};
use turk::layer::{Dense, Layer};
use turk::optimizer::{Adam, Optimizer, SGD};
use turk::{Sequential, Float};

fn dense(i: usize, o: usize, act: Activation) -> Dense {
    Dense::new(
        i,
        o,
        act,
        Box::new(GlorotUniform::new()),
        Box::new(Zeros::new()),
        true,
    )
    .unwrap()
}

fn main() {
    let input = Array2::from_elem((64, 256), 0.05 as Float);
    let mut layer = dense(256, 128, Activation::Relu);
    let t0 = Instant::now();
    for _ in 0..200 {
        let _ = layer.forward(&input.view()).unwrap();
    }
    let dense_ms = t0.elapsed().as_secs_f64() * 1000.0 / 200.0;

    let mut w = Array2::from_elem((128, 64), 0.01 as Float);
    let mut b = Array2::from_elem((1, 64), 0.0 as Float);
    let gw = w.clone();
    let gb = b.clone();
    let sgd = SGD::new(0.01, Some(0.9), false);
    let t1 = Instant::now();
    for _ in 0..500 {
        sgd.update(&mut w, &mut b, &gw.view(), &gb.view()).unwrap();
    }
    let sgd_us = t1.elapsed().as_secs_f64() * 1e6 / 500.0;

    let adam = Adam::new(0.001, 0.9, 0.999, 1e-8);
    let mut w2 = w.clone();
    let mut b2 = b.clone();
    let t2 = Instant::now();
    for _ in 0..500 {
        adam.update(&mut w2, &mut b2, &gw.view(), &gb.view()).unwrap();
    }
    let adam_us = t2.elapsed().as_secs_f64() * 1e6 / 500.0;

    let x = Array2::from_shape_vec(
        (4, 2),
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0],
    )
    .unwrap()
    .mapv(|v| v as Float);
    let y = Array2::from_shape_vec((4, 1), vec![0.0, 1.0, 1.0, 0.0])
        .unwrap()
        .mapv(|v| v as Float);
    let mut model = Sequential::new();
    model
        .add(dense(2, 8, Activation::Relu))
        .add(dense(8, 1, Activation::Sigmoid))
        .compile(SGD::new(0.1, None, false));
    let t3 = Instant::now();
    let _ = model.fit(&x.view(), &y.view(), 200, 4, None).unwrap();
    let xor_ms = t3.elapsed().as_secs_f64() * 1000.0;

    println!("local_bench (release, bu makine)");
    println!("dense_forward_64x256   {dense_ms:.3} ms/iter");
    println!("sgd_update_128x64      {sgd_us:.1} µs/iter");
    println!("adam_update_128x64     {adam_us:.1} µs/iter");
    println!("xor_mlp_200epoch       {xor_ms:.1} ms");
}
