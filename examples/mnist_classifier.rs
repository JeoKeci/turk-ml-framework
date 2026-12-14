//! MNIST sınıflandırıcı örneği — güncel Sequential API + colored/indicatif.
//!
//! Çalıştırma:
//!   cargo run --example mnist_classifier
//!
//! Not: İlk çalıştırmada MNIST indirilir (mnist crate).

use colored::Colorize;
use env_logger::Builder;
use indicatif::{ProgressBar, ProgressStyle};
use log::{info, LevelFilter};
use mnist::{Mnist, MnistBuilder};
use ndarray::Array2;
use std::time::Instant;
use turk::aktivasyon::Activation;
use turk::initializers::Zeros;
use turk::{
    Accuracy, Adam, CrossEntropy, Dense, Dropout, Float, GlorotUniform, HeNormal, Metric,
    Precision, Recall, Result, Sequential, F1,
};

fn main() -> Result<()> {
    Builder::new().filter_level(LevelFilter::Info).init();

    info!("MNIST sınıflandırıcı başlıyor…");
    let mnist = load_mnist_data()?;
    let (x_train, y_train, x_test, y_test) = prepare_mnist_data(&mnist)?;

    let mut model = create_model(x_train.ncols())?;
    info!("Model:\n{}", model.summary());

    let epochs = 3usize;
    let batch_size = 128usize;
    let pb = ProgressBar::new(epochs as u64);
    pb.set_style(
        ProgressStyle::default_bar()
            .template("{spinner:.green} [{elapsed_precise}] {bar:40.cyan/blue} {pos}/{len} epoch")
            .unwrap()
            .progress_chars("##-"),
    );
    let pb_cb = pb.clone();

    let t0 = Instant::now();
    let history = model.fit_with_checkpoint(
        &x_train.view(),
        &y_train.view(),
        epochs,
        batch_size,
        Some((&x_test.view(), &y_test.view())),
        None,
        None,
        Some(Box::new(move |epoch, total, loss, val| {
            pb_cb.set_position(epoch as u64);
            if let Some(v) = val {
                info!("epoch {epoch}/{total} loss={loss:.4} val={v:.4}");
            } else {
                info!("epoch {epoch}/{total} loss={loss:.4}");
            }
        })),
    )?;
    pb.finish_and_clear();
    info!(
        "Eğitim bitti ({:.1?}), epoch={}",
        t0.elapsed(),
        history.epochs_run()
    );

    let test_loss = model.evaluate(&x_test.view(), &y_test.view())?;
    let preds = model.predict(&x_test.view())?;

    let acc = Accuracy::new().compute(&y_test.view(), &preds.view());
    let prec = Precision::new().compute(&y_test.view(), &preds.view());
    let rec = Recall::new().compute(&y_test.view(), &preds.view());
    let f1 = F1::new().compute(&y_test.view(), &preds.view());

    println!("{}", "  MNIST SONUÇLARI  ".bold().bright_white().on_blue());
    println!(
        "{} {}",
        "Test kaybı:".yellow(),
        format!("{test_loss:.4}").cyan()
    );
    println!(
        "{} {}",
        "Doğruluk:".yellow(),
        format!("{:.2}%", acc * 100.0).green()
    );
    println!(
        "{} {}",
        "Kesinlik:".yellow(),
        format!("{:.2}%", prec * 100.0).green()
    );
    println!(
        "{} {}",
        "Duyarlılık:".yellow(),
        format!("{:.2}%", rec * 100.0).green()
    );
    println!(
        "{} {}",
        "F1:".yellow(),
        format!("{:.2}%", f1 * 100.0).green()
    );

    Ok(())
}

fn load_mnist_data() -> Result<Mnist> {
    Ok(MnistBuilder::new()
        .label_format_digit()
        .training_set_length(10_000)
        .validation_set_length(0)
        .test_set_length(2_000)
        .finalize())
}

type MnistSplit = (Array2<Float>, Array2<Float>, Array2<Float>, Array2<Float>);

fn prepare_mnist_data(mnist: &Mnist) -> Result<MnistSplit> {
    let n_train = mnist.trn_img.len() / 784;
    let n_test = mnist.tst_img.len() / 784;

    let mut x_train = Array2::<Float>::zeros((n_train, 784));
    let mut y_train = Array2::<Float>::zeros((n_train, 10));
    for i in 0..n_train {
        for p in 0..784 {
            x_train[[i, p]] = mnist.trn_img[i * 784 + p] as Float / 255.0;
        }
        let label = mnist.trn_lbl[i] as usize;
        if label < 10 {
            y_train[[i, label]] = 1.0;
        }
    }

    let mut x_test = Array2::<Float>::zeros((n_test, 784));
    let mut y_test = Array2::<Float>::zeros((n_test, 10));
    for i in 0..n_test {
        for p in 0..784 {
            x_test[[i, p]] = mnist.tst_img[i * 784 + p] as Float / 255.0;
        }
        let label = mnist.tst_lbl[i] as usize;
        if label < 10 {
            y_test[[i, label]] = 1.0;
        }
    }

    Ok((x_train, y_train, x_test, y_test))
}

fn create_model(input: usize) -> Result<Sequential> {
    let dense = |i, o, act, he: bool| {
        Dense::new(
            i,
            o,
            act,
            if he {
                Box::new(HeNormal::new())
            } else {
                Box::new(GlorotUniform::new())
            },
            Box::new(Zeros::new()),
            true,
        )
        .unwrap()
    };

    let mut model = Sequential::new();
    model
        .add(dense(input, 128, Activation::Relu, true))
        .add(Dropout::new(0.2))
        .add(dense(128, 64, Activation::Relu, true))
        .add(dense(64, 10, Activation::Softmax, false));
    model.compile_with_loss(
        Box::new(Adam::new(0.001, 0.9, 0.999, 1e-8)),
        Box::new(CrossEntropy::new(false)),
    );
    Ok(model)
}
