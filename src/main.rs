//! バッファを活用した地磁気センサのオンライン較正アルゴリズム

use std::fs::{self, File};
use std::io::{Write, BufWriter};
use nalgebra::{SVector, SMatrix};
use nalgebra as na;

type Vector3<T>      = SVector<T, 3>;
type Vector10<T>     = SVector<T, 10>;
type Matrix3x3<T>    = SMatrix<T, 3, 3>;

mod buffer;
mod calibrator;
mod confidence;

use buffer::{CoverageBuffer, BUFFER_SIZE};

const DATA_SET_1: &str = "./magnetic_data/data-set_1.csv";
const DATA_SET_2: &str = "./magnetic_data/data-set_2.csv";
/// 実験データは DATA_SET_1 と DATA_SET_2 から選ぶ。
const DATA_PATH: &str = DATA_SET_2;

/// 事前評価の閾値
const PRE_THRESHOLD: f32 = 0.2;
/// 事後評価の閾値
const POST_THRESHOLD: f32 = 0.6;

/// result_*.csv のヘッダ
const RESULT_HEADER: &str = concat!(
    "TimeStep,b_x,b_y,b_z,D11,D22,D33,D12,D13,D23,calib_x,calib_y,calib_z,",
    "pre_score,post_score,accepted,pre_threshold,post_threshold,age_min,age_mean,age_max,buffer_count\n",
);

fn main() {
    let mag_samples = load_csv(DATA_PATH);
    // 記事のスナップショットと同じステップでバッファを出力する。
    let snapshot_steps: &[usize] = match DATA_PATH {
        DATA_SET_1 => &[500, 800, 2000, 4000],
        DATA_SET_2 => &[1000, 3600, 6000, 9000],
        _ => &[],
    };

    let mut buf = CoverageBuffer::new();
    // 採用中の較正パラメータ（オフセット、補正行列）
    let mut offset = Vector3::zeros();
    let mut correction = Matrix3x3::identity();
    // バッファが変わらない間は、グラフ用のスコアも前回のままにする。
    let mut pre_score = 0.0;
    let mut post_score = 0.0;

    // result フォルダを一度削除して作り直す（前回のCSVが残らないようにする）
    let _ = fs::remove_dir_all("./result");
    fs::create_dir("./result").unwrap();

    // 比較描画用に元の CSV をコピーする。
    fs::copy(DATA_PATH, "./result/result_raw.csv").unwrap();

    // data_plot.py が読み込む CSV ファイルを開く
    let mut result = BufWriter::new(File::create("./result/result_full.csv").unwrap());
    result.write_all(RESULT_HEADER.as_bytes()).unwrap();

    // バッファ内エントリのage（全点・ロング形式）
    let mut age_entries = BufWriter::new(File::create("./result/result_age_entries.csv").unwrap());
    age_entries.write_all(b"TimeStep,age\n").unwrap();

    for k in 0..mag_samples.len() {
        let raw = mag_samples[k];

        // バッファ更新
        let buffer_updated = buf.update(raw);

        // バッファの中身（点とage）を集め、エントリのageを全点書き出す（グラフ描画用）
        let mut buf_points = [Vector3::zeros(); BUFFER_SIZE];
        let mut age_min = u16::MAX;
        let mut age_max = 0;
        let mut age_sum = 0.0;
        let mut n = 0;
        for entry in buf.entries() {
            buf_points[n] = entry.point;
            age_min = age_min.min(entry.age);
            age_max = age_max.max(entry.age);
            age_sum += entry.age as f32;
            n += 1;
            writeln!(age_entries, "{},{}", k, entry.age).unwrap();
        }
        let points = &buf_points[..n];

        let mut accepted = false;  // 較正パラメータを更新したらtrue
        if buffer_updated {
            // 事前評価
            pre_score = confidence::pre_score(points);
            post_score = 0.0;
            if pre_score >= PRE_THRESHOLD && let Some((h, w)) = calibrator::fit(points) {
                // 事後評価
                post_score = confidence::post_score(points, h);
                if post_score >= POST_THRESHOLD {
                    (offset, correction) = (h, w);  // 事後評価を通ったので較正パラメータを更新
                    accepted = true;
                }
            }
        }

        // 較正
        let calibrated = calibrator::calibrate(raw, offset, correction);

        // -------------- グラフ作成用の処理 ------------- //
        let age_mean = age_sum / n as f32;

        // 毎ステップ result_*.csv に書き出す
        writeln!(
            result,
            "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
            k,
            offset[0], offset[1], offset[2],
            correction[(0,0)], correction[(1,1)], correction[(2,2)],
            correction[(0,1)], correction[(0,2)], correction[(1,2)],
            calibrated[0], calibrated[1], calibrated[2],
            pre_score, post_score, u8::from(accepted),
            PRE_THRESHOLD, POST_THRESHOLD,
            age_min, age_mean, age_max,
            n,
        )
        .unwrap();

        // スナップショット出力
        if snapshot_steps.contains(&k) {
            println!("--- k {} ---", k);
            println!("  buffer: {}/{} points", n, BUFFER_SIZE);

            // バッファ内の点を出力
            write_buffer_snapshot(k, points, &offset);

            println!("  offset: [{:.4}, {:.4}, {:.4}]", offset[0], offset[1], offset[2]);
            println!("  correction diag: [{:.4}, {:.4}, {:.4}]",
                correction[(0,0)], correction[(1,1)], correction[(2,2)]);
            println!("  pre_score: {:.4}, post_score: {:.4}", pre_score, post_score);
        }
        // ---------- グラフ作成用の処理ここまで ---------- //
    }
}

/// 指定ステップにおけるバッファ内の点とその時のオフセットをCSVに書き出す。
fn write_buffer_snapshot(k: usize, points: &[Vector3<f32>], offset: &Vector3<f32>) {
    let path = format!("./result/result_buffer_step{}.csv", k);
    let mut f = BufWriter::new(File::create(&path).unwrap());
    f.write_all(b"x,y,z,cx,cy,cz\n").unwrap();
    for p in points {
        writeln!(f, "{},{},{},{},{},{}", p[0], p[1], p[2], offset[0], offset[1], offset[2]).unwrap();
    }
}

/// 実験データを読み込んで，各サンプル時刻における計測値をまとめたベクトルとして返す．
fn load_csv(path: &str) -> Vec<Vector3<f32>> {
    let txt = fs::read_to_string(path).unwrap();

    let mut samples = Vec::<Vector3<f32>>::new();
    for line in txt.lines().skip(1) {  // ヘッダを読み飛ばす
        let mut tmp = Vector3::<f32>::zeros();
        for (i, row) in line.split(',').enumerate() {
            tmp[i] = row.parse().unwrap();
        }
        samples.push(tmp);
    }

    samples
}
