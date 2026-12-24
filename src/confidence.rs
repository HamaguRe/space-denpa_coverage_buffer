//! 較正計算の前後二段階で評価する。
//!
//! 事前評価：バッファが満杯のときに点群の等方性を評価する
//! 事後評価：推定オフセットを引いた点群が中空の殻状かを評価する（殻らしさ）

use super::{Vector3, Matrix3x3};
use super::buffer::BUFFER_SIZE;

/// バッファが満杯なら点群の等方性を返し、それ以外なら0を返す。
pub fn pre_score(points: &[Vector3<f32>]) -> f32 {
    if points.len() != BUFFER_SIZE {
        return 0.0;
    }

    let n = points.len() as f32;
    let mean = points.iter().sum::<Vector3<f32>>() / n;
    let mut m = Matrix3x3::zeros();  // 重心まわりの散布行列
    for p in points {
        let d = p - mean;
        m += d * d.transpose();
    }
    let trace = m.trace();
    if trace == 0.0 {
        return 0.0;
    }

    // 最小固有値を3つの固有値の平均で割る。
    let lambda_min = m.symmetric_eigenvalues().min();
    3.0 * lambda_min / trace
}

/// 較正パラメータ計算の事後評価に用いる信頼度
/// 
/// 推定オフセットを引いた各点のノルムがそろうほど1に近づき、塊状の点群では0になる。
pub fn post_score(points: &[Vector3<f32>], offset: Vector3<f32>) -> f32 {
    let mut sum_r2 = 0.0;
    let mut sum_r4 = 0.0;
    for p in points {
        // 補正行列まで掛けてしまうと塊上の場合であっても無理やり
        // 合わせ込めてしまうので、あえてオフセットだけの補正で評価する。
        let r2 = (p - offset).norm_squared();
        sum_r2 += r2;
        sum_r4 += r2 * r2;
    }

    // k はオフセット補正後のノルムがすべて等しければ1、等方ガウス分布の母集団では5/3。
    let k = points.len() as f32 * sum_r4 / (sum_r2 * sum_r2);
    ((5.0 / 3.0 - k) * 1.5).clamp(0.0, 1.0)
}
