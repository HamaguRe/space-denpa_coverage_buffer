//! 較正計算の前後二段階で評価する。

use super::{Vector3, Matrix3x3};
use super::buffer::BUFFER_SIZE;

/// 事前評価スコア
pub fn pre_score(points: &[Vector3<f32>]) -> f32 {
    // バッファが満タンでない場合は楕円体フィッティングしない。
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

/// 事後評価スコア
pub fn post_score(points: &[Vector3<f32>], offset: Vector3<f32>) -> f32 {
    let n = points.len() as f32;
    let mean = points.iter().sum::<Vector3<f32>>() / n;
    
    let mut sum_d2 = 0.0;
    let mut min_r2 = f32::INFINITY;
    let mut max_r2 = 0.0_f32;
    for p in points {
        sum_d2 += (p - mean).norm_squared();

        let r2 = (p - offset).norm_squared();
        min_r2 = min_r2.min(r2);
        max_r2 = max_r2.max(r2);
    }

    let mean_d2 = sum_d2 / n;
    if mean_d2 == 0.0 {
        return 0.0;
    }
    mean_d2 / (mean_d2 + (max_r2 - min_r2))
}
