//! 楕円体フィッティングによる地磁気センサの較正

use super::na::{SMatrix, SVector, matrix};
use super::{Matrix3x3, Vector3, Vector10};

/// 最小二乗法で楕円体の係数 A〜J を求める。
fn fit_coefficients(points: &[Vector3<f32>]) -> Option<Vector10<f32>> {
    // U の各行は uᵢᵀ、b の各成分は −Zᵢ²。UᵀU と Uᵀb を1点ずつ積算する。
    let mut ut_u = SMatrix::<f32, 9, 9>::zeros();
    let mut ut_b = SVector::<f32, 9>::zeros();
    for point in points {
        let (x, y, z) = (point.x, point.y, point.z);
        let u_i = SVector::<f32, 9>::from([
            x * x - z * z,
            y * y - z * z,
            2.0 * x * y,
            2.0 * x * z,
            2.0 * y * z,
            2.0 * x,
            2.0 * y,
            2.0 * z,
            1.0,
        ]);
        let b_i = -(z * z);
        ut_u += u_i * u_i.transpose();
        ut_b += u_i * b_i;
    }

    // 正規方程式 (UᵀU)v = Uᵀb を解き、制約 A + B + C = 1 から C を戻す。
    let v = ut_u.cholesky()?.solve(&ut_b);
    let [a, b, d, e, f, g, h, i, j] = v.into();
    let c = 1.0 - a - b;
    Some(Vector10::from([a, b, c, d, e, f, g, h, i, j]))
}

/// 楕円体の係数からオフセットと補正行列を取り出す。
/// 正規方程式が解けない場合や、楕円体が得られない場合は None を返す。
pub fn fit(points: &[Vector3<f32>]) -> Option<(Vector3<f32>, Matrix3x3<f32>)> {
    let coefficients = fit_coefficients(points)?;
    if !coefficients.iter().all(|x| x.is_finite()) {
        return None;
    }
    let [a, b, c, d, e, f, g, h, i, j] = coefficients.into();

    // 二次の項から Q、一次の項から p を取り出す。
    let q = matrix![
        a, d, e;
        d, b, f;
        e, f, c
    ];
    let p = Vector3::new(g, h, i);

    // ĥ = −Q⁻¹p。Q の正定値性を確認しながら Qĥ = −p を解く。
    let h_hat = q.cholesky()?.solve(&(-p));

    // d = ĥᵀQĥ − J
    let d = h_hat.dot(&(q * h_hat)) - j;
    if !d.is_finite() || d <= 0.0 {
        return None;
    }

    // Q = VΛVᵀ
    let eig = q.symmetric_eigen();
    let v = eig.eigenvectors;
    let lambda = eig.eigenvalues;
    // 正定値対称平方根を求めるため、固有値が全て有限かつ正であることを確認する。
    if !lambda.iter().all(|&x| x.is_finite() && x > 0.0) {
        return None;
    }

    // W = V√ΛVᵀ / √d
    let sqrt_lambda = matrix![
        lambda[0].sqrt(), 0.0,              0.0;
        0.0,              lambda[1].sqrt(), 0.0;
        0.0,              0.0,              lambda[2].sqrt()
    ];
    let w = (v * sqrt_lambda * v.transpose()) / d.sqrt();
    if !w.iter().all(|x| x.is_finite()) {
        return None;
    }
    
    Some((h_hat, w))
}

/// オフセットと補正行列を使って計測値を補正する。
pub fn calibrate(point: Vector3<f32>, h: Vector3<f32>, w: Matrix3x3<f32>) -> Vector3<f32> {
    w * (point - h)
}
