"""cargo run の出力から記事と同じ図を result/ に保存し、画面に表示する。"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

STYLE = {
    "font.size": 12, "axes.titlesize": 15, "axes.labelsize": 12,
    "legend.fontsize": 10.5, "axes.titlepad": 10, "axes.edgecolor": "#58616b",
    "axes.labelcolor": "#202d3b", "axes.titlecolor": "#162742",
    "axes.titleweight": "semibold", "axes.spines.top": False,
    "legend.framealpha": 0.94, "savefig.facecolor": "white",
}


def load_csv(path):
    return np.genfromtxt(path, delimiter=",", names=True, ndmin=1)


def parameters(result, ages, first):
    """オフセット、補正行列、評価スコア、バッファ内年齢の時系列。"""
    k = result["TimeStep"]
    fig, ((bias, scale), (score, age)) = plt.subplots(
        2, 2, figsize=(14, 10), layout="constrained"
    )
    fig.get_layout_engine().set(w_pad=.12, h_pad=.12, wspace=.03, hspace=.055)
    bias.set(title="Estimated offset", ylabel="Offset [Gauss]")
    scale.set(title="Correction matrix  W", ylabel="Matrix entries")
    score.set(title="Evaluation scores", ylabel="Score", ylim=(-.025, 1.045))
    age.set(title="Buffer entry age", ylabel="Age [ticks]")

    for axis in "xyz":
        bias.plot(k, result["b_" + axis], label=axis, lw=1.7)
    bias.legend(loc="best", ncol=3)

    # CSV の D11 などは本文の補正行列 W の各成分。
    for key in ("11", "22", "33", "12", "13", "23"):
        diagonal = key[0] == key[1]
        scale.plot(k, result["D" + key], label="W" + key,
                   linestyle="-" if diagonal else "--", lw=1.7 if diagonal else 1.6)
    scale.legend(loc="center right", ncol=2, columnspacing=.8, handlelength=1.6)

    for name, color in (("pre", "#0072B2"), ("post", "#D55E00")):
        threshold = result[name + "_threshold"][0]
        score.plot(k, result[name + "_score"], color=color, lw=1,
                   label=f"{name.title()} (threshold {threshold:g})")
    for name, color in (("pre", "#0072B2"), ("post", "#D55E00")):
        score.axhline(result[name + "_threshold"][0], color=color, ls="--", lw=1.15)
    score.legend(loc="lower right")

    # 個々の点の年齢は10ステップごとに描画。年齢の集計値は全ステップを使う。
    show = ages["TimeStep"] % 10 == 0
    age.scatter(ages["TimeStep"][show], ages["age"][show], s=1, color="green",
                alpha=.3, zorder=1)
    for key, color in (("max", "tomato"), ("mean", "purple"), ("min", "steelblue")):
        age.plot(k, result["age_" + key], color=color, label=key)
    age.set_ylim(0, result["age_max"].max() * 1.33)
    count = age.twinx()
    count.set_ylabel("Buffer count [points]")
    line, = count.plot(k, result["buffer_count"], color="gray", ls="--", zorder=3)
    size = int(result["buffer_count"].max())
    count.set_ylim(0, size * 1.25 + .5)
    count.set_yticks(np.linspace(0, size, 5))
    handles, labels = age.get_legend_handles_labels()
    age.legend(handles + [line], labels + ["Count"], loc="upper left", ncol=2,
               columnspacing=.8, handlelength=1.5, fontsize=10)

    # 薄い灰色は較正パラメータを一度も採用していない区間。
    step = int(k[first]) if first is not None else k[-1]
    for ax in (bias, scale, score, age):
        ax.set(xlabel="Time step", xlim=(0, k[-1]))
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#d9dfe6", alpha=.6, lw=.7)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
        ax.tick_params(labelsize=11)
        ax.axvspan(0, step, facecolor="#e8edf3", alpha=.85, zorder=0)
        if first is not None:
            ax.axvline(step, color="#455678", lw=1.1, ls=":", zorder=1.5)
    if first is None:
        bias.text(.5, .38, "No calibration accepted", ha="center", transform=bias.transAxes)
    else:
        # 初回更新直後の大きな変動にラベルが重ならないよう、灰色の区間に置く。
        bias.text(step - .013 * k[-1], .38, f"Step {step}", ha="right",
                  transform=bias.get_xaxis_transform(), fontsize=11, color="#304463")
    return fig


def setup_3d_axes(ax, lim):
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim), zlim=(-lim, lim))
    ax.set_box_aspect((1, 1, 1), zoom=.90)
    ticks = [-1, -.5, 0, .5, 1]
    ax.set_xticks(ticks)
    # 手前の角で X 軸のラベルと重なる Y 軸の最初の目盛りだけ隠す。
    ax.set_yticks(ticks, labels=["", "−0.5", "0.0", "0.5", "1.0"])
    ax.set_zticks(ticks)
    ax.tick_params(labelsize=10, pad=-1)
    ax.set_xlabel("X", labelpad=3)
    ax.set_ylabel("Y", labelpad=3)
    ax.set_zlabel("Z", labelpad=3)
    ax.zaxis.set_tick_params(pad=1)


def points(raw, result, first):
    """左は全計測点。右は初回採用以降、前回の補正値を保持したステップも含む。"""
    fig = plt.figure(figsize=(11, 5.55))
    left = fig.add_subplot(1, 2, 1, projection="3d")
    right = fig.add_subplot(1, 2, 2, projection="3d")
    fig.subplots_adjust(left=.01, right=.98, wspace=.10, top=.86, bottom=.08)
    left.set_title("Raw data  [Gauss]")
    right.set_title("Online calibration")
    for ax in (left, right):
        ax.scatter([0], [0], [0], color="r", label="Origin")
    left.scatter(raw["x"], raw["y"], raw["z"], s=5, label=f"All {len(raw):,} samples")
    if first is None:
        right.set_title("Online calibration (no update)")
    else:
        data = result[first:]
        right.scatter(data["calib_x"], data["calib_y"], data["calib_z"], s=5,
                      color="darkorange", label=f"From Step {int(data['TimeStep'][0])}")
    u, v = np.mgrid[0:2*np.pi:25j, 0:np.pi:13j]
    right.plot_wireframe(np.sin(v)*np.cos(u), np.sin(v)*np.sin(u), np.cos(v),
                         color="#96aabd", alpha=.42, linewidth=.65)
    for ax in (left, right):
        setup_3d_axes(ax, 1.15)
        ax.legend(loc="upper left", fontsize=10, handletextpad=.15, borderpad=.35)
    return fig


def reference_mesh(raw):
    """全サンプルに一括で楕円体を当てはめ、全時点で共通の網目を作る。"""
    # calibrator.rs と同じく A+B+C=1 とし、正規方程式を f32 で入力順に積算する。
    x, y, z = (raw[axis].astype(np.float32) for axis in "xyz")
    z2 = z*z
    u = np.column_stack((x*x-z2, y*y-z2, 2*x*y, 2*x*z, 2*y*z,
                         2*x, 2*y, 2*z, np.ones_like(x)))
    normal = np.zeros((9, 9), dtype=np.float32)
    rhs = np.zeros(9, dtype=np.float32)
    for row, zz in zip(u, z2):
        normal += np.outer(row, row)
        rhs -= row * zz

    a, b, d, e, f, g, h, i, j = np.linalg.solve(normal, rhs)
    q = np.array([[a, d, e], [d, b, f], [e, f, 1-a-b]])
    p = np.array([g, h, i])
    # Rust 版と同じ固有値分解で中心と正定値対称な補正行列を求める。
    values, vectors = np.linalg.eigh(q)
    if not np.all(np.isfinite(values) & (values > 0)):
        raise ValueError("参照楕円体の行列 Q が正定値ではありません。")
    center = vectors @ ((vectors.T @ -p) / values)
    size = -p @ center - j
    if not np.isfinite(size) or size <= 0:
        raise ValueError("全サンプルから参照楕円体を求められません。")
    w = vectors @ np.diag(np.sqrt(values) / np.sqrt(size)) @ vectors.T

    # 単位球上の点 u に対して W(m-h) = u を解く。変換するのは網目だけ。
    az, polar = np.mgrid[0:2*np.pi:109j, 0:np.pi:73j]
    sphere = np.array([np.cos(az)*np.sin(polar), np.sin(az)*np.sin(polar), np.cos(polar)])
    delta = np.linalg.solve(w, sphere.reshape(3, -1))
    return center[:, None, None] + delta.reshape(sphere.shape)


def snapshots(files, raw):
    """各時点の生データと、オフライン較正で求めた固定の参照楕円体を描く。"""
    try:
        mesh = reference_mesh(raw)
    except (ValueError, np.linalg.LinAlgError):
        print("参照楕円体を推定できないため、計測点のみ表示します。")
        mesh = None
    frames = []
    for step, path in files:
        data = load_csv(path)
        xyz = np.column_stack([data["x"], data["y"], data["z"]])
        frames.append((step, xyz))

    # 同じデータセット内では全時点、全軸で縮尺をそろえる。
    clouds = [xyz for _, xyz in frames]
    if mesh is not None:
        clouds.append(mesh.reshape(3, -1).T)
    all_points = np.vstack(clouds)
    low, high = all_points.min(axis=0), all_points.max(axis=0)
    mid = (low + high) / 2
    half = .57 * max((high - low).max(), .01)

    rows = (len(files) + 1) // 2
    fig = plt.figure(figsize=(10, 4.9 * rows))
    fig.subplots_adjust(left=.025, right=.955, bottom=.06, top=.89, hspace=.19, wspace=.13)
    ink, blue, gray = "#17334d", "#0075be", "#849fad"
    for i, (step, xyz) in enumerate(frames, 1):
        ax = fig.add_subplot(rows, 2, i, projection="3d", proj_type="ortho",
                             computed_zorder=False)
        ax.set_title(f"Step {step}", fontsize=16, color=ink, pad=2)
        ax.set_box_aspect((1, 1, 1), zoom=1.01)
        ax.view_init(elev=27, azim=-68)
        for axis, name in zip((ax.xaxis, ax.yaxis, ax.zaxis), "XYZ"):
            axis.set_pane_color((.969, .98, .99, 1))
            axis.line.set_color("#96aabe")
            axis._axinfo["grid"].update(color="#d1dce5", linewidth=.7)
            axis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 3, 4, 5, 10]))
            axis.set_label_text(name, weight="bold", color=ink)
        ax.tick_params(labelsize=11, pad=0, colors=ink)
        ax.zaxis.set_tick_params(pad=4)
        ax.zaxis.labelpad = 7
        if mesh is not None:
            ax.plot_wireframe(*mesh, rstride=6, cstride=6, color=gray,
                              linewidth=.75, alpha=.58, zorder=1)
        ax.scatter(*xyz.T, s=63, color=blue, edgecolors="white", linewidths=.6, zorder=2)
        for setter, center in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), mid):
            setter(center - half, center + half)

    counts = {len(xyz) for _, xyz in frames}
    # 日本語フォントがない環境では英語で表示する。
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    jp = next((name for name in ("Noto Sans CJK JP", "Yu Gothic", "Hiragino Sans")
               if name in fonts), None)
    label = "バッファ内の計測点" if jp else "Buffer points"
    if len(counts) == 1:
        n = len(frames[0][1])
        label = f"バッファ内の{n}点" if jp else f"{n} buffer points"
    legend = [Line2D([], [], ls="", marker="o", ms=9, color=blue, label=label)]
    if mesh is not None:
        legend.append(Line2D([], [], lw=1.8, color=gray,
                             label="参照楕円体" if jp else "Reference ellipsoid"))
    font = {"family": jp or "DejaVu Sans", "size": 13, "weight": "medium"}
    fig.legend(handles=legend, loc="upper center", ncol=2, frameon=False,
               prop=font, labelcolor=ink, handlelength=1.6, handletextpad=.45)
    fig.text(.5, .01, "各軸の単位は Gauss" if jp else "Units: Gauss", fontfamily=font["family"],
             fontsize=11, ha="center", color="#506477")
    return fig


def main():
    src = Path("result")
    raw = load_csv(src / "result_raw.csv")
    result = load_csv(src / "result_full.csv")
    ages = load_csv(src / "result_age_entries.csv")
    files = sorted((int(f.stem.removeprefix("result_buffer_step")), f)
                   for f in src.glob("result_buffer_step*.csv"))
    if len(raw) != len(result):
        raise ValueError("生データと較正結果のサンプル数が異なります。")
    accepted = np.flatnonzero(result["accepted"])
    first = accepted[0] if accepted.size else None

    def save(fig, name, pad=.1):
        fig.savefig(src / name, dpi=150, bbox_inches="tight", pad_inches=pad)

    with plt.rc_context(STYLE):
        save(parameters(result, ages, first), "parameters.png")
        save(points(raw, result, first), "points.png")
        if files:
            save(snapshots(files, raw), "snapshot.png", pad=.24)
        plt.show()


if __name__ == "__main__":
    main()
