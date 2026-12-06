import io
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="時系列データビューア（極大・極小・全体FFT表示）", layout="wide")
st.title("時系列データビューア（開始時刻から10分おき・全体FFT）")


def decode_csv(file_bytes: bytes) -> pd.DataFrame:
    """文字コードを自動判定しつつCSVを読み込む"""
    for enc in ("cp932", "shift_jis", "utf-8-sig", "utf-8"):
        try:
            return pd.read_csv(io.BytesIO(file_bytes), encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError("対応する文字コード（CP932 / Shift_JIS / UTF-8）で読み込めませんでした。")


def parse_time_column(series: pd.Series) -> pd.Series:
    """文字列の時刻列を一般的なフォーマット順でパースする"""
    s = series.astype(str).str.strip()
    for fmt in ("%H:%M:%S.%f", "%H:%M:%S", "%M:%S.%f", "%M:%S"):
        parsed = pd.to_datetime(s, format=fmt, errors="coerce")
        if parsed.notna().sum() > 0 and parsed.notna().mean() >= 0.8:
            return parsed
    return pd.to_datetime(s, errors="coerce")


def build_timestamp(df: pd.DataFrame) -> pd.Series:
    """時・分・秒・秒以下から日跨ぎを考慮したdatetimeを生成する"""
    required = ["時", "分", "秒", "秒以下"]
    if all(col in df.columns for col in required):
        h = pd.to_numeric(df["時"], errors="coerce")
        m = pd.to_numeric(df["分"], errors="coerce")
        sec = pd.to_numeric(df["秒"], errors="coerce")
        subsec = pd.to_numeric(df["秒以下"], errors="coerce").fillna(0.0)

        secs = h * 3600.0 + m * 60.0 + sec + subsec
        # 12時間以上の逆行を日跨ぎ（0時跨ぎ）とみなして累積日数を加算
        rollover = (secs.diff() < -12 * 3600).fillna(False).cumsum()
        base = pd.Timestamp("2000-01-01")
        return base + pd.to_timedelta(rollover, unit="D") + pd.to_timedelta(secs, unit="s")

    if "時刻" in df.columns:
        return parse_time_column(df["時刻"])

    raise ValueError("時刻を生成するための列（時, 分, 秒, 秒以下 または 時刻）が見つかりません。")


def find_local_extrema(
    y: np.ndarray,
    min_distance: int = 1,
    min_prominence: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """配列 y から極大値・極小値のインデックスを返す"""
    y = np.asarray(y, dtype=float)
    n = len(y)
    if n < 3 or np.isnan(y).all():
        return np.array([], dtype=int), np.array([], dtype=int)

    if np.isnan(y).any():
        valid = ~np.isnan(y)
        if valid.sum() < 3:
            return np.array([], dtype=int), np.array([], dtype=int)
        y_work = np.interp(np.arange(n), np.flatnonzero(valid), y[valid])
    else:
        y_work = y

    max_idx = np.where((y_work[1:-1] >= y_work[:-2]) & (y_work[1:-1] > y_work[2:]))[0] + 1
    min_idx = np.where((y_work[1:-1] <= y_work[:-2]) & (y_work[1:-1] < y_work[2:]))[0] + 1

    def filter_distance(indices: np.ndarray, is_max: bool) -> np.ndarray:
        if len(indices) == 0 or min_distance <= 1:
            return indices
        order = np.argsort(-y_work[indices]) if is_max else np.argsort(y_work[indices])
        selected: list[int] = []
        for idx in indices[order]:
            if all(abs(int(idx) - s) >= min_distance for s in selected):
                selected.append(int(idx))
        return np.array(sorted(selected), dtype=int)

    def filter_prominence(indices: np.ndarray, is_max: bool) -> np.ndarray:
        if len(indices) == 0 or min_prominence <= 0:
            return indices
        win = max(min_distance * 2, 10)
        kept: list[int] = []
        for idx in indices:
            left = max(0, int(idx) - win)
            right = min(n, int(idx) + win + 1)
            if is_max:
                left_min = float(y_work[left:idx].min()) if idx > left else float(y_work[idx])
                right_min = float(y_work[idx + 1 : right].min()) if right > idx + 1 else float(y_work[idx])
                prom = float(y_work[idx]) - max(left_min, right_min)
            else:
                left_max = float(y_work[left:idx].max()) if idx > left else float(y_work[idx])
                right_max = float(y_work[idx + 1 : right].max()) if right > idx + 1 else float(y_work[idx])
                prom = min(left_max, right_max) - float(y_work[idx])
            if prom >= min_prominence:
                kept.append(int(idx))
        return np.array(kept, dtype=int)

    max_idx = filter_distance(max_idx, is_max=True)
    max_idx = filter_prominence(max_idx, is_max=True)

    min_idx = filter_distance(min_idx, is_max=False)
    min_idx = filter_prominence(min_idx, is_max=False)

    return max_idx, min_idx


@st.cache_data(show_spinner=False)
def compute_fft_spectrum(dt_ns: np.ndarray, y_vals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """全時系列データから高速フーリエ変換（片側振幅スペクトル）を計算する"""
    y = np.asarray(y_vals, dtype=float)
    n = len(y)
    if n < 4 or len(dt_ns) < 4:
        return np.array([], dtype=float), np.array([], dtype=float)

    # サンプリング間隔（秒）をタイムスタンプ差分から算出
    dt_sec = np.diff(dt_ns.astype(np.int64)) / 1e9
    valid_dt = dt_sec[dt_sec > 0]
    if len(valid_dt) == 0:
        return np.array([], dtype=float), np.array([], dtype=float)

    fs = 1.0 / float(np.median(valid_dt))

    if np.isnan(y).any():
        valid_y = ~np.isnan(y)
        if valid_y.sum() < 4:
            return np.array([], dtype=float), np.array([], dtype=float)
        y = np.interp(np.arange(n), np.flatnonzero(valid_y), y[valid_y])

    # DCオフセット（平均値）を除去して振幅スペクトルを計算
    y_centered = y - np.mean(y)
    fft_vals = np.fft.rfft(y_centered)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    amps = (2.0 / n) * np.abs(fft_vals)
    if len(amps) > 0:
        amps[0] = np.abs(fft_vals[0]) / n

    return freqs, amps


def build_fft_csv(freqs: np.ndarray, amps: np.ndarray) -> bytes:
    """FFT結果（周波数・振幅）をCSVバイト列に変換する"""
    fft_df = pd.DataFrame({
        "周波数_Hz": freqs,
        "振幅": amps,
    })
    return fft_df.to_csv(index=False).encode("utf-8-sig")


def build_block_figure(
    block_df: pd.DataFrame,
    max_df: pd.DataFrame,
    min_df: pd.DataFrame,
    value_col: str,
    title: str,
    x_range: tuple[pd.Timestamp, pd.Timestamp] | None = None,
) -> go.Figure:
    """10分ブロック1つ分の波形グラフ（＋極大・極小マーカー）を生成する"""
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=block_df["dt"],
            y=block_df[value_col],
            mode="lines",
            name=value_col,
            line=dict(color="#1f77b4", width=1.2),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=max_df["dt"],
            y=max_df[value_col],
            mode="markers",
            name="極大値",
            marker=dict(color="red", size=7, symbol="circle"),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=min_df["dt"],
            y=min_df[value_col],
            mode="markers",
            name="極小値",
            marker=dict(color="blue", size=7, symbol="circle"),
        )
    )

    xaxis_kwargs = dict(title_text="時刻", tickformat="%H:%M:%S")
    if x_range is not None:
        xaxis_kwargs["range"] = [x_range[0], x_range[1]]

    fig.update_xaxes(**xaxis_kwargs)
    fig.update_yaxes(title_text=value_col)
    fig.update_layout(
        title=title,
        hovermode="closest",
        height=300,
        margin=dict(l=45, r=20, t=40, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        uirevision="keep_10min_wave",
    )
    return fig


def build_fft_figure(freqs: np.ndarray, amps: np.ndarray, title: str) -> go.Figure:
    """FFT振幅スペクトルグラフを生成する"""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=freqs,
            y=amps,
            mode="lines",
            name="FFT振幅",
            line=dict(color="#008080", width=1.2),
        )
    )
    fig.update_xaxes(title_text="周波数 (Hz)")
    fig.update_yaxes(title_text="振幅")
    fig.update_layout(
        title=title,
        hovermode="closest",
        height=280,
        margin=dict(l=45, r=20, t=40, b=35),
        uirevision="keep_full_fft",
    )
    return fig


@st.fragment
def render_10min_graphs(df: pd.DataFrame, value_col: str) -> None:
    """開始時刻起算の10分おき波形グラフを縦1列で描画し、その下に全波形のFFTとCSV出力を表示する"""
    c1, c2, c3 = st.columns([1.2, 1.2, 1.0])
    with c1:
        min_distance = st.slider(
            "極値の最小サンプル間隔",
            min_value=1,
            max_value=200,
            value=5,
            key="dist_10m",
        )
    with c2:
        min_prominence = st.number_input(
            "極値の最小高低差（しきい値）",
            min_value=0.0,
            max_value=100000.0,
            value=50.0,
            step=10.0,
            key="prom_10m",
        )
    with c3:
        blocks_per_page = st.selectbox(
            "1ページあたりの表示数",
            options=[6, 12, 24, 100],
            index=1,
            key="perpage_10m",
        )

    work_df = df[["dt", value_col]].copy()
    work_df[value_col] = pd.to_numeric(work_df[value_col], errors="coerce")
    work_df = work_df.dropna(subset=["dt", value_col]).sort_values("dt").reset_index(drop=True)

    if work_df.empty:
        st.warning(f"列「{value_col}」に有効な数値データがありません。")
        return

    max_idx, min_idx = find_local_extrema(
        work_df[value_col].to_numpy(),
        min_distance=int(min_distance),
        min_prominence=float(min_prominence),
    )
    work_df["is_max"] = False
    work_df["is_min"] = False
    if len(max_idx) > 0:
        work_df.iloc[max_idx, work_df.columns.get_loc("is_max")] = True
    if len(min_idx) > 0:
        work_df.iloc[min_idx, work_df.columns.get_loc("is_min")] = True

    start_dt = work_df["dt"].iloc[0]
    step_10m = pd.Timedelta(minutes=10)
    work_df["block_idx"] = ((work_df["dt"] - start_dt) // step_10m).astype(int)
    groups = list(work_df.groupby("block_idx", sort=True))

    total_pages = max(1, (len(groups) + int(blocks_per_page) - 1) // int(blocks_per_page))
    page = st.number_input(
        f"ページ（全 {total_pages} ページ / 全 {len(groups)} ブロック）",
        min_value=1,
        max_value=total_pages,
        value=1,
        step=1,
        key="page_10m",
    )

    start_i = (int(page) - 1) * int(blocks_per_page)
    end_i = min(len(groups), start_i + int(blocks_per_page))
    page_groups = groups[start_i:end_i]

    st.caption(
        f"開始時刻: {start_dt.strftime('%H:%M:%S')} ｜ "
        f"表示中: {start_i + 1}〜{end_i} / 全 {len(groups)} 個の10分ブロック "
        f"（赤丸：極大値 {int(work_df['is_max'].sum())}点 / 青丸：極小値 {int(work_df['is_min'].sum())}点）"
    )

    # 10分おきの波形グラフを縦1列で描画
    for block_idx, block_df in page_groups:
        block_start = start_dt + int(block_idx) * step_10m
        block_end = block_start + step_10m
        max_df = block_df[block_df["is_max"]]
        min_df = block_df[block_df["is_min"]]

        block_label = (
            f"#{int(block_idx) + 1} {block_start.strftime('%H:%M:%S')}〜{block_end.strftime('%H:%M:%S')} "
            f"（極大:{len(max_df)} / 極小:{len(min_df)}）"
        )
        fig = build_block_figure(
            block_df,
            max_df,
            min_df,
            value_col=value_col,
            title=block_label,
            x_range=(block_start, block_end),
        )
        st.plotly_chart(
            fig,
            use_container_width=True,
            key=f"chart_10m_{int(block_idx)}_{block_start.strftime('%Y%m%d_%H%M%S')}",
        )

    # 読み込んだ全波形に対してFFTを実行し、波形グラフ群の下に表示
    freqs, amps = compute_fft_spectrum(
        work_df["dt"].to_numpy(),
        work_df[value_col].to_numpy(),
    )
    if len(freqs) > 0:
        peak_freq_str = ""
        if len(freqs) > 1:
            peak_i = int(np.argmax(amps[1:])) + 1
            peak_freq_str = f"（主周波数: {freqs[peak_i]:.4g} Hz / 振幅: {amps[peak_i]:.4g}）"
        fft_fig = build_fft_figure(
            freqs,
            amps,
            title=f"全データ FFT振幅スペクトル（{value_col}）{peak_freq_str}",
        )
        st.plotly_chart(
            fft_fig,
            use_container_width=True,
            key=f"fft_full_{value_col}",
        )

        st.download_button(
            label="FFT結果をCSVダウンロード",
            data=build_fft_csv(freqs, amps),
            file_name=f"fft_{value_col}.csv",
            mime="text/csv",
            key=f"dl_fft_{value_col}",
        )
    else:
        st.caption("全データのFFT計算に必要なサンプル数が不足しています。")


uploaded_file = st.file_uploader("CSVファイルをアップロードしてください", type=["csv"])

if uploaded_file is None:
    st.info("CSVファイルをアップロードすると、開始時刻から10分おきの波形と全データのFFTグラフが表示されます。")
    st.stop()

try:
    loaded_df = decode_csv(uploaded_file.getvalue())
    loaded_df["dt"] = build_timestamp(loaded_df)
    df = loaded_df.dropna(subset=["dt"]).sort_values("dt").reset_index(drop=True)
except Exception as e:
    st.error(f"ファイルの読み込み・時刻変換に失敗しました: {e}")
    st.stop()

if df.empty:
    st.warning("描画できる有効なデータがありません。")
    st.stop()

candidate_cols = [c for c in df.columns if c not in ("dt", "時", "分", "秒", "秒以下", "時刻")]
default_idx = candidate_cols.index("値") if "値" in candidate_cols else 0
selected_col = st.selectbox("描画する値（Y軸）の列を選択", options=candidate_cols, index=default_idx)

render_10min_graphs(df, value_col=selected_col)
