import io
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="時系列データビューア（極大・極小一覧）", layout="wide")
st.title("時系列データビューア（時間間隔指定・縦一列／赤：極大値・青：極小値）")

TABLE_VISIBLE_ROWS = 20
TABLE_ROW_HEIGHT = 35
TABLE_HEADER_HEIGHT = 42
TABLE_HEIGHT = TABLE_HEADER_HEIGHT + TABLE_VISIBLE_ROWS * TABLE_ROW_HEIGHT


def decode_csv(file_bytes: bytes) -> pd.DataFrame:
    """文字コードを自動判定しつつCSVを読み込む"""
    for enc in ("cp932", "shift_jis", "utf-8-sig", "utf-8"):
        try:
            return pd.read_csv(io.BytesIO(file_bytes), encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError("対応する文字コード（CP932 / Shift_JIS / UTF-8）で読み込めませんでした。")


def build_timestamp(df: pd.DataFrame) -> pd.Series:
    """時・分・秒・秒以下から日跨ぎを考慮したdatetimeを生成する"""
    required = ["時", "分", "秒", "秒以下"]
    if all(col in df.columns for col in required):
        secs = (
            df["時"].astype(float) * 3600
            + df["分"].astype(float) * 60
            + df["秒"].astype(float)
            + df["秒以下"].astype(float)
        )
        # 12時間以上の逆行を日跨ぎ（0時跨ぎ）とみなして累積日数を加算
        rollover = (secs.diff() < -12 * 3600).fillna(False).cumsum()
        base = pd.Timestamp("2000-01-01")
        return base + pd.to_timedelta(rollover, unit="D") + pd.to_timedelta(secs, unit="s")

    if "時刻" in df.columns:
        return pd.to_datetime(df["時刻"], format="%M:%S.%f", errors="coerce")

    raise ValueError("時刻を生成するための列（時, 分, 秒, 秒以下 または 時刻）が見つかりません。")


def find_local_extrema(
    y: np.ndarray,
    min_distance: int = 1,
    min_prominence: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """配列 y から極大値・極小値のインデックスを返す"""
    n = len(y)
    if n < 3:
        return np.array([], dtype=int), np.array([], dtype=int)

    # 前後比較による極大・極小候補
    max_idx = np.where((y[1:-1] >= y[:-2]) & (y[1:-1] > y[2:]))[0] + 1
    min_idx = np.where((y[1:-1] <= y[:-2]) & (y[1:-1] < y[2:]))[0] + 1

    # 周辺窓との高低差（簡易プロミネンス）で微小ノイズを除外
    def filter_prominence(indices: np.ndarray, is_max: bool) -> np.ndarray:
        if len(indices) == 0 or min_prominence <= 0:
            return indices
        win = max(min_distance * 2, 10)
        kept = []
        for idx in indices:
            left = max(0, idx - win)
            right = min(n, idx + win + 1)
            if is_max:
                left_min = float(y[left:idx].min()) if idx > left else float(y[idx])
                right_min = float(y[idx + 1 : right].min()) if right > idx + 1 else float(y[idx])
                prom = float(y[idx]) - max(left_min, right_min)
            else:
                left_max = float(y[left:idx].max()) if idx > left else float(y[idx])
                right_max = float(y[idx + 1 : right].max()) if right > idx + 1 else float(y[idx])
                prom = min(left_max, right_max) - float(y[idx])
            if prom >= min_prominence:
                kept.append(idx)
        return np.array(kept, dtype=int)

    # 最小サンプル間隔以内で複数の極値がある場合、より大きい/小さい方を優先
    def filter_distance(indices: np.ndarray, is_max: bool) -> np.ndarray:
        if len(indices) == 0 or min_distance <= 1:
            return indices
        order = np.argsort(-y[indices]) if is_max else np.argsort(y[indices])
        selected: list[int] = []
        for idx in indices[order]:
            if all(abs(int(idx) - s) >= min_distance for s in selected):
                selected.append(int(idx))
        return np.array(sorted(selected), dtype=int)

    max_idx = filter_prominence(max_idx, is_max=True)
    max_idx = filter_distance(max_idx, is_max=True)

    min_idx = filter_prominence(min_idx, is_max=False)
    min_idx = filter_distance(min_idx, is_max=False)

    return max_idx, min_idx


def build_extrema_table(
    source_df: pd.DataFrame,
    max_idx: np.ndarray,
    min_idx: np.ndarray,
    accepted_ids: set[str] | None = None,
) -> pd.DataFrame:
    """極大値と極小値を結合して時系列順の一覧表を作成する"""
    max_rows = source_df.iloc[max_idx].copy()
    max_rows["_row_idx"] = max_idx
    max_rows["種別"] = "極大値"
    max_rows["_extrema_id"] = max_rows["_row_idx"].map(lambda i: f"max_{int(i)}")

    min_rows = source_df.iloc[min_idx].copy()
    min_rows["_row_idx"] = min_idx
    min_rows["種別"] = "極小値"
    min_rows["_extrema_id"] = min_rows["_row_idx"].map(lambda i: f"min_{int(i)}")

    combined = pd.concat([max_rows, min_rows], ignore_index=True)
    if combined.empty:
        return pd.DataFrame(columns=["採用", "時刻（HH:MM:SS.ms）", "種別", "値", "_extrema_id"])

    combined = combined.sort_values(["dt", "種別"], ascending=[True, True]).reset_index(drop=True)
    if accepted_ids is None:
        combined.insert(0, "採用", True)
    else:
        combined.insert(0, "採用", combined["_extrema_id"].isin(accepted_ids))

    combined["時刻（HH:MM:SS.ms）"] = combined["dt"].dt.strftime("%H:%M:%S.%f").str[:-4]

    cols = ["採用", "時刻（HH:MM:SS.ms）", "種別", "値"]
    if "時刻" in combined.columns:
        combined = combined.rename(columns={"時刻": "元時刻"})
        cols.append("元時刻")
    for c in ["時", "分", "秒", "秒以下"]:
        if c in combined.columns:
            cols.append(c)

    return combined[cols + ["_extrema_id"]]


def style_extrema_table(df_table: pd.DataFrame):
    """極大値を赤文字、極小値を青文字にするスタイルを適用する"""
    def color_kind(val):
        if val == "極大値":
            return "color: red; font-weight: bold;"
        if val == "極小値":
            return "color: blue; font-weight: bold;"
        return ""

    styler = df_table.style
    if hasattr(styler, "map"):
        return styler.map(color_kind, subset=["種別"])
    return styler.applymap(color_kind, subset=["種別"])


def build_block_figure(
    block_df: pd.DataFrame,
    max_df: pd.DataFrame,
    min_df: pd.DataFrame,
    title: str,
) -> go.Figure:
    """時間ブロック1つ分のグラフ（波形＋採用中の極大・極小マーカー）を生成する"""
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=block_df["dt"],
            y=block_df["値"],
            mode="lines",
            name="値",
            line=dict(color="#1f77b4", width=1.2),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=max_df["dt"],
            y=max_df["値"],
            mode="markers",
            name="極大値",
            marker=dict(color="red", size=7, symbol="circle"),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=min_df["dt"],
            y=min_df["値"],
            mode="markers",
            name="極小値",
            marker=dict(color="blue", size=7, symbol="circle"),
        )
    )

    fig.update_xaxes(title_text="時刻", tickformat="%H:%M:%S.%2f")
    fig.update_yaxes(title_text="値")
    fig.update_layout(
        title=title,
        hovermode="closest",
        height=380,
        margin=dict(l=50, r=20, t=50, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        uirevision="keep_interval_vertical",
    )
    return fig


@st.fragment
def render_view(df: pd.DataFrame, file_token: str) -> None:
    """指定時間間隔ごとの縦一列グラフとチェック連動一覧表を描画する"""
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        interval_minutes = st.number_input(
            "1グラフの時間間隔（分）",
            min_value=1,
            max_value=180,
            value=10,
            step=1,
            key="interval_minutes",
            help="1つのグラフに表示する時間幅を分単位で指定します",
        )
    with c2:
        min_distance = st.slider(
            "極値の最小サンプル間隔",
            min_value=1,
            max_value=100,
            value=5,
            key="dist_interval_v",
        )
    with c3:
        min_prominence = st.number_input(
            "極値の最小高低差（しきい値）",
            min_value=0.0,
            max_value=5000.0,
            value=50.0,
            step=10.0,
            key="prom_interval_v",
        )
    with c4:
        kind_filter = st.selectbox(
            "一覧表の表示種別",
            options=["すべて（極大値・極小値）", "極大値のみ", "極小値のみ"],
            index=0,
            key="kind_filter",
        )

    interval_min = int(interval_minutes)
    freq_str = f"{interval_min}min"
    block_delta = pd.Timedelta(minutes=interval_min)

    param_key = f"{file_token}_{min_distance}_{min_prominence}"
    accepted_state_key = f"accepted_extrema_ids_{param_key}"

    all_y = df["値"].to_numpy()
    all_max_idx, all_min_idx = find_local_extrema(
        all_y,
        min_distance=int(min_distance),
        min_prominence=float(min_prominence),
    )

    # 検出された全極値IDを初期値として session_state に保持
    base_table = build_extrema_table(df, all_max_idx, all_min_idx, accepted_ids=None)
    all_extrema_ids = set(base_table["_extrema_id"].tolist()) if not base_table.empty else set()

    if accepted_state_key not in st.session_state:
        st.session_state[accepted_state_key] = set(all_extrema_ids)
    else:
        st.session_state[accepted_state_key] = st.session_state[accepted_state_key] & all_extrema_ids

    accepted_ids: set[str] = st.session_state[accepted_state_key]

    # 1. 上部：指定時間間隔ごとのグラフ（縦一列）※ チェックを外した極値はマーカーから除外
    st.subheader(f"{interval_min}分おきグラフ（縦一列）")
    df_with_pos = df.copy()
    df_with_pos["_row_idx"] = np.arange(len(df_with_pos))
    df_with_pos["time_bin"] = df_with_pos["dt"].dt.floor(freq_str)
    groups = list(df_with_pos.groupby("time_bin", sort=True))

    for bin_start, block_df in groups:
        block_df = block_df.reset_index(drop=True)
        bin_end = bin_start + block_delta

        y_vals = block_df["値"].to_numpy()
        max_idx, min_idx = find_local_extrema(
            y_vals,
            min_distance=int(min_distance),
            min_prominence=float(min_prominence),
        )

        max_df = block_df.iloc[max_idx].copy()
        max_df["_extrema_id"] = max_df["_row_idx"].map(lambda i: f"max_{int(i)}")
        max_df = max_df[max_df["_extrema_id"].isin(accepted_ids)]

        min_df = block_df.iloc[min_idx].copy()
        min_df["_extrema_id"] = min_df["_row_idx"].map(lambda i: f"min_{int(i)}")
        min_df = min_df[min_df["_extrema_id"].isin(accepted_ids)]

        block_label = (
            f"{bin_start.strftime('%H:%M')}〜{bin_end.strftime('%H:%M')} "
            f"（極大:{len(max_df)} / 極小:{len(min_df)}）"
        )
        fig = build_block_figure(block_df, max_df, min_df, title=block_label)

        st.plotly_chart(
            fig,
            use_container_width=True,
            key=f"chart_{interval_min}m_v_{bin_start.strftime('%Y%m%d_%H%M')}",
        )

    # 2. 下部：極大値・極小値 時系列一覧表（20行表示）
    st.divider()
    st.subheader("極大値・極小値 時系列一覧表")
    st.caption(
        f"一度に約{TABLE_VISIBLE_ROWS}行分を表示しています。"
        "「採用」のチェックを外すと、グラフのマーカーとCSV出力の両方から除外されます。"
    )

    table_for_filter = build_extrema_table(df, all_max_idx, all_min_idx, accepted_ids=accepted_ids)
    if kind_filter == "極大値のみ":
        table_to_show = table_for_filter[table_for_filter["種別"] == "極大値"].reset_index(drop=True)
    elif kind_filter == "極小値のみ":
        table_to_show = table_for_filter[table_for_filter["種別"] == "極小値"].reset_index(drop=True)
    else:
        table_to_show = table_for_filter

    display_table = table_to_show.drop(columns=["_extrema_id"]).reset_index(drop=True)
    disabled_cols = [c for c in display_table.columns if c != "採用"]
    editor_key = f"extrema_editor_{param_key}_{kind_filter}"

    edited_display_df = st.data_editor(
        style_extrema_table(display_table),
        use_container_width=True,
        height=TABLE_HEIGHT,
        hide_index=True,
        disabled=disabled_cols,
        column_config={
            "採用": st.column_config.CheckboxColumn(
                "採用",
                help="チェックを外すとグラフのマーカーとCSV出力から除外されます",
                default=True,
            )
        },
        key=editor_key,
    )

    # 編集されたチェック状態を元データIDへ反映
    updated_ids = set(accepted_ids)
    shown_ids = table_to_show["_extrema_id"].tolist()
    edited_flags = edited_display_df["採用"].astype(bool).tolist()

    for ext_id, is_checked in zip(shown_ids, edited_flags):
        if is_checked:
            updated_ids.add(ext_id)
        else:
            updated_ids.discard(ext_id)

    if updated_ids != accepted_ids:
        st.session_state[accepted_state_key] = updated_ids
        st.rerun(scope="fragment")

    export_df = (
        edited_display_df[edited_display_df["採用"].astype(bool)]
        .drop(columns=["採用"])
        .reset_index(drop=True)
    )

    m1, m2, m3 = st.columns(3)
    m1.metric("一覧表示件数", f"{len(edited_display_df):,}")
    m2.metric("採用中（グラフ・CSV対象）", f"{len(export_df):,}")
    m3.metric("除外中件数", f"{len(edited_display_df) - len(export_df):,}")

    csv_bytes = export_df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label=f"採用中のデータをCSVでダウンロード（{len(export_df):,}件）",
        data=csv_bytes,
        file_name="extrema_timeseries_selected.csv",
        mime="text/csv",
        disabled=export_df.empty,
    )


uploaded_file = st.file_uploader("CSVファイルをアップロードしてください", type=["csv"])

if uploaded_file is None:
    st.info("CSVファイルをアップロードすると、指定した時間間隔ごとのグラフと極大・極小の時系列一覧表が表示されます。")
    st.stop()

df = None
file_bytes = uploaded_file.getvalue()
file_token = f"{uploaded_file.name}_{len(file_bytes)}"

try:
    loaded_df = decode_csv(file_bytes)
    loaded_df["dt"] = build_timestamp(loaded_df)
    df = loaded_df.dropna(subset=["dt", "値"]).sort_values("dt").reset_index(drop=True)
except Exception as e:
    st.error(f"ファイルの読み込み・時刻変換に失敗しました: {e}")
    st.stop()

if df is None or df.empty:
    st.warning("描画できる有効なデータがありません。")
    st.stop()

render_view(df, file_token=file_token)
