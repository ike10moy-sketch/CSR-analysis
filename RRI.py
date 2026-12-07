import io
import math
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="時系列データビューア（極値記録列・ペア一覧表）", layout="wide")
st.title("時系列データビューア（10分おき縦一列・赤：極大値 / 青：極小値）")

AMP_COL = "振幅（値[2n-1] - 値[2n]）"
DUR_COL = "時刻幅[秒]（時刻[2n] - 時刻[2n-1]）"


def decode_csv(file_bytes: bytes) -> pd.DataFrame:
    """文字コードを自動判定しつつCSVを読み込む"""
    for enc in ("utf-8-sig", "utf-8", "cp932", "shift_jis"):
        try:
            return pd.read_csv(io.BytesIO(file_bytes), encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError("対応する文字コード（UTF-8 / CP932 / Shift_JIS）で読み込めませんでした。")


def build_timestamp(df: pd.DataFrame) -> pd.Series:
    """時・分・秒・秒以下、または時刻列から日跨ぎを考慮したdatetimeを生成する"""
    required = ["時", "分", "秒", "秒以下"]
    if all(col in df.columns for col in required):
        secs = (
            df["時"].astype(float) * 3600
            + df["分"].astype(float) * 60
            + df["秒"].astype(float)
            + df["秒以下"].astype(float)
        )
        rollover = (secs.diff() < -12 * 3600).fillna(False).cumsum()
        base = pd.Timestamp("2000-01-01")
        return base + pd.to_timedelta(rollover, unit="D") + pd.to_timedelta(secs, unit="s")

    for col in ("時刻（HH:MM:SS.ms）", "時刻"):
        if col in df.columns:
            dt = pd.to_datetime(
                "2000-01-01 " + df[col].astype(str),
                format="mixed",
                errors="coerce",
            )
            rollover = (dt.diff() < pd.Timedelta(hours=-12)).fillna(False).cumsum()
            return dt + pd.to_timedelta(rollover, unit="D")

    raise ValueError("時刻を生成するための列が見つかりません。")


def build_block_figure(block_df: pd.DataFrame, title: str) -> go.Figure:
    """10分ブロック1つ分のグラフを生成する"""
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=block_df["dt"],
            y=block_df["値"],
            mode="lines",
            name="推移ライン",
            line=dict(color="#64748b", width=1.2),
        )
    )

    if "種別" in block_df.columns:
        max_df = block_df[block_df["種別"] == "極大値"]
        min_df = block_df[block_df["種別"] == "極小値"]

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
        uirevision="keep_10min_vertical",
    )
    return fig


def build_pair_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    1始まりで (2n-1)番目 と (2n)番目 のペアを作成し、
    振幅 = 値[2n-1] - 値[2n]
    時刻幅 = 時刻[2n] - 時刻[2n-1]（秒）
    を計算した一覧表を返す
    """
    n_pairs = len(df) // 2
    if n_pairs == 0:
        return pd.DataFrame()

    odd_df = df.iloc[0 : 2 * n_pairs : 2].reset_index(drop=True)
    even_df = df.iloc[1 : 2 * n_pairs : 2].reset_index(drop=True)

    time_odd_str = (
        odd_df["時刻（HH:MM:SS.ms）"].astype(str)
        if "時刻（HH:MM:SS.ms）" in odd_df.columns
        else odd_df["dt"].dt.strftime("%H:%M:%S.%f").str[:-4]
    )
    time_even_str = (
        even_df["時刻（HH:MM:SS.ms）"].astype(str)
        if "時刻（HH:MM:SS.ms）" in even_df.columns
        else even_df["dt"].dt.strftime("%H:%M:%S.%f").str[:-4]
    )

    data: dict[str, object] = {
        "n": range(1, n_pairs + 1),
        "時刻(2n-1)": time_odd_str,
    }
    if "種別" in odd_df.columns:
        data["種別(2n-1)"] = odd_df["種別"]
    data["値(2n-1)"] = odd_df["値"]

    data["時刻(2n)"] = time_even_str
    if "種別" in even_df.columns:
        data["種別(2n)"] = even_df["種別"]
    data["値(2n)"] = even_df["値"]

    data[AMP_COL] = odd_df["値"] - even_df["値"]
    data[DUR_COL] = (even_df["dt"] - odd_df["dt"]).dt.total_seconds().round(3)

    return pd.DataFrame(data)


def style_negative_amplitude(val: object) -> str:
    """振幅が負のときに赤文字・太字にする（背景色は変更しない）"""
    if isinstance(val, (int, float)) and not pd.isna(val) and val < 0:
        return "color: #ff4b4b; font-weight: bold;"
    return ""


def calc_cv(std_val: float, mean_val: float) -> float | None:
    """変動係数 = (標準偏差 / 平均値) * 100 を返す（平均値が0の場合は None）"""
    if pd.isna(mean_val) or mean_val == 0:
        return None
    return float((std_val / mean_val) * 100.0)


def calc_rri(cv_amp: float | None, cv_dur: float | None) -> float | None:
    """RRI = log10(振幅の変動係数 * 時刻幅の変動係数) を返す"""
    if cv_amp is None or cv_dur is None:
        return None
    product = cv_amp * cv_dur
    if product <= 0:
        return None
    return float(math.log10(product))


# --- メイン処理 ---
uploaded_file = st.file_uploader("CSVファイルをアップロードしてください", type=["csv"])
if uploaded_file is None:
    st.info("CSVファイルをアップロードすると、10分おきのグラフとペア一覧表が表示されます。")
    st.stop()

try:
    loaded_df = decode_csv(uploaded_file.getvalue())
    loaded_df["dt"] = build_timestamp(loaded_df)
    loaded_df["値"] = pd.to_numeric(loaded_df["値"], errors="coerce")
    df = loaded_df.dropna(subset=["dt", "値"]).sort_values("dt").reset_index(drop=True)
except Exception as e:
    st.error(f"ファイルの読み込み・時刻変換に失敗しました: {e}")
    st.stop()

if df.empty:
    st.warning("描画できる有効なデータがありません。")
    st.stop()

# 1. 10分おきのグラフを縦一列に描画
df_binned = df.copy()
df_binned["bin_10m"] = df_binned["dt"].dt.floor("10min")
groups = list(df_binned.groupby("bin_10m", sort=True))

st.caption(f"全 {len(groups)} 個の10分ブロックを縦一列で表示中（赤丸：極大値 / 青丸：極小値）。")

for bin_start, block_df in groups:
    block_df = block_df.reset_index(drop=True)
    bin_end = bin_start + pd.Timedelta(minutes=10)
    n_max = int((block_df.get("種別") == "極大値").sum()) if "種別" in block_df.columns else 0
    n_min = int((block_df.get("種別") == "極小値").sum()) if "種別" in block_df.columns else 0

    title = f"{bin_start.strftime('%H:%M')}〜{bin_end.strftime('%H:%M')} （極大:{n_max} / 極小:{n_min}）"
    fig = build_block_figure(block_df, title=title)
    st.plotly_chart(
        fig,
        use_container_width=True,
        key=f"chart_10m_v_{bin_start.strftime('%Y%m%d_%H%M')}",
    )

# 2. グラフの下に統計指標とペア一覧表を表示
st.divider()
st.subheader("ペアごとの振幅・時刻幅一覧表（2n-1番目 と 2n番目）")

pair_table = build_pair_table(df)
if pair_table.empty:
    st.warning("ペアを作成できるだけのデータ件数がありません（2件以上必要です）。")
else:
    amp_mean = pair_table[AMP_COL].mean()
    amp_std = pair_table[AMP_COL].std()
    amp_cv = calc_cv(amp_std, amp_mean)

    dur_mean = pair_table[DUR_COL].mean()
    dur_std = pair_table[DUR_COL].std()
    dur_cv = calc_cv(dur_std, dur_mean)

    rri = calc_rri(amp_cv, dur_cv)

    r1_c1, r1_c2, r1_c3 = st.columns(3)
    r1_c1.metric("振幅の平均値", f"{amp_mean:.2f}")
    r1_c2.metric("振幅の標準偏差", f"{amp_std:.2f}")
    r1_c3.metric("振幅の変動係数", f"{amp_cv:.2f}%" if amp_cv is not None else "算出不可（平均0）")

    r2_c1, r2_c2, r2_c3 = st.columns(3)
    r2_c1.metric("時刻幅の平均値", f"{dur_mean:.3f} 秒")
    r2_c2.metric("時刻幅の標準偏差", f"{dur_std:.3f} 秒")
    r2_c3.metric("時刻幅の変動係数", f"{dur_cv:.2f}%" if dur_cv is not None else "算出不可（平均0）")

    st.metric(
        "RRI [log10(振幅CV × 時刻幅CV)]",
        f"{rri:.4f}" if rri is not None else "算出不可",
    )

    neg_count = int((pair_table[AMP_COL] < 0).sum())
    if len(df) % 2 == 1:
        st.caption(
            f"全 {len(df)} 件のうち、先頭 {len(pair_table) * 2} 件から {len(pair_table)} ペアを作成しました"
            f"（末尾の奇数1件はペア対象外／振幅マイナスのペア: {neg_count} 件）。"
        )
    else:
        st.caption(
            f"全 {len(df)} 件から {len(pair_table)} ペアを作成しました"
            f"（振幅マイナスのペア: {neg_count} 件）。"
        )

    # 20行表示用の高さ（ヘッダー約38px + 20行×35px = 738px）
    table_height_20_rows = 38 + 20 * 35
    styled_table = pair_table.style.map(style_negative_amplitude, subset=[AMP_COL])
    st.dataframe(
        styled_table,
        use_container_width=True,
        hide_index=True,
        height=table_height_20_rows,
    )

    csv_out = pair_table.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label="一覧表をCSVでダウンロード",
        data=csv_out,
        file_name="extrema_pairs_amplitude_duration.csv",
        mime="text/csv",
    )
