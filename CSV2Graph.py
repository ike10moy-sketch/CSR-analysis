import io
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="呼吸波形 任意分割＆グラフ別CSV出力", layout="wide"
)

st.title("口鼻呼吸データ 分割グラフ（グラフ別CSV書き出し・範囲選択対応）")
st.markdown(
    "横軸を実際の時刻として指定した分割幅（分単位）ごとの波形を表示します。"
    "各グラフの直下からその分割グラフ分のCSVをダウンロードでき、マウスドラッグで範囲選択すると選択区間のCSVも書き出せます。"
)


@st.cache_data(show_spinner="CSVデータを読み込み中...")
def load_csv_data(file_bytes: bytes):
  df = None
  for enc in ["cp932", "shift_jis", "utf-8-sig", "utf-8"]:
    try:
      df = pd.read_csv(io.BytesIO(file_bytes), encoding=enc)
      break
    except Exception:
      continue

  if df is None:
    return (
        None,
        "ファイルの読み込みに失敗しました。エンコーディングを確認してください。",
    )

  required_cols = {"時", "分", "秒", "秒以下", "値"}
  if not required_cols.issubset(df.columns):
    return (
        None,
        "CSVファイルに必要なカラム（'時', '分', '秒', '秒以下', '値'）が揃っていません。",
    )

  df = df.copy()
  df["値"] = pd.to_numeric(df["値"], errors="coerce")
  df = df.dropna(subset=["値"]).reset_index(drop=True)

  # 1行目の時刻を基準にした絶対秒数を計算し、24時跨ぎも連続したdatetimeを作成
  start_h = df.loc[0, "時"]
  start_m = df.loc[0, "分"]
  start_s = df.loc[0, "秒"]
  start_sub = df.loc[0, "秒以下"]

  start_total_sec = (
      float(start_h) * 3600
      + float(start_m) * 60
      + float(start_s)
      + float(start_sub)
  )
  total_seconds = np.arange(len(df), dtype=float) * 0.08
  absolute_seconds = start_total_sec + total_seconds

  base_date = pd.to_datetime("2026-01-01 00:00:00")
  df["datetime"] = base_date + pd.to_timedelta(absolute_seconds, unit="s")

  return df, None


def extract_selected_range(selection_state, fallback_df: pd.DataFrame):
  """Plotlyの選択状態から (start_dt, end_dt) を取り出す"""
  if not selection_state:
    return None, None

  box_list = selection_state.get("box") or []
  if box_list:
    xs = []
    for b in box_list:
      bx = b.get("x")
      if bx and len(bx) >= 2:
        xs.extend([pd.to_datetime(bx[0]), pd.to_datetime(bx[1])])
    if len(xs) >= 2:
      return min(xs), max(xs)

  points = selection_state.get("points") or []
  point_indices = [p.get("point_index") for p in points if "point_index" in p]
  valid_indices = [
      i for i in point_indices if isinstance(i, int) and 0 <= i < len(fallback_df)
  ]
  if valid_indices:
    selected_times = fallback_df["datetime"].iloc[valid_indices]
    return selected_times.min(), selected_times.max()

  return None, None


uploaded_file = st.file_uploader(
    "CSVファイルを選択してください", type=["csv"]
)

if uploaded_file is not None:
  df, err_msg = load_csv_data(uploaded_file.getvalue())

  if err_msg is not None:
    st.error(err_msg)
  else:
    st.success(f"ファイルの読み込みに成功しました！（総行数: {len(df):,}行）")

    min_dt = df["datetime"].iloc[0]
    max_dt = df["datetime"].iloc[-1]

    st.subheader("表示設定")
    st.markdown(
        f"データ全体の時刻範囲: **{min_dt.strftime('%Y-%m-%d %H:%M:%S')}** 〜"
        f" **{max_dt.strftime('%Y-%m-%d %H:%M:%S')}**"
    )

    cfg_col1, cfg_col2 = st.columns(2)
    with cfg_col1:
      split_minutes = st.number_input(
          "グラフの分割幅（分）",
          min_value=1,
          max_value=720,
          value=30,
          step=5,
      )
    with cfg_col2:
      sampling_rate = st.slider(
          "表示間隔（サンプリングステップ: 1にすると全データ表示）",
          min_value=1,
          max_value=20,
          value=2,
      )

    # グラフ描画の開始時刻指定（日付またぎにも対応）
    st.markdown("**グラフ描画の開始時刻**")
    date_options = sorted(df["datetime"].dt.date.unique())
    date_labels = {
        d: f"{d.strftime('%Y-%m-%d')}（{i+1}日目）"
        for i, d in enumerate(date_options)
    }

    t_col1, t_col2, t_col3, t_col4 = st.columns(4)
    with t_col1:
      plot_day = st.selectbox(
          "開始日",
          options=date_options,
          format_func=lambda d: date_labels[d],
          index=0,
          key="plot_start_day",
      )
    with t_col2:
      plot_hour = st.number_input(
          "開始 時",
          min_value=0,
          max_value=23,
          value=int(min_dt.hour),
          step=1,
          key="plot_start_hour",
      )
    with t_col3:
      plot_minute = st.number_input(
          "開始 分",
          min_value=0,
          max_value=59,
          value=int(min_dt.minute),
          step=1,
          key="plot_start_minute",
      )
    with t_col4:
      plot_second = st.number_input(
          "開始 秒",
          min_value=0,
          max_value=59,
          value=int(min_dt.second),
          step=1,
          key="plot_start_second",
      )

    requested_start_dt = pd.Timestamp(
        year=plot_day.year,
        month=plot_day.month,
        day=plot_day.day,
        hour=int(plot_hour),
        minute=int(plot_minute),
        second=int(plot_second),
    )

    if requested_start_dt > max_dt:
      st.warning(
          "指定された開始時刻がデータの終了時刻を超えています。"
          " 開始時刻を前倒しして調整してください。"
      )
      plot_df = df.iloc[0:0]
    else:
      effective_start_dt = max(requested_start_dt, min_dt)
      plot_df = df[df["datetime"] >= effective_start_dt].reset_index(drop=True)

    if len(plot_df) > 0:
      chunk_sec = int(split_minutes) * 60
      rows_per_chunk = max(1, int(chunk_sec / 0.08))
      total_plot_rows = len(plot_df)
      num_chunks = (total_plot_rows + rows_per_chunk - 1) // rows_per_chunk

      st.info(
          f"描画開始時刻: **{plot_df['datetime'].iloc[0].strftime('%H:%M:%S')}**"
          f" 〜 ｜ **{num_chunks}個のグラフ**（{int(split_minutes)}分ごと）に分割して表示します。"
      )

      for c in range(num_chunks):
        start_idx = c * rows_per_chunk
        end_idx = min((c + 1) * rows_per_chunk, total_plot_rows)

        # CSV書き出し用は表示ステップで間引く前の元データから取得
        raw_chunk_df = plot_df.iloc[start_idx:end_idx].drop(
            columns=["datetime"]
        )
        chunk_df = plot_df.iloc[start_idx:end_idx:sampling_rate].reset_index(
            drop=True
        )
        if len(chunk_df) == 0 or len(raw_chunk_df) == 0:
          continue

        chunk_start_time = chunk_df["datetime"].iloc[0].strftime("%H:%M:%S")
        chunk_end_time = chunk_df["datetime"].iloc[-1].strftime("%H:%M:%S")
        file_start_str = plot_df["datetime"].iloc[start_idx].strftime("%H%M%S")
        file_end_str = (
            plot_df["datetime"].iloc[end_idx - 1].strftime("%H%M%S")
        )

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=chunk_df["datetime"],
                y=chunk_df["値"],
                mode="lines",
                name=f"チャンク {c+1}",
                line=dict(width=1),
            )
        )

        fig.update_layout(
            title=(
                f"[{c+1}/{num_chunks}] ({int(split_minutes)}分枠) 時間帯:"
                f" {chunk_start_time} 〜 {chunk_end_time}"
            ),
            xaxis_title="時刻",
            yaxis_title="値",
            height=250,
            margin=dict(l=40, r=40, t=40, b=40),
            dragmode="select",
        )
        fig.update_xaxes(tickformat="%H:%M:%S")

        event = st.plotly_chart(
            fig,
            use_container_width=True,
            key=f"chunk_chart_{int(split_minutes)}_{effective_start_dt.isoformat()}_{c}",
            on_select="rerun",
            selection_mode=["box", "points"],
        )

        # 分割グラフごとの区間情報とCSVダウンロードボタン
        chunk_info_col, chunk_btn_col = st.columns(
            [3, 1], vertical_alignment="center"
        )
        with chunk_info_col:
          st.caption(
              f"分割枠 [{c+1}/{num_chunks}]（{chunk_start_time} 〜"
              f" {chunk_end_time}）｜ データ行数: **{len(raw_chunk_df):,} 行**"
          )
        with chunk_btn_col:
          chunk_csv_bytes = raw_chunk_df.to_csv(index=False).encode("cp932")
          chunk_out_filename = (
              f"chunk_{c+1:02d}_{file_start_str}_to_{file_end_str}.csv"
          )
          st.download_button(
              label="この分割グラフのCSVを書き出す",
              data=chunk_csv_bytes,
              file_name=chunk_out_filename,
              mime="text/csv",
              key=f"download_chunk_csv_{int(split_minutes)}_{effective_start_dt.isoformat()}_{c}",
              use_container_width=True,
          )

        # マウスで範囲選択されている場合のみ、その直下に選択区間と選択区間CSVボタンを表示
        sel_state = event.selection if hasattr(event, "selection") else None
        s_dt, e_dt = extract_selected_range(sel_state, chunk_df)

        if s_dt is not None and e_dt is not None:
          duration_sec = (e_dt - s_dt).total_seconds()
          mask = (df["datetime"] >= s_dt) & (df["datetime"] <= e_dt)
          selected_df = df.loc[mask].drop(columns=["datetime"])
          count_in_range = len(selected_df)

          sel_info_col, sel_btn_col = st.columns(
              [3, 1], vertical_alignment="center"
          )
          with sel_info_col:
            st.success(
                f"選択中の時間区間: **{s_dt.strftime('%H:%M:%S.%f')[:-3]}** 〜"
                f" **{e_dt.strftime('%H:%M:%S.%f')[:-3]}**（区間幅:"
                f" **{duration_sec:.2f} 秒** / 該当データ数:"
                f" **{count_in_range:,} 行**）"
            )
          with sel_btn_col:
            if count_in_range > 0:
              sel_csv_bytes = selected_df.to_csv(index=False).encode("cp932")
              sel_out_filename = (
                  f"selected_{s_dt.strftime('%H%M%S')}_to_{e_dt.strftime('%H%M%S')}.csv"
              )
              st.download_button(
                  label="選択区間のCSVをダウンロード",
                  data=sel_csv_bytes,
                  file_name=sel_out_filename,
                  mime="text/csv",
                  key=f"download_selected_range_csv_{int(split_minutes)}_{effective_start_dt.isoformat()}_{c}",
                  use_container_width=True,
              )

else:
  st.info("上のボタンからCSVファイルをアップロードしてください。")
