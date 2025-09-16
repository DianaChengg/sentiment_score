import os
import pandas as pd

def merge_data():
    # 1. 读取各个 CSV 文件
    up_down_path = '../data/raw/up_down_stats.csv'
    board_counts_path = '../data/raw/board_counts.csv'
    total_volumn_path = '../data/raw/total_volumn.csv'

    # 确保文件存在
    if not all(os.path.exists(path) for path in [up_down_path, board_counts_path, total_volumn_path]):
        print("请检查 CSV 文件路径是否正确。")
        return
    df_up_down = pd.read_csv(up_down_path)
    df_board_counts = pd.read_csv(board_counts_path)
    df_total_volumn = pd.read_csv(total_volumn_path)
    df_total_volumn = df_total_volumn[['日期', '成交额_diff']].rename(columns={'成交额_diff': 'total_vol_diff'})

    merged_df = pd.merge(
        df_up_down, df_total_volumn,
        on='日期',
        how='outer'  # outer 保留左右两边所有日期
    )

    merged_df = pd.merge(
        merged_df, df_board_counts,
        on='日期',
        how='outer'
    )
    merged_df.sort_values(by='日期', inplace=True)
    merged_df = merged_df.iloc[3:, :].reset_index(drop=True)
    output_path = '../data/processed/X_raw.csv'
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    merged_df.to_csv(output_path, index=False, encoding='utf-8-sig')

    print(merged_df.head())

if __name__ == '__main__':
  
    merge_data()
