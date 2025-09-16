
import efinance as ef
import pandas as pd
import numpy as np
import os
import tushare as ts
import akshare as ak

# Save as Ashares_list.csv
def Ashares_list():

    stock_df = ef.stock.get_realtime_quotes(['沪深A股'])
    Ashares_list = stock_df[~stock_df['股票名称'].str.contains('ST')]
    
    Ashares_list = Ashares_list.replace('-', np.nan)
    Ashares_list.reset_index(drop=True, inplace=True)
    Ashares_list=Ashares_list.dropna(how='any')
    Ashares_list = Ashares_list[['股票代码','股票名称']]
    return Ashares_list

# Save as Ashares_Historical.csv
def fetch_up_down_stats(stock_df, beg,end):
    all_history = []
    for code in stock_df['股票代码']:
        print(f'Fetching {code}')
        df = ef.stock.get_quote_history(code, beg=beg, end=end)
        if df.empty:
            continue
        all_history.append(df)
    all_history_df = pd.concat(all_history, ignore_index=True)
    return all_history_df

def up_down_stats(all_history_df):
    all_history_df['是否涨停'] = all_history_df['涨跌幅'] >= 9.9
    all_history_df['是否跌停'] = all_history_df['涨跌幅'] <= -9.9
    all_history_df['上涨数量'] = all_history_df['涨跌幅'] >0
    all_history_df['下跌数量'] = all_history_df['涨跌幅'] <0
    group = all_history_df.groupby('日期')
    daily_stats = group.agg({
        '是否涨停': 'sum',
        '是否跌停': 'sum',
        '上涨数量': 'sum',
        '下跌数量': 'sum',

    }).rename(columns={
        '是否涨停': '涨停家数',
        '是否跌停': '跌停家数'
    })
    
    daily_stats.reset_index(inplace=True)
    return daily_stats

def total_turnover(csv_path):
    df = pd.read_csv(csv_path)
    df['日期'] = pd.to_datetime(df['日期'])
    df['成交额'] = pd.to_numeric(df['成交额'], errors='coerce')
    total_daily_turnover = df.groupby('日期')['成交额'].sum()
    total_daily_turnover = total_daily_turnover.reset_index()
    total_daily_turnover = total_daily_turnover[['日期', '成交额']]
    total_daily_turnover['成交额_diff'] = total_daily_turnover['成交额'].diff(periods=1)

    return total_daily_turnover

def compute_consecutive_limit_ups(df):

    df['日期'] = pd.to_datetime(df['日期'])
    df = df.sort_values(['股票代码', '日期'])
    df['连续涨停天数'] = 0

    def calc_group(g):
        count = 0
        counts = []
        for is_limit in g['是否涨停']:
            if is_limit:
                count += 1
            else:
                count = 0
            counts.append(count)
        g['连续涨停天数'] = counts
        return g

    df = df.groupby('股票代码', group_keys=False).apply(calc_group)
    df['板数'] = df['连续涨停天数'].apply(lambda x: x if x < 4 else 4)
    return df

def board_counts_by_date(df):
    grouped = df.groupby('日期')['板数'].value_counts().unstack(fill_value=0)
    for col in [1, 2, 3, 4]:
        if col not in grouped.columns:
            grouped[col] = 0
    grouped = grouped[[1, 2, 3, 4]]
    grouped = grouped.rename(columns={
        1: '一板数量',
        2: '二板数量',
        3: '三板数量',
        4: '四板数量'
    })
    grouped.reset_index(inplace=True)
    return grouped



def get_hsgt_moneyflow(start_date, end_date):
    token = 'ba9a210d5dd6184471a7672580e11e4183ac75055e487f4d950ba21a'
    ts.set_token(token)
    pro = ts.pro_api()

    # 调用 moneyflow_hsgt 接口
    df = pro.moneyflow_hsgt(
        start_date=start_date,
        end_date=end_date
    )
    # 按日期排序
    df.sort_values('trade_date', inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def main():
    if not os.path.exists('../data/raw/Ashares_Historical.csv'):
        stock_list_output_path = '../data/raw/Ashares_List.csv'
        A_list = pd.read_csv(stock_list_output_path)
        A_list['股票代码'] = A_list['股票代码'].astype(str)
        A_list['股票代码'] = A_list['股票代码'].str.zfill(6)
        df = fetch_up_down_stats(A_list, beg='20240321', end='20250321')
        output_path = '../data/raw/Ashares_Historical.csv'
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        df.to_csv(output_path)
        print(f"Data saved to {output_path}")

    if not os.path.exists('../data/raw/up_down_stats.csv'):
        df = pd.read_csv("../data/raw/Ashares_Historical.csv")
        up_down= up_down_stats(df)
        output_path = '../data/raw/up_down_stats.csv'
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        up_down.to_csv(output_path)
        print(f"Data saved to {output_path}")

    if not os.path.exists('../data/raw/total_volumn.csv'):
        df = total_turnover("../data/raw/Ashares_Historical.csv")
        output_path = '../data/raw/total_volumn.csv'
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        df.to_csv(output_path)
        print(f"Data saved to {output_path}")
    
    if not os.path.exists('../data/raw/board_counts.csv'):
        df_hist = pd.read_csv('../data/raw/Ashares_Historical.csv')
        df_hist['是否涨停'] = df_hist['涨跌幅'] >= 9.9
        df_hist['是否涨停'] = df_hist['涨跌幅'] >= 9.9
        df_with_board = compute_consecutive_limit_ups(df_hist)
        board_counts = board_counts_by_date(df_with_board)
        output_path = '../data/raw/board_counts.csv'
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        board_counts.to_csv(output_path)
    

    





if __name__ == '__main__':
    main()

