import pandas as pd
import akshare as ak
import datetime
import time
import re
from concurrent.futures import ThreadPoolExecutor, as_completed


def get_recent_trade_date():
    """获取最近的交易日（基于新浪财经交易日历）"""
    try:
        cal = ak.tool_trade_date_hist_sina()
        cal['trade_date'] = pd.to_datetime(cal['trade_date'])
        today = pd.Timestamp.now().normalize()
        last_trade = cal[cal['trade_date'] <= today]['trade_date'].max()
        return last_trade.strftime('%Y-%m-%d')
    except Exception as e:
        print(f'获取交易日历失败: {e}，使用昨日作为替代')
        return (datetime.date.today() - datetime.timedelta(days=1)).strftime('%Y-%m-%d')


def get_report_period():
    """
    根据当前日期自动确定最新的财报期
    财报披露规则：
      - 一季报：4月
      - 半年报：7-8月
      - 三季报：10月
      - 年报：1-4月（上一年度）
    """
    today = datetime.date.today()
    year, month = today.year, today.month

    if month in [1, 2, 3]:
        # 1-3月：使用上一年三季报
        period = f"{year - 1}0930"
        label = f"{year - 1}年三季报"
    elif month == 4:
        # 4月：年报密集披露期，使用上一年年报
        period = f"{year - 1}1231"
        label = f"{year - 1}年年报"
    elif month in [5, 6]:
        # 5-6月：一季报已披露完毕
        period = f"{year}0331"
        label = f"{year}年一季报"
    elif month in [7, 8]:
        # 7-8月：半年报披露期
        period = f"{year}0630"
        label = f"{year}年半年报"
    elif month in [9, 10]:
        # 9-10月：三季报披露期
        period = f"{year}0930"
        label = f"{year}年三季报"
    else:  # 11, 12
        # 11-12月：三季报已披露完毕
        period = f"{year}0930"
        label = f"{year}年三季报"

    return period, label


def code_to_symbol(code: str) -> str:
    """将6位股票代码转换为 akshare 新浪接口的 symbol 格式"""
    code = str(code).strip().zfill(6)
    if code.startswith('6') or code.startswith('5'):
        return f"sh{code}"
    else:
        return f"sz{code}"


def fetch_stock_hist(symbol: str, start_date: str, max_retry: int = 3):
    """
    带重试机制的新浪历史行情获取
    返回 DataFrame 或 None
    """
    for attempt in range(max_retry):
        try:
            df = ak.stock_zh_a_daily(symbol=symbol, start_date=start_date)
            if df is not None and not df.empty:
                return df
        except Exception:
            pass
        time.sleep(0.5 * (attempt + 1))
    return None


def calc_rs_and_metrics(code_list, end_date, min_days=200):
    """
    批量获取历史数据并计算：
      - 当前收盘价
      - 流通市值（亿元）
      - 250日最高价
      - 距新高距离
      - RS评分所需的各周期涨幅
      - 停牌标记
    返回 dict: {code: {metrics}}
    """
    # 计算起始日期：为确保拿到至少 252 个交易日，往前推 400 个自然日
    end_dt = pd.to_datetime(end_date)
    start_dt = end_dt - pd.Timedelta(days=400)
    start_date_str = start_dt.strftime('%Y%m%d')

    results = {}
    total = len(code_list)
    completed = 0

    def worker(code):
        symbol = code_to_symbol(code)
        df = fetch_stock_hist(symbol, start_date_str)
        if df is None or df.empty:
            return code, None

        df['date'] = pd.to_datetime(df['date'])
        # 只保留 end_date 及之前的数据
        df = df[df['date'] <= end_date].copy()
        if len(df) < min_days:
            return code, None

        latest = df.iloc[-1]
        curr_price = float(latest['close'])
        curr_volume = float(latest['volume'])
        latest_date = latest['date']

        # 停牌判断：最新日期不是最近交易日 或 成交量为 0
        is_suspended = (latest_date.strftime('%Y-%m-%d') != end_date) or (curr_volume <= 0)
        if is_suspended:
            return code, None

        # 市值估算（流通市值 = 收盘价 * outstanding_share / 1e8 亿元）
        outstanding = float(latest['outstanding_share'])
        mkt_cap = curr_price * outstanding / 1e8

        # 250日最高价（取最近250条记录，约一年的交易日）
        recent_250 = df.tail(250)
        high_250 = float(recent_250['high'].max())
        dist_to_high = round(curr_price / high_250, 4) if high_250 > 0 else 0

        # RS 计算：需要 63, 126, 189, 252 个交易日前的收盘价
        # 注意：这里按 DataFrame 的行索引来取（去除节假日后的交易日）
        prices = df['close'].values
        n = len(prices)
        r1 = prices[-1] / prices[-min(63, n)]
        r2 = prices[-1] / prices[-min(126, n)]
        r3 = prices[-1] / prices[-min(189, n)]
        r4 = prices[-1] / prices[0]
        weighted = (r1 * 0.4) + (r2 * 0.2) + (r3 * 0.2) + (r4 * 0.2)

        return code, {
            'curr_price': round(curr_price, 2),
            'mkt_cap': round(mkt_cap, 2),
            'high_250': round(high_250, 2),
            'dist_to_high': dist_to_high,
            'rs_raw': weighted,
        }

    print(f"开始并发获取 {total} 只股票的历史数据（约需几分钟）...")
    with ThreadPoolExecutor(max_workers=10) as executor:
        futures = {executor.submit(worker, c): c for c in code_list}
        for future in as_completed(futures):
            code, data = future.result()
            if data is not None:
                results[code] = data
            completed += 1
            if completed % 50 == 0 or completed == total:
                print(f"  进度: {completed}/{total} ({len(results)} 只成功)")

    return results


def filter_canslim_ultimate():
    today = datetime.date.today()
    context_date = today.strftime('%Y-%m-%d')
    print(f"--- 正在执行 CAN SLIM 终极选股 (日期: {context_date}) ---")

    # 1. 获取最近交易日
    recent_trade_date = get_recent_trade_date()
    print(f"最近交易日: {recent_trade_date}")

    # 2. 确定财报期并获取财务数据
    report_period, report_label = get_report_period()
    print(f"使用财报期: {report_period} ({report_label})")

    try:
        df_base = ak.stock_yjbb_em(date=report_period)
    except Exception as e:
        print(f"获取业绩报表失败: {e}")
        return pd.DataFrame(), context_date

    if df_base is None or df_base.empty:
        print("业绩报表为空")
        return pd.DataFrame(), context_date

    # 重命名列以便统一处理
    df_base = df_base.rename(columns={
        '净利润-同比增长': '净利润同比增长',
        '营业总收入-同比增长': '营收同比增长',
    })

    # 3. 筛选 A 股（排除 B 股、新三板等）
    df_base = df_base[df_base['股票代码'].astype(str).str.match(r'^[036]\d{5}$')].copy()

    # 4. 过滤 ST（从股票名称判断）
    df_base = df_base[~df_base['股票简称'].astype(str).str.contains('ST', na=False)].copy()

    # 5. 初步财务筛选：利润增速 > 25%，营收增速 > 20%
    df_base = df_base[
        (df_base['净利润同比增长'] > 25) &
        (df_base['营收同比增长'] > 20)
    ].copy()

    if df_base.empty:
        print(f"截止 {context_date}，未发现业绩爆发（利润+营收双增）的股票。")
        return pd.DataFrame(), context_date

    print(f"财务双增初步筛选: {len(df_base)} 只")

    # 6. 获取历史数据并计算 RS / 市值 / 距新高距离
    initial_list = df_base['股票代码'].astype(str).tolist()
    hist_dict = calc_rs_and_metrics(initial_list, recent_trade_date)

    if not hist_dict:
        print("获取历史行情数据失败，无可用股票。")
        return pd.DataFrame(), context_date

    # 7. 市值过滤（> 50 亿）
    filtered_codes = [
        c for c, d in hist_dict.items()
        if d['mkt_cap'] > 50
    ]

    if not filtered_codes:
        print("未发现流通市值 > 50 亿且业绩双增的股票。")
        return pd.DataFrame(), context_date

    print(f"市值>50亿筛选后: {len(filtered_codes)} 只")

    # 8. 计算 RS 排名（百分位）
    rs_values = {c: hist_dict[c]['rs_raw'] for c in filtered_codes}
    rs_series = pd.Series(rs_values)
    rs_rank = rs_series.rank(pct=True) * 99  # 0~99 分

    # 9. 组装结果表
    result = df_base[df_base['股票代码'].astype(str).isin(filtered_codes)].copy()
    result['股票名称'] = result['股票简称']
    result['当日股价'] = result['股票代码'].astype(str).map(lambda c: hist_dict.get(c, {}).get('curr_price'))
    result['流通市值(亿)'] = result['股票代码'].astype(str).map(lambda c: hist_dict.get(c, {}).get('mkt_cap'))
    result['RS评分'] = result['股票代码'].astype(str).map(rs_rank).apply(lambda x: round(x, 2) if pd.notna(x) else None)
    result['距新高距离'] = result['股票代码'].astype(str).map(lambda c: hist_dict.get(c, {}).get('dist_to_high'))

    # 计算近似 PE / PB（基于当期财报，非严格 TTM）
    result['PE(当期)'] = result.apply(
        lambda row: round(row['当日股价'] / float(row['每股收益']), 2)
        if pd.notna(row.get('每股收益')) and float(row['每股收益']) > 0 else None,
        axis=1
    )
    result['PB'] = result.apply(
        lambda row: round(row['当日股价'] / float(row['每股净资产']), 2)
        if pd.notna(row.get('每股净资产')) and float(row['每股净资产']) > 0 else None,
        axis=1
    )

    # 财报类型标签
    result['财报类型'] = report_label

    # 行业（使用业绩报表中的行业分类）
    result['行业'] = result['所处行业']

    # 10. 最终筛选：RS > 80，距新高 15% 以内（距新高距离 > 0.85）
    final_df = result[
        (result['RS评分'] > 80) &
        (result['距新高距离'] > 0.85)
    ].copy()

    if final_df.empty:
        print(f"今日 ({context_date}) 未发现符合双重增长及 RS 强度标准的个股。")
        return pd.DataFrame(), context_date

    # 按利润增速降序
    final_df = final_df.sort_values(by='净利润同比增长', ascending=False)

    # 重命名列以对齐原策略输出
    final_df = final_df.rename(columns={
        '股票代码': '股票代码',
        '净利润同比增长': '利润增速%',
        '营收同比增长': '营收增速%',
    })

    # 整理列序
    cols = [
        '股票代码', '股票名称', '当日股价', '利润增速%', '营收增速%',
        'RS评分', '行业', 'PE(当期)', 'PB', '流通市值(亿)',
        '距新高距离', '财报类型'
    ]
    final_df = final_df[[c for c in cols if c in final_df.columns]]

    return final_df, context_date


# --- 运行并保存 ---
if __name__ == '__main__':
    try:
        final_results, run_date = filter_canslim_ultimate()

        if not final_results.empty:
            file_name = f"欧奈尔体系分析-{run_date}.csv"
            final_results.to_csv(file_name, index=False, encoding='utf_8_sig')

            print(f"\n筛选成功！共选出 {len(final_results)} 只“营收+利润”双爆发个股。")
            print(f"数据已导出至: {file_name}")
            print("\n前10名预览:")
            print(final_results.head(10).to_string(index=False))
        else:
            print(f"今日 ({run_date}) 未发现符合双重增长及 RS 强度标准的个股。")
    except Exception as e:
        print(f"程序运行出错: {e}")
        import traceback
        traceback.print_exc()
