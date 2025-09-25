"""
Main entry point for running and evaluating the multi-agent trading system.
Includes simulation, verification, and utility functions for trade analysis.
"""
import os
from langchain.chat_models import init_chat_model
from langchain_core.messages import AnyMessage
from langchain_core.runnables import RunnableConfig
from langgraph.prebuilt.chat_agent_executor import AgentState
from langgraph.prebuilt import create_react_agent
from typing import TypedDict, List
import random
from IPython.display import Image, display
import pandas as pd
from graph_util import TechnicalTools
# from langchain_community.chat_models import ChatOpenAI
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

from langgraph.graph import StateGraph
from langgraph.prebuilt import ToolNode
from agent_state import IndicatorAgentState

import indicator_agent
import decision_agent
from trading_graph import TradingGraph
import re
import json
import config 
from trading_metrics import TradingMetricsCalculator, TradingMetricsAggregator, verify_trade_with_correct_metrics

# setup LLM agent

os.environ["OPENAI_API_KEY"] = config.OPENAI_API_KEY

import pandas as pd
import numpy as np
import json
import talib  # pip install TA-Lib
# or use `import pandas_ta as ta` if TA-Lib fails

def quantize_indicator(value, thresholds):
    """Map a numeric value to LOW, MED, HIGH based on given thresholds."""
    if value < thresholds[0]:
        return "LOW"
    elif value > thresholds[1]:
        return "HIGH"
    else:
        return "MED"

import pandas as pd
import json
import talib


def simulate_exit_ratio(prev_close_price, close, high, low, stop_loss_price, take_profit_price, is_long=True, is_last = False):
    """
    Simulate trade outcome (long or short) and return exit price, reason, and return ratio.

    Args:
        prev_close_price (float): Entry price.
        close (float): Candle close.
        high (float): Candle high.
        low (float): Candle low.
        stop_loss_price (float): Stop-loss level.
        take_profit_price (float): Take-profit level.
        is_long (bool): True for long position, False for short.
        is_last (bool): If this is the last candle in the simulation.

    Returns:
        return_ratio (float): Return ratio for the trade.
    """
    if is_long:
        tp_hit = high >= take_profit_price
        sl_hit = low <= stop_loss_price
    else:
        tp_hit = low <= take_profit_price
        sl_hit = high >= stop_loss_price

    # Conflict case: both hit in same candle
    if tp_hit and sl_hit:
        exit_price = stop_loss_price
        return_ratio_conservative = (
            exit_price / prev_close_price - 1 if is_long 
            else (1 - exit_price / prev_close_price)
        )
        exit_price = take_profit_price
        return_ratio_aggressive = (
            exit_price / prev_close_price - 1 if is_long 
            else (1 - exit_price / prev_close_price)
        )
        return return_ratio_aggressive * 100, return_ratio_conservative * 100
    
    elif sl_hit:
        exit_price = stop_loss_price
    elif tp_hit:
        exit_price = take_profit_price
    else:
        # if not last, hold, if last, sell
        if not is_last:
            return None
        exit_price = close

    # Calculate return ratio depending on long/short
    return_ratio = (
        exit_price / prev_close_price - 1 if is_long 
        else (1 - exit_price / prev_close_price)
    )

    return return_ratio  * 100, return_ratio  * 100


import numpy as np
import json
from sklearn.linear_model import LinearRegression

def linear_regression(kline_data_colwise, forecast_horizon=3, window_size=40, slope_threshold=0.0):
    """
    Generate a rule-based trade decision using linear regression on closing prices.
    Accepts column-wise OHLC dict (initial_state['kline_data'] format).

    Args:
        kline_data_colwise (Dict[str, List]): Dict with keys 'Open', 'High', 'Low', 'Close', 'Datetime'
        forecast_horizon (int): How many future candles to evaluate (default = 3).
        window_size (int): Size of window to compute slope.
        slope_threshold (float): Threshold for deciding LONG or SHORT.

    Returns:
        str: A JSON-formatted string inside braces, as expected by QuantAgent decision parsing.
    """
    # Extract close prices
    close_prices = kline_data_colwise["Close"]

    # Sanity check
    if len(close_prices) < window_size + forecast_horizon:
        raise ValueError(f"Not enough data to make a prediction. Needed {window_size + forecast_horizon}, got {len(close_prices)}")

    # Get the slice used for regression
    recent_closes = close_prices[-(window_size + forecast_horizon):-forecast_horizon]
    X = np.arange(len(recent_closes)).reshape(-1, 1)
    y = np.array(recent_closes).reshape(-1, 1)

    # Fit linear regression
    model = LinearRegression().fit(X, y)
    slope = model.coef_[0][0]

    # Decision logic
    decision = "LONG" if slope > slope_threshold else "SHORT"
    risk_reward_ratio = 1.5 if decision == "LONG" else 1.3  # simple rule
    justification = f"Linear regression slope = {slope:.6f}. Predicted {decision} based on trend direction."

    # QuantAgent-style output
    decision_dict = {
        "forecast_horizon": f"Predicting next {forecast_horizon} candlesticks",
        "decision": decision,
        "justification": justification,
        "risk_reward_ratio": f"{risk_reward_ratio:.2f}"
    }

    return json.dumps(decision_dict, indent=2)



def verify_corrected(data, df, output_path, math_path, calculator):
    """
    Verify trade decision using corrected metrics calculation.
    """
    llm_choice = data['decision'].upper()
    
    # Skip HOLD cases - don't include in averages
    if llm_choice == "HOLD":
        out_str = f"\nDecision: {llm_choice} - Skipped from averages\n"
        with open(output_path, "a", encoding="utf-8") as fd:
            fd.write(out_str)
        return None
    
    # Use the corrected verification function
    metrics = verify_trade_with_correct_metrics(data, df, calculator)
    
    # Format output string for logging
    out_str = ""
    llm_choice = data['decision'].upper()
    risk_reward_ratio = float(data['risk_reward_ratio'])
    data_last_close = df["Close"].iloc[-4]
    
    # Add basic verification info
    correct_count = 0
    total_count = 3
    
    for i in range(3, 0, -1):  # Check -3 to -1
        verify_last_close = df["Close"].iloc[-i]
        out_str += f"\n\n[row {-i}]"
        out_str += f"\nTest Data Last Close: {data_last_close}"
        out_str += f"\nVerify Last Close: {verify_last_close}"

        # Determine true direction
        if verify_last_close > data_last_close:
            true_direction = "LONG"
        elif verify_last_close < data_last_close:
            true_direction = "SHORT"
        else:
            true_direction = "FLAT"

        # Compare with prediction
        if true_direction == "FLAT":
            out_str += "\nMarket was flat — no clear correct decision."
        elif llm_choice == true_direction:
            out_str += f"\n✅ Correct: Model chose {llm_choice}, market moved {true_direction.lower()}."
            correct_count += 1
        else:
            out_str += f"\n❌ Incorrect: Model chose {llm_choice}, but market moved {true_direction.lower()}."
    
    # Add metrics to output
    out_str += f"\n\n📊 Accuracy over last 3 candles: {correct_count}/{total_count} = {metrics['accuracy']:.2%}\n"
    out_str += f"profit rate: {metrics['profit_rate']:.3f}%\n"
    out_str += f"worst loss rate: {metrics['worst_loss_rate']:.3f}%\n"
    out_str += f"best profit rate: {metrics['best_profit_rate']:.3f}%\n"
    out_str += f"Simulated ROC conservative: {metrics['simulated_roc_con']:.3f}%\n"
    out_str += f"Simulated ROC aggressive: {metrics['simulated_roc_agg']:.3f}%\n"

    # Create math string for CSV output
    math_str = f"{metrics['accuracy']},{metrics['profit_rate']},{metrics['worst_loss_rate']},{metrics['best_profit_rate']},{metrics['simulated_roc_con']},{metrics['simulated_roc_agg']}\n"

    # Write to files
    with open(output_path, "a", encoding="utf-8") as fd:
        print(out_str)
        fd.write(out_str)

    with open(math_path, "a", encoding="utf-8") as fd:
        fd.write(math_str)

    return metrics

def estimate_LLM(file_path, output_path, math_path):

    df = pd.read_csv(file_path)
    # df_slice = df.tail(47).iloc[:-2] #l take 45 samples
    df_slice = df.tail(49).iloc[:-3] # take 45 samples
    
    # ✅ Convert to dict including 'Datetime' for tool input
    df_slice_dict = df_slice[["Datetime", "Open", "High", "Low", "Close"]].to_dict(orient="list")
    
    # lens = {k: len(v) for k, v in df_slice_dict.items()}
    # print("Column lengths:", lens)

    # extract time from given csv
    match = re.search(r'_(.*?)_', file_path.name)
    timeframe = "15m"
    if match:
        timeframe = match.group(1)
        if timeframe.endswith('h'):
            timeframe += 'our'
        elif timeframe.endswith('m'):
            timeframe += 'in'
        elif timeframe.endswith('d'):
            timeframe += 'ay'
        print(f"\nTime frame:{timeframe}\n", )
    else:
        print("No time frame found, end early")
        return  
        
    stock_name = (file_path.name.split('_'))[0]
    
    if (stock_name == 'BTC') :
        stock_name = 'Bitcoin'
    elif (stock_name == 'GC'):
        stock_name = 'Gold Futures'
    elif (stock_name == 'NQ'):
        stock_name = 'Nasdaq Futures'
    print("current stock name:" + stock_name + "\n")



    initial_state = {
        "kline_data": df_slice_dict,
        # "kline_verify": df_valid_dict,
        "analysis_results": None,
        "messages": [],
        "time_frame": timeframe,
        "stock_name": stock_name
    }


    final_state = {
    "final_trade_decision": linear_regression(initial_state['kline_data']),
    "decision_prompt": "Rule-based benchmark using linear regression slope."
    }

    print("\n------------ Final Trade Decision --------\n")
    # print(final_state["final_trade_decision"])

    # attempt to parse returned string
    raw_text = final_state["final_trade_decision"]
    prompt = final_state['decision_prompt']
    start = raw_text.find('{')
    end = raw_text.rfind('}') + 1  # +1 to include closing brace
    json_str = raw_text[start:end]
    try:
        data = json.loads(json_str)
        # print("Parsed JSON:", data)
        with open(output_path, "a", encoding="utf-8") as f:
            f.write("\nDecision Prompt:\n")
            f.write(prompt)
            f.write("\n\nResult JSON:\n")
            f.write(json.dumps(data, indent=4))
            

        # Initialize calculator with 5% risk rate
        calculator = TradingMetricsCalculator(risk_rate_percent=5.0)
        return verify_corrected(data, df, output_path, math_path, calculator)
    except json.JSONDecodeError as e:
        # print("Failed to parse JSON:")
        # print(json_str)
        with open(output_path, "a", encoding="utf-8") as f:
            f.write("Failed to parse JSON:\n")
            f.write(json_str + "\n")
            f.write("Error: " + str(e) + "\n")
        print("Error:", e)




# ----------------------------
# Build LangGraph
# ----------------------------
def main():
    # initial set up

    from pathlib import Path
    
    base_dir_1h = Path("data/1h")
    # base_dir_4h = Path("data")
    # 
    for iteration in range(1):
        for symbol in ["DAX"]: #"NQ", 'SPX', "BTC","QQQ", 'DJI', "ES", "CL", "VIX", "DAX"
            # base_output_dir = f"output/4h_linear/"
            base_output_dir = f"output/1h_linear/"
            os.makedirs(base_output_dir, exist_ok=True)
            out_dir = base_output_dir + f"{symbol}_1h_predict3.txt"
            math_dir = base_output_dir + f"{symbol}_1h_predict3_math.txt"

            # Initialize aggregator for corrected calculations
            aggregator = TradingMetricsAggregator()
            
            total = 0

            symbol_dir = base_dir_1h / symbol
            for file_path in symbol_dir.glob("*.csv"):
                
                with open(out_dir, "a", encoding="utf-8") as f:
                    f.write(f"\nProcessing file: {file_path.name}\n")

                print(f"\nProcessing file: {file_path.name}\n")
                total += 1
                result = estimate_LLM(file_path, out_dir, math_dir)
                
                # Add result to aggregator (skip HOLD cases)
                if result is not None:
                    aggregator.add_trade_result(result)
                else:
                    print(f"Skipped HOLD case for {file_path.name}")

            # Get corrected averages from aggregator
            averages = aggregator.get_averages()
            
            # Format output string with corrected calculations
            output_str = ""
            output_str += f"average correct rate is {averages['avg_accuracy_rate']:.2f}%\n"
            output_str += f"average profit rate is {averages['avg_profit_rate']:.3f}%\n"
            output_str += f"average max roc rate is {averages['avg_best_profit_rate']:.3f}%\n"
            output_str += f"average min roc is {averages['avg_worst_loss_rate']:.3f}%\n"
            output_str += f"average conservative ROC is {averages['avg_roc_conservative']:.3f}%\n"
            output_str += f"average aggressive ROC is {averages['avg_roc_aggressive']:.3f}%\n"
            output_str += f"{averages['avg_accuracy_rate']:.1f} & -- & {averages['avg_profit_rate']:.3f} & {averages['avg_best_profit_rate']:.3f} & {averages['avg_worst_loss_rate']:.3f}"

            print(output_str)
            
            with open(out_dir, "a", encoding="utf-8") as f:
                    f.write(output_str)

            with open(math_dir, "a", encoding="utf-8") as f:
                    f.write(output_str)
   




if __name__ == "__main__":
    main()
