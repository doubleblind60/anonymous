import os
import config
import json, re, pandas as pd
import random
from pathlib import Path
from trading_metrics import TradingMetricsCalculator, TradingMetricsAggregator, verify_trade_with_correct_metrics

# Set your API key securely (or use environment variable)
os.environ["OPENAI_API_KEY"] = config.OPENAI_API_KEY


def verify_corrected(data, df, output_path, calculator):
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

    # Write to files
    with open(output_path, "a", encoding="utf-8") as fd:
        print(out_str)
        fd.write(out_str)

    return metrics


def estimate_random_baseline(file_path, output_path):
    """
    Estimate using random baseline instead of LLM.
    
    Args:
        file_path: Path to the CSV file
        output_path: Path to write output
    
    Returns:
        dict: Results dictionary similar to estimate_LLM
    """
    df = pd.read_csv(file_path)
    # df_slice = df.tail(47).iloc[:-2] #l take 45 samples
    df_slice = df.tail(49).iloc[:-3] # take 45 samples
    
    # ✅ Convert to dict including 'Datetime' for tool input
    df_str = df_slice.to_markdown(index=False) 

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

    
    print("\n------------ Random Baseline Trade Decision --------\n")

    # Use random baseline instead of LLM
    json_str = forecast_random_baseline(timeframe = timeframe)
    start = json_str.find('{')
    end = json_str.rfind('}') + 1  # +1 to include closing brace
    json_str = json_str[start:end]
    try:
        data = json.loads(json_str)
        print("Parsed JSON:", data)
        with open(output_path, "a", encoding="utf-8") as f:
            f.write("\n\nRandom Baseline Result JSON:\n")
            f.write(json.dumps(data, indent=4))
            

        # Initialize calculator with 5% risk rate
        calculator = TradingMetricsCalculator(risk_rate_percent=5.0)
        return verify_corrected(data, df, output_path, calculator)
    except json.JSONDecodeError as e:
        # print("Failed to parse JSON:")
        # print(json_str)
        with open(output_path, "a", encoding="utf-8") as f:
            f.write("Failed to parse JSON:\n")
            f.write(json_str + "\n")
            f.write("Error: " + str(e) + "\n")
        print("Error:", e)


def forecast_random_baseline(timeframe: str):
    """
    Random baseline forecast that generates random predictions.
    
    Args:
        timeframe (str): The timeframe for the forecast
        market_info (str): Market info (not used but kept for compatibility)
    
    Returns:
        str: JSON string with random prediction
    """
    # Random decision: LONG or SHORT
    decision = random.choice(["LONG", "SHORT"])
    
    # Random risk-reward ratio between 1.2 and 1.8
    risk_reward_ratio = round(random.uniform(1.2, 1.8), 2)
    
    # Random justification
    justifications = [
        "Random baseline prediction for benchmark comparison",
        "Randomly selected trading direction",
        "Baseline random choice for performance evaluation",
        "Random decision generated for comparison purposes",
        "Stochastic baseline prediction"
    ]
    justification = random.choice(justifications)
    
    forecast_data = {
        "forecast_horizon": f"Predicting next 3 candlestick ({timeframe})",
        "decision": decision,
        "justification": justification,
        "risk_reward_ratio": risk_reward_ratio
    }
    
    forecast_json = json.dumps(forecast_data, indent=4)
    print("🎲 Random Baseline Output:\n", forecast_json)
    return forecast_json

# 🔧 Example usage
if __name__ == "__main__":
    base_dir_4h = Path("data")
    # base_dir_1h = Path("data/1h")
    model_name = "gpt-4o"  # Or 'gpt-3.5-turbo', 'gpt-4'
    for iteration in range(1):
        # "NQ", 'SPX', "BTC","QQQ", 'DJI', "ES", "CL", "VIX", "DAX"
        for symbol in ["NQ"]:
            base_output_dir = f"output/4h_random/iter_{iteration}/"
            os.makedirs(base_output_dir, exist_ok=True)
            out_dir = base_output_dir + f"{symbol}_4h_predict3.txt"
            # math_dir = base_output_dir + f"{symbol}_4h_predict3_math.txt"

            # Initialize aggregator for corrected calculations
            aggregator = TradingMetricsAggregator()
            
            total = 0

            total_roc_con = 0
            total_roc_agg = 0

            symbol_dir = base_dir_4h / symbol
            for file_path in symbol_dir.glob("*.csv"):
                
                with open(out_dir, "a", encoding="utf-8") as f:
                    f.write(f"\nProcessing file: {file_path.name}\n")

                print(f"\nProcessing file: {file_path.name}\n")
                total += 1
                # result = estimate_LLM(model_name, file_path, out_dir)
                result = estimate_random_baseline(file_path, out_dir)
                
                # Add result to aggregator
                if result is not None:
                    aggregator.add_trade_result(result)
                    print(f"Added result: {result}")
                else:
                    print(f"Warning: No result returned for {file_path.name}")

            # Get corrected averages from aggregator
            averages = aggregator.get_averages()
            print(f"DEBUG: Total trades processed: {averages['total_trades']}")
            print(f"DEBUG: Available keys: {list(averages.keys())}")
            
            # Format output string with corrected calculations
            output_str = ""
            output_str += f"average correct rate is {averages['avg_accuracy_rate']:.2f}%\n"
            output_str += f"average profit rate is {averages['avg_profit_rate']:.3f}%\n"
            output_str += f"average max roc rate is {averages['avg_best_profit_rate']:.3f}%\n"
            output_str += f"average min roc is {averages['avg_worst_loss_rate']:.3f}%\n"
            output_str += f"{averages['avg_accuracy_rate']:.1f} & -- & {averages['avg_profit_rate']:.3f} & {averages['avg_best_profit_rate']:.3f} & {averages['avg_worst_loss_rate']:.3f}"



            print(output_str)
            
            with open(out_dir, "a", encoding="utf-8") as f:
                    f.write(output_str)
