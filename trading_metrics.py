"""
Trading Metrics Calculator
A module for calculating trading performance metrics with proper validation and error handling.
"""

import pandas as pd
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import json
import re
from pathlib import Path
import os


class TradingMetricsCalculator:
    """
    A class to calculate various trading performance metrics correctly.
    """
    
    def __init__(self, risk_rate_percent: float = 5.0):
        """
        Initialize the calculator with default risk parameters.
        
        Args:
            risk_rate_percent (float): Risk rate as a percentage (e.g., 5.0 for 5%)
        """
        self.risk_rate_percent = risk_rate_percent
        self.risk_rate_decimal = risk_rate_percent / 100.0
    
    def calculate_profit_rate(self, 
                            entry_price: float, 
                            exit_price: float, 
                            position_type: str,
                            risk_reward_ratio: float = 2.0) -> float:
        """
        Calculate profit rate for a trade with proper risk management.
        
        Args:
            entry_price (float): Entry price of the trade
            exit_price (float): Exit price of the trade
            position_type (str): 'LONG' or 'SHORT'
            risk_reward_ratio (float): Risk-reward ratio for capping
            
        Returns:
            float: Profit rate as a percentage
        """
        if entry_price <= 0:
            raise ValueError("Entry price must be positive")
        
        position_type = position_type.upper()
        if position_type not in ['LONG', 'SHORT']:
            raise ValueError("Position type must be 'LONG' or 'SHORT'")
        
        # Calculate basic profit rate
        if position_type == 'LONG':
            profit_rate = (exit_price - entry_price) / entry_price
        else:  # SHORT
            profit_rate = (entry_price - exit_price) / entry_price
        
        # Apply risk management caps
        max_profit = self.risk_rate_decimal * risk_reward_ratio
        max_loss = -self.risk_rate_decimal
        
        # Cap the profit rate within risk management bounds
        profit_rate = min(profit_rate, max_profit)
        profit_rate = max(profit_rate, max_loss)
        
        return profit_rate * 100  # Return as percentage
    
    def calculate_best_worst_rates(self, 
                                 entry_price: float,
                                 future_high: float,
                                 future_low: float,
                                 position_type: str,
                                 risk_reward_ratio: float = 2.0) -> Tuple[float, float]:
        """
        Calculate best-case profit and worst-case loss rates.
        
        Args:
            entry_price (float): Entry price
            future_high (float): Maximum high in the period
            future_low (float): Minimum low in the period
            position_type (str): 'LONG' or 'SHORT'
            risk_reward_ratio (float): Risk-reward ratio for capping
            
        Returns:
            Tuple[float, float]: (best_profit_rate, worst_loss_rate) as percentages
        """
        position_type = position_type.upper()
        
        if position_type == 'LONG':
            # For long: best case is selling at high, worst case is selling at low
            best_profit_rate = (future_high - entry_price) / entry_price
            worst_loss_rate = (future_low - entry_price) / entry_price
        else:  # SHORT
            # For short: best case is buying back at low, worst case is buying back at high
            best_profit_rate = (entry_price - future_low) / entry_price
            worst_loss_rate = (entry_price - future_high) / entry_price
        
        # Apply risk management caps
        max_profit = self.risk_rate_decimal * risk_reward_ratio
        max_loss = -self.risk_rate_decimal
        
        best_profit_rate = min(best_profit_rate, max_profit)
        worst_loss_rate = max(worst_loss_rate, max_loss)
        
        return best_profit_rate * 100, worst_loss_rate * 100
    
    def calculate_accuracy(self, correct_predictions: int, total_predictions: int) -> float:
        """
        Calculate accuracy rate.
        
        Args:
            correct_predictions (int): Number of correct predictions
            total_predictions (int): Total number of predictions
            
        Returns:
            float: Accuracy as a decimal (0.0 to 1.0)
        """
        if total_predictions <= 0:
            return 0.0
        return correct_predictions / total_predictions
    


class TradingMetricsAggregator:
    """
    A class to aggregate trading metrics across multiple trades/periods.
    """
    
    def __init__(self):
        """Initialize the aggregator with empty metrics."""
        self.reset()
    
    def reset(self):
        """Reset all accumulated metrics."""
        self.metrics = {
            'total_trades': 0,
            'total_accuracy': 0.0,
            'total_profit_rate': 0.0,
            'total_best_profit_rate': 0.0,
            'total_worst_loss_rate': 0.0,
            'total_roc_conservative': 0.0,
            'total_roc_aggressive': 0.0,
        }
    
    def add_trade_result(self, result: Dict[str, float]):
        """
        Add a single trade result to the aggregation.
        
        Args:
            result (Dict[str, float]): Dictionary containing trade metrics
        """
        required_keys = ['accuracy', 'profit_rate', 'best_profit_rate', 
                        'worst_loss_rate']
        
        for key in required_keys:
            if key not in result:
                raise ValueError(f"Missing required key: {key}")
        
        self.metrics['total_trades'] += 1
        self.metrics['total_accuracy'] += result['accuracy']
        self.metrics['total_profit_rate'] += result['profit_rate']
        self.metrics['total_best_profit_rate'] += result['best_profit_rate']
        self.metrics['total_worst_loss_rate'] += result['worst_loss_rate']
        
        # Optional ROC metrics
        if 'simulated_roc_con' in result:
            self.metrics['total_roc_conservative'] += result['simulated_roc_con']
        if 'simulated_roc_agg' in result:
            self.metrics['total_roc_aggressive'] += result['simulated_roc_agg']
    
    def get_averages(self) -> Dict[str, float]:
        """
        Calculate and return average metrics.
        
        Returns:
            Dict[str, float]: Dictionary of average metrics
        """
        if self.metrics['total_trades'] == 0:
            return {
                'avg_accuracy_rate': 0.0,
                'avg_profit_rate': 0.0,
                'avg_best_profit_rate': 0.0,
                'avg_worst_loss_rate': 0.0,
                'avg_roc_conservative': 0.0,
                'avg_roc_aggressive': 0.0,
                'total_trades': 0
            }
        
        total = self.metrics['total_trades']
        averages = {
            'avg_accuracy_rate': (self.metrics['total_accuracy'] / total) * 100,
            'avg_profit_rate': self.metrics['total_profit_rate'] / total,
            'avg_best_profit_rate': self.metrics['total_best_profit_rate'] / total,
            'avg_worst_loss_rate': self.metrics['total_worst_loss_rate'] / total,
            'avg_roc_conservative': self.metrics['total_roc_conservative'] / total,
            'avg_roc_aggressive': self.metrics['total_roc_aggressive'] / total,
            'total_trades': total
        }
        
        return averages
    
    def format_summary_string(self) -> str:
        """
        Generate a formatted summary string of all average metrics.
        
        Returns:
            str: Formatted summary string
        """
        averages = self.get_averages()
        
        if averages['total_trades'] == 0:
            return "No trades processed."
        
        summary = f"""
Trading Performance Summary
==========================
Total Trades Processed: {averages['total_trades']}

Accuracy Metrics:
- Average Accuracy Rate: {averages['avg_accuracy_rate']:.2f}%

Profit/Loss Metrics:
- Average Profit Rate: {averages['avg_profit_rate']:.3f}%
- Average Best Profit Rate: {averages['avg_best_profit_rate']:.3f}%
- Average Worst Loss Rate: {averages['avg_worst_loss_rate']:.3f}%

ROC Metrics:
- Average Conservative ROC: {averages['avg_roc_conservative']:.3f}%
- Average Aggressive ROC: {averages['avg_roc_aggressive']:.3f}%

LaTeX Table Format:
{averages['avg_accuracy_rate']:.1f} & {averages['avg_profit_rate']:.3f} & {averages['avg_best_profit_rate']:.3f} & {averages['avg_worst_loss_rate']:.3f} & {averages['avg_roc_conservative']:.3f}
"""
        return summary.strip()


def verify_trade_with_correct_metrics(data: Dict, df: pd.DataFrame, 
                                    calculator: TradingMetricsCalculator) -> Dict[str, float]:
    """
    Verify a trade decision with corrected profit rate calculations.
    
    Args:
        data (Dict): Trade decision data containing 'decision' and 'risk_reward_ratio'
        df (pd.DataFrame): OHLC data
        calculator (TradingMetricsCalculator): Metrics calculator instance
        
    Returns:
        Dict[str, float]: Corrected trade metrics
    """
    llm_choice = data['decision'].upper()
    risk_reward_ratio = float(data['risk_reward_ratio'])
    
    # Get price data
    entry_price = df["Close"].iloc[-4]  # Entry price
    exit_price = df["Close"].iloc[-1]   # Exit price (last close)
    
    # Calculate future extremes for best/worst case analysis
    future_high = df['High'].iloc[-3:].max()
    future_low = df['Low'].iloc[-3:].min()
    
    # Calculate corrected profit rate
    print(f"DEBUG: Entry price: {entry_price}, Exit price: {exit_price}, Position: {llm_choice}")
    profit_rate = calculator.calculate_profit_rate(
        entry_price, exit_price, llm_choice, risk_reward_ratio
    )
    print(f"DEBUG: Raw profit rate: {profit_rate}%")
    
    # Calculate best/worst case rates
    best_profit_rate, worst_loss_rate = calculator.calculate_best_worst_rates(
        entry_price, future_high, future_low, llm_choice, risk_reward_ratio
    )
    
    # Calculate accuracy (simplified version - you might want to enhance this)
    correct_predictions = 0
    total_predictions = 3
    
    for i in range(3, 0, -1):
        verify_close = df["Close"].iloc[-i]
        if verify_close > entry_price:
            true_direction = "LONG"
        elif verify_close < entry_price:
            true_direction = "SHORT"
        else:
            continue  # Skip flat markets
        
        if llm_choice == true_direction:
            correct_predictions += 1
    
    accuracy = calculator.calculate_accuracy(correct_predictions, total_predictions)
    
    return {
        'accuracy': accuracy,
        'profit_rate': profit_rate,
        'best_profit_rate': best_profit_rate,
        'worst_loss_rate': worst_loss_rate,
        'simulated_roc_con': 0.0,  # Placeholder - implement if needed
        'simulated_roc_agg': 0.0,  # Placeholder - implement if needed
    }


class OutputFileProcessor:
    """
    A class to process output files and extract trading decisions with corresponding data files.
    """
    
    def __init__(self, calculator: TradingMetricsCalculator):
        """
        Initialize the processor with a metrics calculator.
        
        Args:
            calculator (TradingMetricsCalculator): Calculator instance for metrics
        """
        self.calculator = calculator
        self.aggregator = TradingMetricsAggregator()
    
    def extract_json_from_output(self, output_content: str) -> List[Dict]:
        """
        Extract JSON decision data from output file content.
        
        Args:
            output_content (str): Content of the output file
            
        Returns:
            List[Dict]: List of extracted JSON decision objects
        """
        json_objects = []
        
        # Pattern to find JSON blocks in the output
        json_pattern = r'Result JSON:\s*\{[^}]*\}'
        matches = re.findall(json_pattern, output_content, re.DOTALL)
        
        for match in matches:
            # Extract just the JSON part
            json_start = match.find('{')
            json_str = match[json_start:]
            
            try:
                # Clean up the JSON string
                json_str = re.sub(r'\s+', ' ', json_str)  # Normalize whitespace
                json_obj = json.loads(json_str)
                json_objects.append(json_obj)
            except json.JSONDecodeError as e:
                print(f"Warning: Failed to parse JSON: {json_str[:100]}... Error: {e}")
                continue
        
        return json_objects
    
    def extract_file_info_from_output(self, output_content: str) -> List[Dict]:
        """
        Extract processing file information from output content.
        
        Args:
            output_content (str): Content of the output file
            
        Returns:
            List[Dict]: List of file processing information
        """
        file_info = []
        
        # Pattern to find "Processing file:" entries
        processing_pattern = r'Processing file: ([^\s]+\.csv)(?: with Index (\d+))?'
        matches = re.findall(processing_pattern, output_content)
        
        for match in matches:
            filename = match[0]
            index = int(match[1]) if match[1] else 0
            file_info.append({
                'filename': filename,
                'index': index
            })
        
        return file_info
    
    def find_data_file_path(self, filename: str, data_root: str = "data") -> Optional[Path]:
        """
        Find the full path to a data file based on its filename.
        
        Args:
            filename (str): Name of the CSV file (e.g., "QQQ_4h_1.csv")
            data_root (str): Root directory for data files
            
        Returns:
            Optional[Path]: Full path to the data file, or None if not found
        """
        data_root_path = Path(data_root)
        
        # Extract symbol and timeframe from filename
        parts = filename.split('_')
        if len(parts) < 3:
            return None
        
        symbol = parts[0].lower()
        timeframe = parts[1]
        
        # Try different possible paths
        possible_paths = [
            data_root_path / symbol / filename,
            data_root_path / timeframe / symbol / filename,
            data_root_path / filename,
        ]
        
        for path in possible_paths:
            if path.exists():
                return path
        
        return None
    
    def process_single_decision(self, decision_data: Dict, file_info: Dict, 
                              data_root: str = "data") -> Optional[Dict[str, float]]:
        """
        Process a single trading decision and calculate metrics.
        
        Args:
            decision_data (Dict): JSON decision data
            file_info (Dict): File processing information
            data_root (str): Root directory for data files
            
        Returns:
            Optional[Dict[str, float]]: Calculated metrics or None if processing fails
        """
        # Find the data file
        data_file_path = self.find_data_file_path(file_info['filename'], data_root)
        if not data_file_path:
            print(f"Warning: Could not find data file for {file_info['filename']}")
            return None
        
        try:
            # Load the data file
            df = pd.read_csv(data_file_path)
            

            total_needed = 49
            
            if total_needed > len(df):
                print(f"Warning: Not enough data in {file_info['filename']}")
                print(f"  Need {total_needed} rows, but file has {len(df)} rows")
                return None
            
            df_verify = df.tail(49)
            # Calculate metrics using the corrected verification function
            metrics = verify_trade_with_correct_metrics(
                decision_data, df_verify, self.calculator
            )
            
            return metrics
            
        except Exception as e:
            print(f"Error processing {file_info['filename']}: {e}")
            return None
    
    def process_output_file(self, output_file_path: str, data_root: str = "data") -> Dict[str, float]:
        """
        Process an entire output file and calculate aggregate metrics.
        
        Args:
            output_file_path (str): Path to the output file
            data_root (str): Root directory for data files
            
        Returns:
            Dict[str, float]: Aggregate metrics for all decisions in the file
        """
        output_path = Path(output_file_path)
        if not output_path.exists():
            raise FileNotFoundError(f"Output file not found: {output_file_path}")
        
        # Read the output file
        with open(output_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Extract JSON decisions and file information
        json_decisions = self.extract_json_from_output(content)
        file_infos = self.extract_file_info_from_output(content)
        
        print(f"Found {len(json_decisions)} JSON decisions and {len(file_infos)} file entries")
        
        # Reset aggregator for this file
        self.aggregator.reset()
        
        # Process each decision
        processed_count = 0
        for i, (decision, file_info) in enumerate(zip(json_decisions, file_infos)):
            print(f"Processing decision {i+1}/{len(json_decisions)}: {file_info['filename']}")
            
            metrics = self.process_single_decision(decision, file_info, data_root)
            if metrics:
                self.aggregator.add_trade_result(metrics)
                processed_count += 1
        
        print(f"Successfully processed {processed_count}/{len(json_decisions)} decisions")
        
        # Return aggregate results
        return self.aggregator.get_averages()
    
    def process_multiple_output_files(self, output_directory: str, 
                                    file_pattern: str = "*_predict3.txt",
                                    data_root: str = "data") -> Dict[str, Dict[str, float]]:
        """
        Process multiple output files in a directory.
        
        Args:
            output_directory (str): Directory containing output files
            file_pattern (str): Glob pattern for output files
            data_root (str): Root directory for data files
            
        Returns:
            Dict[str, Dict[str, float]]: Results keyed by filename
        """
        output_dir = Path(output_directory)
        if not output_dir.exists():
            raise FileNotFoundError(f"Output directory not found: {output_directory}")
        
        results = {}
        
        for output_file in output_dir.glob(file_pattern):
            print(f"\n{'='*50}")
            print(f"Processing output file: {output_file.name}")
            print(f"{'='*50}")
            
            try:
                file_results = self.process_output_file(str(output_file), data_root)
                results[output_file.name] = file_results
                
                # Print summary for this file
                print(f"\nSummary for {output_file.name}:")
                print(self.aggregator.format_summary_string())
                
            except Exception as e:
                print(f"Error processing {output_file.name}: {e}")
                results[output_file.name] = None
        
        return results


# Example usage and testing functions
def test_calculator():
    """Test the trading metrics calculator with sample data."""
    calculator = TradingMetricsCalculator(risk_rate_percent=5.0)
    
    # Test profit rate calculation
    profit_rate = calculator.calculate_profit_rate(100.0, 105.0, 'LONG', 2.0)
    print(f"Long profit rate (100 -> 105): {profit_rate:.2f}%")
    
    profit_rate = calculator.calculate_profit_rate(100.0, 95.0, 'SHORT', 2.0)
    print(f"Short profit rate (100 -> 95): {profit_rate:.2f}%")
    
    # Test aggregator
    aggregator = TradingMetricsAggregator()
    
    # Add sample results
    sample_results = [
        {'accuracy': 0.67, 'max_accuracy': 0.67, 'profit_rate': 3.2, 
         'best_profit_rate': 8.5, 'worst_loss_rate': -2.1},
        {'accuracy': 0.33, 'max_accuracy': 0.67, 'profit_rate': -1.8, 
         'best_profit_rate': 5.2, 'worst_loss_rate': -4.9},
    ]
    
    for result in sample_results:
        aggregator.add_trade_result(result)
    
    print("\n" + aggregator.format_summary_string())


def test_output_processor():
    """Test the output file processor with real data."""
    calculator = TradingMetricsCalculator(risk_rate_percent=5.0)
    processor = OutputFileProcessor(calculator)
    
    # Test with a single output file
    try:
        results = processor.process_output_file("present/QQQ_4h_predict3.txt", "data")
        print("Test results:")
        print(processor.aggregator.format_summary_string())
    except Exception as e:
        print(f"Test failed: {e}")


def process_output_directory(output_dir: str, data_root: str = "data"):
    """
    Convenience function to process an entire output directory.
    
    Args:
        output_dir (str): Path to output directory
        data_root (str): Root directory for data files
    """
    calculator = TradingMetricsCalculator(risk_rate_percent=5.0)
    processor = OutputFileProcessor(calculator)
    
    results = processor.process_multiple_output_files(output_dir, "*_predict3.txt", data_root)
    
    # Print overall summary
    print(f"\n{'='*60}")
    print("OVERALL SUMMARY")
    print(f"{'='*60}")
    
    for filename, result in results.items():
        if result:
            print(f"\n{filename}:")
            print(f"  Avg Accuracy: {result['avg_accuracy_rate']:.2f}%")
            print(f"  Avg Profit Rate: {result['avg_profit_rate']:.3f}%")
            print(f"  Total Trades: {result['total_trades']}")
        else:
            print(f"\n{filename}: Processing failed")
    
    return results


if __name__ == "__main__":
    # Run basic tests
    print("Testing calculator...")
    test_calculator()
    
    print("\n" + "="*60)
    print("Testing output processor...")
    test_output_processor()
