from pathlib import Path
import json
import pandas as pd
from src.data_processing import DataProcessor
import numpy as np



def test_time_conversion():
    # 1. Use absolute path relative to THIS test file
    # This goes up to root, then into data/test/
    base_path = Path(__file__).parent.parent 
    test_file = base_path / "data" / "test" / "test_matchday.json"
    
    if not test_file.exists():
        # Professionals use pytest.fail to stop the test with a clear message
        import pytest
        pytest.fail(f"Test data missing at {test_file}. Run your fetcher script first.")

    with open(test_file, 'r', encoding='utf-8') as f:
        raw_json = json.load(f)
        if isinstance(raw_json, dict):
            raw_json = [raw_json]

    # 2. Instantiate
    processor = DataProcessor()
    
    # 3. Run processing
    df_raw = processor._raw_to_data(raw_json)
    
    # Double check the column exists before calling the method
    assert 'matchDateTime' in df_raw.columns, "JSON structure is missing 'matchDateTime' key"
    
    df_with_time = processor._extract_time(df_raw)

    # 4. Print the results for visual inspection
    print("\n" + "="*50)
    print("PROCESSED TIME FEATURES")
    print("="*50)
    # Select original column and the new trig columns to compare them
    output_cols = ['matchDateTime', 'hour_sin', 'hour_cos', 'month_sin', 'month_cos']
    # .head() ensures we don't spam the console if the file is large
    print(df_with_time[output_cols].head()) 
    print("="*50 + "\n")

    # Assertions (The 'Check' part of the test)
    assert not df_with_time['hour_sin'].isna().all(), "hour_sin should not be all NaN"
    assert 'month_sin' in df_with_time.columns

    pass

def test_extract_targets():
    processor = DataProcessor()

    base_path = Path(__file__).parent.parent 
    test_file = base_path / "data" / "test" / "test_matchday.json"
    
    if not test_file.exists():
        # Professionals use pytest.fail to stop the test with a clear message
        import pytest
        pytest.fail(f"Test data missing at {test_file}. Run your fetcher script first.")

    with open(test_file, 'r', encoding='utf-8') as f:
        raw_json = json.load(f)
        if isinstance(raw_json, dict):
            raw_json = [raw_json]

    
    df_raw = processor._raw_to_data(raw_json)
    # Run the function
    df_result = processor._extract_targets(df_raw)
    
    # 3. Visual check in terminal (requires -s flag)
    print("\n--- TARGET EXTRACTION TEST ---")
    print(df_result[['home_goals', 'away_goals']])

    pass

def test_standings_calculation():
    # 1. Setup
    processor = DataProcessor()
    base_path = Path(__file__).parent.parent 
    test_file = base_path / "data" / "test" / "test_season.json"
    
    with open(test_file, 'r', encoding='utf-8') as f:
        raw_json = json.load(f)
        if isinstance(raw_json, dict): raw_json = [raw_json]

    # 2. Get the base match data
    df_raw = processor._raw_to_data(raw_json)
    df_with_scores = processor._extract_targets(df_raw) # Get our home_goals/away_goals

    # 3. Run your new standings function
    long_df = processor._calculate_standings(df_with_scores)

    # 4. Professional Inspection Print
    print("\n" + "="*80)
    print(f"{'TEAM':<25} | {'MD':<3} | {'GF':<3} | {'GA':<3} | {'PTS_BEFORE':<10} | {'GD_BEFORE'}")
    print("-"*80)
    
    # We sort by matchday so we see the "Timeline" of the league
    display_df = long_df.sort_values(['matchday', 'prev_points'], ascending=[True, False])
    
    for _, row in display_df.iterrows():
        print(f"{row['team']:<25} | {row['matchday']:<3.0f} | "
              f"{row['goals_for']:<3.0f} | {row['goals_against']:<3.0f} | "
              f"{row['prev_points']:<10.0f} | {row['prev_g/d']:.0f}")
    print("="*80 + "\n")

    # 5. Assertions
    assert not long_df.empty
    assert 'prev_points' in long_df.columns
    # On Matchday 1, everyone should have 0 points before the game
    md1 = long_df[long_df['matchday'] == 1]
    assert (md1['prev_points'] == 0).all()