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

def test_full_pipeline_sanity_check():
    processor = DataProcessor()
    base_path = Path(__file__).parent.parent 
    test_file = base_path / "data" / "test" / "test_season.json"
    
    with open(test_file, 'r', encoding='utf-8') as f:
        raw_json = json.load(f)

    # 1. Run the master process method
    final_df = processor.process(raw_json)

    # 2. Check shape and columns
    print(f"\nFinal Shape: {final_df.shape}")
    print(f"Columns Extracted: {final_df.columns.tolist()[:10]}... and more")

    # 3. VERIFICATION: Look at one team's history
    # We'll pick the first team in the alphabet to keep it consistent
    sample_team = sorted(final_df['team1.teamName'].unique())[0]
    
    # Filter for matches where this team was either Team 1 or Team 2
    team_view = final_df[(final_df['team1.teamName'] == sample_team) | 
                         (final_df['team2.teamName'] == sample_team)].copy()
    
    # Sort by time to see the progression
    team_view['matchDateTime'] = pd.to_datetime(team_view['matchDateTime'], errors='ignore') 
    # Note: If matchDateTime was dropped in process(), use another time marker or skip sort
    
    print(f"\n--- VERIFYING HISTORY FOR: {sample_team} ---")
    cols_to_show = [
        'team1.teamName', 'team2.teamName', 
        't1_place', 't1_points', 
        't1_1_opponent', 't1_1_opponent_points'
    ]
    # Only print columns that actually exist in your final_features
    existing_show_cols = [c for c in cols_to_show if c in final_df.columns]
    print(team_view[existing_show_cols].head(10))

    # 4. Assertions
    assert not final_df.empty, "DataFrame should not be empty"
    #assert 'is_derby' in final_df.columns, "Derby flag missing"
    
    # Check that 'Last 1' columns are mostly filled (except for Matchday 1)
    nan_count = final_df['t1_1_opponent'].isna().sum()
    print(f"\nMissing 'Last 1' Opponents: {nan_count} (Should be roughly the number of teams)")