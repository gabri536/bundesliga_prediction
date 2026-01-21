import pandas as pd
import numpy as np
import datetime
import logging

class DataProcessor():

    def __init__(self):

        self.logger = logging.getLogger("DataProcessor")
        self.logger.setLevel(logging.INFO)
        
        ch = logging.StreamHandler()
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        ch.setFormatter(formatter)
        self.logger.addHandler(ch)

        fh = logging.FileHandler('processing_errors.log')
        fh.setFormatter(formatter)
        self.logger.addHandler(fh)

        self.raw_features = [
            'team1.teamName', 
            'team2.teamName'
        ]
        
        self.source_for_processing = [
            'matchDateTime',
            'matchResults'
        ]
        
        self.final_features = [
            # --- Identification & Target ---
            'team1.teamName', 'team2.teamName',
            'home_goals', 'away_goals',  # You need these to train!

            # --- Current League Standing ---
            't1_points', 't1_place', 
            't2_points', 't2_place',

            # --- Seasonality & Timing ---
            'month_sin', 'month_cos', 
            'hour_sin', 'hour_cos',
            'days_since_last_match_t1', 'days_since_last_match_t2',

            # --- Team 1: Last 5 Games ---
            't1_5_opponent', 't1_5_opponent_place', 't1_5_opponent_points', 't1_5_goals_scored', 't1_5_goals_conceded',
            't1_4_opponent', 't1_4_opponent_place', 't1_4_opponent_points', 't1_4_goals_scored', 't1_4_goals_conceded',
            't1_3_opponent', 't1_3_opponent_place', 't1_3_opponent_points', 't1_3_goals_scored', 't1_3_goals_conceded',
            't1_2_opponent', 't1_2_opponent_place', 't1_2_opponent_points', 't1_2_goals_scored', 't1_2_goals_conceded',
            't1_1_opponent', 't1_1_opponent_place', 't1_1_opponent_points', 't1_1_goals_scored', 't1_1_goals_conceded',

            # --- Team 2: Last 5 Games ---
            't2_5_opponent', 't2_5_opponent_place', 't2_5_opponent_points', 't2_5_goals_scored', 't2_5_goals_conceded',
            't2_4_opponent', 't2_4_opponent_place', 't2_4_opponent_points', 't2_4_goals_scored', 't2_4_goals_conceded',
            't2_3_opponent', 't2_3_opponent_place', 't2_3_opponent_points', 't2_3_goals_scored', 't2_3_goals_conceded',
            't2_2_opponent', 't2_2_opponent_place', 't2_2_opponent_points', 't2_2_goals_scored', 't2_2_goals_conceded',
            't2_1_opponent', 't2_1_opponent_place', 't2_1_opponent_points', 't2_1_goals_scored', 't2_1_goals_conceded',
            
            # --- Extra Additions ---
            't1_avg_goals_last_5', 't2_avg_goals_last_5', 
            'is_derby' 
        ]

        pass

    def _raw_to_data(self, raw_json):

        data = pd.json_normalize(raw_json)

        return data

    def _extract_team_names(self, data):
        
        return data[self.raw_features]

    def _extract_time(self, df):

        self.logger.info("Starting time feature extraction...")

        df['matchDateTime'] = pd.to_datetime(df['matchDateTime'], errors = 'coerce')

        invalid_rows = df[df['matchDateTime'].isna()]

        if not invalid_rows.empty:
            self.logger.warning(
                f"Found {len(invalid_rows)} rows with invalid dates. "
                f"Indices: {invalid_rows.index.tolist()}"
            )


        valid_mask = df['matchDateTime'].notna()

        for col in ['hour_sin', 'hour_cos', 'month_sin', "month_cos"]:
            df[col] = np.nan

        if valid_mask.any():
            try:
                hours = df.loc[valid_mask, 'matchDateTime'].dt.hour
                minutes = df.loc[valid_mask, 'matchDateTime'].dt.minute
                hour_float = hours + (minutes/60.0)

                df.loc[valid_mask, 'hour_sin'] = np.sin(2 * np.pi * hour_float/24.0)
                df.loc[valid_mask, 'hour_cos'] = np.cos(2 * np.pi * hour_float/24.0)

                months = df.loc[valid_mask, 'matchDateTime'].dt.month
                df.loc[valid_mask, 'month_sin'] = np.sin(2 * np.pi * months / 12.0)
                df.loc[valid_mask, 'month_cos'] = np.cos(2 * np.pi * months / 12.0)

                self.logger.info("Successfully calculated cyclical time features.")
            except Exception as e:
                self.logger.error(f"Failed to calculate time features: {str(e)}")

        return df
    

    def _extract_targets(self, df):

        def get_final_score(results, key):

            for res in results:
                if res.get("resultTypeID") == 2:
                    return res.get(key)
                
            self.logger.warning("Failed to fetch result.")
            return np.nan
        
        df['home_goals'] = df['matchResults'].apply(lambda x: get_final_score(x, 'pointsTeam1'))
        df['away_goals'] = df['matchResults'].apply(lambda x: get_final_score(x, 'pointsTeam2')) 

        invalid_rows = df[(df['home_goals'].isna()) | (df['away_goals'].isna())]

        if not invalid_rows.empty:
            self.logger.warning(
                f"Found {len(invalid_rows)} rows with invalid scores. "
                f"Indices: {invalid_rows.index.tolist()}"
            )

        return df

    def clean_data_frame(self, raw_json):
        
        df = self.raw_to_data(raw_json)

        pass

    def _calculate_standings(self, df):

        t1 = df[['group.groupOrderID', 'team1.teamName', 'home_goals', 'away_goals']]
        t1.columns = ['matchday', 'team', 'goals_for', 'goals_against']
        t2 = df[['group.groupOrderID', 'team2.teamName', 'away_goals', 'home_goals']]
        t2.columns = ['matchday', 'team', 'goals_for', 'goals_against']
        
        long_df = pd.concat([t1,t2], ignore_index=True)

        long_df['points'] = 0

        long_df.loc[long_df['goals_for'] > long_df['goals_against'], 'points'] = 3
        long_df.loc[long_df['goals_for'] == long_df['goals_against'], 'points'] = 1
        long_df['g/d'] = long_df['goals_for'] - long_df['goals_against']
         
        long_df = long_df.sort_values(['team', 'matchday'])
        long_df['cum_points'] = long_df.groupby('team')['points'].cumsum()
        long_df['cum_g/d'] = long_df.groupby('team')['g/d'].cumsum()

        long_df['prev_points'] = long_df.groupby('team')['cum_points'].shift(1).fillna(0)
        long_df['prev_g/d'] = long_df.groupby('team')['cum_g/d'].shift(1).fillna(0)

        long_df['rank_score'] = long_df['prev_points'] + (long_df['prev_g/d'] / 1000)
        long_df['place'] = long_df.groupby('matchday')['rank_score'].rank(ascending=False, method='min')

        return long_df
                
    def _calculate_days_since_last_match(self, df):

        t1 = df[['team1.teamName', 'matchDateTime']]
        t1.columns = ['team', 'time']
        t2 = df[['team2.teamName', 'matchDateTime']]
        t2.columns = ['team', 'time']

        long_df = pd.concat([t1, t2], ignore_index=True)

        long_df['matchDateTime'] = pd.to_datetime(long_df['matchDateTime'])

        long_df = long_df.sort_values(['team', 'matchDateTime'])

        long_df['prev_match_date'] = long_df.groupby('team')['matchDateTime'].shift(1)

        long_df['days_since_last_match'] = (long_df['matchDateTime'] - long_df['prev_match_date']).dt.days

        long_df['days_since_last_match'] = long_df['days_since_last_match'].fillna(21)

        return long_df

