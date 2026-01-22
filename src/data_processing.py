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

            'matchDateTime',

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
            't1_5_opponent', 't1_5_opponent_place', 't1_5_opponent_points', 't1_5_g/d', # todo bring back goals scored goals conceded
            't1_4_opponent', 't1_4_opponent_place', 't1_4_opponent_points', 't1_4_g/d', 
            't1_3_opponent', 't1_3_opponent_place', 't1_3_opponent_points', 't1_3_g/d', 
            't1_2_opponent', 't1_2_opponent_place', 't1_2_opponent_points', 't1_2_g/d', 
            't1_1_opponent', 't1_1_opponent_place', 't1_1_opponent_points', 't1_1_g/d', 

            # --- Team 2: Last 5 Games ---
            't2_5_opponent', 't2_5_opponent_place', 't2_5_opponent_points', 't2_5_g/d', 
            't2_4_opponent', 't2_4_opponent_place', 't2_4_opponent_points', 't2_4_g/d', 
            't2_3_opponent', 't2_3_opponent_place', 't2_3_opponent_points', 't2_3_g/d', 
            't2_2_opponent', 't2_2_opponent_place', 't2_2_opponent_points', 't2_2_g/d', 
            't2_1_opponent', 't2_1_opponent_place', 't2_1_opponent_points', 't2_1_g/d', 
            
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

    def process(self, raw_json):

        self.logger.info("Starting full data transformation pipeline...")
        
        df = self._raw_to_data(raw_json)
        
        df = self._extract_targets(df)
        df = self._extract_time(df)
        df = self._add_derby_flag(df)
        
        standings_long = self._calculate_standings(df)
        rest_days_long = self._calculate_days_since_last_match(df)
        
        long_df = standings_long.merge(
            rest_days_long[['team', 'matchDateTime', 'days_since_last_match']],
            on=['team', 'matchDateTime'],
            how='left'
        )
        
        long_df = self._extract_last_n_histories(long_df, n=5)
        
        final_df = self._merge_features(df, long_df)
        
        existing_cols = [c for c in self.final_features if c in final_df.columns]
        
        self.logger.info(f"Transformation complete. Returning {len(existing_cols)} features.")
        return final_df[existing_cols]

    def _calculate_standings(self, df):

        t1_cols = ['matchDateTime', 'group.groupOrderID', 'team1.teamName', 'team2.teamName', 'home_goals', 'away_goals']
        t2_cols = ['matchDateTime', 'group.groupOrderID', 'team2.teamName', 'team1.teamName', 'away_goals', 'home_goals']
        names = ['matchDateTime', 'matchday', 'team', 'opponent','goals_for', 'goals_against']
        long_df = self._create_long_df(df, t1_cols, t2_cols, names)

        long_df['points'] = 0

        long_df.loc[long_df['goals_for'] > long_df['goals_against'], 'points'] = 3
        long_df.loc[long_df['goals_for'] == long_df['goals_against'], 'points'] = 1
        long_df['g/d'] = long_df['goals_for'] - long_df['goals_against']

        long_df['matchDateTime'] = pd.to_datetime(long_df['matchDateTime'])
         
        long_df = long_df.sort_values(['team', 'matchDateTime'])
        long_df['cum_points'] = long_df.groupby('team')['points'].cumsum()
        long_df['cum_g/d'] = long_df.groupby('team')['g/d'].cumsum()

        long_df['prev_points'] = long_df.groupby('team')['cum_points'].shift(1).fillna(0)
        long_df['prev_g/d'] = long_df.groupby('team')['cum_g/d'].shift(1).fillna(0)

        long_df['rank_score'] = long_df['prev_points'] + (long_df['prev_g/d'] / 1000)
        long_df['place'] = long_df.groupby('matchday')['rank_score'].rank(ascending=False, method='min')

        return long_df
                
    def _calculate_days_since_last_match(self, df):

        t1_cols = ['team1.teamName', 'matchDateTime']
        t2_cols = ['team2.teamName', 'matchDateTime']
        names = ['team', 'matchDateTime']
        long_df = self._create_long_df(df, t1_cols, t2_cols, names)

        long_df['matchDateTime'] = pd.to_datetime(long_df['matchDateTime'])

        long_df = long_df.sort_values(['team', 'matchDateTime'])

        long_df['prev_match_date'] = long_df.groupby('team')['matchDateTime'].shift(1)

        long_df['days_since_last_match'] = (long_df['matchDateTime'] - long_df['prev_match_date']).dt.days

        long_df['days_since_last_match'] = long_df['days_since_last_match'].fillna(21)

        return long_df
    
    def _extract_last_n_histories(self, long_df, n):

        long_df = long_df.sort_values(['team', 'matchDateTime'])

        pairings = {
            'opponent': 'opponent',
            'place': 'place', 
            'points': 'points',
            'g/d': 'g/d',
        }

        

        for i in range(0,n):
            for col in pairings:
                column_name = f'last_{i+1}_{col}'
                long_df[column_name] = long_df.groupby('team')[col].shift(i+1)

        return long_df


    def _create_long_df(self, df, t1_cols, t2_cols, names):

        t1 = df[t1_cols].copy()
        t1.columns = names
        t2 = df[t2_cols].copy()
        t2.columns = names

        long_df = pd.concat([t1, t2], ignore_index=True)

        return long_df

    def _add_derby_flag(self, df):
        # to do match team ids
        derbies = [
            {'FC Bayern München', 'FC Augsburg'}, 
            {'Borussia Dortmund', 'FC Schalke 04'}, 
            {'1. FC Köln', 'Bayer 04 Leverkusen', 'Borussia Mönchengladbach'} 
        ]
        
        def check_derby(row):
            t1, t2 = row['team1.teamName'], row['team2.teamName']
            for group in derbies:
                if t1 in group and t2 in group:
                    return 1
            return 0

        df['is_derby'] = df.apply(check_derby, axis=1)
        return df
    
    def _merge_features(self, df, long_df):

        history_cols = [col for col in long_df.columns if 'last_' in col]
        feature_cols = ['team', 'matchDateTime', 'prev_points', 'place', 'days_since_last_match'] + history_cols
        
        df = df.merge(
            long_df[feature_cols],
            left_on=['team1.teamName', 'matchDateTime'],
            right_on=['team', 'matchDateTime'],
            how='left'
        ).rename(columns={
            'prev_points': 't1_points', 
            'place': 't1_place',
            'days_since_last_match': 'days_since_last_match_t1'
        }).drop(columns=['team'])

        df = df.merge(
            long_df[feature_cols],
            left_on=['team2.teamName', 'matchDateTime'],
            right_on=['team', 'matchDateTime'],
            how='left',
            suffixes=('', '_temp_t2')
        ).rename(columns={
            'prev_points': 't2_points', 
            'place': 't2_place',
            'days_since_last_match': 'days_since_last_match_t2'
        }).drop(columns=['team'])

        for col in df.columns:
            if '_temp_t2' in col:
                new_name = col.replace('last_', 't2_').replace('_temp_t2', '')
                df = df.rename(columns={col: new_name})
            elif 'last_' in col:
                new_name = col.replace('last_', 't1_')
                df = df.rename(columns={col: new_name})

        return df
 