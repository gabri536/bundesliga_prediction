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
            'team1.teamName', 'team2.teamName', #check
            'home_goals', 'away_goals', #check

            # --- Current League Standing ---
            't1_points', 't1_place', 
            't2_points', 't2_place',

            # --- Seasonality & Timing ---
            'month_sin', 'month_cos', 
            'hour_sin', 'hour_cos',
            'days_since_last_match_t1', 'days_since_last_match_t2',

            # --- Team 1: Last 5 Games ---
            't1_5_place', 't1_5_points', 't1_5_scored', 't1_5_conceded', 't1_5_g/d', 't1_5_won',
            't1_4_place', 't1_4_points', 't1_4_scored', 't1_4_conceded', 't1_4_g/d', 't1_4_won',
            't1_3_place', 't1_3_points', 't1_3_scored', 't1_3_conceded', 't1_3_g/d', 't1_3_won',
            't1_2_place', 't1_2_points', 't1_2_scored', 't1_2_conceded', 't1_2_g/d', 't1_2_won',
            't1_1_place', 't1_1_points', 't1_1_scored', 't1_1_conceded', 't1_1_g/d', 't1_1_won',

            # --- Team 1 Opponent: Last 5 Games ---
            't1_5_opponent', 't1_5_opponent_place', 't1_5_opponent_points', 't1_5_opponent_scored', 't1_5_opponent_conceded', 't1_5_opponent_g/d', 't1_5_opponent_won',
            't1_4_opponent', 't1_4_opponent_place', 't1_4_opponent_points', 't1_4_opponent_scored', 't1_4_opponent_conceded', 't1_4_opponent_g/d', 't1_4_opponent_won',
            't1_3_opponent', 't1_3_opponent_place', 't1_3_opponent_points', 't1_3_opponent_scored', 't1_3_opponent_conceded', 't1_3_opponent_g/d', 't1_3_opponent_won',
            't1_2_opponent', 't1_2_opponent_place', 't1_2_opponent_points', 't1_2_opponent_scored', 't1_2_opponent_conceded', 't1_2_opponent_g/d', 't1_2_opponent_won',
            't1_1_opponent', 't1_1_opponent_place', 't1_1_opponent_points', 't1_1_opponent_scored', 't1_1_opponent_conceded', 't1_1_opponent_g/d', 't1_1_opponent_won',
            
            # --- Team 2: Last 5 Games ---
            't2_5_place', 't2_5_points', 't2_5_scored', 't2_5_conceded', 't2_5_g/d', 't2_5_won',
            't2_4_place', 't2_4_points', 't2_4_scored', 't2_4_conceded', 't2_4_g/d', 't2_4_won',
            't2_3_place', 't2_3_points', 't2_3_scored', 't2_3_conceded', 't2_3_g/d', 't2_3_won',
            't2_2_place', 't2_2_points', 't2_2_scored', 't2_2_conceded', 't2_2_g/d', 't2_2_won',
            't2_1_place', 't2_1_points', 't2_1_scored', 't2_1_conceded', 't2_1_g/d', 't2_1_won',

            # --- Team 2 Opponent: Last 5 Games ---
            't2_5_opponent', 't2_5_opponent_place', 't2_5_opponent_points', 't2_5_opponent_scored', 't2_5_opponent_conceded', 't2_5_opponent_g/d', 't2_5_opponent_won',
            't2_4_opponent', 't2_4_opponent_place', 't2_4_opponent_points', 't2_4_opponent_scored', 't2_4_opponent_conceded', 't2_4_opponent_g/d', 't2_4_opponent_won',
            't2_3_opponent', 't2_3_opponent_place', 't2_3_opponent_points', 't2_3_opponent_scored', 't2_3_opponent_conceded', 't2_3_opponent_g/d', 't2_3_opponent_won',
            't2_2_opponent', 't2_2_opponent_place', 't2_2_opponent_points', 't2_2_opponent_scored', 't2_2_opponent_conceded', 't2_2_opponent_g/d', 't2_2_opponent_won',
            't2_1_opponent', 't2_1_opponent_place', 't2_1_opponent_points', 't2_1_opponent_scored', 't2_1_opponent_conceded', 't2_1_opponent_g/d', 't2_1_opponent_won',
            
            # --- Extra Additions ---
            'is_derby' 
        ]

        pass

    def _raw_to_data(self, raw_json):

        data = pd.json_normalize(raw_json)

        return data

    def _extract_team_names(self, data):
        
        return data[self.raw_features]

    def _extract_time(self, df): #check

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
        
        long_df['won'] = (long_df['points'] == 3).astype(int)
        long_df['g/d'] = long_df['goals_for'] - long_df['goals_against']

        long_df['matchDateTime'] = pd.to_datetime(long_df['matchDateTime'])
         
        long_df = long_df.sort_values(['team', 'matchDateTime'])
        long_df['cum_points'] = long_df.groupby('team')['points'].cumsum()
        #long_df['cum_g/d'] = long_df.groupby('team')['g/d'].cumsum()
        long_df['cum_goals_for'] = long_df.groupby('team')['goals_for'].cumsum()
        long_df['cum_goals_against'] = long_df.groupby('team')['goals_against'].cumsum()

        long_df['prev_points'] = long_df.groupby('team')['cum_points'].shift(1).fillna(0)
        #long_df['prev_g/d'] = long_df.groupby('team')['cum_g/d'].shift(1).fillna(0)
        long_df['prev_goals_for'] = long_df.groupby('team')['cum_goals_for'].shift(1).fillna(0)
        long_df['prev_goals_against'] = long_df.groupby('team')['cum_goals_against'].shift(1).fillna(0)

        long_df['prev_g/d'] = long_df['prev_goals_for'] - long_df['prev_goals_against']

        long_df['rank_score'] = long_df['points'] + (long_df['g/d'] / 1000) #check if use prev is necessary
        long_df['place'] = long_df.groupby('matchday')['rank_score'].rank(ascending=False, method='min')

        return long_df
                
    def _calculate_days_since_last_match(self, df): #check

        t1_cols = ['team1.teamName', 'matchDateTime', 'group.groupOrderID']
        t2_cols = ['team2.teamName', 'matchDateTime', 'group.groupOrderID']
        names = ['team', 'matchDateTime', 'matchday']
        long_df = self._create_long_df(df, t1_cols, t2_cols, names)

        long_df['matchDateTime'] = pd.to_datetime(long_df['matchDateTime'])

        long_df = long_df.sort_values(['team', 'matchDateTime'])

        long_df['prev_match_date'] = long_df.groupby('team')['matchDateTime'].shift(1)

        long_df['days_since_last_match'] = (long_df['matchDateTime'] - long_df['prev_match_date']).dt.days

        long_df['days_since_last_match'] = long_df['days_since_last_match'].fillna(21)

        return long_df
    
    def _extract_last_n_histories(self, long_df, n=5):

        long_df = long_df.sort_values(['team', 'matchDateTime'])

        lookup = long_df[[
            'team', 'matchday', 'place', 'cum_points', 
            'goals_for', 'goals_against', 'g/d', 'won'
        ]].copy()
        
        lookup.columns = [
            'lookup_team', 'lookup_matchday', 'opp_place', 'opp_points', 
            'opp_scored', 'opp_conceded', 'opp_g/d', 'opp_won'
        ]

        for i in range(1, n + 1):

            long_df[f'last_{i}_place'] = long_df.groupby('team')['place'].shift(i)
            long_df[f'last_{i}_points'] = long_df.groupby('team')['points'].shift(i)
            long_df[f'last_{i}_scored'] = long_df.groupby('team')['goals_for'].shift(i)
            long_df[f'last_{i}_conceded'] = long_df.groupby('team')['goals_against'].shift(i)
            long_df[f'last_{i}_g/d'] = long_df.groupby('team')['g/d'].shift(i)
            long_df[f'last_{i}_won'] = long_df.groupby('team')['won'].shift(i)

            long_df[f'last_{i}_opponent'] = long_df.groupby('team')['opponent'].shift(i)

            long_df = long_df.merge(
                lookup,
                left_on=[f'last_{i}_opponent', 'matchday'],
                right_on=['lookup_team', 'lookup_matchday'],
                how='left'
            ).drop(columns=['lookup_team', 'lookup_matchday'])

            long_df = long_df.rename(columns={
                'opp_place': f'last_{i}_opponent_place',
                'opp_points': f'last_{i}_opponent_points',
                'opp_scored': f'last_{i}_opponent_scored',
                'opp_conceded': f'last_{i}_opponent_conceded',
                'opp_g/d': f'last_{i}_opponent_g/d',
                'opp_won': f'last_{i}_opponent_won'
            })

        return long_df


    def _create_long_df(self, df, t1_cols, t2_cols, names): #check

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

        history_cols = [col for col in long_df.columns if col.startswith('last_')]
        
        base_stats = ['points', 'place', 'days_since_last_match'] # check for prev
        
        feature_cols = ['team', 'matchDateTime'] + base_stats + history_cols
        
        df = df.merge(
            long_df[feature_cols],
            left_on=['team1.teamName', 'matchDateTime'],
            right_on=['team', 'matchDateTime'],
            how='left'
        ).drop(columns=['team'])

        df = df.merge(
            long_df[feature_cols],
            left_on=['team2.teamName', 'matchDateTime'],
            right_on=['team', 'matchDateTime'],
            how='left',
            suffixes=('_t1', '_t2')
        ).drop(columns=['team'])

        rename_map = {
            'points_t1': 't1_points', #prev
            'place_t1': 't1_place',
            'days_since_last_match_t1': 'days_since_last_match_t1',
            'points_t2': 't2_points', #prev
            'place_t2': 't2_place',
            'days_since_last_match_t2': 'days_since_last_match_t2'
        }

        for col in df.columns:
            if col.startswith('last_'):
                if col.endswith('_t1'):
                    new_name = 't1_' + col.replace('last_', '').replace('_t1', '')
                    rename_map[col] = new_name
                elif col.endswith('_t2'):
                    new_name = 't2_' + col.replace('last_', '').replace('_t2', '')
                    rename_map[col] = new_name
                else:
                    new_name = 't1_' + col.replace('last_', '')
                    rename_map[col] = new_name

        return df.rename(columns=rename_map)