import DataHandling as dh
import CreateVisualData as create
import PredictionModels as model
import UserInterface as ui

#GET PLAYER DATASET
 
player_df = dh.get_player_dataset()

# sort the dataset by id and gw
player_df = player_df.sort_values(['id', 'gw'])
# create target attribute for next gameweek points for each gw
player_df['target_next_points'] = (
    player_df.groupby('id')['event_points'].shift(-1)
)

# Get rolling attributes for each player up to the current gameweek
rolling_features = dh.get_rolling_attributes()
player_df = player_df.merge(rolling_features, on=['id', 'gw'], how='left')

# drop players with less than minutes played threshold 
player_df = player_df[player_df['minutes'] >= (dh.current_gw- 1) * 45] # 45 minutes per gameweek

#fill na values for rolling features with 0
null_columns = ['clean_sheets_per_90', 'goals_conceded_per_90', 'saves_per_90', 'defensive_contribution_per_90']
player_df[null_columns] = player_df[null_columns].fillna(0)

#print(*list(merged_df.columns), sep='\n')
#print(merged_df.info())


#GET MATCH DATASET
match_df = dh.get_match_dataset()

#GET TEAM DATASET
match_df = match_df[dh.attributes_teams]
team_df = dh.get_team_dataset(match_df)

            
ui.interface(team_df, player_df, match_df)