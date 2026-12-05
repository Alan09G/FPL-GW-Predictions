import DataHandling as dh
import CreateVisualData as create
import PredictionModels as model
import UserInterface as ui

#GET PLAYER DATASET
# all seasons (previous + current), see dh.PREVIOUS_SEASONS
player_df = dh.get_all_seasons()


#GET MATCH DATASET
match_df = dh.get_match_dataset()

#GET TEAM DATASET
match_df = match_df[dh.attributes_teams]
team_df = dh.get_team_dataset(match_df)

            
ui.interface(team_df, player_df, match_df)