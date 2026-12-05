import sys
import DataHandling as dh
import CreateVisualData as create
import PredictionModels as model

def interface(team_df, player_df, match_df):

    print("'q' = QUIT")
    print("'1-9' = SELECT\n")

    while(True):
        print(
            "CHOOSE AN OPTION:\n",
            "1.TEAM\n",
            "2.PLAYER\n",
            "3.MATCH\n",
            "4.MODELS\n"
        )

        selection = input("Select option: ")

        match selection: 
            case "1": 
                print("TEAM CHOSEN")
                team_interface(team_df)
            case "2":
                print("PLAYER CHOSEN")
                # the player views only show the current season
                player_interface(player_df[player_df['season'] == dh.CURRENT_SEASON])
            case "3":
                print("MATCH CHOSEN")
                match_interface(match_df)
            case "4":
                print("MODELS CHOSEN")
                model_interface(player_df)
            case "q":
                  sys.exit()
            case _:
                print("Invalid Input")

def team_interface(team_df):
    while(True):
        print(
            "CHOOSE AN OPTION:\n",
            "1. SHOW ELO RANKINGS\n",
            "2. Xg per GW\n",
            "9. BACK TO MAIN MENU\n",
            "q. QUIT\n"
        )  

        selection = input("Select Option: ")

        match selection:
            case "1":
                print("Option 1")
                create.show_elo_rankings(team_df, dh.current_gw)
            case "2":  
                create.stats_per_gw(team_df, dh.current_gw)
            case "9":
                break
            case "q":
                sys.exit()
            case _:
                print("Invalid Input")

def player_interface(player_df):
    # seperate the player dataset by position
    keepers_df = player_df.loc[player_df['position'] == 'Goalkeeper', dh.attributes_keepers]
    defenders_df = player_df.loc[player_df['position'] == 'Defender', dh.attributes_def_mid]
    midfield_df = player_df.loc[player_df['position'] == 'Midfielder', dh.attributes_def_mid]
    forward_df = player_df.loc[player_df['position'] == 'Forward', dh.attributes_outfield] 

    while(True):
        print(
            "CHOOSE AN OPTION:\n",
            "1. Xg vs Xa SCATTERPLOT\n",
            "2. SHOW VALUABLE PLAYERS\n",
            "9. BACK TO MAIN MENU\n"
        )  

        selection = input("Select Option: ")

        match selection:
            case "1":
                create.xg_xa_player_plot(forward_df)   
                create.xg_xa_player_plot(midfield_df)
                create.xg_xa_player_plot(defenders_df)
            case "2":
                print("Forwards")
                create.list_valuable_players(forward_df, dh.current_gw)
                print("Midfielders")
                create.list_valuable_players(midfield_df, dh.current_gw)
                print("Defenders")
                create.list_valuable_players(defenders_df, dh.current_gw)
                print("Keeprs")
                create.list_valuable_players(keepers_df, dh.current_gw)
            case "9":
                break
            case "q":
                sys.exit()
            case _:
                print("Invalid Input")

def match_interface(match_df):
    while(True):
        print(
            "CHOOSE AN OPTION:\n",
            "1. OPTION 1\n",
            "9. BACK TO MAIN MENU\n"
        )  

        selection = input("Select Option: ")

        match selection:
            case "1":
                print("Option 1")
            case "9":
                break
            case "q":
                sys.exit()
            case _:
                print("Invalid Input")

def model_interface(player_df):
    # drop rows with missing target_next_points values
    player_df = player_df.dropna(subset=['target_next_points'])

    # seperate the player dataset by position
    keepers_df = player_df.loc[player_df['position'] == 'Goalkeeper', dh.attributes_keepers]
    defenders_df = player_df.loc[player_df['position'] == 'Defender', dh.attributes_def_mid]
    midfield_df = player_df.loc[player_df['position'] == 'Midfielder', dh.attributes_def_mid]
    forward_df = player_df.loc[player_df['position'] == 'Forward', dh.attributes_outfield]

    while(True):
        print(
            "CHOOSE AN OPTION:\n",
            "1. RUN MODELS: RANDOM FOREST AND XGBOOST\n",
            "9. BACK TO MAIN MENU\n"
        )  

        selection = input("Select Option: ")

        match selection:
            case "1":
                # TESTING PREDICTION MODELS
                positions = [
                    ('Keeper', keepers_df),
                    ('Defender', defenders_df),
                    ('Midfield', midfield_df),
                    ('Attacker', forward_df),
                ]

                for name, df in positions:
                    print('=============================================')
                    print(f'{name} Predictions:\n')
                    print('Random Forest:')
                    model.random_forest(df)
                    print('\nXGBoost:')
                    model.xgboost(df)
            case "9":
                break
            case "q":
                sys.exit()
            case _:
                print("Invalid Input")