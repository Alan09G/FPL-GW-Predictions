import sys
import DataHandling as dh
import CreateVisualData as create

def interface(team_df, player_df, match_df):
    # seperate the player dataset by position
    keepers_df = player_df.loc[player_df['position'] == 'Goalkeeper', dh.attributes_keepers]
    defenders_df = player_df.loc[player_df['position'] == 'Defender', dh.attributes_def_mid]
    midfield_df = player_df.loc[player_df['position'] == 'Midfielder', dh.attributes_def_mid]
    forward_df = player_df.loc[player_df['position'] == 'Forward', dh.attributes_outfield] 

    print("'q' = QUIT")
    print("'1-9' = SELECT")

    while(True):
        print(
            "1.TEAM",
            "2.PLAYER",
            "3.MATCH",
            "4.MODELS"
        )

        selection = input("Select option")

        match selection: 
            case "1": 
                print("TEAM CHOSEN")
            case "2":
                print("PLAYER CHOSEN")
            case "3":
                print("MATCH CHOSEN")
            case "4":
                print("MODELS CHOSEN")    
            case "q":
                  sys.exit()
            case _:
                print("Invalid Input")

def team_interface():
    while(True):
        print(
            "1. SHOW ELO RANKINGS",
            "2. Xg per GW"
        )  

        selection = input("Select Option")

        match selection:
            case "1":
                print("Option 1")
                create.show_elo_rankings(team_df, dh.current_gw)
            case "2":  
                create.stats_per_gw(team_df, dh.current_gw)
            case "q":
                sys.exit()
            case _:
                print("Invalid Input")

def player_interface():
    while(True):
        print(
            "1. Xg vs Xa SCATTERPLOT",
            "2. SHOW VALUABLE PLAYERS"
        )  

        selection = input("Select Option")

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
            case "q":
                sys.exit()
            case _:
                print("Invalid Input")

def match_interface():
    while(True):
        print(
            "1. OPTION 1"
        )  

        selection = input("Select Option")

        match selection:
            case "1":
                print("Option 1")
            case "q":
                sys.exit()
            case _:
                print("Invalid Input")

def model_interface():
    while(True):
        print(
            "1. OPTION 1"
        )  

        selection = input("Select Option")

        match selection:
            case "1":
                print("Working on it")
                # TESTING PREDICTION MODELS
                """
                # drop rows with missing target_next_points values
                player_df.dropna(subset=['target_next_points'], inplace=True)

                print('Keeper Predictions changing: \n')
                print('Random Forest: \n', model.random_forest(keepers_df))
                print('XGBoost: \n', model.xgboost(keepers_df))

                print('============================================')

                print('Defender Predictions: \n')
                print("Random Forest: \n", model.random_forest(defenders_df))
                print('XGBoost: \n', model.xgboost(defenders_df))

                print('=============================================')
                print('Mid Field Predictions: \n')
                print('Random Forest: \n', model.random_forest(midfield_df))
                print('XGBoost: \n', model.xgboost(midfield_df))

                print('=============================================')
                print('Attacker Predictions: \n')
                print('Random Forest: \n', model.random_forest(forward_df))
                print('XGBoost: \n', model.xgboost(forward_df))
                """
            case "q":
                sys.exit()
            case _:
                print("Invalid Input")