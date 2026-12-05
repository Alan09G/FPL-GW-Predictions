import numpy as np
import xgboost as xgb
from sklearn.linear_model import LinearRegression
from sklearn import metrics
from sklearn.metrics import r2_score, accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

drop_cols = ['id', 'season', 'web_name', 'gw', 'event_points', 'target_next_points']

def split_by_gw(data, test_gws=4):
    # Test on the most recent gameweeks of the latest season.
    # Train on everything before that, including all previous seasons.
    data = data[data['gw'] > 1]
    latest = data['season'] == data['season'].max()
    cutoff = data.loc[latest, 'gw'].max() - test_gws
    test_df = data[latest & (data['gw'] > cutoff)]
    train_df = data[~latest | (data['gw'] <= cutoff)]
    return train_df, test_df

# PREDICTION MODELS
def linear_regression(data):
    train_df, test_df = split_by_gw(data)

    scaler = StandardScaler()

    X_train = train_df.drop(columns=drop_cols)
    y_train = train_df['target_next_points']

    X_test = test_df.drop(columns=drop_cols)
    y_test = test_df['target_next_points']

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    lm = LinearRegression()
    lm.fit(X_train_scaled, y_train)

    predictions = lm.predict(X_test_scaled)
    print("MAE:", metrics.mean_absolute_error(y_test, predictions))
    print('MSE:', metrics.mean_squared_error(y_test, predictions))
    print('RMSE:', np.sqrt(metrics.mean_squared_error(y_test, predictions)))

    print('R2 Score: ', r2_score(y_test, predictions))

def decision_tree(data):
    train_df, test_df = split_by_gw(data)

    X_train = train_df.drop(columns=drop_cols)
    y_train = train_df['target_next_points']

    X_test = test_df.drop(columns=drop_cols)
    y_test = test_df['target_next_points']

    clf_gini = DecisionTreeRegressor(criterion='squared_error', max_depth=5, random_state=0)
    clf_gini.fit(X_train, y_train)
    y_pred = clf_gini.predict(X_test)

    print('MAE:', metrics.mean_absolute_error(y_test, y_pred))
    print('RMSE:', np.sqrt(metrics.mean_squared_error(y_test, y_pred)))
    print('R2 Score: ', r2_score(y_test, y_pred))

def random_forest(data):
    train_df, test_df = split_by_gw(data)

    X_train = train_df.drop(columns=drop_cols)
    y_train = train_df['target_next_points']

    X_test = test_df.drop(columns=drop_cols)
    y_test = test_df['target_next_points']

    rfc = RandomForestRegressor(n_estimators=500, max_depth=4, random_state=0, n_jobs=-1)
    rfc.fit(X_train, y_train)

    rfc_pred = rfc.predict(X_test)
    print('MAE:', metrics.mean_absolute_error(y_test, rfc_pred))
    print('MSE:', metrics.mean_squared_error(y_test, rfc_pred))
    print('RMSE:', np.sqrt(metrics.mean_squared_error(y_test, rfc_pred)))
    print('R2 Score: ', r2_score(y_test, rfc_pred))

def xgboost(data):
    train_df, test_df = split_by_gw(data)

    X_train = train_df.drop(columns=drop_cols)
    y_train = train_df['target_next_points']

    X_test = test_df.drop(columns=drop_cols)
    y_test = test_df['target_next_points']

    model = xgb.XGBRegressor(n_estimators=1000, max_depth=6, learning_rate=0.01, random_state=0)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    print('MAE:', metrics.mean_absolute_error(y_test, predictions))
    print('MSE:', metrics.mean_squared_error(y_test, predictions))
    print('RMSE:', np.sqrt(metrics.mean_squared_error(y_test, predictions)))
    print('R2 Score: ', r2_score(y_test, predictions))
