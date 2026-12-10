from pathlib import Path
import pandas as pd
from src.features import add_features

RAW_DIR = Path(__file__).resolve().parents[1] / 'data' / 'raw'
TARGET = 'liquidity_stress_next_30d'

def load_data():
    train = pd.read_csv(RAW_DIR / "Train.csv")
    test = pd.read_csv(RAW_DIR / "Test.csv")

    #split the target from features
    y = train[TARGET]
    x = train.drop(columns=[TARGET, 'ID'])
    x_test = test.drop(columns = 'ID')
    x = add_features(x)
    x_test = add_features(x_test)

    #find the text columns
    cat_cols = x.select_dtypes(include='object').columns.tolist()

    #one hot encode train and test together so they get the same columns
    all_data = pd.concat([x, x_test])
    all_data = pd.get_dummies(all_data, columns=cat_cols, drop_first=True)

    x = all_data.iloc[:len(x)]
    x_test = all_data.iloc[len(x):]

    return x, y, x_test, test["ID"]