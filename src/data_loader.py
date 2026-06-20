import pandas as pd


def load_train():

    return pd.read_csv(
        'data/train.csv'
    )


def load_test():

    return pd.read_csv(
        'data/test.csv'
    )