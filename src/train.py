from sklearn.model_selection import train_test_split

from src.config import *


def train_model(

        model,

        X,

        y

):

    X_train, X_val, y_train, y_val = train_test_split(

        X,

        y,

        test_size=TEST_SIZE,

        random_state=RANDOM_STATE

    )

    history = model.fit(

        X_train,

        y_train,

        validation_data=(

            X_val,

            y_val

        ),

        epochs=EPOCHS,

        batch_size=BATCH_SIZE

    )

    model.save(

        'models/toxicity_model.keras'
    )

    return history