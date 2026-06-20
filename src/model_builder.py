from keras.models import Sequential

from keras.layers import Embedding

from keras.layers import Bidirectional

from keras.layers import LSTM

from keras.layers import Dense

from keras.layers import Dropout

from src.config import *


def create_model():

    model = Sequential()

    model.add(

        Embedding(

            MAX_WORDS,

            EMBEDDING_DIM,

            input_length=MAX_LENGTH
        )
    )

    model.add(

        Bidirectional(

            LSTM(LSTM_UNITS)
        )
    )

    model.add(

        Dropout(0.5)
    )

    model.add(

        Dense(

            64,

            activation='relu'
        )
    )

    model.add(

        Dense(

            1,

            activation='sigmoid'
        )
    )

    model.compile(

        optimizer='adam',

        loss='binary_crossentropy',

        metrics=['accuracy']
    )

    return model