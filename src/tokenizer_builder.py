import tensorflow as tf

from src.config import MAX_WORDS
from src.config import MAX_LENGTH


def build_vectorizer(train_text):

    vectorizer = tf.keras.layers.TextVectorization(

        max_tokens=MAX_WORDS,

        output_mode="int",

        output_sequence_length=MAX_LENGTH,

        standardize="lower_and_strip_punctuation",

    )

    vectorizer.adapt(train_text)

    with open(

        "models/vocabulary.txt",

        "w",

        encoding="utf-8",

    ) as file:

        file.write(

            "\n".join(

                vectorizer.get_vocabulary()

            )

        )

    return vectorizer


def build_sequences(

    vectorizer,

    train_text,

    test_text,

):

    X_train = vectorizer(

        tf.constant(

            train_text.tolist()

        )

    ).numpy()

    X_test = vectorizer(

        tf.constant(

            test_text.tolist()

        )

    ).numpy()

    return X_train, X_test