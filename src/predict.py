import tensorflow as tf

from tensorflow.keras.models import load_model

from src.preprocessing import clean_text

from src.config import MAX_WORDS
from src.config import MAX_LENGTH


def load_vectorizer():
    """
    Rebuild TextVectorization from the saved vocabulary.
    """

    with open(
        "models/vocabulary.txt",
        "r",
        encoding="utf-8",
    ) as file:

        vocabulary = file.read().splitlines()

    vectorizer = tf.keras.layers.TextVectorization(

        max_tokens=MAX_WORDS,

        output_mode="int",

        output_sequence_length=MAX_LENGTH,

        standardize="lower_and_strip_punctuation",

        vocabulary=vocabulary,
    )

    return vectorizer


def load_artifacts():
    """
    Load model and vectorizer.
    """

    model = load_model(
        "models/toxicity_model.keras"
    )

    vectorizer = load_vectorizer()

    return model, vectorizer


def predict_comment(text):
    """
    Predict toxicity score for one comment.
    """

    model, vectorizer = load_artifacts()

    text = clean_text(text)

    sequence = vectorizer(
        tf.constant([text])
    )

    prediction = model.predict(

        sequence,

        verbose=0,
    )

    score = float(
        prediction[0][0]
    )

    return score


def predict_label(score):
    """
    Convert score into label.
    """

    if score >= 0.5:

        return "Toxic"

    return "Safe"