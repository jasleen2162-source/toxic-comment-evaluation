from src.gpu_setup import configure_gpu

from src.data_loader import load_train

from src.data_loader import load_test

from src.preprocessing import clean_text

from src.tokenizer_builder import (
    build_vectorizer,
    build_sequences,
)

from src.model_builder import *

from src.train import *


configure_gpu()

train_df = load_train()

test_df = load_test()

train_df['clean_text'] = train_df[
    'comment_text'
].apply(
    clean_text
)

test_df['clean_text'] = test_df[
    'comment_text'
].apply(
    clean_text
)

vectorizer = build_vectorizer(
    train_df["clean_text"]
)

X_train, X_test = build_sequences(
    vectorizer,
    train_df["clean_text"],
    test_df["clean_text"],
)

y = train_df['toxic']

model = create_model()

history = train_model(

    model,

    X_train,

    y
)