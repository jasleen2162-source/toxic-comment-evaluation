import streamlit as st

import pandas as pd

from src.predict import predict_comment

st.title(
    'Comment Toxicity Detector'
)

comment = st.text_area(
    'Enter Comment'
)

if st.button(
    'Predict'
):

    score = predict_comment(
        comment
    )

    if score > 0.5:

        st.error(
            'Toxic'
        )

    else:

        st.success(
            'Safe'
        )

    st.write(

        f'Score : {score:.2f}'
    )

uploaded = st.file_uploader(
    'Upload CSV'
)

if uploaded:

    df = pd.read_csv(
        uploaded
    )

    df['prediction'] = df[
        'comment_text'
    ].apply(
        predict_comment
    )

    st.dataframe(df)