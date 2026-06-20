from sklearn.metrics import classification_report


def evaluate_model(

        model,

        X,

        y

):

    pred = model.predict(X)

    pred = (pred > 0.5)

    print(

        classification_report(

            y,

            pred
        )
    )