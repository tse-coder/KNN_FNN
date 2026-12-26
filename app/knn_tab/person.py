"""Section 2: predict one real person from the validation set."""

import streamlit as st

from src import data
from src.knn import KNNClassifier, vote_weights
from tables import table

SHOWN = ["age", "education", "marital-status", "occupation", "sex", "hours-per-week",
         "capital-gain", "income"]


@st.cache_resource
def fitted(scaling, distance, voting, k):
    splits = data.split_rows(data.clean(data.load_raw()))
    preprocessor = data.Preprocessor(scaling).fit(splits["train"])
    model = KNNClassifier(k, distance, voting)
    model.fit(preprocessor.transform(splits["train"]), data.labels(splits["train"]))
    return splits, preprocessor, model


def shown_columns(rows):
    return table(rows)[SHOWN]


def show(final):
    st.header("2. Predict a person")
    st.write(f"This uses the final model: K = {final['k']}, {final['distance']} distance, "
             f"{final['voting']} voting and {final['scaling']} scaling.")
    splits, preprocessor, model = fitted(
        final["scaling"], final["distance"], final["voting"], final["k"])
    people = splits["validation"]
    row = st.number_input("Validation row", 0, len(people) - 1, 0)
    person = people[[row]]
    features = preprocessor.transform(person)
    distances, positions = (result[0] for result in model.neighbors(features))
    weights = vote_weights(distances, model.voting)
    is_positive = model.y_[positions] == 1

    st.write("**The person**")
    st.dataframe(shown_columns(person), hide_index=True)
    st.write(f"**Their {model.k} nearest neighbours in the training data**")
    neighbors = shown_columns(splits["train"][positions])
    neighbors.insert(0, "distance", distances.round(3))
    neighbors.insert(1, "share of vote", [f"{w:.1%}" for w in weights / weights.sum()])
    st.dataframe(neighbors, hide_index=True)

    predicted = ">50K" if model.predict(features)[0] == 1 else "<=50K"
    actual = person[0, -1]
    share = weights[is_positive].sum() / weights.sum()
    message = f">50K gets {share:.0%} of the vote. Predicted {predicted}, actually {actual}."
    if predicted == actual:
        st.success(f"Correct. {message}")
    else:
        st.error(f"Wrong. {message}")
