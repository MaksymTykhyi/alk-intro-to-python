"""Group 1 - Can a network sort the clothes photos?"""
from pathlib import Path

import pandas as pd
import streamlit as st

from ml_base import FASHION_LABELS, load_fashion, load_network, show_image
from w03_group1_clothes_sorter import ClothesSorter

HERE = Path(__file__).resolve().parent                          # the folder groups_11_12/ - our .npz files are here

st.title("👕 Can a network sort the clothes photos - and which kinds does it mix up?")
st.caption("Card 1 · Team: Adam, Maksym, Natan, Yehor")


@st.cache_resource                                              # load + fit ONCE - not on every click
def get_models():
    _, X_test, _, y_test = load_fashion()
    cnn = ClothesSorter(X_test, y_test, load_network(HERE / "w03_group1_cnn.npz")).fit()
    dense = ClothesSorter(X_test, y_test, load_network(HERE / "w03_group1_dense.npz")).fit()
    return cnn, dense


model, dense = get_models()

st.header("1️⃣ What we built")
st.markdown(f"""
`ClothesSorter(X_test, y_test, network)` reads every test photo with a trained network and shows **where** it goes wrong.
The network: a small CNN (2 × Conv2D + MaxPooling, Dense 64, Dense 10), trained with Keras on 8,000 photos for 10 epochs
({model.network.n_params:,} weights, {model.network.file_kb} KB) - here it runs with NumPy only.
For comparison: the dense network of Part 1 ({dense.network.n_params:,} weights).

`.fit()` → accuracy + baseline · `.per_kind()` → share read right per kind · `.confusion()` → real × read table ·
`.most_confused(k)` → the k biggest mix-ups · `.read(photo)` → (kind, probability)
""")

st.header("2️⃣ Our answer to the board")
col1, col2, col3 = st.columns(3)
col1.metric("CNN accuracy (2,000 test photos)", f"{model.results_['accuracy']:.1%}")
col2.metric("Baseline: always the same kind", f"{model.results_['baseline_accuracy']:.1%}")
col3.metric("Dense network", f"{dense.results_['accuracy']:.1%}",
            f"{(dense.results_['accuracy'] - model.results_['accuracy']) * 100:+.1f} points vs CNN")

st.subheader("Accuracy per kind (worst first)")
per_kind = model.per_kind()
st.bar_chart(per_kind, horizontal=True)
both = pd.DataFrame({"CNN": per_kind, "dense": dense.per_kind()}).sort_values("CNN")
both["CNN − dense"] = (both["CNN"] - both["dense"]).round(3)
st.dataframe(both.style.format("{:.1%}"))

st.subheader("The biggest mix-ups")
k = st.slider("How many mix-ups", 1, 10, 5)
st.dataframe(model.most_confused(k), hide_index=True)
with st.expander("The whole confusion table (rows = real kind, columns = what the CNN read)"):
    st.dataframe(model.confusion())

worst = per_kind.index[0]
good = per_kind[per_kind >= 0.9].index.tolist()
unsure = per_kind[per_kind < 0.9].index.tolist()
dense_better = both.index[both["CNN − dense"] < 0].tolist()
top = model.most_confused(1).iloc[0]
st.markdown(f"""
**Answer:** on average the CNN reads **{model.results_['accuracy']:.0%}** of the test photos right (baseline
{model.results_['baseline_accuracy']:.0%}) - but the average hides big differences between the kinds.
- **Sort automatically (≥ 90% right):** {", ".join(good)} - shoes, bags and trousers have a clear outline.
- **A person must check (< 90%):** {", ".join(unsure)}. The weakest is **{worst}** ({per_kind.iloc[0]:.0%}).
- **Biggest mix-up:** {top['real']} read as {top['read']} ({top['photos']} of 200 photos). Shirts, T-shirts, pullovers and coats
  are all "tops" with sleeves - on a grey 28 × 28 photo a person would mix them up too (a collar or buttons are 1-2 pixels).
- **Is the CNN better on every kind? No.** It is better overall, but on **{", ".join(dense_better) or "-"}** the dense network
  is better. So "the bigger accuracy" is not "better for every product".
""")

st.header("🎛️ Try it yourself")
only_mistakes = st.checkbox("Only photos the CNN reads wrong")
indices = [i for i in range(len(model.images)) if model.predictions_[i] != model.labels[i]] if only_mistakes \
    else list(range(len(model.images)))
position = st.slider("Test photo", 0, len(indices) - 1, 0)
number = indices[position]
photo = model.images[number]
left, right = st.columns([1, 2])
left.pyplot(show_image(photo, title=f"photo {number} - real: {FASHION_LABELS[model.labels[number]]}").figure)
name, probability = model.read(photo)
dense_name, dense_probability = dense.read(photo)
right.metric("The CNN reads", name, f"{probability:.1%} sure", delta_color="off")
right.write(f"The dense network reads: **{dense_name}** ({dense_probability:.1%} sure)")
right.bar_chart(model.probabilities(photo))

st.header("3️⃣ Is our number real? + what the AI got wrong")
st.markdown("""
- **Our photos are not a customer's photos.** Fashion-MNIST photos are centred, grey, 28 × 28, on a black background, one item each.
  A phone photo has a background, colour, light, a hanger, other items - the accuracy there would very likely be lower.
- The average hides the weak kinds: the 2,000 test photos are 200 per kind, so one kind's accuracy moves by 0.5 points per photo.
- **AI:** this whole project was written with an AI assistant (Claude). Its first version of this page had an "AI mistake"
  here that **never happened** (it made one up), and it wrote the answer above **before** the numbers existed. We replaced the
  made-up sentence and now compute the answer from our class, so it changes with the numbers.
""")
