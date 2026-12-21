import os
import tempfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from inference import (load_model, predict_segments, first_mel, CLASSES,
                       HOP_SEC, MIN_SECONDS, MAX_SECONDS)

# The prediction is "Uncertain" if the top class is below this probability,
# or if the top two classes are closer than this margin.
MIN_CONFIDENCE = 0.60
MIN_MARGIN = 0.15


@st.cache_resource
def get_model():
    return load_model()


st.set_page_config(page_title="Respiratory Sound Classifier")
st.title("Respiratory Sound Classifier")
st.warning("Educational demo only, NOT a medical diagnosis.")
st.caption(
    f"Upload a lung-sound recording (.wav, {MIN_SECONDS:.0f} to {MAX_SECONDS:.0f} seconds). "
    "The model classifies it as Normal, Asthma or COPD."
)

file = st.file_uploader("Choose a .wav file", type=["wav"])

if file:
    st.audio(file)
    if st.button("Analyze"):
        # Save the upload to a temporary file, and always delete it afterwards
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        try:
            tmp.write(file.getvalue())
            tmp.close()

            with st.spinner("Analyzing..."):
                seg_probs = predict_segments(get_model(), tmp.name)
                mel = first_mel(tmp.name)

            probs = seg_probs.mean(axis=0)                 # average over all pieces
            order = np.argsort(probs)[::-1]
            top, second = probs[order[0]], probs[order[1]]
            label = CLASSES[int(order[0])]

            # ---- Prediction ----
            if top < MIN_CONFIDENCE or (top - second) < MIN_MARGIN:
                st.subheader("Prediction: Uncertain")
                st.info(
                    f"Closest: {label} ({top:.0%}), second: {CLASSES[int(order[1])]} ({second:.0%}). "
                    "The model is not confident about this recording."
                )
            else:
                st.subheader(f"Prediction: {label}")

            # ---- Probabilities ----
            cols = st.columns(len(CLASSES))
            for col, c, p in zip(cols, CLASSES, probs):
                col.metric(c, f"{p:.1%}")
            st.bar_chart(pd.Series(probs, index=CLASSES))

            # ---- Probabilities for every 5-second piece ----
            st.markdown("**Probabilities over time** (each point is one 5-second piece)")
            times = np.arange(len(seg_probs)) * HOP_SEC
            st.line_chart(pd.DataFrame(seg_probs, columns=CLASSES,
                                       index=pd.Index(times, name="Start time (s)")))
            st.caption(f"{len(seg_probs)} pieces analysed. The prediction above is their average.")

            # ---- Spectrogram ----
            fig, ax = plt.subplots(figsize=(8, 3))
            ax.imshow(mel, origin="lower", aspect="auto")
            ax.set_title("Log-Mel Spectrogram (first 5 s)")
            ax.set_xlabel("Time")
            ax.set_ylabel("Mel bands")
            st.pyplot(fig)
            plt.close(fig)                                  # free the memory

        except ValueError as e:                            # our own checks (short, silent...)
            st.error(str(e))
        except Exception:
            st.error("Could not read this file. Please upload a valid .wav recording.")
        finally:
            os.remove(tmp.name)

st.divider()
st.caption(
    "Limitations: trained on two public datasets (KAUH and ICBHI) in which the diseases are "
    "strongly linked to the recording source (almost all Asthma recordings come from KAUH). "
    "The model may partly learn the recording device rather than the disease. "
    "Asthma is the hardest class (recall about 0.6 on our test set)."
)