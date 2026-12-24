import streamlit as st

st.set_page_config(page_title="MolScreen", layout="centered")

st.title("MolScreen")
st.caption("SMILES in, solubility + toxicity + drug-likeness out. Model coming soon.")

text = st.text_input("SMILES", value="CCO")
if text:
    st.write(f"You entered: {text}")
