import numpy as np
import pandas as pd
import streamlit as st
from sentence_transformers import SentenceTransformer

MODELO = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
CSV_PATH = "data/proposicoes_index.csv"
EMB_PATH = "data/embeddings.npy"

@st.cache_resource
def carregar_modelo():
    return SentenceTransformer(MODELO)

@st.cache_data
def carregar_dados():
    df = pd.read_csv(CSV_PATH)
    embeddings = np.load(EMB_PATH)
    return df, embeddings

def buscar(texto, df, embeddings, modelo, top_n=10):
    consulta = modelo.encode(
        [texto],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )[0]
    scores = embeddings @ consulta
    indices = np.argsort(scores)[::-1][:top_n]
    resultado = df.iloc[indices].copy()
    resultado["similaridade"] = scores[indices]
    return resultado

st.set_page_config(page_title="Busca Semântica de Proposições", layout="wide")
st.title("Busca Semântica de Proposições da Câmara")
st.caption("Encontra projetos semelhantes pela ementa, usando embeddings e similaridade de cosseno.")

modelo = carregar_modelo()
df, embeddings = carregar_dados()

st.sidebar.write(f"Base: **{len(df):,}** proposições")
top_n = st.sidebar.slider("Quantidade de resultados", 5, 20, 10)

texto = st.text_area(
    "Cole a ementa ou descreva o tema da proposição:",
    height=140,
    placeholder="Ex.: Dispõe sobre a proteção de dados pessoais de crianças e adolescentes no ambiente digital.",
)

if st.button("Buscar proposições semelhantes", type="primary"):
    if len(texto.strip()) < 10:
        st.warning("Escreva um texto um pouco maior para a busca funcionar bem.")
    else:
        with st.spinner("Buscando..."):
            resultado = buscar(texto, df, embeddings, modelo, top_n)

        for _, row in resultado.iterrows():
            titulo = f"{row.get('siglaTipo', '')} {row.get('numero', '')}/{row.get('ano', '')}"
            score = float(row["similaridade"])
            link = f"https://www.camara.leg.br/proposicoesWeb/fichadetramitacao?idProposicao={row['id']}"

            with st.container(border=True):
                st.subheader(titulo)
                st.write(f"Similaridade: **{score:.2%}**")
                st.write(row["ementa"])
                st.markdown(f"[Abrir na Câmara]({link})")