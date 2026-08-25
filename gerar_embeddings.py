import os
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

DATA_DIR = "data"
ENTRADA = os.path.join(DATA_DIR, "proposicoes_limpo.csv")
SAIDA_CSV = os.path.join(DATA_DIR, "proposicoes_index.csv")
SAIDA_EMB = os.path.join(DATA_DIR, "embeddings.npy")

MODELO = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

def main():
    print("Lendo proposições...")
    df = pd.read_csv(ENTRADA)
    print(f"Total: {len(df)}")

    print("Carregando modelo de embeddings...")
    print("Na primeira vez isso demora, porque o modelo é baixado.")
    model = SentenceTransformer(MODELO)

    textos = df["ementa"].astype(str).tolist()

    print("Gerando embeddings...")
    embeddings = model.encode(
        textos,
        batch_size=64,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    np.save(SAIDA_EMB, embeddings)
    df.to_csv(SAIDA_CSV, index=False)

    print("\nPronto!")
    print(f"Embeddings: {SAIDA_EMB} | shape={embeddings.shape}")
    print(f"Índice: {SAIDA_CSV}")

if __name__ == "__main__":
    main()