import os
import time
import pandas as pd
import requests

DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)

ANOS = [2026, 2025]
COLUNAS = ["id", "uri", "siglaTipo", "numero", "ano", "ementa"]

def buscar_pagina(ano: int, pagina: int) -> list:
    url = "https://dadosabertos.camara.leg.br/api/v2/proposicoes"
    params = {
        "ano": ano,
        "itens": 100,
        "pagina": pagina,
        "ordem": "ASC",
        "ordenarPor": "id",
    }
    headers = {"Accept": "application/json"}
    r = requests.get(url, params=params, headers=headers, timeout=60)
    r.raise_for_status()
    return r.json().get("dados", [])

def buscar_ano(ano: int) -> list:
    pagina = 1
    registros = []
    while True:
        try:
            dados = buscar_pagina(ano, pagina)
        except Exception as e:
            print(f"Erro na página {pagina} de {ano}: {e}. Tentando de novo...")
            time.sleep(2)
            continue

        if not dados:
            break

        registros.extend(dados)
        print(f"{ano} | página {pagina} | total: {len(registros)}")
        pagina += 1
        time.sleep(0.15)
    return registros

def main():
    partes = []
    for ano in ANOS:
        print(f"\nBuscando proposições de {ano}...")
        dados = buscar_ano(ano)
        if not dados:
            print(f"Nenhum dado em {ano}")
            continue
        df = pd.DataFrame(dados)
        colunas = [c for c in COLUNAS if c in df.columns]
        df = df[colunas].copy()
        df["ementa"] = df["ementa"].fillna("").astype(str).str.strip()
        df = df[df["ementa"].str.len() >= 40].copy()
        partes.append(df)

    if not partes:
        raise RuntimeError("Não veio nenhum dado.")

    df = pd.concat(partes, ignore_index=True).drop_duplicates(subset=["id"])
    saida = os.path.join(DATA_DIR, "proposicoes_limpo.csv")
    df.to_csv(saida, index=False)

    print("\nPronto!")
    print(f"Total de proposições: {len(df)}")
    print(f"Arquivo salvo em: {saida}")
    print(df.head(3))

if __name__ == "__main__":
    main()