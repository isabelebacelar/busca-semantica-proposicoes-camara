# Busca Semântica de Proposições da Câmara

Ferramenta que encontra proposições semelhantes da Câmara dos Deputados a partir da ementa.

O sistema usa os Dados Abertos da Câmara, gera embeddings das ementas e compara os textos por similaridade de cosseno.

## O que o projeto faz

- Coleta proposições pelos Dados Abertos da Câmara
- Limpa e organiza as ementas
- Gera representações vetoriais com um modelo de embeddings
- Permite buscar projetos semelhantes por uma interface em Streamlit

## Como executar

```bash
python -m venv venv
source venv/Scripts/activate
pip install streamlit sentence-transformers pandas numpy scikit-learn requests tqdm
python preparar_dados.py
python gerar_embeddings.py
streamlit run app.py