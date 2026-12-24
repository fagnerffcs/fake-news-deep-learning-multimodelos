# Classificação de Fake News Utilizando Deep Learning: Uma Abordagem Multimodelos

Repositório oficial com o manuscrito científico (formato IEEE) e o pacote de reprodutibilidade dos experimentos desenvolvidos na disciplina de Deep Learning do Centro de Informática (CIn/UFPE).

## Autores
1. **Fagner Fernandes Candido da Silva** — Centro de Informática, UFPE (`ffcs@cin.ufpe.br`) — *Pesquisador primário*
2. **Cleber Zanchettin** — Centro de Informática, UFPE (`cz@cin.ufpe.br`) — *Pesquisador secundário*

---

## Estrutura do Repositório

```text
fake-news-deep-learning-multimodelos/
├── IEEE-conference-template-062824.tex   # Fonte da verdade do artigo (LaTeX/IEEE)
├── IEEEtran.cls                          # Classe LaTeX IEEEtran
├── IEEEtran_HOWTO.pdf                    # Guia oficial IEEEtran
├── output/                               # Artefatos compilados (PDF gerado via Docker)
├── article-old.tex                       # Versão anterior do artigo (histórico)
├── LICENSE                               # Licença MIT (código e notebooks)
├── requirements.txt                      # Dependências Python do experimento
├── data/
│   ├── README.md                         # Descrição do corpus (76.537 registros)
│   └── dataset_metadata.txt              # Metadados consolidados do dataset
├── img/
│   ├── *.png                             # Figuras referenciadas no artigo
│   └── experimentos/                     # Gráficos Holdout vs. LODO, limiar e curva de aprendizagem
├── jupyter/
│   ├── fake_news_dataset_multimodel_local_mlflow.ipynb  # Notebook principal (coerente com o artigo)
│   └── fake_news_dataset_multimodel_local_db.ipynb      # Versão anterior (contém saída da curva de aprendizagem)
└── results/
    ├── tabelas/
    │   ├── tabelaII_holdout.csv
    │   ├── tabelaIV_lodo_pos_final.csv
    │   └── tabela_comparativa_holdout_lodo.csv
    └── optuna/
        ├── logistic_regression_optimization.txt
        ├── longformer_optimization.txt
        ├── naive_bayes_optimization.txt
        ├── optuna_longformer_study.db
        ├── random_forest_optimization.txt
        └── xgboost_optimization.txt
```

---

## Guia Passo a Passo para Reprodução do Experimento

### 1. Configurar o ambiente Python
Recomenda-se Python 3.10+ e GPU NVIDIA (CUDA) para o *fine-tuning* dos *Transformers*:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### 2. Obter os dados e embeddings
Por excederem o limite de 100 MB do GitHub, os arquivos brutos/consolidados e *embeddings* não são versionados no Git:

- **Corpus consolidado (`data/fake_news_processed.csv`, ~163 MB, 76.537 registros):**
  composto por 4 datasets públicos (*ISOT Fake News Dataset*, *Fake News Dataset*, *Fake or Real News Dataset* e *Fake News Detection Dataset*). Veja a distribuição completa em [`data/dataset_metadata.txt`](data/dataset_metadata.txt).
- **Embeddings pré-treinados (Stanford GloVe 6B):**
  baixe `glove.6B.zip` (Stanford NLP) e extraia `glove.6B.100d.txt` e `glove.6B.300d.txt` para o diretório `embeddings/`.

### 3. Executar o pipeline experimental
Abra o notebook principal [`jupyter/fake_news_dataset_multimodel_local_mlflow.ipynb`](jupyter/fake_news_dataset_multimodel_local_mlflow.ipynb) e execute as seções na ordem:

1. **Configuração e MLflow** (células 0–9): inicializa semente fixa (`random_state=42`, `seed=42`) e tracking local no MLflow (`mlruns/`).
2. **Carga, limpeza e NER** (células 10–20): carrega `fake_news_processed.csv`, aplica pré-processamento textual e mascaramento de entidades nomeadas (NER) via `spaCy` (`en_core_web_sm`), carregando em seguida os vetores GloVe 100d e 300d.
3. **Experimento Holdout — Tabela II** (células 26–27): divisão estratificada 80/20 (61.229 treino / 15.308 teste) e avaliação dos 6 modelos; salva `tabelaII_holdout.csv`.
4. **Experimento LODO Pré-Otimização — Tabela III** (células 28–44): *Leave-One-Dataset-Out* nos 4 datasets (treina em 3, testa no 4º inédito); gera `tabela_comparativa_holdout_lodo.csv`.
5. **Otimização de Hiperparâmetros com Optuna** (células 47–59): busca bayesiana executada exclusivamente no conjunto de treino (sem acesso ao dataset de teste LODO); registra os melhores parâmetros em `results/optuna/*_optimization.txt` e `optuna_longformer_study.db`.
6. **Experimento LODO Pós-Otimização — Tabela IV** (células 60–61): reavalia todos os modelos no protocolo LODO com os hiperparâmetros otimizados; salva `tabelaIV_lodo_pos_final.csv`.
7. **Explicabilidade (SHAP/LIME), Curvas ROC/PR e Curva de Aprendizagem** (células 64–71): gera gráficos de interpretabilidade, discriminação e escalabilidade (a saída renderizada da curva de aprendizagem usada no artigo está preservada na célula 60 do notebook histórico `..._db.ipynb`).
8. **Ensemble Calibrado (Stacking + Regressão Isotônica)** (célula 72): combina as probabilidades preditas em um meta-learner (Regressão Logística) com calibração isotônica (reduzindo o ECE para `0,16%`).
9. **Análise de Robustez e *Source Leakage*** (células 88–94): ablação comparando texto original vs. texto com entidades mascaradas (NER).

> **Nota de custo computacional:** em GPU dedicada, o *fine-tuning* do Longformer no protocolo LODO leva aproximadamente **~212 minutos por fold**; o DistilBERT leva ~3 minutos por fold. Os modelos clássicos executam em poucos minutos em CPU.

---

## Resumo dos Resultados Registrados

### Holdout vs. LODO (Pré-otimização)
Fonte: [`results/tabelas/tabela_comparativa_holdout_lodo.csv`](results/tabelas/tabela_comparativa_holdout_lodo.csv)

| Modelo | Acc (Holdout) | F1 (Holdout) | Acc (LODO) | F1 (LODO) | $\Delta$ Acc |
|---|---:|---:|---:|---:|---:|
| Bag of Words + NB | 87,63% | 87,63% | 69,77% | 68,99% | -17,87 p.p. |
| TF-IDF + LR | 96,24% | 96,24% | 73,94% | 73,12% | -22,30 p.p. |
| GloVe 300d + RF | 88,60% | 88,59% | 66,68% | 65,70% | -21,92 p.p. |
| GloVe 100d + XGBoost | 88,08% | 88,07% | 68,44% | 67,58% | -19,64 p.p. |
| BERT Fine-Tuning | 96,95% | 96,95% | 76,32% | 74,44% | -20,63 p.p. |
| Longformer Fine-Tuning | 98,65% | 98,65% | 83,08% | 82,86% | -15,57 p.p. |

### LODO (Pós-otimização Final)
Fonte: [`results/tabelas/tabelaIV_lodo_pos_final.csv`](results/tabelas/tabelaIV_lodo_pos_final.csv)

| Modelo | Acurácia | Precisão | Recall | F1-Score |
|---|---:|---:|---:|---:|
| Bag of Words + NB | 66,78% | 69,39% | 66,79% | 65,45% |
| TF-IDF + LR | 74,26% | 78,72% | 74,26% | 73,06% |
| GloVe 300d + RF | 68,11% | 71,89% | 68,18% | 66,74% |
| GloVe 100d + XGBoost | 69,48% | 71,70% | 69,54% | 68,67% |
| BERT + Fine Tuning | 74,90% | 80,14% | 74,83% | 73,43% |
| Longformer + Fine Tuning | 78,03% | 82,25% | 77,97% | 76,88% |

---

## Compilação do Artigo (LaTeX via Docker)
A compilação gera os artefatos em `output/` usando a imagem Docker `texlive/texlive:TL2021-historic`:

```bash
mkdir -p output
docker run --rm -v "$(pwd):/workdir" -w /workdir texlive/texlive:TL2021-historic \
  pdflatex -interaction=nonstopmode -output-directory=output IEEE-conference-template-062824.tex
docker run --rm -v "$(pwd):/workdir" -w /workdir texlive/texlive:TL2021-historic \
  pdflatex -interaction=nonstopmode -output-directory=output IEEE-conference-template-062824.tex
```
PDF gerado: `output/classificacao-fake-new-multimodelos-24-12-2026.pdf` (renomear `IEEE-conference-template-062824.pdf` com a data da compilação).

---

## Artefatos Mantidos Apenas Localmente
Listados no [`.gitignore`](.gitignore) para respeitar o limite de 100 MB do GitHub:
- `data/fake_news_processed.csv` (~163 MB)
- `resultados_finais_lodo_pos.pkl` (~2,2 GB)
- `embeddings/` (~1,3 GB)
- Checkpoints (`bert_*`, `lf_*`, `longformer_*`), logs/caches (`mlruns/`, `outputs/`, `temp_extraction/`) e ambiente virtual (`fakenews/`).

---

## Licença
- **Código, notebooks e scripts:** distribuídos sob a **Licença MIT** (ver arquivo [`LICENSE`](LICENSE)).
- **Texto e figuras do artigo:** distribuídos sob a licença **Creative Commons Attribution 4.0 International (CC BY 4.0)**.
- **Datasets públicos:** os quatro datasets originais permanecem regidos pelas licenças e termos de uso definidos por seus respectivos autores/repositórios.
