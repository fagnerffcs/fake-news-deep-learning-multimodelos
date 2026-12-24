# Dados do Experimento

Este diretório armazena os metadados do corpus consolidado utilizado na classificação de *fake news*.

## Arquivos incluídos no repositório
- [`dataset_metadata.txt`](dataset_metadata.txt): resumo estatístico do conjunto de dados processado (76.537 registros, distribuição de rótulos e fontes, e estatísticas de comprimento de texto).

## Composição do corpus
| Dataset | Registros | Classe 0 | Classe 1 |
|---|---:|---:|---:|
| ISOT Fake News Dataset | 45.386 | 22.851 | 22.535 |
| Fake News Dataset | 20.681 | 10.302 | 10.379 |
| Fake or Real News Dataset | 6.332 | 3.161 | 3.171 |
| Fake News Detection Dataset | 4.138 | 2.120 | 2.018 |
| **Total** | **76.537** | **38.434** | **38.103** |

- Data de processamento: `2025-12-22 18:53:33`
- Comprimento de texto (caracteres): média `2197.34`, mínimo `1`, máximo `77745`.

## Arquivo grande não versionado
O arquivo consolidado `fake_news_processed.csv` (~163 MB) não é versionado no Git por ultrapassar o limite de 100 MB do GitHub. Ele permanece disponível localmente em `E:\CIN - UFPE\Doutorado\Deep Learning\fake_news_processed.csv` e pode ser regenerado a partir dos notebooks em [`../jupyter/`](../jupyter/).
