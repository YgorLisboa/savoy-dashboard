
from google.cloud import bigquery
import pandas as pd

# Conexão com BigQuery
PROJECT_ID = "warehouse-pibernat"
client = bigquery.Client(project=PROJECT_ID)

# Consulta SQL
query = """
SELECT
    P.*,

    -- FCOMEX
    F.*,

    -- CRÉDITOS
    C.DATA_SOLICITACAO,
    C.DATA_RECEBIMENTO_NUMERARIO_CLIENTE,
    C.REF_PIBERNAT,

    -- OBSERVAÇÕES
    O.obsDescricao,
    O.obsData,

    -- CONTAINERS
    CT.cntrColetaCarga,
    CT.cntrEntregaPlanta,
    CT.cntrDevolucao

FROM `warehouse-pibernat.SPA.BPM_Savoy_Processos` P

LEFT JOIN `warehouse-pibernat.consultas_programadas.SAVOY_IMPO_CONCAT_FCOMEX_IB` F
    ON P.referencia_pibernat = F.PROCESSO_NR

LEFT JOIN `warehouse-pibernat.Clientes_impo.COMPOSICAO_CREDITOS_SAVOY_DADOS_BI_VALORES_AJUSTADOS` C
    ON P.referencia_pibernat = C.REF_PIBERNAT

LEFT JOIN `warehouse-pibernat.SPA.BPM_Savoy_Observacoes` O
    ON P.documentId = O.documentId

LEFT JOIN `warehouse-pibernat.SPA.BPM_Savoy_Containers` CT
    ON P.documentId = CT.documentId
"""

# Executar consulta
print("Consultando dados no BigQuery...")

df = client.query(query).to_dataframe()

# Mostrar resultado
print("\nConsulta concluída!")
print(f"Total de registros: {len(df)}")
print(f"Total de colunas: {len(df.columns)}")

print("\nPrimeiras linhas:")
print(df.head())

# Salvar resultado em CSV
df.to_csv("dados_savoy.csv", index=False, encoding="utf-8-sig")

print("\nArquivo dados_savoy.csv gerado com sucesso!")
