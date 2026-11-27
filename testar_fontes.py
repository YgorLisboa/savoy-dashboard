
from google.cloud import bigquery

PROJECT_ID = "warehouse-pibernat"

client = bigquery.Client(project=PROJECT_ID)

tabelas = [
    "SPA.BPM_Savoy_Processos",
    "SPA.BPM_Savoy_Observacoes",
    "SPA.BPM_Savoy_Containers",
    "consultas_programadas.SAVOY_IMPO_CONCAT_FCOMEX_IB",
    "Clientes_impo.COMPOSICAO_CREDITOS_SAVOY_DADOS_BI_VALORES_AJUSTADOS"
]

for tabela in tabelas:
    print(f"\nTestando: {tabela}")

    query = f"""
        SELECT COUNT(*) AS total
        FROM `{PROJECT_ID}.{tabela}`
    """

    try:
        resultado = client.query(query).to_dataframe()
        print(f"OK! Registros encontrados: {resultado.iloc[0]['total']}")

    except Exception as erro:
        print(f"ERRO: {erro}")
