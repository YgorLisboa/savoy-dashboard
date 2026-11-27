
from google.cloud import bigquery

PROJECT_ID = "warehouse-pibernat"

client = bigquery.Client(project=PROJECT_ID)

tabelas = [
    "SPA.BPM_Savoy_Processos",
    "SPA.BPM_Savoy_Observacoes",
    "SPA.BPM_Savoy_Containers",
    "consultas_programadas.SAVOY_IMPO_CONCAT_FCOMEX_IB"
]

for tabela in tabelas:
    print("\n" + "=" * 60)
    print(f"TABELA: {tabela}")
    print("=" * 60)

    tabela_completa = client.get_table(
        f"{PROJECT_ID}.{tabela}"
    )

    for coluna in tabela_completa.schema:
        print(f"{coluna.name} | {coluna.field_type}")
