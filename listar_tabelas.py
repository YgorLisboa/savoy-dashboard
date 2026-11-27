
from google.cloud import bigquery

PROJECT_ID = "warehouse-pibernat"

client = bigquery.Client(project=PROJECT_ID)

datasets = ["SPA", "consultas_programadas"]

for dataset_id in datasets:

    print(f"\n========== DATASET: {dataset_id} ==========")

    try:
        tabelas = client.list_tables(
            f"{PROJECT_ID}.{dataset_id}"
        )

        for tabela in tabelas:
            print(tabela.table_id)

    except Exception as erro:
        print(f"Error accessing dataset: {erro}")
