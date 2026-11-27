from google.cloud import bigquery

PROJECT_ID = "warehouse-pibernat"

client = bigquery.Client(project=PROJECT_ID)

tabelas = [
    "SPA.BPM_Savoy_Processos",
    "SPA.BPM_Savoy_Observacoes",
    "SPA.BPM_Savoy_Containers",
    "consultas_programadas.SAVOY_IMPO_CONCAT_FCOMEX_IB"
]

for tabela_id in tabelas:

    tabela_completa = f"{PROJECT_ID}.{tabela_id}"

    print("\n" + "=" * 60)
    print(f"TABELA: {tabela_completa}")
    print("=" * 60)

    try:
        tabela = client.get_table(tabela_completa)

        for campo in tabela.schema:
            print(f"Coluna: {campo.name} | Tipo: {campo.field_type}")

    except Exception as erro:
        print(f"Erro ao acessar tabela: {erro}")