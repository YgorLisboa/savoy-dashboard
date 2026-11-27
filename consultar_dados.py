from google.cloud import bigquery

PROJECT_ID = "warehouse-pibernat"

client = bigquery.Client(project=PROJECT_ID)

query = """
SELECT
    documentId,
    nr_solicitacao,
    data_abertura,
    data_recebimento_pedido,
    importador,
    referencia_cliente,
    categoria,
    responsavel,
    analista_cliente,
    modal,
    referencia_pibernat,
    data_presenca_carga,
    data_registro_di_duimp,
    data_desembaraco,
    data_entrega_planta
FROM `warehouse-pibernat.SPA.BPM_Savoy_Processos`
LIMIT 20
"""

resultado = client.query(query).to_dataframe()

print("\nDADOS SAVOY")
print(resultado.to_string(index=False))

print("\nTotal de registros:", len(resultado))