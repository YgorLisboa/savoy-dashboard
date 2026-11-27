
from google.cloud import bigquery

# Configuração do projeto
PROJECT_ID = "warehouse-pibernat"

def conectar_bigquery():

    try:
        print("Conectando ao BigQuery")

        # Criar conexão
        client = bigquery.Client(
            project=PROJECT_ID
        )

        # Consulta de teste
        query = """
            SELECT
                CURRENT_DATE('America/Sao_Paulo') AS data_atual,
                CURRENT_TIMESTAMP() AS horario,
                'Cardic' AS projeto,
                1 AS teste
        """

        # Executar consulta
        resultado = client.query(query).result()

        # Exibir resultado
        for linha in resultado:
            print("\nCONEXÃO REALIZADA COM SUCESSO!")
            print(f"Data: {linha.data_atual}")
            print(f"Horário: {linha.horario}")
            print(f"Projeto: {linha.projeto}")
            print(f"Teste: {linha.teste}")

    except Exception as erro:
        print("\nERRO NA CONEXÃO:")
        print(erro)


if __name__ == "__main__":
    conectar_bigquery()
