
import streamlit as st
import pandas as pd
import plotly.express as px
import base64
import holidays
import numpy as np
import plotly.graph_objects as go
from pathlib import Path
from google.cloud import bigquery

# ==========================================
# CONFIGURAÇÃO
# ==========================================

st.set_page_config(
    page_title="BI Operacional Savoy",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed"
)

PROJECT_ID = "warehouse-pibernat"

# ==========================================
# FERIADOS NACIONAIS
# ==========================================

def feriados_nacionais(ano_inicio, ano_fim):
    anos = range(int(ano_inicio), int(ano_fim) + 1)
    return list(holidays.Brazil(years=anos).keys())


# ==========================================
# DIAS ÚTEIS (SEM FIM DE SEMANA E FERIADOS)
# ==========================================

def dias_uteis(inicio, fim):

    inicio = pd.to_datetime(inicio).dt.normalize()

    if inicio.empty:
        return pd.Series(dtype="int64")

    fim_data = pd.Timestamp(fim).normalize()

    feriados = feriados_nacionais(
        inicio.dt.year.min(),
        fim_data.year
    )

    resultado = np.busday_count(
        inicio.values.astype("datetime64[D]"),
        np.datetime64(fim_data.date()),
        holidays=feriados
    )

    return pd.Series(resultado, index=inicio.index)


# ==========================================
# HORAS ÚTEIS (SEM FIM DE SEMANA E FERIADOS)
# ==========================================

def horas_uteis(inicio, fim):

    inicio = pd.to_datetime(inicio, errors="coerce")
    fim = pd.Timestamp(fim)

    if inicio.dropna().empty:
        return pd.Series(
            np.nan,
            index=inicio.index,
            dtype="float64"
        )

    ano_min = min(inicio.dt.year.min(), fim.year)
    ano_max = max(inicio.dt.year.max(), fim.year)

    feriados = set(
        feriados_nacionais(ano_min, ano_max)
    )

    def calcular(data_inicio):

        if pd.isna(data_inicio):
            return np.nan

        if data_inicio >= fim:
            return 0.0

        total_horas = 0.0
        atual = data_inicio.normalize()

        while atual <= fim.normalize():

            if (
                atual.weekday() < 5
                and atual.date() not in feriados
            ):

                inicio_periodo = max(data_inicio, atual)

                fim_periodo = min(
                    fim,
                    atual + pd.Timedelta(days=1)
                )

                if fim_periodo > inicio_periodo:

                    total_horas += (
                        fim_periodo - inicio_periodo
                    ).total_seconds() / 3600

            atual += pd.Timedelta(days=1)

        return total_horas

    return inicio.apply(calcular)


# ==========================================
# CLASSIFICAÇÃO DO FAROL
# ==========================================

def classificar_farol(dias, dentro_prazo, atencao, alerta):
    """
    Classifica o Farol a partir dos dias úteis.

    dias <= dentro_prazo -> DENTRO DO PRAZO
    dias <= atencao      -> ATENÇÃO
    dias <= alerta       -> ALERTA
    dias > alerta        -> ATRASO
    """

    dias = pd.to_numeric(dias, errors="coerce")

    farol = np.select(
        [
            dias <= dentro_prazo,
            dias <= atencao,
            dias <= alerta,
            dias > alerta,
        ],
        [
            "DENTRO DO PRAZO",
            "ATENÇÃO",
            "ALERTA",
            "ATRASO"
        ],
        default=""
    )

    return pd.Series(farol, index=dias.index)    

# ==========================================
# ESTILO VISUAL
# ==========================================

st.markdown("""
<style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header[data-testid="stHeader"] {visibility: hidden;}

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        max-width: 100%;
    }

    [data-testid="stSidebar"] {
        background-color: #082B49;
    }

    h1, h2, h3 {
        color: #0B4775;
    }

    div[data-testid="stMetric"] {
        background-color: #F0F6FA;
        border: 1px solid #D5E5F0;
        padding: 18px;
        border-radius: 12px;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# CONEXÃO E CONSULTA BIGQUERY
# ==========================================

@st.cache_resource
def conectar_bigquery():
    return bigquery.Client(project=PROJECT_ID)


@st.cache_data(ttl=300)
def carregar_dados():

    client = conectar_bigquery()

    query = """
    SELECT
        P.*,
        F.*,
        C.DATA_SOLICITACAO,
        C.DATA_RECEBIMENTO_NUMERARIO_CLIENTE,
        C.REF_PIBERNAT,
        O.obsDescricao,
        O.obsData,
        CT.cntrColetaCarga,
        CT.cntrEntregaPlanta,
        CT.cntrDevolucao

    FROM `warehouse-pibernat.SPA.BPM_Savoy_Processos` P

    LEFT JOIN `warehouse-pibernat.consultas_programadas.SAVOY_IMPO_CONCAT_FCOMEX_IB` F
        ON P.referencia_pibernat = F.PROCESSO_NR

    LEFT JOIN `warehouse-pibernat.Clientes_impo.COMPOSICAO_CREDITOS_SAVOY_DADOS_BI_VALORES_AJUSTADOS` C
        ON TRIM(P.referencia_pibernat) = TRIM(C.REF_PIBERNAT)

    LEFT JOIN (
    SELECT
        documentId,
        obsDescricao,
        obsData
    FROM (
        SELECT
            documentId,
            obsDescricao,
            obsData,
            ROW_NUMBER() OVER (
                PARTITION BY documentId
                ORDER BY obsData DESC
            ) AS rn
        FROM `warehouse-pibernat.SPA.BPM_Savoy_Observacoes`
    )
    WHERE rn = 1
) O
    ON P.documentId = O.documentId

    LEFT JOIN `warehouse-pibernat.SPA.BPM_Savoy_Containers` CT
        ON P.documentId = CT.documentId
    """


    df = client.query(query).to_dataframe()

    # Evita nomes de colunas duplicados
    df = df.loc[:, ~df.columns.duplicated()]

    # ==========================================
    # TRATAMENTO DA PLANTA DO IMPORTADOR
    # ==========================================

    if "planta_do_importador" in df.columns:

        df["planta_do_importador"] = (
            df["planta_do_importador"]
            .astype("string")
            .str.strip()
        )

        df["planta_do_importador"] = df["planta_do_importador"].mask(
            df["planta_do_importador"].str.lower().isin(
                ["nan", "none", ""]
            ),
            "⚠️ Não cadastrada"
        )

        df["planta_do_importador"] = (
            df["planta_do_importador"]
            .fillna("⚠️ Não cadastrada")
        )

    return df



# ==========================================
# PÁGINA 1 - CAPA
# ==========================================

if st.query_params.get("pagina") != "dashboard":

    caminho_imagem = Path(__file__).parent / "capa_savoy.png"

    imagem = base64.b64encode(
        caminho_imagem.read_bytes()
    ).decode()

    st.markdown(f"""
    <style>
        .hero {{
            position: relative;
            width: 100%;
            line-height: 0;
        }}

        .hero img {{
            width: 100%;
            height: auto;
            display: block;
            border-radius: 8px;
        }}

        .hero a {{
            position: absolute;
            left: 81.5%;
            top: 83.5%;
            width: 14.5%;
            height: 9%;
            display: flex;
            align-items: center;
            justify-content: center;
            color: transparent;
            text-decoration: none;
            border-radius: 30px;
        }}
    </style>

    <div class="hero">
        <img src="data:image/png;base64,{imagem}">
        <a href="?pagina=dashboard" aria-label="Continuar">
            Continuar
        </a>
    </div>
    """, unsafe_allow_html=True)


# ==========================================
# PÁGINA 2 - DASHBOARD
# ==========================================

else:

    # CARREGAR DADOS DO BIGQUERY
    try:
        with st.spinner("Carregando dados do BigQuery..."):
            df = carregar_dados()

            # FILTRO GLOBAL: EXCLUIR PROCESSOS CANCELADOS

            cancelamento = (
                df["cancelamento_de_processo"]
                .astype("string")
                .str.strip()
            )

            df = df[
                cancelamento.isna()
                | cancelamento.isin(["", "0"])
            ].copy()
    

    except Exception as erro:
        st.error("Não foi possível carregar os dados do BigQuery.")
        st.exception(erro)
        st.stop()

    # ==========================================
    # ABAS DO DASHBOARD
    # ==========================================

    (
        aba_prontidao,
        aba_pre_alerta,
        aba_transito,
        aba_numerarios,
        aba_desova,
        aba_armazenagem,
        aba_aduaneira,
        aba_entrega_carga,
        aba_conclusao
    ) = st.tabs([
        "📋 Prontidão",
        "📄 Pré-Alerta",
        "✈️ Trânsito Internacional",
        "💰 Numerários",
        "🕒 Controle da desova",
        "🏭 Armazenagem",
        "⚖️ Gestão Aduaneira",
        "🚚 Entrega de Carga",
        "✅ Conclusão"
    ])

    # ==========================================
    # PRIMEIRA DIVISÃO - PRONTIDÃO
    # ==========================================

    with aba_prontidao:


        dados_prontidao = df.copy()

        # FILTROS FIXOS EXCLUSIVOS DA PRONTIDÃO

        # Excluir processos com status Conclusão
        status = dados_prontidao["currentPhase"].astype("string").str.strip().str.casefold()

        dados_prontidao = dados_prontidao[
            status.ne("conclusão") | status.isna()
        ].copy()

        # Excluir processos com modal Rodoviário
        modal = dados_prontidao["modal"].astype("string").str.strip().str.casefold()

        dados_prontidao = dados_prontidao[
            modal.ne("rodoviário") | modal.isna()
        ].copy()

        col1, col2, col3, col4 = st.columns(4)

        
      
        # FILTRO DE PERÍODO
        with col1:

            st.markdown("**Período de abertura**")

            data_inicial_prontidao = st.date_input(
                "Data inicial",
                value=None,
                format="DD/MM/YYYY",
                key="data_inicial_prontidao"
            )

            data_final_prontidao = st.date_input(
                "Data final",
                value=None,
                format="DD/MM/YYYY",    
                key="data_final_prontidao"
            )

            # Aplicar o filtro quando as duas datas forem selecionadas
            if data_inicial_prontidao is not None and data_final_prontidao is not None:

                if data_inicial_prontidao <= data_final_prontidao:

                    dados_prontidao["data_abertura"] = pd.to_datetime(
                        dados_prontidao["data_abertura"],
                        errors="coerce"
                    )

                    dados_prontidao = dados_prontidao[
                        dados_prontidao["data_abertura"].dt.date.between(
                            data_inicial_prontidao,
                            data_final_prontidao
                        )
                    ]

                else:
                    st.warning(
                        "A data inicial não pode ser maior que a data final."
                    )



        # FILTRO DE PLANTA
        with col2:

            st.markdown("**Planta**")

            if "planta_do_importador" in dados_prontidao.columns:

                plantas = sorted(
                    dados_prontidao["planta_do_importador"].dropna().astype(str).unique()
                )

                planta = st.multiselect(
                    "Selecione a planta",
                    plantas,
                    key="filtro_planta_prontidao",
                    label_visibility="collapsed"
                )

                if planta:
                    dados_prontidao = dados_prontidao[
                        dados_prontidao["planta_do_importador"].astype(str).isin(planta)
                    ]

            else:
                st.warning("Campo planta não encontrado.")

        # FILTRO DE CATEGORIA
        with col3:

            st.markdown("**Categoria**")

            if "categoria" in dados_prontidao.columns:

                categorias = sorted(
                    dados_prontidao["categoria"].dropna().astype(str).unique()
                )

                categoria = st.multiselect(
                    "Selecione a categoria",
                    categorias,
                    key="filtro_categoria_prontidao",
                    label_visibility="collapsed"
                )

                if categoria:
                    dados_prontidao = dados_prontidao[
                        dados_prontidao["categoria"].astype(str).isin(categoria)
                    ]

            else:
                st.warning("Campo categoria não encontrado.")

        # FILTRO DE RESPONSÁVEL
        with col4:

            st.markdown("**Responsável**")

            if "responsavel" in dados_prontidao.columns:

                responsaveis = sorted(
                    dados_prontidao["responsavel"].dropna().astype(str).unique()
                )

                responsavel = st.multiselect(
                    "Selecione o responsável",
                    responsaveis,
                    key="filtro_responsavel_prontidao",
                    label_visibility="collapsed"
                )

                if responsavel:
                    dados_prontidao = dados_prontidao[
                        dados_prontidao["responsavel"].astype(str).isin(responsavel)
                    ]

            else:
                st.warning("Campo responsável não encontrado.")

        st.divider()

       # INTRODUÇÃO DA MEDIÇÃO
        st.markdown(
            "<p style='font-size:16px; font-weight:600;'>📐 Medição: Controle de Recebimento de Proforma</p>",
            unsafe_allow_html=True
        )

        st.markdown(
            "<p style='font-size:13px; font-weight:600;'>⏱️ Instrução Prazo:</p>",
            unsafe_allow_html=True
        )

        st.markdown(
            """
            <p style='font-size:12px;'>
            🟢 Menos que 1 Dia = <b>Dentro do Prazo</b> &nbsp;&nbsp;
            🟡 2 Dias = <b>Atenção</b> &nbsp;&nbsp;
            🟠 3 Dias = <b>Alerta</b> &nbsp;&nbsp;
            🔴 Mais que 3 Dias = <b>Atraso</b>
            </p>
            """,
            unsafe_allow_html=True
        )

        

                # FILTROS DA MEDIÇÃO
        dados_medicao = dados_prontidao.copy()

        col_ref_cliente, col_ref_pibernat = st.columns(2)

        with col_ref_cliente:
            opcoes_cliente = sorted(
                dados_medicao["referencia_cliente"]
                .dropna()
                .astype(str)
                .unique()
                .tolist()
            )

            filtro_ref_cliente = st.multiselect(
                "Referência Cliente",
                options=opcoes_cliente,
                placeholder="Selecione uma referência"
            )

        with col_ref_pibernat:
            opcoes_pibernat = sorted(
                dados_medicao["referencia_pibernat"]
                .dropna()
                .astype(str)
                .unique()
                .tolist()
            )

            filtro_ref_pibernat = st.multiselect(
                "Referência Pibernat",
                options=opcoes_pibernat,
                placeholder="Selecione uma referência"
            )

        # APLICAÇÃO DOS FILTROS
        if filtro_ref_cliente:
            dados_medicao = dados_medicao[
                dados_medicao["referencia_cliente"].astype(str).isin(filtro_ref_cliente)
            ]

        if filtro_ref_pibernat:
            dados_medicao = dados_medicao[
                dados_medicao["referencia_pibernat"].astype(str).isin(filtro_ref_pibernat)
            ]

        # TABELA - CONTROLE DE RECEBIMENTO DE PROFORMA
                # MÉTRICA: DIAS - RECEBIMENTO DE PROFORMA
        dados_medicao["Dias"] = pd.NA

        pedido = pd.to_datetime(
            dados_medicao["data_recebimento_pedido"],
            errors="coerce",
            utc=True
        ).dt.tz_convert("America/Sao_Paulo").dt.tz_localize(None)

        proforma = pd.to_datetime(
            dados_medicao["data_recebimento_proforma"],
            errors="coerce"
        )

        recusou = (
            dados_medicao["analise_proforma"].astype("string")
            == "Fornecedor recusou-se a enviar"
        )

        pendente = (
            (~recusou)
            & proforma.isna()
            & pedido.notna()
        )

        agora = pd.Timestamp.now(tz="America/Sao_Paulo").tz_localize(None)

        dados_medicao.loc[pendente, "Dias"] = dias_uteis(
            pedido[pendente],
            agora
        )

                        # MÉTRICA: FAROL - RECEBIMENTO DE PROFORMA
        dados_medicao["Farol"] = pd.NA

        dados_medicao.loc[
            dados_medicao["Dias"] < 1,
            "Farol"
        ] = "DENTRO DO PRAZO"

        dados_medicao.loc[
            dados_medicao["Dias"] == 1,
            "Farol"
        ] = "ATENÇÃO"

        dados_medicao.loc[
            dados_medicao["Dias"] == 2,
            "Farol"
        ] = "ALERTA"

        dados_medicao.loc[
            dados_medicao["Dias"] >= 3,
            "Farol"
        ] = "ATRASO"

        # FILTRO FIXO: SOMENTE FAROL PREENCHIDO
        dados_medicao = dados_medicao[
            dados_medicao["Farol"].notna()
        ].copy()
                # GRÁFICO - PERCENTUAL POR FAROL
        ordem_farol = ["DENTRO DO PRAZO", "ATENÇÃO", "ALERTA", "ATRASO"]

        cores_farol = {
            "DENTRO DO PRAZO": "#22C55E",
            "ATENÇÃO": "#FACC15",
            "ALERTA": "#F97316",
            "ATRASO": "#EF0000"
        }

        contagem_farol = (
            dados_medicao["Farol"]
            .value_counts()
            .reindex(ordem_farol)
            .fillna(0)
            .astype(int)
        )

        contagem_farol = contagem_farol[contagem_farol > 0]
        total_farol = int(contagem_farol.sum())

        col_grafico, col_qtd, _ = st.columns([1.3, 1, 2])

        with col_grafico:

            if total_farol > 0:

                fig_farol = go.Figure(
                    go.Pie(
                        labels=contagem_farol.index.tolist(),
                        values=contagem_farol.values.tolist(),
                        hole=0.6,
                        sort=False,
                        marker=dict(
                            colors=[cores_farol[f] for f in contagem_farol.index]
                        ),
                        textinfo="percent",
                        hovertemplate="%{label}<br>Qtd: %{value}<br>%{percent}<extra></extra>"
                    )
                )

                fig_farol.update_layout(
                    title=dict(text="<b>Percentual</b>", x=0.5, xanchor="center", font=dict(size=14)),
                    showlegend=False,
                    height=220,
                    margin=dict(t=40, b=5, l=5, r=5),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)"
                )

                st.plotly_chart(fig_farol, use_container_width=True)

            else:
                st.info("Nenhum registro com Farol para exibir no gráfico.")

        with col_qtd:

            legenda_html = "".join(
                f"""
                <div style='display:flex; align-items:center; gap:8px; margin:6px 0; font-size:14px;'>
                    <span style='width:12px; height:12px; border-radius:50%;
                                 background:{cores_farol[farol]}; display:inline-block;'></span>
                    {farol}: <b>{qtd}</b>
                </div>
                """
                for farol, qtd in contagem_farol.items()
            )

            st.markdown(
                f"""
                <div style='padding-top:40px;'>
                    <div style='font-size:16px; font-weight:700;'>Qtd</div>
                    <div style='font-size:48px; font-weight:800; line-height:1.1;'>{total_farol}</div>
                    <div style='margin-top:12px;'>{legenda_html}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        colunas_tabela = [
            "currentPhase",
            "referencia_cliente",
            "referencia_pibernat",
            "responsavel",
            "planta_do_importador",
            "categoria",
            "nome_do_exportador",
            "modal",
            "data_recebimento_pedido",
            "data_recebimento_proforma",
            "Dias",
            "Farol",
            "obsDescricao"
        
        ]

        # Verifica quais colunas estão disponíveis
        colunas_existentes = [
            coluna for coluna in colunas_tabela
            if coluna in dados_medicao.columns
        ]

            # Exibe a tabela
        if colunas_existentes:
            
                tabela_exibicao = dados_medicao[colunas_existentes].rename(columns={
                "currentPhase": "Status",
                "referencia_cliente": "Referência Cliente", 
                "referencia_pibernat": "Referência Pibernat",
                "responsavel": "Responsável",
                "planta_do_importador": "Planta",
                "categoria": "Categoria",
                "nome_do_exportador": "Exportador",
                "modal": "Modal",
                "data_recebimento_pedido": "Data Recebimento de Pedido",
                "data_recebimento_proforma": "Data Recebimento de Proforma",
                "obsDescricao" : "Observação"
                
        })
                # FORMATAÇÃO DAS DATAS
        for coluna in ["Data Recebimento de Pedido", "Data Recebimento de Proforma"]:
            if coluna in tabela_exibicao.columns:
                tabela_exibicao[coluna] = pd.to_datetime(
                    tabela_exibicao[coluna],
                    errors="coerce"
                ).dt.strftime("%d/%m/%Y")

                tabela_exibicao[coluna] = tabela_exibicao[coluna].fillna("")             
            
                # PERSONALIZAÇÃO DAS CORES DO FAROL
        def estilizar_farol(valor):

            if pd.isna(valor):
                return ""

            if "DENTRO DO PRAZO" in valor:
                return "background-color: #14532D; color: #FFFFFF; font-weight: bold;"

            elif "ALERTA" in valor:
                return "background-color: #854D0E; color: #FFFFFF; font-weight: bold;"

            elif "ATENÇÃO" in valor:
                return "background-color: #C2410C; color: #FFFFFF; font-weight: bold;"

            elif "ATRASO" in valor:
                return "background-color: #991B1B; color: #FFFFFF; font-weight: bold;"

            return ""

        tabela_estilizada = tabela_exibicao.style.map(
            estilizar_farol,
            subset=["Farol"]
        )

        st.dataframe(
            tabela_estilizada,
            use_container_width=True,
            hide_index=True
        )

        


        # Avisa se alguma coluna não foi encontrada
        colunas_faltantes = [
            coluna for coluna in colunas_tabela
            if coluna not in dados_medicao.columns
        ]

        if colunas_faltantes:
            st.warning(
                f"Colunas não encontradas no BigQuery: {', '.join(colunas_faltantes)}"
            )


        # ==========================================
        # MEDIÇÃO - CONTROLE CONFERÊNCIA DE PROFORMA
        # ==========================================

        st.divider()

        st.markdown(
            "<p style='font-size:16px; font-weight:600;'>📐 Medição: Controle Conferência de Proforma</p>",
            unsafe_allow_html=True
        )

        st.markdown(
            "<p style='font-size:13px; font-weight:600;'>⏱️ Instrução Prazo:</p>",
            unsafe_allow_html=True
        )

        st.markdown(
            """
            <p style='font-size:12px;'>
            🟢 Menos que 1 Dia = <b>Dentro do Prazo</b> &nbsp;&nbsp;
            🟡 2 Dias = <b>Atenção</b> &nbsp;&nbsp;
            🟠 3 Dias = <b>Alerta</b> &nbsp;&nbsp;
            🔴 Mais que 3 Dias = <b>Atraso</b>
            </p>
            """,
            unsafe_allow_html=True
        )

        # FILTROS DA CONFERÊNCIA
        dados_conf = dados_prontidao.copy()

        col_conf_cliente, col_conf_pibernat = st.columns(2)

        with col_conf_cliente:
            opcoes_cliente_conf = sorted(
                dados_conf["referencia_cliente"]
                .dropna()
                .astype(str)
                .unique()
                .tolist()
            )

            filtro_ref_cliente_conf = st.multiselect(
                "Referência Cliente",
                options=opcoes_cliente_conf,
                placeholder="Selecione uma referência",
                key="filtro_ref_cliente_conferencia"
            )

        with col_conf_pibernat:
            opcoes_pibernat_conf = sorted(
                dados_conf["referencia_pibernat"]
                .dropna()
                .astype(str)
                .unique()
                .tolist()
            )

            filtro_ref_pibernat_conf = st.multiselect(
                "Referência Pibernat",
                options=opcoes_pibernat_conf,
                placeholder="Selecione uma referência",
                key="filtro_ref_pibernat_conferencia"
            )

        # APLICAÇÃO DOS FILTROS
        if filtro_ref_cliente_conf:
            dados_conf = dados_conf[
                dados_conf["referencia_cliente"].astype(str).isin(filtro_ref_cliente_conf)
            ]

        if filtro_ref_pibernat_conf:
            dados_conf = dados_conf[
                dados_conf["referencia_pibernat"].astype(str).isin(filtro_ref_pibernat_conf)
            ]

        # MÉTRICA: DIAS - CONFERÊNCIA DE PROFORMA
        dados_conf["Dias"] = pd.NA

        # Data base: recebimento da proforma
        recebimento_proforma = pd.to_datetime(
            dados_conf["data_recebimento_proforma"],
            errors="coerce",
            utc=True
        ).dt.tz_convert("America/Sao_Paulo").dt.tz_localize(None)

        # Data de conclusão: conferência da proforma
        conferencia_proforma = pd.to_datetime(
            dados_conf["data_conferencia_proforma"],
            errors="coerce"
        )

        recusou_conf = (
            dados_conf["analise_proforma"].astype("string")
            == "Fornecedor recusou-se a enviar"
        )

        pendente_conf = (
            (~recusou_conf)
            & conferencia_proforma.isna()
            & recebimento_proforma.notna()
        )

        agora_conf = pd.Timestamp.now(tz="America/Sao_Paulo").tz_localize(None)

        dados_conf.loc[pendente_conf, "Dias"] = dias_uteis(
            recebimento_proforma[pendente_conf],
            agora_conf
        )

        # MÉTRICA: FAROL - CONFERÊNCIA DE PROFORMA
        dados_conf["Farol"] = pd.NA

        dados_conf.loc[dados_conf["Dias"] < 1, "Farol"] = "DENTRO DO PRAZO"
        dados_conf.loc[dados_conf["Dias"] == 1, "Farol"] = "ATENÇÃO"
        dados_conf.loc[dados_conf["Dias"] == 2, "Farol"] = "ALERTA"
        dados_conf.loc[dados_conf["Dias"] >= 3, "Farol"] = "ATRASO"

        # FILTRO FIXO: SOMENTE FAROL PREENCHIDO
        dados_conf = dados_conf[
            dados_conf["Farol"].notna()
        ].copy()

        # GRÁFICO - PERCENTUAL POR FAROL (CONFERÊNCIA)
        contagem_farol_conf = (
            dados_conf["Farol"]
            .value_counts()
            .reindex(ordem_farol)
            .fillna(0)
            .astype(int)
        )

        contagem_farol_conf = contagem_farol_conf[contagem_farol_conf > 0]
        total_farol_conf = int(contagem_farol_conf.sum())

        col_grafico_conf, col_qtd_conf, _ = st.columns([1.3, 1, 2])

        with col_grafico_conf:

            if total_farol_conf > 0:

                fig_farol_conf = go.Figure(
                    go.Pie(
                        labels=contagem_farol_conf.index.tolist(),
                        values=contagem_farol_conf.values.tolist(),
                        hole=0.6,
                        sort=False,
                        marker=dict(
                            colors=[cores_farol[f] for f in contagem_farol_conf.index]
                        ),
                        textinfo="percent",
                        hovertemplate="%{label}<br>Qtd: %{value}<br>%{percent}<extra></extra>"
                    )
                )

                fig_farol_conf.update_layout(
                    title=dict(text="<b>Percentual</b>", x=0.5, xanchor="center", font=dict(size=14)),
                    showlegend=False,
                    height=220,
                    margin=dict(t=40, b=5, l=5, r=5),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)"
                )

                st.plotly_chart(
                    fig_farol_conf,
                    use_container_width=True,
                    key="grafico_farol_conferencia"
                )

            else:
                st.info("Nenhum registro com Farol para exibir no gráfico.")

        with col_qtd_conf:

            legenda_html_conf = "".join(
                f"""
                <div style='display:flex; align-items:center; gap:8px; margin:6px 0; font-size:14px;'>
                    <span style='width:12px; height:12px; border-radius:50%;
                                 background:{cores_farol[farol]}; display:inline-block;'></span>
                    {farol}: <b>{qtd}</b>
                </div>
                """
                for farol, qtd in contagem_farol_conf.items()
            )

            st.markdown(
                f"""
                <div style='padding-top:25px;'>
                    <div style='font-size:16px; font-weight:700;'>Qtd</div>
                    <div style='font-size:36px; font-weight:800; line-height:1.1;'>{total_farol_conf}</div>
                    <div style='margin-top:12px;'>{legenda_html_conf}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        # TABELA - CONFERÊNCIA DE PROFORMA
        colunas_tabela_conf = [
            "currentPhase",
            "referencia_cliente",
            "referencia_pibernat",
            "responsavel",
            "planta_do_importador",
            "categoria",
            "nome_do_exportador",
            "modal",
            "data_recebimento_proforma",
            "data_conferencia_proforma",
            "Dias",
            "Farol",
            "obsDescricao"
        ]

        colunas_existentes_conf = [
            coluna for coluna in colunas_tabela_conf
            if coluna in dados_conf.columns
        ]

        if colunas_existentes_conf:

            tabela_conf = dados_conf[colunas_existentes_conf].rename(columns={
                "currentPhase": "Status",
                "referencia_cliente": "Referência Cliente",
                "referencia_pibernat": "Referência Pibernat",
                "responsavel": "Responsável",
                "planta_do_importador": "Planta",
                "categoria": "Categoria",
                "nome_do_exportador": "Exportador",
                "modal": "Modal",
                "data_recebimento_proforma": "Data Recebimento de Proforma",
                "data_conferencia_proforma": "Data Conferência de Proforma",
                "obsDescricao": "Observação"
            })

            # FORMATAÇÃO DAS DATAS
            for coluna in ["Data Recebimento de Proforma", "Data Conferência de Proforma"]:
                if coluna in tabela_conf.columns:
                    tabela_conf[coluna] = pd.to_datetime(
                        tabela_conf[coluna],
                        errors="coerce"
                    ).dt.strftime("%d/%m/%Y")

                    tabela_conf[coluna] = tabela_conf[coluna].fillna("")

            tabela_conf_estilizada = tabela_conf.style.map(
                estilizar_farol,
                subset=["Farol"]
            )

            st.dataframe(
                tabela_conf_estilizada,
                use_container_width=True,
                hide_index=True
            )

        # Avisa se alguma coluna não foi encontrada
        colunas_faltantes_conf = [
            coluna for coluna in colunas_tabela_conf
            if coluna not in dados_conf.columns
        ]

        if colunas_faltantes_conf:
            st.warning(
                f"Colunas não encontradas no BigQuery: {', '.join(colunas_faltantes_conf)}"
            )
    st.divider()
      
    # ==========================================
    # SEGUNDA DIVISÃO - PRÉ-ALERTA
    # ==========================================

    with aba_pre_alerta:

            dados_pre_alerta = df.copy()

     # FILTROS FIXOS EXCLUSIVOS DA PRÉ-ALERTA

        # 1. Data de recebimento do pedido preenchida
        # 2. Previsão de disponibilidade inicial vazia
        # 3. Cancelamento vazio ou igual a zero
        # 4. Excluir processos com status Conclusão

            cancelamento_pre = (
            dados_pre_alerta["cancelamento_de_processo"]
            .astype("string")
            .str.strip()
        )

            status_pre = (
            dados_pre_alerta["currentPhase"]
            .astype("string")
            .str.strip()
            .str.casefold()
        )

            dados_pre_alerta = dados_pre_alerta[
            dados_pre_alerta["data_recebimento_pedido"].notna()
            & dados_pre_alerta["prev_disponib_carga_inicial"].isna()
            & cancelamento_pre.isin(["", "0"])
            & status_pre.notna()
            & status_pre.ne("conclusão")
        ].copy()
        
            col1, col2, col3, col4 = st.columns(4)
        
                
              
                # FILTRO DE PERÍODO
            with col1:
        
                    st.markdown("**Período de abertura**")
        
                    data_inicial = st.date_input(
                        "Data inicial",
                        value=None,
                        format="DD/MM/YYYY",
                        key="data_inicial_pre_alerta"
                    )
        
                    data_final = st.date_input(
                        "Data final",
                        value=None,
                        format="DD/MM/YYYY",
                        key="data_final_pre_alerta"
                    )
        
                    # Aplicar o filtro quando as duas datas forem selecionadas
                    if data_inicial is not None and data_final is not None:
        
                        if data_inicial <= data_final:
        
                            dados_pre_alerta["data_abertura"] = pd.to_datetime(
                                dados_pre_alerta["data_abertura"],
                                errors="coerce"
                            )
        
                            dados_pre_alerta = dados_pre_alerta[
                                dados_pre_alerta["data_abertura"].dt.date.between(
                                    data_inicial,
                                    data_final
                                )
                            ]
        
                        else:
                            st.warning(
                                "A data inicial não pode ser maior que a data final."
                            )
        
        
        
                # FILTRO DE PLANTA
            with col2:
        
                    st.markdown("**Planta**")
        
                    if "planta_do_importador" in dados_pre_alerta.columns:
        
                        plantas = sorted(
                            dados_pre_alerta["planta_do_importador"].dropna().astype(str).unique()
                        )
        
                        planta = st.multiselect(
                            "Selecione a planta",
                            plantas,
                            key="filtro_planta_pre_alerta",
                            label_visibility="collapsed"
                        )
        
                        if planta:
                            dados_pre_alerta = dados_pre_alerta[
                                dados_pre_alerta["planta_do_importador"].astype(str).isin(planta)
                            ]
        
                    else:
                        st.warning("Campo planta não encontrado.")
        
                # FILTRO DE CATEGORIA
            with col3:
        
                    st.markdown("**Categoria**")
        
                    if "categoria" in dados_pre_alerta.columns:
        
                        categorias = sorted(
                            dados_pre_alerta["categoria"].dropna().astype(str).unique()
                        )
        
                        categoria = st.multiselect(
                            "Selecione a categoria",
                            categorias,
                            key="filtro_categoria_pre_alerta",
                            label_visibility="collapsed"
                        )
        
                        if categoria:
                            dados_pre_alerta = dados_pre_alerta[
                                dados_pre_alerta["categoria"].astype(str).isin(categoria)
                            ]
        
                    else:
                        st.warning("Campo categoria não encontrado.")
        
                # FILTRO DE RESPONSÁVEL
            with col4:
        
                    st.markdown("**Responsável**")
        
                    if "responsavel" in dados_pre_alerta.columns:
        
                        responsaveis = sorted(
                            dados_pre_alerta["responsavel"].dropna().astype(str).unique()
                        )
        
                        responsavel = st.multiselect(
                            "Selecione o responsável",
                            responsaveis,
                            key="filtro_responsavel_pre_alerta",
                            label_visibility="collapsed"
                        )
        
                        if responsavel:
                            dados_pre_alerta = dados_pre_alerta[
                                dados_pre_alerta["responsavel"].astype(str).isin(responsavel)
                            ]
        
                    else:
                        st.warning("Campo responsável não encontrado.")
        
            st.divider()
                    
        # ==========================================
        # MEDIÇÃO - CONTROLE DE DISPONIBILIDADE INICIAL
        # ==========================================

            st.markdown(
                "<p style='font-size:16px; font-weight:600;'>📐 Medição: Controle de Disponibilidade Inicial</p>",
                unsafe_allow_html=True
            )

            st.markdown(
                "<p style='font-size:13px; font-weight:600;'>⏱️ Instrução Prazo:</p>",
                unsafe_allow_html=True
            )

            st.markdown(
                """
                <p style='font-size:12px;'>
                🟢 Menos que 1 Dia = <b>Dentro do Prazo</b> &nbsp;&nbsp;
                🟡 2 Dias = <b>Atenção</b> &nbsp;&nbsp;
                🟠 3 Dias = <b>Alerta</b> &nbsp;&nbsp;
                🔴 Mais que 3 Dias = <b>Atraso</b>
                </p>
                """,
                unsafe_allow_html=True
            )

            # FILTROS DA DISPONIBILIDADE INICIAL
            dados_disp = dados_pre_alerta.copy()

            col_disp_cliente, col_disp_pibernat = st.columns(2)

            with col_disp_cliente:
                opcoes_cliente_disp = sorted(
                    dados_disp["referencia_cliente"]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )

                filtro_ref_cliente_disp = st.multiselect(
                    "Referência Cliente",
                    options=opcoes_cliente_disp,
                    placeholder="Selecione uma referência",
                    key="filtro_ref_cliente_disponibilidade"
                )

            with col_disp_pibernat:
                opcoes_pibernat_disp = sorted(
                    dados_disp["referencia_pibernat"]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )

                filtro_ref_pibernat_disp = st.multiselect(
                    "Referência Pibernat",
                    options=opcoes_pibernat_disp,
                    placeholder="Selecione uma referência",
                    key="filtro_ref_pibernat_disponibilidade"
                )

            # APLICAÇÃO DOS FILTROS
            if filtro_ref_cliente_disp:
                dados_disp = dados_disp[
                    dados_disp["referencia_cliente"].astype(str).isin(filtro_ref_cliente_disp)
                ]

            if filtro_ref_pibernat_disp:
                dados_disp = dados_disp[
                    dados_disp["referencia_pibernat"].astype(str).isin(filtro_ref_pibernat_disp)
                ]

            # MÉTRICA: DIAS - DISPONIBILIDADE INICIAL
            dados_disp["Dias"] = pd.NA

            pedido_disp = pd.to_datetime(
                dados_disp["data_recebimento_pedido"],
                errors="coerce",
                utc=True
            ).dt.tz_convert("America/Sao_Paulo").dt.tz_localize(None)

            prev_disp_inicial = pd.to_datetime(
                dados_disp["prev_disponib_carga_inicial"],
                errors="coerce"
            )


            pendente_disp = prev_disp_inicial.isna() & pedido_disp.notna()
            

            agora_disp = pd.Timestamp.now(tz="America/Sao_Paulo").tz_localize(None)

            dados_disp.loc[pendente_disp, "Dias"] = dias_uteis(
                pedido_disp[pendente_disp],
                agora_disp
            )

            # MÉTRICA: FAROL - DISPONIBILIDADE INICIAL
            dados_disp["Farol"] = pd.NA

            dados_disp.loc[dados_disp["Dias"] < 1, "Farol"] = "DENTRO DO PRAZO"
            dados_disp.loc[dados_disp["Dias"] == 1, "Farol"] = "ATENÇÃO"
            dados_disp.loc[dados_disp["Dias"] == 2, "Farol"] = "ALERTA"
            dados_disp.loc[dados_disp["Dias"] >= 3, "Farol"] = "ATRASO"

            # FILTRO FIXO: SOMENTE FAROL PREENCHIDO
            dados_disp = dados_disp[
                dados_disp["Farol"].notna()
            ].copy()

            # GRÁFICO - PERCENTUAL POR FAROL (DISPONIBILIDADE INICIAL)
            contagem_farol_disp = (
                dados_disp["Farol"]
                .value_counts()
                .reindex(ordem_farol)
                .fillna(0)
                .astype(int)
            )

            contagem_farol_disp = contagem_farol_disp[contagem_farol_disp > 0]
            total_farol_disp = int(contagem_farol_disp.sum())

            col_grafico_disp, col_qtd_disp, _ = st.columns([1.3, 1, 2])

            with col_grafico_disp:

                if total_farol_disp > 0:

                    fig_farol_disp = go.Figure(
                        go.Pie(
                            labels=contagem_farol_disp.index.tolist(),
                            values=contagem_farol_disp.values.tolist(),
                            hole=0.6,
                            sort=False,
                            marker=dict(
                                colors=[cores_farol[f] for f in contagem_farol_disp.index]
                            ),
                            textinfo="percent",
                            hovertemplate="%{label}<br>Qtd: %{value}<br>%{percent}<extra></extra>"
                        )
                    )

                    fig_farol_disp.update_layout(
                        title=dict(text="<b>Percentual</b>", x=0.5, xanchor="center", font=dict(size=14)),
                        showlegend=False,
                        height=220,
                        margin=dict(t=40, b=5, l=5, r=5),
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)"
                    )

                    st.plotly_chart(
                        fig_farol_disp,
                        use_container_width=True,
                        key="grafico_farol_disponibilidade"
                    )

                else:
                    st.info("Nenhum registro com Farol para exibir no gráfico.")

            with col_qtd_disp:

                legenda_html_disp = "".join(
                    f"""
                    <div style='display:flex; align-items:center; gap:8px; margin:6px 0; font-size:14px;'>
                        <span style='width:12px; height:12px; border-radius:50%;
                                    background:{cores_farol[farol]}; display:inline-block;'></span>
                        {farol}: <b>{qtd}</b>
                    </div>
                    """
                    for farol, qtd in contagem_farol_disp.items()
                )

                st.markdown(
                    f"""
                    <div style='padding-top:25px;'>
                        <div style='font-size:16px; font-weight:700;'>Qtd</div>
                        <div style='font-size:36px; font-weight:800; line-height:1.1;'>{total_farol_disp}</div>
                        <div style='margin-top:12px;'>{legenda_html_disp}</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            # TABELA - DISPONIBILIDADE INICIAL
            colunas_tabela_disp = [
                "currentPhase",
                "referencia_cliente",
                "referencia_pibernat",
                "responsavel",
                "planta_do_importador",
                "categoria",
                "nome_do_exportador",
                "modal",
                "data_recebimento_pedido",
                "prev_disponib_carga_inicial",
                "Dias",
                "Farol",
                "obsDescricao"
            ]

            colunas_existentes_disp = [
                coluna for coluna in colunas_tabela_disp
                if coluna in dados_disp.columns
            ]

            if colunas_existentes_disp:

                tabela_disp = dados_disp[colunas_existentes_disp].rename(columns={
                    "currentPhase": "Status",
                    "referencia_cliente": "Referência Cliente",
                    "referencia_pibernat": "Referência Pibernat",
                    "responsavel": "Responsável",
                    "planta_do_importador": "Planta",
                    "categoria": "Categoria",
                    "nome_do_exportador": "Exportador",
                    "modal": "Modal",
                    "data_recebimento_pedido": "Data Recebimento de Pedido",
                    "prev_disponib_carga_inicial": "Previsão Disponibilidade Carga Inicial",
                    "obsDescricao": "Observação"
                })

                # FORMATAÇÃO DAS DATAS
                for coluna in ["Data Recebimento de Pedido", "Previsão Disponibilidade Carga Inicial"]:
                    if coluna in tabela_disp.columns:
                        tabela_disp[coluna] = pd.to_datetime(
                            tabela_disp[coluna],
                            errors="coerce"
                        ).dt.strftime("%d/%m/%Y")

                        tabela_disp[coluna] = tabela_disp[coluna].fillna("")

                tabela_disp_estilizada = tabela_disp.style.map(
                    estilizar_farol,
                    subset=["Farol"]
                )

                st.dataframe(
                    tabela_disp_estilizada,
                    use_container_width=True,
                    hide_index=True
                )

            # Avisa se alguma coluna não foi encontrada
            colunas_faltantes_disp = [
                coluna for coluna in colunas_tabela_disp
                if coluna not in dados_disp.columns
            ]

            if colunas_faltantes_disp:
                st.warning(
                    f"Colunas não encontradas no BigQuery: {', '.join(colunas_faltantes_disp)}"
                )    

            # ==========================================
            # MEDIÇÃO - CONTROLE DE CONFIRMAÇÃO DE PRONTIDÃO
            # ==========================================

            st.divider()

            st.markdown(
                "<p style='font-size:16px; font-weight:600;'>📐 Medição: Controle de Confirmação de Prontidão</p>",
                unsafe_allow_html=True
            )

            st.markdown(
                "<p style='font-size:13px; font-weight:600;'>⏱️ Instrução Prazo:</p>",
                unsafe_allow_html=True
            )

            st.markdown(
                """
                <p style='font-size:12px;'>
                🟢 Menos que 1 Dia = <b>Dentro do Prazo</b> &nbsp;&nbsp;
                🟡 2 Dias = <b>Atenção</b> &nbsp;&nbsp;
                🟠 3 Dias = <b>Alerta</b> &nbsp;&nbsp;
                🔴 Mais que 3 Dias = <b>Atraso</b>
                </p>
                """,
                unsafe_allow_html=True
            )

            # BASE DA CONFIRMAÇÃO DE PRONTIDÃO
            # (parte de df, pois a Pré-Alerta já removeu quem tem prev_disponib_carga_inicial)
            dados_cp = df.copy()

            # FILTROS GERAIS DA ABA (período, planta, categoria e responsável)
            if data_inicial is not None and data_final is not None and data_inicial <= data_final:
                dados_cp["data_abertura"] = pd.to_datetime(
                    dados_cp["data_abertura"],
                    errors="coerce"
                )

                dados_cp = dados_cp[
                    dados_cp["data_abertura"].dt.date.between(
                        data_inicial,
                        data_final
                    )
                ]

            if planta:
                dados_cp = dados_cp[
                    dados_cp["planta_do_importador"].astype(str).isin(planta)
                ]

            if categoria:
                dados_cp = dados_cp[
                    dados_cp["categoria"].astype(str).isin(categoria)
                ]

            if responsavel:
                dados_cp = dados_cp[
                    dados_cp["responsavel"].astype(str).isin(responsavel)
                ]

            # FILTROS FIXOS DA CONFIRMAÇÃO DE PRONTIDÃO
            # 1. Previsão inicial preenchida
            # 2. Previsão atual vazia
            # 3. Cancelamento vazio ou igual a zero
            # 4. Excluir processos com status Conclusão
            cancelamento_cp = (
                dados_cp["cancelamento_de_processo"]
                .astype("string")
                .str.strip()
            )

            status_cp = (
                dados_cp["currentPhase"]
                .astype("string")
                .str.strip()
                .str.casefold()
            )

            prev_inicial_cp = pd.to_datetime(
                dados_cp["prev_disponib_carga_inicial"],
                errors="coerce"
            )

            prev_atual_cp = pd.to_datetime(
                dados_cp["prev_disponib_carga_atual"],
                errors="coerce"
            )

            dados_cp = dados_cp[
                prev_inicial_cp.notna()
                & prev_atual_cp.isna()
                & cancelamento_cp.isin(["", "0"])
                & status_cp.notna()
                & status_cp.ne("conclusão")
            ].copy()

            # FILTROS DA CONFIRMAÇÃO DE PRONTIDÃO
            col_cp_cliente, col_cp_pibernat = st.columns(2)

            with col_cp_cliente:
                opcoes_cliente_cp = sorted(
                    dados_cp["referencia_cliente"]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )

                filtro_ref_cliente_cp = st.multiselect(
                    "Referência Cliente",
                    options=opcoes_cliente_cp,
                    placeholder="Selecione uma referência",
                    key="filtro_ref_cliente_confirmacao_prontidao"
                )

            with col_cp_pibernat:
                opcoes_pibernat_cp = sorted(
                    dados_cp["referencia_pibernat"]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )

                filtro_ref_pibernat_cp = st.multiselect(
                    "Referência Pibernat",
                    options=opcoes_pibernat_cp,
                    placeholder="Selecione uma referência",
                    key="filtro_ref_pibernat_confirmacao_prontidao"
                )

            # APLICAÇÃO DOS FILTROS
            if filtro_ref_cliente_cp:
                dados_cp = dados_cp[
                    dados_cp["referencia_cliente"].astype(str).isin(filtro_ref_cliente_cp)
                ]

            if filtro_ref_pibernat_cp:
                dados_cp = dados_cp[
                    dados_cp["referencia_pibernat"].astype(str).isin(filtro_ref_pibernat_cp)
                ]

            # MÉTRICA: DIAS - CONFIRMAÇÃO DE PRONTIDÃO
            dados_cp["Dias"] = pd.NA

            inicial_cp = pd.to_datetime(
                dados_cp["prev_disponib_carga_inicial"],
                errors="coerce"
            )

            atual_cp = pd.to_datetime(
                dados_cp["prev_disponib_carga_atual"],
                errors="coerce"
            )

            pendente_cp = atual_cp.isna() & inicial_cp.notna()

            agora_cp = pd.Timestamp.now(tz="America/Sao_Paulo").tz_localize(None)

            dados_cp.loc[pendente_cp, "Dias"] = dias_uteis(
                inicial_cp[pendente_cp],
                agora_cp
            )

            # MÉTRICA: FAROL - CONFIRMAÇÃO DE PRONTIDÃO
            dados_cp["Farol"] = pd.NA

            dados_cp.loc[dados_cp["Dias"] < 1, "Farol"] = "DENTRO DO PRAZO"
            dados_cp.loc[dados_cp["Dias"] == 1, "Farol"] = "ATENÇÃO"
            dados_cp.loc[dados_cp["Dias"] == 2, "Farol"] = "ALERTA"
            dados_cp.loc[dados_cp["Dias"] >= 3, "Farol"] = "ATRASO"

            # FILTRO FIXO: SOMENTE FAROL PREENCHIDO
            dados_cp = dados_cp[
                dados_cp["Farol"].notna()
            ].copy()

            # GRÁFICO - PERCENTUAL POR FAROL (CONFIRMAÇÃO DE PRONTIDÃO)
            contagem_farol_cp = (
                dados_cp["Farol"]
                .value_counts()
                .reindex(ordem_farol)
                .fillna(0)
                .astype(int)
            )

            contagem_farol_cp = contagem_farol_cp[contagem_farol_cp > 0]
            total_farol_cp = int(contagem_farol_cp.sum())

            col_grafico_cp, col_qtd_cp, _ = st.columns([1.3, 1, 2])

            with col_grafico_cp:

                if total_farol_cp > 0:

                    fig_farol_cp = go.Figure(
                        go.Pie(
                            labels=contagem_farol_cp.index.tolist(),
                            values=contagem_farol_cp.values.tolist(),
                            hole=0.6,
                            sort=False,
                            marker=dict(
                                colors=[cores_farol[f] for f in contagem_farol_cp.index]
                            ),
                            textinfo="percent",
                            hovertemplate="%{label}<br>Qtd: %{value}<br>%{percent}<extra></extra>"
                        )
                    )

                    fig_farol_cp.update_layout(
                        title=dict(text="<b>Percentual</b>", x=0.5, xanchor="center", font=dict(size=14)),
                        showlegend=False,
                        height=220,
                        margin=dict(t=40, b=5, l=5, r=5),
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)"
                    )

                    st.plotly_chart(
                        fig_farol_cp,
                        use_container_width=True,
                        key="grafico_farol_confirmacao_prontidao"
                    )

                else:
                    st.info("Nenhum registro com Farol para exibir no gráfico.")

            with col_qtd_cp:

                legenda_html_cp = "".join(
                    f"""
                    <div style='display:flex; align-items:center; gap:8px; margin:6px 0; font-size:14px;'>
                        <span style='width:12px; height:12px; border-radius:50%;
                                     background:{cores_farol[farol]}; display:inline-block;'></span>
                        {farol}: <b>{qtd}</b>
                    </div>
                    """
                    for farol, qtd in contagem_farol_cp.items()
                )

                st.markdown(
                    f"""
                    <div style='padding-top:25px;'>
                        <div style='font-size:16px; font-weight:700;'>Qtd</div>
                        <div style='font-size:36px; font-weight:800; line-height:1.1;'>{total_farol_cp}</div>
                        <div style='margin-top:12px;'>{legenda_html_cp}</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            # TABELA - CONFIRMAÇÃO DE PRONTIDÃO
            colunas_tabela_cp = [
                "currentPhase",
                "referencia_cliente",
                "referencia_pibernat",
                "responsavel",
                "planta_do_importador",
                "categoria",
                "nome_do_exportador",
                "modal",
                "prev_disponib_carga_inicial",
                "prev_disponib_carga_atual",
                "Dias",
                "Farol",
                "obsDescricao"
            ]

            colunas_existentes_cp = [
                coluna for coluna in colunas_tabela_cp
                if coluna in dados_cp.columns
            ]

            if colunas_existentes_cp:

                tabela_cp = dados_cp[colunas_existentes_cp].rename(columns={
                    "currentPhase": "Status",
                    "referencia_cliente": "Referência Cliente",
                    "referencia_pibernat": "Referência Pibernat",
                    "responsavel": "Responsável",
                    "planta_do_importador": "Planta",
                    "categoria": "Categoria",
                    "nome_do_exportador": "Exportador",
                    "modal": "Modal",
                    "prev_disponib_carga_inicial": "Previsão Disponibilidade Carga Inicial",
                    "prev_disponib_carga_atual": "Previsão Disponibilidade Carga Atual",
                    "obsDescricao": "Observação"
                })

                # FORMATAÇÃO DAS DATAS
                for coluna in [
                    "Previsão Disponibilidade Carga Inicial",
                    "Previsão Disponibilidade Carga Atual"
                ]:
                    if coluna in tabela_cp.columns:
                        tabela_cp[coluna] = pd.to_datetime(
                            tabela_cp[coluna],
                            errors="coerce"
                        ).dt.strftime("%d/%m/%Y")

                        tabela_cp[coluna] = tabela_cp[coluna].fillna("")

                tabela_cp_estilizada = tabela_cp.style.map(
                    estilizar_farol,
                    subset=["Farol"]
                )

                st.dataframe(
                    tabela_cp_estilizada,
                    use_container_width=True,
                    hide_index=True
                )

            # AVISA SE ALGUMA COLUNA NÃO FOI ENCONTRADA
            colunas_faltantes_cp = [
                coluna for coluna in colunas_tabela_cp
                if coluna not in dados_cp.columns
            ]

            if colunas_faltantes_cp:
                st.warning(
                    f"Colunas não encontradas no BigQuery: {', '.join(colunas_faltantes_cp)}"
                )


            # ==========================================
            # MEDIÇÃO - CONTROLE DE BOOKING
            # ==========================================

            st.divider()

            st.markdown(
                "<p style='font-size:16px; font-weight:600;'>📐 Medição: Controle de Booking</p>",
                unsafe_allow_html=True
            )

            st.markdown(
                "<p style='font-size:13px; font-weight:600;'>⏱️ Instrução Prazo:</p>",
                unsafe_allow_html=True
            )

            st.markdown(
                """
                <p style='font-size:12px;'>
                🟢 Menos que 1 Dia = <b>Dentro do Prazo</b> &nbsp;&nbsp;
                🟡 2 Dias = <b>Atenção</b> &nbsp;&nbsp;
                🟠 3 Dias = <b>Alerta</b> &nbsp;&nbsp;
                🔴 Mais que 3 Dias = <b>Atraso</b>
                </p>
                """,
                unsafe_allow_html=True
            )

            # BASE DO BOOKING
            dados_bk = df.copy()

            # FILTROS GERAIS DA ABA (período, planta, categoria e responsável)
            if data_inicial is not None and data_final is not None and data_inicial <= data_final:
                dados_bk["data_abertura"] = pd.to_datetime(
                    dados_bk["data_abertura"],
                    errors="coerce"
                )

                dados_bk = dados_bk[
                    dados_bk["data_abertura"].dt.date.between(
                        data_inicial,
                        data_final
                    )
                ]

            if planta:
                dados_bk = dados_bk[
                    dados_bk["planta_do_importador"].astype(str).isin(planta)
                ]

            if categoria:
                dados_bk = dados_bk[
                    dados_bk["categoria"].astype(str).isin(categoria)
                ]

            if responsavel:
                dados_bk = dados_bk[
                    dados_bk["responsavel"].astype(str).isin(responsavel)
                ]
            # FILTRO FIXO: EXCLUIR PROCESSOS COM STATUS CONCLUSÃO
            status_bk = (
                dados_bk["currentPhase"]
                .astype("string")
                .str.strip()
                .str.casefold()
            )

            dados_bk = dados_bk[
                status_bk.ne("conclusão") | status_bk.isna()
            ].copy()

            # FILTROS DE REFERÊNCIA DO BOOKING
            col_bk_cliente, col_bk_pibernat = st.columns(2)

            with col_bk_cliente:
                opcoes_cliente_bk = sorted(
                    dados_bk["referencia_cliente"]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )

                filtro_ref_cliente_bk = st.multiselect(
                    "Referência Cliente",
                    options=opcoes_cliente_bk,
                    placeholder="Selecione uma referência",
                    key="filtro_ref_cliente_booking"
                )

            with col_bk_pibernat:
                opcoes_pibernat_bk = sorted(
                    dados_bk["referencia_pibernat"]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )

                filtro_ref_pibernat_bk = st.multiselect(
                    "Referência Pibernat",
                    options=opcoes_pibernat_bk,
                    placeholder="Selecione uma referência",
                    key="filtro_ref_pibernat_booking"
                )

            # APLICAÇÃO DOS FILTROS
            if filtro_ref_cliente_bk:
                dados_bk = dados_bk[
                    dados_bk["referencia_cliente"].astype(str).isin(filtro_ref_cliente_bk)
                ]

            if filtro_ref_pibernat_bk:
                dados_bk = dados_bk[
                    dados_bk["referencia_pibernat"].astype(str).isin(filtro_ref_pibernat_bk)
                ]

            # MÉTRICA: DIAS - BOOKING
            dados_bk["Dias"] = pd.NA

            modal_bk = (
                dados_bk["modal"]
                .astype("string")
                .str.strip()
                .str.casefold()
            )

            eh_maritimo_bk = (modal_bk == "marítimo").fillna(False)
            eh_aereo_rodo_bk = modal_bk.isin(["aéreo", "rodoviário"]).fillna(False)

            carga_origem_bk = pd.to_datetime(
                dados_bk["carga_disponivel_origem"],
                errors="coerce"
            )

            booking_vazio_bk = dados_bk["data_confirmacao_booking"].isna()
            embarque_vazio_bk = dados_bk["data_efetiva_embarque"].isna()

            # Marítimo: sem confirmação de booking
            # Aéreo / Rodoviário: sem embarque efetivo
            pendente_bk = carga_origem_bk.notna() & (
                (eh_maritimo_bk & booking_vazio_bk)
                | (eh_aereo_rodo_bk & embarque_vazio_bk)
            )

            agora_bk = pd.Timestamp.now(tz="America/Sao_Paulo").tz_localize(None)

            dados_bk.loc[pendente_bk, "Dias"] = dias_uteis(
                carga_origem_bk[pendente_bk],
                agora_bk
            )

            # MÉTRICA: FAROL - BOOKING
            dados_bk["Farol"] = pd.NA

            dados_bk.loc[dados_bk["Dias"] < 1, "Farol"] = "DENTRO DO PRAZO"
            dados_bk.loc[dados_bk["Dias"] == 1, "Farol"] = "ATENÇÃO"
            dados_bk.loc[dados_bk["Dias"] == 2, "Farol"] = "ALERTA"
            dados_bk.loc[dados_bk["Dias"] >= 3, "Farol"] = "ATRASO"

            # FILTRO FIXO: SOMENTE FAROL PREENCHIDO
            dados_bk = dados_bk[
                dados_bk["Farol"].notna()
            ].copy()

            # GRÁFICO - PERCENTUAL POR FAROL (BOOKING)
            contagem_farol_bk = (
                dados_bk["Farol"]
                .value_counts()
                .reindex(ordem_farol)
                .fillna(0)
                .astype(int)
            )

            contagem_farol_bk = contagem_farol_bk[contagem_farol_bk > 0]
            total_farol_bk = int(contagem_farol_bk.sum())

            col_grafico_bk, col_qtd_bk, _ = st.columns([1.3, 1, 2])

            with col_grafico_bk:

                if total_farol_bk > 0:

                    fig_farol_bk = go.Figure(
                        go.Pie(
                            labels=contagem_farol_bk.index.tolist(),
                            values=contagem_farol_bk.values.tolist(),
                            hole=0.6,
                            sort=False,
                            marker=dict(
                                colors=[cores_farol[f] for f in contagem_farol_bk.index]
                            ),
                            textinfo="percent",
                            hovertemplate="%{label}<br>Qtd: %{value}<br>%{percent}<extra></extra>"
                        )
                    )

                    fig_farol_bk.update_layout(
                        title=dict(text="<b>Percentual</b>", x=0.5, xanchor="center", font=dict(size=14)),
                        showlegend=False,
                        height=220,
                        margin=dict(t=40, b=5, l=5, r=5),
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)"
                    )

                    st.plotly_chart(
                        fig_farol_bk,
                        use_container_width=True,
                        key="grafico_farol_booking"
                    )

                else:
                    st.info("Nenhum registro com Farol para exibir no gráfico.")

            with col_qtd_bk:

                legenda_html_bk = "".join(
                    f"""
                    <div style='display:flex; align-items:center; gap:8px; margin:6px 0; font-size:14px;'>
                        <span style='width:12px; height:12px; border-radius:50%;
                                     background:{cores_farol[farol]}; display:inline-block;'></span>
                        {farol}: <b>{qtd}</b>
                    </div>
                    """
                    for farol, qtd in contagem_farol_bk.items()
                )

                st.markdown(
                    f"""
                    <div style='padding-top:25px;'>
                        <div style='font-size:16px; font-weight:700;'>Qtd</div>
                        <div style='font-size:36px; font-weight:800; line-height:1.1;'>{total_farol_bk}</div>
                        <div style='margin-top:12px;'>{legenda_html_bk}</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            # TABELA - BOOKING
            colunas_tabela_bk = [
                "currentPhase",
                "referencia_cliente",
                "referencia_pibernat",
                "responsavel",
                "planta_do_importador",
                "categoria",
                "nome_do_exportador",
                "modal",
                "carga_disponivel_origem",
                "data_confirmacao_booking",
                "data_efetiva_embarque",
                "Dias",
                "Farol",
                "obsDescricao"
            ]

            colunas_existentes_bk = [
                coluna for coluna in colunas_tabela_bk
                if coluna in dados_bk.columns
            ]

            if colunas_existentes_bk:

                tabela_bk = dados_bk[colunas_existentes_bk].rename(columns={
                    "currentPhase": "Status",
                    "referencia_cliente": "Referência Cliente",
                    "referencia_pibernat": "Referência Pibernat",
                    "responsavel": "Responsável",
                    "planta_do_importador": "Planta",
                    "categoria": "Categoria",
                    "nome_do_exportador": "Exportador",
                    "modal": "Modal",
                    "carga_disponivel_origem": "Carga Disponível na Origem",
                    "data_confirmacao_booking": "Data Confirmação Booking",
                    "data_efetiva_embarque": "Data Efetiva Embarque",
                    "obsDescricao": "Observação"
                })

                # FORMATAÇÃO DAS DATAS
                for coluna in [
                    "Carga Disponível na Origem",
                    "Data Confirmação Booking",
                    "Data Efetiva Embarque"
                ]:
                    if coluna in tabela_bk.columns:
                        tabela_bk[coluna] = pd.to_datetime(
                            tabela_bk[coluna],
                            errors="coerce"
                        ).dt.strftime("%d/%m/%Y")

                        tabela_bk[coluna] = tabela_bk[coluna].fillna("")

                tabela_bk_estilizada = tabela_bk.style.map(
                    estilizar_farol,
                    subset=["Farol"]
                )

                st.dataframe(
                    tabela_bk_estilizada,
                    use_container_width=True,
                    hide_index=True
                )

            # AVISA SE ALGUMA COLUNA NÃO FOI ENCONTRADA
            colunas_faltantes_bk = [
                coluna for coluna in colunas_tabela_bk
                if coluna not in dados_bk.columns
            ]

            if colunas_faltantes_bk:
                st.warning(
                    f"Colunas não encontradas no BigQuery: {', '.join(colunas_faltantes_bk)}"
                )


            # ==========================================
            # MEDIÇÃO - CONTROLE DE RECEBIMENTO DE CÓPIA DE DOCUMENTOS
            # ==========================================

            st.divider()

            st.markdown(
                "<p style='font-size:16px; font-weight:600;'>📐 Medição: Controle de Recebimento de Cópia de Documentos</p>",
                unsafe_allow_html=True
            )

            st.markdown(
                "<p style='font-size:13px; font-weight:600;'>⏱️ Instrução Prazo:</p>",
                unsafe_allow_html=True
            )

            st.markdown(
                """
                <p style='font-size:12px;'>
                🟢 Menos que 1 Dia = <b>Dentro do Prazo</b> &nbsp;&nbsp;
                🟡 2 Dias = <b>Atenção</b> &nbsp;&nbsp;
                🟠 3 Dias = <b>Alerta</b> &nbsp;&nbsp;
                🔴 Mais que 3 Dias = <b>Atraso</b>
                </p>
                """,
                unsafe_allow_html=True
            )

            # BASE DO CONTROLE DE CÓPIA DE DOCUMENTOS
            dados_cd = df.copy()

            # FILTROS GERAIS DA ABA (período, planta, categoria e responsável)
            if data_inicial is not None and data_final is not None and data_inicial <= data_final:
                dados_cd["data_abertura"] = pd.to_datetime(
                    dados_cd["data_abertura"],
                    errors="coerce"
                )

                dados_cd = dados_cd[
                    dados_cd["data_abertura"].dt.date.between(
                        data_inicial,
                        data_final
                    )
                ]

            if planta:
                dados_cd = dados_cd[
                    dados_cd["planta_do_importador"].astype(str).isin(planta)
                ]

            if categoria:
                dados_cd = dados_cd[
                    dados_cd["categoria"].astype(str).isin(categoria)
                ]

            if responsavel:
                dados_cd = dados_cd[
                    dados_cd["responsavel"].astype(str).isin(responsavel)
                ]

            # FILTRO FIXO: EXCLUIR PROCESSOS COM STATUS CONCLUSÃO
            status_cd = (
                dados_cd["currentPhase"]
                .astype("string")
                .str.strip()
                .str.casefold()
            )

            dados_cd = dados_cd[
                status_cd.ne("conclusão") | status_cd.isna()
            ].copy()

            # FILTROS DE REFERÊNCIA
            col_cd_cliente, col_cd_pibernat = st.columns(2)

            with col_cd_cliente:
                opcoes_cliente_cd = sorted(
                    dados_cd["referencia_cliente"]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )

                filtro_ref_cliente_cd = st.multiselect(
                    "Referência Cliente",
                    options=opcoes_cliente_cd,
                    placeholder="Selecione uma referência",
                    key="filtro_ref_cliente_copia_documentos"
                )

            with col_cd_pibernat:
                opcoes_pibernat_cd = sorted(
                    dados_cd["referencia_pibernat"]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )

                filtro_ref_pibernat_cd = st.multiselect(
                    "Referência Pibernat",
                    options=opcoes_pibernat_cd,
                    placeholder="Selecione uma referência",
                    key="filtro_ref_pibernat_copia_documentos"
                )

            # APLICAÇÃO DOS FILTROS
            if filtro_ref_cliente_cd:
                dados_cd = dados_cd[
                    dados_cd["referencia_cliente"].astype(str).isin(filtro_ref_cliente_cd)
                ]

            if filtro_ref_pibernat_cd:
                dados_cd = dados_cd[
                    dados_cd["referencia_pibernat"].astype(str).isin(filtro_ref_pibernat_cd)
                ]

            # MÉTRICA: DIAS - RECEBIMENTO DE CÓPIA DE DOCUMENTOS
            dados_cd["Dias"] = pd.NA

            carga_origem_cd = pd.to_datetime(
                dados_cd["carga_disponivel_origem"],
                errors="coerce"
            )

            copia_vazia_cd = dados_cd["data_receb_copia_documentos"].isna()

            # Pendente: carga disponível na origem preenchida e cópia ainda não recebida
            pendente_cd = carga_origem_cd.notna() & copia_vazia_cd

            agora_cd = pd.Timestamp.now(tz="America/Sao_Paulo").tz_localize(None)

            dados_cd.loc[pendente_cd, "Dias"] = dias_uteis(
                carga_origem_cd[pendente_cd],
                agora_cd
            )

            # MÉTRICA: FAROL - RECEBIMENTO DE CÓPIA DE DOCUMENTOS
            dados_cd["Farol"] = pd.NA

            dados_cd.loc[dados_cd["Dias"] < 1, "Farol"] = "DENTRO DO PRAZO"
            dados_cd.loc[dados_cd["Dias"] == 1, "Farol"] = "ATENÇÃO"
            dados_cd.loc[dados_cd["Dias"] == 2, "Farol"] = "ALERTA"
            dados_cd.loc[dados_cd["Dias"] >= 3, "Farol"] = "ATRASO"

            # FILTRO FIXO: SOMENTE FAROL PREENCHIDO
            dados_cd = dados_cd[
                dados_cd["Farol"].notna()
            ].copy()

            # GRÁFICO - PERCENTUAL POR FAROL (CÓPIA DE DOCUMENTOS)
            contagem_farol_cd = (
                dados_cd["Farol"]
                .value_counts()
                .reindex(ordem_farol)
                .fillna(0)
                .astype(int)
            )

            contagem_farol_cd = contagem_farol_cd[contagem_farol_cd > 0]
            total_farol_cd = int(contagem_farol_cd.sum())

            col_grafico_cd, col_qtd_cd, _ = st.columns([1.3, 1, 2])

            with col_grafico_cd:

                if total_farol_cd > 0:

                    fig_farol_cd = go.Figure(
                        go.Pie(
                            labels=contagem_farol_cd.index.tolist(),
                            values=contagem_farol_cd.values.tolist(),
                            hole=0.6,
                            sort=False,
                            marker=dict(
                                colors=[cores_farol[f] for f in contagem_farol_cd.index]
                            ),
                            textinfo="percent",
                            hovertemplate="%{label}<br>Qtd: %{value}<br>%{percent}<extra></extra>"
                        )
                    )

                    fig_farol_cd.update_layout(
                        title=dict(text="<b>Percentual</b>", x=0.5, xanchor="center", font=dict(size=14)),
                        showlegend=False,
                        height=220,
                        margin=dict(t=40, b=5, l=5, r=5),
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)"
                    )

                    st.plotly_chart(
                        fig_farol_cd,
                        use_container_width=True,
                        key="grafico_farol_copia_documentos"
                    )

                else:
                    st.info("Nenhum registro com Farol para exibir no gráfico.")

            with col_qtd_cd:

                legenda_html_cd = "".join(
                    f"""
                    <div style='display:flex; align-items:center; gap:8px; margin:6px 0; font-size:14px;'>
                        <span style='width:12px; height:12px; border-radius:50%;
                                     background:{cores_farol[farol]}; display:inline-block;'></span>
                        {farol}: <b>{qtd}</b>
                    </div>
                    """
                    for farol, qtd in contagem_farol_cd.items()
                )

                st.markdown(
                    f"""
                    <div style='padding-top:25px;'>
                        <div style='font-size:16px; font-weight:700;'>Qtd</div>
                        <div style='font-size:36px; font-weight:800; line-height:1.1;'>{total_farol_cd}</div>
                        <div style='margin-top:12px;'>{legenda_html_cd}</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            # TABELA - RECEBIMENTO DE CÓPIA DE DOCUMENTOS
            colunas_tabela_cd = [
                "currentPhase",
                "referencia_cliente",
                "referencia_pibernat",
                "responsavel",
                "planta_do_importador",
                "categoria",
                "nome_do_exportador",
                "modal",
                "carga_disponivel_origem",
                "data_receb_copia_documentos",
                "Dias",
                "Farol",
                "obsDescricao"
            ]

            colunas_existentes_cd = [
                coluna for coluna in colunas_tabela_cd
                if coluna in dados_cd.columns
            ]

            if colunas_existentes_cd:

                tabela_cd = dados_cd[colunas_existentes_cd].rename(columns={
                    "currentPhase": "Status",
                    "referencia_cliente": "Referência Cliente",
                    "referencia_pibernat": "Referência Pibernat",
                    "responsavel": "Responsável",
                    "planta_do_importador": "Planta",
                    "categoria": "Categoria",
                    "nome_do_exportador": "Exportador",
                    "modal": "Modal",
                    "carga_disponivel_origem": "Carga Disponível na Origem",
                    "data_receb_copia_documentos": "Data Recebimento Cópia de Documentos",
                    "obsDescricao": "Observação"
                })

                # FORMATAÇÃO DAS DATAS
                for coluna in [
                    "Carga Disponível na Origem",
                    "Data Recebimento Cópia de Documentos"
                ]:
                    if coluna in tabela_cd.columns:
                        tabela_cd[coluna] = pd.to_datetime(
                            tabela_cd[coluna],
                            errors="coerce"
                        ).dt.strftime("%d/%m/%Y")

                        tabela_cd[coluna] = tabela_cd[coluna].fillna("")

                tabela_cd_estilizada = tabela_cd.style.map(
                    estilizar_farol,
                    subset=["Farol"]
                )

                st.dataframe(
                    tabela_cd_estilizada,
                    use_container_width=True,
                    hide_index=True
                )

            # AVISA SE ALGUMA COLUNA NÃO FOI ENCONTRADA
            colunas_faltantes_cd = [
                coluna for coluna in colunas_tabela_cd
                if coluna not in dados_cd.columns
            ]

            if colunas_faltantes_cd:
                st.warning(
                    f"Colunas não encontradas no BigQuery: {', '.join(colunas_faltantes_cd)}"
                )

            # ==========================================
            # MEDIÇÃO - CONTROLE DE APROVAÇÃO DE CÓPIA DE DOCUMENTOS
            # ==========================================

            st.divider()

            st.markdown(
                "<p style='font-size:16px; font-weight:600;'>📐 Medição: Controle de Aprovação de Cópia de Documentos</p>",
                unsafe_allow_html=True
            )

            st.markdown(
                "<p style='font-size:13px; font-weight:600;'>⏱️ Instrução Prazo:</p>",
                unsafe_allow_html=True
            )

            st.markdown(
                """
                <p style='font-size:12px;'>
                🟢 Menos que 1 Dia = <b>Dentro do Prazo</b> &nbsp;&nbsp;
                🟡 2 Dias = <b>Atenção</b> &nbsp;&nbsp;
                🟠 3 Dias = <b>Alerta</b> &nbsp;&nbsp;
                🔴 Mais que 3 Dias = <b>Atraso</b>
                </p>
                """,
                unsafe_allow_html=True
            )

            # BASE DO CONTROLE DE APROVAÇÃO DE CÓPIA DE DOCUMENTOS
            dados_ap = df.copy()

            # FILTROS GERAIS DA ABA (período, planta, categoria e responsável)
            if data_inicial is not None and data_final is not None and data_inicial <= data_final:
                dados_ap["data_abertura"] = pd.to_datetime(
                    dados_ap["data_abertura"],
                    errors="coerce"
                )

                dados_ap = dados_ap[
                    dados_ap["data_abertura"].dt.date.between(
                        data_inicial,
                        data_final
                    )
                ]

            if planta:
                dados_ap = dados_ap[
                    dados_ap["planta_do_importador"].astype(str).isin(planta)
                ]

            if categoria:
                dados_ap = dados_ap[
                    dados_ap["categoria"].astype(str).isin(categoria)
                ]

            if responsavel:
                dados_ap = dados_ap[
                    dados_ap["responsavel"].astype(str).isin(responsavel)
                ]

            # FILTRO FIXO: EXCLUIR PROCESSOS COM STATUS CONCLUSÃO
            status_ap = (
                dados_ap["currentPhase"]
                .astype("string")
                .str.strip()
                .str.casefold()
            )

            dados_ap = dados_ap[
                status_ap.ne("conclusão") | status_ap.isna()
            ].copy()

            # FILTROS DE REFERÊNCIA
            col_ap_cliente, col_ap_pibernat = st.columns(2)

            with col_ap_cliente:
                opcoes_cliente_ap = sorted(
                    dados_ap["referencia_cliente"]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )

                filtro_ref_cliente_ap = st.multiselect(
                    "Referência Cliente",
                    options=opcoes_cliente_ap,
                    placeholder="Selecione uma referência",
                    key="filtro_ref_cliente_aprovacao_copia"
                )

            with col_ap_pibernat:
                opcoes_pibernat_ap = sorted(
                    dados_ap["referencia_pibernat"]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )

                filtro_ref_pibernat_ap = st.multiselect(
                    "Referência Pibernat",
                    options=opcoes_pibernat_ap,
                    placeholder="Selecione uma referência",
                    key="filtro_ref_pibernat_aprovacao_copia"
                )

            # APLICAÇÃO DOS FILTROS
            if filtro_ref_cliente_ap:
                dados_ap = dados_ap[
                    dados_ap["referencia_cliente"].astype(str).isin(filtro_ref_cliente_ap)
                ]

            if filtro_ref_pibernat_ap:
                dados_ap = dados_ap[
                    dados_ap["referencia_pibernat"].astype(str).isin(filtro_ref_pibernat_ap)
                ]

            # MÉTRICA: DIAS - APROVAÇÃO DE CÓPIA DE DOCUMENTOS
            dados_ap["Dias"] = pd.NA

            receb_copia_ap = pd.to_datetime(
                dados_ap["data_receb_copia_documentos"],
                errors="coerce"
            )

            aprov_vazia_ap = dados_ap["data_aprov_copia_documentos"].isna()

            # Pendente: cópia recebida e ainda não aprovada
            pendente_ap = receb_copia_ap.notna() & aprov_vazia_ap

            agora_ap = pd.Timestamp.now(tz="America/Sao_Paulo").tz_localize(None)

            dados_ap.loc[pendente_ap, "Dias"] = dias_uteis(
                receb_copia_ap[pendente_ap],
                agora_ap
            )

            # MÉTRICA: FAROL - APROVAÇÃO DE CÓPIA DE DOCUMENTOS
            dados_ap["Farol"] = pd.NA

            dados_ap.loc[dados_ap["Dias"] <= 1, "Farol"] = "DENTRO DO PRAZO"
            dados_ap.loc[dados_ap["Dias"] <= 2, "Farol"] = "ATENÇÃO"
            dados_ap.loc[dados_ap["Dias"] <= 3, "Farol"] = "ALERTA"
            dados_ap.loc[dados_ap["Dias"] > 3, "Farol"] = "ATRASO"

            # FILTRO FIXO: SOMENTE FAROL PREENCHIDO
            dados_ap = dados_ap[
                dados_ap["Farol"].notna()
            ].copy()

            # GRÁFICO - PERCENTUAL POR FAROL (APROVAÇÃO DE CÓPIA)
            contagem_farol_ap = (
                dados_ap["Farol"]
                .value_counts()
                .reindex(ordem_farol)
                .fillna(0)
                .astype(int)
            )

            contagem_farol_ap = contagem_farol_ap[contagem_farol_ap > 0]
            total_farol_ap = int(contagem_farol_ap.sum())

            col_grafico_ap, col_qtd_ap, _ = st.columns([1.3, 1, 2])

            with col_grafico_ap:

                if total_farol_ap > 0:

                    fig_farol_ap = go.Figure(
                        go.Pie(
                            labels=contagem_farol_ap.index.tolist(),
                            values=contagem_farol_ap.values.tolist(),
                            hole=0.6,
                            sort=False,
                            marker=dict(
                                colors=[cores_farol[f] for f in contagem_farol_ap.index]
                            ),
                            textinfo="percent",
                            hovertemplate="%{label}<br>Qtd: %{value}<br>%{percent}<extra></extra>"
                        )
                    )

                    fig_farol_ap.update_layout(
                        title=dict(text="<b>Percentual</b>", x=0.5, xanchor="center", font=dict(size=14)),
                        showlegend=False,
                        height=220,
                        margin=dict(t=40, b=5, l=5, r=5),
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)"
                    )

                    st.plotly_chart(
                        fig_farol_ap,
                        use_container_width=True,
                        key="grafico_farol_aprovacao_copia"
                    )

                else:
                    st.info("Nenhum registro com Farol para exibir no gráfico.")

            with col_qtd_ap:

                legenda_html_ap = "".join(
                    f"""
                    <div style='display:flex; align-items:center; gap:8px; margin:6px 0; font-size:14px;'>
                        <span style='width:12px; height:12px; border-radius:50%;
                                     background:{cores_farol[farol]}; display:inline-block;'></span>
                        {farol}: <b>{qtd}</b>
                    </div>
                    """
                    for farol, qtd in contagem_farol_ap.items()
                )

                st.markdown(
                    f"""
                    <div style='padding-top:25px;'>
                        <div style='font-size:16px; font-weight:700;'>Qtd</div>
                        <div style='font-size:36px; font-weight:800; line-height:1.1;'>{total_farol_ap}</div>
                        <div style='margin-top:12px;'>{legenda_html_ap}</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            # TABELA - APROVAÇÃO DE CÓPIA DE DOCUMENTOS
            colunas_tabela_ap = [
                "currentPhase",
                "referencia_cliente",
                "referencia_pibernat",
                "responsavel",
                "planta_do_importador",
                "categoria",
                "nome_do_exportador",
                "modal",
                "data_receb_copia_documentos",
                "data_aprov_copia_documentos",
                "Dias",
                "Farol",
                "obsDescricao"
            ]

            colunas_existentes_ap = [
                coluna for coluna in colunas_tabela_ap
                if coluna in dados_ap.columns
            ]

            if colunas_existentes_ap:

                tabela_ap = dados_ap[colunas_existentes_ap].rename(columns={
                    "currentPhase": "Status",
                    "referencia_cliente": "Referência Cliente",
                    "referencia_pibernat": "Referência Pibernat",
                    "responsavel": "Responsável",
                    "planta_do_importador": "Planta",
                    "categoria": "Categoria",
                    "nome_do_exportador": "Exportador",
                    "modal": "Modal",
                    "data_receb_copia_documentos": "Data Recebimento Cópia de Documentos",
                    "data_aprov_copia_documentos": "Data Aprovação Cópia de Documentos",
                    "obsDescricao": "Observação"
                })

                # FORMATAÇÃO DAS DATAS
                for coluna in [
                    "Data Recebimento Cópia de Documentos",
                    "Data Aprovação Cópia de Documentos"
                ]:
                    if coluna in tabela_ap.columns:
                        tabela_ap[coluna] = pd.to_datetime(
                            tabela_ap[coluna],
                            errors="coerce"
                        ).dt.strftime("%d/%m/%Y")

                        tabela_ap[coluna] = tabela_ap[coluna].fillna("")

                tabela_ap_estilizada = tabela_ap.style.map(
                    estilizar_farol,
                    subset=["Farol"]
                )

                st.dataframe(
                    tabela_ap_estilizada,
                    use_container_width=True,
                    hide_index=True
                )

            # AVISA SE ALGUMA COLUNA NÃO FOI ENCONTRADA
            colunas_faltantes_ap = [
                coluna for coluna in colunas_tabela_ap
                if coluna not in dados_ap.columns
            ]

            if colunas_faltantes_ap:
                st.warning(
                    f"Colunas não encontradas no BigQuery: {', '.join(colunas_faltantes_ap)}"
                )


            # ==========================================
            # MEDIÇÃO - CONTROLE DE COLETA
            # ==========================================

            st.divider()

            st.markdown(
                "<p style='font-size:16px; font-weight:600;'>📐 Medição: Controle de Coleta</p>",
                unsafe_allow_html=True
            )

            st.markdown(
                "<p style='font-size:13px; font-weight:600;'>⏱️ Instrução Prazo:</p>",
                unsafe_allow_html=True
            )

            st.markdown(
                """
                <p style='font-size:12px;'>
                🟢 Menos que 1 Dia = <b>Dentro do Prazo</b> &nbsp;&nbsp;
                🟡 2 Dias = <b>Atenção</b> &nbsp;&nbsp;
                🟠 3 Dias = <b>Alerta</b> &nbsp;&nbsp;
                🔴 Mais que 3 Dias = <b>Atraso</b>
                </p>
                """,
                unsafe_allow_html=True
            )

            # BASE DO CONTROLE DE COLETA
            dados_col = df.copy()

            # FILTROS GERAIS DA ABA (período, planta, categoria e responsável)
            if data_inicial is not None and data_final is not None and data_inicial <= data_final:
                dados_col["data_abertura"] = pd.to_datetime(
                    dados_col["data_abertura"],
                    errors="coerce"
                )

                dados_col = dados_col[
                    dados_col["data_abertura"].dt.date.between(
                        data_inicial,
                        data_final
                    )
                ]

            if planta:
                dados_col = dados_col[
                    dados_col["planta_do_importador"].astype(str).isin(planta)
                ]

            if categoria:
                dados_col = dados_col[
                    dados_col["categoria"].astype(str).isin(categoria)
                ]

            if responsavel:
                dados_col = dados_col[
                    dados_col["responsavel"].astype(str).isin(responsavel)
                ]

            # FILTRO FIXO: EXCLUIR PROCESSOS COM STATUS CONCLUSÃO
            status_col = (
                dados_col["currentPhase"]
                .astype("string")
                .str.strip()
                .str.casefold()
            )

            dados_col = dados_col[
                status_col.ne("conclusão") | status_col.isna()
            ].copy()

            # FILTROS DE REFERÊNCIA
            col_col_cliente, col_col_pibernat = st.columns(2)

            with col_col_cliente:
                opcoes_cliente_col = sorted(
                    dados_col["referencia_cliente"]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )

                filtro_ref_cliente_col = st.multiselect(
                    "Referência Cliente",
                    options=opcoes_cliente_col,
                    placeholder="Selecione uma referência",
                    key="filtro_ref_cliente_coleta"
                )

            with col_col_pibernat:
                opcoes_pibernat_col = sorted(
                    dados_col["referencia_pibernat"]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )

                filtro_ref_pibernat_col = st.multiselect(
                    "Referência Pibernat",
                    options=opcoes_pibernat_col,
                    placeholder="Selecione uma referência",
                    key="filtro_ref_pibernat_coleta"
                )

            # APLICAÇÃO DOS FILTROS
            if filtro_ref_cliente_col:
                dados_col = dados_col[
                    dados_col["referencia_cliente"].astype(str).isin(filtro_ref_cliente_col)
                ]

            if filtro_ref_pibernat_col:
                dados_col = dados_col[
                    dados_col["referencia_pibernat"].astype(str).isin(filtro_ref_pibernat_col)
                ]

            # MÉTRICA: DIAS - COLETA
            dados_col["Dias"] = pd.NA

            carga_origem_col = pd.to_datetime(
                dados_col["carga_disponivel_origem"],
                errors="coerce"
            )

            coleta_vazia_col = dados_col["data_efetiva_coleta"].isna()

            # Pendente: carga disponível na origem preenchida e coleta ainda não realizada
            pendente_col = carga_origem_col.notna() & coleta_vazia_col

            agora_col = pd.Timestamp.now(tz="America/Sao_Paulo").tz_localize(None)

            dados_col.loc[pendente_col, "Dias"] = dias_uteis(
                carga_origem_col[pendente_col],
                agora_col
            )

            # MÉTRICA: FAROL - COLETA
            dados_col["Farol"] = pd.NA

            dados_col.loc[dados_col["Dias"] < 1, "Farol"] = "DENTRO DO PRAZO"
            dados_col.loc[dados_col["Dias"] == 1, "Farol"] = "ATENÇÃO"
            dados_col.loc[dados_col["Dias"] == 2, "Farol"] = "ALERTA"
            dados_col.loc[dados_col["Dias"] >= 3, "Farol"] = "ATRASO"

            # FILTRO FIXO: SOMENTE FAROL PREENCHIDO
            dados_col = dados_col[
                dados_col["Farol"].notna()
            ].copy()

            # GRÁFICO - PERCENTUAL POR FAROL (COLETA)
            contagem_farol_col = (
                dados_col["Farol"]
                .value_counts()
                .reindex(ordem_farol)
                .fillna(0)
                .astype(int)
            )

            contagem_farol_col = contagem_farol_col[contagem_farol_col > 0]
            total_farol_col = int(contagem_farol_col.sum())

            col_grafico_col, col_qtd_col, _ = st.columns([1.3, 1, 2])

            with col_grafico_col:

                if total_farol_col > 0:

                    fig_farol_col = go.Figure(
                        go.Pie(
                            labels=contagem_farol_col.index.tolist(),
                            values=contagem_farol_col.values.tolist(),
                            hole=0.6,
                            sort=False,
                            marker=dict(
                                colors=[cores_farol[f] for f in contagem_farol_col.index]
                            ),
                            textinfo="percent",
                            hovertemplate="%{label}<br>Qtd: %{value}<br>%{percent}<extra></extra>"
                        )
                    )

                    fig_farol_col.update_layout(
                        title=dict(text="<b>Percentual</b>", x=0.5, xanchor="center", font=dict(size=14)),
                        showlegend=False,
                        height=220,
                        margin=dict(t=40, b=5, l=5, r=5),
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)"
                    )

                    st.plotly_chart(
                        fig_farol_col,
                        use_container_width=True,
                        key="grafico_farol_coleta"
                    )

                else:
                    st.info("Nenhum registro com Farol para exibir no gráfico.")

            with col_qtd_col:

                legenda_html_col = "".join(
                    f"""
                    <div style='display:flex; align-items:center; gap:8px; margin:6px 0; font-size:14px;'>
                        <span style='width:12px; height:12px; border-radius:50%;
                                     background:{cores_farol[farol]}; display:inline-block;'></span>
                        {farol}: <b>{qtd}</b>
                    </div>
                    """
                    for farol, qtd in contagem_farol_col.items()
                )

                st.markdown(
                    f"""
                    <div style='padding-top:25px;'>
                        <div style='font-size:16px; font-weight:700;'>Qtd</div>
                        <div style='font-size:36px; font-weight:800; line-height:1.1;'>{total_farol_col}</div>
                        <div style='margin-top:12px;'>{legenda_html_col}</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            # TABELA - COLETA
            colunas_tabela_col = [
                "currentPhase",
                "referencia_cliente",
                "referencia_pibernat",
                "responsavel",
                "planta_do_importador",
                "categoria",
                "nome_do_exportador",
                "modal",
                "carga_disponivel_origem",
                "data_efetiva_coleta",
                "Dias",
                "Farol",
                "obsDescricao"
            ]

            colunas_existentes_col = [
                coluna for coluna in colunas_tabela_col
                if coluna in dados_col.columns
            ]

            if colunas_existentes_col:

                tabela_col = dados_col[colunas_existentes_col].rename(columns={
                    "currentPhase": "Status",
                    "referencia_cliente": "Referência Cliente",
                    "referencia_pibernat": "Referência Pibernat",
                    "responsavel": "Responsável",
                    "planta_do_importador": "Planta",
                    "categoria": "Categoria",
                    "nome_do_exportador": "Exportador",
                    "modal": "Modal",
                    "carga_disponivel_origem": "Carga Disponível na Origem",
                    "data_efetiva_coleta": "Data Efetiva Coleta",
                    "obsDescricao": "Observação"
                })

                # FORMATAÇÃO DAS DATAS
                for coluna in [
                    "Carga Disponível na Origem",
                    "Data Efetiva Coleta"
                ]:
                    if coluna in tabela_col.columns:
                        tabela_col[coluna] = pd.to_datetime(
                            tabela_col[coluna],
                            errors="coerce"
                        ).dt.strftime("%d/%m/%Y")

                        tabela_col[coluna] = tabela_col[coluna].fillna("")

                tabela_col_estilizada = tabela_col.style.map(
                    estilizar_farol,
                    subset=["Farol"]
                )

                st.dataframe(
                    tabela_col_estilizada,
                    use_container_width=True,
                    hide_index=True
                )

            # AVISA SE ALGUMA COLUNA NÃO FOI ENCONTRADA
            colunas_faltantes_col = [
                coluna for coluna in colunas_tabela_col
                if coluna not in dados_col.columns
            ]

            if colunas_faltantes_col:
                st.warning(
                    f"Colunas não encontradas no BigQuery: {', '.join(colunas_faltantes_col)}"
                )    

            # ==========================================
            # MEDIÇÃO - CONTROLE DE RECEBIMENTO DRAFT BL
            # ==========================================

            st.divider()

            st.markdown(
                "<p style='font-size:16px; font-weight:600;'>📐 Medição: Controle de Recebimento Draft BL</p>",
                unsafe_allow_html=True
            )

            st.markdown(
                "<p style='font-size:13px; font-weight:600;'>⏱️ Instrução Prazo:</p>",
                unsafe_allow_html=True
            )

            st.markdown(
                """
                <p style='font-size:12px;'>
                🟢 Até 1 Dia = <b>Dentro do Prazo</b> &nbsp;&nbsp;
                🟡 2 Dias = <b>Atenção</b> &nbsp;&nbsp;
                🟠 3 Dias = <b>Alerta</b> &nbsp;&nbsp;
                🔴 4 Dias ou mais = <b>Atraso</b>
                </p>
                """,
                unsafe_allow_html=True
            )

            # BASE DO CONTROLE DE RECEBIMENTO DRAFT BL
            dados_dr = df.copy()

            # FILTROS GERAIS DA ABA (período, planta, categoria e responsável)
            if data_inicial is not None and data_final is not None and data_inicial <= data_final:
                dados_dr["data_abertura"] = pd.to_datetime(
                    dados_dr["data_abertura"],
                    errors="coerce"
                )

                dados_dr = dados_dr[
                    dados_dr["data_abertura"].dt.date.between(
                        data_inicial,
                        data_final
                    )
                ]

            if planta:
                dados_dr = dados_dr[
                    dados_dr["planta_do_importador"].astype(str).isin(planta)
                ]

            if categoria:
                dados_dr = dados_dr[
                    dados_dr["categoria"].astype(str).isin(categoria)
                ]

            if responsavel:
                dados_dr = dados_dr[
                    dados_dr["responsavel"].astype(str).isin(responsavel)
                ]

            # FILTRO FIXO: EXCLUIR PROCESSOS COM STATUS CONCLUSÃO
            status_dr = (
                dados_dr["currentPhase"]
                .astype("string")
                .str.strip()
                .str.casefold()
            )

            dados_dr = dados_dr[
                status_dr.ne("conclusão") | status_dr.isna()
            ].copy()

            # FILTROS DE REFERÊNCIA
            col_dr_cliente, col_dr_pibernat = st.columns(2)

            with col_dr_cliente:
                opcoes_cliente_dr = sorted(
                    dados_dr["referencia_cliente"]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )

                filtro_ref_cliente_dr = st.multiselect(
                    "Referência Cliente",
                    options=opcoes_cliente_dr,
                    placeholder="Selecione uma referência",
                    key="filtro_ref_cliente_draft_bl"
                )

            with col_dr_pibernat:
                opcoes_pibernat_dr = sorted(
                    dados_dr["referencia_pibernat"]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )

                filtro_ref_pibernat_dr = st.multiselect(
                    "Referência Pibernat",
                    options=opcoes_pibernat_dr,
                    placeholder="Selecione uma referência",
                    key="filtro_ref_pibernat_draft_bl"
                )

            # APLICAÇÃO DOS FILTROS
            if filtro_ref_cliente_dr:
                dados_dr = dados_dr[
                    dados_dr["referencia_cliente"].astype(str).isin(filtro_ref_cliente_dr)
                ]

            if filtro_ref_pibernat_dr:
                dados_dr = dados_dr[
                    dados_dr["referencia_pibernat"].astype(str).isin(filtro_ref_pibernat_dr)
                ]

            # MÉTRICA: DIAS - RECEBIMENTO DRAFT BL
            dados_dr["Dias"] = pd.NA

            coleta_dr = pd.to_datetime(
                dados_dr["data_efetiva_coleta"],
                errors="coerce"
            )

            draft_vazio_dr = dados_dr["recebimento_draft_bl"].isna()

            # Pendente: coleta realizada e draft BL ainda não recebido
            pendente_dr = coleta_dr.notna() & draft_vazio_dr

            agora_dr = pd.Timestamp.now(tz="America/Sao_Paulo").tz_localize(None)

            dados_dr.loc[pendente_dr, "Dias"] = dias_uteis(
                coleta_dr[pendente_dr],
                agora_dr
            )

            # MÉTRICA: FAROL - RECEBIMENTO DRAFT BL
            dados_dr["Farol"] = classificar_farol(
                dados_dr["Dias"],
                dentro_prazo=1,
                atencao=2,
                alerta=3
            )

            # FILTRO FIXO: SOMENTE FAROL PREENCHIDO
            dados_dr = dados_dr[
                dados_dr["Farol"] != ""
            ].copy()

            dados_dr["Dias"] = dados_dr["Dias"].astype(int)

            # GRÁFICO - PERCENTUAL POR FAROL (DRAFT BL)
            contagem_farol_dr = (
                dados_dr["Farol"]
                .value_counts()
                .reindex(ordem_farol)
                .fillna(0)
                .astype(int)
            )

            contagem_farol_dr = contagem_farol_dr[contagem_farol_dr > 0]
            total_farol_dr = int(contagem_farol_dr.sum())

            col_grafico_dr, col_qtd_dr, _ = st.columns([1.3, 1, 2])

            with col_grafico_dr:

                if total_farol_dr > 0:

                    fig_farol_dr = go.Figure(
                        go.Pie(
                            labels=contagem_farol_dr.index.tolist(),
                            values=contagem_farol_dr.values.tolist(),
                            hole=0.6,
                            sort=False,
                            marker=dict(
                                colors=[cores_farol[f] for f in contagem_farol_dr.index]
                            ),
                            textinfo="percent",
                            hovertemplate="%{label}<br>Qtd: %{value}<br>%{percent}<extra></extra>"
                        )
                    )

                    fig_farol_dr.update_layout(
                        title=dict(text="<b>Percentual</b>", x=0.5, xanchor="center", font=dict(size=14)),
                        showlegend=False,
                        height=220,
                        margin=dict(t=40, b=5, l=5, r=5),
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)"
                    )

                    st.plotly_chart(
                        fig_farol_dr,
                        use_container_width=True,
                        key="grafico_farol_draft_bl"
                    )

                else:
                    st.info("Nenhum registro com Farol para exibir no gráfico.")

            with col_qtd_dr:

                legenda_html_dr = "".join(
                    f"""
                    <div style='display:flex; align-items:center; gap:8px; margin:6px 0; font-size:14px;'>
                        <span style='width:12px; height:12px; border-radius:50%;
                                     background:{cores_farol[farol]}; display:inline-block;'></span>
                        {farol}: <b>{qtd}</b>
                    </div>
                    """
                    for farol, qtd in contagem_farol_dr.items()
                )

                st.markdown(
                    f"""
                    <div style='padding-top:25px;'>
                        <div style='font-size:16px; font-weight:700;'>Qtd</div>
                        <div style='font-size:36px; font-weight:800; line-height:1.1;'>{total_farol_dr}</div>
                        <div style='margin-top:12px;'>{legenda_html_dr}</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            # TABELA - RECEBIMENTO DRAFT BL
            colunas_tabela_dr = [
                "currentPhase",
                "referencia_cliente",
                "referencia_pibernat",
                "responsavel",
                "planta_do_importador",
                "categoria",
                "nome_do_exportador",
                "modal",
                "data_efetiva_coleta",
                "recebimento_draft_bl",
                "Dias",
                "Farol",
                "obsDescricao"
            ]

            colunas_existentes_dr = [
                coluna for coluna in colunas_tabela_dr
                if coluna in dados_dr.columns
            ]

            if colunas_existentes_dr:

                tabela_dr = dados_dr[colunas_existentes_dr].rename(columns={
                    "currentPhase": "Status",
                    "referencia_cliente": "Referência Cliente",
                    "referencia_pibernat": "Referência Pibernat",
                    "responsavel": "Responsável",
                    "planta_do_importador": "Planta",
                    "categoria": "Categoria",
                    "nome_do_exportador": "Exportador",
                    "modal": "Modal",
                    "data_efetiva_coleta": "Data Efetiva Coleta",
                    "recebimento_draft_bl": "Recebimento Draft BL",
                    "obsDescricao": "Observação"
                })

                # FORMATAÇÃO DAS DATAS
                for coluna in [
                    "Data Efetiva Coleta",
                    "Recebimento Draft BL"
                ]:
                    if coluna in tabela_dr.columns:
                        tabela_dr[coluna] = pd.to_datetime(
                            tabela_dr[coluna],
                            errors="coerce"
                        ).dt.strftime("%d/%m/%Y")

                        tabela_dr[coluna] = tabela_dr[coluna].fillna("")

                tabela_dr_estilizada = tabela_dr.style.map(
                    estilizar_farol,
                    subset=["Farol"]
                )

                st.dataframe(
                    tabela_dr_estilizada,
                    use_container_width=True,
                    hide_index=True
                )

            # AVISA SE ALGUMA COLUNA NÃO FOI ENCONTRADA
            colunas_faltantes_dr = [
                coluna for coluna in colunas_tabela_dr
                if coluna not in dados_dr.columns
            ]

            if colunas_faltantes_dr:
                st.warning(
                    f"Colunas não encontradas no BigQuery: {', '.join(colunas_faltantes_dr)}"
                )

        #------------------------------------------------
        # Medição: Controle de Aprovação Draft BL
        #-------------------------------------------------

            st.divider()

            st.markdown(
                "<p style='font-size:16px; font-weight:600;'>📐 Medição: Controle de Aprovação Draft BL</p>",
                unsafe_allow_html=True
            )

            st.markdown(
                "<p style='font-size:13px; font-weight:600;'>⏱️ Instrução Prazo:</p>",
                unsafe_allow_html=True
            )

            st.markdown(
                """
                <p style='font-size:12px;'>
                🟢 Até 1 Dia = <b>Dentro do Prazo</b> &nbsp;&nbsp;
                🟡 2 Dias = <b>Atenção</b> &nbsp;&nbsp;
                🟠 3 Dias = <b>Alerta</b> &nbsp;&nbsp;
                🔴 4 Dias ou mais = <b>Atraso</b>
                </p>
                """,
                unsafe_allow_html=True
            )

            # BASE DO CONTROLE DE RECEBIMENTO DRAFT BL
            dados_dr = df.copy()

            # FILTROS GERAIS DA ABA (período, planta, categoria e responsável)
            if data_inicial is not None and data_final is not None and data_inicial <= data_final:
                dados_dr["data_abertura"] = pd.to_datetime(
                    dados_dr["data_abertura"],
                    errors="coerce"
                )

                dados_dr = dados_dr[
                    dados_dr["data_abertura"].dt.date.between(
                        data_inicial,
                        data_final
                    )
                ]

            if planta:
                dados_dr = dados_dr[
                    dados_dr["planta_do_importador"].astype(str).isin(planta)
                ]

            if categoria:
                dados_dr = dados_dr[
                    dados_dr["categoria"].astype(str).isin(categoria)
                ]

            if responsavel:
                dados_dr = dados_dr[
                    dados_dr["responsavel"].astype(str).isin(responsavel)
                ]

            # FILTRO FIXO: EXCLUIR PROCESSOS COM STATUS CONCLUSÃO
            status_dr = (
                dados_dr["currentPhase"]
                .astype("string")
                .str.strip()
                .str.casefold()
            )

            dados_dr = dados_dr[
                status_dr.ne("conclusão") | status_dr.isna()
            ].copy()

            # FILTROS DE REFERÊNCIA
            col_dr_cliente, col_dr_pibernat = st.columns(2)

            with col_dr_cliente:
                opcoes_cliente_dr = sorted(
                    dados_dr["referencia_cliente"]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )

                filtro_ref_cliente_dr = st.multiselect(
                    "Referência Cliente",
                    options=opcoes_cliente_dr,
                    placeholder="Selecione uma referência",
                    key="filtro_ref_cliente_draft_bl_2"
                )

            with col_dr_pibernat:
                opcoes_pibernat_dr = sorted(
                    dados_dr["referencia_pibernat"]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )

                filtro_ref_pibernat_dr = st.multiselect(
                    "Referência Pibernat",
                    options=opcoes_pibernat_dr,
                    placeholder="Selecione uma referência",
                    key="filtro_ref_pibernat_draft_bl_2"
                )

            # APLICAÇÃO DOS FILTROS
            if filtro_ref_cliente_dr:
                dados_dr = dados_dr[
                    dados_dr["referencia_cliente"].astype(str).isin(filtro_ref_cliente_dr)
                ]

            if filtro_ref_pibernat_dr:
                dados_dr = dados_dr[
                    dados_dr["referencia_pibernat"].astype(str).isin(filtro_ref_pibernat_dr)
                ]

            # MÉTRICA: DIAS - RECEBIMENTO DRAFT BL
            dados_dr["Dias"] = pd.NA

            coleta_dr = pd.to_datetime(
                dados_dr["recebimento_draft_bl"],
                errors="coerce"
            )

            draft_vazio_dr = dados_dr["aprovacao_draft_bl"].isna()

            # Pendente: coleta realizada e draft BL ainda não recebido
            pendente_dr = coleta_dr.notna() & draft_vazio_dr

            agora_dr = pd.Timestamp.now(tz="America/Sao_Paulo").tz_localize(None)

            dados_dr.loc[pendente_dr, "Dias"] = dias_uteis(
                coleta_dr[pendente_dr],
                agora_dr
            )

            # MÉTRICA: FAROL - RECEBIMENTO DRAFT BL
            dados_dr["Farol"] = classificar_farol(
                dados_dr["Dias"],
                dentro_prazo=1,
                atencao=2,
                alerta=3
            )

            # FILTRO FIXO: SOMENTE FAROL PREENCHIDO
            dados_dr = dados_dr[
                dados_dr["Farol"] != ""
            ].copy()

            dados_dr["Dias"] = dados_dr["Dias"].astype(int)

            # GRÁFICO - PERCENTUAL POR FAROL (DRAFT BL)
            contagem_farol_dr = (
                dados_dr["Farol"]
                .value_counts()
                .reindex(ordem_farol)
                .fillna(0)
                .astype(int)
            )

            contagem_farol_dr = contagem_farol_dr[contagem_farol_dr > 0]
            total_farol_dr = int(contagem_farol_dr.sum())

            col_grafico_dr, col_qtd_dr, _ = st.columns([1.3, 1, 2])

            with col_grafico_dr:

                if total_farol_dr > 0:

                    fig_farol_dr = go.Figure(
                        go.Pie(
                            labels=contagem_farol_dr.index.tolist(),
                            values=contagem_farol_dr.values.tolist(),
                            hole=0.6,
                            sort=False,
                            marker=dict(
                                colors=[cores_farol[f] for f in contagem_farol_dr.index]
                            ),
                            textinfo="percent",
                            hovertemplate="%{label}<br>Qtd: %{value}<br>%{percent}<extra></extra>"
                        )
                    )

                    fig_farol_dr.update_layout(
                        title=dict(text="<b>Percentual</b>", x=0.5, xanchor="center", font=dict(size=14)),
                        showlegend=False,
                        height=220,
                        margin=dict(t=40, b=5, l=5, r=5),
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)"
                    )

                    st.plotly_chart(
                        fig_farol_dr,
                        use_container_width=True,
                        key="grafico_farol_draft_bl_2"
                    )

                else:
                    st.info("Nenhum registro com Farol para exibir no gráfico.")

            with col_qtd_dr:

                legenda_html_dr = "".join(
                    f"""
                    <div style='display:flex; align-items:center; gap:8px; margin:6px 0; font-size:14px;'>
                        <span style='width:12px; height:12px; border-radius:50%;
                                     background:{cores_farol[farol]}; display:inline-block;'></span>
                        {farol}: <b>{qtd}</b>
                    </div>
                    """
                    for farol, qtd in contagem_farol_dr.items()
                )

                st.markdown(
                    f"""
                    <div style='padding-top:25px;'>
                        <div style='font-size:16px; font-weight:700;'>Qtd</div>
                        <div style='font-size:36px; font-weight:800; line-height:1.1;'>{total_farol_dr}</div>
                        <div style='margin-top:12px;'>{legenda_html_dr}</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            # TABELA - RECEBIMENTO DRAFT BL
            colunas_tabela_dr = [
                "currentPhase",
                "referencia_cliente",
                "referencia_pibernat",
                "responsavel",
                "planta_do_importador",
                "categoria",
                "nome_do_exportador",
                "modal",
                "recebimento_draft_bl",
                "aprovacao_draft_bl",
                "Dias",
                "Farol",
                "obsDescricao"
            ]

            colunas_existentes_dr = [
                coluna for coluna in colunas_tabela_dr
                if coluna in dados_dr.columns
            ]

            if colunas_existentes_dr:

                tabela_dr = dados_dr[colunas_existentes_dr].rename(columns={
                    "currentPhase": "Status",
                    "referencia_cliente": "Referência Cliente",
                    "referencia_pibernat": "Referência Pibernat",
                    "responsavel": "Responsável",
                    "planta_do_importador": "Planta",
                    "categoria": "Categoria",
                    "nome_do_exportador": "Exportador",
                    "modal": "Modal",
                    "recebimento_draft_bl": "Recebimento Draft BL",
                    "aprovacao_draft_bl": "Aprovoção Draft BL",
                    "obsDescricao": "Observação"
                })

                # FORMATAÇÃO DAS DATAS
                for coluna in [
                    "Recebimento Draft BL",
                    "Aprovoção Draft BL"
                ]:
                    if coluna in tabela_dr.columns:
                        tabela_dr[coluna] = pd.to_datetime(
                            tabela_dr[coluna],
                            errors="coerce"
                        ).dt.strftime("%d/%m/%Y")

                        tabela_dr[coluna] = tabela_dr[coluna].fillna("")

                tabela_dr_estilizada = tabela_dr.style.map(
                    estilizar_farol,
                    subset=["Farol"]
                )

                st.dataframe(
                    tabela_dr_estilizada,
                    use_container_width=True,
                    hide_index=True
                )

            # AVISA SE ALGUMA COLUNA NÃO FOI ENCONTRADA
            colunas_faltantes_dr = [
                coluna for coluna in colunas_tabela_dr
                if coluna not in dados_dr.columns
            ]

            if colunas_faltantes_dr:
                st.warning(
                    f"Colunas não encontradas no BigQuery: {', '.join(colunas_faltantes_dr)}"
                )
            
            # ==========================================
            # MEDIÇÃO - CONTROLE DE ATRASO NO EMBARQUE
            # COM BASE DE PRONTIDÃO
            # ==========================================

            st.divider()

            st.markdown(
                "### 📐 Medição: Controle de Atraso no Embarque com Base de Prontidão"
            )

            st.markdown("**⏱️ Instrução Prazo:**")

            st.markdown("""
            🟢 **Dentro do Prazo:** MAR 0–9 | AÉR 0–6 | ROD 0 dias  
            🟡 **Atenção:** MAR 10–14 | AÉR 7–9 | ROD 1 dia  
            🟠 **Alerta:** MAR 15–19 | AÉR 10–14 | ROD 2 dias  
            🔴 **Atraso:** MAR 20+ | AÉR 15+ | ROD 3+ dias
            """)

            # BASE DA MEDIÇÃO
            dados_emb = df.copy()

            # FILTROS FIXOS: CANCELADOS E CONCLUÍDOS
            cancelamento_emb = (
                dados_emb["cancelamento_de_processo"]
                .astype("string")
                .str.strip()
            )
            status_emb = (
                dados_emb["currentPhase"]
                .astype("string")
                .str.strip()
                .str.casefold()
            )

            dados_emb = dados_emb[
                (cancelamento_emb.isna() | cancelamento_emb.isin(["", "0"]))
                & (status_emb.isna() | status_emb.ne("conclusão"))
            ].copy()

            # REGRA DO EMBARQUE: DISPONÍVEL NA ORIGEM E AINDA NÃO EMBARCADO
            dados_emb = dados_emb[
                dados_emb["carga_disponivel_origem"].notna()
                & dados_emb["data_efetiva_embarque"].isna()
            ].copy()

            # FILTROS POR REFERÊNCIA
            col_emb_cliente, col_emb_pibernat = st.columns(2)

            with col_emb_cliente:
                opcoes_cliente_emb = sorted(
                    dados_emb["referencia_cliente"]
                    .dropna().astype(str).unique().tolist()
                )

                filtro_cliente_emb = st.multiselect(
                    "Referência Cliente",
                    options=opcoes_cliente_emb,
                    placeholder="Selecione uma referência",
                    key="filtro_cliente_atraso_embarque"
                )

            with col_emb_pibernat:
                opcoes_pibernat_emb = sorted(
                    dados_emb["referencia_pibernat"]
                    .dropna().astype(str).unique().tolist()
                )

                filtro_pibernat_emb = st.multiselect(
                    "Referência Pibernat",
                    options=opcoes_pibernat_emb,
                    placeholder="Selecione uma referência",
                    key="filtro_pibernat_atraso_embarque"
                )

            if filtro_cliente_emb:
                dados_emb = dados_emb[
                    dados_emb["referencia_cliente"].astype(str).isin(
                        filtro_cliente_emb
                    )
                ].copy()

            if filtro_pibernat_emb:
                dados_emb = dados_emb[
                    dados_emb["referencia_pibernat"].astype(str).isin(
                        filtro_pibernat_emb
                    )
                ].copy()

            # ==========================================
            # MÉTRICA: DIAS ÚTEIS
            # ==========================================

            disponibilidade_emb = pd.to_datetime(
                dados_emb["carga_disponivel_origem"],
                errors="coerce",
                utc=True
            ).dt.tz_convert(
                "America/Sao_Paulo"
            ).dt.tz_localize(None)

            embarque_efetivo = pd.to_datetime(
                dados_emb["data_efetiva_embarque"],
                errors="coerce"
            )

            # Regra equivalente ao CASE:
            # Embarque vazio e carga disponível preenchida

            pendente_emb = (
                embarque_efetivo.isna()
                & disponibilidade_emb.notna()
            )

            agora_emb = pd.Timestamp.now(
                tz="America/Sao_Paulo"
            ).tz_localize(None)

            dados_emb["Dias"] = pd.Series(
                pd.NA,
                index=dados_emb.index,
                dtype="Int64"
            )

            if pendente_emb.any():
                dias_calculados = dias_uteis(
                    disponibilidade_emb[pendente_emb],
                    agora_emb
                )

                dados_emb.loc[pendente_emb, "Dias"] = (
                    dias_calculados.clip(lower=0).astype("Int64")
                )

           
            # ==========================================
            # FAROL POR MODAL E DIAS ÚTEIS
            # ==========================================
            dados_emb["Dias"] = pd.to_numeric(dados_emb["Dias"], errors="coerce")
            dados_emb = dados_emb[dados_emb["Dias"].notna()].copy()

            # Normaliza acentos e abreviações dos modais.
            modal_emb = (
                dados_emb["modal"].astype("string").fillna("")
                .str.strip().str.upper().str.normalize("NFKD")
                .str.encode("ascii", errors="ignore").str.decode("ascii")
            )
            mar_emb = modal_emb.str.startswith("MAR").fillna(False)
            aer_emb = modal_emb.str.startswith("AER").fillna(False)
            rod_emb = modal_emb.str.startswith("ROD").fillna(False)
            dias_emb = dados_emb["Dias"]

            dados_emb["Farol"] = ""

            # Marítimo: 0-9, 10-14, 15-19, 20+
            dados_emb.loc[mar_emb & (dias_emb < 10), "Farol"] = "DENTRO DO PRAZO"
            dados_emb.loc[mar_emb & dias_emb.between(10, 14), "Farol"] = "ATENÇÃO"
            dados_emb.loc[mar_emb & dias_emb.between(15, 19), "Farol"] = "ALERTA"
            dados_emb.loc[mar_emb & (dias_emb >= 20), "Farol"] = "ATRASO"

            # Aéreo: 0-6, 7-9, 10-14, 15+
            dados_emb.loc[aer_emb & (dias_emb < 7), "Farol"] = "DENTRO DO PRAZO"
            dados_emb.loc[aer_emb & dias_emb.between(7, 9), "Farol"] = "ATENÇÃO"
            dados_emb.loc[aer_emb & dias_emb.between(10, 14), "Farol"] = "ALERTA"
            dados_emb.loc[aer_emb & (dias_emb >= 15), "Farol"] = "ATRASO"

            # Rodoviário: 0, 1, 2, 3+
            dados_emb.loc[rod_emb & (dias_emb == 0), "Farol"] = "DENTRO DO PRAZO"
            dados_emb.loc[rod_emb & (dias_emb == 1), "Farol"] = "ATENÇÃO"
            dados_emb.loc[rod_emb & (dias_emb == 2), "Farol"] = "ALERTA"
            dados_emb.loc[rod_emb & (dias_emb >= 3), "Farol"] = "ATRASO"

            modais_sem_regra = int((dados_emb["Farol"] == "").sum())
            if modais_sem_regra:
                st.warning(
                    f"{modais_sem_regra} registro(s) com modal não reconhecido "
                    "não foram incluídos nesta medição."
                )
            dados_emb = dados_emb[dados_emb["Farol"] != ""].copy()

            # ==========================================
            # GRÁFICO - PERCENTUAL POR FAROL
            # ==========================================

            ordem_farol_emb = [
                "DENTRO DO PRAZO",
                "ATENÇÃO",
                "ALERTA",
                "ATRASO"
            ]

            cores_farol_emb = {
                "DENTRO DO PRAZO": "#22C55E",
                "ATENÇÃO": "#FACC15",
                "ALERTA": "#F97316",
                "ATRASO": "#EF0000"
            }

            contagem_emb = (
                dados_emb["Farol"]
                .value_counts()
                .reindex(ordem_farol_emb, fill_value=0)
                .astype(int)
            )

            contagem_emb = contagem_emb[contagem_emb > 0]
            total_emb = int(contagem_emb.sum())

            col_grafico_emb, col_qtd_emb, _ = st.columns(
                [1.3, 1, 2]
            )

            with col_grafico_emb:
                if total_emb > 0:
                    fig_emb = go.Figure(
                        go.Pie(
                            labels=contagem_emb.index.tolist(),
                            values=contagem_emb.values.tolist(),
                            hole=0.6,
                            sort=False,
                            marker=dict(
                                colors=[
                                    cores_farol_emb[f]
                                    for f in contagem_emb.index
                                ]
                            ),
                            textinfo="percent",
                            hovertemplate=(
                                "%{label}<br>"
                                "Qtd: %{value}<br>"
                                "%{percent}<extra></extra>"
                            )
                        )
                    )

                    fig_emb.update_layout(
                        title=dict(
                            text="<b>Percentual</b>",
                            x=0.5,
                            xanchor="center",
                            font=dict(size=14)
                        ),
                        showlegend=False,
                        height=220,
                        margin=dict(t=40, b=5, l=5, r=5),
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)"
                    )

                    st.plotly_chart(
                        fig_emb,
                        use_container_width=True,
                        key="grafico_atraso_embarque_prontidao"
                    )
                else:
                    st.info("Nenhum embarque pendente encontrado.")

            
            with col_qtd_emb:
                # Texto nativo: evita o fundo branco de st.metric e HTML solto
                st.markdown("**Qtd**")
                st.markdown(f"## {total_emb}")

                for farol, qtd in contagem_emb.items():
                    icone = {
                        "DENTRO DO PRAZO": "🟢",
                        "ATENÇÃO": "🟡",
                        "ALERTA": "🟠",
                        "ATRASO": "🔴"
                    }.get(farol, "⚪")
                    st.markdown(f"{icone} **{farol}: {qtd}**")

            # ==========================================
            # TABELA DETALHADA
            # ==========================================

            colunas_emb = [
                "currentPhase",
                "referencia_cliente",
                "referencia_pibernat",
                "responsavel",
                "planta_do_importador",
                "categoria",
                "nome_do_exportador",
                "modal",
                "carga_disponivel_origem",
                "data_efetiva_embarque",
                "Dias",
                "Farol",
                "obsDescricao"
            ]

            colunas_existentes_emb = [
                c for c in colunas_emb
                if c in dados_emb.columns
            ]

            tabela_emb = dados_emb[
                colunas_existentes_emb
            ].copy().rename(columns={
                "currentPhase": "Status",
                "referencia_cliente": "Referência Cliente",
                "referencia_pibernat": "Referência Pibernat",
                "responsavel": "Responsável",
                "planta_do_importador": "Planta",
                "categoria": "Categoria",
                "nome_do_exportador": "Exportador",
                "modal": "Modal",
                "carga_disponivel_origem": "Carga Disponível na Origem",
                "data_efetiva_embarque": "Data Efetiva Embarque",
                "obsDescricao": "Observação"
            })

            for coluna in [
                "Carga Disponível na Origem",
                "Data Efetiva Embarque"
            ]:
                if coluna in tabela_emb.columns:
                    tabela_emb[coluna] = pd.to_datetime(
                        tabela_emb[coluna],
                        errors="coerce",
                        utc=True
                    ).dt.tz_convert(
                        "America/Sao_Paulo"
                    ).dt.strftime("%d/%m/%Y").fillna("")

            tabela_emb_estilizada = tabela_emb.style.map(
                estilizar_farol,
                subset=["Farol"]
            )

            st.dataframe(
                tabela_emb_estilizada,
                use_container_width=True,
                hide_index=True
            )

            

            # ==========================================
            # MEDIÇÃO - CONTROLE DE DATA EFETIVO DE EMBARQUE
            # (colar dentro de "with aba_pre_alerta:", com este mesmo recuo)
            # ==========================================
            st.divider()
            st.markdown("### 📐 Medição: Controle de Data Efetivo de Embarque")
            st.markdown("**⏱️ Instrução Prazo (dias úteis):**")
            st.markdown(
                "🟢 Até 1 dia = **Dentro do Prazo**  |  🟡 2 dias = **Atenção**  |  "
                "🟠 3 dias = **Alerta**  |  🔴 Mais de 3 dias = **Atraso**"
            )

            dados_dee = df.copy()

            colunas_obrigatorias_dee = [
                "cancelamento_de_processo", "currentPhase",
                "data_estimada_embarque", "data_efetiva_embarque"
            ]
            faltantes_dee = [
                c for c in colunas_obrigatorias_dee if c not in dados_dee.columns
            ]

            if faltantes_dee:
                st.error("Colunas ausentes para esta medição: " + ", ".join(faltantes_dee))

            else:
                # ------------------------------------------
                # REGRAS FIXAS
                # 1. Cancelamento vazio ou "0" (nulo conta como vazio)
                # 2. Excluir currentPhase = Conclusão
                # 3. Data estimada preenchida e data efetiva vazia
                # ------------------------------------------
                cancelamento_dee = (
                    dados_dee["cancelamento_de_processo"]
                    .astype("string")
                    .str.strip()
                )

                status_dee = (
                    dados_dee["currentPhase"]
                    .astype("string")
                    .str.strip()
                    .str.casefold()
                )

                estimada_dee = pd.to_datetime(
                    dados_dee["data_estimada_embarque"], errors="coerce", utc=True
                ).dt.tz_convert("America/Sao_Paulo").dt.tz_localize(None)

                efetiva_dee = pd.to_datetime(
                    dados_dee["data_efetiva_embarque"], errors="coerce", utc=True
                ).dt.tz_convert("America/Sao_Paulo").dt.tz_localize(None)

                mascara_dee = (
                    cancelamento_dee.isin(["", "0"])
                    & status_dee.notna()
                    & status_dee.ne("conclusão")
                    & estimada_dee.notna()
                    & efetiva_dee.isna()
                ).fillna(False)

                dados_dee = dados_dee.loc[mascara_dee].copy()

                # Os LEFT JOINs (containers, FCOMEX etc.) repetem o mesmo processo
                # em várias linhas. Aqui conta-se 1 linha por processo.
                if "documentId" in dados_dee.columns:
                    dados_dee = dados_dee.drop_duplicates(subset="documentId").copy()

                estimada_dee = estimada_dee.loc[dados_dee.index]

                # ------------------------------------------
                # FILTROS GERAIS DA ABA PRÉ-ALERTA
                # ------------------------------------------
                if data_inicial is not None and data_final is not None and data_inicial <= data_final:
                    abertura_dee = pd.to_datetime(
                        dados_dee["data_abertura"], errors="coerce"
                    ).dt.date
                    dados_dee = dados_dee.loc[
                        abertura_dee.between(data_inicial, data_final)
                    ].copy()

                if planta:
                    dados_dee = dados_dee.loc[
                        dados_dee["planta_do_importador"].astype(str).isin(planta)
                    ].copy()

                if categoria:
                    dados_dee = dados_dee.loc[
                        dados_dee["categoria"].astype(str).isin(categoria)
                    ].copy()

                if responsavel:
                    dados_dee = dados_dee.loc[
                        dados_dee["responsavel"].astype(str).isin(responsavel)
                    ].copy()

                # ------------------------------------------
                # FILTROS DE REFERÊNCIA
                # ------------------------------------------
                col_cliente_dee, col_pibernat_dee = st.columns(2)

                with col_cliente_dee:
                    filtro_cliente_dee = st.multiselect(
                        "Referência Cliente",
                        sorted(
                            dados_dee["referencia_cliente"]
                            .dropna().astype(str).unique().tolist()
                        ),
                        placeholder="Selecione uma referência",
                        key="filtro_cliente_data_efetivo_embarque"
                    )

                with col_pibernat_dee:
                    filtro_pibernat_dee = st.multiselect(
                        "Referência Pibernat",
                        sorted(
                            dados_dee["referencia_pibernat"]
                            .dropna().astype(str).unique().tolist()
                        ),
                        placeholder="Selecione uma referência",
                        key="filtro_pibernat_data_efetivo_embarque"
                    )

                if filtro_cliente_dee:
                    dados_dee = dados_dee.loc[
                        dados_dee["referencia_cliente"].astype(str).isin(filtro_cliente_dee)
                    ].copy()

                if filtro_pibernat_dee:
                    dados_dee = dados_dee.loc[
                        dados_dee["referencia_pibernat"].astype(str).isin(filtro_pibernat_dee)
                    ].copy()

                # ------------------------------------------
                # MÉTRICA: DIAS ÚTEIS (data estimada -> hoje)
                # ------------------------------------------
                hoje_dee = pd.Timestamp.now(tz="America/Sao_Paulo").date()
                datas_dee = estimada_dee.reindex(dados_dee.index).dt.date

                if not dados_dee.empty:
                    ano_min_dee = min(min(datas_dee).year, hoje_dee.year)
                    ano_max_dee = max(max(datas_dee).year, hoje_dee.year)

                    feriados_dee = np.array(
                        [
                            np.datetime64(d, "D")
                            for d in feriados_nacionais(ano_min_dee, ano_max_dee)
                        ],
                        dtype="datetime64[D]"
                    )

                    dias_dee = np.busday_count(
                        np.array(datas_dee.tolist(), dtype="datetime64[D]"),
                        np.datetime64(hoje_dee, "D"),
                        holidays=feriados_dee
                    )

                    dados_dee["Dias"] = pd.Series(
                        dias_dee, index=dados_dee.index, dtype="int64"
                    )
                else:
                    dados_dee["Dias"] = pd.Series(
                        dtype="int64", index=dados_dee.index
                    )

                # ------------------------------------------
                # MÉTRICA: FAROL
                # ------------------------------------------
                dados_dee["Farol"] = "DENTRO DO PRAZO"
                dados_dee.loc[dados_dee["Dias"] == 2, "Farol"] = "ATENÇÃO"
                dados_dee.loc[dados_dee["Dias"] == 3, "Farol"] = "ALERTA"
                dados_dee.loc[dados_dee["Dias"] > 3, "Farol"] = "ATRASO"

                # ------------------------------------------
                # GRÁFICO + QUANTIDADES
                # ------------------------------------------
                ordem_dee = ["DENTRO DO PRAZO", "ATENÇÃO", "ALERTA", "ATRASO"]

                cores_dee = {
                    "DENTRO DO PRAZO": "#22C55E",
                    "ATENÇÃO": "#FACC15",
                    "ALERTA": "#F97316",
                    "ATRASO": "#EF0000"
                }

                icones_dee = {
                    "DENTRO DO PRAZO": "🟢",
                    "ATENÇÃO": "🟡",
                    "ALERTA": "🟠",
                    "ATRASO": "🔴"
                }

                contagem_dee = (
                    dados_dee["Farol"]
                    .value_counts()
                    .reindex(ordem_dee, fill_value=0)
                )
                total_dee = int(contagem_dee.sum())

                grafico_dee, qtd_dee, _ = st.columns([1.3, 1, 2])

                with grafico_dee:
                    if total_dee:
                        ativos_dee = contagem_dee[contagem_dee > 0]

                        fig_dee = go.Figure(
                            go.Pie(
                                labels=ativos_dee.index.tolist(),
                                values=ativos_dee.values.tolist(),
                                hole=0.6,
                                sort=False,
                                rotation=90,
                                marker=dict(
                                    colors=[cores_dee[n] for n in ativos_dee.index]
                                ),
                                textinfo="percent",
                                textposition="auto",
                                hovertemplate=(
                                    "%{label}<br>Qtd: %{value}<br>"
                                    "%{percent}<extra></extra>"
                                )
                            )
                        )

                        fig_dee.update_layout(
                            title=dict(
                                text="<b>Percentual</b>",
                                x=0.5,
                                y=0.98,
                                xanchor="center",
                                yanchor="top",
                                font=dict(size=14)
                            ),
                            showlegend=False,
                            height=240,
                            margin=dict(t=60, b=10, l=30, r=30),
                            paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(0,0,0,0)"
                        )

                        st.plotly_chart(
                            fig_dee,
                            use_container_width=True,
                            key="grafico_data_efetivo_embarque"
                        )
                    else:
                        st.info("Nenhum embarque pendente encontrado.")

                with qtd_dee:
                    st.markdown("**Qtd**")
                    st.markdown(f"## {total_dee}")

                    for nome_dee, qtd_farol_dee in contagem_dee.items():
                        if qtd_farol_dee:
                            st.markdown(
                                f"{icones_dee[nome_dee]} **{nome_dee}: {qtd_farol_dee}**"
                            )

                # ------------------------------------------
                # TABELA DETALHADA
                # ------------------------------------------
                colunas_dee = [
                    "currentPhase",
                    "referencia_cliente",
                    "referencia_pibernat",
                    "responsavel",
                    "planta_do_importador",
                    "categoria",
                    "nome_do_exportador",
                    "modal",
                    "data_estimada_embarque",
                    "data_efetiva_embarque",
                    "Dias",
                    "Farol",
                    "obsDescricao"
                ]

                existentes_dee = [c for c in colunas_dee if c in dados_dee.columns]

                tabela_dee = dados_dee[existentes_dee].copy().rename(columns={
                    "currentPhase": "Status",
                    "referencia_cliente": "Referência Cliente",
                    "referencia_pibernat": "Referência Pibernat",
                    "responsavel": "Responsável",
                    "planta_do_importador": "Planta",
                    "categoria": "Categoria",
                    "nome_do_exportador": "Exportador",
                    "modal": "Modal",
                    "data_estimada_embarque": "Data Estimada Embarque",
                    "data_efetiva_embarque": "Data Efetiva Embarque",
                    "obsDescricao": "Observação"
                })

                for coluna_dee in ["Data Estimada Embarque", "Data Efetiva Embarque"]:
                    if coluna_dee in tabela_dee.columns:
                        tabela_dee[coluna_dee] = (
                            pd.to_datetime(
                                tabela_dee[coluna_dee], errors="coerce", utc=True
                            )
                            .dt.tz_convert("America/Sao_Paulo")
                            .dt.strftime("%d/%m/%Y")
                            .fillna("")
                        )

                st.dataframe(
                    tabela_dee.style.map(estilizar_farol, subset=["Farol"]),
                    use_container_width=True,
                    hide_index=True
                )



            # ==========================================
            # MEDIÇÃO - CONTROLE DE ENVIO DE INSTRUÇÃO DE DESEMBARAÇO
            # ==========================================
            st.divider()
            st.markdown("### 📐 Medição: Controle de Envio de Instrução de Desembaraço")
            st.markdown("**⏱️ Instrução Prazo (dias úteis):**")
            st.markdown(
                "🟢 Até 1 dia = **Dentro do Prazo**  |  🟡 2 dias = **Atenção**  |  "
                "🟠 3 dias = **Alerta**  |  🔴 Mais de 3 dias = **Atraso**"
            )

            dados_ins = df.copy()

            colunas_obrigatorias_ins = [
                "cancelamento_de_processo", "currentPhase",
                "data_efetiva_embarque", "data_email_instrucao_despacho"
            ]
            faltantes_ins = [
                c for c in colunas_obrigatorias_ins if c not in dados_ins.columns
            ]

            if faltantes_ins:
                st.error("Colunas ausentes para esta medição: " + ", ".join(faltantes_ins))

            else:
                # ------------------------------------------
                # REGRAS FIXAS
                # 1. Cancelamento vazio ou "0"
                # 2. Excluir currentPhase = Conclusão
                # 3. data_efetiva_embarque preenchida
                # 4. data_email_instrucao_despacho vazia
                # ------------------------------------------
                cancelamento_ins = (
                    dados_ins["cancelamento_de_processo"]
                    .astype("string")
                    .str.strip()
                )

                status_ins = (
                    dados_ins["currentPhase"]
                    .astype("string")
                    .str.strip()
                    .str.casefold()
                )

                embarque_ins = pd.to_datetime(
                    dados_ins["data_efetiva_embarque"], errors="coerce", utc=True
                ).dt.tz_convert("America/Sao_Paulo").dt.tz_localize(None)

                instrucao_ins = pd.to_datetime(
                    dados_ins["data_email_instrucao_despacho"], errors="coerce", utc=True
                )

                mascara_ins = (
                    cancelamento_ins.isin(["", "0"])
                    & status_ins.notna()
                    & status_ins.ne("conclusão")
                    & embarque_ins.notna()
                    & instrucao_ins.isna()
                ).fillna(False)

                dados_ins = dados_ins.loc[mascara_ins].copy()

                # Os LEFT JOINs repetem o mesmo processo em várias linhas.
                # Aqui conta-se 1 linha por processo.
                if "documentId" in dados_ins.columns:
                    dados_ins = dados_ins.drop_duplicates(subset="documentId").copy()

                embarque_ins = embarque_ins.loc[dados_ins.index]

                # ------------------------------------------
                # FILTROS GERAIS DA ABA PRÉ-ALERTA
                # ------------------------------------------
                if data_inicial is not None and data_final is not None and data_inicial <= data_final:
                    abertura_ins = pd.to_datetime(
                        dados_ins["data_abertura"], errors="coerce"
                    ).dt.date
                    dados_ins = dados_ins.loc[
                        abertura_ins.between(data_inicial, data_final)
                    ].copy()

                if planta:
                    dados_ins = dados_ins.loc[
                        dados_ins["planta_do_importador"].astype(str).isin(planta)
                    ].copy()

                if categoria:
                    dados_ins = dados_ins.loc[
                        dados_ins["categoria"].astype(str).isin(categoria)
                    ].copy()

                if responsavel:
                    dados_ins = dados_ins.loc[
                        dados_ins["responsavel"].astype(str).isin(responsavel)
                    ].copy()

                # ------------------------------------------
                # FILTROS DE REFERÊNCIA
                # ------------------------------------------
                col_cliente_ins, col_pibernat_ins = st.columns(2)

                with col_cliente_ins:
                    filtro_cliente_ins = st.multiselect(
                        "Referência Cliente",
                        sorted(
                            dados_ins["referencia_cliente"]
                            .dropna().astype(str).unique().tolist()
                        ),
                        placeholder="Selecione uma referência",
                        key="filtro_cliente_instrucao_desembaraco"
                    )

                with col_pibernat_ins:
                    filtro_pibernat_ins = st.multiselect(
                        "Referência Pibernat",
                        sorted(
                            dados_ins["referencia_pibernat"]
                            .dropna().astype(str).unique().tolist()
                        ),
                        placeholder="Selecione uma referência",
                        key="filtro_pibernat_instrucao_desembaraco"
                    )

                if filtro_cliente_ins:
                    dados_ins = dados_ins.loc[
                        dados_ins["referencia_cliente"].astype(str).isin(filtro_cliente_ins)
                    ].copy()

                if filtro_pibernat_ins:
                    dados_ins = dados_ins.loc[
                        dados_ins["referencia_pibernat"].astype(str).isin(filtro_pibernat_ins)
                    ].copy()

                # ------------------------------------------
                # MÉTRICA: DIAS ÚTEIS (embarque efetivo -> hoje)
                # ------------------------------------------
                hoje_ins = pd.Timestamp.now(tz="America/Sao_Paulo").date()
                datas_ins = embarque_ins.reindex(dados_ins.index).dt.date

                if not dados_ins.empty:
                    ano_min_ins = min(min(datas_ins).year, hoje_ins.year)
                    ano_max_ins = max(max(datas_ins).year, hoje_ins.year)

                    feriados_ins = np.array(
                        [
                            np.datetime64(d, "D")
                            for d in feriados_nacionais(ano_min_ins, ano_max_ins)
                        ],
                        dtype="datetime64[D]"
                    )

                    dias_ins = np.busday_count(
                        np.array(datas_ins.tolist(), dtype="datetime64[D]"),
                        np.datetime64(hoje_ins, "D"),
                        holidays=feriados_ins
                    )

                    dados_ins["Dias"] = pd.Series(
                        dias_ins, index=dados_ins.index, dtype="int64"
                    )
                else:
                    dados_ins["Dias"] = pd.Series(
                        dtype="int64", index=dados_ins.index
                    )

                # ------------------------------------------
                # MÉTRICA: FAROL
                # ------------------------------------------
                dados_ins["Farol"] = "DENTRO DO PRAZO"
                dados_ins.loc[dados_ins["Dias"] == 2, "Farol"] = "ATENÇÃO"
                dados_ins.loc[dados_ins["Dias"] == 3, "Farol"] = "ALERTA"
                dados_ins.loc[dados_ins["Dias"] > 3, "Farol"] = "ATRASO"

                # ------------------------------------------
                # GRÁFICO + QUANTIDADES
                # ------------------------------------------
                ordem_ins = ["DENTRO DO PRAZO", "ATENÇÃO", "ALERTA", "ATRASO"]

                cores_ins = {
                    "DENTRO DO PRAZO": "#22C55E",
                    "ATENÇÃO": "#FACC15",
                    "ALERTA": "#F97316",
                    "ATRASO": "#EF0000"
                }

                icones_ins = {
                    "DENTRO DO PRAZO": "🟢",
                    "ATENÇÃO": "🟡",
                    "ALERTA": "🟠",
                    "ATRASO": "🔴"
                }

                contagem_ins = (
                    dados_ins["Farol"]
                    .value_counts()
                    .reindex(ordem_ins, fill_value=0)
                )
                total_ins = int(contagem_ins.sum())

                grafico_ins, qtd_ins, _ = st.columns([1.3, 1, 2])

                with grafico_ins:
                    if total_ins:
                        ativos_ins = contagem_ins[contagem_ins > 0]

                        fig_ins = go.Figure(
                            go.Pie(
                                labels=ativos_ins.index.tolist(),
                                values=ativos_ins.values.tolist(),
                                hole=0.6,
                                sort=False,
                                rotation=90,
                                marker=dict(
                                    colors=[cores_ins[n] for n in ativos_ins.index]
                                ),
                                textinfo="percent",
                                textposition="auto",
                                hovertemplate=(
                                    "%{label}<br>Qtd: %{value}<br>"
                                    "%{percent}<extra></extra>"
                                )
                            )
                        )

                        fig_ins.update_layout(
                            title=dict(
                                text="<b>Percentual</b>",
                                x=0.5,
                                y=0.98,
                                xanchor="center",
                                yanchor="top",
                                font=dict(size=14)
                            ),
                            showlegend=False,
                            height=240,
                            margin=dict(t=60, b=10, l=30, r=30),
                            paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(0,0,0,0)"
                        )

                        st.plotly_chart(
                            fig_ins,
                            use_container_width=True,
                            key="grafico_instrucao_desembaraco"
                        )
                    else:
                        st.info("Nenhuma instrução de desembaraço pendente encontrada.")

                with qtd_ins:
                    st.markdown("**Qtd**")
                    st.markdown(f"## {total_ins}")

                    for nome_ins, qtd_farol_ins in contagem_ins.items():
                        if qtd_farol_ins:
                            st.markdown(
                                f"{icones_ins[nome_ins]} **{nome_ins}: {qtd_farol_ins}**"
                            )

                # ------------------------------------------
                # TABELA DETALHADA
                # ------------------------------------------
                colunas_ins = [
                    "currentPhase",
                    "referencia_cliente",
                    "referencia_pibernat",
                    "responsavel",
                    "planta_do_importador",
                    "categoria",
                    "nome_do_exportador",
                    "modal",
                    "data_efetiva_embarque",
                    "data_email_instrucao_despacho",
                    "Dias",
                    "Farol",
                    "obsDescricao"
                ]

                existentes_ins = [c for c in colunas_ins if c in dados_ins.columns]

                tabela_ins = dados_ins[existentes_ins].copy().rename(columns={
                    "currentPhase": "Status",
                    "referencia_cliente": "Referência Cliente",
                    "referencia_pibernat": "Referência Pibernat",
                    "responsavel": "Responsável",
                    "planta_do_importador": "Planta",
                    "categoria": "Categoria",
                    "nome_do_exportador": "Exportador",
                    "modal": "Modal",
                    "data_efetiva_embarque": "Data Efetiva Embarque",
                    "data_email_instrucao_despacho": "Data E-mail Instrução de Despacho",
                    "obsDescricao": "Observação"
                })

                for coluna_ins in [
                    "Data Efetiva Embarque",
                    "Data E-mail Instrução de Despacho"
                ]:
                    if coluna_ins in tabela_ins.columns:
                        tabela_ins[coluna_ins] = (
                            pd.to_datetime(
                                tabela_ins[coluna_ins], errors="coerce", utc=True
                            )
                            .dt.tz_convert("America/Sao_Paulo")
                            .dt.strftime("%d/%m/%Y")
                            .fillna("")
                        )

                st.dataframe(
                    tabela_ins.style.map(estilizar_farol, subset=["Farol"]),
                    use_container_width=True,
                    hide_index=True
                )


    # ==========================================
    # TERCEIRA DIVISÃO - TRÂNSITO INTERNACIONAL
    # ==========================================

    with aba_transito:
            dados_transito = df.copy()

            col1, col2, col3, col4 = st.columns(4)

                        
                      
                        # FILTRO DE PERÍODO
            with col1:
                
                            st.markdown("**Período de abertura**")
                
                            data_inicial = st.date_input(
                                "Data inicial",
                                value=None,
                                format="DD/MM/YYYY",
                                key="data_inicial_transito"
                            )
                
                            data_final = st.date_input(
                                "Data final",
                                value=None,
                                format="DD/MM/YYYY",
                                key="data_final_transito"
                            )
                
                            # Aplicar o filtro quando as duas datas forem selecionadas
                            if data_inicial is not None and data_final is not None:
                
                                if data_inicial <= data_final:
                
                                    dados_transito["data_abertura"] = pd.to_datetime(
                                        dados_transito["data_abertura"],
                                        errors="coerce"
                                    )
                
                                    dados_transito = dados_transito[
                                        dados_transito["data_abertura"].dt.date.between(
                                            data_inicial,
                                            data_final
                                        )
                                    ]
                
                                else:
                                    st.warning(
                                        "A data inicial não pode ser maior que a data final."
                                    )
                
                
                
                        # FILTRO DE PLANTA
            with col2:
                
                            st.markdown("**Planta**")
                
                            if "planta_do_importador" in dados_transito.columns:
                
                                plantas = sorted(
                                    dados_transito["planta_do_importador"].dropna().astype(str).unique()
                                )
                
                                planta = st.multiselect(
                                    "Selecione a planta",
                                    plantas,
                                    key="filtro_planta_transito",
                                    label_visibility="collapsed"
                                )
                
                                if planta:
                                    dados_transito = dados_transito[
                                        dados_transito["planta_do_importador"].astype(str).isin(planta)
                                    ]
                
                            else:
                                st.warning("Campo planta não encontrado.")
                
                        # FILTRO DE CATEGORIA
            with col3:
                
                            st.markdown("**Categoria**")
                
                            if "categoria" in dados_transito.columns:
                
                                categorias = sorted(
                                    dados_transito["categoria"].dropna().astype(str).unique()
                                )
                
                                categoria = st.multiselect(
                                    "Selecione a categoria",
                                    categorias,
                                    key="filtro_categoria_transito",
                                    label_visibility="collapsed"
                                )
                
                                if categoria:
                                    dados_transito = dados_transito[
                                        dados_transito["categoria"].astype(str).isin(categoria)
                                    ]
                
                            else:
                                st.warning("Campo categoria não encontrado.")
                
                        # FILTRO DE RESPONSÁVEL
            with col4:
                
                            st.markdown("**Responsável**")
                
                            if "responsavel" in dados_transito.columns:
                
                                responsaveis = sorted(
                                    dados_transito["responsavel"].dropna().astype(str).unique()
                                )
                
                                responsavel = st.multiselect(
                                    "Selecione o responsável",
                                    responsaveis,
                                    key="filtro_responsavel_transito",
                                    label_visibility="collapsed"
                                )
                
                                if responsavel:
                                    dados_transito = dados_transito[
                                        dados_transito["responsavel"].astype(str).isin(responsavel)
                                    ]
                
                            else:
                                st.warning("Campo responsável não encontrado.")
                

                

            # ==========================================
            # Medição: Controle de Conhecimento de Embarque Assinado
            #  Controle de Envio de Instrução de Desembaraço, com este mesmo recuo)
            # ==========================================
            st.divider()
            st.markdown("### 📐 Medição: Controle de Conhecimento de Embarque Assinado")
            st.markdown("**⏱️ Instrução Prazo (dias úteis):**")
            st.markdown(
                "🟢 Até 1 dia = **Dentro do Prazo**  |  🟡 2 dias = **Atenção**  |  "
                "🟠 3 dias = **Alerta**  |  🔴 Mais de 3 dias = **Atraso**"
            )

            dados_ces = df.copy()

            colunas_obrigatorias_ces = [
                "cancelamento_de_processo", "currentPhase",
                "data_efetiva_embarque", "conhecimento_embarque_assinado"
            ]
            faltantes_ces = [
                c for c in colunas_obrigatorias_ces if c not in dados_ces.columns
            ]

            if faltantes_ces:
                st.error("Colunas ausentes para esta medição: " + ", ".join(faltantes_ces))

            else:
                # ------------------------------------------
                # REGRAS FIXAS
                # 1. Cancelamento vazio ou "0"
                # 2. Excluir currentPhase = Conclusão
                # 3. data_efetiva_embarque preenchida
                # 4. conhecimento_embarque_assinado vazio
                # ------------------------------------------
                cancelamento_ces = (
                    dados_ces["cancelamento_de_processo"]
                    .astype("string")
                    .str.strip()
                )

                status_ces = (
                    dados_ces["currentPhase"]
                    .astype("string")
                    .str.strip()
                    .str.casefold()
                )

                embarque_ces = pd.to_datetime(
                    dados_ces["data_efetiva_embarque"], errors="coerce", utc=True
                ).dt.tz_convert("America/Sao_Paulo").dt.tz_localize(None)

                # IS NULL no BigQuery: o campo não pode ter valor nenhum
                assinado_ces = dados_ces["conhecimento_embarque_assinado"]

                mascara_ces = (
                    cancelamento_ces.isin(["", "0"])
                    & status_ces.notna()
                    & status_ces.ne("conclusão")
                    & embarque_ces.notna()
                    & assinado_ces.isna()
                ).fillna(False)

                dados_ces = dados_ces.loc[mascara_ces].copy()

                # Os LEFT JOINs repetem o mesmo processo em várias linhas.
                # Aqui conta-se 1 linha por processo.
                if "documentId" in dados_ces.columns:
                    dados_ces = dados_ces.drop_duplicates(subset="documentId").copy()

                embarque_ces = embarque_ces.loc[dados_ces.index]

                # ------------------------------------------
                # FILTROS GERAIS DA ABA PRÉ-ALERTA
                # ------------------------------------------
                if data_inicial is not None and data_final is not None and data_inicial <= data_final:
                    abertura_ces = pd.to_datetime(
                        dados_ces["data_abertura"], errors="coerce"
                    ).dt.date
                    dados_ces = dados_ces.loc[
                        abertura_ces.between(data_inicial, data_final)
                    ].copy()

                if planta:
                    dados_ces = dados_ces.loc[
                        dados_ces["planta_do_importador"].astype(str).isin(planta)
                    ].copy()

                if categoria:
                    dados_ces = dados_ces.loc[
                        dados_ces["categoria"].astype(str).isin(categoria)
                    ].copy()

                if responsavel:
                    dados_ces = dados_ces.loc[
                        dados_ces["responsavel"].astype(str).isin(responsavel)
                    ].copy()

                # ------------------------------------------
                # FILTROS DE REFERÊNCIA
                # ------------------------------------------
                col_cliente_ces, col_pibernat_ces = st.columns(2)

                with col_cliente_ces:
                    filtro_cliente_ces = st.multiselect(
                        "Referência Cliente",
                        sorted(
                            dados_ces["referencia_cliente"]
                            .dropna().astype(str).unique().tolist()
                        ),
                        placeholder="Selecione uma referência",
                        key="filtro_cliente_conhecimento_assinado"
                    )

                with col_pibernat_ces:
                    filtro_pibernat_ces = st.multiselect(
                        "Referência Pibernat",
                        sorted(
                            dados_ces["referencia_pibernat"]
                            .dropna().astype(str).unique().tolist()
                        ),
                        placeholder="Selecione uma referência",
                        key="filtro_pibernat_conhecimento_assinado"
                    )

                if filtro_cliente_ces:
                    dados_ces = dados_ces.loc[
                        dados_ces["referencia_cliente"].astype(str).isin(filtro_cliente_ces)
                    ].copy()

                if filtro_pibernat_ces:
                    dados_ces = dados_ces.loc[
                        dados_ces["referencia_pibernat"].astype(str).isin(filtro_pibernat_ces)
                    ].copy()

                # ------------------------------------------
                # MÉTRICA: DIAS ÚTEIS (embarque efetivo -> hoje)
                # ------------------------------------------
                hoje_ces = pd.Timestamp.now(tz="America/Sao_Paulo").date()
                datas_ces = embarque_ces.reindex(dados_ces.index).dt.date

                if not dados_ces.empty:
                    ano_min_ces = min(min(datas_ces).year, hoje_ces.year)
                    ano_max_ces = max(max(datas_ces).year, hoje_ces.year)

                    feriados_ces = np.array(
                        [
                            np.datetime64(d, "D")
                            for d in feriados_nacionais(ano_min_ces, ano_max_ces)
                        ],
                        dtype="datetime64[D]"
                    )

                    dias_ces = np.busday_count(
                        np.array(datas_ces.tolist(), dtype="datetime64[D]"),
                        np.datetime64(hoje_ces, "D"),
                        holidays=feriados_ces
                    )

                    dados_ces["Dias"] = pd.Series(
                        dias_ces, index=dados_ces.index, dtype="int64"
                    )
                else:
                    dados_ces["Dias"] = pd.Series(
                        dtype="int64", index=dados_ces.index
                    )

                # ------------------------------------------
                # MÉTRICA: FAROL
                # ------------------------------------------
                dados_ces["Farol"] = "DENTRO DO PRAZO"
                dados_ces.loc[dados_ces["Dias"] == 2, "Farol"] = "ATENÇÃO"
                dados_ces.loc[dados_ces["Dias"] == 3, "Farol"] = "ALERTA"
                dados_ces.loc[dados_ces["Dias"] > 3, "Farol"] = "ATRASO"

                # ------------------------------------------
                # GRÁFICO + QUANTIDADES
                # ------------------------------------------
                ordem_ces = ["DENTRO DO PRAZO", "ATENÇÃO", "ALERTA", "ATRASO"]

                cores_ces = {
                    "DENTRO DO PRAZO": "#22C55E",
                    "ATENÇÃO": "#FACC15",
                    "ALERTA": "#F97316",
                    "ATRASO": "#EF0000"
                }

                icones_ces = {
                    "DENTRO DO PRAZO": "🟢",
                    "ATENÇÃO": "🟡",
                    "ALERTA": "🟠",
                    "ATRASO": "🔴"
                }

                contagem_ces = (
                    dados_ces["Farol"]
                    .value_counts()
                    .reindex(ordem_ces, fill_value=0)
                )
                total_ces = int(contagem_ces.sum())

                grafico_ces, qtd_ces, _ = st.columns([1.3, 1, 2])

                with grafico_ces:
                    if total_ces:
                        ativos_ces = contagem_ces[contagem_ces > 0]

                        fig_ces = go.Figure(
                            go.Pie(
                                labels=ativos_ces.index.tolist(),
                                values=ativos_ces.values.tolist(),
                                hole=0.6,
                                sort=False,
                                rotation=90,
                                marker=dict(
                                    colors=[cores_ces[n] for n in ativos_ces.index]
                                ),
                                textinfo="percent",
                                textposition="auto",
                                hovertemplate=(
                                    "%{label}<br>Qtd: %{value}<br>"
                                    "%{percent}<extra></extra>"
                                )
                            )
                        )

                        fig_ces.update_layout(
                            title=dict(
                                text="<b>Percentual</b>",
                                x=0.5,
                                y=0.98,
                                xanchor="center",
                                yanchor="top",
                                font=dict(size=14)
                            ),
                            showlegend=False,
                            height=240,
                            margin=dict(t=60, b=10, l=30, r=30),
                            paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(0,0,0,0)"
                        )

                        st.plotly_chart(
                            fig_ces,
                            use_container_width=True,
                            key="grafico_conhecimento_embarque_assinado"
                        )
                    else:
                        st.info("Nenhum conhecimento de embarque pendente encontrado.")

                with qtd_ces:
                    st.markdown("**Qtd**")
                    st.markdown(f"## {total_ces}")

                    for nome_ces, qtd_farol_ces in contagem_ces.items():
                        if qtd_farol_ces:
                            st.markdown(
                                f"{icones_ces[nome_ces]} **{nome_ces}: {qtd_farol_ces}**"
                            )

                # ------------------------------------------
                # TABELA DETALHADA
                # ------------------------------------------
                colunas_ces = [
                    "currentPhase",
                    "referencia_cliente",
                    "referencia_pibernat",
                    "responsavel",
                    "planta_do_importador",
                    "categoria",
                    "nome_do_exportador",
                    "modal",
                    "data_efetiva_embarque",
                    "conhecimento_embarque_assinado",
                    "Dias",
                    "Farol",
                    "obsDescricao"
                ]

                existentes_ces = [c for c in colunas_ces if c in dados_ces.columns]

                tabela_ces = dados_ces[existentes_ces].copy().rename(columns={
                    "currentPhase": "Status",
                    "referencia_cliente": "Referência Cliente",
                    "referencia_pibernat": "Referência Pibernat",
                    "responsavel": "Responsável",
                    "planta_do_importador": "Planta",
                    "categoria": "Categoria",
                    "nome_do_exportador": "Exportador",
                    "modal": "Modal",
                    "data_efetiva_embarque": "Data Efetiva Embarque",
                    "conhecimento_embarque_assinado": "Conhecimento de Embarque Assinado",
                    "obsDescricao": "Observação"
                })

                if "Data Efetiva Embarque" in tabela_ces.columns:
                    tabela_ces["Data Efetiva Embarque"] = (
                        pd.to_datetime(
                            tabela_ces["Data Efetiva Embarque"], errors="coerce", utc=True
                        )
                        .dt.tz_convert("America/Sao_Paulo")
                        .dt.strftime("%d/%m/%Y")
                        .fillna("")
                    )

                st.dataframe(
                    tabela_ces.style.map(estilizar_farol, subset=["Farol"]),
                    use_container_width=True,
                    hide_index=True
                )


               # ==========================================
            # MEDIÇÃO - CONTROLE DE REDESTINADO PARA DECIMAR (SE SIM)
            # (colar dentro de "with aba_pre_alerta:", logo depois do bloco
            #  Controle de Conhecimento de Embarque Assinado, com este mesmo recuo)
            # ==========================================
            st.divider()
            st.markdown("### 📐 Medição: Controle de Redestinado para Decimar (Se SIM)")
            st.markdown("**⏱️ Instrução Prazo (dias úteis):**")
            st.markdown(
                "🟢 Até 1 dia = **Dentro do Prazo**  |  🟡 2 dias = **Atenção**  |  "
                "🟠 3 dias = **Alerta**  |  🔴 Mais de 3 dias = **Atraso**"
            )

            dados_red = df.copy()

            colunas_obrigatorias_red = [
                "cancelamento_de_processo", "currentPhase",
                "data_estimada_chegada_booking", "datas_solicitacao_redestinacao",
                "tipo_estufagem"
            ]
            faltantes_red = [
                c for c in colunas_obrigatorias_red if c not in dados_red.columns
            ]

            if faltantes_red:
                st.error("Colunas ausentes para esta medição: " + ", ".join(faltantes_red))

            else:
                # ------------------------------------------
                # REGRAS FIXAS
                # 1. Cancelamento vazio ou "0"
                # 2. Excluir currentPhase = Conclusão
                # 3. data_estimada_chegada_booking preenchida
                # 4. datas_solicitacao_redestinacao vazia
                # 5. tipo_estufagem = "FCL"
                # ------------------------------------------
                cancelamento_red = (
                    dados_red["cancelamento_de_processo"]
                    .astype("string")
                    .str.strip()
                )

                status_red = (
                    dados_red["currentPhase"]
                    .astype("string")
                    .str.strip()
                    .str.casefold()
                )

                chegada_red = pd.to_datetime(
                    dados_red["data_estimada_chegada_booking"], errors="coerce", utc=True
                ).dt.tz_convert("America/Sao_Paulo").dt.tz_localize(None)

                # IS NULL no BigQuery: o campo não pode ter valor nenhum
                solicitacao_red = dados_red["datas_solicitacao_redestinacao"]

                estufagem_red = (
                    dados_red["tipo_estufagem"]
                    .astype("string")
                    .str.strip()
                    .str.upper()
                )

                mascara_red = (
                    cancelamento_red.isin(["", "0"])
                    & (estufagem_red == "FCL")
                    & status_red.notna()
                    & status_red.ne("conclusão")
                    & chegada_red.notna()
                    & solicitacao_red.isna()
                ).fillna(False)

                dados_red = dados_red.loc[mascara_red].copy()

                # Os LEFT JOINs repetem o mesmo processo em várias linhas.
                # Aqui conta-se 1 linha por processo.
                if "documentId" in dados_red.columns:
                    dados_red = dados_red.drop_duplicates(subset="documentId").copy()

                chegada_red = chegada_red.loc[dados_red.index]

                # ------------------------------------------
                # FILTROS GERAIS DA ABA PRÉ-ALERTA
                # ------------------------------------------
                if data_inicial is not None and data_final is not None and data_inicial <= data_final:
                    abertura_red = pd.to_datetime(
                        dados_red["data_abertura"], errors="coerce"
                    ).dt.date
                    dados_red = dados_red.loc[
                        abertura_red.between(data_inicial, data_final)
                    ].copy()

                if planta:
                    dados_red = dados_red.loc[
                        dados_red["planta_do_importador"].astype(str).isin(planta)
                    ].copy()

                if categoria:
                    dados_red = dados_red.loc[
                        dados_red["categoria"].astype(str).isin(categoria)
                    ].copy()

                if responsavel:
                    dados_red = dados_red.loc[
                        dados_red["responsavel"].astype(str).isin(responsavel)
                    ].copy()

                # ------------------------------------------
                # FILTROS DE REFERÊNCIA
                # ------------------------------------------
                col_cliente_red, col_pibernat_red = st.columns(2)

                with col_cliente_red:
                    filtro_cliente_red = st.multiselect(
                        "Referência Cliente",
                        sorted(
                            dados_red["referencia_cliente"]
                            .dropna().astype(str).unique().tolist()
                        ),
                        placeholder="Selecione uma referência",
                        key="filtro_cliente_redestinado_decimar"
                    )

                with col_pibernat_red:
                    filtro_pibernat_red = st.multiselect(
                        "Referência Pibernat",
                        sorted(
                            dados_red["referencia_pibernat"]
                            .dropna().astype(str).unique().tolist()
                        ),
                        placeholder="Selecione uma referência",
                        key="filtro_pibernat_redestinado_decimar"
                    )

                if filtro_cliente_red:
                    dados_red = dados_red.loc[
                        dados_red["referencia_cliente"].astype(str).isin(filtro_cliente_red)
                    ].copy()

                if filtro_pibernat_red:
                    dados_red = dados_red.loc[
                        dados_red["referencia_pibernat"].astype(str).isin(filtro_pibernat_red)
                    ].copy()

                # ------------------------------------------
                # MÉTRICA: DIAS ÚTEIS (chegada estimada -> hoje)
                # Chegada futura gera valor negativo = Dentro do Prazo
                # ------------------------------------------
                hoje_red = pd.Timestamp.now(tz="America/Sao_Paulo").date()
                datas_red = chegada_red.reindex(dados_red.index).dt.date

                if not dados_red.empty:
                    ano_min_red = min(min(datas_red).year, hoje_red.year)
                    ano_max_red = max(max(datas_red).year, hoje_red.year)

                    feriados_red = np.array(
                        [
                            np.datetime64(d, "D")
                            for d in feriados_nacionais(ano_min_red, ano_max_red)
                        ],
                        dtype="datetime64[D]"
                    )

                    dias_red = np.busday_count(
                        np.array(datas_red.tolist(), dtype="datetime64[D]"),
                        np.datetime64(hoje_red, "D"),
                        holidays=feriados_red
                    )

                    dados_red["Dias"] = pd.Series(
                        dias_red, index=dados_red.index, dtype="int64"
                    )
                else:
                    dados_red["Dias"] = pd.Series(
                        dtype="int64", index=dados_red.index
                    )

                # ------------------------------------------
                # MÉTRICA: FAROL
                # ------------------------------------------
                dados_red["Farol"] = "DENTRO DO PRAZO"
                dados_red.loc[dados_red["Dias"] == 2, "Farol"] = "ATENÇÃO"
                dados_red.loc[dados_red["Dias"] == 3, "Farol"] = "ALERTA"
                dados_red.loc[dados_red["Dias"] > 3, "Farol"] = "ATRASO"

                # ------------------------------------------
                # GRÁFICO + QUANTIDADES
                # ------------------------------------------
                ordem_red = ["DENTRO DO PRAZO", "ATENÇÃO", "ALERTA", "ATRASO"]

                cores_red = {
                    "DENTRO DO PRAZO": "#22C55E",
                    "ATENÇÃO": "#FACC15",
                    "ALERTA": "#F97316",
                    "ATRASO": "#EF0000"
                }

                icones_red = {
                    "DENTRO DO PRAZO": "🟢",
                    "ATENÇÃO": "🟡",
                    "ALERTA": "🟠",
                    "ATRASO": "🔴"
                }

                contagem_red = (
                    dados_red["Farol"]
                    .value_counts()
                    .reindex(ordem_red, fill_value=0)
                )
                total_red = int(contagem_red.sum())

                grafico_red, qtd_red, _ = st.columns([1.3, 1, 2])

                with grafico_red:
                    if total_red:
                        ativos_red = contagem_red[contagem_red > 0]

                        fig_red = go.Figure(
                            go.Pie(
                                labels=ativos_red.index.tolist(),
                                values=ativos_red.values.tolist(),
                                hole=0.6,
                                sort=False,
                                rotation=90,
                                marker=dict(
                                    colors=[cores_red[n] for n in ativos_red.index]
                                ),
                                textinfo="percent",
                                textposition="auto",
                                hovertemplate=(
                                    "%{label}<br>Qtd: %{value}<br>"
                                    "%{percent}<extra></extra>"
                                )
                            )
                        )

                        fig_red.update_layout(
                            title=dict(
                                text="<b>Percentual</b>",
                                x=0.5,
                                y=0.98,
                                xanchor="center",
                                yanchor="top",
                                font=dict(size=14)
                            ),
                            showlegend=False,
                            height=240,
                            margin=dict(t=60, b=10, l=30, r=30),
                            paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(0,0,0,0)"
                        )

                        st.plotly_chart(
                            fig_red,
                            use_container_width=True,
                            key="grafico_redestinado_decimar"
                        )
                    else:
                        st.info("Nenhuma redestinação pendente encontrada.")

                with qtd_red:
                    st.markdown("**Qtd**")
                    st.markdown(f"## {total_red}")

                    for nome_red, qtd_farol_red in contagem_red.items():
                        if qtd_farol_red:
                            st.markdown(
                                f"{icones_red[nome_red]} **{nome_red}: {qtd_farol_red}**"
                            )

                # ------------------------------------------
                # TABELA DETALHADA
                # ------------------------------------------
                colunas_red = [
                    "currentPhase",
                    "referencia_cliente",
                    "referencia_pibernat",
                    "responsavel",
                    "planta_do_importador",
                    "categoria",
                    "nome_do_exportador",
                    "modal",
                    "tipo_estufagem",
                    "data_estimada_chegada_booking",
                    "datas_solicitacao_redestinacao",
                    "Dias",
                    "Farol",
                    "obsDescricao"
                ]

                existentes_red = [c for c in colunas_red if c in dados_red.columns]

                tabela_red = dados_red[existentes_red].copy().rename(columns={
                    "currentPhase": "Status",
                    "referencia_cliente": "Referência Cliente",
                    "referencia_pibernat": "Referência Pibernat",
                    "responsavel": "Responsável",
                    "planta_do_importador": "Planta",
                    "categoria": "Categoria",
                    "nome_do_exportador": "Exportador",
                    "modal": "Modal",
                    "tipo_estufagem": "Tipo Estufagem",
                    "data_estimada_chegada_booking": "Data Estimada Chegada Booking",
                    "datas_solicitacao_redestinacao": "Data Solicitação Redestinação",
                    "obsDescricao": "Observação"
                })

                for coluna_red in [
                    "Data Estimada Chegada Booking",
                    "Data Solicitação Redestinação"
                ]:
                    if coluna_red in tabela_red.columns:
                        tabela_red[coluna_red] = (
                            pd.to_datetime(
                                tabela_red[coluna_red], errors="coerce", utc=True
                            )
                            .dt.tz_convert("America/Sao_Paulo")
                            .dt.strftime("%d/%m/%Y")
                            .fillna("")
                        )

                st.dataframe(
                    tabela_red.style.map(estilizar_farol, subset=["Farol"]),
                    use_container_width=True,
                    hide_index=True
                ) 


            # ==========================================
            # MEDIÇÃO - CONTROLE DE CHEGADA DA CARGA
            # ==========================================
            st.divider()
            st.markdown("### 📐 Medição: Controle de Chegada da Carga")
            st.markdown("**⏱️ Instrução Prazo (dias úteis):**")
            st.markdown(
                "🟢 Até 1 dia = **Dentro do Prazo**  |  🟡 2 dias = **Atenção**  |  "
                "🟠 3 dias = **Alerta**  |  🔴 Mais de 3 dias = **Atraso**"
            )

            # Parte de dados_transito, que já tem aplicados os filtros da aba
            # (período de abertura, planta, categoria e responsável).
            dados_chg = dados_transito.copy()

            colunas_obrigatorias_chg = [
                "cancelamento_de_processo", "currentPhase",
                "data_estimada_chegada", "data_efetiva_chegada"
            ]
            faltantes_chg = [
                c for c in colunas_obrigatorias_chg if c not in dados_chg.columns
            ]

            if faltantes_chg:
                st.error("Colunas ausentes para esta medição: " + ", ".join(faltantes_chg))

            else:
                # ------------------------------------------
                # REGRAS FIXAS
                # 1. Cancelamento vazio ou "0"
                # 2. Excluir currentPhase = Conclusão
                # 3. data_estimada_chegada preenchida
                # 4. data_efetiva_chegada vazia
                # ------------------------------------------
                cancelamento_chg = (
                    dados_chg["cancelamento_de_processo"]
                    .astype("string")
                    .str.strip()
                )

                status_chg = (
                    dados_chg["currentPhase"]
                    .astype("string")
                    .str.strip()
                    .str.casefold()
                )

                estimada_chg = pd.to_datetime(
                    dados_chg["data_estimada_chegada"], errors="coerce", utc=True
                ).dt.tz_convert("America/Sao_Paulo").dt.tz_localize(None)

                # IS NULL no BigQuery: o campo não pode ter valor nenhum
                efetiva_chg = dados_chg["data_efetiva_chegada"]

                mascara_chg = (
                    cancelamento_chg.isin(["", "0"])
                    & status_chg.notna()
                    & status_chg.ne("conclusão")
                    & estimada_chg.notna()
                    & efetiva_chg.isna()
                ).fillna(False)

                dados_chg = dados_chg.loc[mascara_chg].copy()

                # Os LEFT JOINs repetem o mesmo processo em várias linhas.
                # Aqui conta-se 1 linha por processo.
                if "documentId" in dados_chg.columns:
                    dados_chg = dados_chg.drop_duplicates(subset="documentId").copy()

                estimada_chg = estimada_chg.loc[dados_chg.index]

                # ------------------------------------------
                # FILTROS DE REFERÊNCIA
                # ------------------------------------------
                col_cliente_chg, col_pibernat_chg = st.columns(2)

                with col_cliente_chg:
                    filtro_cliente_chg = st.multiselect(
                        "Referência Cliente",
                        sorted(
                            dados_chg["referencia_cliente"]
                            .dropna().astype(str).unique().tolist()
                        ),
                        placeholder="Selecione uma referência",
                        key="filtro_cliente_chegada_carga"
                    )

                with col_pibernat_chg:
                    filtro_pibernat_chg = st.multiselect(
                        "Referência Pibernat",
                        sorted(
                            dados_chg["referencia_pibernat"]
                            .dropna().astype(str).unique().tolist()
                        ),
                        placeholder="Selecione uma referência",
                        key="filtro_pibernat_chegada_carga"
                    )

                if filtro_cliente_chg:
                    dados_chg = dados_chg.loc[
                        dados_chg["referencia_cliente"].astype(str).isin(filtro_cliente_chg)
                    ].copy()

                if filtro_pibernat_chg:
                    dados_chg = dados_chg.loc[
                        dados_chg["referencia_pibernat"].astype(str).isin(filtro_pibernat_chg)
                    ].copy()

                # ------------------------------------------
                # MÉTRICA: DIAS ÚTEIS (chegada estimada -> hoje)
                # Chegada futura gera valor negativo = Dentro do Prazo
                # ------------------------------------------
                hoje_chg = pd.Timestamp.now(tz="America/Sao_Paulo").date()
                datas_chg = estimada_chg.reindex(dados_chg.index).dt.date

                if not dados_chg.empty:
                    ano_min_chg = min(min(datas_chg).year, hoje_chg.year)
                    ano_max_chg = max(max(datas_chg).year, hoje_chg.year)

                    feriados_chg = np.array(
                        [
                            np.datetime64(d, "D")
                            for d in feriados_nacionais(ano_min_chg, ano_max_chg)
                        ],
                        dtype="datetime64[D]"
                    )

                    dias_chg = np.busday_count(
                        np.array(datas_chg.tolist(), dtype="datetime64[D]"),
                        np.datetime64(hoje_chg, "D"),
                        holidays=feriados_chg
                    )

                    dados_chg["Dias"] = pd.Series(
                        dias_chg, index=dados_chg.index, dtype="int64"
                    )
                else:
                    dados_chg["Dias"] = pd.Series(
                        dtype="int64", index=dados_chg.index
                    )

                # ------------------------------------------
                # MÉTRICA: FAROL
                # ------------------------------------------
                dados_chg["Farol"] = "DENTRO DO PRAZO"
                dados_chg.loc[dados_chg["Dias"] == 2, "Farol"] = "ATENÇÃO"
                dados_chg.loc[dados_chg["Dias"] == 3, "Farol"] = "ALERTA"
                dados_chg.loc[dados_chg["Dias"] > 3, "Farol"] = "ATRASO"

                # ------------------------------------------
                # GRÁFICO + QUANTIDADES
                # ------------------------------------------
                ordem_chg = ["DENTRO DO PRAZO", "ATENÇÃO", "ALERTA", "ATRASO"]

                cores_chg = {
                    "DENTRO DO PRAZO": "#22C55E",
                    "ATENÇÃO": "#FACC15",
                    "ALERTA": "#F97316",
                    "ATRASO": "#EF0000"
                }

                icones_chg = {
                    "DENTRO DO PRAZO": "🟢",
                    "ATENÇÃO": "🟡",
                    "ALERTA": "🟠",
                    "ATRASO": "🔴"
                }

                contagem_chg = (
                    dados_chg["Farol"]
                    .value_counts()
                    .reindex(ordem_chg, fill_value=0)
                )
                total_chg = int(contagem_chg.sum())

                grafico_chg, qtd_chg, _ = st.columns([1.3, 1, 2])

                with grafico_chg:
                    if total_chg:
                        ativos_chg = contagem_chg[contagem_chg > 0]

                        fig_chg = go.Figure(
                            go.Pie(
                                labels=ativos_chg.index.tolist(),
                                values=ativos_chg.values.tolist(),
                                hole=0.6,
                                sort=False,
                                rotation=90,
                                marker=dict(
                                    colors=[cores_chg[n] for n in ativos_chg.index]
                                ),
                                textinfo="percent",
                                textposition="auto",
                                hovertemplate=(
                                    "%{label}<br>Qtd: %{value}<br>"
                                    "%{percent}<extra></extra>"
                                )
                            )
                        )

                        fig_chg.update_layout(
                            title=dict(
                                text="<b>Percentual</b>",
                                x=0.5,
                                y=0.98,
                                xanchor="center",
                                yanchor="top",
                                font=dict(size=14)
                            ),
                            showlegend=False,
                            height=240,
                            margin=dict(t=60, b=10, l=30, r=30),
                            paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(0,0,0,0)"
                        )

                        st.plotly_chart(
                            fig_chg,
                            use_container_width=True,
                            key="grafico_chegada_carga"
                        )
                    else:
                        st.info("Nenhuma chegada de carga pendente encontrada.")

                with qtd_chg:
                    st.markdown("**Qtd**")
                    st.markdown(f"## {total_chg}")

                    for nome_chg, qtd_farol_chg in contagem_chg.items():
                        if qtd_farol_chg:
                            st.markdown(
                                f"{icones_chg[nome_chg]} **{nome_chg}: {qtd_farol_chg}**"
                            )

                # ------------------------------------------
                # TABELA DETALHADA
                # ------------------------------------------
                colunas_chg = [
                    "currentPhase",
                    "referencia_cliente",
                    "referencia_pibernat",
                    "responsavel",
                    "planta_do_importador",
                    "categoria",
                    "nome_do_exportador",
                    "modal",
                    "data_efetiva_embarque",
                    "data_estimada_chegada",
                    "data_efetiva_chegada",
                    "Dias",
                    "Farol",
                    "obsDescricao"
                ]

                existentes_chg = [c for c in colunas_chg if c in dados_chg.columns]

                tabela_chg = dados_chg[existentes_chg].copy().rename(columns={
                    "currentPhase": "Status",
                    "referencia_cliente": "Referência Cliente",
                    "referencia_pibernat": "Referência Pibernat",
                    "responsavel": "Responsável",
                    "planta_do_importador": "Planta",
                    "categoria": "Categoria",
                    "nome_do_exportador": "Exportador",
                    "modal": "Modal",
                    "data_efetiva_embarque": "Data Efetiva Embarque", 
                    "data_estimada_chegada": "Data Estimada Chegada",
                    "data_efetiva_chegada": "Data Efetiva Chegada",
                    "obsDescricao": "Observação"
                })

                for coluna_chg in ["Data Estimada Chegada", "Data Efetiva Chegada"]:
                    if coluna_chg in tabela_chg.columns:
                        tabela_chg[coluna_chg] = (
                            pd.to_datetime(
                                tabela_chg[coluna_chg], errors="coerce", utc=True
                            )
                            .dt.tz_convert("America/Sao_Paulo")
                            .dt.strftime("%d/%m/%Y")
                            .fillna("")
                        )

                st.dataframe(
                    tabela_chg.style.map(estilizar_farol, subset=["Farol"]),
                    use_container_width=True,
                    hide_index=True
                )

            # ==========================================
            # MEDIÇÃO - CONTROLE de Presença de Carga
            # ==========================================
            st.divider()
            st.markdown("### 📐 Medição: Controle de Presença de Carga")
            st.markdown("**⏱️ Instrução Prazo (dias úteis):**")
            st.markdown(
                "🟢 Até 1 dia = **Dentro do Prazo**  |  🟡 2 dias = **Atenção**  |  "
                "🟠 3 dias = **Alerta**  |  🔴 Mais de 3 dias = **Atraso**"
            )

            # Parte de dados_transito, que já tem aplicados os filtros da aba
            # (período de abertura, planta, categoria e responsável).
            dados_chg = dados_transito.copy()

            colunas_obrigatorias_chg = [
                "cancelamento_de_processo", "currentPhase",
                "data_presenca_carga", "data_efetiva_chegada"
            ]
            faltantes_chg = [
                c for c in colunas_obrigatorias_chg if c not in dados_chg.columns
            ]

            if faltantes_chg:
                st.error("Colunas ausentes para esta medição: " + ", ".join(faltantes_chg))

            else:
                # ------------------------------------------
                # REGRAS FIXAS
                # 1. Cancelamento vazio ou "0"
                # 2. Excluir currentPhase = Conclusão
                # 3. data_estimada_chegada preenchida
                # 4. data_efetiva_chegada vazia
                # ------------------------------------------
                cancelamento_chg = (
                    dados_chg["cancelamento_de_processo"]
                    .astype("string")
                    .str.strip()
                )

                status_chg = (
                    dados_chg["currentPhase"]
                    .astype("string")
                    .str.strip()
                    .str.casefold()
                )

                estimada_chg = pd.to_datetime(
                    dados_chg["data_efetiva_chegada"], errors="coerce", utc=True
                ).dt.tz_convert("America/Sao_Paulo").dt.tz_localize(None)

                # IS NULL no BigQuery: o campo não pode ter valor nenhum
                efetiva_chg = dados_chg["data_presenca_carga"]

                mascara_chg = (
                    cancelamento_chg.isin(["", "0"])
                    & status_chg.notna()
                    & status_chg.ne("conclusão")
                    & estimada_chg.notna()
                    & efetiva_chg.isna()
                ).fillna(False)

                dados_chg = dados_chg.loc[mascara_chg].copy()

                # Os LEFT JOINs repetem o mesmo processo em várias linhas.
                # Aqui conta-se 1 linha por processo.
                if "documentId" in dados_chg.columns:
                    dados_chg = dados_chg.drop_duplicates(subset="documentId").copy()

                estimada_chg = estimada_chg.loc[dados_chg.index]

                # ------------------------------------------
                # FILTROS DE REFERÊNCIA
                # ------------------------------------------
                col_cliente_chg, col_pibernat_chg = st.columns(2)

                with col_cliente_chg:
                    filtro_cliente_chg = st.multiselect(
                        "Referência Cliente",
                        sorted(
                            dados_chg["referencia_cliente"]
                            .dropna().astype(str).unique().tolist()
                        ),
                        placeholder="Selecione uma referência",
                        key="filtro_cliente_presença_carga"
                    )

                with col_pibernat_chg:
                    filtro_pibernat_chg = st.multiselect(
                        "Referência Pibernat",
                        sorted(
                            dados_chg["referencia_pibernat"]
                            .dropna().astype(str).unique().tolist()
                        ),
                        placeholder="Selecione uma referência",
                        key="filtro_pibernat_presença_carga"
                    )

                if filtro_cliente_chg:
                    dados_chg = dados_chg.loc[
                        dados_chg["referencia_cliente"].astype(str).isin(filtro_cliente_chg)
                    ].copy()

                if filtro_pibernat_chg:
                    dados_chg = dados_chg.loc[
                        dados_chg["referencia_pibernat"].astype(str).isin(filtro_pibernat_chg)
                    ].copy()

                # ------------------------------------------
                # MÉTRICA: DIAS ÚTEIS (chegada estimada -> hoje)
                # Chegada futura gera valor negativo = Dentro do Prazo
                # ------------------------------------------
                hoje_chg = pd.Timestamp.now(tz="America/Sao_Paulo").date()
                datas_chg = estimada_chg.reindex(dados_chg.index).dt.date

                if not dados_chg.empty:
                    ano_min_chg = min(min(datas_chg).year, hoje_chg.year)
                    ano_max_chg = max(max(datas_chg).year, hoje_chg.year)

                    feriados_chg = np.array(
                        [
                            np.datetime64(d, "D")
                            for d in feriados_nacionais(ano_min_chg, ano_max_chg)
                        ],
                        dtype="datetime64[D]"
                    )

                    dias_chg = np.busday_count(
                        np.array(datas_chg.tolist(), dtype="datetime64[D]"),
                        np.datetime64(hoje_chg, "D"),
                        holidays=feriados_chg
                    )

                    dados_chg["Dias"] = pd.Series(
                        dias_chg, index=dados_chg.index, dtype="int64"
                    )
                else:
                    dados_chg["Dias"] = pd.Series(
                        dtype="int64", index=dados_chg.index
                    )

                # ------------------------------------------
                # MÉTRICA: FAROL
                # ------------------------------------------
                dados_chg["Farol"] = "DENTRO DO PRAZO"
                dados_chg.loc[dados_chg["Dias"] == 2, "Farol"] = "ATENÇÃO"
                dados_chg.loc[dados_chg["Dias"] == 3, "Farol"] = "ALERTA"
                dados_chg.loc[dados_chg["Dias"] > 3, "Farol"] = "ATRASO"

                # ------------------------------------------
                # GRÁFICO + QUANTIDADES
                # ------------------------------------------
                ordem_chg = ["DENTRO DO PRAZO", "ATENÇÃO", "ALERTA", "ATRASO"]

                cores_chg = {
                    "DENTRO DO PRAZO": "#22C55E",
                    "ATENÇÃO": "#FACC15",
                    "ALERTA": "#F97316",
                    "ATRASO": "#EF0000"
                }

                icones_chg = {
                    "DENTRO DO PRAZO": "🟢",
                    "ATENÇÃO": "🟡",
                    "ALERTA": "🟠",
                    "ATRASO": "🔴"
                }

                contagem_chg = (
                    dados_chg["Farol"]
                    .value_counts()
                    .reindex(ordem_chg, fill_value=0)
                )
                total_chg = int(contagem_chg.sum())

                grafico_chg, qtd_chg, _ = st.columns([1.3, 1, 2])

                with grafico_chg:
                    if total_chg:
                        ativos_chg = contagem_chg[contagem_chg > 0]

                        fig_chg = go.Figure(
                            go.Pie(
                                labels=ativos_chg.index.tolist(),
                                values=ativos_chg.values.tolist(),
                                hole=0.6,
                                sort=False,
                                rotation=90,
                                marker=dict(
                                    colors=[cores_chg[n] for n in ativos_chg.index]
                                ),
                                textinfo="percent",
                                textposition="auto",
                                hovertemplate=(
                                    "%{label}<br>Qtd: %{value}<br>"
                                    "%{percent}<extra></extra>"
                                )
                            )
                        )

                        fig_chg.update_layout(
                            title=dict(
                                text="<b>Percentual</b>",
                                x=0.5,
                                y=0.98,
                                xanchor="center",
                                yanchor="top",
                                font=dict(size=14)
                            ),
                            showlegend=False,
                            height=240,
                            margin=dict(t=60, b=10, l=30, r=30),
                            paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(0,0,0,0)"
                        )

                        st.plotly_chart(
                            fig_chg,
                            use_container_width=True,
                            key="grafico_presença_carga"
                        )
                    else:
                        st.info("Nenhuma chegada de carga pendente encontrada.")

                with qtd_chg:
                    st.markdown("**Qtd**")
                    st.markdown(f"## {total_chg}")

                    for nome_chg, qtd_farol_chg in contagem_chg.items():
                        if qtd_farol_chg:
                            st.markdown(
                                f"{icones_chg[nome_chg]} **{nome_chg}: {qtd_farol_chg}**"
                            )

                # ------------------------------------------
                # TABELA DETALHADA
                # ------------------------------------------
                colunas_chg = [
                    "currentPhase",
                    "referencia_cliente",
                    "referencia_pibernat",
                    "responsavel",
                    "planta_do_importador",
                    "categoria",
                    "nome_do_exportador",
                    "modal",
                    "data_efetiva_chegada",
                    "data_presenca_carga",
                    "Dias",
                    "Farol",
                    "obsDescricao"
                ]

                existentes_chg = [c for c in colunas_chg if c in dados_chg.columns]

                tabela_chg = dados_chg[existentes_chg].copy().rename(columns={
                    "currentPhase": "Status",
                    "referencia_cliente": "Referência Cliente",
                    "referencia_pibernat": "Referência Pibernat",
                    "responsavel": "Responsável",
                    "planta_do_importador": "Planta",
                    "categoria": "Categoria",
                    "nome_do_exportador": "Exportador",
                    "modal": "Modal",
                    "data_efetiva_chegada": "Data Efetiva Chegada",
                    "data_presenca_carga" : "Data Presença Carga",
                    "obsDescricao": "Observação"
                })

                for coluna_chg in ["Data Efetiva Chegada", "Data Presença Carga"]:
                    if coluna_chg in tabela_chg.columns:
                        tabela_chg[coluna_chg] = (
                            pd.to_datetime(
                                tabela_chg[coluna_chg], errors="coerce", utc=True
                            )
                            .dt.tz_convert("America/Sao_Paulo")
                            .dt.strftime("%d/%m/%Y")
                            .fillna("")
                        )

                st.dataframe(
                    tabela_chg.style.map(estilizar_farol, subset=["Farol"]),
                    use_container_width=True,
                    hide_index=True
                )


    # ==========================================
    # QUARTA DIVISÃO - NUMERÁRIOS
    # ==========================================

    with aba_numerarios:
            dados_numerarios = df.copy()
                
            col1, col2, col3, col4 = st.columns(4)
                
                        
                      
                        # FILTRO DE PERÍODO
            with col1:
                
                            st.markdown("**Período de abertura**")
                
                            data_inicial = st.date_input(
                                "Data inicial",
                                value=None,
                                format="DD/MM/YYYY",
                                key="data_inicial_numerarios"
                            )
                
                            data_final = st.date_input(
                                "Data final",
                                value=None,
                                format="DD/MM/YYYY",
                                key="data_final_numerarios"
                            )
                
                            # Aplicar o filtro quando as duas datas forem selecionadas
                            if data_inicial is not None and data_final is not None:
                
                                if data_inicial <= data_final:
                
                                    dados_numerarios["data_abertura"] = pd.to_datetime(
                                        dados_numerarios["data_abertura"],
                                        errors="coerce"
                                    )
                
                                    dados_numerarios = dados_numerarios[
                                        dados_numerarios["data_abertura"].dt.date.between(
                                            data_inicial,
                                            data_final
                                        )
                                    ]
                
                                else:
                                    st.warning(
                                        "A data inicial não pode ser maior que a data final."
                                    )
                
                
                
                        # FILTRO DE PLANTA
            with col2:
                
                            st.markdown("**Planta**")
                
                            if "planta_do_importador" in dados_numerarios.columns:
                
                                plantas = sorted(
                                    dados_numerarios["planta_do_importador"].dropna().astype(str).unique()
                                )
                
                                planta = st.multiselect(
                                    "Selecione a planta",
                                    plantas,
                                    key="filtro_planta_numerarios",
                                    label_visibility="collapsed"
                                )
                
                                if planta:
                                    dados_numerarios = dados_numerarios[
                                        dados_numerarios["planta_do_importador"].astype(str).isin(planta)
                                    ]
                
                            else:
                                st.warning("Campo planta não encontrado.")
                
                        # FILTRO DE CATEGORIA
            with col3:
                
                            st.markdown("**Categoria**")
                
                            if "categoria" in dados_numerarios.columns:
                
                                categorias = sorted(
                                    dados_numerarios["categoria"].dropna().astype(str).unique()
                                )
                
                                categoria = st.multiselect(
                                    "Selecione a categoria",
                                    categorias,
                                    key="filtro_categoria_numerarios",
                                    label_visibility="collapsed"
                                )
                
                                if categoria:
                                    dados_numerarios = dados_numerarios[
                                        dados_numerarios["categoria"].astype(str).isin(categoria)
                                    ]
                
                            else:
                                st.warning("Campo categoria não encontrado.")
                
                        # FILTRO DE RESPONSÁVEL
            with col4:
                
                            st.markdown("**Responsável**")
                
                            if "responsavel" in dados_numerarios.columns:
                
                                responsaveis = sorted(
                                    dados_numerarios["responsavel"].dropna().astype(str).unique()
                                )
                
                                responsavel = st.multiselect(
                                    "Selecione o responsável",
                                    responsaveis,
                                    key="filtro_responsavel_numerarios",
                                    label_visibility="collapsed"
                                )
                
                                if responsavel:
                                    dados_numerarios = dados_numerarios[
                                        dados_numerarios["responsavel"].astype(str).isin(responsavel)
                                    ]
                
                            else:
                                st.warning("Campo responsável não encontrado.")
                
            # ==========================================
            # MEDIÇÃO - Controle de Solicitação de Numerário (pré - adm)
            # ==========================================
            st.divider()
            st.markdown("### 📐 Medição: Controle de Solicitação de Numerário (pré - adm)")
            st.markdown("**⏱️ Instrução Prazo (dias úteis):**")
            st.markdown(
                "🟢 Até 1 dia = **Dentro do Prazo**  |  🟡 2 dias = **Atenção**  |  "
                "🟠 3 dias = **Alerta**  |  🔴 Mais de 3 dias = **Atraso**"
            )

            # Parte de dados_transito, que já tem aplicados os filtros da aba
            # (período de abertura, planta, categoria e responsável).
            dados_chg = dados_transito.copy()

            colunas_obrigatorias_chg = [
                "cancelamento_de_processo", "currentPhase",
                "data_email_instrucao_despacho", "data_email_envio_numerario",
                "necessidade_numerario"
            ]
            faltantes_chg = [
                c for c in colunas_obrigatorias_chg if c not in dados_chg.columns
            ]

            if faltantes_chg:
                st.error("Colunas ausentes para esta medição: " + ", ".join(faltantes_chg))

            else:
                # ------------------------------------------
                # REGRAS FIXAS
                # 1. Cancelamento vazio ou "0"
                # 2. Excluir currentPhase = Conclusão
                # 3. data_estimada_chegada preenchida
                # 4. data_efetiva_chegada vazia
                # ------------------------------------------
                cancelamento_chg = (
                    dados_chg["cancelamento_de_processo"]
                    .astype("string")
                    .str.strip()
                )

                status_chg = (
                    dados_chg["currentPhase"]
                    .astype("string")
                    .str.strip()
                    .str.casefold()
                )

                estimada_chg = pd.to_datetime(
                    dados_chg["data_email_instrucao_despacho"], errors="coerce", utc=True
                ).dt.tz_convert("America/Sao_Paulo").dt.tz_localize(None)

                # IS NULL no BigQuery: o campo não pode ter valor nenhum
                efetiva_chg = dados_chg["data_email_envio_numerario"]

                necessidade_numerario = (
                    dados_chg["necessidade_numerario"]
                    .astype("string")
                    .str.strip()
                    .str.casefold()
                )

                mascara_chg = (
                    cancelamento_chg.isin(["", "0"])
                    & necessidade_numerario.eq("sim")
                    & status_chg.notna()
                    & status_chg.ne("conclusão")
                    & estimada_chg.notna()
                    & efetiva_chg.isna()
                ).fillna(False)

                dados_chg = dados_chg.loc[mascara_chg].copy()

                # Os LEFT JOINs repetem o mesmo processo em várias linhas.
                # Aqui conta-se 1 linha por processo.
                if "documentId" in dados_chg.columns:
                    dados_chg = dados_chg.drop_duplicates(subset="documentId").copy()

                estimada_chg = estimada_chg.loc[dados_chg.index]

                # ------------------------------------------
                # FILTROS DE REFERÊNCIA
                # ------------------------------------------
                col_cliente_chg, col_pibernat_chg = st.columns(2)

                with col_cliente_chg:
                    filtro_cliente_chg = st.multiselect(
                        "Referência Cliente",
                        sorted(
                            dados_chg["referencia_cliente"]
                            .dropna().astype(str).unique().tolist()
                        ),
                        placeholder="Selecione uma referência",
                        key="filtro_cliente_solicitação_mumerario"
                    )

                with col_pibernat_chg:
                    filtro_pibernat_chg = st.multiselect(
                        "Referência Pibernat",
                        sorted(
                            dados_chg["referencia_pibernat"]
                            .dropna().astype(str).unique().tolist()
                        ),
                        placeholder="Selecione uma referência",
                        key="filtro_pibernat_solicitação_numerario"
                    )

                if filtro_cliente_chg:
                    dados_chg = dados_chg.loc[
                        dados_chg["referencia_cliente"].astype(str).isin(filtro_cliente_chg)
                    ].copy()

                if filtro_pibernat_chg:
                    dados_chg = dados_chg.loc[
                        dados_chg["referencia_pibernat"].astype(str).isin(filtro_pibernat_chg)
                    ].copy()

                # ------------------------------------------
                # MÉTRICA: DIAS ÚTEIS (chegada estimada -> hoje)
                # Chegada futura gera valor negativo = Dentro do Prazo
                # ------------------------------------------
                hoje_chg = pd.Timestamp.now(tz="America/Sao_Paulo").date()
                datas_chg = estimada_chg.reindex(dados_chg.index).dt.date

                if not dados_chg.empty:
                    ano_min_chg = min(min(datas_chg).year, hoje_chg.year)
                    ano_max_chg = max(max(datas_chg).year, hoje_chg.year)

                    feriados_chg = np.array(
                        [
                            np.datetime64(d, "D")
                            for d in feriados_nacionais(ano_min_chg, ano_max_chg)
                        ],
                        dtype="datetime64[D]"
                    )

                    dias_chg = np.busday_count(
                        np.array(datas_chg.tolist(), dtype="datetime64[D]"),
                        np.datetime64(hoje_chg, "D"),
                        holidays=feriados_chg
                    )

                    dados_chg["Dias"] = pd.Series(
                        dias_chg, index=dados_chg.index, dtype="int64"
                    )
                else:
                    dados_chg["Dias"] = pd.Series(
                        dtype="int64", index=dados_chg.index
                    )

                # ------------------------------------------
                # MÉTRICA: FAROL
                # ------------------------------------------
                dados_chg["Farol"] = "DENTRO DO PRAZO"
                dados_chg.loc[dados_chg["Dias"] == 2, "Farol"] = "ATENÇÃO"
                dados_chg.loc[dados_chg["Dias"] == 3, "Farol"] = "ALERTA"
                dados_chg.loc[dados_chg["Dias"] > 3, "Farol"] = "ATRASO"

                # ------------------------------------------
                # GRÁFICO + QUANTIDADES
                # ------------------------------------------
                ordem_chg = ["DENTRO DO PRAZO", "ATENÇÃO", "ALERTA", "ATRASO"]

                cores_chg = {
                    "DENTRO DO PRAZO": "#22C55E",
                    "ATENÇÃO": "#FACC15",
                    "ALERTA": "#F97316",
                    "ATRASO": "#EF0000"
                }

                icones_chg = {
                    "DENTRO DO PRAZO": "🟢",
                    "ATENÇÃO": "🟡",
                    "ALERTA": "🟠",
                    "ATRASO": "🔴"
                }

                contagem_chg = (
                    dados_chg["Farol"]
                    .value_counts()
                    .reindex(ordem_chg, fill_value=0)
                )
                total_chg = int(contagem_chg.sum())

                grafico_chg, qtd_chg, _ = st.columns([1.3, 1, 2])

                with grafico_chg:
                    if total_chg:
                        ativos_chg = contagem_chg[contagem_chg > 0]

                        fig_chg = go.Figure(
                            go.Pie(
                                labels=ativos_chg.index.tolist(),
                                values=ativos_chg.values.tolist(),
                                hole=0.6,
                                sort=False,
                                rotation=90,
                                marker=dict(
                                    colors=[cores_chg[n] for n in ativos_chg.index]
                                ),
                                textinfo="percent",
                                textposition="auto",
                                hovertemplate=(
                                    "%{label}<br>Qtd: %{value}<br>"
                                    "%{percent}<extra></extra>"
                                )
                            )
                        )

                        fig_chg.update_layout(
                            title=dict(
                                text="<b>Percentual</b>",
                                x=0.5,
                                y=0.98,
                                xanchor="center",
                                yanchor="top",
                                font=dict(size=14)
                            ),
                            showlegend=False,
                            height=240,
                            margin=dict(t=60, b=10, l=30, r=30),
                            paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(0,0,0,0)"
                        )

                        st.plotly_chart(
                            fig_chg,
                            use_container_width=True,
                            key="grafico_solicitação_numerario"
                        )
                    else:
                        st.info("Nenhuma chegada de carga pendente encontrada.")

                with qtd_chg:
                    st.markdown("**Qtd**")
                    st.markdown(f"## {total_chg}")

                    for nome_chg, qtd_farol_chg in contagem_chg.items():
                        if qtd_farol_chg:
                            st.markdown(
                                f"{icones_chg[nome_chg]} **{nome_chg}: {qtd_farol_chg}**"
                            )

                # ------------------------------------------
                # TABELA DETALHADA
                # ------------------------------------------
                colunas_chg = [
                    "currentPhase",
                    "referencia_cliente",
                    "referencia_pibernat",
                    "responsavel",
                    "planta_do_importador",
                    "categoria",
                    "nome_do_exportador",
                    "modal",
                    "data_email_instrucao_despacho",
                    "data_email_envio_numerario",
                    "Dias",
                    "Farol",
                    "obsDescricao"
                ]

                existentes_chg = [c for c in colunas_chg if c in dados_chg.columns]

                tabela_chg = dados_chg[existentes_chg].copy().rename(columns={
                    "currentPhase": "Status",
                    "referencia_cliente": "Referência Cliente",
                    "referencia_pibernat": "Referência Pibernat",
                    "responsavel": "Responsável",
                    "planta_do_importador": "Planta",
                    "categoria": "Categoria",
                    "nome_do_exportador": "Exportador",
                    "modal": "Modal",
                    "data_email_instrucao_despacho": "Data Instrução Despacho", 
                    "data_email_envio_numerario": "Data Envio Númerario",
                    "obsDescricao": "Observação"
                })

                for coluna_chg in ["Data Instrução Despacho", "Data Envio Númerario"]:
                    if coluna_chg in tabela_chg.columns:
                        tabela_chg[coluna_chg] = (
                            pd.to_datetime(
                                tabela_chg[coluna_chg], errors="coerce", utc=True
                            )
                            .dt.tz_convert("America/Sao_Paulo")
                            .dt.strftime("%d/%m/%Y")
                            .fillna("")
                        )

                st.dataframe(
                    tabela_chg.style.map(estilizar_farol, subset=["Farol"]),    
                    use_container_width=True,
                    hide_index=True
                )

            # ==========================================
            # MEDIÇÃO - Controle de Solicitação de Numerário (adm - cliente)
            # ==========================================
            st.divider()
            st.markdown("### 📐 Medição: Controle de Solicitação de Numerário (adm - cliente)")
            st.markdown("**⏱️ Instrução Prazo (dias úteis):**")
            st.markdown(
                "🟢 Até 1 dia = **Dentro do Prazo**  |  🟡 2 dias = **Atenção**  |  "
                "🟠 3 dias = **Alerta**  |  🔴 Mais de 3 dias = **Atraso**"
            )

            # Parte de dados_transito, que já tem aplicados os filtros da aba
            # (período de abertura, planta, categoria e responsável).
            dados_chg = dados_transito.copy()

            colunas_obrigatorias_chg = [
                "data_email_envio_numerario", "DATA_SOLICITACAO"
            ]
            faltantes_chg = [
                c for c in colunas_obrigatorias_chg if c not in dados_chg.columns
            ]

            if faltantes_chg:
                st.error("Colunas ausentes para esta medição: " + ", ".join(faltantes_chg))

            else:
                # ------------------------------------------
                # REGRAS FIXAS
                # 3. data_estimada_chegada preenchida
                # 4. data_efetiva_chegada vazia
                # ------------------------------------------

                estimada_chg = pd.to_datetime(
                    dados_chg["data_email_envio_numerario"], errors="coerce", utc=True
                ).dt.tz_convert("America/Sao_Paulo").dt.tz_localize(None)

                # IS NULL no BigQuery: o campo não pode ter valor nenhum
                efetiva_chg = dados_chg["DATA_SOLICITACAO"]

                mascara_chg = (
                    cancelamento_chg.isin(["", "0"])
                    & status_chg.notna()
                    & estimada_chg.notna()
                    & efetiva_chg.isna()
                ).fillna(False)

                dados_chg = dados_chg.loc[mascara_chg].copy()

                st.write("Pendentes:", len(dados_chg),
         "| sem registro de crédito:", int(dados_chg["REF_PIBERNAT"].isna().sum()))

                # Os LEFT JOINs repetem o mesmo processo em várias linhas.
                # Aqui conta-se 1 linha por processo.
                if "documentId" in dados_chg.columns:
                    dados_chg = dados_chg.drop_duplicates(subset="documentId").copy()

                estimada_chg = estimada_chg.loc[dados_chg.index]

                # ------------------------------------------
                # FILTROS DE REFERÊNCIA
                # ------------------------------------------
                col_cliente_chg, col_pibernat_chg = st.columns(2)

                with col_cliente_chg:
                    filtro_cliente_chg = st.multiselect(
                        "Referência Cliente",
                        sorted(
                            dados_chg["referencia_cliente"]
                            .dropna().astype(str).unique().tolist()
                        ),
                        placeholder="Selecione uma referência",
                        key="filtro_cliente_solicitação_numerario_2"
                    )

                with col_pibernat_chg:
                    filtro_pibernat_chg = st.multiselect(
                        "Referência Pibernat",
                        sorted(
                            dados_chg["referencia_pibernat"]
                            .dropna().astype(str).unique().tolist()
                        ),
                        placeholder="Selecione uma referência",
                        key="filtro_pibernat_solicitação_numerario_2"
                    )

                if filtro_cliente_chg:
                    dados_chg = dados_chg.loc[
                        dados_chg["referencia_cliente"].astype(str).isin(filtro_cliente_chg)
                    ].copy()

                if filtro_pibernat_chg:
                    dados_chg = dados_chg.loc[
                        dados_chg["referencia_pibernat"].astype(str).isin(filtro_pibernat_chg)
                    ].copy()

                # ------------------------------------------
                # MÉTRICA: DIAS ÚTEIS (chegada estimada -> hoje)
                # Chegada futura gera valor negativo = Dentro do Prazo
                # ------------------------------------------
                hoje_chg = pd.Timestamp.now(tz="America/Sao_Paulo").date()
                datas_chg = estimada_chg.reindex(dados_chg.index).dt.date

                if not dados_chg.empty:
                    ano_min_chg = min(min(datas_chg).year, hoje_chg.year)
                    ano_max_chg = max(max(datas_chg).year, hoje_chg.year)

                    feriados_chg = np.array(
                        [
                            np.datetime64(d, "D")
                            for d in feriados_nacionais(ano_min_chg, ano_max_chg)
                        ],
                        dtype="datetime64[D]"
                    )

                    dias_chg = np.busday_count(
                        np.array(datas_chg.tolist(), dtype="datetime64[D]"),
                        np.datetime64(hoje_chg, "D"),
                        holidays=feriados_chg
                    )

                    dados_chg["Dias"] = pd.Series(
                        dias_chg, index=dados_chg.index, dtype="int64"
                    )
                else:
                    dados_chg["Dias"] = pd.Series(
                        dtype="int64", index=dados_chg.index
                    )

                # ------------------------------------------
                # MÉTRICA: FAROL
                # ------------------------------------------
                dados_chg["Farol"] = "DENTRO DO PRAZO"
                dados_chg.loc[dados_chg["Dias"] == 2, "Farol"] = "ATENÇÃO"
                dados_chg.loc[dados_chg["Dias"] == 3, "Farol"] = "ALERTA"
                dados_chg.loc[dados_chg["Dias"] > 3, "Farol"] = "ATRASO"

                # ------------------------------------------
                # GRÁFICO + QUANTIDADES
                # ------------------------------------------
                ordem_chg = ["DENTRO DO PRAZO", "ATENÇÃO", "ALERTA", "ATRASO"]

                cores_chg = {
                    "DENTRO DO PRAZO": "#22C55E",
                    "ATENÇÃO": "#FACC15",
                    "ALERTA": "#F97316",
                    "ATRASO": "#EF0000"
                }

                icones_chg = {
                    "DENTRO DO PRAZO": "🟢",
                    "ATENÇÃO": "🟡",
                    "ALERTA": "🟠",
                    "ATRASO": "🔴"
                }

                contagem_chg = (
                    dados_chg["Farol"]
                    .value_counts()
                    .reindex(ordem_chg, fill_value=0)
                )
                total_chg = int(contagem_chg.sum())

                grafico_chg, qtd_chg, _ = st.columns([1.3, 1, 2])

                with grafico_chg:
                    if total_chg:
                        ativos_chg = contagem_chg[contagem_chg > 0]

                        fig_chg = go.Figure(
                            go.Pie(
                                labels=ativos_chg.index.tolist(),
                                values=ativos_chg.values.tolist(),
                                hole=0.6,
                                sort=False,
                                rotation=90,
                                marker=dict(
                                    colors=[cores_chg[n] for n in ativos_chg.index]
                                ),
                                textinfo="percent",
                                textposition="auto",
                                hovertemplate=(
                                    "%{label}<br>Qtd: %{value}<br>"
                                    "%{percent}<extra></extra>"
                                )
                            )
                        )

                        fig_chg.update_layout(
                            title=dict(
                                text="<b>Percentual</b>",
                                x=0.5,
                                y=0.98,
                                xanchor="center",
                                yanchor="top",
                                font=dict(size=14)
                            ),
                            showlegend=False,
                            height=240,
                            margin=dict(t=60, b=10, l=30, r=30),
                            paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(0,0,0,0)"
                        )

                        st.plotly_chart(
                            fig_chg,
                            use_container_width=True,
                            key="grafico_solicitação_numerario_2"
                        )
                    else:
                        st.info("Nenhuma chegada de carga pendente encontrada.")

                with qtd_chg:
                    st.markdown("**Qtd**")
                    st.markdown(f"## {total_chg}")

                    for nome_chg, qtd_farol_chg in contagem_chg.items():
                        if qtd_farol_chg:
                            st.markdown(
                                f"{icones_chg[nome_chg]} **{nome_chg}: {qtd_farol_chg}**"
                            )

                # ------------------------------------------
                # TABELA DETALHADA
                # ------------------------------------------
                colunas_chg = [
                    "currentPhase",
                    "referencia_cliente",
                    "referencia_pibernat",
                    "responsavel",
                    "planta_do_importador",
                    "categoria",
                    "nome_do_exportador",
                    "modal",
                    "data_email_envio_numerario",
                    "DATA_SOLICITACAO",
                    "Dias",
                    "Farol",
                    "obsDescricao"
                ]

                existentes_chg = [c for c in colunas_chg if c in dados_chg.columns]

                tabela_chg = dados_chg[existentes_chg].copy().rename(columns={
                    "currentPhase": "Status",
                    "referencia_cliente": "Referência Cliente",
                    "referencia_pibernat": "Referência Pibernat",
                    "responsavel": "Responsável",
                    "planta_do_importador": "Planta",
                    "categoria": "Categoria",
                    "nome_do_exportador": "Exportador",
                    "modal": "Modal",
                    "data_email_envio_numerario": "Data Envio Númerario", 
                    "DATA_SOLICITACAO": "Data Solicitação",
                    "obsDescricao": "Observação"
                })

                for coluna_chg in ["Data Envio Númerario", "Data Solicitação"]:
                    if coluna_chg in tabela_chg.columns:
                        tabela_chg[coluna_chg] = (
                            pd.to_datetime(
                                tabela_chg[coluna_chg], errors="coerce", utc=True
                            )
                            .dt.tz_convert("America/Sao_Paulo")
                            .dt.strftime("%d/%m/%Y")
                            .fillna("")
                        )

                st.dataframe(
                    tabela_chg.style.map(estilizar_farol, subset=["Farol"]),
                    use_container_width=True,
                    hide_index=True
                )

            # ==========================================
            # MEDIÇÃO - Controle de Pagamento Númerario
            # ==========================================
            st.divider()
            st.markdown("### 📐 Medição: Controle de Pagamento Númerario")
            st.markdown("**⏱️ Instrução Prazo (dias úteis):**")
            st.markdown(
                "🟢 Até 1 dia = **Dentro do Prazo**  |  🟡 2 dias = **Atenção**  |  "
                "🟠 3 dias = **Alerta**  |  🔴 Mais de 3 dias = **Atraso**"
            )

            # Parte de dados_transito, que já tem aplicados os filtros da aba
            # (período de abertura, planta, categoria e responsável).
            dados_chg = dados_transito.copy()

            colunas_obrigatorias_chg = [
                "cancelamento_de_processo", "currentPhase",
                "data_email_instrucao_despacho", "data_email_envio_numerario"
            ]
            faltantes_chg = [
                c for c in colunas_obrigatorias_chg if c not in dados_chg.columns
            ]

            if faltantes_chg:
                st.error("Colunas ausentes para esta medição: " + ", ".join(faltantes_chg))

            else:
                # ------------------------------------------
                # REGRAS FIXAS
                # 1. Cancelamento vazio ou "0"
                # 2. Excluir currentPhase = Conclusão
                # 3. data_estimada_chegada preenchida
                # 4. data_efetiva_chegada vazia
                # ------------------------------------------
                cancelamento_chg = (
                    dados_chg["cancelamento_de_processo"]
                    .astype("string")
                    .str.strip()
                )

                status_chg = (
                    dados_chg["currentPhase"]
                    .astype("string")
                    .str.strip()
                    .str.casefold()
                )

                estimada_chg = pd.to_datetime(
                    dados_chg["DATA_SOLICITACAO"], errors="coerce", utc=True
                ).dt.tz_convert("America/Sao_Paulo").dt.tz_localize(None)

                # IS NULL no BigQuery: o campo não pode ter valor nenhum
                efetiva_chg = dados_chg["DATA_RECEBIMENTO_NUMERARIO_CLIENTE"]


                mascara_chg = (
                    cancelamento_chg.isin(["", "0"])
                    & status_chg.notna()
                    & status_chg.ne("conclusão")
                    & estimada_chg.notna()
                    & efetiva_chg.isna()
                ).fillna(False)

                dados_chg = dados_chg.loc[mascara_chg].copy()

                # Os LEFT JOINs repetem o mesmo processo em várias linhas.
                # Aqui conta-se 1 linha por processo.
                if "documentId" in dados_chg.columns:
                    dados_chg = dados_chg.drop_duplicates(subset="documentId").copy()

                estimada_chg = estimada_chg.loc[dados_chg.index]

                # ------------------------------------------
                # FILTROS DE REFERÊNCIA
                # ------------------------------------------
                col_cliente_chg, col_pibernat_chg = st.columns(2)

                with col_cliente_chg:
                    filtro_cliente_chg = st.multiselect(
                        "Referência Cliente",
                        sorted(
                            dados_chg["referencia_cliente"]
                            .dropna().astype(str).unique().tolist()
                        ),
                        placeholder="Selecione uma referência",
                        key="filtro_cliente_pagamento_mumerario"
                    )

                with col_pibernat_chg:
                    filtro_pibernat_chg = st.multiselect(
                        "Referência Pibernat",
                        sorted(
                            dados_chg["referencia_pibernat"]
                            .dropna().astype(str).unique().tolist()
                        ),
                        placeholder="Selecione uma referência",
                        key="filtro_pibernat_pagamento_numerario"
                    )

                if filtro_cliente_chg:
                    dados_chg = dados_chg.loc[
                        dados_chg["referencia_cliente"].astype(str).isin(filtro_cliente_chg)
                    ].copy()

                if filtro_pibernat_chg:
                    dados_chg = dados_chg.loc[
                        dados_chg["referencia_pibernat"].astype(str).isin(filtro_pibernat_chg)
                    ].copy()

                # ------------------------------------------
                # MÉTRICA: DIAS ÚTEIS (chegada estimada -> hoje)
                # Chegada futura gera valor negativo = Dentro do Prazo
                # ------------------------------------------
                hoje_chg = pd.Timestamp.now(tz="America/Sao_Paulo").date()
                datas_chg = estimada_chg.reindex(dados_chg.index).dt.date

                if not dados_chg.empty:
                    ano_min_chg = min(min(datas_chg).year, hoje_chg.year)
                    ano_max_chg = max(max(datas_chg).year, hoje_chg.year)

                    feriados_chg = np.array(
                        [
                            np.datetime64(d, "D")
                            for d in feriados_nacionais(ano_min_chg, ano_max_chg)
                        ],
                        dtype="datetime64[D]"
                    )

                    dias_chg = np.busday_count(
                        np.array(datas_chg.tolist(), dtype="datetime64[D]"),
                        np.datetime64(hoje_chg, "D"),
                        holidays=feriados_chg
                    )

                    dados_chg["Dias"] = pd.Series(
                        dias_chg, index=dados_chg.index, dtype="int64"
                    )
                else:
                    dados_chg["Dias"] = pd.Series(
                        dtype="int64", index=dados_chg.index
                    )

                # ------------------------------------------
                # MÉTRICA: FAROL
                # ------------------------------------------
                dados_chg["Farol"] = "DENTRO DO PRAZO"
                dados_chg.loc[dados_chg["Dias"] == 2, "Farol"] = "ATENÇÃO"
                dados_chg.loc[dados_chg["Dias"] == 3, "Farol"] = "ALERTA"
                dados_chg.loc[dados_chg["Dias"] > 3, "Farol"] = "ATRASO"

                # ------------------------------------------
                # GRÁFICO + QUANTIDADES
                # ------------------------------------------
                ordem_chg = ["DENTRO DO PRAZO", "ATENÇÃO", "ALERTA", "ATRASO"]

                cores_chg = {
                    "DENTRO DO PRAZO": "#22C55E",
                    "ATENÇÃO": "#FACC15",
                    "ALERTA": "#F97316",
                    "ATRASO": "#EF0000"
                }

                icones_chg = {
                    "DENTRO DO PRAZO": "🟢",
                    "ATENÇÃO": "🟡",
                    "ALERTA": "🟠",
                    "ATRASO": "🔴"
                }

                contagem_chg = (
                    dados_chg["Farol"]
                    .value_counts()
                    .reindex(ordem_chg, fill_value=0)
                )
                total_chg = int(contagem_chg.sum())

                grafico_chg, qtd_chg, _ = st.columns([1.3, 1, 2])

                with grafico_chg:
                    if total_chg:
                        ativos_chg = contagem_chg[contagem_chg > 0]

                        fig_chg = go.Figure(
                            go.Pie(
                                labels=ativos_chg.index.tolist(),
                                values=ativos_chg.values.tolist(),
                                hole=0.6,
                                sort=False,
                                rotation=90,
                                marker=dict(
                                    colors=[cores_chg[n] for n in ativos_chg.index]
                                ),
                                textinfo="percent",
                                textposition="auto",
                                hovertemplate=(
                                    "%{label}<br>Qtd: %{value}<br>"
                                    "%{percent}<extra></extra>"
                                )
                            )
                        )

                        fig_chg.update_layout(
                            title=dict(
                                text="<b>Percentual</b>",
                                x=0.5,
                                y=0.98,
                                xanchor="center",
                                yanchor="top",
                                font=dict(size=14)
                            ),
                            showlegend=False,
                            height=240,
                            margin=dict(t=60, b=10, l=30, r=30),
                            paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(0,0,0,0)"
                        )

                        st.plotly_chart(
                            fig_chg,
                            use_container_width=True,
                            key="grafico_pagamento_numerario"
                        )
                    else:
                        st.info("Nenhuma chegada de carga pendente encontrada.")

                with qtd_chg:
                    st.markdown("**Qtd**")
                    st.markdown(f"## {total_chg}")

                    for nome_chg, qtd_farol_chg in contagem_chg.items():
                        if qtd_farol_chg:
                            st.markdown(
                                f"{icones_chg[nome_chg]} **{nome_chg}: {qtd_farol_chg}**"
                            )

                # ------------------------------------------
                # TABELA DETALHADA
                # ------------------------------------------
                colunas_chg = [
                    "currentPhase",
                    "referencia_cliente",
                    "referencia_pibernat",
                    "responsavel",
                    "planta_do_importador",
                    "categoria",
                    "nome_do_exportador",
                    "modal",
                    "DATA_SOLICITACAO",
                    "DATA_RECEBIMENTO_NUMERARIO_CLIENTE",
                    "Dias",
                    "Farol",
                    "obsDescricao"
                ]

                existentes_chg = [c for c in colunas_chg if c in dados_chg.columns]

                tabela_chg = dados_chg[existentes_chg].copy().rename(columns={
                    "currentPhase": "Status",
                    "referencia_cliente": "Referência Cliente",
                    "referencia_pibernat": "Referência Pibernat",
                    "responsavel": "Responsável",
                    "planta_do_importador": "Planta",
                    "categoria": "Categoria",
                    "nome_do_exportador": "Exportador",
                    "modal": "Modal",
                    "DATA_SOLICITACAO": "Data Solicitação", 
                    "DATA_RECEBIMENTO_NUMERARIO_CLIENTE": "Data Recebimento de Númerario",
                    "obsDescricao": "Observação"
                })

                for coluna_chg in ["Data Solicitação", "Data Recebimento de Númerario"]:
                    if coluna_chg in tabela_chg.columns:
                        tabela_chg[coluna_chg] = (
                            pd.to_datetime(
                                tabela_chg[coluna_chg], errors="coerce", utc=True
                            )
                            .dt.tz_convert("America/Sao_Paulo")
                            .dt.strftime("%d/%m/%Y")
                            .fillna("")
                        )

                st.dataframe(
                    tabela_chg.style.map(estilizar_farol, subset=["Farol"]),
                    use_container_width=True,
                    hide_index=True
                )


    # ==========================================
    # QUINTA DIVISÃO - CONTROLE DA DESOVA
    # ==========================================

    with aba_desova:
            dados_desova = df.copy()
                        
            col1, col2, col3, col4 = st.columns(4)
                        
                                
                              
                                # FILTRO DE PERÍODO
            with col1:
                        
                                    st.markdown("**Período de abertura**")
                        
                                    data_inicial = st.date_input(
                                        "Data inicial",
                                        value=None,
                                        format="DD/MM/YYYY",
                                        key="data_inicial_desova"
                                    )
                        
                                    data_final = st.date_input(
                                        "Data final",
                                        value=None,
                                        format="DD/MM/YYYY",
                                        key="data_final_desova"
                                    )
                        
                                    # Aplicar o filtro quando as duas datas forem selecionadas
                                    if data_inicial is not None and data_final is not None:
                        
                                        if data_inicial <= data_final:
                        
                                            dados_desova["data_abertura"] = pd.to_datetime(
                                                dados_desova["data_abertura"],
                                                errors="coerce"
                                            )
                        
                                            dados_desova = dados_desova[
                                                dados_desova["data_abertura"].dt.date.between(
                                                    data_inicial,
                                                    data_final
                                                )
                                            ]
                        
                                        else:
                                            st.warning(
                                                "A data inicial não pode ser maior que a data final."
                                            )
                        
                        
                        
                                # FILTRO DE PLANTA
            with col2:
                        
                                    st.markdown("**Planta**")
                        
                                    if "planta_do_importador" in dados_desova.columns:
                        
                                        plantas = sorted(
                                            dados_desova["planta_do_importador"].dropna().astype(str).unique()
                                        )
                        
                                        planta = st.multiselect(
                                            "Selecione a planta",
                                            plantas,
                                            key="filtro_planta_desova",
                                            label_visibility="collapsed"
                                        )
                        
                                        if planta:
                                            dados_desova = dados_desova[
                                                dados_desova["planta_do_importador"].astype(str).isin(planta)
                                            ]
                        
                                    else:
                                        st.warning("Campo planta não encontrado.")
                        
                                # FILTRO DE CATEGORIA
            with col3:
                        
                                    st.markdown("**Categoria**")
                        
                                    if "categoria" in dados_desova.columns:
                        
                                        categorias = sorted(
                                            dados_desova["categoria"].dropna().astype(str).unique()
                                        )
                        
                                        categoria = st.multiselect(
                                            "Selecione a categoria",
                                            categorias,
                                            key="filtro_categoria_desova",
                                            label_visibility="collapsed"
                                        )
                        
                                        if categoria:
                                            dados_desova = dados_desova[
                                                dados_desova["categoria"].astype(str).isin(categoria)
                                            ]
                        
                                    else:
                                        st.warning("Campo categoria não encontrado.")
                        
                                # FILTRO DE RESPONSÁVEL
            with col4:
                        
                                    st.markdown("**Responsável**")
                        
                                    if "responsavel" in dados_desova.columns:
                        
                                        responsaveis = sorted(
                                            dados_desova["responsavel"].dropna().astype(str).unique()
                                        )
                        
                                        responsavel = st.multiselect(
                                            "Selecione o responsável",
                                            responsaveis,
                                            key="filtro_responsavel_desova",
                                            label_visibility="collapsed"
                                        )
                        
                                        if responsavel:
                                            dados_desova = dados_desova[
                                                dados_desova["responsavel"].astype(str).isin(responsavel)
                                            ]
                        
                                    else:
                                        st.warning("Campo responsável não encontrado.")
                        

            # ==========================================
            # MEDIÇÃO - Controle de Solicitação da Desova Depois da DI
            # ==========================================
            st.divider()
            st.markdown("### 📐 Medição: Controle da Desova Antes da DI Solicitação")
            st.markdown("**⏱️ Instrução Prazo (dias úteis):**")
            st.markdown(
                "🟢 Até 1 dia = **Dentro do Prazo**  |  🟡 2 dias = **Atenção**  |  "
                "🟠 3 dias = **Alerta**  |  🔴 Mais de 3 dias = **Atraso**"
            )

            # Parte de dados_transito, que já tem aplicados os filtros da aba
            # (período de abertura, planta, categoria e responsável).
            dados_chg = dados_desova.copy()

            colunas_obrigatorias_chg = [
                "cancelamento_de_processo", "currentPhase", "mercadoria_tem_ddc",
                "data_presenca_carga", "REALIZACAO_IM0155_SOLICITACAO_DESOVA_CONTAINER"
            ]
            faltantes_chg = [
                c for c in colunas_obrigatorias_chg if c not in dados_chg.columns
            ]

            if faltantes_chg:
                st.error("Colunas ausentes para esta medição: " + ", ".join(faltantes_chg))

            else:
                # ------------------------------------------
                # REGRAS FIXAS
                # 1. Cancelamento vazio ou "0"
                # 2. Excluir currentPhase = Conclusão
                # 3. data_estimada_chegada preenchida
                # 4. data_efetiva_chegada vazia
                # ------------------------------------------
                cancelamento_chg = (
                    dados_chg["cancelamento_de_processo"]
                    .astype("string")
                    .str.strip()
                )

                status_chg = (
                    dados_chg["currentPhase"]
                    .astype("string")
                    .str.strip()
                    .str.casefold()
                )

                estimada_chg = pd.to_datetime(
                    dados_chg["data_presenca_carga"], errors="coerce", utc=True
                ).dt.tz_convert("America/Sao_Paulo").dt.tz_localize(None)

                # IS NULL no BigQuery: o campo não pode ter valor nenhum
                efetiva_chg = dados_chg["REALIZACAO_IM0155_SOLICITACAO_DESOVA_CONTAINER"]

                desova_chg = (
                    dados_chg["mercadoria_tem_ddc"]
                    .astype("string")
                    .str.strip()
                    .str.casefold()
                )

                mascara_chg = (
                    (cancelamento_chg.isna() | cancelamento_chg.isin(["", "0"]))
                    & status_chg.notna()
                    & status_chg.ne("conclusão")
                    & desova_chg.eq("dda antes da di")
                    & estimada_chg.notna()
                    & efetiva_chg.isna()
                ).fillna(False)

                dados_chg = dados_chg.loc[mascara_chg].copy()

                # Os LEFT JOINs repetem o mesmo processo em várias linhas.
                # Aqui conta-se 1 linha por processo.
                if "documentId" in dados_chg.columns:
                    dados_chg = dados_chg.drop_duplicates(subset="documentId").copy()

                estimada_chg = estimada_chg.loc[dados_chg.index]

                # ------------------------------------------
                # FILTROS DE REFERÊNCIA
                # ------------------------------------------
                col_cliente_chg, col_pibernat_chg = st.columns(2)

                with col_cliente_chg:
                    filtro_cliente_chg = st.multiselect(
                        "Referência Cliente",
                        sorted(
                            dados_chg["referencia_cliente"]
                            .dropna().astype(str).unique().tolist()
                        ),
                        placeholder="Selecione uma referência",
                        key="filtro_cliente_Controle_Solicitação_Desova_Depois_DI"
                    )

                with col_pibernat_chg:
                    filtro_pibernat_chg = st.multiselect(
                        "Referência Pibernat",
                        sorted(
                            dados_chg["referencia_pibernat"]
                            .dropna().astype(str).unique().tolist()
                        ),
                        placeholder="Selecione uma referência",
                        key="filtro_pibernat__Controle_Solicitação_Desova_Depois_DI"
                    )

                if filtro_cliente_chg:
                    dados_chg = dados_chg.loc[
                        dados_chg["referencia_cliente"].astype(str).isin(filtro_cliente_chg)
                    ].copy()

                if filtro_pibernat_chg:
                    dados_chg = dados_chg.loc[
                        dados_chg["referencia_pibernat"].astype(str).isin(filtro_pibernat_chg)
                    ].copy()

                # ------------------------------------------
                # MÉTRICA: DIAS ÚTEIS (chegada estimada -> hoje)
                # Chegada futura gera valor negativo = Dentro do Prazo
                # ------------------------------------------
                hoje_chg = pd.Timestamp.now(tz="America/Sao_Paulo").date()
                datas_chg = estimada_chg.reindex(dados_chg.index).dt.date

                if not dados_chg.empty:
                    ano_min_chg = min(min(datas_chg).year, hoje_chg.year)
                    ano_max_chg = max(max(datas_chg).year, hoje_chg.year)

                    feriados_chg = np.array(
                        [
                            np.datetime64(d, "D")
                            for d in feriados_nacionais(ano_min_chg, ano_max_chg)
                        ],
                        dtype="datetime64[D]"
                    )

                    dias_chg = np.busday_count(
                        np.array(datas_chg.tolist(), dtype="datetime64[D]"),
                        np.datetime64(hoje_chg, "D"),
                        holidays=feriados_chg
                    )

                    dados_chg["Dias"] = pd.Series(
                        dias_chg, index=dados_chg.index, dtype="int64"
                    )
                else:
                    dados_chg["Dias"] = pd.Series(
                        dtype="int64", index=dados_chg.index
                    )

                # ------------------------------------------
                # MÉTRICA: FAROL
                # ------------------------------------------
                dados_chg["Farol"] = "DENTRO DO PRAZO"
                dados_chg.loc[dados_chg["Dias"] == 2, "Farol"] = "ATENÇÃO"
                dados_chg.loc[dados_chg["Dias"] == 3, "Farol"] = "ALERTA"
                dados_chg.loc[dados_chg["Dias"] > 3, "Farol"] = "ATRASO"

                # ------------------------------------------
                # GRÁFICO + QUANTIDADES
                # ------------------------------------------
                ordem_chg = ["DENTRO DO PRAZO", "ATENÇÃO", "ALERTA", "ATRASO"]

                cores_chg = {
                    "DENTRO DO PRAZO": "#22C55E",
                    "ATENÇÃO": "#FACC15",
                    "ALERTA": "#F97316",
                    "ATRASO": "#EF0000"
                }

                icones_chg = {
                    "DENTRO DO PRAZO": "🟢",
                    "ATENÇÃO": "🟡",
                    "ALERTA": "🟠",
                    "ATRASO": "🔴"
                }

                contagem_chg = (
                    dados_chg["Farol"]
                    .value_counts()
                    .reindex(ordem_chg, fill_value=0)
                )
                total_chg = int(contagem_chg.sum())

                grafico_chg, qtd_chg, _ = st.columns([1.3, 1, 2])

                with grafico_chg:
                    if total_chg:
                        ativos_chg = contagem_chg[contagem_chg > 0]

                        fig_chg = go.Figure(
                            go.Pie(
                                labels=ativos_chg.index.tolist(),
                                values=ativos_chg.values.tolist(),
                                hole=0.6,
                                sort=False,
                                rotation=90,
                                marker=dict(
                                    colors=[cores_chg[n] for n in ativos_chg.index]
                                ),
                                textinfo="percent",
                                textposition="auto",
                                hovertemplate=(
                                    "%{label}<br>Qtd: %{value}<br>"
                                    "%{percent}<extra></extra>"
                                )
                            )
                        )

                        fig_chg.update_layout(
                            title=dict(
                                text="<b>Percentual</b>",
                                x=0.5,
                                y=0.98,
                                xanchor="center",
                                yanchor="top",
                                font=dict(size=14)
                            ),
                            showlegend=False,
                            height=240,
                            margin=dict(t=60, b=10, l=30, r=30),
                            paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(0,0,0,0)"
                        )

                        st.plotly_chart(
                            fig_chg,
                            use_container_width=True,
                            key="grafico__Controle_Solicitação_Desova_Depois_DI"
                        )
                    else:
                        st.info("Nenhuma chegada de carga pendente encontrada.")

                with qtd_chg:
                    st.markdown("**Qtd**")
                    st.markdown(f"## {total_chg}")

                    for nome_chg, qtd_farol_chg in contagem_chg.items():
                        if qtd_farol_chg:
                            st.markdown(
                                f"{icones_chg[nome_chg]} **{nome_chg}: {qtd_farol_chg}**"
                            )

                # ------------------------------------------
                # TABELA DETALHADA
                # ------------------------------------------
                colunas_chg = [
                    "mercadoria_tem_ddc",
                    "currentPhase",
                    "referencia_cliente",
                    "referencia_pibernat",
                    "responsavel",
                    "planta_do_importador",
                    "categoria",
                    "nome_do_exportador",
                    "modal",
                    "data_efetiva_chegada",
                    "data_presenca_carga",
                    "REALIZACAO_IM0155_SOLICITACAO_DESOVA_CONTAINER",
                    "Dias",
                    "Farol",
                    "obsDescricao"
                ]

                existentes_chg = [c for c in colunas_chg if c in dados_chg.columns]

                tabela_chg = dados_chg[existentes_chg].copy().rename(columns={
                    "mercadoria_tem_ddc" : "Desova",
                    "currentPhase": "Status",
                    "referencia_cliente": "Referência Cliente",
                    "referencia_pibernat": "Referência Pibernat",
                    "responsavel": "Responsável",
                    "planta_do_importador": "Planta",
                    "categoria": "Categoria",
                    "nome_do_exportador": "Exportador",
                    "modal": "Modal",
                    "data_efetiva_chegada" : "Data Efetiva Chegada",
                    "data_presenca_carga": "Data Presença Carga", 
                    "REALIZACAO_IM0155_SOLICITACAO_DESOVA_CONTAINER": "Data Solicitação Desova Container",
                    "obsDescricao": "Observação"
                })

                for coluna_chg in [
                        "Data Efetiva Chegada",
                        "Data Presença Carga",
                        "Data Solicitação Desova Container"
                    ]:
                    if coluna_chg in tabela_chg.columns:
                        tabela_chg[coluna_chg] = (
                            pd.to_datetime(
                                tabela_chg[coluna_chg], errors="coerce", utc=True
                            )
                            .dt.tz_convert("America/Sao_Paulo")
                            .dt.strftime("%d/%m/%Y")
                            .fillna("")
                        )

                st.dataframe(
                    tabela_chg.style.map(estilizar_farol, subset=["Farol"]),
                    use_container_width=True,
                    hide_index=True
                )
        

                # =========================================================
                # MEDIÇÃO - Controle de Solicitação da Desova Depois da DI
                # ==========================================================
                st.divider()
                st.markdown("### 📐 Medição: Controle de Solicitação da Desova Depois da DI")
                st.markdown("**⏱️ Instrução Prazo (dias úteis):**")
                st.markdown(
                    "🟢 Até 1 dia = **Dentro do Prazo**  |  🟡 2 dias = **Atenção**  |  "
                    "🟠 3 dias = **Alerta**  |  🔴 Mais de 3 dias = **Atraso**"
                )

                # Parte de dados_transito, que já tem aplicados os filtros da aba
                # (período de abertura, planta, categoria e responsável).
                dados_chg = dados_desova.copy()

                colunas_obrigatorias_chg = [
                    "cancelamento_de_processo", "currentPhase", "mercadoria_tem_ddc",
                    "data_registro_di_duimp", "REALIZACAO_IM0155_SOLICITACAO_DESOVA_CONTAINER"
                ]
                faltantes_chg = [
                    c for c in colunas_obrigatorias_chg if c not in dados_chg.columns
                ]

                if faltantes_chg:
                    st.error("Colunas ausentes para esta medição: " + ", ".join(faltantes_chg))

                else:
                    # ------------------------------------------
                    # REGRAS FIXAS
                    # 1. Cancelamento vazio ou "0"
                    # 2. Excluir currentPhase = Conclusão
                    # 3. data_estimada_chegada preenchida
                    # 4. data_efetiva_chegada vazia
                    # ------------------------------------------
                    cancelamento_chg = (
                        dados_chg["cancelamento_de_processo"]
                        .astype("string")
                        .str.strip()
                    )

                    status_chg = (
                        dados_chg["currentPhase"]
                        .astype("string")
                        .str.strip()
                        .str.casefold()
                    )

                    estimada_chg = pd.to_datetime(
                        dados_chg["data_registro_di_duimp"], errors="coerce", utc=True
                    ).dt.tz_convert("America/Sao_Paulo").dt.tz_localize(None)

                    # IS NULL no BigQuery: o campo não pode ter valor nenhum
                    efetiva_chg = dados_chg["REALIZACAO_IM0155_SOLICITACAO_DESOVA_CONTAINER"]

                    desova_chg = (
                        dados_chg["mercadoria_tem_ddc"]
                        .astype("string")
                        .str.strip()
                        .str.casefold()
                    )

                    mascara_chg = (
                        (cancelamento_chg.isna() | cancelamento_chg.isin(["", "0"]))
                        & status_chg.notna()
                        & status_chg.ne("conclusão")
                        & desova_chg.eq("dda depois da di")
                        & estimada_chg.notna()
                        & efetiva_chg.isna()
                    ).fillna(False)

                    dados_chg = dados_chg.loc[mascara_chg].copy()

                    # Os LEFT JOINs repetem o mesmo processo em várias linhas.
                    # Aqui conta-se 1 linha por processo.
                    if "documentId" in dados_chg.columns:
                        dados_chg = dados_chg.drop_duplicates(subset="documentId").copy()

                    estimada_chg = estimada_chg.loc[dados_chg.index]

                    # ------------------------------------------
                    # FILTROS DE REFERÊNCIA
                    # ------------------------------------------
                    col_cliente_chg, col_pibernat_chg = st.columns(2)

                    with col_cliente_chg:
                        filtro_cliente_chg = st.multiselect(
                            "Referência Cliente",
                            sorted(
                                dados_chg["referencia_cliente"]
                                .dropna().astype(str).unique().tolist()
                            ),
                            placeholder="Selecione uma referência",
                            key="filtro_cliente_Controle_Desova_Antes_Di_Solicitação"
                        )

                    with col_pibernat_chg:
                        filtro_pibernat_chg = st.multiselect(
                            "Referência Pibernat",
                            sorted(
                                dados_chg["referencia_pibernat"]
                                .dropna().astype(str).unique().tolist()
                            ),
                            placeholder="Selecione uma referência",
                            key="filtro_pibernat_Controle_Desova_Antes_Di_Solicitação"
                        )

                    if filtro_cliente_chg:
                        dados_chg = dados_chg.loc[
                            dados_chg["referencia_cliente"].astype(str).isin(filtro_cliente_chg)
                        ].copy()

                    if filtro_pibernat_chg:
                        dados_chg = dados_chg.loc[
                            dados_chg["referencia_pibernat"].astype(str).isin(filtro_pibernat_chg)
                        ].copy()

                    # ------------------------------------------
                    # MÉTRICA: DIAS ÚTEIS (chegada estimada -> hoje)
                    # Chegada futura gera valor negativo = Dentro do Prazo
                    # ------------------------------------------
                    hoje_chg = pd.Timestamp.now(tz="America/Sao_Paulo").date()
                    datas_chg = estimada_chg.reindex(dados_chg.index).dt.date

                    if not dados_chg.empty:
                        ano_min_chg = min(min(datas_chg).year, hoje_chg.year)
                        ano_max_chg = max(max(datas_chg).year, hoje_chg.year)

                        feriados_chg = np.array(
                            [
                                np.datetime64(d, "D")
                                for d in feriados_nacionais(ano_min_chg, ano_max_chg)
                            ],
                            dtype="datetime64[D]"
                        )

                        dias_chg = np.busday_count(
                            np.array(datas_chg.tolist(), dtype="datetime64[D]"),
                            np.datetime64(hoje_chg, "D"),
                            holidays=feriados_chg
                        )

                        dados_chg["Dias"] = pd.Series(
                            dias_chg, index=dados_chg.index, dtype="int64"
                        )
                    else:
                        dados_chg["Dias"] = pd.Series(
                            dtype="int64", index=dados_chg.index
                        )

                    # ------------------------------------------
                    # MÉTRICA: FAROL
                    # ------------------------------------------
                    dados_chg["Farol"] = "DENTRO DO PRAZO"
                    dados_chg.loc[dados_chg["Dias"] == 2, "Farol"] = "ATENÇÃO"
                    dados_chg.loc[dados_chg["Dias"] == 3, "Farol"] = "ALERTA"
                    dados_chg.loc[dados_chg["Dias"] > 3, "Farol"] = "ATRASO"

                    # ------------------------------------------
                    # GRÁFICO + QUANTIDADES
                    # ------------------------------------------
                    ordem_chg = ["DENTRO DO PRAZO", "ATENÇÃO", "ALERTA", "ATRASO"]

                    cores_chg = {
                        "DENTRO DO PRAZO": "#22C55E",
                        "ATENÇÃO": "#FACC15",
                        "ALERTA": "#F97316",
                        "ATRASO": "#EF0000"
                    }

                    icones_chg = {
                        "DENTRO DO PRAZO": "🟢",
                        "ATENÇÃO": "🟡",
                        "ALERTA": "🟠",
                        "ATRASO": "🔴"
                    }

                    contagem_chg = (
                        dados_chg["Farol"]
                        .value_counts()
                        .reindex(ordem_chg, fill_value=0)
                    )
                    total_chg = int(contagem_chg.sum())

                    grafico_chg, qtd_chg, _ = st.columns([1.3, 1, 2])

                    with grafico_chg:
                        if total_chg:
                            ativos_chg = contagem_chg[contagem_chg > 0]

                            fig_chg = go.Figure(
                                go.Pie(
                                    labels=ativos_chg.index.tolist(),
                                    values=ativos_chg.values.tolist(),
                                    hole=0.6,
                                    sort=False,
                                    rotation=90,
                                    marker=dict(
                                        colors=[cores_chg[n] for n in ativos_chg.index]
                                    ),
                                    textinfo="percent",
                                    textposition="auto",
                                    hovertemplate=(
                                        "%{label}<br>Qtd: %{value}<br>"
                                        "%{percent}<extra></extra>"
                                    )
                                )
                            )

                            fig_chg.update_layout(
                                title=dict(
                                    text="<b>Percentual</b>",
                                    x=0.5,
                                    y=0.98,
                                    xanchor="center",
                                    yanchor="top",
                                    font=dict(size=14)
                                ),
                                showlegend=False,
                                height=240,
                                margin=dict(t=60, b=10, l=30, r=30),
                                paper_bgcolor="rgba(0,0,0,0)",
                                plot_bgcolor="rgba(0,0,0,0)"
                            )

                            st.plotly_chart(
                                fig_chg,
                                use_container_width=True,
                                key="grafico_Controle_Desova_Antes_Di_Solicitação"
                            )
                        else:
                            st.info("Nenhuma chegada de carga pendente encontrada.")

                    with qtd_chg:
                        st.markdown("**Qtd**")
                        st.markdown(f"## {total_chg}")

                        for nome_chg, qtd_farol_chg in contagem_chg.items():
                            if qtd_farol_chg:
                                st.markdown(
                                    f"{icones_chg[nome_chg]} **{nome_chg}: {qtd_farol_chg}**"
                                )

                    # ------------------------------------------
                    # TABELA DETALHADA
                    # ------------------------------------------
                    colunas_chg = [
                        "mercadoria_tem_ddc",
                        "currentPhase",
                        "referencia_cliente",
                        "referencia_pibernat",
                        "responsavel",
                        "planta_do_importador",
                        "categoria",
                        "nome_do_exportador",
                        "modal",
                        "data_efetiva_chegada",
                        "data_registro_di_duimp",
                        "REALIZACAO_IM0155_SOLICITACAO_DESOVA_CONTAINER",
                        "Dias",
                        "Farol",
                        "obsDescricao"
                    ]

                    existentes_chg = [c for c in colunas_chg if c in dados_chg.columns]

                    tabela_chg = dados_chg[existentes_chg].copy().rename(columns={
                        "mercadoria_tem_ddc" : "Desova",
                        "currentPhase": "Status",
                        "referencia_cliente": "Referência Cliente",
                        "referencia_pibernat": "Referência Pibernat",
                        "responsavel": "Responsável",
                        "planta_do_importador": "Planta",
                        "categoria": "Categoria",
                        "nome_do_exportador": "Exportador",
                        "modal": "Modal",
                        "data_registro_di_duimp" : "Data Registro Duimp",
                        "data_presenca_carga": "Data Presença Carga", 
                        "REALIZACAO_IM0155_SOLICITACAO_DESOVA_CONTAINER": "Data Solicitação Desova Container",
                        "obsDescricao": "Observação"
                    })

                    for coluna_chg in [
                            "Data Efetiva Chegada",
                            "Data Presença Carga",
                            "Data Solicitação Desova Container"
                        ]:
                        if coluna_chg in tabela_chg.columns:
                            tabela_chg[coluna_chg] = (
                                pd.to_datetime(
                                    tabela_chg[coluna_chg], errors="coerce", utc=True
                                )
                                .dt.tz_convert("America/Sao_Paulo")
                                .dt.strftime("%d/%m/%Y")
                                .fillna("")
                            )

                    st.dataframe(
                        tabela_chg.style.map(estilizar_farol, subset=["Farol"]),
                        use_container_width=True,
                        hide_index=True
                    )

                # =========================================================
                # MEDIÇÃO - Controle de Realização da Desova
                # ==========================================================
                st.divider()
                st.markdown("### 📐 Medição: Controle de Realização da Desova")
                st.markdown("**⏱️ Instrução Prazo (dias úteis):**")
                st.markdown(
                    "🟢 Até 1 dia = **Dentro do Prazo**  |  🟡 2 dias = **Atenção**  |  "
                    "🟠 3 dias = **Alerta**  |  🔴 Mais de 3 dias = **Atraso**"
                )

                # Parte de dados_transito, que já tem aplicados os filtros da aba
                # (período de abertura, planta, categoria e responsável).
                dados_chg = dados_desova.copy()

                colunas_obrigatorias_chg = [
                    "cancelamento_de_processo", "currentPhase", "mercadoria_tem_ddc",
                    "REALIZACAO_IM0201_DESOVA_EADI", "REALIZACAO_IM0155_SOLICITACAO_DESOVA_CONTAINER"
                ]
                faltantes_chg = [
                    c for c in colunas_obrigatorias_chg if c not in dados_chg.columns
                ]

                if faltantes_chg:
                    st.error("Colunas ausentes para esta medição: " + ", ".join(faltantes_chg))

                else:
                    # ------------------------------------------
                    # REGRAS FIXAS
                    # 1. Cancelamento vazio ou "0"
                    # 2. Excluir currentPhase = Conclusão
                    # 3. data_estimada_chegada preenchida
                    # 4. data_efetiva_chegada vazia
                    # ------------------------------------------
                    cancelamento_chg = (
                        dados_chg["cancelamento_de_processo"]
                        .astype("string")
                        .str.strip()
                    )

                    status_chg = (
                        dados_chg["currentPhase"]
                        .astype("string")
                        .str.strip()
                        .str.casefold()
                    )

                    estimada_chg = pd.to_datetime(
                        dados_chg["REALIZACAO_IM0155_SOLICITACAO_DESOVA_CONTAINER"], errors="coerce", utc=True
                    ).dt.tz_convert("America/Sao_Paulo").dt.tz_localize(None)

                    # IS NULL no BigQuery: o campo não pode ter valor nenhum
                    efetiva_chg = dados_chg["REALIZACAO_IM0201_DESOVA_EADI"]

                    desova_chg = (
                        dados_chg["mercadoria_tem_ddc"]
                        .astype("string")
                        .str.strip()
                        .str.casefold()
                    )

                    mascara_chg = (
                        (cancelamento_chg.isna() | cancelamento_chg.isin(["", "0"]))
                        & status_chg.notna()
                        & status_chg.ne("conclusão")
                        & desova_chg.isin(["dda depois da di", "dda antes da di"])
                        & estimada_chg.notna()
                        & efetiva_chg.isna()
                    ).fillna(False)

                    dados_chg = dados_chg.loc[mascara_chg].copy()

                    # Os LEFT JOINs repetem o mesmo processo em várias linhas.
                    # Aqui conta-se 1 linha por processo.
                    if "documentId" in dados_chg.columns:
                        dados_chg = dados_chg.drop_duplicates(subset="documentId").copy()

                    estimada_chg = estimada_chg.loc[dados_chg.index]

                    # ------------------------------------------
                    # FILTROS DE REFERÊNCIA
                    # ------------------------------------------
                    col_cliente_chg, col_pibernat_chg = st.columns(2)

                    with col_cliente_chg:
                        filtro_cliente_chg = st.multiselect(
                            "Referência Cliente",
                            sorted(
                                dados_chg["referencia_cliente"]
                                .dropna().astype(str).unique().tolist()
                            ),
                            placeholder="Selecione uma referência",
                            key="filtro_cliente_Controle_Realização_Desova"
                        )

                    with col_pibernat_chg:
                        filtro_pibernat_chg = st.multiselect(
                            "Referência Pibernat",
                            sorted(
                                dados_chg["referencia_pibernat"]
                                .dropna().astype(str).unique().tolist()
                            ),
                            placeholder="Selecione uma referência",
                            key="filtro_pibernat_Controle_Realização_Desova"
                        )

                    if filtro_cliente_chg:
                        dados_chg = dados_chg.loc[
                            dados_chg["referencia_cliente"].astype(str).isin(filtro_cliente_chg)
                        ].copy()

                    if filtro_pibernat_chg:
                        dados_chg = dados_chg.loc[
                            dados_chg["referencia_pibernat"].astype(str).isin(filtro_pibernat_chg)
                        ].copy()

                    # ------------------------------------------
                    # MÉTRICA: DIAS ÚTEIS (chegada estimada -> hoje)
                    # Chegada futura gera valor negativo = Dentro do Prazo
                    # ------------------------------------------
                    hoje_chg = pd.Timestamp.now(tz="America/Sao_Paulo").date()
                    datas_chg = estimada_chg.reindex(dados_chg.index).dt.date

                    if not dados_chg.empty:
                        ano_min_chg = min(min(datas_chg).year, hoje_chg.year)
                        ano_max_chg = max(max(datas_chg).year, hoje_chg.year)

                        feriados_chg = np.array(
                            [
                                np.datetime64(d, "D")
                                for d in feriados_nacionais(ano_min_chg, ano_max_chg)
                            ],
                            dtype="datetime64[D]"
                        )

                        dias_chg = np.busday_count(
                            np.array(datas_chg.tolist(), dtype="datetime64[D]"),
                            np.datetime64(hoje_chg, "D"),
                            holidays=feriados_chg
                        )

                        dados_chg["Dias"] = pd.Series(
                            dias_chg, index=dados_chg.index, dtype="int64"
                        )
                    else:
                        dados_chg["Dias"] = pd.Series(
                            dtype="int64", index=dados_chg.index
                        )

                    # ------------------------------------------
                    # MÉTRICA: FAROL
                    # ------------------------------------------
                    dados_chg["Farol"] = "DENTRO DO PRAZO"
                    dados_chg.loc[dados_chg["Dias"] == 2, "Farol"] = "ATENÇÃO"
                    dados_chg.loc[dados_chg["Dias"] == 3, "Farol"] = "ALERTA"
                    dados_chg.loc[dados_chg["Dias"] > 3, "Farol"] = "ATRASO"

                    # ------------------------------------------
                    # GRÁFICO + QUANTIDADES
                    # ------------------------------------------
                    ordem_chg = ["DENTRO DO PRAZO", "ATENÇÃO", "ALERTA", "ATRASO"]

                    cores_chg = {
                        "DENTRO DO PRAZO": "#22C55E",
                        "ATENÇÃO": "#FACC15",
                        "ALERTA": "#F97316",
                        "ATRASO": "#EF0000"
                    }

                    icones_chg = {
                        "DENTRO DO PRAZO": "🟢",
                        "ATENÇÃO": "🟡",
                        "ALERTA": "🟠",
                        "ATRASO": "🔴"
                    }

                    contagem_chg = (
                        dados_chg["Farol"]
                        .value_counts()
                        .reindex(ordem_chg, fill_value=0)
                    )
                    total_chg = int(contagem_chg.sum())

                    grafico_chg, qtd_chg, _ = st.columns([1.3, 1, 2])

                    with grafico_chg:
                        if total_chg:
                            ativos_chg = contagem_chg[contagem_chg > 0]

                            fig_chg = go.Figure(
                                go.Pie(
                                    labels=ativos_chg.index.tolist(),
                                    values=ativos_chg.values.tolist(),
                                    hole=0.6,
                                    sort=False,
                                    rotation=90,
                                    marker=dict(
                                        colors=[cores_chg[n] for n in ativos_chg.index]
                                    ),
                                    textinfo="percent",
                                    textposition="auto",
                                    hovertemplate=(
                                        "%{label}<br>Qtd: %{value}<br>"
                                        "%{percent}<extra></extra>"
                                    )
                                )
                            )

                            fig_chg.update_layout(
                                title=dict(
                                    text="<b>Percentual</b>",
                                    x=0.5,
                                    y=0.98,
                                    xanchor="center",
                                    yanchor="top",
                                    font=dict(size=14)
                                ),
                                showlegend=False,
                                height=240,
                                margin=dict(t=60, b=10, l=30, r=30),
                                paper_bgcolor="rgba(0,0,0,0)",
                                plot_bgcolor="rgba(0,0,0,0)"
                            )

                            st.plotly_chart(
                                fig_chg,
                                use_container_width=True,
                                key="grafico__Controle_Realização_Desova"
                            )
                        else:
                            st.info("Nenhuma chegada de carga pendente encontrada.")

                    with qtd_chg:
                        st.markdown("**Qtd**")
                        st.markdown(f"## {total_chg}")

                        for nome_chg, qtd_farol_chg in contagem_chg.items():
                            if qtd_farol_chg:
                                st.markdown(
                                    f"{icones_chg[nome_chg]} **{nome_chg}: {qtd_farol_chg}**"
                                )

                    # ------------------------------------------
                    # TABELA DETALHADA
                    # ------------------------------------------
                    colunas_chg = [
                        "mercadoria_tem_ddc",
                        "currentPhase",
                        "referencia_cliente",
                        "referencia_pibernat",
                        "responsavel",
                        "planta_do_importador",
                        "categoria",
                        "nome_do_exportador",
                        "modal",
                        "data_presenca_carga",
                        "REALIZACAO_IM0155_SOLICITACAO_DESOVA_CONTAINER",
                        "REALIZACAO_IM0201_DESOVA_EADI",
                        "Dias",
                        "Farol",
                        "obsDescricao"
                    ]

                    existentes_chg = [c for c in colunas_chg if c in dados_chg.columns]

                    tabela_chg = dados_chg[existentes_chg].copy().rename(columns={
                        "mercadoria_tem_ddc" : "Desova",
                        "currentPhase": "Status",
                        "referencia_cliente": "Referência Cliente",
                        "referencia_pibernat": "Referência Pibernat",
                        "responsavel": "Responsável",
                        "planta_do_importador": "Planta",
                        "categoria": "Categoria",
                        "nome_do_exportador": "Exportador",
                        "modal": "Modal",
                        "data_presenca_carga": "Data Presença Carga", 
                        "REALIZACAO_IM0155_SOLICITACAO_DESOVA_CONTAINER": "Data Solicitação Desova Container",
                        "REALIZACAO_IM0201_DESOVA_EADI" : "Data Realização Desova",
                        "obsDescricao": "Observação"
                    })

                    for coluna_chg in [
                            "Data Realização Desova",
                            "Data Presença Carga",
                            "Data Solicitação Desova Container"
                        ]:
                        if coluna_chg in tabela_chg.columns:
                            tabela_chg[coluna_chg] = (
                                pd.to_datetime(
                                    tabela_chg[coluna_chg], errors="coerce", utc=True
                                )
                                .dt.tz_convert("America/Sao_Paulo")
                                .dt.strftime("%d/%m/%Y")
                                .fillna("")
                            )

                    st.dataframe(
                        tabela_chg.style.map(estilizar_farol, subset=["Farol"]),
                        use_container_width=True,
                        hide_index=True
                    )



    # ==========================================
    # SEXTA DIVISÃO - ARMAZENAGEM
    # ==========================================

    with aba_armazenagem:
            dados_armazenagem = df.copy()
                        
            col1, col2, col3, col4 = st.columns(4)
                        
                                
                              
                                # FILTRO DE PERÍODO
            with col1:
                        
                                    st.markdown("**Período de abertura**")
                        
                                    data_inicial = st.date_input(
                                        "Data inicial",
                                        value=None,
                                        format="DD/MM/YYYY",
                                        key="data_inicial_armazenagem"
                                    )
                        
                                    data_final = st.date_input(
                                        "Data final",
                                        value=None,
                                        format="DD/MM/YYYY",
                                        key="data_final_armazenagem"
                                    )
                        
                                    # Aplicar o filtro quando as duas datas forem selecionadas
                                    if data_inicial is not None and data_final is not None:
                        
                                        if data_inicial <= data_final:
                        
                                            dados_armazenagem["data_abertura"] = pd.to_datetime(
                                                dados_armazenagem["data_abertura"],
                                                errors="coerce"
                                            )
                        
                                            dados_armazenagem = dados_armazenagem[
                                                dados_armazenagem["data_abertura"].dt.date.between(
                                                    data_inicial,
                                                    data_final
                                                )
                                            ]
                        
                                        else:
                                            st.warning(
                                                "A data inicial não pode ser maior que a data final."
                                            )
                        
                        
                        
                                # FILTRO DE PLANTA
            with col2:
                        
                                    st.markdown("**Planta**")
                        
                                    if "planta_do_importador" in dados_armazenagem.columns:
                        
                                        plantas = sorted(
                                            dados_armazenagem["planta_do_importador"].dropna().astype(str).unique()
                                        )
                        
                                        planta = st.multiselect(
                                            "Selecione a planta",
                                            plantas,
                                            key="filtro_planta_armazenagem",
                                            label_visibility="collapsed"
                                        )
                        
                                        if planta:
                                            dados_armazenagem = dados_armazenagem[
                                                dados_armazenagem["planta_do_importador"].astype(str).isin(planta)
                                            ]
                        
                                    else:
                                        st.warning("Campo planta não encontrado.")
                        
                                # FILTRO DE CATEGORIA
            with col3:
                        
                                    st.markdown("**Categoria**")
                        
                                    if "categoria" in dados_armazenagem.columns:
                        
                                        categorias = sorted(
                                            dados_armazenagem["categoria"].dropna().astype(str).unique()
                                        )
                        
                                        categoria = st.multiselect(
                                            "Selecione a categoria",
                                            categorias,
                                            key="filtro_categoria_armazenagem",
                                            label_visibility="collapsed"
                                        )
                        
                                        if categoria:
                                            dados_armazenagem = dados_armazenagem[
                                                dados_armazenagem["categoria"].astype(str).isin(categoria)
                                            ]
                        
                                    else:
                                        st.warning("Campo categoria não encontrado.")
                        
                                # FILTRO DE RESPONSÁVEL
            with col4:
                        
                                    st.markdown("**Responsável**")
                        
                                    if "responsavel" in dados_armazenagem.columns:
                        
                                        responsaveis = sorted(
                                            dados_armazenagem["responsavel"].dropna().astype(str).unique()
                                        )
                        
                                        responsavel = st.multiselect(
                                            "Selecione o responsável",
                                            responsaveis,
                                            key="filtro_responsavel_armazenagem",
                                            label_visibility="collapsed"
                                        )
                        
                                        if responsavel:
                                            dados_armazenagem = dados_armazenagem[
                                                dados_armazenagem["responsavel"].astype(str).isin(responsavel)
                                            ]
                        
                                    else:
                                        st.warning("Campo responsável não encontrado.")
                        
            # ==========================================
            # MEDIÇÃO - CONTROLE DE COLETA DA CARGA
            # ==========================================
            st.divider()
            st.markdown("### 📐 Medição: Controle de Coleta da Carga")
            st.markdown("**⏱️ Instrução Prazo (dias úteis):**")
            st.markdown(
                "🟢 Até 1 dia = **Dentro do Prazo**  |  🟡 2 dias = **Atenção**  |  "
                "🟠 3 dias = **Alerta**  |  🔴 Mais de 3 dias = **Atraso**"
            )

            # Parte de dados_transito, que já tem aplicados os filtros da aba
            # (período de abertura, planta, categoria e responsável).
            dados_cc = dados_transito.copy()

            colunas_obrigatorias_cc = [
                "cancelamento_de_processo", "currentPhase",
                "data_presenca_carga", "data_coleta_carga"
            ]
            faltantes_cc = [
                c for c in colunas_obrigatorias_cc if c not in dados_cc.columns
            ]

            if faltantes_cc:
                st.error("Colunas ausentes para esta medição: " + ", ".join(faltantes_cc))

            else:
                # ------------------------------------------
                # REGRAS FIXAS
                # 1. Cancelamento vazio ou "0"
                # 2. Excluir currentPhase = Conclusão
                # 3. data_presenca_carga preenchida
                # 4. data_coleta_carga vazia
                # ------------------------------------------
                cancelamento_cc = (
                    dados_cc["cancelamento_de_processo"]
                    .astype("string")
                    .str.strip()
                )

                status_cc = (
                    dados_cc["currentPhase"]
                    .astype("string")
                    .str.strip()
                    .str.casefold()
                )

                presenca_cc = pd.to_datetime(
                    dados_cc["data_presenca_carga"], errors="coerce", utc=True
                ).dt.tz_convert("America/Sao_Paulo").dt.tz_localize(None)

                # IS NULL no BigQuery: o campo não pode ter valor nenhum
                coleta_cc = dados_cc["data_coleta_carga"]

                mascara_cc = (
                    cancelamento_cc.isin(["", "0"])
                    & status_cc.notna()
                    & status_cc.ne("conclusão")
                    & presenca_cc.notna()
                    & coleta_cc.isna()
                ).fillna(False)

                dados_cc = dados_cc.loc[mascara_cc].copy()

                # Os LEFT JOINs repetem o mesmo processo em várias linhas.
                # Aqui conta-se 1 linha por processo.
                if "documentId" in dados_cc.columns:
                    dados_cc = dados_cc.drop_duplicates(subset="documentId").copy()

                presenca_cc = presenca_cc.loc[dados_cc.index]

                # ------------------------------------------
                # FILTROS DE REFERÊNCIA
                # ------------------------------------------
                col_cliente_cc, col_pibernat_cc = st.columns(2)

                with col_cliente_cc:
                    filtro_cliente_cc = st.multiselect(
                        "Referência Cliente",
                        sorted(
                            dados_cc["referencia_cliente"]
                            .dropna().astype(str).unique().tolist()
                        ),
                        placeholder="Selecione uma referência",
                        key="filtro_cliente_coleta_carga"
                    )

                with col_pibernat_cc:
                    filtro_pibernat_cc = st.multiselect(
                        "Referência Pibernat",
                        sorted(
                            dados_cc["referencia_pibernat"]
                            .dropna().astype(str).unique().tolist()
                        ),
                        placeholder="Selecione uma referência",
                        key="filtro_pibernat_coleta_carga"
                    )

                if filtro_cliente_cc:
                    dados_cc = dados_cc.loc[
                        dados_cc["referencia_cliente"].astype(str).isin(filtro_cliente_cc)
                    ].copy()

                if filtro_pibernat_cc:
                    dados_cc = dados_cc.loc[
                        dados_cc["referencia_pibernat"].astype(str).isin(filtro_pibernat_cc)
                    ].copy()

                # ------------------------------------------
                # MÉTRICA: DIAS ÚTEIS (presença da carga -> hoje)
                # ------------------------------------------
                hoje_cc = pd.Timestamp.now(tz="America/Sao_Paulo").date()
                datas_cc = presenca_cc.reindex(dados_cc.index).dt.date

                if not dados_cc.empty:
                    ano_min_cc = min(min(datas_cc).year, hoje_cc.year)
                    ano_max_cc = max(max(datas_cc).year, hoje_cc.year)

                    feriados_cc = np.array(
                        [
                            np.datetime64(d, "D")
                            for d in feriados_nacionais(ano_min_cc, ano_max_cc)
                        ],
                        dtype="datetime64[D]"
                    )

                    dias_cc = np.busday_count(
                        np.array(datas_cc.tolist(), dtype="datetime64[D]"),
                        np.datetime64(hoje_cc, "D"),
                        holidays=feriados_cc
                    )

                    dados_cc["Dias"] = pd.Series(
                        dias_cc, index=dados_cc.index, dtype="int64"
                    )
                else:
                    dados_cc["Dias"] = pd.Series(
                        dtype="int64", index=dados_cc.index
                    )

                # ------------------------------------------
                # MÉTRICA: FAROL
                # ------------------------------------------
                dados_cc["Farol"] = "DENTRO DO PRAZO"
                dados_cc.loc[dados_cc["Dias"] == 2, "Farol"] = "ATENÇÃO"
                dados_cc.loc[dados_cc["Dias"] == 3, "Farol"] = "ALERTA"
                dados_cc.loc[dados_cc["Dias"] > 3, "Farol"] = "ATRASO"

                # ------------------------------------------
                # GRÁFICO + QUANTIDADES
                # ------------------------------------------
                ordem_cc = ["DENTRO DO PRAZO", "ATENÇÃO", "ALERTA", "ATRASO"]

                cores_cc = {
                    "DENTRO DO PRAZO": "#22C55E",
                    "ATENÇÃO": "#FACC15",
                    "ALERTA": "#F97316",
                    "ATRASO": "#EF0000"
                }

                icones_cc = {
                    "DENTRO DO PRAZO": "🟢",
                    "ATENÇÃO": "🟡",
                    "ALERTA": "🟠",
                    "ATRASO": "🔴"
                }

                contagem_cc = (
                    dados_cc["Farol"]
                    .value_counts()
                    .reindex(ordem_cc, fill_value=0)
                )
                total_cc = int(contagem_cc.sum())

                grafico_cc, qtd_cc, _ = st.columns([1.3, 1, 2])

                with grafico_cc:
                    if total_cc:
                        ativos_cc = contagem_cc[contagem_cc > 0]

                        fig_cc = go.Figure(
                            go.Pie(
                                labels=ativos_cc.index.tolist(),
                                values=ativos_cc.values.tolist(),
                                hole=0.6,
                                sort=False,
                                rotation=90,
                                marker=dict(
                                    colors=[cores_cc[n] for n in ativos_cc.index]
                                ),
                                textinfo="percent",
                                textposition="auto",
                                hovertemplate=(
                                    "%{label}<br>Qtd: %{value}<br>"
                                    "%{percent}<extra></extra>"
                                )
                            )
                        )

                        fig_cc.update_layout(
                            title=dict(
                                text="<b>Percentual</b>",
                                x=0.5,
                                y=0.98,
                                xanchor="center",
                                yanchor="top",
                                font=dict(size=14)
                            ),
                            showlegend=False,
                            height=240,
                            margin=dict(t=60, b=10, l=30, r=30),
                            paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(0,0,0,0)"
                        )

                        st.plotly_chart(
                            fig_cc,
                            use_container_width=True,
                            key="grafico_coleta_carga"
                        )
                    else:
                        st.info("Nenhuma coleta de carga pendente encontrada.")

                with qtd_cc:
                    st.markdown("**Qtd**")
                    st.markdown(f"## {total_cc}")

                    for nome_cc, qtd_farol_cc in contagem_cc.items():
                        if qtd_farol_cc:
                            st.markdown(
                                f"{icones_cc[nome_cc]} **{nome_cc}: {qtd_farol_cc}**"
                            )

                # ------------------------------------------
                # TABELA DETALHADA
                # ------------------------------------------
                colunas_cc = [
                    "currentPhase",
                    "referencia_cliente",
                    "referencia_pibernat",
                    "responsavel",
                    "planta_do_importador",
                    "categoria",
                    "nome_do_exportador",
                    "modal",
                    "data_presenca_carga",
                    "data_coleta_carga",
                    "Dias",
                    "Farol",
                    "obsDescricao"
                ]

                existentes_cc = [c for c in colunas_cc if c in dados_cc.columns]

                tabela_cc = dados_cc[existentes_cc].copy().rename(columns={
                    "currentPhase": "Status",
                    "referencia_cliente": "Referência Cliente",
                    "referencia_pibernat": "Referência Pibernat",
                    "responsavel": "Responsável",
                    "planta_do_importador": "Planta",
                    "categoria": "Categoria",
                    "nome_do_exportador": "Exportador",
                    "modal": "Modal",
                    "data_presenca_carga": "Data Presença Carga",
                    "data_coleta_carga": "Data Coleta Carga",
                    "obsDescricao": "Observação"
                })

                for coluna_cc in ["Data Presença Carga", "Data Coleta Carga"]:
                    if coluna_cc in tabela_cc.columns:
                        tabela_cc[coluna_cc] = (
                            pd.to_datetime(
                                tabela_cc[coluna_cc], errors="coerce", utc=True
                            )
                            .dt.tz_convert("America/Sao_Paulo")
                            .dt.strftime("%d/%m/%Y")
                            .fillna("")
                        )

                st.dataframe(
                    tabela_cc.style.map(estilizar_farol, subset=["Farol"]),
                    use_container_width=True,
                    hide_index=True
                )    

    # ==========================================
    # SÉTIMA DIVISÃO - GESTÃO ADUANEIRA
    # ==========================================

    with aba_aduaneira:
            dados_aduaneira = df.copy()
                        
            col1, col2, col3, col4 = st.columns(4)
                        
                                
                              
                                # FILTRO DE PERÍODO
            with col1:
                        
                                    st.markdown("**Período de abertura**")
                        
                                    data_inicial = st.date_input(
                                        "Data inicial",
                                        value=None,
                                        format="DD/MM/YYYY",
                                        key="data_inicial_aduaneira"
                                    )
                        
                                    data_final = st.date_input(
                                        "Data final",
                                        value=None,
                                        format="DD/MM/YYYY",
                                        key="data_final_aduaneira"
                                    )
                        
                                    # Aplicar o filtro quando as duas datas forem selecionadas
                                    if data_inicial is not None and data_final is not None:
                        
                                        if data_inicial <= data_final:
                        
                                            dados_aduaneira["data_abertura"] = pd.to_datetime(
                                                dados_aduaneira["data_abertura"],
                                                errors="coerce"
                                            )
                        
                                            dados_aduaneira = dados_aduaneira[
                                                dados_aduaneira["data_abertura"].dt.date.between(
                                                    data_inicial,
                                                    data_final
                                                )
                                            ]
                        
                                        else:
                                            st.warning(
                                                "A data inicial não pode ser maior que a data final."
                                            )
                        
                        
                        
                                # FILTRO DE PLANTA
            with col2:
                        
                                    st.markdown("**Planta**")
                        
                                    if "planta_do_importador" in dados_aduaneira.columns:
                        
                                        plantas = sorted(
                                            dados_aduaneira["planta_do_importador"].dropna().astype(str).unique()
                                        )
                        
                                        planta = st.multiselect(
                                            "Selecione a planta",
                                            plantas,
                                            key="filtro_planta_aduaneira",
                                            label_visibility="collapsed"
                                        )
                        
                                        if planta:
                                            dados_aduaneira = dados_aduaneira[
                                                dados_aduaneira["planta_do_importador"].astype(str).isin(planta)
                                            ]
                        
                                    else:
                                        st.warning("Campo planta não encontrado.")
                        
                                # FILTRO DE CATEGORIA
            with col3:
                        
                                    st.markdown("**Categoria**")
                        
                                    if "categoria" in dados_aduaneira.columns:
                        
                                        categorias = sorted(
                                            dados_aduaneira["categoria"].dropna().astype(str).unique()
                                        )
                        
                                        categoria = st.multiselect(
                                            "Selecione a categoria",
                                            categorias,
                                            key="filtro_categoria_aduaneira",
                                            label_visibility="collapsed"
                                        )
                        
                                        if categoria:
                                            dados_aduaneira = dados_aduaneira[
                                                dados_aduaneira["categoria"].astype(str).isin(categoria)
                                            ]
                        
                                    else:
                                        st.warning("Campo categoria não encontrado.")
                        
                                # FILTRO DE RESPONSÁVEL
            with col4:
                        
                                    st.markdown("**Responsável**")
                        
                                    if "responsavel" in dados_aduaneira.columns:
                        
                                        responsaveis = sorted(
                                            dados_aduaneira["responsavel"].dropna().astype(str).unique()
                                        )
                        
                                        responsavel = st.multiselect(
                                            "Selecione o responsável",
                                            responsaveis,
                                            key="filtro_responsavel_aduaneira",
                                            label_visibility="collapsed"
                                        )
                        
                                        if responsavel:
                                            dados_aduaneira = dados_aduaneira[
                                                dados_aduaneira["responsavel"].astype(str).isin(responsavel)
                                            ]
                        
                                    else:
                                        st.warning("Campo responsável não encontrado.")
                        
            st.divider()


            # ==========================================
            # MEDIÇÃO - CONTROLE DE REGISTRO DI / DUIMP
            # ==========================================

            st.markdown("### 📐 Medição: Controle de Registro DI / DUIMP")
            st.markdown("**⏱️ Instrução Prazo (dias úteis):**")
            st.markdown(
                "🟢 Até 1 dia = **Dentro do Prazo**  |  🟡 2 dias = **Atenção**  |  "
                "🟠 3 dias = **Alerta**  |  🔴 Mais de 3 dias = **Atraso**"
            )

            # Parte de dados_transito, que já tem aplicados os filtros da aba
            # (período de abertura, planta, categoria e responsável).
            dados_di = dados_aduaneira.copy()

            colunas_obrigatorias_di = [
                "cancelamento_de_processo", "currentPhase",
                "data_presenca_carga", "data_registro_di_duimp"
            ]
            faltantes_di = [
                c for c in colunas_obrigatorias_di if c not in dados_di.columns
            ]

            if faltantes_di:
                st.error("Colunas ausentes para esta medição: " + ", ".join(faltantes_di))

            else:
                # ------------------------------------------
                # REGRAS FIXAS
                # 1. Cancelamento vazio ou "0"
                # 2. Excluir currentPhase = Conclusão
                # 3. data_presenca_carga preenchida
                # 4. data_registro_di_duimp vazia
                # ------------------------------------------
                cancelamento_di = (
                    dados_di["cancelamento_de_processo"]
                    .astype("string")
                    .str.strip()
                )

                status_di = (
                    dados_di["currentPhase"]
                    .astype("string")
                    .str.strip()
                    .str.casefold()
                )

                presenca_di = pd.to_datetime(
                    dados_di["data_presenca_carga"], errors="coerce", utc=True
                ).dt.tz_convert("America/Sao_Paulo").dt.tz_localize(None)

                # IS NULL no BigQuery: o campo não pode ter valor nenhum
                registro_di = dados_di["data_registro_di_duimp"]

                mascara_di = (
                    cancelamento_di.isin(["", "0"])
                    & status_di.notna()
                    & status_di.ne("conclusão")
                    & presenca_di.notna()
                    & registro_di.isna()
                ).fillna(False)

                dados_di = dados_di.loc[mascara_di].copy()

                # Os LEFT JOINs repetem o mesmo processo em várias linhas.
                # Aqui conta-se 1 linha por processo.
                if "documentId" in dados_di.columns:
                    dados_di = dados_di.drop_duplicates(subset="documentId").copy()

                presenca_di = presenca_di.loc[dados_di.index]

                # ------------------------------------------
                # FILTROS DE REFERÊNCIA
                # ------------------------------------------
                col_cliente_di, col_pibernat_di = st.columns(2)

                with col_cliente_di:
                    filtro_cliente_di = st.multiselect(
                        "Referência Cliente",
                        sorted(
                            dados_di["referencia_cliente"]
                            .dropna().astype(str).unique().tolist()
                        ),
                        placeholder="Selecione uma referência",
                        key="filtro_cliente_registro_di"
                    )

                with col_pibernat_di:
                    filtro_pibernat_di = st.multiselect(
                        "Referência Pibernat",
                        sorted(
                            dados_di["referencia_pibernat"]
                            .dropna().astype(str).unique().tolist()
                        ),
                        placeholder="Selecione uma referência",
                        key="filtro_pibernat_registro_di"
                    )

                if filtro_cliente_di:
                    dados_di = dados_di.loc[
                        dados_di["referencia_cliente"].astype(str).isin(filtro_cliente_di)
                    ].copy()

                if filtro_pibernat_di:
                    dados_di = dados_di.loc[
                        dados_di["referencia_pibernat"].astype(str).isin(filtro_pibernat_di)
                    ].copy()

                # ------------------------------------------
                # MÉTRICA: DIAS ÚTEIS (presença da carga -> hoje)
                # ------------------------------------------
                hoje_di = pd.Timestamp.now(tz="America/Sao_Paulo").date()
                datas_di = presenca_di.reindex(dados_di.index).dt.date

                if not dados_di.empty:
                    ano_min_di = min(min(datas_di).year, hoje_di.year)
                    ano_max_di = max(max(datas_di).year, hoje_di.year)

                    feriados_di = np.array(
                        [
                            np.datetime64(d, "D")
                            for d in feriados_nacionais(ano_min_di, ano_max_di)
                        ],
                        dtype="datetime64[D]"
                    )

                    dias_di = np.busday_count(
                        np.array(datas_di.tolist(), dtype="datetime64[D]"),
                        np.datetime64(hoje_di, "D"),
                        holidays=feriados_di
                    )

                    dados_di["Dias"] = pd.Series(
                        dias_di, index=dados_di.index, dtype="int64"
                    )
                else:
                    dados_di["Dias"] = pd.Series(
                        dtype="int64", index=dados_di.index
                    )

                # ------------------------------------------
                # MÉTRICA: FAROL
                # ------------------------------------------
                dados_di["Farol"] = "DENTRO DO PRAZO"
                dados_di.loc[dados_di["Dias"] == 2, "Farol"] = "ATENÇÃO"
                dados_di.loc[dados_di["Dias"] == 3, "Farol"] = "ALERTA"
                dados_di.loc[dados_di["Dias"] > 3, "Farol"] = "ATRASO"

                # ------------------------------------------
                # GRÁFICO + QUANTIDADES
                # ------------------------------------------
                ordem_di = ["DENTRO DO PRAZO", "ATENÇÃO", "ALERTA", "ATRASO"]

                cores_di = {
                    "DENTRO DO PRAZO": "#22C55E",
                    "ATENÇÃO": "#FACC15",
                    "ALERTA": "#F97316",
                    "ATRASO": "#EF0000"
                }

                icones_di = {
                    "DENTRO DO PRAZO": "🟢",
                    "ATENÇÃO": "🟡",
                    "ALERTA": "🟠",
                    "ATRASO": "🔴"
                }

                contagem_di = (
                    dados_di["Farol"]
                    .value_counts()
                    .reindex(ordem_di, fill_value=0)
                )
                total_di = int(contagem_di.sum())

                grafico_di, qtd_di, _ = st.columns([1.3, 1, 2])

                with grafico_di:
                    if total_di:
                        ativos_di = contagem_di[contagem_di > 0]

                        fig_di = go.Figure(
                            go.Pie(
                                labels=ativos_di.index.tolist(),
                                values=ativos_di.values.tolist(),
                                hole=0.6,
                                sort=False,
                                rotation=90,
                                marker=dict(
                                    colors=[cores_di[n] for n in ativos_di.index]
                                ),
                                textinfo="percent",
                                textposition="auto",
                                hovertemplate=(
                                    "%{label}<br>Qtd: %{value}<br>"
                                    "%{percent}<extra></extra>"
                                )
                            )
                        )

                        fig_di.update_layout(
                            title=dict(
                                text="<b>Percentual</b>",
                                x=0.5,
                                y=0.98,
                                xanchor="center",
                                yanchor="top",
                                font=dict(size=14)
                            ),
                            showlegend=False,
                            height=240,
                            margin=dict(t=60, b=10, l=30, r=30),
                            paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(0,0,0,0)"
                        )

                        st.plotly_chart(
                            fig_di,
                            use_container_width=True,
                            key="grafico_registro_di_duimp"
                        )
                    else:
                        st.info("Nenhum registro de DI/DUIMP pendente encontrado.")

                with qtd_di:
                    st.markdown("**Qtd**")
                    st.markdown(f"## {total_di}")

                    for nome_di, qtd_farol_di in contagem_di.items():
                        if qtd_farol_di:
                            st.markdown(
                                f"{icones_di[nome_di]} **{nome_di}: {qtd_farol_di}**"
                            )

                # ------------------------------------------
                # TABELA DETALHADA
                # ------------------------------------------
                colunas_di = [
                    "currentPhase",
                    "referencia_cliente",
                    "referencia_pibernat",
                    "responsavel",
                    "planta_do_importador",
                    "categoria",
                    "nome_do_exportador",
                    "modal",
                    "data_presenca_carga",
                    "data_registro_di_duimp",
                    "Dias",
                    "Farol",
                    "obsDescricao"
                ]

                existentes_di = [c for c in colunas_di if c in dados_di.columns]

                tabela_di = dados_di[existentes_di].copy().rename(columns={
                    "currentPhase": "Status",
                    "referencia_cliente": "Referência Cliente",
                    "referencia_pibernat": "Referência Pibernat",
                    "responsavel": "Responsável",
                    "planta_do_importador": "Planta",
                    "categoria": "Categoria",
                    "nome_do_exportador": "Exportador",
                    "modal": "Modal",
                    "data_presenca_carga": "Data Presença Carga",
                    "data_registro_di_duimp": "Data Registro DI/DUIMP",
                    "obsDescricao": "Observação"
                })

                for coluna_di in ["Data Presença Carga", "Data Registro DI/DUIMP"]:
                    if coluna_di in tabela_di.columns:
                        tabela_di[coluna_di] = (
                            pd.to_datetime(
                                tabela_di[coluna_di], errors="coerce", utc=True
                            )
                            .dt.tz_convert("America/Sao_Paulo")
                            .dt.strftime("%d/%m/%Y")
                            .fillna("")
                        )

                st.dataframe(
                    tabela_di.style.map(estilizar_farol, subset=["Farol"]),
                    use_container_width=True,
                    hide_index=True
                )



            # ==========================================
            # MEDIÇÃO - CONTROLE DESEMBARAÇO
            # ==========================================
            st.divider()
            st.markdown("### 📐 Medição: Controle Desembaraço")
            st.markdown("**⏱️ Instrução Prazo (horas úteis):**")

            st.markdown(
                "🟢 Menos que 6H = **Dentro do Prazo** | "
                "🟡 Menos que 12H = **Atenção** | "
                "🟠 Menos que 24H = **Alerta** | "
                "🔴 24H ou mais = **Atraso**"
            )

            # Parte de dados_transito, que já tem aplicados os filtros da aba
            # (período de abertura, planta, categoria e responsável).
            dados_di = dados_aduaneira.copy()

            colunas_obrigatorias_di = [
                "cancelamento_de_processo", "currentPhase",
                "data_registro_di_duimp", "data_desembaraco"
            ]
            faltantes_di = [
                c for c in colunas_obrigatorias_di if c not in dados_di.columns
            ]

            if faltantes_di:
                st.error("Colunas ausentes para esta medição: " + ", ".join(faltantes_di))

            else:
                # ------------------------------------------
                # REGRAS FIXAS
                # 1. Cancelamento vazio ou "0"
                # 2. Excluir currentPhase = Conclusão
                # 3. data_presenca_carga preenchida
                # 4. data_registro_di_duimp vazia
                # ------------------------------------------
                cancelamento_di = (
                    dados_di["cancelamento_de_processo"]
                    .astype("string")
                    .str.strip()
                )

                status_di = (
                    dados_di["currentPhase"]
                    .astype("string")
                    .str.strip()
                    .str.casefold()
                )

                presenca_di = pd.to_datetime(
                    dados_di["data_registro_di_duimp"], errors="coerce", utc=True
                ).dt.tz_convert("America/Sao_Paulo").dt.tz_localize(None)

                # IS NULL no BigQuery: o campo não pode ter valor nenhum
                registro_di = dados_di["data_desembaraco"]

                mascara_di = (
                    cancelamento_di.isin(["", "0"])
                    & status_di.notna()
                    & status_di.ne("conclusão")
                    & presenca_di.notna()
                    & registro_di.isna()
                ).fillna(False)

                dados_di = dados_di.loc[mascara_di].copy()

                # Os LEFT JOINs repetem o mesmo processo em várias linhas.
                # Aqui conta-se 1 linha por processo.
                if "documentId" in dados_di.columns:
                    dados_di = dados_di.drop_duplicates(subset="documentId").copy()

                presenca_di = presenca_di.loc[dados_di.index]

                # ------------------------------------------
                # FILTROS DE REFERÊNCIA
                # ------------------------------------------
                col_cliente_di, col_pibernat_di = st.columns(2)

                with col_cliente_di:
                    filtro_cliente_di = st.multiselect(
                        "Referência Cliente",
                        sorted(
                            dados_di["referencia_cliente"]
                            .dropna().astype(str).unique().tolist()
                        ),
                        placeholder="Selecione uma referência",
                        key="filtro_cliente_desembaraço"
                    )

                with col_pibernat_di:
                    filtro_pibernat_di = st.multiselect(
                        "Referência Pibernat",
                        sorted(
                            dados_di["referencia_pibernat"]
                            .dropna().astype(str).unique().tolist()
                        ),
                        placeholder="Selecione uma referência",
                        key="filtro_pibernat_desembaraço"
                    )

                if filtro_cliente_di:
                    dados_di = dados_di.loc[
                        dados_di["referencia_cliente"].astype(str).isin(filtro_cliente_di)
                    ].copy()

                if filtro_pibernat_di:
                    dados_di = dados_di.loc[
                        dados_di["referencia_pibernat"].astype(str).isin(filtro_pibernat_di)
                    ].copy()

                # ------------------------------------------
                # MÉTRICA: HORAS ÚTEIS
                # Registro DI/DUIMP -> Agora
                # ------------------------------------------

                agora_di = pd.Timestamp.now(
                    tz="America/Sao_Paulo"
                ).tz_localize(None)

                datas_di = presenca_di.reindex(dados_di.index)

                dados_di["Horas"] = horas_uteis(
                    datas_di,
                    agora_di
                )

                # ------------------------------------------
                # MÉTRICA: FAROL
                # ------------------------------------------

                dados_di["Farol"] = np.select(
                    [
                        dados_di["Horas"] < 6,
                        dados_di["Horas"] < 12,
                        dados_di["Horas"] < 24,
                        dados_di["Horas"] >= 24
                    ],
                    [
                        "DENTRO DO PRAZO",
                        "ATENÇÃO",
                        "ALERTA",
                        "ATRASO"
                    ],
                    default=""
                )

                dados_di["Horas"] = dados_di["Horas"].round(2)

                # ------------------------------------------
                # GRÁFICO + QUANTIDADES
                # ------------------------------------------
                ordem_di = ["DENTRO DO PRAZO", "ATENÇÃO", "ALERTA", "ATRASO"]

                cores_di = {
                    "DENTRO DO PRAZO": "#22C55E",
                    "ATENÇÃO": "#FACC15",
                    "ALERTA": "#F97316",
                    "ATRASO": "#EF0000"
                }

                icones_di = {
                    "DENTRO DO PRAZO": "🟢",
                    "ATENÇÃO": "🟡",
                    "ALERTA": "🟠",
                    "ATRASO": "🔴"
                }

                contagem_di = (
                    dados_di["Farol"]
                    .value_counts()
                    .reindex(ordem_di, fill_value=0)
                )
                total_di = int(contagem_di.sum())

                grafico_di, qtd_di, _ = st.columns([1.3, 1, 2])

                with grafico_di:
                    if total_di:
                        ativos_di = contagem_di[contagem_di > 0]

                        fig_di = go.Figure(
                            go.Pie(
                                labels=ativos_di.index.tolist(),
                                values=ativos_di.values.tolist(),
                                hole=0.6,
                                sort=False,
                                rotation=90,
                                marker=dict(
                                    colors=[cores_di[n] for n in ativos_di.index]
                                ),
                                textinfo="percent",
                                textposition="auto",
                                hovertemplate=(
                                    "%{label}<br>Qtd: %{value}<br>"
                                    "%{percent}<extra></extra>"
                                )
                            )
                        )

                        fig_di.update_layout(
                            title=dict(
                                text="<b>Percentual</b>",
                                x=0.5,
                                y=0.98,
                                xanchor="center",
                                yanchor="top",
                                font=dict(size=14)
                            ),
                            showlegend=False,
                            height=240,
                            margin=dict(t=60, b=10, l=30, r=30),
                            paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(0,0,0,0)"
                        )

                        st.plotly_chart(
                            fig_di,
                            use_container_width=True,
                            key="grafico_registro_desembaraço"
                        )
                    else:
                        st.info("Nenhum registro de DI/DUIMP pendente encontrado.")

                with qtd_di:
                    st.markdown("**Qtd**")
                    st.markdown(f"## {total_di}")

                    for nome_di, qtd_farol_di in contagem_di.items():
                        if qtd_farol_di:
                            st.markdown(
                                f"{icones_di[nome_di]} **{nome_di}: {qtd_farol_di}**"
                            )

                # ------------------------------------------
                # TABELA DETALHADA
                # ------------------------------------------
                colunas_di = [
                    "currentPhase",
                    "referencia_cliente",
                    "referencia_pibernat",
                    "responsavel",
                    "planta_do_importador",
                    "categoria",
                    "nome_do_exportador",
                    "modal",
                    "data_registro_di_duimp",
                    "data_desembaraco",
                    "Horas",
                    "Farol",
                    "obsDescricao"
                ]

                existentes_di = [c for c in colunas_di if c in dados_di.columns]

                tabela_di = dados_di[existentes_di].copy().rename(columns={
                    "currentPhase": "Status",
                    "referencia_cliente": "Referência Cliente",
                    "referencia_pibernat": "Referência Pibernat",
                    "responsavel": "Responsável",
                    "planta_do_importador": "Planta",
                    "categoria": "Categoria",
                    "nome_do_exportador": "Exportador",
                    "modal": "Modal",
                    "data_registro_di_duimp": "Data Registro DI/DUIMP",
                    "data_desembaraco" : "Data Desembaraço",
                    "obsDescricao": "Observação"
                })

                for coluna_di in ["Data Registro DI/DUIMP", "Data Desembaraço"]:
                    if coluna_di in tabela_di.columns:
                        tabela_di[coluna_di] = (
                            pd.to_datetime(
                                tabela_di[coluna_di], errors="coerce", utc=True
                            )
                            .dt.tz_convert("America/Sao_Paulo")
                            .dt.strftime("%d/%m/%Y %H:%M")
                            .fillna("")
                        )

                st.dataframe(
                    tabela_di.style
                    .map(estilizar_farol, subset=["Farol"])
                    .format({"Horas": "{:.0f}"}),
                    use_container_width=True,
                    hide_index=True
                )
                # ==========================================
                 # MEDIÇÃO - CONTROLE DE SPLICITAÇÃO DANFE
                 # ==========================================
                st.divider()
                st.markdown("### 📐 Medição: Controle de Solicitação Danfe")
                st.markdown("**⏱️ Instrução Prazo (dias úteis):**")
                st.markdown(
                    "🟢 Até 1 dia = **Dentro do Prazo**  |  🟡 2 dias = **Atenção**  |  "
                    "🟠 3 dias = **Alerta**  |  🔴 Mais de 3 dias = **Atraso**"
                )
    
                # Parte de dados_transito, que já tem aplicados os filtros da aba
                # (período de abertura, planta, categoria e responsável).
                dados_di = dados_aduaneira.copy()
    
                colunas_obrigatorias_di = [
                    "cancelamento_de_processo", "currentPhase",
                    "data_desembaraco", "data_solicitacao_danfe", "data_registro_di_duimp"
                ]
                faltantes_di = [
                    c for c in colunas_obrigatorias_di if c not in dados_di.columns
                ]
    
                if faltantes_di:
                    st.error("Colunas ausentes para esta medição: " + ", ".join(faltantes_di))
    
                else:
                    # ------------------------------------------
                    # REGRAS FIXAS
                    # 1. Cancelamento vazio ou "0"
                    # 2. Excluir currentPhase = Conclusão
                    # 3. data_presenca_carga preenchida
                    # 4. data_registro_di_duimp vazia
                    # ------------------------------------------
                    cancelamento_di = (
                        dados_di["cancelamento_de_processo"]
                        .astype("string")
                        .str.strip()
                    )
    
                    status_di = (
                        dados_di["currentPhase"]
                        .astype("string")
                        .str.strip()
                        .str.casefold()
                    )
    
                    presenca_di = pd.to_datetime(
                        dados_di["data_desembaraco"], errors="coerce", utc=True
                    ).dt.tz_convert("America/Sao_Paulo").dt.tz_localize(None)
    
                    # IS NULL no BigQuery: o campo não pode ter valor nenhum
                    registro_di = dados_di["data_solicitacao_danfe"]
    
                    mascara_di = (
                        cancelamento_di.isin(["", "0"])
                        & status_di.notna()
                        & status_di.ne("conclusão")
                        & presenca_di.notna()
                        & registro_di.isna()
                    ).fillna(False)
    
                    dados_di = dados_di.loc[mascara_di].copy()
    
                    # Os LEFT JOINs repetem o mesmo processo em várias linhas.
                    # Aqui conta-se 1 linha por processo.
                    if "documentId" in dados_di.columns:
                        dados_di = dados_di.drop_duplicates(subset="documentId").copy()
    
                    presenca_di = presenca_di.loc[dados_di.index]
    
                    # ------------------------------------------
                    # FILTROS DE REFERÊNCIA
                    # ------------------------------------------
                    col_cliente_di, col_pibernat_di = st.columns(2)
    
                    with col_cliente_di:
                        filtro_cliente_di = st.multiselect(
                            "Referência Cliente",
                            sorted(
                                dados_di["referencia_cliente"]
                                .dropna().astype(str).unique().tolist()
                            ),
                            placeholder="Selecione uma referência",
                            key="filtro_cliente_solicitação_danfe"
                        )
    
                    with col_pibernat_di:
                        filtro_pibernat_di = st.multiselect(
                            "Referência Pibernat",
                            sorted(
                                dados_di["referencia_pibernat"]
                                .dropna().astype(str).unique().tolist()
                            ),
                            placeholder="Selecione uma referência",
                            key="filtro_pibernat_solicitação_danfe"
                        )
    
                    if filtro_cliente_di:
                        dados_di = dados_di.loc[
                            dados_di["referencia_cliente"].astype(str).isin(filtro_cliente_di)
                        ].copy()
    
                    if filtro_pibernat_di:
                        dados_di = dados_di.loc[
                            dados_di["referencia_pibernat"].astype(str).isin(filtro_pibernat_di)
                        ].copy()
    
                    # ------------------------------------------
                    # MÉTRICA: DIAS ÚTEIS (presença da carga -> hoje)
                    # ------------------------------------------
                    hoje_di = pd.Timestamp.now(tz="America/Sao_Paulo").date()
                    datas_di = presenca_di.reindex(dados_di.index).dt.date
    
                    if not dados_di.empty:
                        ano_min_di = min(min(datas_di).year, hoje_di.year)
                        ano_max_di = max(max(datas_di).year, hoje_di.year)
    
                        feriados_di = np.array(
                            [
                                np.datetime64(d, "D")
                                for d in feriados_nacionais(ano_min_di, ano_max_di)
                            ],
                            dtype="datetime64[D]"
                        )
    
                        dias_di = np.busday_count(
                            np.array(datas_di.tolist(), dtype="datetime64[D]"),
                            np.datetime64(hoje_di, "D"),
                            holidays=feriados_di
                        )
    
                        dados_di["Dias"] = pd.Series(
                            dias_di, index=dados_di.index, dtype="int64"
                        )
                    else:
                        dados_di["Dias"] = pd.Series(
                            dtype="int64", index=dados_di.index
                        )
    
                    # ------------------------------------------
                    # MÉTRICA: FAROL
                    # ------------------------------------------
                    dados_di["Farol"] = "DENTRO DO PRAZO"
                    dados_di.loc[dados_di["Dias"] == 2, "Farol"] = "ATENÇÃO"
                    dados_di.loc[dados_di["Dias"] == 3, "Farol"] = "ALERTA"
                    dados_di.loc[dados_di["Dias"] > 3, "Farol"] = "ATRASO"
    
                    # ------------------------------------------
                    # GRÁFICO + QUANTIDADES
                    # ------------------------------------------
                    ordem_di = ["DENTRO DO PRAZO", "ATENÇÃO", "ALERTA", "ATRASO"]
    
                    cores_di = {
                        "DENTRO DO PRAZO": "#22C55E",
                        "ATENÇÃO": "#FACC15",
                        "ALERTA": "#F97316",
                        "ATRASO": "#EF0000"
                    }
    
                    icones_di = {
                        "DENTRO DO PRAZO": "🟢",
                        "ATENÇÃO": "🟡",
                        "ALERTA": "🟠",
                        "ATRASO": "🔴"
                    }
    
                    contagem_di = (
                        dados_di["Farol"]
                        .value_counts()
                        .reindex(ordem_di, fill_value=0)
                    )
                    total_di = int(contagem_di.sum())
    
                    grafico_di, qtd_di, _ = st.columns([1.3, 1, 2])
    
                    with grafico_di:
                        if total_di:
                            ativos_di = contagem_di[contagem_di > 0]
    
                            fig_di = go.Figure(
                                go.Pie(
                                    labels=ativos_di.index.tolist(),
                                    values=ativos_di.values.tolist(),
                                    hole=0.6,
                                    sort=False,
                                    rotation=90,
                                    marker=dict(
                                        colors=[cores_di[n] for n in ativos_di.index]
                                    ),
                                    textinfo="percent",
                                    textposition="auto",
                                    hovertemplate=(
                                        "%{label}<br>Qtd: %{value}<br>"
                                        "%{percent}<extra></extra>"
                                    )
                                )
                            )
    
                            fig_di.update_layout(
                                title=dict(
                                    text="<b>Percentual</b>",
                                    x=0.5,
                                    y=0.98,
                                    xanchor="center",
                                    yanchor="top",
                                    font=dict(size=14)
                                ),
                                showlegend=False,
                                height=240,
                                margin=dict(t=60, b=10, l=30, r=30),
                                paper_bgcolor="rgba(0,0,0,0)",
                                plot_bgcolor="rgba(0,0,0,0)"
                            )
    
                            st.plotly_chart(
                                fig_di,
                                use_container_width=True,
                                key="grafico_solicitação_danfe"
                            )
                        else:
                            st.info("Nenhum registro de solicitação danfe pendente encontrado.")
    
                    with qtd_di:
                        st.markdown("**Qtd**")
                        st.markdown(f"## {total_di}")
    
                        for nome_di, qtd_farol_di in contagem_di.items():
                            if qtd_farol_di:
                                st.markdown(
                                    f"{icones_di[nome_di]} **{nome_di}: {qtd_farol_di}**"
                                )
    
                    # ------------------------------------------
                    # TABELA DETALHADA
                    # ------------------------------------------
                    colunas_di = [
                        "currentPhase",
                        "referencia_cliente",
                        "referencia_pibernat",
                        "responsavel",
                        "planta_do_importador",
                        "categoria",
                        "nome_do_exportador",
                        "modal",
                        "data_registro_di_duimp",
                        "data_desembaraco",
                        "solicitação_danfe",
                        "Dias",
                        "Farol",
                        "obsDescricao"
                    ]
    
                    existentes_di = [c for c in colunas_di if c in dados_di.columns]
    
                    tabela_di = dados_di[existentes_di].copy().rename(columns={
                        "currentPhase": "Status",
                        "referencia_cliente": "Referência Cliente",
                        "referencia_pibernat": "Referência Pibernat",
                        "responsavel": "Responsável",
                        "planta_do_importador": "Planta",
                        "categoria": "Categoria",
                        "nome_do_exportador": "Exportador",
                        "modal": "Modal",
                        "data_registro_di_duimp": "Data Registro DI/DUIMP",
                        "data_desembaraco": "Data Desembaraço",
                        "solicitação_danfe": "Data Solicitação Danfe",
                        "obsDescricao": "Observação"
                    })
    
                    for coluna_di in ["Data Desembaraço", "Data Solicitação Danfe"]:
                        if coluna_di in tabela_di.columns:
                            tabela_di[coluna_di] = (
                                pd.to_datetime(
                                    tabela_di[coluna_di], errors="coerce", utc=True
                                )
                                .dt.tz_convert("America/Sao_Paulo")
                                .dt.strftime("%d/%m/%Y")
                                .fillna("")
                            )
    
                    st.dataframe(
                        tabela_di.style.map(estilizar_farol, subset=["Farol"]),
                        use_container_width=True,
                        hide_index=True
                    )

                # ==========================================
                 # MEDIÇÃO - CONTROLE DE RECEBIMENTO DANFE
                 # ==========================================
                st.divider()
                st.markdown("### 📐 Medição: Controle de Recebimento Danfe")
                st.markdown("**⏱️ Instrução Prazo (dias úteis):**")
                st.markdown(
                    "🟢 Até 1 dia = **Dentro do Prazo**  |  🟡 2 dias = **Atenção**  |  "
                    "🟠 3 dias = **Alerta**  |  🔴 Mais de 3 dias = **Atraso**"
                )
    
                # Parte de dados_transito, que já tem aplicados os filtros da aba
                # (período de abertura, planta, categoria e responsável).
                dados_di = dados_aduaneira.copy()
    
                colunas_obrigatorias_di = [
                    "cancelamento_de_processo", "currentPhase",
                    "data_solicitacao_danfe", "data_recebimento_danfe"
                ]
                faltantes_di = [
                    c for c in colunas_obrigatorias_di if c not in dados_di.columns
                ]
    
                if faltantes_di:
                    st.error("Colunas ausentes para esta medição: " + ", ".join(faltantes_di))
    
                else:
                    # ------------------------------------------
                    # REGRAS FIXAS
                    # 1. Cancelamento vazio ou "0"
                    # 2. Excluir currentPhase = Conclusão
                    # 3. data_presenca_carga preenchida
                    # 4. data_registro_di_duimp vazia
                    # ------------------------------------------
                    cancelamento_di = (
                        dados_di["cancelamento_de_processo"]
                        .astype("string")
                        .str.strip()
                    )
    
                    status_di = (
                        dados_di["currentPhase"]
                        .astype("string")
                        .str.strip()
                        .str.casefold()
                    )
    
                    presenca_di = pd.to_datetime(
                        dados_di["data_solicitacao_danfe"], errors="coerce", utc=True
                    ).dt.tz_convert("America/Sao_Paulo").dt.tz_localize(None)
    
                    # IS NULL no BigQuery: o campo não pode ter valor nenhum
                    registro_di = dados_di["data_recebimento_danfe"]
    
                    mascara_di = (
                        cancelamento_di.isin(["", "0"])
                        & status_di.notna()
                        & status_di.ne("conclusão")
                        & presenca_di.notna()
                        & registro_di.isna()
                    ).fillna(False)
    
                    dados_di = dados_di.loc[mascara_di].copy()
    
                    # Os LEFT JOINs repetem o mesmo processo em várias linhas.
                    # Aqui conta-se 1 linha por processo.
                    if "documentId" in dados_di.columns:
                        dados_di = dados_di.drop_duplicates(subset="documentId").copy()
    
                    presenca_di = presenca_di.loc[dados_di.index]
    
                    # ------------------------------------------
                    # FILTROS DE REFERÊNCIA
                    # ------------------------------------------
                    col_cliente_di, col_pibernat_di = st.columns(2)
    
                    with col_cliente_di:
                        filtro_cliente_di = st.multiselect(
                            "Referência Cliente",
                            sorted(
                                dados_di["referencia_cliente"]
                                .dropna().astype(str).unique().tolist()
                            ),
                            placeholder="Selecione uma referência",
                            key="filtro_cliente_recebimento_danfe"
                        )
    
                    with col_pibernat_di:
                        filtro_pibernat_di = st.multiselect(
                            "Referência Pibernat",
                            sorted(
                                dados_di["referencia_pibernat"]
                                .dropna().astype(str).unique().tolist()
                            ),
                            placeholder="Selecione uma referência",
                            key="filtro_pibernat_recebimento_danfe"
                        )
    
                    if filtro_cliente_di:
                        dados_di = dados_di.loc[
                            dados_di["referencia_cliente"].astype(str).isin(filtro_cliente_di)
                        ].copy()
    
                    if filtro_pibernat_di:
                        dados_di = dados_di.loc[
                            dados_di["referencia_pibernat"].astype(str).isin(filtro_pibernat_di)
                        ].copy()
    
                    # ------------------------------------------
                    # MÉTRICA: DIAS ÚTEIS (presença da carga -> hoje)
                    # ------------------------------------------
                    hoje_di = pd.Timestamp.now(tz="America/Sao_Paulo").date()
                    datas_di = presenca_di.reindex(dados_di.index).dt.date
    
                    if not dados_di.empty:
                        ano_min_di = min(min(datas_di).year, hoje_di.year)
                        ano_max_di = max(max(datas_di).year, hoje_di.year)
    
                        feriados_di = np.array(
                            [
                                np.datetime64(d, "D")
                                for d in feriados_nacionais(ano_min_di, ano_max_di)
                            ],
                            dtype="datetime64[D]"
                        )
    
                        dias_di = np.busday_count(
                            np.array(datas_di.tolist(), dtype="datetime64[D]"),
                            np.datetime64(hoje_di, "D"),
                            holidays=feriados_di
                        )
    
                        dados_di["Dias"] = pd.Series(
                            dias_di, index=dados_di.index, dtype="int64"
                        )
                    else:
                        dados_di["Dias"] = pd.Series(
                            dtype="int64", index=dados_di.index
                        )
    
                    # ------------------------------------------
                    # MÉTRICA: FAROL
                    # ------------------------------------------
                    dados_di["Farol"] = "DENTRO DO PRAZO"
                    dados_di.loc[dados_di["Dias"] == 2, "Farol"] = "ATENÇÃO"
                    dados_di.loc[dados_di["Dias"] == 3, "Farol"] = "ALERTA"
                    dados_di.loc[dados_di["Dias"] > 3, "Farol"] = "ATRASO"
    
                    # ------------------------------------------
                    # GRÁFICO + QUANTIDADES
                    # ------------------------------------------
                    ordem_di = ["DENTRO DO PRAZO", "ATENÇÃO", "ALERTA", "ATRASO"]
    
                    cores_di = {
                        "DENTRO DO PRAZO": "#22C55E",
                        "ATENÇÃO": "#FACC15",
                        "ALERTA": "#F97316",
                        "ATRASO": "#EF0000"
                    }
    
                    icones_di = {
                        "DENTRO DO PRAZO": "🟢",
                        "ATENÇÃO": "🟡",
                        "ALERTA": "🟠",
                        "ATRASO": "🔴"
                    }
    
                    contagem_di = (
                        dados_di["Farol"]
                        .value_counts()
                        .reindex(ordem_di, fill_value=0)
                    )
                    total_di = int(contagem_di.sum())
    
                    grafico_di, qtd_di, _ = st.columns([1.3, 1, 2])
    
                    with grafico_di:
                        if total_di:
                            ativos_di = contagem_di[contagem_di > 0]
    
                            fig_di = go.Figure(
                                go.Pie(
                                    labels=ativos_di.index.tolist(),
                                    values=ativos_di.values.tolist(),
                                    hole=0.6,
                                    sort=False,
                                    rotation=90,
                                    marker=dict(
                                        colors=[cores_di[n] for n in ativos_di.index]
                                    ),
                                    textinfo="percent",
                                    textposition="auto",
                                    hovertemplate=(
                                        "%{label}<br>Qtd: %{value}<br>"
                                        "%{percent}<extra></extra>"
                                    )
                                )
                            )
    
                            fig_di.update_layout(
                                title=dict(
                                    text="<b>Percentual</b>",
                                    x=0.5,
                                    y=0.98,
                                    xanchor="center",
                                    yanchor="top",
                                    font=dict(size=14)
                                ),
                                showlegend=False,
                                height=240,
                                margin=dict(t=60, b=10, l=30, r=30),
                                paper_bgcolor="rgba(0,0,0,0)",
                                plot_bgcolor="rgba(0,0,0,0)"
                            )
    
                            st.plotly_chart(
                                fig_di,
                                use_container_width=True,
                                key="grafico_recebimento_danfe"
                            )
                        else:
                            st.info("Nenhum registro de recebimento danfe pendente encontrado.")
    
                    with qtd_di:
                        st.markdown("**Qtd**")
                        st.markdown(f"## {total_di}")
    
                        for nome_di, qtd_farol_di in contagem_di.items():
                            if qtd_farol_di:
                                st.markdown(
                                    f"{icones_di[nome_di]} **{nome_di}: {qtd_farol_di}**"
                                )
    
                    # ------------------------------------------
                    # TABELA DETALHADA
                    # ------------------------------------------
                    colunas_di = [
                        "currentPhase",
                        "referencia_cliente",
                        "referencia_pibernat",
                        "responsavel",
                        "planta_do_importador",
                        "categoria",
                        "nome_do_exportador",
                        "modal",
                        "data_solicitacao_danfe",
                        "data_recebimento_danfe",
                        "Dias",
                        "Farol",
                        "obsDescricao"
                    ]
    
                    existentes_di = [c for c in colunas_di if c in dados_di.columns]
    
                    tabela_di = dados_di[existentes_di].copy().rename(columns={
                        "currentPhase": "Status",
                        "referencia_cliente": "Referência Cliente",
                        "referencia_pibernat": "Referência Pibernat",
                        "responsavel": "Responsável",
                        "planta_do_importador": "Planta",
                        "categoria": "Categoria",
                        "nome_do_exportador": "Exportador",
                        "modal": "Modal",
                        "solicitação_danfe": "Data Solicitação Danfe",
                        "data_recebimento_danfe": "Data Recebimento Danfe",
                        "obsDescricao": "Observação"
                    })
    
                    for coluna_di in ["Data Solicitação Danfe", "Data Recebimento Danfe"]:
                        if coluna_di in tabela_di.columns:
                            tabela_di[coluna_di] = (
                                pd.to_datetime(
                                    tabela_di[coluna_di], errors="coerce", utc=True
                                )
                                .dt.tz_convert("America/Sao_Paulo")
                                .dt.strftime("%d/%m/%Y")
                                .fillna("")
                            )
    
                    st.dataframe(
                        tabela_di.style.map(estilizar_farol, subset=["Farol"]),
                        use_container_width=True,
                        hide_index=True
                    )

                 # ==========================================
                 # MEDIÇÃO - CONTROLE DE PAGAMENTO ICMS
                 # ==========================================
                st.divider()
                st.markdown("### 📐 Medição: Controle de Pagamento ICMS")
                st.markdown("**⏱️ Instrução Prazo (dias úteis):**")
                st.markdown(
                    "🟢 Até 1 dia = **Dentro do Prazo**  |  🟡 2 dias = **Atenção**  |  "
                    "🟠 3 dias = **Alerta**  |  🔴 Mais de 3 dias = **Atraso**"
                )
    
                # Parte de dados_transito, que já tem aplicados os filtros da aba
                # (período de abertura, planta, categoria e responsável).
                dados_di = dados_aduaneira.copy()
    
                colunas_obrigatorias_di = [
                    "cancelamento_de_processo", "currentPhase", "data_comprovante_icms",
                    "exoneracao_icms", "data_receb_exoner_icms", "data_recebimento_danfe"
                ]
                faltantes_di = [
                    c for c in colunas_obrigatorias_di if c not in dados_di.columns
                ]
    
                if faltantes_di:
                    st.error("Colunas ausentes para esta medição: " + ", ".join(faltantes_di))
    
                else:
                    # ------------------------------------------
                    # REGRAS FIXAS - PAGAMENTO ICMS
                    # ------------------------------------------

                    cancelamento_di = (
                        dados_di["cancelamento_de_processo"]
                        .astype("string")
                        .str.strip()
                    )

                    status_di = (
                        dados_di["currentPhase"]
                        .astype("string")
                        .str.strip()
                        .str.casefold()
                    )

                    exoneracao_di = (
                        dados_di["exoneracao_icms"]
                        .astype("string")
                        .str.strip()
                        .str.casefold()
                    )

                    presenca_di = pd.to_datetime(
                        dados_di["data_recebimento_danfe"],
                        errors="coerce",
                        utc=True
                    ).dt.tz_convert("America/Sao_Paulo").dt.tz_localize(None)

                    # REGRA 1 - COM EXONERAÇÃO
                    regra_sim_di = (
                        exoneracao_di.eq("sim")
                        & dados_di["data_receb_exoner_icms"].isna()
                    )

                    # REGRA 2 - SEM EXONERAÇÃO
                    regra_nao_di = (
                        exoneracao_di.eq("não")
                        & dados_di["data_comprovante_icms"].isna()
                    )

                    # MÁSCARA FINAL
                    mascara_di = (
                        cancelamento_di.isin(["", "0"])
                        & status_di.notna()
                        & status_di.ne("conclusão")
                        & presenca_di.notna()
                        & (regra_sim_di | regra_nao_di)
                    ).fillna(False)

                    dados_di = dados_di.loc[mascara_di].copy()
    
                    # Os LEFT JOINs repetem o mesmo processo em várias linhas.
                    # Aqui conta-se 1 linha por processo.
                    if "documentId" in dados_di.columns:
                        dados_di = dados_di.drop_duplicates(subset="documentId").copy()
    
                    presenca_di = presenca_di.loc[dados_di.index]
    
                    # ------------------------------------------
                    # FILTROS DE REFERÊNCIA
                    # ------------------------------------------
                    col_cliente_di, col_pibernat_di = st.columns(2)
    
                    with col_cliente_di:
                        filtro_cliente_di = st.multiselect(
                            "Referência Cliente",
                            sorted(
                                dados_di["referencia_cliente"]
                                .dropna().astype(str).unique().tolist()
                            ),
                            placeholder="Selecione uma referência",
                            key="filtro_cliente_pagamento_ICMS"
                        )
    
                    with col_pibernat_di:
                        filtro_pibernat_di = st.multiselect(
                            "Referência Pibernat",
                            sorted(
                                dados_di["referencia_pibernat"]
                                .dropna().astype(str).unique().tolist()
                            ),
                            placeholder="Selecione uma referência",
                            key="filtro_pibernat_pagamento_ICMS"
                        )
    
                    if filtro_cliente_di:
                        dados_di = dados_di.loc[
                            dados_di["referencia_cliente"].astype(str).isin(filtro_cliente_di)
                        ].copy()
    
                    if filtro_pibernat_di:
                        dados_di = dados_di.loc[
                            dados_di["referencia_pibernat"].astype(str).isin(filtro_pibernat_di)
                        ].copy()
    
                    # ------------------------------------------
                    # MÉTRICA: DIAS ÚTEIS (presença da carga -> hoje)
                    # ------------------------------------------
                    hoje_di = pd.Timestamp.now(tz="America/Sao_Paulo").date()
                    datas_di = presenca_di.reindex(dados_di.index).dt.date
    
                    if not dados_di.empty:
                        ano_min_di = min(min(datas_di).year, hoje_di.year)
                        ano_max_di = max(max(datas_di).year, hoje_di.year)
    
                        feriados_di = np.array(
                            [
                                np.datetime64(d, "D")
                                for d in feriados_nacionais(ano_min_di, ano_max_di)
                            ],
                            dtype="datetime64[D]"
                        )
    
                        dias_di = np.busday_count(
                            np.array(datas_di.tolist(), dtype="datetime64[D]"),
                            np.datetime64(hoje_di, "D"),
                            holidays=feriados_di
                        )
    
                        dados_di["Dias"] = pd.Series(
                            dias_di, index=dados_di.index, dtype="int64"
                        )
                    else:
                        dados_di["Dias"] = pd.Series(
                            dtype="int64", index=dados_di.index
                        )
    
                    # ------------------------------------------
                    # MÉTRICA: FAROL
                    # ------------------------------------------
                    dados_di["Farol"] = "DENTRO DO PRAZO"
                    dados_di.loc[dados_di["Dias"] == 2, "Farol"] = "ATENÇÃO"
                    dados_di.loc[dados_di["Dias"] == 3, "Farol"] = "ALERTA"
                    dados_di.loc[dados_di["Dias"] > 3, "Farol"] = "ATRASO"
    
                    # ------------------------------------------
                    # GRÁFICO + QUANTIDADES
                    # ------------------------------------------
                    ordem_di = ["DENTRO DO PRAZO", "ATENÇÃO", "ALERTA", "ATRASO"]
    
                    cores_di = {
                        "DENTRO DO PRAZO": "#22C55E",
                        "ATENÇÃO": "#FACC15",
                        "ALERTA": "#F97316",
                        "ATRASO": "#EF0000"
                    }
    
                    icones_di = {
                        "DENTRO DO PRAZO": "🟢",
                        "ATENÇÃO": "🟡",
                        "ALERTA": "🟠",
                        "ATRASO": "🔴"
                    }
    
                    contagem_di = (
                        dados_di["Farol"]
                        .value_counts()
                        .reindex(ordem_di, fill_value=0)
                    )
                    total_di = int(contagem_di.sum())
    
                    grafico_di, qtd_di, _ = st.columns([1.3, 1, 2])
    
                    with grafico_di:
                        if total_di:
                            ativos_di = contagem_di[contagem_di > 0]
    
                            fig_di = go.Figure(
                                go.Pie(
                                    labels=ativos_di.index.tolist(),
                                    values=ativos_di.values.tolist(),
                                    hole=0.6,
                                    sort=False,
                                    rotation=90,
                                    marker=dict(
                                        colors=[cores_di[n] for n in ativos_di.index]
                                    ),
                                    textinfo="percent",
                                    textposition="auto",
                                    hovertemplate=(
                                        "%{label}<br>Qtd: %{value}<br>"
                                        "%{percent}<extra></extra>"
                                    )
                                )
                            )
    
                            fig_di.update_layout(
                                title=dict(
                                    text="<b>Percentual</b>",
                                    x=0.5,
                                    y=0.98,
                                    xanchor="center",
                                    yanchor="top",
                                    font=dict(size=14)
                                ),
                                showlegend=False,
                                height=240,
                                margin=dict(t=60, b=10, l=30, r=30),
                                paper_bgcolor="rgba(0,0,0,0)",
                                plot_bgcolor="rgba(0,0,0,0)"
                            )
    
                            st.plotly_chart(
                                fig_di,
                                use_container_width=True,
                                key="grafico_pagamento_ICMS"
                            )
                        else:
                            st.info("Nenhum registro de recebimento danfe pendente encontrado.")
    
                    with qtd_di:
                        st.markdown("**Qtd**")
                        st.markdown(f"## {total_di}")
    
                        for nome_di, qtd_farol_di in contagem_di.items():
                            if qtd_farol_di:
                                st.markdown(
                                    f"{icones_di[nome_di]} **{nome_di}: {qtd_farol_di}**"
                                )
    
                    # ------------------------------------------
                    # TABELA DETALHADA
                    # ------------------------------------------
                    colunas_di = [
                        "currentPhase",
                        "referencia_cliente",
                        "referencia_pibernat",
                        "responsavel",
                        "planta_do_importador",
                        "categoria",
                        "nome_do_exportador",
                        "modal",
                        "exoneracao_icms",
                        "data_recebimento_danfe",
                        "data_receb_exoner_icms",
                        "data_comprovante_icms",
                        "Dias",
                        "Farol",
                        "obsDescricao"
                    ]
    
                    existentes_di = [c for c in colunas_di if c in dados_di.columns]
    
                    tabela_di = dados_di[existentes_di].copy().rename(columns={
                        "currentPhase": "Status",
                        "referencia_cliente": "Referência Cliente",
                        "referencia_pibernat": "Referência Pibernat",
                        "responsavel": "Responsável",
                        "planta_do_importador": "Planta",
                        "categoria": "Categoria",
                        "nome_do_exportador": "Exportador",
                        "modal": "Modal",
                        "exoneracao_icms": "Exoneração ICMS",
                        "data_recebimento_danfe": "Data Recebimento DANFE",
                        "data_receb_exoner_icms": "Data Recebimento Exoneração ICMS",
                        "data_comprovante_icms": "Data Comprovante ICMS",
                        "obsDescricao": "Observação"
                    })
    
                    for coluna_di in [
                        "Data Recebimento DANFE",
                        "Data Recebimento Exoneração ICMS",
                        "Data Comprovante ICMS"
                    ]:
                        if coluna_di in tabela_di.columns:
                            tabela_di[coluna_di] = (
                                pd.to_datetime(
                                    tabela_di[coluna_di],
                                    errors="coerce",
                                    utc=True
                                )
                                .dt.tz_convert("America/Sao_Paulo")
                                .dt.strftime("%d/%m/%Y")
                                .fillna("")
                            )
    
                    st.dataframe(
                        tabela_di.style.map(estilizar_farol, subset=["Farol"]),
                        use_container_width=True,
                        hide_index=True
                    )

                    


                        
    # ==========================================
    # NONA DIVISÃO - ENTREGA DE CARGA
    # ==========================================

    with aba_entrega_carga:

        dados_entrega_carga = df.copy()

        col1, col2, col3, col4 = st.columns(4)

        # ==========================================
        # FILTRO DE PERÍODO
        # ==========================================

        with col1:

            st.markdown("**Período de abertura**")

            data_inicial_entrega = st.date_input(
                "Data inicial",
                value=None,
                format="DD/MM/YYYY",
                key="data_inicial_entrega_carga"
            )

            data_final_entrega = st.date_input(
                "Data final",
                value=None,
                format="DD/MM/YYYY",
                key="data_final_entrega_carga"
            )

            if (
                data_inicial_entrega is not None
                and data_final_entrega is not None
            ):

                if data_inicial_entrega <= data_final_entrega:

                    dados_entrega_carga["data_abertura"] = pd.to_datetime(
                        dados_entrega_carga["data_abertura"],
                        errors="coerce"
                    )

                    dados_entrega_carga = dados_entrega_carga[
                        dados_entrega_carga["data_abertura"].dt.date.between(
                            data_inicial_entrega,
                            data_final_entrega
                        )
                    ].copy()

                else:
                    st.warning(
                        "A data inicial não pode ser maior que a data final."
                    )

        # ==========================================
        # FILTRO DE PLANTA
        # ==========================================

        with col2:

            st.markdown("**Planta**")

            if "planta_do_importador" in dados_entrega_carga.columns:

                plantas_entrega = sorted(
                    dados_entrega_carga["planta_do_importador"]
                    .dropna()
                    .astype(str)
                    .unique()
                )

                planta_entrega = st.multiselect(
                    "Selecione a planta",
                    plantas_entrega,
                    key="filtro_planta_entrega_carga",
                    label_visibility="collapsed"
                )

                if planta_entrega:

                    dados_entrega_carga = dados_entrega_carga[
                        dados_entrega_carga["planta_do_importador"]
                        .astype(str)
                        .isin(planta_entrega)
                    ].copy()

            else:
                st.warning("Campo planta não encontrado.")

        # ==========================================
        # FILTRO DE CATEGORIA
        # ==========================================

        with col3:

            st.markdown("**Categoria**")

            if "categoria" in dados_entrega_carga.columns:

                categorias_entrega = sorted(
                    dados_entrega_carga["categoria"]
                    .dropna()
                    .astype(str)
                    .unique()
                )

                categoria_entrega = st.multiselect(
                    "Selecione a categoria",
                    categorias_entrega,
                    key="filtro_categoria_entrega_carga",
                    label_visibility="collapsed"
                )

                if categoria_entrega:

                    dados_entrega_carga = dados_entrega_carga[
                        dados_entrega_carga["categoria"]
                        .astype(str)
                        .isin(categoria_entrega)
                    ].copy()

            else:
                st.warning("Campo categoria não encontrado.")

        # ==========================================
        # FILTRO DE RESPONSÁVEL
        # ==========================================

        with col4:

            st.markdown("**Responsável**")

            if "responsavel" in dados_entrega_carga.columns:

                responsaveis_entrega = sorted(
                    dados_entrega_carga["responsavel"]
                    .dropna()
                    .astype(str)
                    .unique()
                )

                responsavel_entrega = st.multiselect(
                    "Selecione o responsável",
                    responsaveis_entrega,
                    key="filtro_responsavel_entrega_carga",
                    label_visibility="collapsed"
                )

                if responsavel_entrega:

                    dados_entrega_carga = dados_entrega_carga[
                        dados_entrega_carga["responsavel"]
                        .astype(str)
                        .isin(responsavel_entrega)
                    ].copy()

            else:
                st.warning("Campo responsável não encontrado.")

        st.divider()
            # ==========================================
            # MEDIÇÃO - CONTROLE DE LIBERAÇÃO ZONA PRIMÁRIA
            # (colar dentro de "with aba_transito:", logo depois do bloco
            #  Controle de Registro DI / DUIMP, com este mesmo recuo)
            # ==========================================
        st.divider()
        st.markdown("### 📐 Medição: Controle de Liberação Zona Primária")
        st.markdown("**⏱️ Instrução Prazo (dias úteis):**")
        st.markdown(
            "🟢 Até 1 dia = **Dentro do Prazo**  |  🟡 2 dias = **Atenção**  |  "
            "🟠 3 dias = **Alerta**  |  🔴 Mais de 3 dias = **Atraso**"
        )

        # Parte de dados_transito, que já tem aplicados os filtros da aba
        # (período de abertura, planta, categoria e responsável).
        dados_zp = dados_transito.copy()

        colunas_obrigatorias_zp = [
            "cancelamento_de_processo", "currentPhase",
            "data_liberacao_carga", "data_receb_exoner_icms",
            "data_comprovante_icms"
        ]
        faltantes_zp = [
            c for c in colunas_obrigatorias_zp if c not in dados_zp.columns
        ]

        if faltantes_zp:
            st.error("Colunas ausentes para esta medição: " + ", ".join(faltantes_zp))

        else:
            # ------------------------------------------
            # REGRAS FIXAS
            # 1. Cancelamento vazio ou "0"
            # 2. Excluir currentPhase = Conclusão
            # 3. data_liberacao_carga vazia
            # 4. data_receb_exoner_icms preenchida
            #    OU data_comprovante_icms preenchida
            # ------------------------------------------
            cancelamento_zp = (
                dados_zp["cancelamento_de_processo"]
                .astype("string")
                .str.strip()
            )

            status_zp = (
                dados_zp["currentPhase"]
                .astype("string")
                .str.strip()
                .str.casefold()
            )

            exoneracao_zp = pd.to_datetime(
                dados_zp["data_receb_exoner_icms"], errors="coerce", utc=True
            ).dt.tz_convert("America/Sao_Paulo").dt.tz_localize(None)

            comprovante_zp = pd.to_datetime(
                dados_zp["data_comprovante_icms"], errors="coerce", utc=True
            ).dt.tz_convert("America/Sao_Paulo").dt.tz_localize(None)

            # IS NULL no BigQuery: o campo não pode ter valor nenhum
            liberacao_zp = dados_zp["data_liberacao_carga"]

            mascara_zp = (
                cancelamento_zp.isin(["", "0"])
                & status_zp.notna()
                & status_zp.ne("conclusão")
                & liberacao_zp.isna()
                & (exoneracao_zp.notna() | comprovante_zp.notna())
            ).fillna(False)

            dados_zp = dados_zp.loc[mascara_zp].copy()

            # Os LEFT JOINs repetem o mesmo processo em várias linhas.
            # Aqui conta-se 1 linha por processo.
            if "documentId" in dados_zp.columns:
                dados_zp = dados_zp.drop_duplicates(subset="documentId").copy()

            # Data base dos dias: a mais antiga entre exoneração e comprovante
            # (quando a pendência de liberação começou).
            base_zp = pd.concat(
                [
                    exoneracao_zp.loc[dados_zp.index],
                    comprovante_zp.loc[dados_zp.index]
                ],
                axis=1
            ).min(axis=1)

            # ------------------------------------------
            # FILTROS DE REFERÊNCIA
            # ------------------------------------------
            col_cliente_zp, col_pibernat_zp = st.columns(2)

            with col_cliente_zp:
                filtro_cliente_zp = st.multiselect(
                    "Referência Cliente",
                    sorted(
                        dados_zp["referencia_cliente"]
                        .dropna().astype(str).unique().tolist()
                    ),
                    placeholder="Selecione uma referência",
                    key="filtro_cliente_liberacao_zona_primaria"
                )

            with col_pibernat_zp:
                filtro_pibernat_zp = st.multiselect(
                    "Referência Pibernat",
                    sorted(
                        dados_zp["referencia_pibernat"]
                        .dropna().astype(str).unique().tolist()
                    ),
                    placeholder="Selecione uma referência",
                    key="filtro_pibernat_liberacao_zona_primaria"
                )

            if filtro_cliente_zp:
                dados_zp = dados_zp.loc[
                    dados_zp["referencia_cliente"].astype(str).isin(filtro_cliente_zp)
                ].copy()

            if filtro_pibernat_zp:
                dados_zp = dados_zp.loc[
                    dados_zp["referencia_pibernat"].astype(str).isin(filtro_pibernat_zp)
                ].copy()

            # ------------------------------------------
            # MÉTRICA: DIAS ÚTEIS (data base -> hoje)
            # ------------------------------------------
            hoje_zp = pd.Timestamp.now(tz="America/Sao_Paulo").date()
            datas_zp = base_zp.reindex(dados_zp.index).dt.date

            if not dados_zp.empty:
                ano_min_zp = min(min(datas_zp).year, hoje_zp.year)
                ano_max_zp = max(max(datas_zp).year, hoje_zp.year)

                feriados_zp = np.array(
                    [
                        np.datetime64(d, "D")
                        for d in feriados_nacionais(ano_min_zp, ano_max_zp)
                    ],
                    dtype="datetime64[D]"
                )

                dias_zp = np.busday_count(
                    np.array(datas_zp.tolist(), dtype="datetime64[D]"),
                    np.datetime64(hoje_zp, "D"),
                    holidays=feriados_zp
                )

                dados_zp["Dias"] = pd.Series(
                    dias_zp, index=dados_zp.index, dtype="int64"
                )
            else:
                dados_zp["Dias"] = pd.Series(
                    dtype="int64", index=dados_zp.index
                )

            # ------------------------------------------
            # MÉTRICA: FAROL
            # ------------------------------------------
            dados_zp["Farol"] = "DENTRO DO PRAZO"
            dados_zp.loc[dados_zp["Dias"] == 2, "Farol"] = "ATENÇÃO"
            dados_zp.loc[dados_zp["Dias"] == 3, "Farol"] = "ALERTA"
            dados_zp.loc[dados_zp["Dias"] > 3, "Farol"] = "ATRASO"

            # ------------------------------------------
            # GRÁFICO + QUANTIDADES
            # ------------------------------------------
            ordem_zp = ["DENTRO DO PRAZO", "ATENÇÃO", "ALERTA", "ATRASO"]

            cores_zp = {
                "DENTRO DO PRAZO": "#22C55E",
                "ATENÇÃO": "#FACC15",
                "ALERTA": "#F97316",
                "ATRASO": "#EF0000"
            }

            icones_zp = {
                "DENTRO DO PRAZO": "🟢",
                "ATENÇÃO": "🟡",
                "ALERTA": "🟠",
                "ATRASO": "🔴"
            }

            contagem_zp = (
                dados_zp["Farol"]
                .value_counts()
                .reindex(ordem_zp, fill_value=0)
            )
            total_zp = int(contagem_zp.sum())

            grafico_zp, qtd_zp, _ = st.columns([1.3, 1, 2])

            with grafico_zp:
                if total_zp:
                    ativos_zp = contagem_zp[contagem_zp > 0]

                    fig_zp = go.Figure(
                        go.Pie(
                            labels=ativos_zp.index.tolist(),
                            values=ativos_zp.values.tolist(),
                            hole=0.6,
                            sort=False,
                            rotation=90,
                            marker=dict(
                                colors=[cores_zp[n] for n in ativos_zp.index]
                            ),
                            textinfo="percent",
                            textposition="auto",
                            hovertemplate=(
                                "%{label}<br>Qtd: %{value}<br>"
                                "%{percent}<extra></extra>"
                            )
                        )
                    )

                    fig_zp.update_layout(
                        title=dict(
                            text="<b>Percentual</b>",
                            x=0.5,
                            y=0.98,
                            xanchor="center",
                            yanchor="top",
                            font=dict(size=14)
                        ),
                        showlegend=False,
                        height=240,
                        margin=dict(t=60, b=10, l=30, r=30),
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)"
                    )

                    st.plotly_chart(
                        fig_zp,
                        use_container_width=True,
                        key="grafico_liberacao_zona_primaria"
                    )
                else:
                    st.info("Nenhuma liberação de zona primária pendente encontrada.")

            with qtd_zp:
                st.markdown("**Qtd**")
                st.markdown(f"## {total_zp}")

                for nome_zp, qtd_farol_zp in contagem_zp.items():
                    if qtd_farol_zp:
                        st.markdown(
                            f"{icones_zp[nome_zp]} **{nome_zp}: {qtd_farol_zp}**"
                        )

            # ------------------------------------------
            # TABELA DETALHADA
            # ------------------------------------------
            colunas_zp = [
                "currentPhase",
                "referencia_cliente",
                "referencia_pibernat",
                "responsavel",
                "planta_do_importador",
                "categoria",
                "nome_do_exportador",
                "modal",
                "data_receb_exoner_icms",
                "data_comprovante_icms",
                "data_liberacao_carga",
                "Dias",
                "Farol",
                "obsDescricao"
            ]

            existentes_zp = [c for c in colunas_zp if c in dados_zp.columns]

            tabela_zp = dados_zp[existentes_zp].copy().rename(columns={
                "currentPhase": "Status",
                "referencia_cliente": "Referência Cliente",
                "referencia_pibernat": "Referência Pibernat",
                "responsavel": "Responsável",
                "planta_do_importador": "Planta",
                "categoria": "Categoria",
                "nome_do_exportador": "Exportador",
                "modal": "Modal",
                "data_receb_exoner_icms": "Data Recebimento Exoneração ICMS",
                "data_comprovante_icms": "Data Comprovante ICMS",
                "data_liberacao_carga": "Data Liberação Carga",
                "obsDescricao": "Observação"
            })

            for coluna_zp in [
                "Data Recebimento Exoneração ICMS",
                "Data Comprovante ICMS",
                "Data Liberação Carga"
            ]:
                if coluna_zp in tabela_zp.columns:
                    tabela_zp[coluna_zp] = (
                        pd.to_datetime(
                            tabela_zp[coluna_zp], errors="coerce", utc=True
                        )
                        .dt.tz_convert("America/Sao_Paulo")
                        .dt.strftime("%d/%m/%Y")
                        .fillna("")
                    )

            st.dataframe(
                tabela_zp.style.map(estilizar_farol, subset=["Farol"]),
                use_container_width=True,
                hide_index=True
            )


            # ==========================================
            # MEDIÇÃO - CONTROLE DE ENTREGA NA PLANTA
            # (colar dentro de "with aba_desova:", logo depois do
            #  st.write("Total de registros após os filtros:", ...), com este recuo)
            # ==========================================
            st.divider()
            st.markdown("### 📐 Medição: Controle de Entrega na Planta")
            st.markdown("**⏱️ Instrução Prazo (dias úteis):**")
            st.markdown(
                "🟢 Até 1 dia = **Dentro do Prazo**  |  🟡 2 dias = **Atenção**  |  "
                "🟠 3 dias = **Alerta**  |  🔴 Mais de 3 dias = **Atraso**"
            )

            # Parte de dados_desova, que já tem aplicados os filtros da aba
            # (período de abertura, planta, categoria e responsável).
            dados_ep = dados_desova.copy()

            colunas_obrigatorias_ep = [
                "cancelamento_de_processo", "currentPhase",
                "data_liberacao_carga", "cntrEntregaPlanta"
            ]
            faltantes_ep = [
                c for c in colunas_obrigatorias_ep if c not in dados_ep.columns
            ]

            if faltantes_ep:
                st.error("Colunas ausentes para esta medição: " + ", ".join(faltantes_ep))

            else:
                # ------------------------------------------
                # REGRAS FIXAS
                # 1. Cancelamento vazio ou "0"
                # 2. Excluir currentPhase = Conclusão
                # 3. data_liberacao_carga preenchida
                # 4. cntrEntregaPlanta vazio
                # ------------------------------------------
                cancelamento_ep = (
                    dados_ep["cancelamento_de_processo"]
                    .astype("string")
                    .str.strip()
                )

                status_ep = (
                    dados_ep["currentPhase"]
                    .astype("string")
                    .str.strip()
                    .str.casefold()
                )

                liberacao_ep = pd.to_datetime(
                    dados_ep["data_liberacao_carga"], errors="coerce", utc=True
                ).dt.tz_convert("America/Sao_Paulo").dt.tz_localize(None)

                # IS NULL no BigQuery: o campo não pode ter valor nenhum
                entrega_ep = dados_ep["cntrEntregaPlanta"]

                mascara_ep = (
                    cancelamento_ep.isin(["", "0"])
                    & status_ep.notna()
                    & status_ep.ne("conclusão")
                    & status_ep.ne("prontidão")
                    & liberacao_ep.notna()
                    & entrega_ep.isna()
                ).fillna(False)

                dados_ep = dados_ep.loc[mascara_ep].copy()

                # Um processo pode ter vários containers (várias linhas).
                # Se algum container está sem entrega, o processo aparece 1 vez.
                if "documentId" in dados_ep.columns:
                    dados_ep = dados_ep.drop_duplicates(subset="documentId").copy()

                liberacao_ep = liberacao_ep.loc[dados_ep.index]

                # ------------------------------------------
                # FILTROS DE REFERÊNCIA
                # ------------------------------------------
                col_cliente_ep, col_pibernat_ep = st.columns(2)

                with col_cliente_ep:
                    filtro_cliente_ep = st.multiselect(
                        "Referência Cliente",
                        sorted(
                            dados_ep["referencia_cliente"]
                            .dropna().astype(str).unique().tolist()
                        ),
                        placeholder="Selecione uma referência",
                        key="filtro_cliente_entrega_planta"
                    )

                with col_pibernat_ep:
                    filtro_pibernat_ep = st.multiselect(
                        "Referência Pibernat",
                        sorted(
                            dados_ep["referencia_pibernat"]
                            .dropna().astype(str).unique().tolist()
                        ),
                        placeholder="Selecione uma referência",
                        key="filtro_pibernat_entrega_planta"
                    )

                if filtro_cliente_ep:
                    dados_ep = dados_ep.loc[
                        dados_ep["referencia_cliente"].astype(str).isin(filtro_cliente_ep)
                    ].copy()

                if filtro_pibernat_ep:
                    dados_ep = dados_ep.loc[
                        dados_ep["referencia_pibernat"].astype(str).isin(filtro_pibernat_ep)
                    ].copy()

                # ------------------------------------------
                # MÉTRICA: DIAS ÚTEIS (liberação da carga -> hoje)
                # ------------------------------------------
                hoje_ep = pd.Timestamp.now(tz="America/Sao_Paulo").date()
                datas_ep = liberacao_ep.reindex(dados_ep.index).dt.date

                if not dados_ep.empty:
                    ano_min_ep = min(min(datas_ep).year, hoje_ep.year)
                    ano_max_ep = max(max(datas_ep).year, hoje_ep.year)

                    feriados_ep = np.array(
                        [
                            np.datetime64(d, "D")
                            for d in feriados_nacionais(ano_min_ep, ano_max_ep)
                        ],
                        dtype="datetime64[D]"
                    )

                    dias_ep = np.busday_count(
                        np.array(datas_ep.tolist(), dtype="datetime64[D]"),
                        np.datetime64(hoje_ep, "D"),
                        holidays=feriados_ep
                    )

                    dados_ep["Dias"] = pd.Series(
                        dias_ep, index=dados_ep.index, dtype="int64"
                    )
                else:
                    dados_ep["Dias"] = pd.Series(
                        dtype="int64", index=dados_ep.index
                    )

                # ------------------------------------------
                # MÉTRICA: FAROL
                # ------------------------------------------
                dados_ep["Farol"] = "DENTRO DO PRAZO"
                dados_ep.loc[dados_ep["Dias"] == 2, "Farol"] = "ATENÇÃO"
                dados_ep.loc[dados_ep["Dias"] == 3, "Farol"] = "ALERTA"
                dados_ep.loc[dados_ep["Dias"] > 3, "Farol"] = "ATRASO"

                # ------------------------------------------
                # GRÁFICO + QUANTIDADES
                # ------------------------------------------
                ordem_ep = ["DENTRO DO PRAZO", "ATENÇÃO", "ALERTA", "ATRASO"]

                cores_ep = {
                    "DENTRO DO PRAZO": "#22C55E",
                    "ATENÇÃO": "#FACC15",
                    "ALERTA": "#F97316",
                    "ATRASO": "#EF0000"
                }

                icones_ep = {
                    "DENTRO DO PRAZO": "🟢",
                    "ATENÇÃO": "🟡",
                    "ALERTA": "🟠",
                    "ATRASO": "🔴"
                }

                contagem_ep = (
                    dados_ep["Farol"]
                    .value_counts()
                    .reindex(ordem_ep, fill_value=0)
                )
                total_ep = int(contagem_ep.sum())

                grafico_ep, qtd_ep, _ = st.columns([1.3, 1, 2])

                with grafico_ep:
                    if total_ep:
                        ativos_ep = contagem_ep[contagem_ep > 0]

                        fig_ep = go.Figure(
                            go.Pie(
                                labels=ativos_ep.index.tolist(),
                                values=ativos_ep.values.tolist(),
                                hole=0.6,
                                sort=False,
                                rotation=90,
                                marker=dict(
                                    colors=[cores_ep[n] for n in ativos_ep.index]
                                ),
                                textinfo="percent",
                                textposition="auto",
                                hovertemplate=(
                                    "%{label}<br>Qtd: %{value}<br>"
                                    "%{percent}<extra></extra>"
                                )
                            )
                        )

                        fig_ep.update_layout(
                            title=dict(
                                text="<b>Percentual</b>",
                                x=0.5,
                                y=0.98,
                                xanchor="center",
                                yanchor="top",
                                font=dict(size=14)
                            ),
                            showlegend=False,
                            height=240,
                            margin=dict(t=60, b=10, l=30, r=30),
                            paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(0,0,0,0)"
                        )

                        st.plotly_chart(
                            fig_ep,
                            use_container_width=True,
                            key="grafico_entrega_planta"
                        )
                    else:
                        st.info("Nenhuma entrega na planta pendente encontrada.")

                with qtd_ep:
                    st.markdown("**Qtd**")
                    st.markdown(f"## {total_ep}")

                    for nome_ep, qtd_farol_ep in contagem_ep.items():
                        if qtd_farol_ep:
                            st.markdown(
                                f"{icones_ep[nome_ep]} **{nome_ep}: {qtd_farol_ep}**"
                            )

                # ------------------------------------------
                # TABELA DETALHADA
                # ------------------------------------------
                colunas_ep = [
                    "currentPhase",
                    "referencia_cliente",
                    "referencia_pibernat",
                    "responsavel",
                    "planta_do_importador",
                    "categoria",
                    "nome_do_exportador",
                    "modal",
                    "data_liberacao_carga",
                    "data_coleta_carga",
                    "local_entrega",
                    "cntrEntregaPlanta",
                    "Dias",
                    "Farol",    
                    "obsDescricao"
                ]

                existentes_ep = [c for c in colunas_ep if c in dados_ep.columns]

                tabela_ep = dados_ep[existentes_ep].copy().rename(columns={
                    "currentPhase": "Status",
                    "referencia_cliente": "Referência Cliente",
                    "referencia_pibernat": "Referência Pibernat",
                    "responsavel": "Responsável",
                    "planta_do_importador": "Planta",
                    "categoria": "Categoria",
                    "nome_do_exportador": "Exportador",
                    "modal": "Modal",
                    "data_liberacao_carga": "Data Liberação Carga",
                    "data_coleta_carga": "Data Coleta Carga",
                    "local_entrega": "Local de Coleta",
                    "cntrEntregaPlanta": "Entrega na Planta",
                    "obsDescricao": "Observação"
                })

                for coluna_ep in ["Data Liberação Carga", "Entrega na Planta"]:
                    if coluna_ep in tabela_ep.columns:
                        tabela_ep[coluna_ep] = (
                            pd.to_datetime(
                                tabela_ep[coluna_ep], errors="coerce", utc=True
                            )
                            .dt.tz_convert("America/Sao_Paulo")
                            .dt.strftime("%d/%m/%Y")
                            .fillna("")
                        )

                st.dataframe(
                    tabela_ep.style.map(estilizar_farol, subset=["Farol"]),
                    use_container_width=True,
                    hide_index=True
                )


                # ==========================================
            # MEDIÇÃO - CONTROLE DE DEVOLUÇÃO DE EQUIPAMENTO
            # (colar dentro de "with aba_desova:", logo depois do bloco
            #  Controle de Entrega na Planta, com este mesmo recuo)
            # ==========================================
            st.divider()
            st.markdown("### 📐 Medição: Controle de Devolução de Equipamento")
            st.markdown("**⏱️ Instrução Prazo (dias corridos após a Data Limite Devolução):**")
            st.markdown(
                "🟢 Até 1 dia = **Dentro do Prazo**  |  🟡 2 dias = **Atenção**  |  "
                "🟠 3 dias = **Alerta**  |  🔴 Mais de 3 dias = **Atraso**"
            )

            # Parte de dados_desova, que já tem aplicados os filtros da aba
            # (período de abertura, planta, categoria e responsável).
            dados_dev = dados_desova.copy()

            colunas_obrigatorias_dev = [
                "cancelamento_de_processo", "currentPhase", "tipo_estufagem",
                "data_efetiva_chegada", "free_time_demurrage", "cntrDevolucao"
            ]
            faltantes_dev = [
                c for c in colunas_obrigatorias_dev if c not in dados_dev.columns
            ]

            if faltantes_dev:
                st.error("Colunas ausentes para esta medição: " + ", ".join(faltantes_dev))

            else:
                # ------------------------------------------
                # REGRAS FIXAS
                # 1. Cancelamento vazio ou "0"
                # 2. Excluir currentPhase = Conclusão
                # 3. tipo_estufagem = "FCL"
                # 4. data_efetiva_chegada e free_time_demurrage preenchidos
                # 5. Excluir cntrDevolucao nulo
                # ------------------------------------------
                cancelamento_dev = (
                    dados_dev["cancelamento_de_processo"]
                    .astype("string")
                    .str.strip()
                )

                status_dev = (
                    dados_dev["currentPhase"]
                    .astype("string")
                    .str.strip()
                    .str.casefold()
                )

                estufagem_dev = (
                    dados_dev["tipo_estufagem"]
                    .astype("string")
                    .str.strip()
                    .str.upper()
                )

                chegada_dev = pd.to_datetime(
                    dados_dev["data_efetiva_chegada"], errors="coerce", utc=True
                ).dt.tz_convert("America/Sao_Paulo").dt.tz_localize(None)

                free_time_dev = pd.to_numeric(
                    dados_dev["free_time_demurrage"], errors="coerce"
                )

                mascara_dev = (
                    cancelamento_dev.isin(["", "0"])
                    & status_dev.notna()
                    & status_dev.ne("conclusão")
                    & (estufagem_dev == "FCL")
                    & chegada_dev.notna()
                    & free_time_dev.notna()
                    & dados_dev["cntrDevolucao"].notna()
                ).fillna(False)

                dados_dev = dados_dev.loc[mascara_dev].copy()
                chegada_dev = chegada_dev.loc[dados_dev.index]
                free_time_dev = free_time_dev.loc[dados_dev.index]

                # ------------------------------------------
                # DATA LIMITE DEVOLUÇÃO
                # = DATETIME_ADD(data_efetiva_chegada,
                #                INTERVAL free_time_demurrage - 1 DAY)
                # ------------------------------------------
                dados_dev["Data Limite Devolução"] = (
                    chegada_dev + pd.to_timedelta(free_time_dev - 1, unit="D")
                )

                # Cada container é uma linha. Mantém 1 linha por processo + valor
                # de devolução, removendo só as repetições dos outros JOINs.
                chaves_dev = [
                    c for c in ["documentId", "cntrDevolucao"]
                    if c in dados_dev.columns
                ]
                if chaves_dev:
                    dados_dev = dados_dev.drop_duplicates(subset=chaves_dev).copy()

                # ------------------------------------------
                # FILTROS DE REFERÊNCIA
                # ------------------------------------------
                col_cliente_dev, col_pibernat_dev = st.columns(2)

                with col_cliente_dev:
                    filtro_cliente_dev = st.multiselect(
                        "Referência Cliente",
                        sorted(
                            dados_dev["referencia_cliente"]
                            .dropna().astype(str).unique().tolist()
                        ),
                        placeholder="Selecione uma referência",
                        key="filtro_cliente_devolucao_equipamento"
                    )

                with col_pibernat_dev:
                    filtro_pibernat_dev = st.multiselect(
                        "Referência Pibernat",
                        sorted(
                            dados_dev["referencia_pibernat"]
                            .dropna().astype(str).unique().tolist()
                        ),
                        placeholder="Selecione uma referência",
                        key="filtro_pibernat_devolucao_equipamento"
                    )

                if filtro_cliente_dev:
                    dados_dev = dados_dev.loc[
                        dados_dev["referencia_cliente"].astype(str).isin(filtro_cliente_dev)
                    ].copy()

                if filtro_pibernat_dev:
                    dados_dev = dados_dev.loc[
                        dados_dev["referencia_pibernat"].astype(str).isin(filtro_pibernat_dev)
                    ].copy()

                # ------------------------------------------
                # MÉTRICA: DIAS
                # = DATE_DIFF(TODAY(), Data Limite Devolução)
                # Positivo = passou da data limite. Negativo = ainda no prazo.
                # ------------------------------------------
                hoje_dev = pd.Timestamp.now(tz="America/Sao_Paulo").tz_localize(None).normalize()

                dados_dev["Dias"] = (
                    hoje_dev - dados_dev["Data Limite Devolução"].dt.normalize()
                ).dt.days.astype("int64")

                # ------------------------------------------
                # MÉTRICA: FAROL
                # ------------------------------------------
                dados_dev["Farol"] = "DENTRO DO PRAZO"
                dados_dev.loc[dados_dev["Dias"] == 2, "Farol"] = "ATENÇÃO"
                dados_dev.loc[dados_dev["Dias"] == 3, "Farol"] = "ALERTA"
                dados_dev.loc[dados_dev["Dias"] > 3, "Farol"] = "ATRASO"

                # ------------------------------------------
                # GRÁFICO + QUANTIDADES
                # ------------------------------------------
                ordem_dev = ["DENTRO DO PRAZO", "ATENÇÃO", "ALERTA", "ATRASO"]

                cores_dev = {
                    "DENTRO DO PRAZO": "#22C55E",
                    "ATENÇÃO": "#FACC15",
                    "ALERTA": "#F97316",
                    "ATRASO": "#EF0000"
                }

                icones_dev = {
                    "DENTRO DO PRAZO": "🟢",
                    "ATENÇÃO": "🟡",
                    "ALERTA": "🟠",
                    "ATRASO": "🔴"
                }

                contagem_dev = (
                    dados_dev["Farol"]
                    .value_counts()
                    .reindex(ordem_dev, fill_value=0)
                )
                total_dev = int(contagem_dev.sum())

                grafico_dev, qtd_dev, _ = st.columns([1.3, 1, 2])

                with grafico_dev:
                    if total_dev:
                        ativos_dev = contagem_dev[contagem_dev > 0]

                        fig_dev = go.Figure(
                            go.Pie(
                                labels=ativos_dev.index.tolist(),
                                values=ativos_dev.values.tolist(),
                                hole=0.6,
                                sort=False,
                                rotation=90,
                                marker=dict(
                                    colors=[cores_dev[n] for n in ativos_dev.index]
                                ),
                                textinfo="percent",
                                textposition="auto",
                                hovertemplate=(
                                    "%{label}<br>Qtd: %{value}<br>"
                                    "%{percent}<extra></extra>"
                                )
                            )
                        )

                        fig_dev.update_layout(
                            title=dict(
                                text="<b>Percentual</b>",
                                x=0.5,
                                y=0.98,
                                xanchor="center",
                                yanchor="top",
                                font=dict(size=14)
                            ),
                            showlegend=False,
                            height=240,
                            margin=dict(t=60, b=10, l=30, r=30),
                            paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(0,0,0,0)"
                        )

                        st.plotly_chart(
                            fig_dev,
                            use_container_width=True,
                            key="grafico_devolucao_equipamento"
                        )
                    else:
                        st.info("Nenhuma devolução de equipamento encontrada.")

                with qtd_dev:
                    st.markdown("**Qtd**")
                    st.markdown(f"## {total_dev}")

                    for nome_dev, qtd_farol_dev in contagem_dev.items():
                        if qtd_farol_dev:
                            st.markdown(
                                f"{icones_dev[nome_dev]} **{nome_dev}: {qtd_farol_dev}**"
                            )

                # ------------------------------------------
                # TABELA DETALHADA
                # ------------------------------------------
                colunas_dev = [
                    "currentPhase",
                    "referencia_cliente",
                    "referencia_pibernat",
                    "responsavel",
                    "planta_do_importador",
                    "categoria",
                    "nome_do_exportador",
                    "modal",
                    "tipo_estufagem",
                    "data_efetiva_chegada",
                    "free_time_demurrage",
                    "Data Limite Devolução",
                    "cntrDevolucao",
                    "Dias",
                    "Farol",
                    "obsDescricao"
                ]

                existentes_dev = [c for c in colunas_dev if c in dados_dev.columns]

                tabela_dev = dados_dev[existentes_dev].copy().rename(columns={
                    "currentPhase": "Status",
                    "referencia_cliente": "Referência Cliente",
                    "referencia_pibernat": "Referência Pibernat",
                    "responsavel": "Responsável",
                    "planta_do_importador": "Planta",
                    "categoria": "Categoria",
                    "nome_do_exportador": "Exportador",
                    "modal": "Modal",
                    "tipo_estufagem": "Tipo Estufagem",
                    "data_efetiva_chegada": "Data Efetiva Chegada",
                    "free_time_demurrage": "Free Time Demurrage",
                    "cntrDevolucao": "Devolução",
                    "obsDescricao": "Observação"
                })

                # Data Efetiva Chegada vem com fuso; a Data Limite já está no horário de SP
                if "Data Efetiva Chegada" in tabela_dev.columns:
                    tabela_dev["Data Efetiva Chegada"] = (
                        pd.to_datetime(
                            tabela_dev["Data Efetiva Chegada"], errors="coerce", utc=True
                        )
                        .dt.tz_convert("America/Sao_Paulo")
                        .dt.strftime("%d/%m/%Y")
                        .fillna("")
                    )

                if "Data Limite Devolução" in tabela_dev.columns:
                    tabela_dev["Data Limite Devolução"] = (
                        tabela_dev["Data Limite Devolução"]
                        .dt.strftime("%d/%m/%Y")
                        .fillna("")
                    )

                st.dataframe(
                    tabela_dev.style.map(estilizar_farol, subset=["Farol"]),
                    use_container_width=True,
                    hide_index=True
                )

                         

    # ==========================================
    # NONA DIVISÃO - CONCLUSÃO
    # ==========================================

    with aba_conclusao:
            dados_conclusao = df.copy()
                        
            col1, col2, col3, col4 = st.columns(4)
                        
                                
                              
                                # FILTRO DE PERÍODO
            with col1:
                        
                                    st.markdown("**Período de abertura**")
                        
                                    data_inicial = st.date_input(
                                        "Data inicial",
                                        value=None,
                                        format="DD/MM/YYYY",
                                        key="data_inicial_conclusao"
                                    )
                        
                                    data_final = st.date_input(
                                        "Data final",
                                        value=None,
                                        format="DD/MM/YYYY",
                                        key="data_final_conclusao"
                                    )
                        
                                    # Aplicar o filtro quando as duas datas forem selecionadas
                                    if data_inicial is not None and data_final is not None:
                        
                                        if data_inicial <= data_final:
                        
                                            dados_conclusao["data_abertura"] = pd.to_datetime(
                                                dados_conclusao["data_abertura"],
                                                errors="coerce"
                                            )
                        
                                            dados_conclusao = dados_conclusao[
                                                dados_conclusao["data_abertura"].dt.date.between(
                                                    data_inicial,
                                                    data_final
                                                )
                                            ]
                        
                                        else:
                                            st.warning(
                                                "A data inicial não pode ser maior que a data final."
                                            )
                        
                        
                        
                                # FILTRO DE PLANTA
            with col2:
                        
                                    st.markdown("**Planta**")
                        
                                    if "planta_do_importador" in dados_conclusao.columns:
                        
                                        plantas = sorted(
                                            dados_conclusao["planta_do_importador"].dropna().astype(str).unique()
                                        )
                        
                                        planta = st.multiselect(
                                            "Selecione a planta",
                                            plantas,
                                            key="filtro_planta_conclusao",
                                            label_visibility="collapsed"
                                        )
                        
                                        if planta:
                                            dados_conclusao = dados_conclusao[
                                                dados_conclusao["planta_do_importador"].astype(str).isin(planta)
                                            ]
                        
                                    else:
                                        st.warning("Campo planta não encontrado.")
                        
                                # FILTRO DE CATEGORIA
            with col3:
                        
                                    st.markdown("**Categoria**")
                        
                                    if "categoria" in dados_conclusao.columns:
                        
                                        categorias = sorted(
                                            dados_conclusao["categoria"].dropna().astype(str).unique()
                                        )
                        
                                        categoria = st.multiselect(
                                            "Selecione a categoria",
                                            categorias,
                                            key="filtro_categoria_conclusao",
                                            label_visibility="collapsed"
                                        )
                        
                                        if categoria:
                                            dados_conclusao = dados_conclusao[
                                                dados_conclusao["categoria"].astype(str).isin(categoria)
                                            ]
                        
                                    else:
                                        st.warning("Campo categoria não encontrado.")
                        
                                # FILTRO DE RESPONSÁVEL
            with col4:
                        
                                    st.markdown("**Responsável**")
                        
                                    if "responsavel" in dados_conclusao.columns:
                        
                                        responsaveis = sorted(
                                            dados_conclusao["responsavel"].dropna().astype(str).unique()
                                        )
                        
                                        responsavel = st.multiselect(
                                            "Selecione o responsável",
                                            responsaveis,
                                            key="filtro_responsavel_conclusao",
                                            label_visibility="collapsed"
                                        )
                        
                                        if responsavel:
                                            dados_conclusao = dados_conclusao[
                                                dados_conclusao["responsavel"].astype(str).isin(responsavel)
                                            ]
                        
                                    else:
                                        st.warning("Campo responsável não encontrado.")
                        
            st.divider()

            # ==========================================
            # MEDIÇÃO - CONTROLE DE FATURAMENTO DO PROCESSO
            # ==========================================

            st.markdown("### 📐 Medição: Controle de Faturamento do Processo ")
            st.markdown("**⏱️ Instrução Prazo (dias úteis):**")
            st.markdown(
                "🟢 Até 1 dia = **Dentro do Prazo**  |  🟡 2 dias = **Atenção**  |  "
                "🟠 3 dias = **Alerta**  |  🔴 Mais de 3 dias = **Atraso**"
            )

            # Parte de dados_transito, que já tem aplicados os filtros da aba
            # (período de abertura, planta, categoria e responsável).
            dados_di = dados_aduaneira.copy()

            colunas_obrigatorias_di = [
                "data_entrega_planta", "data_faturado",
            ]
            faltantes_di = [
                c for c in colunas_obrigatorias_di if c not in dados_di.columns
            ]

            if faltantes_di:
                st.error("Colunas ausentes para esta medição: " + ", ".join(faltantes_di))

            else:
                # ------------------------------------------
                # REGRAS FIXAS
                # 1. Cancelamento vazio ou "0"
                # 2. Excluir currentPhase = Conclusão
                # 3. data_presenca_carga preenchida
                # 4. data_registro_di_duimp vazia
                # ------------------------------------------
                cancelamento_di = (
                    dados_di["cancelamento_de_processo"]
                    .astype("string")
                    .str.strip()
                )

                presenca_di = pd.to_datetime(
                    dados_di["data_entrega_planta"], errors="coerce", utc=True
                ).dt.tz_convert("America/Sao_Paulo").dt.tz_localize(None)

                # IS NULL no BigQuery: o campo não pode ter valor nenhum
                registro_di = dados_di["data_faturado"]

                mascara_di = (
                    cancelamento_di.isin(["", "0"])
                    & status_di.notna()
                    & presenca_di.notna()
                    & registro_di.isna()
                ).fillna(False)

                dados_di = dados_di.loc[mascara_di].copy()

                # Os LEFT JOINs repetem o mesmo processo em várias linhas.
                # Aqui conta-se 1 linha por processo.
                if "documentId" in dados_di.columns:
                    dados_di = dados_di.drop_duplicates(subset="documentId").copy()

                presenca_di = presenca_di.loc[dados_di.index]

                # ------------------------------------------
                # FILTROS DE REFERÊNCIA
                # ------------------------------------------
                col_cliente_di, col_pibernat_di = st.columns(2)

                with col_cliente_di:
                    filtro_cliente_di = st.multiselect(
                        "Referência Cliente",
                        sorted(
                            dados_di["referencia_cliente"]
                            .dropna().astype(str).unique().tolist()
                        ),
                        placeholder="Selecione uma referência",
                        key="filtro_cliente_faturamneto_processo"
                    )

                with col_pibernat_di:
                    filtro_pibernat_di = st.multiselect(
                        "Referência Pibernat",
                        sorted(
                            dados_di["referencia_pibernat"]
                            .dropna().astype(str).unique().tolist()
                        ),
                        placeholder="Selecione uma referência",
                        key="filtro_pibernat_faturamneto_processo"
                    )

                if filtro_cliente_di:
                    dados_di = dados_di.loc[
                        dados_di["referencia_cliente"].astype(str).isin(filtro_cliente_di)
                    ].copy()

                if filtro_pibernat_di:
                    dados_di = dados_di.loc[
                        dados_di["referencia_pibernat"].astype(str).isin(filtro_pibernat_di)
                    ].copy()

                # ------------------------------------------
                # MÉTRICA: DIAS ÚTEIS (presença da carga -> hoje)
                # ------------------------------------------
                hoje_di = pd.Timestamp.now(tz="America/Sao_Paulo").date()
                datas_di = presenca_di.reindex(dados_di.index).dt.date

                if not dados_di.empty:
                    ano_min_di = min(min(datas_di).year, hoje_di.year)
                    ano_max_di = max(max(datas_di).year, hoje_di.year)

                    feriados_di = np.array(
                        [
                            np.datetime64(d, "D")
                            for d in feriados_nacionais(ano_min_di, ano_max_di)
                        ],
                        dtype="datetime64[D]"
                    )

                    dias_di = np.busday_count(
                        np.array(datas_di.tolist(), dtype="datetime64[D]"),
                        np.datetime64(hoje_di, "D"),
                        holidays=feriados_di
                    )

                    dados_di["Dias"] = pd.Series(
                        dias_di, index=dados_di.index, dtype="int64"
                    )
                else:
                    dados_di["Dias"] = pd.Series(
                        dtype="int64", index=dados_di.index
                    )

                # ------------------------------------------
                # MÉTRICA: FAROL
                # ------------------------------------------
                dados_di["Farol"] = "DENTRO DO PRAZO"
                dados_di.loc[dados_di["Dias"] == 2, "Farol"] = "ATENÇÃO"
                dados_di.loc[dados_di["Dias"] == 3, "Farol"] = "ALERTA"
                dados_di.loc[dados_di["Dias"] > 3, "Farol"] = "ATRASO"

                # ------------------------------------------
                # GRÁFICO + QUANTIDADES
                # ------------------------------------------
                ordem_di = ["DENTRO DO PRAZO", "ATENÇÃO", "ALERTA", "ATRASO"]

                cores_di = {
                    "DENTRO DO PRAZO": "#22C55E",
                    "ATENÇÃO": "#FACC15",
                    "ALERTA": "#F97316",
                    "ATRASO": "#EF0000"
                }

                icones_di = {
                    "DENTRO DO PRAZO": "🟢",
                    "ATENÇÃO": "🟡",
                    "ALERTA": "🟠",
                    "ATRASO": "🔴"
                }

                contagem_di = (
                    dados_di["Farol"]
                    .value_counts()
                    .reindex(ordem_di, fill_value=0)
                )
                total_di = int(contagem_di.sum())

                grafico_di, qtd_di, _ = st.columns([1.3, 1, 2])

                with grafico_di:
                    if total_di:
                        ativos_di = contagem_di[contagem_di > 0]

                        fig_di = go.Figure(
                            go.Pie(
                                labels=ativos_di.index.tolist(),
                                values=ativos_di.values.tolist(),
                                hole=0.6,
                                sort=False,
                                rotation=90,
                                marker=dict(
                                    colors=[cores_di[n] for n in ativos_di.index]
                                ),
                                textinfo="percent",
                                textposition="auto",
                                hovertemplate=(
                                    "%{label}<br>Qtd: %{value}<br>"
                                    "%{percent}<extra></extra>"
                                )
                            )
                        )

                        fig_di.update_layout(
                            title=dict(
                                text="<b>Percentual</b>",
                                x=0.5,
                                y=0.98,
                                xanchor="center",
                                yanchor="top",
                                font=dict(size=14)
                            ),
                            showlegend=False,
                            height=240,
                            margin=dict(t=60, b=10, l=30, r=30),
                            paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(0,0,0,0)"
                        )

                        st.plotly_chart(
                            fig_di,
                            use_container_width=True,
                            key="grafico_faturamneto_processo"
                        )
                    else:
                        st.info("Nenhum registro de Faturamento  pendente encontrado.")

                with qtd_di:
                    st.markdown("**Qtd**")
                    st.markdown(f"## {total_di}")

                    for nome_di, qtd_farol_di in contagem_di.items():
                        if qtd_farol_di:
                            st.markdown(
                                f"{icones_di[nome_di]} **{nome_di}: {qtd_farol_di}**"
                            )

                # ------------------------------------------
                # TABELA DETALHADA
                # ------------------------------------------
                colunas_di = [
                    "currentPhase",
                    "referencia_cliente",
                    "referencia_pibernat",
                    "responsavel",
                    "planta_do_importador",
                    "categoria",
                    "nome_do_exportador",
                    "modal",
                    "data_entrega_planta",
                    "data_faturado",
                    "Dias",
                    "Farol",
                    "obsDescricao"
                ]

                existentes_di = [c for c in colunas_di if c in dados_di.columns]

                tabela_di = dados_di[existentes_di].copy().rename(columns={
                    "currentPhase": "Status",
                    "referencia_cliente": "Referência Cliente",
                    "referencia_pibernat": "Referência Pibernat",
                    "responsavel": "Responsável",
                    "planta_do_importador": "Planta",
                    "categoria": "Categoria",
                    "nome_do_exportador": "Exportador",
                    "modal": "Modal",
                    "data_entrega_planta": "Data Entrega na Planta",
                    "data_faturado": "Data Faturado",
                    "obsDescricao": "Observação"
                })

                for coluna_di in ["Data Entrega na Planta", "Data Faturado"]:
                    if coluna_di in tabela_di.columns:
                        tabela_di[coluna_di] = (
                            pd.to_datetime(
                                tabela_di[coluna_di], errors="coerce", utc=True
                            )
                            .dt.tz_convert("America/Sao_Paulo")
                            .dt.strftime("%d/%m/%Y")
                            .fillna("")
                        )

                st.dataframe(
                    tabela_di.style.map(estilizar_farol, subset=["Farol"]),
                    use_container_width=True,
                    hide_index=True
                )

            # =========================================================
            # MEDIÇÃO - CONTROLE DE CONCLUSÃO OPERACIONAL DO PROCESSO
            # =========================================================

            st.markdown("### 📐 Medição: Controle de Conclusão Operacional do Processo ")
            st.markdown("**⏱️ Instrução Prazo (dias úteis):**")
            st.markdown(
                "🟢 Até 1 dia = **Dentro do Prazo**  |  🟡 2 dias = **Atenção**  |  "
                "🟠 3 dias = **Alerta**  |  🔴 Mais de 3 dias = **Atraso**"
            )

            # Parte de dados_transito, que já tem aplicados os filtros da aba
            # (período de abertura, planta, categoria e responsável).
            dados_di = dados_aduaneira.copy()

            colunas_obrigatorias_di = [
                "data_entrega_planta", "REALIZACAO_ST0003_CONCL_OPERAC_PROCESSO",
            ]
            faltantes_di = [
                c for c in colunas_obrigatorias_di if c not in dados_di.columns
            ]

            if faltantes_di:
                st.error("Colunas ausentes para esta medição: " + ", ".join(faltantes_di))

            else:
                # ------------------------------------------
                # REGRAS FIXAS
                # 1. Cancelamento vazio ou "0"
                # 2. Excluir currentPhase = Conclusão
                # 3. data_presenca_carga preenchida
                # 4. data_registro_di_duimp vazia
                # ------------------------------------------
                cancelamento_di = (
                    dados_di["cancelamento_de_processo"]
                    .astype("string")
                    .str.strip()
                )

                presenca_di = pd.to_datetime(
                    dados_di["data_entrega_planta"], errors="coerce", utc=True
                ).dt.tz_convert("America/Sao_Paulo").dt.tz_localize(None)

                # IS NULL no BigQuery: o campo não pode ter valor nenhum
                registro_di = dados_di["REALIZACAO_ST0003_CONCL_OPERAC_PROCESSO"]

                mascara_di = (
                    cancelamento_di.isin(["", "0"])
                    & status_di.notna()
                    & presenca_di.notna()
                    & registro_di.isna()
                ).fillna(False)

                dados_di = dados_di.loc[mascara_di].copy()

                # Os LEFT JOINs repetem o mesmo processo em várias linhas.
                # Aqui conta-se 1 linha por processo.
                if "documentId" in dados_di.columns:
                    dados_di = dados_di.drop_duplicates(subset="documentId").copy()

                presenca_di = presenca_di.loc[dados_di.index]

                # ------------------------------------------
                # FILTROS DE REFERÊNCIA
                # ------------------------------------------
                col_cliente_di, col_pibernat_di = st.columns(2)

                with col_cliente_di:
                    filtro_cliente_di = st.multiselect(
                        "Referência Cliente",
                        sorted(
                            dados_di["referencia_cliente"]
                            .dropna().astype(str).unique().tolist()
                        ),
                        placeholder="Selecione uma referência",
                        key="filtro_cliente_conclusão_faturamento_processo"
                    )

                with col_pibernat_di:
                    filtro_pibernat_di = st.multiselect(
                        "Referência Pibernat",
                        sorted(
                            dados_di["referencia_pibernat"]
                            .dropna().astype(str).unique().tolist()
                        ),
                        placeholder="Selecione uma referência",
                        key="filtro_pibernat_conclusão_faturamento_processo"
                    )

                if filtro_cliente_di:
                    dados_di = dados_di.loc[
                        dados_di["referencia_cliente"].astype(str).isin(filtro_cliente_di)
                    ].copy()

                if filtro_pibernat_di:
                    dados_di = dados_di.loc[
                        dados_di["referencia_pibernat"].astype(str).isin(filtro_pibernat_di)
                    ].copy()

                # ------------------------------------------
                # MÉTRICA: DIAS ÚTEIS (presença da carga -> hoje)
                # ------------------------------------------
                hoje_di = pd.Timestamp.now(tz="America/Sao_Paulo").date()
                datas_di = presenca_di.reindex(dados_di.index).dt.date

                if not dados_di.empty:
                    ano_min_di = min(min(datas_di).year, hoje_di.year)
                    ano_max_di = max(max(datas_di).year, hoje_di.year)

                    feriados_di = np.array(
                        [
                            np.datetime64(d, "D")
                            for d in feriados_nacionais(ano_min_di, ano_max_di)
                        ],
                        dtype="datetime64[D]"
                    )

                    dias_di = np.busday_count(
                        np.array(datas_di.tolist(), dtype="datetime64[D]"),
                        np.datetime64(hoje_di, "D"),
                        holidays=feriados_di
                    )

                    dados_di["Dias"] = pd.Series(
                        dias_di, index=dados_di.index, dtype="int64"
                    )
                else:
                    dados_di["Dias"] = pd.Series(
                        dtype="int64", index=dados_di.index
                    )

                # ------------------------------------------
                # MÉTRICA: FAROL
                # ------------------------------------------
                dados_di["Farol"] = "DENTRO DO PRAZO"
                dados_di.loc[dados_di["Dias"] == 2, "Farol"] = "ATENÇÃO"
                dados_di.loc[dados_di["Dias"] == 3, "Farol"] = "ALERTA"
                dados_di.loc[dados_di["Dias"] > 3, "Farol"] = "ATRASO"

                # ------------------------------------------
                # GRÁFICO + QUANTIDADES
                # ------------------------------------------
                ordem_di = ["DENTRO DO PRAZO", "ATENÇÃO", "ALERTA", "ATRASO"]

                cores_di = {
                    "DENTRO DO PRAZO": "#22C55E",
                    "ATENÇÃO": "#FACC15",
                    "ALERTA": "#F97316",
                    "ATRASO": "#EF0000"
                }

                icones_di = {
                    "DENTRO DO PRAZO": "🟢",
                    "ATENÇÃO": "🟡",
                    "ALERTA": "🟠",
                    "ATRASO": "🔴"
                }

                contagem_di = (
                    dados_di["Farol"]
                    .value_counts()
                    .reindex(ordem_di, fill_value=0)
                )
                total_di = int(contagem_di.sum())

                grafico_di, qtd_di, _ = st.columns([1.3, 1, 2])

                with grafico_di:
                    if total_di:
                        ativos_di = contagem_di[contagem_di > 0]

                        fig_di = go.Figure(
                            go.Pie(
                                labels=ativos_di.index.tolist(),
                                values=ativos_di.values.tolist(),
                                hole=0.6,
                                sort=False,
                                rotation=90,
                                marker=dict(
                                    colors=[cores_di[n] for n in ativos_di.index]
                                ),
                                textinfo="percent",
                                textposition="auto",
                                hovertemplate=(
                                    "%{label}<br>Qtd: %{value}<br>"
                                    "%{percent}<extra></extra>"
                                )
                            )
                        )

                        fig_di.update_layout(
                            title=dict(
                                text="<b>Percentual</b>",
                                x=0.5,
                                y=0.98,
                                xanchor="center",
                                yanchor="top",
                                font=dict(size=14)
                            ),
                            showlegend=False,
                            height=240,
                            margin=dict(t=60, b=10, l=30, r=30),
                            paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(0,0,0,0)"
                        )

                        st.plotly_chart(
                            fig_di,
                            use_container_width=True,
                            key="grafico_conclusão_faturamento_processo"
                        )
                    else:
                        st.info("Nenhum registro de Conclusão do Faturamento  pendente encontrado.")

                with qtd_di:
                    st.markdown("**Qtd**")
                    st.markdown(f"## {total_di}")

                    for nome_di, qtd_farol_di in contagem_di.items():
                        if qtd_farol_di:
                            st.markdown(
                                f"{icones_di[nome_di]} **{nome_di}: {qtd_farol_di}**"
                            )

                # ------------------------------------------
                # TABELA DETALHADA
                # ------------------------------------------
                colunas_di = [
                    "currentPhase",
                    "referencia_cliente",
                    "referencia_pibernat",
                    "responsavel",
                    "planta_do_importador",
                    "categoria",
                    "nome_do_exportador",
                    "modal",
                    "data_entrega_planta",
                    "conclusão_faturamento_processo",
                    "Dias",
                    "Farol",
                    "obsDescricao"
                ]

                existentes_di = [c for c in colunas_di if c in dados_di.columns]

                tabela_di = dados_di[existentes_di].copy().rename(columns={
                    "currentPhase": "Status",
                    "referencia_cliente": "Referência Cliente",
                    "referencia_pibernat": "Referência Pibernat",
                    "responsavel": "Responsável",
                    "planta_do_importador": "Planta",
                    "categoria": "Categoria",
                    "nome_do_exportador": "Exportador",
                    "modal": "Modal",
                    "data_entrega_planta": "Data Entrega na Planta",
                    "conclusão_faturamento_processo": "Data Conclusão do Faturamento do Processo",
                    "obsDescricao": "Observação"
                })

                for coluna_di in ["Data Entrega na Planta", "Data Conclusão do Faturamento do Processo"]:
                    if coluna_di in tabela_di.columns:
                        tabela_di[coluna_di] = (
                            pd.to_datetime(
                                tabela_di[coluna_di], errors="coerce", utc=True
                            )
                            .dt.tz_convert("America/Sao_Paulo")
                            .dt.strftime("%d/%m/%Y")
                            .fillna("")
                        )

                st.dataframe(
                    tabela_di.style.map(estilizar_farol, subset=["Farol"]),
                    use_container_width=True,
                    hide_index=True
                )

            # =============================================
            # MEDIÇÃO - CONTROLE DE INICIO DO FATURAMENTO
            # =============================================

            st.markdown("### 📐 Medição: Controle de Inicío do Faturamento ")
            st.markdown("**⏱️ Instrução Prazo (dias úteis):**")
            st.markdown(
                "🟢 Até 1 dia = **Dentro do Prazo**  |  🟡 2 dias = **Atenção**  |  "
                "🟠 3 dias = **Alerta**  |  🔴 Mais de 3 dias = **Atraso**"
            )

            # Parte de dados_transito, que já tem aplicados os filtros da aba
            # (período de abertura, planta, categoria e responsável).
            dados_di = dados_aduaneira.copy()

            colunas_obrigatorias_di = [
                "REALIZACAO_ST0003_CONCL_OPERAC_PROCESSO", "REALIZACAO_ST0004_PROCESSO_EM_FATURAMENTO",
            ]
            faltantes_di = [
                c for c in colunas_obrigatorias_di if c not in dados_di.columns
            ]

            if faltantes_di:
                st.error("Colunas ausentes para esta medição: " + ", ".join(faltantes_di))

            else:
                # ------------------------------------------
                # REGRAS FIXAS
                # 1. Cancelamento vazio ou "0"
                # 2. Excluir currentPhase = Conclusão
                # 3. data_presenca_carga preenchida
                # 4. data_registro_di_duimp vazia
                # ------------------------------------------
                cancelamento_di = (
                    dados_di["cancelamento_de_processo"]
                    .astype("string")
                    .str.strip()
                )

                presenca_di = pd.to_datetime(
                    dados_di["REALIZACAO_ST0003_CONCL_OPERAC_PROCESSO"], errors="coerce", utc=True
                ).dt.tz_convert("America/Sao_Paulo").dt.tz_localize(None)

                # IS NULL no BigQuery: o campo não pode ter valor nenhum
                registro_di = dados_di["REALIZACAO_ST0004_PROCESSO_EM_FATURAMENTO"]

                mascara_di = (
                    cancelamento_di.isin(["", "0"])
                    & status_di.notna()
                    & presenca_di.notna()
                    & registro_di.isna()
                ).fillna(False)

                dados_di = dados_di.loc[mascara_di].copy()

                # Os LEFT JOINs repetem o mesmo processo em várias linhas.
                # Aqui conta-se 1 linha por processo.
                if "documentId" in dados_di.columns:
                    dados_di = dados_di.drop_duplicates(subset="documentId").copy()

                presenca_di = presenca_di.loc[dados_di.index]

                # ------------------------------------------
                # FILTROS DE REFERÊNCIA
                # ------------------------------------------
                col_cliente_di, col_pibernat_di = st.columns(2)

                with col_cliente_di:
                    filtro_cliente_di = st.multiselect(
                        "Referência Cliente",
                        sorted(
                            dados_di["referencia_cliente"]
                            .dropna().astype(str).unique().tolist()
                        ),
                        placeholder="Selecione uma referência",
                        key="filtro_cliente_conclusão_inicio_faturamento"
                    )

                with col_pibernat_di:
                    filtro_pibernat_di = st.multiselect(
                        "Referência Pibernat",
                        sorted(
                            dados_di["referencia_pibernat"]
                            .dropna().astype(str).unique().tolist()
                        ),
                        placeholder="Selecione uma referência",
                        key="filtro_pibernat_conclusão_inicio_faturamento"
                    )

                if filtro_cliente_di:
                    dados_di = dados_di.loc[
                        dados_di["referencia_cliente"].astype(str).isin(filtro_cliente_di)
                    ].copy()

                if filtro_pibernat_di:
                    dados_di = dados_di.loc[
                        dados_di["referencia_pibernat"].astype(str).isin(filtro_pibernat_di)
                    ].copy()

                # ------------------------------------------
                # MÉTRICA: DIAS ÚTEIS (presença da carga -> hoje)
                # ------------------------------------------
                hoje_di = pd.Timestamp.now(tz="America/Sao_Paulo").date()
                datas_di = presenca_di.reindex(dados_di.index).dt.date

                if not dados_di.empty:
                    ano_min_di = min(min(datas_di).year, hoje_di.year)
                    ano_max_di = max(max(datas_di).year, hoje_di.year)

                    feriados_di = np.array(
                        [
                            np.datetime64(d, "D")
                            for d in feriados_nacionais(ano_min_di, ano_max_di)
                        ],
                        dtype="datetime64[D]"
                    )

                    dias_di = np.busday_count(
                        np.array(datas_di.tolist(), dtype="datetime64[D]"),
                        np.datetime64(hoje_di, "D"),
                        holidays=feriados_di
                    )

                    dados_di["Dias"] = pd.Series(
                        dias_di, index=dados_di.index, dtype="int64"
                    )
                else:
                    dados_di["Dias"] = pd.Series(
                        dtype="int64", index=dados_di.index
                    )

                # ------------------------------------------
                # MÉTRICA: FAROL
                # ------------------------------------------
                dados_di["Farol"] = "DENTRO DO PRAZO"
                dados_di.loc[dados_di["Dias"] == 2, "Farol"] = "ATENÇÃO"
                dados_di.loc[dados_di["Dias"] == 3, "Farol"] = "ALERTA"
                dados_di.loc[dados_di["Dias"] > 3, "Farol"] = "ATRASO"

                # ------------------------------------------
                # GRÁFICO + QUANTIDADES
                # ------------------------------------------
                ordem_di = ["DENTRO DO PRAZO", "ATENÇÃO", "ALERTA", "ATRASO"]

                cores_di = {
                    "DENTRO DO PRAZO": "#22C55E",
                    "ATENÇÃO": "#FACC15",
                    "ALERTA": "#F97316",
                    "ATRASO": "#EF0000"
                }

                icones_di = {
                    "DENTRO DO PRAZO": "🟢",
                    "ATENÇÃO": "🟡",
                    "ALERTA": "🟠",
                    "ATRASO": "🔴"
                }

                contagem_di = (
                    dados_di["Farol"]
                    .value_counts()
                    .reindex(ordem_di, fill_value=0)
                )
                total_di = int(contagem_di.sum())

                grafico_di, qtd_di, _ = st.columns([1.3, 1, 2])

                with grafico_di:
                    if total_di:
                        ativos_di = contagem_di[contagem_di > 0]

                        fig_di = go.Figure(
                            go.Pie(
                                labels=ativos_di.index.tolist(),
                                values=ativos_di.values.tolist(),
                                hole=0.6,
                                sort=False,
                                rotation=90,
                                marker=dict(
                                    colors=[cores_di[n] for n in ativos_di.index]
                                ),
                                textinfo="percent",
                                textposition="auto",
                                hovertemplate=(
                                    "%{label}<br>Qtd: %{value}<br>"
                                    "%{percent}<extra></extra>"
                                )
                            )
                        )

                        fig_di.update_layout(
                            title=dict(
                                text="<b>Percentual</b>",
                                x=0.5,
                                y=0.98,
                                xanchor="center",
                                yanchor="top",
                                font=dict(size=14)
                            ),
                            showlegend=False,
                            height=240,
                            margin=dict(t=60, b=10, l=30, r=30),
                            paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(0,0,0,0)"
                        )

                        st.plotly_chart(
                            fig_di,
                            use_container_width=True,
                            key="grafico_conclusão_inicio_faturamento"
                        )
                    else:
                        st.info("Nenhum registro de inicio do Faturamento  pendente encontrado.")

                with qtd_di:
                    st.markdown("**Qtd**")
                    st.markdown(f"## {total_di}")

                    for nome_di, qtd_farol_di in contagem_di.items():
                        if qtd_farol_di:
                            st.markdown(
                                f"{icones_di[nome_di]} **{nome_di}: {qtd_farol_di}**"
                            )

                # ------------------------------------------
                # TABELA DETALHADA
                # ------------------------------------------
                colunas_di = [
                    "currentPhase",
                    "referencia_cliente",
                    "referencia_pibernat",
                    "responsavel",
                    "planta_do_importador",
                    "categoria",
                    "nome_do_exportador",
                    "modal",
                    "REALIZACAO_ST0003_CONCL_OPERAC_PROCESSO",
                    "REALIZACAO_ST0004_PROCESSO_EM_FATURAMENTO",
                    "Dias",
                    "Farol",
                    "obsDescricao"
                ]

                existentes_di = [c for c in colunas_di if c in dados_di.columns]

                tabela_di = dados_di[existentes_di].copy().rename(columns={
                    "currentPhase": "Status",
                    "referencia_cliente": "Referência Cliente",
                    "referencia_pibernat": "Referência Pibernat",
                    "responsavel": "Responsável",
                    "planta_do_importador": "Planta",
                    "categoria": "Categoria",
                    "nome_do_exportador": "Exportador",
                    "modal": "Modal",
                    "REALIZACAO_ST0003_CONCL_OPERAC_PROCESSO": "Data Conclusão Operacional",
                    "REALIZACAO_ST0004_PROCESSO_EM_FATURAMENTO": "Data Processo em Faturamento",
                    "obsDescricao": "Observação"
                })

                for coluna_di in ["Data Conclusão Operacional", "Data Processo em Faturamento"]:
                    if coluna_di in tabela_di.columns:
                        tabela_di[coluna_di] = (
                            pd.to_datetime(
                                tabela_di[coluna_di], errors="coerce", utc=True
                            )
                            .dt.tz_convert("America/Sao_Paulo")
                            .dt.strftime("%d/%m/%Y")
                            .fillna("")
                        )

                st.dataframe(
                    tabela_di.style.map(estilizar_farol, subset=["Farol"]),
                    use_container_width=True,
                    hide_index=True
                )  

            # =============================================
            # MEDIÇÃO - CONTROLE DE FATURAMENTO EFETIVO
            # =============================================

            st.markdown("### 📐 Medição: Controle de Faturamento Efetivo")
            st.markdown("**⏱️ Instrução Prazo (dias úteis):**")
            st.markdown(
                "🟢 Até 1 dia = **Dentro do Prazo**  |  🟡 2 dias = **Atenção**  |  "
                "🟠 3 dias = **Alerta**  |  🔴 Mais de 3 dias = **Atraso**"
            )

            # Parte de dados_transito, que já tem aplicados os filtros da aba
            # (período de abertura, planta, categoria e responsável).
            dados_di = dados_aduaneira.copy()

            colunas_obrigatorias_di = [
                "REALIZACAO_ST0004_PROCESSO_EM_FATURAMENTO", "REALIZACAO_ST0005_PROCESSO_FATURADO",
            ]
            faltantes_di = [
                c for c in colunas_obrigatorias_di if c not in dados_di.columns
            ]

            if faltantes_di:
                st.error("Colunas ausentes para esta medição: " + ", ".join(faltantes_di))

            else:
                # ------------------------------------------
                # REGRAS FIXAS
                # 1. Cancelamento vazio ou "0"
                # 2. Excluir currentPhase = Conclusão
                # 3. data_presenca_carga preenchida
                # 4. data_registro_di_duimp vazia
                # ------------------------------------------
                cancelamento_di = (
                    dados_di["cancelamento_de_processo"]
                    .astype("string")
                    .str.strip()
                )

                presenca_di = pd.to_datetime(
                    dados_di["REALIZACAO_ST0004_PROCESSO_EM_FATURAMENTO"], errors="coerce", utc=True
                ).dt.tz_convert("America/Sao_Paulo").dt.tz_localize(None)

                # IS NULL no BigQuery: o campo não pode ter valor nenhum
                registro_di = dados_di["REALIZACAO_ST0005_PROCESSO_FATURADO"]

                mascara_di = (
                    cancelamento_di.isin(["", "0"])
                    & status_di.notna()
                    & presenca_di.notna()
                    & registro_di.isna()
                ).fillna(False)

                dados_di = dados_di.loc[mascara_di].copy()

                # Os LEFT JOINs repetem o mesmo processo em várias linhas.
                # Aqui conta-se 1 linha por processo.
                if "documentId" in dados_di.columns:
                    dados_di = dados_di.drop_duplicates(subset="documentId").copy()

                presenca_di = presenca_di.loc[dados_di.index]

                # ------------------------------------------
                # FILTROS DE REFERÊNCIA
                # ------------------------------------------
                col_cliente_di, col_pibernat_di = st.columns(2)

                with col_cliente_di:
                    filtro_cliente_di = st.multiselect(
                        "Referência Cliente",
                        sorted(
                            dados_di["referencia_cliente"]
                            .dropna().astype(str).unique().tolist()
                        ),
                        placeholder="Selecione uma referência",
                        key="filtro_cliente_conclusão_faturamento_efetivo"
                    )

                with col_pibernat_di:
                    filtro_pibernat_di = st.multiselect(
                        "Referência Pibernat",
                        sorted(
                            dados_di["referencia_pibernat"]
                            .dropna().astype(str).unique().tolist()
                        ),
                        placeholder="Selecione uma referência",
                        key="filtro_pibernat_conclusão_faturamento_efetivo"
                    )

                if filtro_cliente_di:
                    dados_di = dados_di.loc[
                        dados_di["referencia_cliente"].astype(str).isin(filtro_cliente_di)
                    ].copy()

                if filtro_pibernat_di:
                    dados_di = dados_di.loc[
                        dados_di["referencia_pibernat"].astype(str).isin(filtro_pibernat_di)
                    ].copy()

                # ------------------------------------------
                # MÉTRICA: DIAS ÚTEIS (presença da carga -> hoje)
                # ------------------------------------------
                hoje_di = pd.Timestamp.now(tz="America/Sao_Paulo").date()
                datas_di = presenca_di.reindex(dados_di.index).dt.date

                if not dados_di.empty:
                    ano_min_di = min(min(datas_di).year, hoje_di.year)
                    ano_max_di = max(max(datas_di).year, hoje_di.year)

                    feriados_di = np.array(
                        [
                            np.datetime64(d, "D")
                            for d in feriados_nacionais(ano_min_di, ano_max_di)
                        ],
                        dtype="datetime64[D]"
                    )

                    dias_di = np.busday_count(
                        np.array(datas_di.tolist(), dtype="datetime64[D]"),
                        np.datetime64(hoje_di, "D"),
                        holidays=feriados_di
                    )

                    dados_di["Dias"] = pd.Series(
                        dias_di, index=dados_di.index, dtype="int64"
                    )
                else:
                    dados_di["Dias"] = pd.Series(
                        dtype="int64", index=dados_di.index
                    )

                # ------------------------------------------
                # MÉTRICA: FAROL
                # ------------------------------------------
                dados_di["Farol"] = "DENTRO DO PRAZO"
                dados_di.loc[dados_di["Dias"] == 2, "Farol"] = "ATENÇÃO"
                dados_di.loc[dados_di["Dias"] == 3, "Farol"] = "ALERTA"
                dados_di.loc[dados_di["Dias"] > 3, "Farol"] = "ATRASO"

                # ------------------------------------------
                # GRÁFICO + QUANTIDADES
                # ------------------------------------------
                ordem_di = ["DENTRO DO PRAZO", "ATENÇÃO", "ALERTA", "ATRASO"]

                cores_di = {
                    "DENTRO DO PRAZO": "#22C55E",
                    "ATENÇÃO": "#FACC15",
                    "ALERTA": "#F97316",
                    "ATRASO": "#EF0000"
                }

                icones_di = {
                    "DENTRO DO PRAZO": "🟢",
                    "ATENÇÃO": "🟡",
                    "ALERTA": "🟠",
                    "ATRASO": "🔴"
                }

                contagem_di = (
                    dados_di["Farol"]
                    .value_counts()
                    .reindex(ordem_di, fill_value=0)
                )
                total_di = int(contagem_di.sum())

                grafico_di, qtd_di, _ = st.columns([1.3, 1, 2])

                with grafico_di:
                    if total_di:
                        ativos_di = contagem_di[contagem_di > 0]

                        fig_di = go.Figure(
                            go.Pie(
                                labels=ativos_di.index.tolist(),
                                values=ativos_di.values.tolist(),
                                hole=0.6,
                                sort=False,
                                rotation=90,
                                marker=dict(
                                    colors=[cores_di[n] for n in ativos_di.index]
                                ),
                                textinfo="percent",
                                textposition="auto",
                                hovertemplate=(
                                    "%{label}<br>Qtd: %{value}<br>"
                                    "%{percent}<extra></extra>"
                                )
                            )
                        )

                        fig_di.update_layout(
                            title=dict(
                                text="<b>Percentual</b>",
                                x=0.5,
                                y=0.98,
                                xanchor="center",
                                yanchor="top",
                                font=dict(size=14)
                            ),
                            showlegend=False,
                            height=240,
                            margin=dict(t=60, b=10, l=30, r=30),
                            paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(0,0,0,0)"
                        )

                        st.plotly_chart(
                            fig_di,
                            use_container_width=True,
                            key="grafico_faturamento_efetivo"
                        )
                    else:
                        st.info("Nenhum registro de Faturamento Efetivo pendente encontrado.")

                with qtd_di:
                    st.markdown("**Qtd**")
                    st.markdown(f"## {total_di}")

                    for nome_di, qtd_farol_di in contagem_di.items():
                        if qtd_farol_di:
                            st.markdown(
                                f"{icones_di[nome_di]} **{nome_di}: {qtd_farol_di}**"
                            )

                # ------------------------------------------
                # TABELA DETALHADA
                # ------------------------------------------
                colunas_di = [
                    "currentPhase",
                    "referencia_cliente",
                    "referencia_pibernat",
                    "responsavel",
                    "planta_do_importador",
                    "categoria",
                    "nome_do_exportador",
                    "modal",
                    "REALIZACAO_ST0004_PROCESSO_EM_FATURAMENTO",
                    "REALIZACAO_ST0005_PROCESSO_FATURADO",
                    "Dias",
                    "Farol",
                    "obsDescricao"
                ]

                existentes_di = [c for c in colunas_di if c in dados_di.columns]

                tabela_di = dados_di[existentes_di].copy().rename(columns={
                    "currentPhase": "Status",
                    "referencia_cliente": "Referência Cliente",
                    "referencia_pibernat": "Referência Pibernat",
                    "responsavel": "Responsável",
                    "planta_do_importador": "Planta",
                    "categoria": "Categoria",
                    "nome_do_exportador": "Exportador",
                    "modal": "Modal",
                    "REALIZACAO_ST0004_PROCESSO_EM_FATURAMENTO": "Data Processo em Faturamento",
                    "REALIZACAO_ST0005_PROCESSO_FATURADO": "Data Faturamento",                    
                    "obsDescricao": "Observação"
                })

                for coluna_di in ["Data Processo em Faturamento", "Data Faturamento"]:
                    if coluna_di in tabela_di.columns:
                        tabela_di[coluna_di] = (
                            pd.to_datetime(
                                tabela_di[coluna_di], errors="coerce", utc=True
                            )
                            .dt.tz_convert("America/Sao_Paulo")
                            .dt.strftime("%d/%m/%Y")
                            .fillna("")
                        )

                st.dataframe(
                    tabela_di.style.map(estilizar_farol, subset=["Farol"]),
                    use_container_width=True,
                    hide_index=True
                )  
                       
