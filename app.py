"""
Dashboard de simulacao de Monte Carlo para analise quantitativa de risco.

Execute com:  streamlit run app.py

O app NAO vem com numeros pre-preenchidos. Todo valor exibido vem de algo
que voce digitou ou de um arquivo que voce carregou.
"""

from __future__ import annotations

import streamlit as st

from telas import ajuste, correlacao, lateral, metodologia, modelo, resultados, variaveis
from telas.comum import iniciar_estado

st.set_page_config(
    page_title="Monte Carlo - Análise de Risco",
    page_icon="\U0001F4CA",
    layout="wide",
)

iniciar_estado()

with st.sidebar:
    controles = lateral.mostrar()

st.title("Simulação de Monte Carlo para Análise de Risco")
st.caption(
    "Substitui valores fixos por distribuições de probabilidade e propaga a "
    "incerteza até o resultado. Metodologia e referências na aba 6."
)

aba_vars, aba_corr, aba_modelo, aba_result, aba_ajuste, aba_metodo = st.tabs(
    [
        "1 · Variáveis",
        "2 · Correlação",
        "3 · Modelo",
        "4 · Resultados",
        "5 · Ajuste a dados",
        "6 · Metodologia",
    ]
)

with aba_vars:
    variaveis.mostrar()
with aba_corr:
    correlacao.mostrar()
with aba_modelo:
    modelo.mostrar(controles)
with aba_result:
    resultados.mostrar(controles)
with aba_ajuste:
    ajuste.mostrar(controles)
with aba_metodo:
    metodologia.mostrar()
