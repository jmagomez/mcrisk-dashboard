"""Barra lateral: amostragem, semente e replicacoes."""

from __future__ import annotations

import streamlit as st

from telas.comum import Controles


def mostrar() -> Controles:
    st.header("Configuração")

    iteracoes = st.number_input(
        "Iterações",
        min_value=100,
        max_value=1_000_000,
        value=10_000,
        step=1_000,
        help=(
            "O erro de amostragem cai com 1/sqrt(n): quadruplicar as iterações "
            "reduz o erro pela metade. Iterações NÃO corrigem erros de premissa."
        ),
    )

    metodo = st.selectbox(
        "Método de amostragem",
        options=["lhs", "mc", "lhs_median"],
        format_func=lambda m: {
            "lhs": "Latin Hypercube (recomendado)",
            "mc": "Monte Carlo simples",
            "lhs_median": "Latin Hypercube (mediana do estrato)",
        }[m],
        help=(
            "LHS estratifica cada marginal e atinge a mesma precisão com menos "
            "iterações (McKay et al., 1979). Em troca, as iterações deixam de "
            "ser independentes."
        ),
    )

    seed = int(
        st.number_input(
            "Semente aleatória",
            min_value=0,
            max_value=2**31 - 1,
            value=12345,
            help="Mesma semente + mesma especificação = resultado idêntico.",
        )
    )

    st.divider()
    st.caption("**Erro de simulação**")
    usar_replicas = st.checkbox(
        "Rodar replicações independentes",
        value=False,
        help=(
            "Sob LHS o erro padrão s/sqrt(n) NÃO é válido, porque as iterações "
            "são dependentes. Replicações independentes são a forma correta de "
            "medir o erro. O custo de tempo é proporcional ao número de réplicas."
        ),
    )
    n_replicas = int(
        st.number_input(
            "Número de replicações",
            min_value=2,
            max_value=100,
            value=10,
            disabled=not usar_replicas,
        )
    )

    st.divider()
    st.caption(
        "Reimplementação aberta de técnicas padrão de análise de risco. "
        "Sem afiliação com a Lumivero/@RISK. Leia `LIMITATIONS.md` antes de "
        "usar em decisão real."
    )

    return Controles(
        iteracoes=int(iteracoes),
        metodo=metodo,
        seed=seed,
        usar_replicas=usar_replicas,
        n_replicas=n_replicas,
    )
