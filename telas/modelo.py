"""Aba 3: formula de saida e o botao que roda a simulacao."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from mcrisk.engine import run, run_replicates
from mcrisk.formato import br
from mcrisk.formula import FUNC_HELP, validate_formula
from telas.comum import Controles, montar_spec, rotulos_duplicados, variaveis_validas


def mostrar(controles: Controles) -> None:
    st.subheader("Fórmula da saída")
    vv = variaveis_validas()
    dups = rotulos_duplicados(vv)

    if dups:
        st.error(
            "Renomeie os rótulos repetidos na aba 1 antes de rodar: "
            + ", ".join(f"`{d}`" for d in dups),
            icon="\U0001F6AB",
        )
        ok = False
    elif not vv:
        st.info("Defina ao menos uma variável válida na aba 1.")
        ok = False
    else:
        st.markdown(
            "Escreva a expressão que combina as entradas no resultado de "
            "interesse (lucro, VPL, custo total, duração do projeto)."
        )
        st.code(" · ".join(f"{x.name}" for x in vv), language=None)

        st.session_state["formula"] = st.text_input(
            "Expressão",
            value=st.session_state["formula"],
            placeholder="ex.: (preço - custo_unitario) * volume - custo_fixo",
        )

        with st.expander("Funções disponíveis"):
            st.table(
                pd.DataFrame(
                    {"função": FUNC_HELP.keys(), "descrição": FUNC_HELP.values()}
                )
            )
            st.caption(
                "A expressão é analisada com o módulo `ast` e apenas as "
                "construções acima são aceitas. Não há `eval` cru: strings "
                "arbitrárias não conseguem executar código."
            )

        nomes = [x.name for x in vv]
        if st.session_state["formula"]:
            ok, msg = validate_formula(st.session_state["formula"], nomes)
            (st.success if ok else st.error)(msg, icon="✅" if ok else "\U0001F6AB")
        else:
            ok = False

        st.divider()
        nome_saida = st.text_input("Nome do resultado", value="Resultado")

        col1, col2 = st.columns([1, 3])
        rodar = col1.button(
            "▶ Rodar simulação",
            type="primary",
            disabled=not ok,
            width="stretch",
        )

        if rodar:
            spec = montar_spec(vv, controles)
            try:
                with st.spinner("Simulando..."):
                    if controles.usar_replicas:
                        res, outs = run_replicates(spec, replicates=controles.n_replicas)
                        st.session_state["replicas"] = outs
                    else:
                        res = run(spec)
                        st.session_state["replicas"] = None
                st.session_state["resultado"] = res
                st.session_state["nome_saida"] = nome_saida
                st.success(
                    f"Simulação concluída: {br(res.n, ',')} iterações. Veja a aba 4.",
                    icon="✅",
                )
            except Exception as e:
                st.error(f"Falha na simulação: {e}", icon="\U0001F6AB")
