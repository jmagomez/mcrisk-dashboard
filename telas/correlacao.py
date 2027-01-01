"""Aba 2: grade de correlacao e esquema de dependencia."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from mcrisk import copula as copula_mod
from mcrisk import correlation as corr_mod
from mcrisk.formato import br
from telas.comum import base_da_correlacao, rotulos_duplicados, tabela_br, validas_com_id


def mostrar() -> None:
    st.subheader("Correlação entre as entradas")
    validas = validas_com_id()
    vv = [var for _, var in validas]
    dups = rotulos_duplicados(vv)

    if dups:
        st.error(
            "Há rótulos repetidos ("
            + ", ".join(f"`{d}`" for d in dups)
            + "). Renomeie as variáveis na aba 1 para poder especificar "
            "correlações.",
            icon="\U0001F6AB",
        )
    elif len(vv) < 2:
        st.info("Defina ao menos duas variáveis válidas para especificar correlações.")
    else:
        st.markdown(
            "Informe a correlação de **posto (Spearman)** desejada. O método de "
            "Iman-Conover (1982) reordena as amostras para atingir esse alvo "
            "**preservando as marginais exatamente**."
        )
        st.warning(
            "Tratar entradas correlacionadas como independentes é um dos erros "
            "mais caros em análise de risco: subestima a variância da saída "
            "quando a correlação é positiva e superestima quando é negativa. "
            "Correlação também não é causalidade — impor uma correlação não "
            "modela o mecanismo que a produz.",
            icon="⚠️",
        )

        nomes = [x.label for x in vv]
        ids = [i for i, _ in validas]

        st.session_state["usar_corr"] = st.checkbox(
            "Aplicar correlação na simulação", value=st.session_state["usar_corr"]
        )

        base = base_da_correlacao(ids, nomes)
        editado = st.data_editor(
            base,
            key=f"corr_grade_{st.session_state['corr_versao']}",
            width="stretch",
            disabled=not st.session_state["usar_corr"],
            column_config={
                n: st.column_config.NumberColumn(
                    n, min_value=-1.0, max_value=1.0, step=0.05, format="%.3f"
                )
                for n in nomes
            },
        )
        st.session_state["corr_df"] = editado
        st.session_state["corr_pares"].update(
            {(a, b): editado.iat[i, j]
             for i, a in enumerate(ids) for j, b in enumerate(ids) if i != j}
        )
        st.caption(
            "Preencha apenas o triângulo superior ou inferior — o lado preenchido "
            "é espelhado no outro. A diagonal é forçada em 1. Se você preencher "
            "os dois lados com valores diferentes, o app avisa em vez de escolher "
            "por conta própria."
        )

        C, conflitos = corr_mod.mirror_triangle(editado.to_numpy(dtype=float))
        if conflitos:
            st.warning(
                "Valores conflitantes nos dois triângulos (será usado o valor "
                "acima da diagonal): "
                + "; ".join(
                    f"{nomes[i]} x {nomes[j]}: {br(a, '.3f')} acima, {br(b, '.3f')} abaixo"
                    for i, j, a, b in conflitos
                ),
                icon="⚠️",
            )
        problemas = corr_mod.check_correlation_matrix(C)
        if problemas:
            st.error("  \n".join(f"• {p}" for p in problemas), icon="\U0001F6AB")
            reparada = corr_mod.nearest_psd_correlation(C)
            st.markdown("**Matriz positiva semidefinida mais próxima (Higham, 2002):**")
            st.dataframe(
                tabela_br(pd.DataFrame(np.round(reparada, 4), index=nomes, columns=nomes)),
                width="stretch",
            )
            st.caption(
                "Se você rodar a simulação assim, esta matriz reparada será usada "
                "e as correlações efetivas DIFERIRÃO das que você pediu."
            )
        elif st.session_state["usar_corr"]:
            st.success("Matriz válida e internamente consistente.", icon="✅")
            st.markdown("**Matriz efetivamente usada (após o espelhamento):**")
            st.dataframe(
                tabela_br(pd.DataFrame(np.round(C, 4), index=nomes, columns=nomes)),
                width="stretch",
            )

        st.markdown("---")
        st.markdown("**Como a dependência é imposta**")
        esquemas = {
            "iman_conover": "Iman-Conover (posto) — padrão",
            "gaussian": "Cópula Gaussiana",
            "t": "Cópula t de Student",
            "clayton": "Cópula Clayton (cauda inferior)",
            "gumbel": "Cópula Gumbel (cauda superior)",
            "frank": "Cópula Frank (sem cauda)",
        }
        dep = st.radio(
            "Esquema",
            list(esquemas),
            format_func=lambda k: esquemas[k],
            horizontal=False,
            disabled=not st.session_state["usar_corr"],
            key="dependence",
            help=(
                "Iman-Conover reordena as amostras: preserva as marginais "
                "exatamente e não supõe forma de dependência. As cópulas dão "
                "forma declarada à dependência — e só a t produz eventos "
                "extremos simultâneos."
            ),
        )
        if dep == "t":
            gl = st.slider(
                "Graus de liberdade da cópula t",
                min_value=2.0, max_value=50.0, value=5.0, step=0.5,
                key="copula_df",
                help="Menos graus de liberdade = cauda conjunta mais pesada.",
            )
            if st.session_state["usar_corr"] and len(nomes) >= 2:
                rho_max = float(np.max(np.abs(C - np.eye(len(nomes)))))
                lam = copula_mod.tail_dependence_t(rho_max, gl)
                st.info(
                    f"Com o maior |rho| da sua matriz ({br(rho_max, '.2f')}) e {br(gl, 'g')} graus "
                    f"de liberdade, o coeficiente de dependência de cauda é "
                    f"**{br(lam, '.3f')}**: em cerca de {br(lam, '.1%')} das vezes em que uma "
                    f"variável atinge um extremo, a outra também atinge. Sob cópula "
                    f"Gaussiana esse número é **zero** para qualquer correlação menor "
                    f"que 1 — e essa é a diferença entre as duas escolhas.",
                    icon="💡",
                )
        elif dep == "gaussian":
            st.caption(
                "Cópula Gaussiana: dependência de cauda ZERO para qualquer "
                "correlação < 1. Extremos conjuntos ficam assintoticamente "
                "independentes — foi a crítica central a modelagem de crédito "
                "estruturado antes de 2008."
            )
        elif dep in copula_mod.ARQUIMEDIANAS:
            rho_medio = copula_mod.rho_medio_fora_da_diagonal(C)
            dispersao = copula_mod.dispersao_fora_da_diagonal(C)
            if rho_medio <= 0:
                st.error(
                    f"As cópulas arquimedianas deste app só representam "
                    f"dependência POSITIVA, e o rho médio da sua matriz é "
                    f"{br(rho_medio, '.3f')}. Use Gaussiana ou t.",
                    icon="\U0001F6AB",
                )
            else:
                try:
                    theta = copula_mod.theta_from_spearman(dep, rho_medio)
                except ValueError as exc:
                    st.error(str(exc), icon="\U0001F6AB")
                else:
                    lam_inf, lam_sup = copula_mod.tail_dependence_archimedean(
                        dep, theta
                    )
                    tau = copula_mod.tau_from_theta(dep, theta)
                    m1, m2, m3 = st.columns(3)
                    m1.metric("theta calibrado", f"{br(theta, '.4g')}")
                    m2.metric("lambda inferior", f"{br(lam_inf, '.4f')}")
                    m3.metric("lambda superior", f"{br(lam_sup, '.4f')}")
                    st.caption(
                        f"Calibrado a partir do rho médio {br(rho_medio, '.4f')} "
                        f"(tau de Kendall = {br(tau, '.4f')}). Ao contrário da t, que "
                        f"é radialmente simétrica, estas famílias colocam a "
                        f"dependência em UM lado só — e o lado é a escolha "
                        f"que você está fazendo aqui."
                    )
                    if dispersao > 1e-9:
                        st.warning(
                            f"Esta família é PERMUTÁVEL: um único parâmetro "
                            f"governa todos os pares. Seus rho variam em "
                            f"{br(dispersao, '.3f')} entre os pares, e essa "
                            f"heterogeneidade será DESCARTADA — todos os pares "
                            f"receberão {br(rho_medio, '.4f')}. Se a diferença entre os "
                            f"pares importa, use Gaussiana ou t.",
                            icon="⚠️",
                        )
