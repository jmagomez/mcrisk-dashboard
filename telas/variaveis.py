"""Aba 1: entradas incertas e suas distribuicoes."""

from __future__ import annotations

import streamlit as st

from mcrisk import distributions as dists
from mcrisk.formato import br
from mcrisk.formula import sanitize_variable_name
from telas.comum import (
    construir_variavel,
    mostrar_leitura,
    novo_id,
    parse_lista,
    previa_distribuicao,
    rotulos_duplicados,
    variaveis_validas,
)


def mostrar() -> None:
    st.subheader("Defina as entradas incertas")
    st.markdown(
        "Cada variável recebe um nome utilizável na fórmula da aba 3. "
        "Nenhum valor é sugerido: os números precisam vir da sua evidência "
        "(dados históricos, cotações, elicitação com especialistas)."
    )

    if st.button("➕ Adicionar variável", type="primary"):
        st.session_state["vars"].append(
            {
                "id": novo_id(),
                "label": "",
                "name": "",
                "dist": "pert",
                "params": {},
                "values": "",
                "probs": "",
                "data": "",
            }
        )
        st.rerun()

    if not st.session_state["vars"]:
        st.info(
            "Nenhuma variável definida. Comece adicionando uma — por exemplo, o "
            "preço unitário, o custo de uma atividade ou a duração de uma etapa."
        )

    opcoes = [(s.key, s.label) for s in dists.list_distributions()] + list(
        dists.SPECIAL_KINDS.items()
    )
    chaves = [k for k, _ in opcoes]
    rotulos = dict(opcoes)

    remover = None
    for idx, v in enumerate(st.session_state["vars"]):
        titulo = v["label"] or f"Variável {idx + 1} (sem rótulo)"
        with st.expander(f"**{titulo}**", expanded=not v["label"]):
            c1, c2, c3 = st.columns([2, 3, 1])
            with c1:
                v["label"] = st.text_input(
                    "Rótulo",
                    value=v["label"],
                    key=f"lab{v['id']}",
                    placeholder="ex.: Preço unitário",
                )
                v["name"] = sanitize_variable_name(v["label"] or f"var{idx + 1}")
                st.caption(f"Nome na fórmula: `{v['name']}`")
            with c2:
                v["dist"] = st.selectbox(
                    "Distribuição",
                    options=chaves,
                    index=chaves.index(v["dist"]) if v["dist"] in chaves else 0,
                    format_func=lambda k: rotulos[k],
                    key=f"dist{v['id']}",
                )
            with c3:
                st.write("")
                st.write("")
                if st.button("\U0001F5D1️", key=f"del{v['id']}", help="Remover variável"):
                    remover = idx

            if v["dist"] == "discrete_custom":
                cc1, cc2 = st.columns(2)
                v["values"] = cc1.text_input(
                    "Valores (separados por ; ou vírgula)",
                    value=v["values"],
                    key=f"val{v['id']}",
                    placeholder="ex.: 0, 1000, 5000",
                )
                v["probs"] = cc2.text_input(
                    "Probabilidades",
                    value=v["probs"],
                    key=f"prb{v['id']}",
                    placeholder="ex.: 0.7, 0.2, 0.1",
                )
                mostrar_leitura(v["values"], v["probs"])
                ps = parse_lista(v["probs"])
                if ps and abs(sum(ps) - 1.0) > 1e-9:
                    st.warning(
                        f"As probabilidades somam {br(sum(ps), '.6g')}, não 1. Elas serão "
                        f"normalizadas, o que altera os valores efetivos em "
                        f"relação ao que você digitou.",
                        icon="⚠️",
                    )
            elif v["dist"] == "empirical":
                v["data"] = st.text_area(
                    "Série histórica (um valor por linha, ou separados por ; ou vírgula)",
                    value=v["data"],
                    key=f"dat{v['id']}",
                    height=90,
                )
                mostrar_leitura(v["data"])
                st.warning(
                    "A reamostragem empírica NUNCA gera valores fora do "
                    "mínimo/máximo observados. Se o risco relevante está na cauda, "
                    "este método o subestima por construção. Considere ajustar uma "
                    "distribuição paramétrica na aba 5.",
                    icon="⚠️",
                )
            else:
                spec = dists.get(v["dist"])
                cols = st.columns(min(len(spec.params), 4))
                for i, p in enumerate(spec.params):
                    with cols[i % len(cols)]:
                        atual = v["params"].get(p.name, p.default)
                        v["params"][p.name] = st.number_input(
                            p.label,
                            value=float(atual) if atual is not None else None,
                            key=f"p{v['id']}_{p.name}",
                            help=p.help or None,
                            format="%.6g",
                            placeholder="obrigatório",
                        )
                if spec.notes:
                    st.info(spec.notes, icon="ℹ️")
                if spec.reference:
                    st.caption(f"Referência: {spec.reference}")

            if v["label"]:
                var = construir_variavel(v)
                errs = var.validate()
                if errs:
                    st.error("  \n".join(f"• {e}" for e in errs), icon="\U0001F6AB")
                else:
                    previa_distribuicao(var, chave=str(v["id"]))
            else:
                st.caption("Informe um rótulo para habilitar a prévia.")

    if remover is not None:
        st.session_state["vars"].pop(remover)
        st.rerun()

    vv = variaveis_validas()
    dups = rotulos_duplicados(vv)
    if dups:
        st.error(
            "Rótulos repetidos: "
            + ", ".join(f"`{d}`" for d in dups)
            + ". Rótulos iguais viram o mesmo nome na fórmula, e a simulação não "
            "teria como saber a qual das variáveis você se refere. Renomeie "
            "antes de continuar.",
            icon="\U0001F6AB",
        )
    elif vv:
        st.success(
            f"{len(vv)} variável(is) pronta(s): "
            + ", ".join(f"`{x.name}`" for x in vv),
            icon="✅",
        )
