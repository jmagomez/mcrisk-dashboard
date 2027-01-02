"""Aba 5: ajuste de distribuicoes a dados historicos."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import charts
from mcrisk import entrada, fitting
from mcrisk.formato import br
from telas.comum import (
    COLUNAS,
    COR,
    Controles,
    figura_br,
    fmt,
    mostrar_leitura,
    nome_estatistica,
    parse_lista,
    tabela_br,
)


def mostrar(controles: Controles) -> None:
    st.subheader("Ajustar distribuições a dados históricos")
    st.markdown(
        "Carregue uma série e compare candidatas por máxima verossimilhanca. "
        "Use o resultado para escolher a distribuição de uma variável na aba 1."
    )

    origem = st.radio(
        "Origem dos dados", ["Colar valores", "Arquivo CSV"], horizontal=True
    )
    dados: list[float] = []

    if origem == "Colar valores":
        txt = st.text_area(
            "Valores (um por linha, ou separados por ; ou vírgula)", height=130, key="fit_txt"
        )
        mostrar_leitura(txt)
        dados = parse_lista(txt)
    else:
        up = st.file_uploader("Arquivo CSV", type=["csv"])
        if up is not None:
            bruto = up.getvalue()
            try:
                texto_csv = bruto.decode("utf-8")
            except UnicodeDecodeError:
                # O Excel em portugues costuma gravar CSV em windows-1252.
                texto_csv = bruto.decode("cp1252", errors="replace")
            colunas = entrada.ler_csv(texto_csv)
            if not colunas:
                st.error("Nenhuma coluna numérica encontrada no arquivo.")
            else:
                col = st.selectbox(
                    "Coluna",
                    range(len(colunas)),
                    format_func=lambda i: (
                        f"{colunas[i].nome} ({len(colunas[i].valores)} valores)"
                    ),
                )
                dados = colunas[col].valores

    if len(dados) < 5:
        st.info("São necessárias ao menos 5 observações numéricas.")
    else:
        desc = fitting.describe_data(dados)
        cc = st.columns(len(desc))
        for i, (k, val) in enumerate(desc.items()):
            cc[i].metric(nome_estatistica(k), f"{int(val)}" if k == "n" else fmt(val, 4))

        if desc["n"] < 30:
            st.warning(
                f"Apenas {int(desc['n'])} observações. Com amostras pequenas, o "
                f"ranking entre distribuições é instável e os testes de aderência "
                f"têm pouco poder: quase nenhuma candidata será rejeitada. Trate o "
                f"resultado como exploratório.",
                icon="⚠️",
            )

        candidatas = st.multiselect(
            "Candidatas",
            options=list(fitting.FITTABLE),
            default=[
                k
                for k in ["normal", "lognormal", "gamma", "weibull", "logistic", "gumbel_r"]
                if k in fitting.FITTABLE
            ],
        )
        b = st.select_slider(
            "Réplicas de bootstrap para o p-valor",
            options=[0, 100, 200, 500, 1000],
            value=200,
            help=(
                "0 desliga o teste. O bootstrap paramétrico é a única forma "
                "correta de obter p-valor quando os parâmetros são estimados dos "
                "mesmos dados. Custa tempo proporcional ao número de réplicas."
            ),
        )

        # O resultado precisa sobreviver aos reruns: `st.button` so devolve True
        # no rerun do proprio clique. Sem guardar em session_state, qualquer
        # interacao posterior — inclusive o seletor "Inspecionar ajuste", que
        # faz parte deste bloco — apagaria a tabela inteira da tela.
        if st.button("Ajustar", type="primary") and candidatas:
            with st.spinner("Ajustando e reamostrando..."):
                resultados = fitting.fit_many(
                    dados,
                    candidatas,
                    bootstrap=int(b),
                    rng=np.random.default_rng(controles.seed),
                )
            st.session_state["ajuste"] = {
                "resultados": resultados,
                "dados": list(dados),
                "candidatas": list(candidatas),
                "bootstrap": int(b),
            }
            # Incerteza e mistura sao do ajuste anterior, talvez de outros dados.
            st.session_state["incerteza"] = None
            st.session_state["ver_media_modelos"] = False

        aj = st.session_state.get("ajuste")
        if aj is not None and aj["dados"] != list(dados):
            st.info(
                "Os dados mudaram desde o último ajuste. Clique em **Ajustar** "
                "para recalcular.",
                icon="ℹ️",
            )
        elif aj is not None:
            resultados = aj["resultados"]
            if not resultados:
                st.error("Nenhum ajuste convergiu para as candidatas selecionadas.")
            else:
                pesos = fitting.akaike_weights(resultados)
                tab = pd.DataFrame([r.as_record() for r in resultados])
                tab.insert(1, "peso_akaike", pesos)
                st.dataframe(tabela_br(tab), hide_index=True, column_config=COLUNAS, width="stretch")

                st.info(
                    "**Como ler esta tabela.** AIC/BIC apenas ORDENAM as "
                    "candidatas: a primeira colocada pode ainda ser um ajuste "
                    "ruim. O peso de Akaike é evidência RELATIVA dentro do "
                    "conjunto testado. O p-valor por bootstrap é o único número "
                    "aqui que responde 'este modelo é compatível com os dados?' — "
                    "valores baixos (< 0,05) indicam incompatibilidade. Sempre "
                    "confira o Q-Q plot abaixo.",
                    icon="ℹ️",
                )

                melhor = resultados[0]
                if pesos[0] < 0.6 and len(resultados) > 1:
                    st.warning(
                        f"O peso de Akaike da primeira colocada é {br(pesos[0], '.2f')}: "
                        f"os dados não distinguem claramente entre as candidatas. "
                        f"Escolher apenas a vencedora subestima a incerteza de "
                        f"modelo. Considere rodar a simulação com mais de uma "
                        f"distribuição e comparar os resultados.",
                        icon="⚠️",
                    )
                if melhor.ks_pvalue_bootstrap is not None and melhor.ks_pvalue_bootstrap < 0.05:
                    st.error(
                        f"Mesmo a distribuição melhor colocada é rejeitada pelo "
                        f"teste K-S (p = {br(melhor.ks_pvalue_bootstrap, '.3f')}). Nenhuma "
                        f"candidata descreve bem estes dados — usar qualquer uma "
                        f"delas na simulação propaga um erro de especificação.",
                        icon="\U0001F6AB",
                    )

                falhos = [f"{r.name}: {r.message}" for r in resultados if not r.converged]
                if falhos:
                    st.caption("Fora do ranking — " + "; ".join(falhos))

                escolhida = st.selectbox(
                    "Inspecionar ajuste",
                    [r.name for r in resultados if r.params],
                    key="ajuste_inspecionar",
                )
                r = next(x for x in resultados if x.name == escolhida)
                gg1, gg2 = st.columns(2)

                x = np.asarray(aj["dados"], dtype=float)
                x = x[np.isfinite(x)]
                fr = fitting.FITTABLE[r.dist_key](*r.params)
                grade = np.linspace(x.min(), x.max(), 400)
                figd = go.Figure()
                figd.add_trace(
                    go.Histogram(
                        x=x,
                        histnorm="probability density",
                        nbinsx=min(50, max(10, int(np.sqrt(x.size)))),
                        name="dados",
                        marker_color=COR["neutro"],
                        opacity=0.6,
                    )
                )
                figd.add_trace(
                    go.Scatter(
                        x=grade,
                        y=fr.pdf(grade),
                        mode="lines",
                        name=r.name,
                        line=dict(color=COR["principal"], width=3),
                    )
                )
                figd.update_layout(
                    height=360, margin=dict(l=0, r=0, t=30, b=0), title="Densidade"
                )
                gg1.plotly_chart(figura_br(figd), width="stretch", key="ajuste_densidade")

                teo, amo = fitting.qq_points(x, r)
                lim = [min(teo.min(), amo.min()), max(teo.max(), amo.max())]
                figq = go.Figure()
                figq.add_trace(
                    go.Scattergl(
                        x=teo,
                        y=amo,
                        mode="markers",
                        marker=dict(size=5, color=COR["principal"], opacity=0.6),
                        name="quantis",
                    )
                )
                figq.add_trace(
                    go.Scatter(
                        x=lim,
                        y=lim,
                        mode="lines",
                        line=dict(dash="dash", color=COR["alerta"]),
                        name="ajuste perfeito",
                    )
                )
                figq.update_layout(
                    height=360,
                    margin=dict(l=0, r=0, t=30, b=0),
                    title="Q-Q plot",
                    xaxis_title="quantis teóricos",
                    yaxis_title="quantis amostrais",
                )
                gg2.plotly_chart(figura_br(figq), width="stretch", key="ajuste_qq")
                st.caption(
                    "No Q-Q plot, olhe especialmente as PONTAS. Desvios no centro "
                    "quase não afetam a decisão; desvios na cauda mudam "
                    "completamente o VaR e a probabilidade de cenários extremos."
                )

                st.markdown(
                    f"**Parâmetros ajustados ({r.name}):** "
                    f"`{'; '.join(br(p, '.6g') for p in r.params)}` — na "
                    f"parametrização loc/scale do `scipy.stats`. Confira a "
                    f"correspondência antes de transcrever para a aba 1."
                )

                # ---------------- incerteza que o ajuste pontual descarta ----
                st.markdown("---")
                st.subheader("O que o ajuste pontual esconde")
                st.caption(
                    "Levar só os parâmetros vencedores para a aba 1 descarta duas "
                    "fontes de incerteza, e as duas empurram o resultado na mesma "
                    "direção: para MENOS incerteza do que existe."
                )
                _ia, _ib = st.tabs(
                    ["Incerteza de parâmetro", "Incerteza de modelo"]
                )

                with _ia:
                    st.caption(
                        "Os parâmetros vieram de uma amostra finita. Bootstrap "
                        "não paramétrico: reamostra as observações com reposição "
                        "e reajusta em cada réplica. Não paramétrico de propósito "
                        "— o bootstrap paramétrico simularia do próprio modelo "
                        "ajustado e, se ele estiver errado, devolveria um "
                        "intervalo estreito e igualmente errado."
                    )
                    _nb = st.select_slider(
                        "Réplicas de bootstrap", options=[50, 100, 200, 500],
                        value=200, key="inc_reps",
                    )
                    if st.button("Estimar incerteza dos parâmetros",
                                 key="btn_inc_param"):
                        try:
                            with st.spinner("Reamostrando e reajustando..."):
                                _inc = fitting.parameter_uncertainty(
                                    aj["dados"], r.dist_key, replicas=int(_nb),
                                    rng=np.random.default_rng(controles.seed),
                                )
                        except ValueError as exc:
                            st.error(str(exc), icon="\U0001F6AB")
                        else:
                            st.session_state["incerteza"] = _inc
                    _inc = st.session_state.get("incerteza")
                    if _inc is not None and _inc.dist_key == r.dist_key:
                        for _a in _inc.avisos:
                            st.warning(_a, icon="⚠️")
                        st.dataframe(
                            tabela_br(pd.DataFrame(_inc.as_records())), hide_index=True, column_config=COLUNAS,
                            width="stretch",
                        )
                        _rng = np.random.default_rng(controles.seed)
                        _n_cmp = 60_000
                        _pontual = fitting.FITTABLE[r.dist_key].rvs(
                            *r.params, size=_n_cmp, random_state=_rng
                        )
                        _preditiva = fitting.simular_com_incerteza(
                            _inc, _n_cmp, np.random.default_rng(controles.seed + 1)
                        )
                        st.plotly_chart(
                            figura_br(charts.overlay(
                                [_pontual, _preditiva],
                                ["parâmetros pontuais", "com incerteza de parâmetro"],
                                cumulativa=True,
                                titulo="O efeito na cauda",
                            )),
                            width="stretch",
                        )
                        _lin = []
                        for _q in (90, 95, 99, 99.9):
                            _a1 = float(np.percentile(_pontual, _q))
                            _a2 = float(np.percentile(_preditiva, _q))
                            _lin.append({
                                "percentil": f"P{br(_q, 'g')}",
                                "pontual": _a1,
                                "com incerteza": _a2,
                                "diferença %": (
                                    (_a2 - _a1) / abs(_a1) * 100.0 if _a1 else float("nan")
                                ),
                            })
                        st.dataframe(tabela_br(pd.DataFrame(_lin)), hide_index=True, column_config=COLUNAS,
                                     width="stretch")
                        st.caption(
                            "O efeito cresce com a raridade do percentil e "
                            "encolhe com o tamanho da amostra — é proporcional a "
                            "1/n na variância. Com muitos dados a diferença "
                            "desaparece, e nesse caso ignorar a incerteza de "
                            "parâmetro passa a ser defensável."
                        )

                with _ib:
                    if len(resultados) < 2:
                        st.info(
                            "É preciso mais de uma candidata ajustada para haver "
                            "incerteza de modelo."
                        )
                    else:
                        st.caption(
                            "Quando os pesos de Akaike ficam repartidos, os dados "
                            "não escolheram. Rodar só com a vencedora apresenta "
                            "como certa uma decisão que foi quase empate — e o "
                            "desempate cai na cauda, que é onde há menos "
                            "observações para decidir."
                        )
                        _ver_ma = st.button(
                            "Combinar as candidatas por peso de Akaike",
                            key="btn_model_avg",
                        )
                        if _ver_ma:
                            st.session_state["ver_media_modelos"] = True
                        try:
                            _ma = fitting.model_average(resultados)
                        except ValueError as exc:
                            st.error(str(exc), icon="\U0001F6AB")
                            _ma_ok = False
                        else:
                            _ma_ok = True
                            for _a in _ma.avisos:
                                st.info(_a, icon="ℹ️")
                            st.dataframe(
                                tabela_br(pd.DataFrame(_ma.as_records())), hide_index=True, column_config=COLUNAS,
                                width="stretch",
                            )
                        if _ma_ok and st.session_state.get("ver_media_modelos"):
                            _n_cmp = 60_000
                            _so_vencedora = fitting.FITTABLE[
                                resultados[0].dist_key
                            ].rvs(*resultados[0].params, size=_n_cmp,
                                  random_state=np.random.default_rng(controles.seed))
                            _mistura = fitting.simular_media_de_modelos(
                                _ma, _n_cmp, np.random.default_rng(controles.seed + 2)
                            )
                            st.plotly_chart(
                                figura_br(charts.overlay(
                                    [_so_vencedora, _mistura],
                                    ["só a vencedora", "média de modelos"],
                                    cumulativa=True,
                                    titulo="O efeito na cauda",
                                )),
                                width="stretch",
                            )
                            _lin = []
                            for _q in (90, 95, 99, 99.9):
                                _a1 = float(np.percentile(_so_vencedora, _q))
                                _a2 = float(np.percentile(_mistura, _q))
                                _lin.append({
                                    "percentil": f"P{br(_q, 'g')}",
                                    "só a vencedora": _a1,
                                    "média de modelos": _a2,
                                    "diferença %": (
                                        (_a2 - _a1) / abs(_a1) * 100.0
                                        if _a1 else float("nan")
                                    ),
                                })
                            st.dataframe(tabela_br(pd.DataFrame(_lin)), hide_index=True, column_config=COLUNAS,
                                         width="stretch")
                            st.caption(
                                "A mistura sorteia a FAMÍLIA a cada iteração, "
                                "ponderada pelos pesos de Akaike. Fazer a média "
                                "dos quantis das candidatas seria diferente e "
                                "errado: produziria uma curva que não é a "
                                "preditiva de nada e que tem cauda mais leve que "
                                "a mais pesada das candidatas."
                            )
