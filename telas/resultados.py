"""Aba 4: o que a simulacao respondeu, com o erro que a acompanha."""

from __future__ import annotations

import io
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import charts
from mcrisk import convergence as conv_mod
from mcrisk import correlation as corr_mod
from mcrisk import scenarios as scen_mod
from mcrisk import sensitivity, summary
from mcrisk.engine import SimulationResult, to_dataframe
from mcrisk.formato import br
from telas.comum import (
    COLUNAS,
    COR,
    ESTATISTICAS,
    Controles,
    figura_br,
    fmt,
    montar_spec,
    nome_estatistica,
    tabela_br,
    variaveis_validas,
)


def mostrar(controles: Controles) -> None:
    res = st.session_state.get("resultado")
    if res is None:
        st.info("Nenhuma simulação executada ainda. Configure e rode na aba 3.")
        return

    nome_saida = st.session_state.get("nome_saida", "Resultado")
    if repr(montar_spec(variaveis_validas(), controles)) != repr(res.spec):
        st.warning(
            "Você mudou o modelo depois desta simulação. Os números abaixo são "
            "da versão anterior: rode de novo na aba 3 para atualizar.",
            icon="⚠️",
        )
    y = res.output
    d = summary.describe(y)

    for nota in res.notes:
        st.info(nota, icon="ℹ️")

    _estatisticas(res, y, d)
    _erro_de_simulacao(res, y, d)
    _distribuicao(y)
    _diagnostico_de_convergencia(y)
    sres = _sensibilidade(res, nome_saida)
    _correlacao_obtida(res)
    _cenarios(res)
    _iteracoes_suficientes(res)
    _comparar(res, nome_saida)
    _exportar(res, d, sres, nome_saida)


def _estatisticas(res: SimulationResult, y: np.ndarray, d: dict) -> None:
    """Medias, percentis e forma da distribuicao do resultado."""
    st.subheader("Estatísticas do resultado")
    c = st.columns(5)
    c[0].metric("Média", fmt(d["media"]))
    c[1].metric("Desvio-padrão", fmt(d["desvio"]))
    c[2].metric("P5", fmt(d["P5"]))
    c[3].metric("Mediana (P50)", fmt(d["P50"]))
    c[4].metric("P95", fmt(d["P95"]))

    c = st.columns(5)
    c[0].metric("Mínimo", fmt(d["minimo"]))
    c[1].metric("Máximo", fmt(d["maximo"]))
    c[2].metric("Assimetria", fmt(d["assimetria"], 3))
    c[3].metric("Curtose (excesso)", fmt(d["curtose_excesso"], 3))
    c[4].metric("Coef. de variação", fmt(d["coef_variacao"], 3))

    with st.expander("Medidas menos comuns (dispersão assimétrica, moda, convenções)"):
        e1, e2, e3 = st.columns(3)
        e1.metric("Moda", fmt(summary.mode(y)))
        e1.caption("A menos estável das três medidas centrais: depende do binning.")
        e2.metric("Desvio absoluto médio", fmt(summary.mean_absolute_deviation(y)))
        e2.caption("Não eleva ao quadrado: dá muito menos peso aos extremos.")
        e3.metric("Amplitude", fmt(summary.value_range(y)))
        e3.caption("Cresce com o número de iterações; não use para comparar.")
        f1, f2, f3 = st.columns(3)
        f1.metric("Semi-desvio (abaixo da média)", fmt(summary.semi_std(y)))
        f2.metric("Semi-variância", fmt(summary.semi_variance(y)))
        f3.metric("Curtose (Pearson, normal = 3)", fmt(summary.kurtosis_pearson(y), 3))
        razao = (
            d["desvio"] / summary.mean_absolute_deviation(y)
            if summary.mean_absolute_deviation(y) > 0
            else float("nan")
        )
        st.caption(
            f"**Razão desvio/DAM = {fmt(razao, 3)}.** Para a normal ela vale "
            f"{br(np.sqrt(np.pi / 2), '.4f')}. Quanto mais acima disso, mais a "
            f"dispersão está concentrada em poucas observações extremas — o "
            f"que é diagnóstico de cauda pesada, e um aviso de que a média "
            f"e o desvio descrevem mal esta saída."
        )
        st.caption(
            "**Semi-desvio** mede só a dispersão ABAIXO da média. O desvio "
            "comum trata surpresa boa e ruim como equivalentes, o que quase "
            "nunca corresponde à preferência de quem decide."
        )
        st.caption(
            "**Duas convenções de curtose** existem e diferem por exatamente "
            "3. O resto deste app reporta a de excesso (normal = 0); a linha "
            "acima traz a de Pearson (normal = 3), que é a usada pelo @RISK. "
            "Comparar um número com o outro faz uma normal parecer ter cauda "
            "pesada."
        )

    if abs(d["assimetria"]) > 0.5:
        st.warning(
            f"A saída é assimétrica (assimetria = {br(d['assimetria'], '.2f')}). "
            f"A média ({fmt(d['media'])}) não representa bem o caso típico; "
            f"a mediana ({fmt(d['P50'])}) é mais informativa, e as decisões "
            f"deveriam olhar os percentis, não o valor esperado.",
            icon="⚠️",
        )

    # ---------------- correlacao pedida vs. obtida ----------------
    if res.spec.correlation is not None and len(res.names) > 1:
        with st.expander("Correlação pedida vs. obtida"):
            obtida = corr_mod.achieved_spearman(res.inputs)
            alvo = np.asarray(res.spec.correlation, dtype=float)
            linhas = []
            for i in range(len(res.labels)):
                for j in range(i + 1, len(res.labels)):
                    linhas.append(
                        {
                            "par": f"{res.labels[i]} × {res.labels[j]}",
                            "pedida": alvo[i, j],
                            "obtida": obtida[i, j],
                            "diferenca": obtida[i, j] - alvo[i, j],
                        }
                    )
            st.dataframe(
                tabela_br(pd.DataFrame(linhas)), hide_index=True, column_config=COLUNAS, width="stretch"
            )
            st.caption(
                "Iman-Conover atinge a correlação alvo de forma aproximada. "
                "Diferenças na terceira casa são normais; diferenças grandes "
                "indicam que a matriz precisou ser reparada por não ser "
                "positiva semidefinida."
            )


def _erro_de_simulacao(res: SimulationResult, y: np.ndarray, d: dict) -> None:
    """Quanto do numero e ruido de amostragem."""
    st.subheader("Quanto disso é ruído de simulação?")
    replicas = st.session_state.get("replicas")
    if replicas:
        medias = [float(np.mean(o[np.isfinite(o)])) for o in replicas]
        rs = summary.replicate_summary(medias)
        cc = st.columns(4)
        cc[0].metric("Replicações", rs["replicacoes"])
        cc[1].metric("Média das réplicas", fmt(rs["media"]))
        cc[2].metric("Erro padrão (válido)", fmt(rs["erro_padrao"]))
        cc[3].metric(
            "IC 95% da média", f"{fmt(rs['ic_inf'])} a {fmt(rs['ic_sup'])}"
        )
        st.caption(
            "Erro estimado a partir de replicações independentes — válido "
            "tanto para Monte Carlo simples quanto para LHS."
        )
    else:
        se = summary.mc_standard_error(y)
        lo, hi = summary.mean_ci(y)
        cc = st.columns(3)
        cc[0].metric("Erro padrão s/√n", fmt(se))
        cc[1].metric("IC 95% da média", f"{fmt(lo)} a {fmt(hi)}")
        cc[2].metric(
            "n para ±1% da média",
            f"{br(summary.iterations_for_precision(y, abs(d['media']) * 0.01), ',.0f')}"
            if d["media"] != 0
            else "—",
        )
        if res.spec.method != "mc":
            st.warning(
                "Estes números assumem iterações independentes, o que NÃO "
                "vale sob Latin Hypercube. Eles tendem a superestimar o erro "
                "real da média. Para uma medida válida, ative as replicações "
                "independentes na barra lateral.",
                icon="⚠️",
            )


def _distribuicao(y: np.ndarray) -> None:
    """Histograma, acumulada, probabilidades e percentis sob demanda."""
    st.subheader("Distribuição do resultado")
    yf = y[np.isfinite(y)]
    g1, g2 = st.columns(2)

    fig = go.Figure(
        go.Histogram(x=yf, nbinsx=80, marker_color=COR["principal"], opacity=0.85)
    )
    for p, cor in ((5, COR["alerta"]), (50, COR["neutro"]), (95, COR["ok"])):
        fig.add_vline(
            x=float(np.percentile(yf, p)),
            line_dash="dash",
            line_color=cor,
            annotation_text=f"P{p}",
        )
    fig.update_layout(
        height=380,
        margin=dict(l=0, r=0, t=30, b=0),
        title="Histograma",
        bargap=0.02,
        showlegend=False,
    )
    g1.plotly_chart(figura_br(fig), width="stretch")

    xs = np.sort(yf)
    fig2 = go.Figure(
        go.Scatter(
            x=xs,
            y=np.arange(1, xs.size + 1) / xs.size,
            mode="lines",
            line=dict(color=COR["principal"], width=2),
        )
    )
    fig2.update_layout(
        height=380,
        margin=dict(l=0, r=0, t=30, b=0),
        title="Distribuição acumulada (CDF)",
        yaxis_title="P(X ≤ x)",
        showlegend=False,
    )
    g2.plotly_chart(figura_br(fig2), width="stretch")

    # ---------------- percentis e probabilidades ----------------
    p1, p2 = st.columns([3, 2])
    with p1:
        st.markdown("**Percentis com intervalo de confiança de 95%**")
        desc = st.toggle(
            "Convenção descendente (P5 = 5% da probabilidade ACIMA)",
            value=False,
            key="pct_desc",
            help=(
                "Parte da literatura de risco usa a convenção oposta à do "
                "NumPy. 'P5' pode significar o valor com 5% abaixo ou o "
                "valor com 5% acima, e os dois números são muito diferentes "
                "numa cauda."
            ),
        )
        linhas = []
        for p in summary.DEFAULT_PERCENTILES:
            q = (100 - p) if desc else p
            lo, hi = summary.quantile_ci(yf, q / 100.0)
            linhas.append(
                {
                    "percentil": f"P{p}" + ("↓" if desc else ""),
                    "valor": float(np.percentile(yf, q)),
                    "IC inf": lo,
                    "IC sup": hi,
                }
            )
        st.dataframe(
            tabela_br(pd.DataFrame(linhas)), hide_index=True, column_config=COLUNAS, width="stretch"
        )
        st.caption(
            "IC não paramétrico via estatísticas de ordem (método binomial). "
            "Assume iterações independentes."
            + (
                "  \nNa convenção **descendente**, P5 é o valor superado por "
                "apenas 5% das iterações."
                if desc
                else ""
            )
        )

    with p2:
        st.markdown("**Probabilidade de não atingir um limiar**")
        limiar = st.number_input(
            "Limiar", value=float(np.percentile(yf, 25)), format="%.6g"
        )
        pb = summary.prob_below(yf, limiar)
        st.metric(f"P(X ≤ {fmt(limiar)})", f"{br(pb * 100, '.2f')}%")
        st.metric(f"P(X > {fmt(limiar)})", f"{br((1 - pb) * 100, '.2f')}%")

        st.markdown("**Medidas de cauda**")
        alfa = st.slider("Nível alfa", 0.01, 0.25, 0.05, 0.01)
        lado = st.radio(
            "A perda está na cauda",
            ["esquerda (saída = ganho)", "direita (saída = perda)"],
            horizontal=False,
        )
        baixo = lado.startswith("esquerda")
        st.metric(
            f"VaR {int((1 - alfa) * 100)}%",
            fmt(summary.value_at_risk(yf, alfa, baixo)),
        )
        st.metric(
            f"CVaR {int((1 - alfa) * 100)}%",
            fmt(summary.conditional_value_at_risk(yf, alfa, baixo)),
        )
        st.caption(
            "VaR não é uma medida coerente de risco (não é subaditivo) — "
            "Artzner et al. (1999). O CVaR é, e por isso deve ser lido junto."
        )


def _diagnostico_de_convergencia(y: np.ndarray) -> None:
    """Media e percentis ao longo das iteracoes."""
    yf = y[np.isfinite(y)]
    # ---------------- convergencia ----------------
    with st.expander("Diagnóstico de convergência"):
        idx, med = summary.convergence_path(yf)
        figc = go.Figure(
            go.Scatter(x=idx, y=med, mode="lines", line=dict(color=COR["principal"]))
        )
        figc.add_hline(
            y=float(np.mean(yf)), line_dash="dot", line_color=COR["neutro"]
        )
        figc.update_layout(
            height=280,
            margin=dict(l=0, r=0, t=10, b=0),
            xaxis_title="iterações",
            yaxis_title="média acumulada",
        )
        st.plotly_chart(figura_br(figc), width="stretch")
        st.caption(
            "Estabilização visual é condição necessária, não suficiente: uma "
            "curva plana não garante que a cauda foi bem amostrada. Sob LHS a "
            "ordem das iterações é arbitrária, então leia o gráfico apenas "
            "como diagnóstico qualitativo."
        )


def _sensibilidade(res: SimulationResult, nome_saida: str) -> sensitivity.SensitivityResult:
    """Tornado e dispersao: quais entradas movem o resultado."""
    st.subheader("Análise de sensibilidade")
    sres = sensitivity.analyze(res.inputs, res.output, res.labels)
    for w in sres.warnings:
        st.warning(w, icon="⚠️")

    st.caption(
        "Quatro métodos, quatro perguntas diferentes. Não existe o "
        "\"melhor\": eles discordam quando o modelo tem estrutura que um "
        "deles não enxerga, e a DISCORDÂNCIA é o achado."
    )
    criterio = st.radio(
        "Método",
        ["srrc", "spearman", "condicional", "variancia"],
        format_func=lambda x: {
            "srrc": "Regressão de posto (SRRC) — controla as demais entradas",
            "spearman": "Correlação de posto — marginal",
            "condicional": "Mudança na estatística da saída — não supõe monotonia",
            "variancia": "Contribuição para a variância — soma de quadrados sequencial",
        }[x],
        horizontal=False,
        key="sens_metodo",
    )

    if criterio in ("srrc", "spearman"):
        ordem = sensitivity.tornado_order(sres, by=criterio)
        vals = (sres.srrc if criterio == "srrc" else sres.spearman)[ordem]
        labs = [sres.names[i] for i in ordem]
        st.plotly_chart(
            figura_br(charts.tornado(vals, labs, "Gráfico tornado", criterio.upper())),
            width="stretch",
        )
        st.dataframe(
            tabela_br(pd.DataFrame(sres.as_records()).iloc[ordem]),
            hide_index=True, column_config=COLUNAS,
            width="stretch",
        )
        st.caption(
            f"R² da regressão de postos = {fmt(sres.rank_r2, 3)}. É a fração do "
            f"comportamento do modelo que índices monótonos conseguem explicar. "
            f"A coluna de contribuição para a variância (SRRC²) só faz sentido "
            f"com R² alto e entradas pouco correlacionadas entre si."
        )

    elif criterio == "condicional":
        cc1, cc2 = st.columns(2)
        stat_cond = cc1.selectbox(
            "Estatística da saída", list(sensitivity.STATS_CONDICIONAIS),
            format_func=nome_estatistica,
            key="sens_stat",
        )
        n_faixas = cc2.slider("Faixas", 4, 25, 10, key="sens_bins")
        try:
            cond = sensitivity.change_in_output_statistic(
                res.inputs, res.output, res.labels,
                stat=stat_cond, bins=int(n_faixas),
            )
        except ValueError as exc:
            st.error(str(exc), icon="\U0001F6AB")
        else:
            for w in cond.warnings:
                st.warning(w, icon="⚠️")
            oc = cond.ordem()
            st.plotly_chart(
                figura_br(charts.tornado(
                    cond.swing[oc], [cond.names[i] for i in oc],
                    f"Amplitude por faixa da entrada — {nome_estatistica(stat_cond)} da saída",
                    f"swing ({nome_estatistica(stat_cond)})",
                )),
                width="stretch",
            )
            st.plotly_chart(
                figura_br(charts.spider(
                    cond.centros[oc], cond.valores[oc],
                    [cond.names[i] for i in oc], cond.base,
                    nome_estatistica(stat_cond),
                )),
                width="stretch",
            )
            st.dataframe(
                tabela_br(pd.DataFrame(cond.as_records()).iloc[oc]),
                hide_index=True, column_config=COLUNAS, width="stretch",
            )
            st.info(
                "Este é o único dos quatro métodos que enxerga relação NÃO "
                "monótona. Uma entrada em U tem correlação de posto e SRRC "
                "próximos de zero mesmo dominando o modelo; aqui ela aparece "
                "com swing alto e o spider mostra a curvatura. Em compensação, "
                "é marginal: não controla as demais entradas.",
                icon="ℹ️",
            )

    else:
        usar_postos = st.checkbox(
            "Regressão sobre os postos (capta relação monótona não linear)",
            value=False, key="sens_postos",
        )
        try:
            cv = sensitivity.contribution_to_variance(
                res.inputs, res.output, res.labels, use_ranks=usar_postos,
            )
        except ValueError as exc:
            st.error(str(exc), icon="\U0001F6AB")
        else:
            for w in cv.warnings:
                st.warning(w, icon="⚠️")
            ov = list(np.argsort(-cv.fracao))
            st.plotly_chart(
                figura_br(charts.tornado(
                    cv.fracao[ov] * 100.0, [cv.names[i] for i in ov],
                    "Contribuição para a variância da saída",
                    "% da variância",
                )),
                width="stretch",
            )
            st.dataframe(
                tabela_br(pd.DataFrame(cv.as_records()).iloc[ov]),
                hide_index=True, column_config=COLUNAS, width="stretch",
            )
            v1, v2 = st.columns(2)
            v1.metric("Variância explicada", f"{br(cv.r2_total, '.1%')}")
            v2.metric("Não explicada", f"{br(cv.nao_explicada, '.1%')}")
            st.caption(
                "As frações somam a variância EXPLICADA, não 100%. A parte "
                "não explicada é o que escapa de uma regressão linear "
                + ("nos postos" if cv.usa_postos else "nos valores")
                + " — e ela não pertence a nenhuma entrada. A ordem da coluna "
                "'passo' é a ordem de entrada na regressão, e importa: com "
                "entradas correlacionadas, quem entra antes fica com a parte "
                "compartilhada."
            )

    with st.expander("Dispersão entrada × saída"):
        escolha = st.selectbox("Variável", res.labels)
        j = res.labels.index(escolha)
        passo = max(1, res.n // 4000)  # limita a 4k pontos por desempenho
        figs = go.Figure(
            go.Scattergl(
                x=res.inputs[::passo, j],
                y=res.output[::passo],
                mode="markers",
                marker=dict(size=4, opacity=0.35, color=COR["principal"]),
            )
        )
        figs.update_layout(
            height=420,
            margin=dict(l=0, r=0, t=10, b=0),
            xaxis_title=escolha,
            yaxis_title=nome_saida,
        )
        st.plotly_chart(figura_br(figs), width="stretch")
        st.caption(
            "Inspecione a forma: se a nuvem não for monótona, os índices do "
            "tornado são pouco confiáveis para esta variável."
        )
    return sres


def _correlacao_obtida(res: SimulationResult) -> None:
    """O que foi pedido contra o que a amostra entregou."""
    st.markdown("---")
    st.subheader("Correlação obtida")
    if res.spec.correlation is not None and len(res.names) > 1:
        obtida = corr_mod.achieved_spearman(res.inputs)
        pedida = np.asarray(res.spec.correlation, dtype=float)
        emax, emed, _ = corr_mod.correlation_error(res.inputs, pedida)
        cA, cB = st.columns(2)
        with cA:
            st.markdown("**Pedida (Spearman)**")
            st.dataframe(tabela_br(pd.DataFrame(np.round(pedida, 3), index=res.labels,
                                      columns=res.labels)), width="stretch")
        with cB:
            st.markdown("**Obtida na amostra**")
            st.dataframe(tabela_br(pd.DataFrame(np.round(obtida, 3), index=res.labels,
                                      columns=res.labels)), width="stretch")
        (st.success if emax < 0.05 else st.warning)(
            f"Maior desvio entre pedida e obtida: **{br(emax, '.4f')}** (médio {br(emed, '.4f')}).",
            icon="✅" if emax < 0.05 else "⚠️")
        st.caption(
            "As mensagens do motor mandam conferir esta tabela quando a matriz "
            "precisa de reparo. Ela é o único lugar onde a correlação que de fato "
            "vigorou na simulação aparece — a pedida é apenas o alvo."
        )
    else:
        st.caption("Simulação sem matriz de correlação: as entradas são independentes.")


def _cenarios(res: SimulationResult) -> None:
    """Condicional, estresse e quem leva ao cenario."""
    st.markdown("---")
    st.subheader("Cenários")
    st.caption(
        "Duas perguntas diferentes. **Condicional** recorta as iterações que já "
        "existem — mesmo modelo, mesmas probabilidades. **Estresse** troca uma "
        "distribuição de entrada e re-simula: o resultado vale para aquele mundo "
        "hipotético e não tem a probabilidade do modelo original."
    )
    _ta, _tb, _tc = st.tabs(["Condicional", "Estresse", "Quem leva ao cenário"])

    with _ta:
        var_c = st.selectbox("Variável", res.names,
                             format_func=lambda n: res.labels[res.names.index(n)],
                             key="cen_var")
        _col = res.inputs[:, res.names.index(var_c)]
        _col = _col[np.isfinite(_col)]
        _c1, _c2 = st.columns([1, 2])
        with _c1:
            op = st.radio("Condição", ["maior que", "menor que"], key="cen_op")
        with _c2:
            corte = st.slider("Corte", float(np.min(_col)), float(np.max(_col)),
                              float(np.percentile(_col, 90)), key="cen_corte")
        cen = scen_mod.conditional(
            res,
            (lambda v: v[var_c] > corte) if op == "maior que"
            else (lambda v: v[var_c] < corte),
            f"{var_c} {op} {br(corte, '.4g')}",
        )
        for _a in cen.avisos:
            st.warning(_a, icon="⚠️")
        if cen.n:
            st.caption(f"{br(cen.n, ',')} de {br(res.n, ',')} iterações ({br(cen.fracao, '.2%')})")
            _geral = dict(summary.describe(res.output))
            _linhas = [{"metrica": nome_estatistica(k), "no cenário": cen.resumo[k],
                        "no modelo inteiro": _geral.get(k, float("nan"))}
                       for k in ("media", "p05", "p50", "p95") if k in cen.resumo]
            st.dataframe(tabela_br(pd.DataFrame(_linhas)), width="stretch", hide_index=True, column_config=COLUNAS)

    with _tb:
        var_e = st.selectbox("Variável a estressar", res.names,
                             format_func=lambda n: res.labels[res.names.index(n)],
                             key="est_var")
        _orig = next(v for v in res.spec.variables if v.name == var_e)
        if not _orig.params:
            st.info("Esta variável não tem parâmetros numéricos para estressar.")
        else:
            _novos = {}
            _cols = st.columns(min(4, len(_orig.params)))
            for _i, (_np_, _val) in enumerate(_orig.params.items()):
                with _cols[_i % len(_cols)]:
                    _novos[_np_] = st.number_input(_np_, value=float(_val),
                                                   key=f"est_{var_e}_{_np_}")
            if st.button("Rodar cenário de estresse", key="btn_estresse"):
                _mudou = {k: v for k, v in _novos.items()
                          if not np.isclose(v, float(_orig.params[k]))}
                if not _mudou:
                    st.info("Nenhum parâmetro foi alterado.")
                else:
                    with st.spinner("Re-simulando o cenário..."):
                        _sr = scen_mod.stress(res.spec, {var_e: _novos},
                                              f"{var_e} estressada", base=res)
                    for _a in _sr.avisos:
                        st.warning(_a, icon="⚠️")
                    _linhas = [{"metrica": nome_estatistica(k), "base": _sr.resumo_base[k],
                                "estressado": _sr.resumo_estressado[k],
                                "delta": _sr.delta[k], "delta %": _sr.delta_pct[k]}
                               for k in ("media", "p05", "p50", "p95", "var_95", "cvar_95")
                               if k in _sr.delta]
                    st.dataframe(tabela_br(pd.DataFrame(_linhas)), width="stretch", hide_index=True, column_config=COLUNAS)

    with _tc:
        st.caption(
            "As duas abas anteriores perguntam o que acontece com a SAÍDA. "
            "Esta pergunta o contrário: quais ENTRADAS levaram até lá. O "
            "critério compara a mediana de cada entrada nas iterações que "
            "atingiram o alvo com a mediana em todas as iterações, medindo a "
            "diferença em desvios-padrão."
        )
        sc1, sc2 = st.columns(2)
        lado = sc1.radio(
            "Cauda de interesse", ["superior", "inferior"],
            format_func=lambda x: (
                "Saída ALTA (acima do percentil)" if x == "superior"
                else "Saída BAIXA (abaixo do percentil)"
            ),
            key="sig_cauda",
        )
        pct = sc2.slider("Percentil de corte", 1, 99, 90, key="sig_pct")
        try:
            sig = scen_mod.scenario_significance(
                res, percentil=float(pct), cauda=lado,
            )
        except ValueError as exc:
            st.error(str(exc), icon="\U0001F6AB")
        else:
            for a_ in sig.avisos:
                st.warning(a_, icon="⚠️")
            if sig.n:
                st.caption(
                    f"{br(sig.n, ',')} de {br(res.n, ',')} iterações atingiram o cenário "
                    f"({br(sig.fracao, '.2%')})."
                )
                osig = sig.ordem()
                st.plotly_chart(
                    figura_br(charts.tornado(
                        sig.significancia[osig],
                        [sig.labels[i] for i in osig],
                        "Significância para o cenário",
                        "desvios-padrão de deslocamento da mediana",
                        limiar=sig.limiar,
                    )),
                    width="stretch",
                )
                st.dataframe(
                    tabela_br(pd.DataFrame(sig.as_records()).iloc[osig]),
                    hide_index=True, column_config=COLUNAS, width="stretch",
                )
                st.caption(
                    f"As barras cinzas ficam abaixo do limiar de "
                    f"{br(sig.limiar, 'g')} e são consideradas insignificantes. O "
                    f"limiar é CONVENÇÃO, não teste de hipótese: não há "
                    f"p-valor associado e ele não se ajusta ao tamanho do "
                    f"recorte. Com poucas iterações no cenário, ruído sozinho "
                    f"cruza a linha."
                )


def _iteracoes_suficientes(res: SimulationResult) -> None:
    """Criterio quantitativo de parada."""
    st.markdown("---")
    st.subheader("Já rodei iterações suficientes?")
    st.caption(
        "O gráfico de média acumulada, acima, responde \"parece ter "
        "estabilizado?\". Aqui a pergunta é quantitativa: a estimativa já "
        "está dentro de uma tolerância declarada, com uma confiança "
        "declarada?"
    )
    k1, k2, k3 = st.columns(3)
    tol = k1.slider("Tolerância relativa", 0.005, 0.10, 0.03, 0.005,
                    format="%.3f", key="conv_tol")
    conf = k2.select_slider(
        "Nível de confiança", options=[0.80, 0.90, 0.95, 0.99], value=0.95,
        key="conv_conf",
    )
    alvos = k3.multiselect(
        "Estatísticas", list(conv_mod.ESTATISTICAS), default=["media", "p95"],
        format_func=nome_estatistica,
        key="conv_stats",
    )
    if not alvos:
        st.info("Escolha ao menos uma estatística para monitorar.")
    else:
        try:
            rel = conv_mod.monitor(
                res.output, alvos, tolerancia=float(tol),
                confianca=float(conf), metodo_amostragem=res.spec.method,
            )
        except ValueError as exc:
            st.error(str(exc), icon="\U0001F6AB")
        else:
            for a_ in rel.avisos:
                st.warning(a_, icon="⚠️")
            st.dataframe(
                tabela_br(pd.DataFrame(rel.as_records()).replace(
                    {"estatistica": ESTATISTICAS}
                )), hide_index=True, column_config=COLUNAS,
                width="stretch",
            )
            if rel.tudo_convergiu:
                st.success(
                    f"Todas as estatísticas monitoradas convergiram; a mais "
                    f"lenta levou {br(rel.iteracoes_necessarias, ',')} iterações de "
                    f"{br(rel.n_total, ',')}.",
                    icon="✅",
                )
            else:
                proj = conv_mod.iteracoes_para_tolerancia(
                    res.output, float(tol), float(conf)
                )
                st.warning(
                    "Nem tudo convergiu na tolerância pedida."
                    + (
                        f" Projeção para a MÉDIA (só para ela): cerca de "
                        f"{br(proj, ',.0f')} iterações."
                        if np.isfinite(proj) else ""
                    ),
                    icon="⚠️",
                )
            escolhida = st.selectbox(
                "Detalhar", alvos, key="conv_detalhe", format_func=nome_estatistica,
            )
            tr = rel.trilha[escolhida]
            st.plotly_chart(
                figura_br(charts.convergencia(
                    [e.n for e in tr], [e.valor for e in tr],
                    [e.meia_largura for e in tr], float(tol),
                    rel.convergiu_em[escolhida], escolhida,
                )),
                width="stretch",
            )
            st.caption(
                "Convergência é sobre erro de AMOSTRAGEM, que é a menor das "
                "fontes de erro em análise de risco. Uma simulação convergida "
                "com premissas erradas produz um número errado com barra de "
                "erro estreita — e a barra estreita convida a confiar."
            )


def _comparar(res: SimulationResult, nome_saida: str) -> None:
    """Distribuicoes sobrepostas, do resultado e das entradas."""
    st.markdown("---")
    st.subheader("Comparar distribuições")
    st.caption(
        "Sobreposição, tendência e box plot lado a lado. As séries "
        "disponíveis são a saída, as entradas e — se você tiver rodado "
        "replicações — cada réplica, o que torna visível quanto do formato "
        "é ruído de simulação."
    )
    disponiveis: dict[str, np.ndarray] = {nome_saida: res.output}
    for _j, _lab in enumerate(res.labels):
        disponiveis[f"entrada: {_lab}"] = res.inputs[:, _j]
    _reps = st.session_state.get("replicas")
    if _reps:
        for _i, _o in enumerate(_reps):
            disponiveis[f"réplica {_i + 1}"] = np.asarray(_o, dtype=float)
    sel = st.multiselect(
        "Séries", list(disponiveis), default=[nome_saida], key="cmp_series",
    )
    if len(sel) < 1:
        st.info("Escolha ao menos uma série.")
    else:
        series = [disponiveis[s_] for s_ in sel]
        tipo = st.radio(
            "Visualização",
            ["densidade", "acumulada", "tendencia", "box"],
            format_func=lambda x: {"tendencia": "tendência", "box": "box plot"}.get(x, x),
            horizontal=True, key="cmp_tipo",
        )
        try:
            if tipo in ("densidade", "acumulada"):
                fig_cmp = charts.overlay(
                    series, sel, cumulativa=(tipo == "acumulada"),
                    titulo="Sobreposição com binning comum",
                )
            elif tipo == "tendencia":
                fig_cmp = charts.summary_trend(series, sel)
            else:
                fig_cmp = charts.box_plot(series, sel)
        except ValueError as exc:
            st.info(str(exc))
        else:
            st.plotly_chart(figura_br(fig_cmp), width="stretch")
            if tipo == "densidade":
                st.caption(
                    "As bordas dos intervalos são calculadas sobre a UNIÃO "
                    "das séries. Histogramas com intervalos próprios não são "
                    "comparáveis: a mesma distribuição com 40 e com 80 "
                    "intervalos tem alturas diferentes."
                )
            elif tipo == "box":
                st.caption(
                    "Os bigodes vão até P5 e P95, não até 1,5x o intervalo "
                    "interquartil. A regra de 1,5x marcaria como atípica uma "
                    "fração enorme das iterações numa saída de cauda pesada — "
                    "que é o caso normal em análise de risco."
                )


def _exportar(
    res: SimulationResult,
    d: dict,
    sres: sensitivity.SensitivityResult,
    nome_saida: str,
) -> None:
    """CSV, Excel e a especificacao em JSON."""
    st.subheader("Exportar")
    df = to_dataframe(res, output_name=nome_saida)
    e1, e2, e3 = st.columns(3)
    e1.download_button(
        "⬇ Iterações (CSV)",
        df.to_csv(index=False).encode("utf-8"),
        file_name="simulacao_iteracoes.csv",
        mime="text/csv",
        width="stretch",
    )

    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        df.head(100_000).to_excel(w, sheet_name="iteracoes", index=False)
        pd.DataFrame([d]).T.rename(columns={0: "valor"}).to_excel(
            w, sheet_name="estatisticas"
        )
        pd.DataFrame(sres.as_records()).to_excel(
            w, sheet_name="sensibilidade", index=False
        )
    e2.download_button(
        "⬇ Relatório (Excel)",
        buf.getvalue(),
        file_name="simulacao_relatorio.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        width="stretch",
    )
    if len(df) > 100_000:
        st.caption(
            f"O Excel traz as primeiras 100.000 de {br(len(df), ',')} iterações. "
            f"O CSV traz todas."
        )

    modelo = {
        "iteracoes": res.spec.iterations,
        "metodo": res.spec.method,
        "semente": res.spec.seed,
        "formula": res.spec.formula,
        "variaveis": [
            {
                "nome": v.name,
                "rotulo": v.label,
                "distribuicao": v.dist_key,
                "parametros": v.params,
                "valores": v.values,
                "probabilidades": v.probs,
                "dados": v.data,
            }
            for v in res.spec.variables
        ],
        "correlacao": (
            res.spec.correlation.tolist()
            if res.spec.correlation is not None
            else None
        ),
        "dependencia": (
            res.spec.dependence if res.spec.correlation is not None else None
        ),
        "graus_de_liberdade_copula_t": (
            res.spec.copula_df
            if res.spec.correlation is not None and res.spec.dependence == "t"
            else None
        ),
    }
    e3.download_button(
        "⬇ Especificação (JSON)",
        json.dumps(modelo, indent=2, ensure_ascii=False).encode("utf-8"),
        file_name="modelo.json",
        mime="application/json",
        width="stretch",
    )
    st.caption(
        "O JSON documenta a especificação completa, incluindo a semente: "
        "é o que torna o resultado auditável e reproduzível por terceiros."
    )
