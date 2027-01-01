"""
Dashboard de simulacao de Monte Carlo para analise quantitativa de risco.

Execute com:  streamlit run app.py

O app NAO vem com numeros pre-preenchidos. Todo valor exibido vem de algo
que voce digitou ou de um arquivo que voce carregou.
"""

from __future__ import annotations

import io
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import charts
from mcrisk import convergence as conv_mod
from mcrisk import copula as copula_mod
from mcrisk import correlation as corr_mod
from mcrisk import scenarios as scen_mod
from mcrisk import distributions as dists
from mcrisk import entrada, fitting, sensitivity, summary
from mcrisk.engine import SimulationSpec, Variable, run, run_replicates, to_dataframe
from mcrisk.formato import br, br_tabela
from mcrisk.formula import FUNC_HELP, sanitize_variable_name, validate_formula

st.set_page_config(
    page_title="Monte Carlo - Análise de Risco",
    page_icon="\U0001F4CA",
    layout="wide",
)

COR = {
    "principal": "#2563eb",
    "alerta": "#dc2626",
    "neutro": "#9ca3af",
    "ok": "#059669",
}


# ===========================================================================
# Rotulos de tela
# ===========================================================================
# As chaves que o motor devolve ("iteracoes_ate_convergir") sao identificadores:
# exportacao, testes e a versao web dependem delas. Aqui muda so o que se le.
COLUNAS = {
    "estatistica": "estatística",
    "metrica": "métrica",
    "variavel": "variável",
    "distribuicao": "distribuição",
    "parametro": "parâmetro",
    "parametros": "parâmetros",
    "diferenca": "diferença",
    "spearman": "Spearman",
    "p_valor": "p-valor",
    "srrc": "SRRC",
    "contrib_variancia_pct": "contribuição p/ variância (%)",
    "minimo_da_faixa": "mínimo entre faixas",
    "maximo_da_faixa": "máximo entre faixas",
    "swing_pct_da_base": "swing (% da base)",
    "fracao_variancia": "fração da variância",
    "pct_variancia": "% da variância",
    "significancia": "significância (desvios-padrão)",
    "mediana_no_cenario": "mediana no cenário",
    "mediana_geral": "mediana geral",
    "significativa": "acima do limiar",
    "meia_largura_IC": "meia-largura do IC",
    "erro_relativo": "erro relativo",
    "erro_relativo_pct": "erro relativo (%)",
    "erro_padrao": "erro padrão",
    "tolerancia": "tolerância",
    "iteracoes_ate_convergir": "iterações até convergir",
    "IC_inf": "IC inf",
    "IC_sup": "IC sup",
    "peso_akaike": "peso de Akaike",
    "peso_pct": "peso (%)",
    "tau_kendall": "tau de Kendall",
    "lambda_inferior": "λ da cauda inferior",
    "lambda_superior": "λ da cauda superior",
    "n_params": "nº de parâmetros",
    "logL": "log-verossimilhança",
    "KS_p_boot": "KS: p-valor (bootstrap)",
    "AD_p_boot": "AD: p-valor (bootstrap)",
}
ESTATISTICAS = {
    "media": "média",
    "desvio": "desvio-padrão",
    "minimo": "mínimo",
    "maximo": "máximo",
    "curtose_excesso": "curtose (excesso)",
    "p05": "P5",
    "p10": "P10",
    "p50": "P50",
    "p90": "P90",
    "p95": "P95",
    "var_95": "VaR 95%",
    "cvar_95": "CVaR 95%",
}


def nome_estatistica(chave: str) -> str:
    """Nome legivel de uma estatistica; chave desconhecida volta como veio."""
    return ESTATISTICAS.get(chave, chave)


# ===========================================================================
# Helpers
# ===========================================================================


def parse_lista(texto: str) -> list[float]:
    """Numeros de um texto livre; a regra da virgula mora em `mcrisk.entrada`."""
    return entrada.ler_numeros(texto).valores


def mostrar_leitura(*textos: str) -> None:
    """Diz na tela como um texto ambiguo foi lido (virgula decimal ou nao)."""
    for texto in textos:
        for aviso in entrada.ler_numeros(texto).avisos:
            st.caption(f"ℹ️ {aviso}")


def construir_variavel(v: dict) -> Variable:
    return Variable(
        name=v["name"],
        label=v["label"] or v["name"],
        dist_key=v["dist"],
        params={k: x for k, x in v["params"].items() if x is not None},
        values=parse_lista(v["values"]) if v["dist"] == "discrete_custom" else None,
        probs=parse_lista(v["probs"]) if v["dist"] == "discrete_custom" else None,
        data=parse_lista(v["data"]) if v["dist"] == "empirical" else None,
    )


def validas_com_id() -> list[tuple[int, Variable]]:
    """(id, Variable) das entradas que passam na validacao. O id nao muda com o rotulo."""
    out = []
    for v in st.session_state["vars"]:
        if not v["label"]:
            continue
        var = construir_variavel(v)
        if not var.validate():
            out.append((v["id"], var))
    return out


def variaveis_validas() -> list[Variable]:
    """Lista de Variable prontas, apenas as que passam na validacao."""
    return [var for _, var in validas_com_id()]


def base_da_correlacao(ids: list[int], nomes: list[str]) -> pd.DataFrame:
    """Matriz que alimenta a grade. So troca quando as variaveis (ou o uso) mudam.

    Devolver a propria saida da grade como entrada dela trocava a identidade do
    componente a cada edicao, e o Streamlit descartava a edicao seguinte: de
    0,5 e 0,3 digitados em sequencia, so o 0,5 entrava na simulacao. Os valores
    ficam guardados por par de ids, entao adicionar, remover ou renomear uma
    variavel nao apaga as correlacoes das outras.
    """
    chave = (tuple(ids), tuple(nomes), st.session_state["usar_corr"])
    if st.session_state["corr_chave"] != chave:
        pares = st.session_state["corr_pares"]
        m = np.array([[1.0 if a == b else pares.get((a, b), 0.0) for b in ids] for a in ids])
        st.session_state["corr_base"] = pd.DataFrame(m, index=nomes, columns=nomes)
        st.session_state["corr_chave"] = chave
        st.session_state["corr_versao"] += 1
    return st.session_state["corr_base"]


def montar_spec(vv: list[Variable]) -> SimulationSpec:
    """Especificacao com o que esta na tela agora."""
    C = None
    if st.session_state["usar_corr"] and st.session_state["corr_df"] is not None:
        Cm = st.session_state["corr_df"].to_numpy(dtype=float)
        if Cm.shape == (len(vv), len(vv)):
            C, _ = corr_mod.mirror_triangle(Cm)
    return SimulationSpec(
        variables=vv,
        formula=st.session_state["formula"],
        iterations=int(iteracoes),
        method=metodo,
        seed=seed,
        correlation=C,
        dependence=(st.session_state.get("dependence", "iman_conover")
                    if C is not None else "iman_conover"),
        copula_df=float(st.session_state.get("copula_df", 5.0)),
    )


def rotulos_duplicados(vv: list[Variable]) -> list[str]:
    """Rotulos repetidos entre as variaveis validas.

    Rotulos iguais viram o MESMO nome na formula, o que torna a expressao
    ambigua, e quebram a grade de correlacao (que usa os rotulos como
    cabecalho de coluna). Melhor barrar cedo, com mensagem clara.
    """
    nomes = [x.label for x in vv]
    return sorted({n for n in nomes if nomes.count(n) > 1})


def previa_distribuicao(var: Variable, chave: str, altura: int = 200) -> None:
    """Histograma rapido da marginal, para conferencia visual.

    `chave` precisa ser unica por variavel: duas variaveis com a MESMA
    distribuicao e os MESMOS parametros geram graficos identicos, e o
    Streamlit derivaria o mesmo ID automatico para ambos, o que levanta
    StreamlitDuplicateElementId e derruba a pagina.
    """
    try:
        u = (np.arange(1, 5001) - 0.5) / 5000.0
        x = var.ppf(u)
        x = x[np.isfinite(x)]
        if x.size == 0:
            return
    except Exception as e:
        st.warning(f"Não foi possível gerar a prévia: {e}")
        return

    fig = go.Figure(
        go.Histogram(x=x, nbinsx=60, marker_color=COR["principal"], opacity=0.85)
    )
    fig.update_layout(
        height=altura,
        margin=dict(l=0, r=0, t=6, b=0),
        showlegend=False,
        yaxis_title=None,
        xaxis_title=None,
        bargap=0.02,
    )
    c1, c2 = st.columns([3, 2])
    c1.plotly_chart(figura_br(fig), width="stretch", key=f"previa_graf_{chave}")
    with c2:
        linhas = {
            "média": float(np.mean(x)),
            "desvio-padrão": float(np.std(x, ddof=1)),
            "P5": float(np.percentile(x, 5)),
            "P50": float(np.percentile(x, 50)),
            "P95": float(np.percentile(x, 95)),
        }
        st.dataframe(
            tabela_br(pd.DataFrame({"estatistica": linhas.keys(), "valor": linhas.values()})),
            hide_index=True, column_config=COLUNAS,
            width="stretch",
            key=f"previa_tab_{chave}",
        )
        st.caption("Prévia determinística (quantis igualmente espaçados), n=5.000.")


def fmt(x: float, casas: int = 4) -> str:
    return br(x, f",.{casas}g")


def tabela_br(df: pd.DataFrame):
    """Mostra os numeros da tabela com virgula; ordenar usa o valor cheio."""
    colunas = list(df.select_dtypes("float").columns)
    if not colunas or not df.columns.is_unique or not df.index.is_unique:
        return df
    return df.style.format(br_tabela, subset=colunas)


def figura_br(fig: go.Figure) -> go.Figure:
    """Eixos e rotulos de passagem com virgula decimal."""
    return fig.update_layout(separators=",.")


# ===========================================================================
# Estado
# ===========================================================================

st.session_state.setdefault("vars", [])
st.session_state.setdefault("formula", "")
st.session_state.setdefault("corr_df", None)
st.session_state.setdefault("corr_pares", {})
st.session_state.setdefault("corr_base", None)
st.session_state.setdefault("corr_chave", None)
st.session_state.setdefault("corr_versao", 0)
st.session_state.setdefault("usar_corr", False)
st.session_state.setdefault("resultado", None)
st.session_state.setdefault("replicas", None)
st.session_state.setdefault("ajuste", None)
st.session_state.setdefault("incerteza", None)
st.session_state.setdefault("ver_media_modelos", False)
st.session_state.setdefault("next_id", 1)


def novo_id() -> int:
    i = st.session_state["next_id"]
    st.session_state["next_id"] = i + 1
    return i


# ===========================================================================
# Barra lateral
# ===========================================================================

with st.sidebar:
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


# ===========================================================================
# Cabecalho
# ===========================================================================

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


# ===========================================================================
# Aba 1 - variaveis de entrada
# ===========================================================================

with aba_vars:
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


# ===========================================================================
# Aba 2 - correlacao
# ===========================================================================

with aba_corr:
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


# ===========================================================================
# Aba 3 - modelo e execucao
# ===========================================================================

with aba_modelo:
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
            spec = montar_spec(vv)
            try:
                with st.spinner("Simulando..."):
                    if usar_replicas:
                        res, outs = run_replicates(spec, replicates=n_replicas)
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


# ===========================================================================
# Aba 4 - resultados
# ===========================================================================

with aba_result:
    res = st.session_state.get("resultado")
    if res is None:
        st.info("Nenhuma simulação executada ainda. Configure e rode na aba 3.")
    else:
        nome_saida = st.session_state.get("nome_saida", "Resultado")
        if repr(montar_spec(variaveis_validas())) != repr(res.spec):
            st.warning(
                "Você mudou o modelo depois desta simulação. Os números abaixo são "
                "da versão anterior: rode de novo na aba 3 para atualizar.",
                icon="⚠️",
            )
        y = res.output
        d = summary.describe(y)

        for nota in res.notes:
            st.info(nota, icon="ℹ️")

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
            e2.caption("Não eleva ao quadrado: da muito menos peso aos extremos.")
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

        # ---------------- erro de simulacao ----------------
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

        # ---------------- graficos ----------------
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

        # ---------------- sensibilidade ----------------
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

        # ---------------- exportacao ----------------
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

        # ---------------- convergencia com criterio ----------------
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

        # ---------------- comparacao de distribuicoes ----------------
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


# ===========================================================================
# Aba 5 - ajuste a dados
# ===========================================================================

with aba_ajuste:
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
                    rng=np.random.default_rng(seed),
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

                escolhida = st.selectbox(
                    "Inspecionar ajuste",
                    [r.name for r in resultados],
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
                                    rng=np.random.default_rng(seed),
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
                        _rng = np.random.default_rng(seed)
                        _n_cmp = 60_000
                        _pontual = fitting.FITTABLE[r.dist_key].rvs(
                            *r.params, size=_n_cmp, random_state=_rng
                        )
                        _preditiva = fitting.simular_com_incerteza(
                            _inc, _n_cmp, np.random.default_rng(seed + 1)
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
                                  random_state=np.random.default_rng(seed))
                            _mistura = fitting.simular_media_de_modelos(
                                _ma, _n_cmp, np.random.default_rng(seed + 2)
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


# ===========================================================================
# Aba 6 - metodologia
# ===========================================================================

with aba_metodo:
    st.subheader("Metodologia")
    st.markdown(
        """
### O que o app faz, nesta ordem

1. **Amostragem** — gera uma matriz `n × k` no cubo unitário, por Monte Carlo
   simples ou Latin Hypercube.
2. **Transformada inversa** — aplica a função quantil de cada marginal,
   coluna a coluna.
3. **Dependência** — se especificada, aplica Iman-Conover (reordena as
   colunas para atingir a correlação de posto alvo preservando as marginais)
   ou uma das cinco cópulas, escolhida na aba 2. Iman-Conover e a Gaussiana
   não produzem eventos extremos simultâneos; a t produz em ambas as caudas;
   Clayton só na inferior e Gumbel só na superior.
4. **Avaliação** — calcula a fórmula de saída de forma vetorizada.
5. **Diagnóstico** — estatísticas, erro de simulação, sensibilidade por
   quatro métodos, significância de cenário e critério de convergência.

### Decisões metodológicas que valem explicitar

- **Amostragem por transformada inversa** para tudo. É o que permite trocar
  o esquema de amostragem sem tocar nas distribuições, e o que faz LHS e
  Iman-Conover funcionarem.
- **Correção arcsin no Iman-Conover.** O algoritmo original controla a
  correlação de Pearson dos escores normais; miramos
  `rho_P = 2·sin(π·rho_S/6)` para que o **Spearman final** bata com o alvo.
  Medido no repositório: erro médio absoluto de **0,0010 com** a correção
  contra **0,0144 sem** ela.
- **Espelhamento da matriz de correlação.** A grade é preenchida em um
  triângulo só. Tirar a média com o lado vazio dividiria por dois toda
  correlação digitada, silenciosamente; o app espelha o lado preenchido e
  avisa quando os dois lados conflitam.
- **p-valor por bootstrap paramétrico** no ajuste. Com parâmetros estimados
  dos mesmos dados, o p-valor assintótico do K-S é inválido. Medido no
  repositório, sob H0 verdadeira: o teste ingênuo devolve p-valor médio
  **0,77** e rejeita em **0%** dos casos ao nível de 5%; o bootstrap devolve
  média **0,50** e rejeita em **8,8%** — próximo do nominal.
- **Erro de simulação sob LHS.** `s/√n` não é válido quando as iterações são
  dependentes. Por isso há replicações independentes como opção.
- **Sem `eval` cru.** A fórmula é analisada com `ast` e restrita a uma lista
  branca de construções.
- **Quatro métodos de sensibilidade, não um.** Correlação de posto e SRRC são
  cegos para relação não monótona: medido no repositório com `y = a²`, ambos
  devolvem **−0,0022** para a única variável que importa. O método condicional
  (faixas equiprováveis) devolve swing **3,23** contra **0,08** das
  irrelevantes. A discordância entre métodos é o achado, não um defeito.
- **Faixas equiprováveis, não de largura igual**, no método condicional.
  Dividir por largura esvaziaria as faixas de cauda em qualquer entrada
  assimétrica, e a estatística ali seria ruído puro.
- **Contribuição para a variância soma o R², não 100%.** O que sobra não
  pertence a entrada nenhuma. Com `y = a·b`, medido: **99,98%** não explicada.
- **Calibração das cópulas arquimedianas por medição.** Não há forma fechada
  elementar ligando o rho de Spearman ao parâmetro dessas famílias, e inventar
  uma seria pior que não ter. A grade é simulada com semente fixa e invertida
  por interpolação; o erro medido está no `BENCHMARK.md` (até 0,0077, contra
  0,0025 da calibração por tau de Kendall, que tem forma fechada).
- **Bootstrap básico na incerteza de parâmetro.** Reamostrar as réplicas do
  MLE sem refletir ESTREITA a preditiva em vez de alargar, porque o viés para
  baixo do estimador de escala cancela o alargamento da incerteza de locação.
  Medido para a normal com n=40: variância **0,7970** crua contra **0,8043**
  pontual e **0,8912** exata; com reflexão, **0,8720**.

### O que este app NÃO faz

Não tem índices de Sobol, otimização sob incerteza, séries temporais e
processos estocásticos, nem integração com Excel.

Há ajuste de cópula a dados (`mcrisk.copula.fit_copula`, por
pseudo-verossimilhanca), mas ele NÃO está ligado ao seletor da aba 2: a cópula
usada na simulação continua sendo ESCOLHIDA por você. Os graus de liberdade da
t são um parâmetro que você informa, não estimado. Das arquimedianas há
Clayton, Gumbel e Frank -- faltam as assimétricas de dois parâmetros, e as três
implementadas são PERMUTÁVEIS: um único parâmetro para todos os pares. Uma
matriz heterogênea é achatada no rho médio, com aviso na tela.

A incerteza de parâmetro é propagada por bootstrap e as candidatas podem ser
combinadas por peso de Akaike (aba 5), mas não há inferência bayesiana
propriamente dita: não há priori, posteriori nem MCMC. Ver `LIMITATIONS.md`.
"""
    )

    st.subheader("Referências")
    st.markdown(
        """
**Amostragem**

- McKay, M.D., Beckman, R.J. & Conover, W.J. (1979). *A Comparison of Three
  Methods for Selecting Values of Input Variables in the Analysis of Output
  from a Computer Code*. Technometrics 21(2):239-245.
- Stein, M. (1987). *Large Sample Properties of Simulations Using Latin
  Hypercube Sampling*. Technometrics 29(2):143-151.
- Helton, J.C. & Davis, F.J. (2003). *Latin hypercube sampling and the
  propagation of uncertainty in analyses of complex systems*. Reliability
  Engineering & System Safety 81(1):23-69.

**Correlação**

- Iman, R.L. & Conover, W.J. (1982). *A distribution-free approach to inducing
  rank correlation among input variables*. Communications in Statistics -
  Simulation and Computation 11(3):311-334.
- Higham, N.J. (2002). *Computing the nearest correlation matrix - a problem
  from finance*. IMA Journal of Numerical Analysis 22(3):329-343.
- Kruskal, W.H. (1958). *Ordinal Measures of Association*. JASA 53:814-861.

**Ajuste e seleção de modelo**

- Akaike, H. (1974). IEEE Transactions on Automatic Control 19(6):716-723.
- Schwarz, G. (1978). Annals of Statistics 6(2):461-464.
- Burnham, K.P. & Anderson, D.R. (2002). *Model Selection and Multimodel
  Inference*, 2a ed., Springer.
- Efron, B. & Tibshirani, R.J. (1993). *An Introduction to the Bootstrap*.
  Chapman & Hall.
- Hoeting, J.A. et al. (1999). *Bayesian Model Averaging: A Tutorial*.
  Statistical Science 14(4):382-401.
- Lilliefors, H.W. (1967). JASA 62(318):399-402.
- Stephens, M.A. (1974). *EDF Statistics for Goodness of Fit and Some
  Comparisons*. JASA 69(347):730-737.
- Babu, G.J. & Rao, C.R. (2004). *Goodness-of-fit tests when parameters are
  estimated*. Sankhya 66(1):63-74.

**Cópulas**

- Sklar, A. (1959). *Fonctions de repartition a n dimensions et leurs marges*.
  Publ. Inst. Statist. Univ. Paris 8:229-231.
- Marshall, A.W. & Olkin, I. (1988). *Families of Multivariate Distributions*.
  JASA 83(403):834-841. (amostragem por frailty das arquimedianas)
- Genest, C. & Rivest, L.-P. (1993). *Statistical Inference Procedures for
  Bivariate Archimedean Copulas*. JASA 88(423):1034-1043.
- Demarta, S. & McNeil, A.J. (2005). *The t Copula and Related Copulas*.
  International Statistical Review 73(1):111-129.
- Nelsen, R.B. (2006). *An Introduction to Copulas*, 2a ed., Springer.
- Joe, H. (2014). *Dependence Modeling with Copulas*. CRC Press.
- McNeil, A.J., Frey, R. & Embrechts, P. (2015). *Quantitative Risk
  Management*, ed. revisada, Princeton University Press.

**Sensibilidade**

- Helton, J.C. & Davis, F.J. (2002). *Illustration of Sampling-Based Methods
  for Uncertainty and Sensitivity Analysis*. Risk Analysis 22(3):591-622.
- Saltelli, A. & Sobol', I.M. (1995). *About the use of rank transformation in
  sensitivity analysis of model output*. Reliability Engineering & System
  Safety 50(3):225-239.
- Saltelli, A. et al. (2008). *Global Sensitivity Analysis: The Primer*, Wiley.

**Medidas de risco e distribuições**

- Artzner, P., Delbaen, F., Eber, J.-M. & Heath, D. (1999). *Coherent Measures
  of Risk*. Mathematical Finance 9(3):203-228.
- Glasserman, P. (2004). *Monte Carlo Methods in Financial Engineering*,
  Springer.
- Vose, D. (2008). *Risk Analysis: A Quantitative Guide*, 3a ed., Wiley.
- Embrechts, P., Kluppelberg, C. & Mikosch, T. (1997). *Modelling Extremal
  Events for Insurance and Finance*, Springer.
- Coles, S. (2001). *An Introduction to Statistical Modeling of Extreme
  Values*, Springer.

**Crítica ao uso de modelos quantitativos de risco**

- Savage, S.L. (2009). *The Flaw of Averages*, Wiley.
- Taleb, N.N. (2007). *The Black Swan*, Random House.
- Saltelli, A. et al. (2020). *Five ways to ensure that models serve society:
  a manifesto*. Nature 582:482-484.
"""
    )
