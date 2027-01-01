"""Rotulos, estado e funcoes que mais de uma aba usa."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from mcrisk import correlation as corr_mod
from mcrisk import entrada
from mcrisk.engine import SimulationSpec, Variable
from mcrisk.formato import br, br_tabela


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


@dataclass(frozen=True)
class Controles:
    """O que esta escolhido na barra lateral nesta execucao."""

    iteracoes: int
    metodo: str
    seed: int
    usar_replicas: bool
    n_replicas: int


def montar_spec(vv: list[Variable], controles: Controles) -> SimulationSpec:
    """Especificacao com o que esta na tela agora."""
    C = None
    if st.session_state["usar_corr"] and st.session_state["corr_df"] is not None:
        Cm = st.session_state["corr_df"].to_numpy(dtype=float)
        if Cm.shape == (len(vv), len(vv)):
            C, _ = corr_mod.mirror_triangle(Cm)
    return SimulationSpec(
        variables=vv,
        formula=st.session_state["formula"],
        iterations=int(controles.iteracoes),
        method=controles.metodo,
        seed=controles.seed,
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


def iniciar_estado() -> None:
    """Chamada a cada execucao pelo app.py: um import roda uma vez so, e a sessao nao."""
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
