"""
Numeros na tela em portugues: virgula decimal, ponto de milhar.

As mensagens do motor aparecem na pagina web, que ja escreve os numeros com
virgula. Com "0.823" na mensagem e "0,823" no cartao ao lado, o ponto fica
ambiguo: "1.235" e mil e tantos ou um e pouco? Todo numero que vai para texto
de tela passa por `br`. Exportacao (CSV, JSON) e `repr` continuam com ponto.
"""

from __future__ import annotations

import math

_TROCA = str.maketrans(",.", ".,")


def br(x: float | None, formato: str = ",.4g") -> str:
    """`format(x, formato)` em pt-BR; "—" quando nao ha numero.

    Com `g`, o Python passa a potencia de dez cedo demais: 12345,6 com quatro
    algarismos vira "1.235e+04". Ate 1e15 o valor e escrito por extenso.
    """
    if x is None or not math.isfinite(x):
        return "—"
    s = format(x, formato)
    if "e+" in s and formato.endswith("g") and abs(x) < 1e15:
        s = format(float(s.replace(",", "")), ",.0f")
    return s.translate(_TROCA)


def br_tabela(x: float) -> str:
    """Numero de tabela: duas casas a partir de 100, quatro algarismos abaixo.

    So algarismos significativos apagariam o que decide a leitura: AIC 2500,3
    contra 2501,9 sairia "2.500" e "2.502". Contagem fica sem casas.
    """
    if x is None or not math.isfinite(x) or abs(x) < 100:
        return br(x)
    return br(x, ",.0f" if float(x).is_integer() else ",.2f")
