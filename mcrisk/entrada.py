"""
Leitura de numeros digitados, colados ou vindos de CSV.

POR QUE ESTE MODULO EXISTE
--------------------------
Ate 30/12/2026 cada interface separava o texto por virgula do seu jeito, e as
duas erravam em silencio com dado brasileiro. Medido na pagina publicada:

    "12,4 / 15,1 / 9,8" (coluna colada do Excel)  ->  12, 4, 15, 1, 9, 8
    CSV "05/01/2026;12,4"                         ->  5   (o dia da data)
    CSV "2026-01-05,12.4"                         ->  2026 (o ano da data)

Nenhum erro aparecia: o ajuste rodava sobre numeros que ninguem digitou. As
duas telas passam a usar este modulo, para nao poderem divergir.

COMO A VIRGULA E LIDA
---------------------
A virgula tanto separa valores quanto marca o decimal. A regra olha o resto do
texto, nesta ordem:

    1. ha ponto e virgula ou tabulacao -> eles separam; a virgula e decimal;
    2. ha virgula seguida de espaco    -> ela separa ("0,7, 0,2" = 0.7 e 0.2);
    3. ha varios valores separados por linha ou espaco, cada um com no maximo
       uma virgula -> decimal (coluna colada do Excel);
    4. senao -> separa.

Quando a leitura nao e obvia, `Leitura.avisos` diz como ela foi feita. Quem
chama deve mostrar isso: ambiguidade resolvida calada e o defeito de origem.
"""

from __future__ import annotations

import csv
import io
import math
import re
from dataclasses import dataclass, field
from typing import List

# Numero inteiro: "05/01/2026" e "2026-01-05" NAO sao numeros. Era justamente
# aceitar o comeco do texto (`parseFloat`) que transformava data em dado.
_PONTO = re.compile(r"[+-]?(\d+(\.\d*)?|\.\d+)(e[+-]?\d+)?", re.I)
_VIRGULA = re.compile(r"[+-]?(\d+(,\d*)?|,\d+)(e[+-]?\d+)?", re.I)
_MILHAR_PT = re.compile(r"[+-]?\d{1,3}(\.\d{3})+(,\d*)?")
_MILHAR_ESPACO = re.compile(r"[+-]?\d{1,3}( \d{3})+([.,]\d*)?")
_MILHAR_EN = re.compile(r"[+-]?\d{1,3}(,\d{3})+\.\d+")
_MOEDA = re.compile(r"^(R\$|US\$|\$|€)\s*")


@dataclass
class Leitura:
    """Valores lidos e o que o usuario precisa saber sobre a leitura."""

    valores: List[float] = field(default_factory=list)
    avisos: List[str] = field(default_factory=list)


@dataclass
class Coluna:
    """Uma coluna numerica de um CSV."""

    nome: str
    posicao: int  # 1-based, como a pessoa conta
    valores: List[float]


def numero(texto: str, decimal_virgula: bool = False) -> float | None:
    """Converte o texto INTEIRO em numero finito; None se nao for um numero."""
    t = str(texto).replace("\u00a0", " ").replace("\u2212", "-").strip()
    t = _MOEDA.sub("", t)
    if _MILHAR_ESPACO.fullmatch(t):
        t = t.replace(" ", "")
    if decimal_virgula and _MILHAR_PT.fullmatch(t):
        t = t.replace(".", "").replace(",", ".")
    elif decimal_virgula and _VIRGULA.fullmatch(t):
        t = t.replace(",", ".")
    elif not _PONTO.fullmatch(t):
        return None
    x = float(t)
    return x if math.isfinite(x) else None


def _pedacos(texto: str) -> tuple[list[str], bool, bool]:
    """Devolve (pedacos, virgula_e_decimal, leitura_ambigua)."""
    if ";" in texto or "\t" in texto:
        # Sem virgula no texto, o ponto so pode ser decimal: "1.234; 2.5" nao
        # vira 1234.
        return re.split(r"[;\t\n]+", texto), "," in texto, False
    if re.search(r",[ \u00a0]", texto):
        brutos = re.split(r",[ \u00a0]+|,?\n+", texto)
        com = [p for p in brutos if "," in p.strip(" ,")]
        cheios = [p for p in brutos if p.strip(" ,")]
        # "0,7, 0,2, 0,1": o que sobra colado e decimal. Se so parte dos
        # pedacos tem virgula colada ("1, 2,3"), nao da para saber: separa.
        if com and len(com) == len(cheios) and all(p.count(",") == 1 for p in com):
            return brutos, True, False
        return re.split(r"[,\n]+", texto), False, bool(com)
    if "," not in texto:
        return re.split(r"\s+", texto), False, False
    brutos = texto.split()
    if len(brutos) > 1 and all(
        p.count(",") <= 1 and (not ("," in p and "." in p) or _MILHAR_PT.fullmatch(p))
        for p in brutos
    ):
        return brutos, True, False
    # Uma linha so, sem espaco e sem ponto: "12,4" pode ser um valor ou dois.
    # "1,234.56" (milhar em ingles) tambem fica dividido, com aviso.
    duvida = ("." not in texto and len(brutos) == 1) or any(
        _MILHAR_EN.fullmatch(p) for p in brutos
    )
    return re.split(r"[,\s]+", texto), False, duvida


def ler_numeros(texto: str | None) -> Leitura:
    """Le uma lista de numeros em texto livre, em pt-BR ou com ponto decimal."""
    if not texto or not str(texto).strip():
        return Leitura()
    limpo = str(texto).replace("\r\n", "\n").replace("\r", "\n").strip()
    pedacos, decimal, ambigua = _pedacos(limpo)
    out = Leitura()
    ignorados: list[str] = []
    for p in pedacos:
        if not p.strip():
            continue
        x = numero(p.strip(), decimal)
        if x is None:
            ignorados.append(p.strip())
        else:
            out.valores.append(x)
    if decimal and "," in limpo:
        out.avisos.append(
            f"Li a vírgula como decimal: {len(out.valores)} valor(es)."
        )
    elif ambigua:
        out.avisos.append(
            f"Li a vírgula como separador: {len(out.valores)} valores. Se ela for "
            f"decimal, separe os valores com ponto e vírgula ou um por linha."
        )
    if ignorados:
        exemplos = ", ".join(f"“{t[:20]}”" for t in ignorados[:3])
        out.avisos.append(
            f"{len(ignorados)} trecho(s) não numérico(s) ignorado(s): {exemplos}."
        )
    return out


def ler_csv(texto: str) -> List[Coluna]:
    """Colunas numericas de um CSV, da mais preenchida para a menos.

    Separador `;` ou tabulacao aceita virgula decimal, que e como o Excel em
    portugues exporta. Coluna de data nao e numerica e fica de fora.
    """
    limpo = str(texto).lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    linhas = [x for x in limpo.split("\n") if x.strip()]
    if not linhas:
        return []
    sep = next((s for s in (";", "\t") if s in linhas[0]), ",")
    # Uma coluna so com virgula decimal ("preco\n12,4\n15,1"): cabecalho sem
    # separador e no maximo uma virgula por linha.
    if sep == "," and "," not in linhas[0] and numero(linhas[0]) is None:
        if all(x.count(",") <= 1 for x in linhas[1:]):
            sep = ";"
    matriz = list(csv.reader(io.StringIO("\n".join(linhas)), delimiter=sep))
    primeira = matriz[0]
    decimal = sep != ","
    colunas: list[Coluna] = []
    for c in range(max(len(r) for r in matriz)):
        celulas = [r[c] for r in matriz if c < len(r)]
        # Decimal por coluna: campo entre aspas com virgula ("12,4") tambem e
        # pt-BR, e coluna sem virgula alguma tem ponto decimal ("1.234").
        dec = any("," in v for v in (celulas if decimal else celulas[1:]))
        valores = [x for x in (numero(v, dec) for v in celulas) if x is not None]
        if not valores:
            continue
        cab = primeira[c].strip() if c < len(primeira) else ""
        nome = cab if cab and numero(cab, dec) is None else f"coluna {c + 1}"
        colunas.append(Coluna(nome=nome, posicao=c + 1, valores=valores))
    return sorted(colunas, key=lambda k: (-len(k.valores), k.posicao))
