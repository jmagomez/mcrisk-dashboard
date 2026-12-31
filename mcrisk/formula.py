"""
Avaliacao segura de formulas de saida.

O usuario digita algo como `receita - custo_fixo - custo_var * volume`.
Isso PRECISA ser avaliado sem `eval()` cru: uma string arbitraria vinda de
um campo de texto e um vetor de execucao de codigo. Aqui a formula e
compilada com o modulo `ast` e so um subconjunto explicito de nos e
funcoes e aceito.

O que e permitido:
  - nomes de variaveis previamente definidas;
  - literais numericos;
  - + - * / // % ** e unario -/+;
  - comparacoes (< <= > >= == !=) e operadores logicos elementwise & | ~;
  - chamadas a funcoes da lista branca abaixo.

O que NAO e permitido (levanta erro): atributos, indexacao, lambdas,
comprehensions, atribuicoes, imports, chamadas a qualquer outro nome.

As operacoes sao vetorizadas em numpy: a formula e avaliada UMA vez sobre
arrays de tamanho n, nao n vezes sobre escalares.
"""

from __future__ import annotations

import ast
import copy
from functools import reduce
from typing import Dict, List

import numpy as np


def _desconto(taxa, periodo):
    """Fator de desconto 1 / (1 + taxa)^periodo, vetorizado.

    Nao ha uma funcao `vpl(...)` de conveniencia porque ela exigiria montar
    uma matriz periodo-a-periodo dentro da formula, o que a linguagem de
    expressao nao suporta. Escreva o VPL de forma explicita, por exemplo:
        -invest + fluxo1*desconto(taxa,1) + fluxo2*desconto(taxa,2)
    """
    return 1.0 / (1.0 + np.asarray(taxa, dtype=float)) ** np.asarray(
        periodo, dtype=float
    )


def _minimo(*valores):
    return reduce(np.minimum, valores)


def _maximo(*valores):
    return reduce(np.maximum, valores)


ALLOWED_FUNCS = {
    # elementares
    "abs": np.abs,
    "exp": np.exp,
    "log": np.log,
    "log10": np.log10,
    "sqrt": np.sqrt,
    "sign": np.sign,
    "round": np.round,
    "floor": np.floor,
    "ceil": np.ceil,
    "clip": np.clip,
    # agregacao elementwise entre variaveis
    "min": _minimo,
    "max": _maximo,
    # condicional (equivalente ao SE do Excel)
    "se": np.where,
    "where": np.where,
    # financeiro
    "desconto": _desconto,
    # trigonometricas, ocasionalmente uteis
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
}

# Nome do no que substitui `**`. Nao e identificador valido: ninguem o digita.
_NOME_POTENCIA = "**"


def _potencia(base, expoente):
    """`**` que nao faz conta exata com inteiros do Python.

    `9**9**9` com inteiros tem 369 milhoes de digitos: calcular isso trava a aba
    do navegador. Entre dois numeros a conta vai em ponto flutuante, que estoura
    na hora; com amostra (array) o calculo e o de sempre.
    """
    if np.ndim(base) or np.ndim(expoente):
        return base ** expoente
    valor = np.power(float(base), float(expoente))
    if not np.isfinite(valor):
        raise FormulaError("a potência entre constantes não resulta em um número finito")
    return float(valor)


class _TrocaPotencia(ast.NodeTransformer):
    def visit_BinOp(self, node):
        self.generic_visit(node)
        if not isinstance(node.op, ast.Pow):
            return node
        return ast.Call(ast.Name(_NOME_POTENCIA, ast.Load()), [node.left, node.right], [])


# Quantos argumentos cada funcao aceita: (minimo, maximo); None = sem limite.
#
# NAO e so ergonomia. Nas funcoes do numpy o argumento posicional a mais e o
# `out`: `max(a, b, c)` com np.maximum devolvia max(a, b), ignorava c e ainda
# GRAVAVA o resultado em cima da amostra de c. `log(x, base)` devolvia ln(x) e
# destruia a base. Nenhum erro, so um numero errado com cara de certo.
ARIDADE = {
    "min": (2, None),
    "max": (2, None),
    "clip": (3, 3),
    "se": (3, 3),
    "where": (3, 3),
    "desconto": (2, 2),
    "round": (1, 2),
}
ARIDADE_PADRAO = (1, 1)

FUNC_HELP = {
    "se(cond, a, b)": "condicional vetorizado, equivalente ao SE do Excel",
    "min(a, b, ...) / max(a, b, ...)": "mínimo/máximo elemento a elemento, com dois ou mais valores",
    "clip(x, lo, hi)": "limita x ao intervalo [lo, hi]",
    "abs, exp, log, log10, sqrt, sign": "funções elementares",
    "round, floor, ceil": "arredondamentos",
    "desconto(taxa, período)": "fator 1/(1+taxa)^período, para montar VPL explicitamente",
}

_ALLOWED_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Name,
    ast.Load,
    ast.Constant,
    ast.Call,
    ast.Compare,
    ast.BoolOp,
    # operadores
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.USub,
    ast.UAdd,
    ast.Invert,
    ast.BitAnd,
    ast.BitOr,
    ast.BitXor,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.Eq,
    ast.NotEq,
)


class FormulaError(ValueError):
    """Erro de sintaxe, de nome ou de construcao nao permitida."""


class Formula:
    """Formula compilada e validada, pronta para avaliacao vetorizada."""

    def __init__(self, expr: str, allowed_names: List[str]):
        self.expr = (expr or "").strip()
        self.allowed_names = list(allowed_names)
        if not self.expr:
            raise FormulaError("fórmula vazia")
        try:
            self.tree = ast.parse(self.expr, mode="eval")
        except SyntaxError as e:
            raise FormulaError(f"erro de sintaxe: {e.msg}") from e
        self.used_names = self._validate()
        arvore = _TrocaPotencia().visit(copy.deepcopy(self.tree))
        self._codigo = compile(ast.fix_missing_locations(arvore), "<formula>", "eval")

    # -- validacao ----------------------------------------------------------
    def _validate(self) -> List[str]:
        used: List[str] = []
        allowed = set(self.allowed_names)
        for node in ast.walk(self.tree):
            if not isinstance(node, _ALLOWED_NODES):
                raise FormulaError(
                    f"construção não permitida na fórmula: {type(node).__name__}"
                )
            if isinstance(node, ast.Call):
                if not isinstance(node.func, ast.Name):
                    raise FormulaError("só são permitidas chamadas de função simples")
                if node.func.id not in ALLOWED_FUNCS:
                    raise FormulaError(
                        f"função não permitida: {node.func.id}. "
                        f"Disponíveis: {', '.join(sorted(ALLOWED_FUNCS))}"
                    )
                if node.keywords:
                    raise FormulaError("argumentos nomeados não são suportados")
                self._validar_aridade(node.func.id, len(node.args))
            elif isinstance(node, ast.Compare) and len(node.ops) > 1:
                raise FormulaError(
                    "comparação encadeada não é suportada: em vez de 0 < x < 1, "
                    "escreva (0 < x) & (x < 1)"
                )
            elif isinstance(node, ast.Name):
                if node.id in ALLOWED_FUNCS:
                    continue
                if node.id not in allowed:
                    raise FormulaError(
                        f"variável desconhecida: '{node.id}'. "
                        f"Definidas: {', '.join(sorted(allowed)) or '(nenhuma)'}"
                    )
                if node.id not in used:
                    used.append(node.id)
            elif isinstance(node, ast.Constant):
                if not isinstance(node.value, (int, float, bool)):
                    raise FormulaError("apenas literais numéricos são permitidos")
        return used

    @staticmethod
    def _validar_aridade(nome: str, n: int) -> None:
        minimo, maximo = ARIDADE.get(nome, ARIDADE_PADRAO)
        if n >= minimo and (maximo is None or n <= maximo):
            return
        if maximo is None:
            esperado = f"{minimo} ou mais"
        elif minimo == maximo:
            esperado = str(minimo)
        else:
            esperado = f"{minimo} ou {maximo}"
        dica = " Para outra base, use log(x) / log(base)." if nome == "log" else ""
        raise FormulaError(f"{nome} espera {esperado} argumento(s), recebeu {n}.{dica}")

    # -- avaliacao ----------------------------------------------------------
    def evaluate(self, variables: Dict[str, np.ndarray]) -> np.ndarray:
        missing = [n for n in self.used_names if n not in variables]
        if missing:
            raise FormulaError(f"variáveis sem valores: {', '.join(missing)}")
        env: Dict[str, object] = dict(ALLOWED_FUNCS)
        env.update({k: np.asarray(v) for k, v in variables.items()})
        env[_NOME_POTENCIA] = _potencia
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            try:
                result = eval(self._codigo, {"__builtins__": {}}, env)  # noqa: S307
            except OverflowError as e:
                raise FormulaError("há um número grande demais na fórmula") from e
        arr = np.asarray(result, dtype=float)
        if arr.ndim == 0:
            n = max((np.size(v) for v in variables.values()), default=1)
            arr = np.full(n, float(arr))
        return arr

    def __repr__(self) -> str:  # pragma: no cover
        return f"Formula({self.expr!r}, usa={self.used_names})"


def validate_formula(expr: str, allowed_names: List[str]) -> tuple[bool, str]:
    """Conveniencia para a UI: (ok, mensagem)."""
    try:
        f = Formula(expr, allowed_names)
    except FormulaError as e:
        return False, str(e)
    if not f.used_names:
        return (
            True,
            "Fórmula válida, mas não usa nenhuma variável aleatória: o "
            "resultado será constante e a simulação não acrescenta informação.",
        )
    return True, f"Fórmula válida. Usa: {', '.join(f.used_names)}"


def sanitize_variable_name(name: str) -> str:
    """Converte um rotulo livre em identificador Python valido."""
    import re
    import unicodedata

    s = unicodedata.normalize("NFKD", str(name))
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[^0-9a-zA-Z_]", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")  # colapsa sequencias de underscore
    if not s:
        s = "var"
    if s[0].isdigit():
        s = "v_" + s
    return s
