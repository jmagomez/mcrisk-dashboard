"""
Numero de tela em pt-BR (`mcrisk/formato.py`).

Ate 30/12/2026 a tela Streamlit e as mensagens do motor escreviam "0.823" e
"1.235e+04", enquanto a pagina web escrevia "0,823" - inclusive ao lado de uma
mensagem do motor com ponto.
"""
import ast
from pathlib import Path

import pytest

from mcrisk.formato import br, br_tabela

RAIZ = Path(__file__).resolve().parents[1]
ARQUIVOS = [RAIZ / "app.py", RAIZ / "charts.py", *sorted((RAIZ / "telas").glob("*.py")),
            *sorted((RAIZ / "mcrisk").glob("*.py"))]


@pytest.mark.parametrize("x,formato,esperado", [
    (0.8231, ".3f", "0,823"),
    (12345.6, ",.4g", "12.350"),
    (20000000, ",.4g", "20.000.000"),
    (1234567, "g", "1.234.570"),
    (0.0525, ".2%", "5,25%"),
    (1234, ",", "1.234"),
    (-0.5, ",.4g", "-0,5"),
    (1.5e20, ",.4g", "1,5e+20"),
    (5.3e-9, ",.4g", "5,3e-09"),
    (None, ",.4g", "—"),
    (float("nan"), ",.4g", "—"),
])
def test_br(x, formato, esperado):
    assert br(x, formato) == esperado


@pytest.mark.parametrize("x,esperado", [
    (2500.3, "2.500,30"), (2501.9, "2.501,90"), (12000.0, "12.000"),
    (0.04321, "0,04321"), (None, "—"),
])
def test_br_tabela(x, esperado):
    assert br_tabela(x) == esperado


@pytest.mark.parametrize("caminho", ARQUIVOS, ids=lambda c: f"{c.parent.name}/{c.name}")
def test_f_string_de_tela_nao_formata_numero_com_ponto(caminho):
    """`{x:.3f}` escreve ponto; em texto de tela use `br(x, ".3f")`."""
    arvore = ast.parse(caminho.read_text(encoding="utf-8"))
    fora = set()
    for no in ast.walk(arvore):
        if isinstance(no, ast.FunctionDef) and no.name in ("__repr__", "__str__"):
            fora.update(id(x) for x in ast.walk(no))
        # Chave de dicionario ("P2.5") e identificador, nao texto.
        if isinstance(no, ast.Subscript):
            fora.update(id(x) for x in ast.walk(no.slice))
        # Cor CSS exige ponto.
        if isinstance(no, ast.JoinedStr) and any(
            isinstance(v, ast.Constant) and "rgba(" in str(v.value) for v in no.values
        ):
            fora.update(id(x) for x in ast.walk(no))
    achados = []
    for no in ast.walk(arvore):
        if isinstance(no, ast.FormattedValue) and no.format_spec and id(no) not in fora:
            spec = "".join(str(v.value) for v in no.format_spec.values
                           if isinstance(v, ast.Constant))
            if spec.endswith(("f", "g", "%", ",", "e")):
                achados.append(f"{caminho.name}:{no.lineno}: {{:{spec}}}")
    assert not achados, achados
