"""
Texto de tela tem acento; chave interna nao aparece crua.

Ate 26/12/2026 o app Streamlit e as mensagens do motor (que a versao web tambem
mostra) saiam como "Simulacao", "Variavel", "matriz nao e positiva", contra a
convencao escrita no CLAUDE.md. Nenhum teste cobrava, entao cada texto novo
repetia o defeito.
"""
import ast
import re
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[1]
MOTOR = sorted((RAIZ / "mcrisk").glob("*.py"))
ARQUIVOS = [RAIZ / "app.py", RAIZ / "charts.py", *sorted((RAIZ / "telas").glob("*.py")), *MOTOR]

# Terminacoes que em portugues so existem com acento, mais as palavras comuns.
SEM_ACENTO = re.compile(
    r"\b(nao|sao|voce|tambem|ate|variave(l|is)|parametros?|formulas?|graficos?|numeros?|"
    r"estatisticas?|analises?|indices?|unic[oa]s?|proxim[oa]s?|distribuicao|saida|iteracoes|cenarios?|metodos?|valid[oa]s?|minimo|maximo|media|"
    r"[a-z]{2,}(cao|coes|encia))\b",
    re.IGNORECASE,
)
ACENTO_OPCIONAL = {"valida", "media"}  # tambem sao verbo/identificador


def _textos(caminho):
    """Literais com espaco (frases), fora de docstring."""
    arvore = ast.parse(caminho.read_text(encoding="utf-8"))
    doc = set()
    for no in ast.walk(arvore):
        if isinstance(no, (ast.Module, ast.ClassDef, ast.FunctionDef)) and no.body:
            primeiro = no.body[0]
            if isinstance(primeiro, ast.Expr) and isinstance(primeiro.value, ast.Constant):
                doc.add(id(primeiro.value))
    for no in ast.walk(arvore):
        if (isinstance(no, ast.Constant) and isinstance(no.value, str)
                and id(no) not in doc and " " in no.value):
            yield no.lineno, no.value


@pytest.mark.parametrize("caminho", ARQUIVOS, ids=lambda c: f"{c.parent.name}/{c.name}")
def test_texto_de_tela_tem_acento(caminho):
    achados = [
        f"{caminho.name}:{linha}: {m.group(0)}"
        for linha, texto in _textos(caminho)
        for m in SEM_ACENTO.finditer(texto)
        if m.group(0).lower() not in ACENTO_OPCIONAL
    ]
    assert not achados, achados


def test_toda_chave_composta_das_tabelas_tem_rotulo():
    """`iteracoes_ate_convergir` e chave, nao cabecalho de tabela."""
    comum = ast.parse((RAIZ / "telas" / "comum.py").read_text(encoding="utf-8"))
    colunas = next(
        ast.literal_eval(no.value) for no in comum.body
        if isinstance(no, ast.Assign) and getattr(no.targets[0], "id", "") == "COLUNAS"
    )
    faltam = []
    for caminho in MOTOR:
        for no in ast.walk(ast.parse(caminho.read_text(encoding="utf-8"))):
            if isinstance(no, ast.FunctionDef) and no.name in ("as_records", "as_record"):
                for d in ast.walk(no):
                    if isinstance(d, ast.Dict):
                        faltam += [k.value for k in d.keys
                                   if isinstance(k, ast.Constant) and "_" in k.value
                                   and k.value not in colunas]
    assert not faltam, faltam
