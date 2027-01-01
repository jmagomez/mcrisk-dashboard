"""
Modulo de `telas/` nao chama Streamlit no import.

O Streamlit reexecuta o app.py a cada interacao, mas importa cada modulo uma vez
por processo. Um `st.session_state.setdefault` solto em `telas/` valeria para a
primeira sessao, e a segunda quebraria com KeyError - o que um teste de uma
sessao so nao mostra.
"""
import ast
from pathlib import Path

import pytest

TELAS = sorted((Path(__file__).resolve().parents[1] / "telas").glob("*.py"))


@pytest.mark.parametrize("caminho", TELAS, ids=lambda c: c.name)
def test_nada_de_streamlit_fora_de_funcao(caminho):
    arvore = ast.parse(caminho.read_text(encoding="utf-8"))
    soltos = [
        no.lineno
        for topo in arvore.body
        if not isinstance(topo, (ast.FunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom))
        for no in ast.walk(topo)
        if isinstance(no, ast.Name) and no.id == "st"
    ]
    assert not soltos, f"{caminho.name}: st. no nivel do modulo, linhas {soltos}"


def test_todas_as_telas_estao_na_pasta():
    assert len(TELAS) >= 9
