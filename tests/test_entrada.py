"""
Leitura de numeros colados e de CSV (`mcrisk/entrada.py`).

Incidente de 30/12/2026: na pagina publicada, tres precos colados do Excel
("12,4", "15,1", "9,8", um por linha) viravam SEIS valores, e um CSV de data e
preco virava a lista dos anos (ou dos dias). O ajuste rodava sem reclamar.
O valor esperado de cada caso foi escrito a mao, nao tirado da implementacao.
"""

from __future__ import annotations

import pytest

from mcrisk.entrada import ler_csv, ler_numeros, numero

LISTAS = [
    # virgula decimal
    ("12,4\n15,1\n9,8", [12.4, 15.1, 9.8]),
    ("12,4\r\n15\r\n9,8", [12.4, 15, 9.8]),
    ("12,4; 15,1; 9,8", [12.4, 15.1, 9.8]),
    ("12,4\t15,1\t9,8", [12.4, 15.1, 9.8]),
    ("12,4 15,1 9,8", [12.4, 15.1, 9.8]),
    ("0,7, 0,2, 0,1", [0.7, 0.2, 0.1]),
    ("1.234,56\n2.345,10", [1234.56, 2345.10]),
    ("1.234,56; 2.345; 10", [1234.56, 2345, 10]),
    ("R$ 12,40\nR$ 15,10", [12.4, 15.1]),
    ("-1,5\n+2,5\n\u22123,5", [-1.5, 2.5, -3.5]),
    # virgula separadora: tudo o que ja funcionava continua igual
    ("12.4, 15.1, 9.8", [12.4, 15.1, 9.8]),
    ("12.4,15.1,9.8", [12.4, 15.1, 9.8]),
    ("12.4,15.1\n9.8,10.2", [12.4, 15.1, 9.8, 10.2]),
    ("0, 1000, 5000", [0, 1000, 5000]),
    ("0,1000,5000", [0, 1000, 5000]),
    ("1, 2, 3\n4, 5, 6", [1, 2, 3, 4, 5, 6]),
    ("1, 2,\n3, 4", [1, 2, 3, 4]),
    ("1.234; 2.5", [1.234, 2.5]),
    ("10\n20\n30", [10, 20, 30]),
    ("1e-3, 2.5E2", [0.001, 250]),
    ("", []),
    (None, []),
]


@pytest.mark.parametrize("texto,esperado", LISTAS)
def test_lista(texto, esperado):
    assert ler_numeros(texto).valores == pytest.approx(esperado)


@pytest.mark.parametrize("texto,trecho", [
    ("12,4\n15,1", "decimal"),
    ("12,4", "separador"),
    ("1, 2,3", "separador"),
    ("1,234.56\n2,345.10", "separador"),
    ("1; abc; 3", "“abc”"),
])
def test_leitura_ambigua_ou_parcial_avisa(texto, trecho):
    assert trecho in " ".join(ler_numeros(texto).avisos)


@pytest.mark.parametrize("texto", ["1, 2, 3", "12.4\n15.1", "0.7, 0.2, 0.1"])
def test_leitura_obvia_nao_avisa(texto):
    assert ler_numeros(texto).avisos == []


@pytest.mark.parametrize("texto", ["05/01/2026", "2026-01-05", "12abc", "", "nan", "inf", "1e999"])
def test_o_que_nao_e_numero_inteiro_nao_vira_numero(texto):
    assert numero(texto) is None and numero(texto, True) is None


@pytest.mark.parametrize("texto,nome,posicao,valores", [
    ("data,preco\n2026-01-05,12.4\n2026-01-06,15.1\n", "preco", 2, [12.4, 15.1]),
    ("data;preço\n05/01/2026;12,4\n06/01/2026;1.015,1\n", "preço", 2, [12.4, 1015.1]),
    ('data,preco\n05/01/2026,"12,4"\n06/01/2026,"15,1"\n', "preco", 2, [12.4, 15.1]),
    ("preco\n12,4\n15,1\n", "preco", 1, [12.4, 15.1]),
    ("preco\n12.4\n15.1\n", "preco", 1, [12.4, 15.1]),
    ("a;b\nx;1.234\ny;2.5\n", "b", 2, [1.234, 2.5]),
    ("\ufeffpreco;obs\n12,4;ok\n15,1;\n", "preco", 1, [12.4, 15.1]),
    ("12.4\n15.1\n", "coluna 1", 1, [12.4, 15.1]),
])
def test_csv_acha_a_coluna_de_valores(texto, nome, posicao, valores):
    colunas = ler_csv(texto)
    assert len(colunas) == 1
    c = colunas[0]
    assert (c.nome, c.posicao) == (nome, posicao)
    assert c.valores == pytest.approx(valores)


def test_csv_devolve_todas_as_colunas_numericas():
    colunas = ler_csv("n,preco,volume\n1,12.4,100\n2,15.1,\n")
    assert [c.nome for c in colunas] == ["n", "preco", "volume"]


@pytest.mark.parametrize("texto", ["", "\n\n", "a,b\nx,y\n"])
def test_csv_sem_numero(texto):
    assert ler_csv(texto) == []
