# CLAUDE.md — guia operacional do repositório

Motor de simulação de Monte Carlo para análise quantitativa de risco, com duas
interfaces sobre o **mesmo** pacote Python. Este arquivo cobre o que quebra se
alguém mexer sem saber. O que ele não repete:

| onde | o que está lá |
|---|---|
| `README.md` | o produto, como rodar, e a ressalva de não afiliação |
| `METHODOLOGY.md` | os métodos: LHS, Iman-Conover, cópulas, ajuste, sensibilidade |
| `LIMITATIONS.md` | o que a simulação não responde |
| `BENCHMARK.md` | custo e escala medidos |

## Três superfícies, um motor

```
mcrisk/          motor puro: NumPy + SciPy, sem I/O, sem biblioteca gráfica
  ├── app.py     Streamlit (local)        } charts.py desenha para os dois,
  │   └── telas/ uma por aba; comum.py     }
  └── index.html Pyodide (GitHub Pages)   } e fica FORA do pacote de propósito
```

O pacote não importa biblioteca gráfica porque ele roda também no navegador via
Pyodide e em script de terceiro. Gráfico é apresentação e mora em `charts.py`.

A versão web roda o mesmo pacote deste repositório, então os números das duas
não podem divergir. Qualquer cálculo que entre só em `telas/` ou só no
`index.html` rompe essa garantia — ele nasce em `mcrisk/`.

## O manifesto do navegador, que é a armadilha nº 1

`index.html` não empacota o Python: ele baixa `mcrisk/*.py` um a um por uma
lista fixa, `PY_ARQUIVOS` (por volta da linha 473). `mcrisk/__init__.py` importa
o pacote inteiro, então **um módulo novo fora da lista impede a página de
abrir**, com um `ImportError` de inicialização parcial que não diz o que houve.

Foi exatamente o que aconteceu quando `copula`, `convergence` e `scenarios`
entraram no pacote. `tests/test_manifesto_web.py` trava isso: ao criar um módulo
em `mcrisk/`, acrescente-o a `PY_ARQUIVOS` na mesma mudança.

## As telas do Streamlit

O `app.py` só monta a página; cada aba é um módulo de `telas/` com uma função
`mostrar()`. Duas regras:

- **Nada de `st.` fora de função em `telas/`.** O Streamlit reexecuta o `app.py`
  a cada clique, mas importa cada módulo uma vez por processo: um
  `st.session_state.setdefault` solto só valeria para a primeira sessão. Por isso
  existe `comum.iniciar_estado()`. `tests/test_telas.py` cobra.
- **O que a barra lateral escolhe chega por parâmetro** (`comum.Controles`), não
  por variável global.

## Invariantes (não negociáveis)

1. **O app não vem com número pré-preenchido.** Todo valor exibido veio de algo
   que o usuário informou ou de algo que a simulação calculou.
2. **Fórmula do usuário nunca passa por `eval()` cru.** String vinda de campo de
   texto é vetor de execução de código; `mcrisk/formula.py` avalia de forma
   restrita. Não troque por `eval`/`exec` por conveniência.
3. **Nada em `mcrisk/` importa biblioteca gráfica, nem faz I/O.**
4. **Parâmetro degenerado: ou resultado correto, ou recusa com mensagem que diz
   o que fazer.** O critério de `tests/test_robustez.py` não é "não quebra".
   Resultado silencioso e errado é o desfecho proibido.
5. **Estatística de saída vem acompanhada do erro de simulação.** `summary.py`
   quantifica quanto do número é ruído de amostragem; não publique média e
   percentil sem isso.
6. **Iman-Conover e cópula não são intercambiáveis.** Iman-Conover impõe
   correlação de **posto** reordenando a amostra, e preserva as marginais
   exatamente. Cópula modela a estrutura de dependência, inclusive nas caudas.
   `mcrisk/copula.py` explica por que os dois coexistem; escolher um "porque dá
   quase no mesmo" é erro de modelagem, e aparece no estresse de cauda.
7. **Cenário e estresse são perguntas distintas**, com mecanismos distintos
   (`mcrisk/scenarios.py`). Confundi-los é o erro comum da área.
8. **Teste de desempenho mede a forma como o custo cresce, não tempo absoluto.**
   Máquina de CI é ruidosa, e limite absoluto vira falha intermitente.
9. **Texto digitado, colado ou de CSV vira número só em `mcrisk/entrada.py`**, e
   leitura ambígua aparece na tela. Até 30/12/2026 cada interface tinha o seu
   `split(",")`: uma coluna do Excel com vírgula decimal virava o dobro de
   valores, e um CSV de data e preço virava a lista dos anos.
10. **Na página web, correlação é guardada pelo id das variáveis**, nunca pela
   posição na grade: por posição, remover uma variável passava a correlação
   dela para outro par.
11. **Número em texto de tela passa por `br()`** (`mcrisk/formato.py`), nunca por
   `{x:.3f}`: as mensagens do motor aparecem na página web, que usa vírgula.
   Exportação e `repr` ficam com ponto. `tests/test_formato.py` cobra.
12. **Teste de bug é executado antes da correção**, para confirmar que o defeito
   era real (`tests/test_auditoria.py`). Teste que já passa no código defeituoso
   não vale nada.

## Mapa do pacote

| módulo | responsabilidade |
|---|---|
| `distributions.py` | registro de distribuições; valida parâmetros e congela a do scipy |
| `sampling.py` | gera U em `[0,1]^k`: Monte Carlo e Latin Hypercube |
| `engine.py` | orquestra modelo → amostragem → correlação → saída |
| `correlation.py` | Iman-Conover (correlação de posto, marginais preservadas) |
| `copula.py` | dependência Gaussiana e t de Student |
| `fitting.py` | ajuste por máxima verossimilhança, ranking AIC/BIC, KS e AD |
| `formula.py` | avaliação restrita da fórmula de saída |
| `entrada.py` | lê números colados e CSV: decide se a vírgula é decimal |
| `formato.py` | `br()`: número de tela com vírgula decimal |
| `sensitivity.py` | tornado, a partir da própria amostra |
| `convergence.py` | critério quantitativo de parada |
| `scenarios.py` | cenários e estresse |
| `summary.py` | estatísticas de saída e erro de simulação |

Separar "gerar U" de "aplicar a ppf" é o que permite trocar Monte Carlo por
Latin Hypercube sem tocar nas marginais.

## Comandos

```bash
pip install -r requirements.txt
pytest -q                     # testpaths=tests, -q já vem do pytest.ini
pytest -m "not slow"          # pula os testes de 1M de iterações
pytest -m slow                # só os de escala
streamlit run app.py          # dashboard local
python tools/benchmark.py     # custo e escala; alimenta o BENCHMARK.md

cd tests-e2e && npm install && npx playwright install --with-deps chromium
npx playwright test           # navegador, inclusive o caso offline
```

## Workflows

| arquivo | o que faz | quando roda | escreve no repo |
|---|---|---|---|
| `tests.yml` | `pytest -q` e carrega o `app.py` via `streamlit.testing.v1.AppTest` | push na `main`, pull request, manual | não |
| `e2e.yml` | Playwright sobre a página do Pyodide, com relatório guardado | push na `main`, pull request, manual | não |

O passo "Verificar que o app carrega" existe porque teste de unidade verde e
app que não sobe são coisas compatíveis: um erro de layout do Streamlit não
aparece em `pytest`.

A publicação no Pages serve a raiz do repositório (`.nojekyll`, `index.html` e
`mcrisk/*.py` são baixados pela página). Não mova `mcrisk/` para dentro de uma
subpasta sem ajustar o caminho em `index.html`.

## Armadilhas

- **Módulo novo em `mcrisk/` sem entrada em `PY_ARQUIVOS`** derruba a versão
  web, e só a versão web. O teste de manifesto é a rede de segurança.
- **A primeira carga do Pyodide baixa cerca de 30 MB** e pode levar minutos.
  Lentidão na primeira visita não é defeito; no `e2e.yml` isso exige paciência
  no timeout, e não um retry que mascare falha real.
- **`default_timeout=180` no `AppTest`** está lá porque a carga do Streamlit com
  SciPy passa do padrão. Reduzir devolve falha intermitente.
- **Matriz de correlação alvo não positiva semidefinida é reparada, com aviso.**
  `correlation.py` projeta na PSD mais próxima (Higham) quando
  `repair_psd=True`, que é o padrão, e levanta quando `repair_psd=False`. O
  reparo nunca é silencioso: `tests/test_robustez.py` trava justamente o aviso.
  Se você suprimir a mensagem, a correlação efetivamente simulada passa a ser
  outra, e ninguém fica sabendo.

## Convenções

- Português; comentário e identificador sem acento, texto de tela com acento.
- O docstring de cada módulo diz **por que** ele existe, e o de cada teste, qual
  incidente o motivou. A suíte é registro de falhas reais.
- Teste confere contra aritmética independente — média analítica, taxa de
  convergência, cobertura — e não contra a própria implementação.
- Mudança entra por pull request com CI verde.

## Convenções comuns a todos os pipelines

@CONVENCOES-COMUNS.md

Esse arquivo é uma cópia sincronizada de
https://github.com/jmagomez/convencoes-claude. Não edite a cópia daqui: a
próxima sincronização a sobrescreve sem avisar. Mude a fonte, e o workflow
"Sincronizar convenções" traz a mudança de volta.
