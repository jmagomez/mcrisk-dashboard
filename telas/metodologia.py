"""Aba 6: metodos, premissas e referencias."""

from __future__ import annotations

import streamlit as st


def mostrar() -> None:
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
