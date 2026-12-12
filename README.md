# 🏥 CarePulse Analytics — Diagnóstico de Sinistralidade Operacional (MLR), Readmissão Hospitalar e Eficiência Assistencial

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Pandas](https://img.shields.io/badge/Pandas-Vectorized%20Pipeline-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Seaborn](https://img.shields.io/badge/Seaborn-300%20DPI%20Charts-4C72B0?style=for-the-badge)](https://seaborn.pydata.org/)
[![Plotly](https://img.shields.io/badge/Plotly-Interactive%20HTML-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)](https://plotly.com/)
[![Pytest](https://img.shields.io/badge/Pytest-10%2F10%20Passed%20(100%25)-brightgreen?style=for-the-badge&logo=pytest&logoColor=white)](https://pytest.org)
[![CI Pipeline](https://github.com/wendellbarbosacosta-cmyk/carepulse-healthtech-analytics/actions/workflows/ci.yml/badge.svg)](https://github.com/wendellbarbosacosta-cmyk/carepulse-healthtech-analytics/actions)
[![ANS Compliance](https://img.shields.io/badge/Standard-ANS%20HealthTech-DC2626?style=for-the-badge)](https://www.gov.br/ans/pt-br)
[![PEP 8](https://img.shields.io/badge/Code%20Style-PEP%208-10B981?style=for-the-badge)](https://peps.python.org/pep-0008/)

> **Projeto Executivo de Portfólio de Data Analytics** focado no setor de **Saúde Suplementar (HealthTech, Operadoras de Planos de Saúde e Gestão Hospitalar)**.  
> Auditoria de **600 internações hospitalares** modelando **Sinistralidade (MLR)**, estratificação clínica de risco pelo **LACE Index**, readmissões precoces em 30 dias e recuperação de **glosas médicas** em OPME/UTI.

---

## 📌 1. Contexto do Problema de Negócio

No setor de Saúde Suplementar brasileiro regulado pela ANS, o **Índice de Sinistralidade (Medical Loss Ratio - MLR)** é a métrica mestra de solvência atuarial:

$$\text{Sinistralidade (MLR)} = \frac{\sum \text{Custos Assistenciais Hospitalares}}{\sum \text{Receitas de Contraprestações}} \times 100$$

Quando o MLR supera a zona de segurança regulatória (75% a 78%), a operadora consome reservas técnicas e perde competitividade comercial. O pipeline **CarePulse** investiga duas causas raízes críticas:
1. **Ciclo da Readmissão Hospitalar Precoce (30 dias):** Pacientes de alta complexidade sem transição segura de cuidados retornam ao pronto-socorro em menos de um mês, duplicando custos assistenciais.
2. **Diárias de UTI Prolongadas & Glosas de Faturamento:** Internações cirúrgicas de emergência com uso intensivo de OPME e alta taxa de cobranças controversas entre hospitais credenciados.

---

## 🎯 2. Regras Clínicas & KPIs Principais Auditados

| Indicador Atuarial / Clínico | Definição & Critério Técnico | Benchmark ANS / Mercado |
| :--- | :--- | :---: |
| **Índice de Sinistralidade (MLR)** | Relação entre custo total de sinistros e receita anual | `75,0% a 78,0%` |
| **LACE Index (Risco Clínico)** | Score composto: *Length of stay + Acuity + Comorbidities + ED visits* | `Baixo (0-4) \| Médio (5-9) \| Alto (10+)` |
| **Custo Catastrófico** | Internações com desembolso assistencial `>= R$ 25.000,00` | Monitoramento beira-leito |
| **Taxa de Readmissão 30d** | Retorno não planejado em até 30 dias pós-alta | `<= 10,0%` |
| **Glosas Médicas Auditadas** | Percentual retido sobre o sinistro por inconsistência de conta/OPME | Auditoria concorrente em tempo real |

---

## 🔍 3. Storytelling Executivo: Resposta às 3 Perguntas Críticas

### ❓ Pergunta 1: Quais perfis e faixas de risco LACE concentram as readmissões em 30 dias?
* **Diagnóstico Quantitativo:** Pacientes classificados no quadrante de **Alto Risco (LACE 10+)** atingem taxas de readmissão entre **30% e 40%+** (destaque para a faixa de 51–65 anos com **40,26%** e custo médio superior a **R$ 29.374/internação**).
* **Decisão de Negócio:** Estruturar célula de **Navegação Pós-Alta** com telemonitoramento em D+2 e D+10 e reconciliação medicamentosa para pacientes LACE `>= 10`.

### ❓ Pergunta 2: Onde estão os custos catastróficos e quais prestadores concentram as distorções de glosa?
* **Diagnóstico Quantitativo:** Cirurgias de Emergência e procedimentos Eletivos/Cardiológicos respondem pela maior fatia de desembolso (ex.: *Hospital Sírio Metropolitano — Cirúrgica Eletiva* com **R$ 853,8k** e *Hospital Samaritano Central — Cirúrgica Emergência* com ticket médio de **R$ 38.257,49**, **100% de casos catastróficos** e taxa média de glosa de **14,60%**).
* **Decisão de Negócio:** Implantar **Auditoria Concorrente Beira-Leito** e renegociar tabelas de pacotes cirúrgicos (*bundled payments*).

### ❓ Pergunta 3: Qual o ROI de estruturar Gestão de Saúde Populacional + Auditoria Concorrente?
* **Investimento do Programa:** R$ 180.000,00/ano (enfermeiros navegadores, médico auditor e plataforma de telemonitoramento).
* **Benefício Anual Projetado:** **R$ 2.194.909,49/ano** (**R$ 1.634.240,52** em readmissões evitadas no grupo LACE 10+ + **R$ 560.668,97** em recuperação de glosas controversas).
* **Retorno Financeiro:** **ROI de 12,19x no Ano 1**, reduzindo o MLR global da base simulada em **-22,40 p.p.** (de 151,11% para 128,71%).

---

## 📈 4. Visualizações Analíticas (300 DPI & Plotly HTML)

Ao executar `python pipeline_healthcare_analytics.py`, são gerados em `relatorios_saude/`:

### Taxa de Readmissão 30d (%) por LACE Index e Faixa Etária
![Readmissão por Risco LACE](./relatorios_saude/01_readmissao_por_risco_lace.png)

### Custo Assistencial Total por Hospital Prestador (R$ Milhões)
![Sinistros e Glosas por Hospital](./relatorios_saude/02_sinistros_e_glosas_por_hospital.png)

* **Painel Interativo Web:** [`relatorios_saude/painel_saude_interativo.html`](./relatorios_saude/painel_saude_interativo.html) (Plotly Dark Theme correlacionando Score LACE, Custo do Sinistro e Permanência Hospitalar).

---

## 🛠️ 5. Como Executar Localmente

```bash
git clone https://github.com/wendellbarbosacosta-cmyk/carepulse-healthtech-analytics.git
cd carepulse-healthtech-analytics
python -m venv .venv
.\.venv\Scripts\Activate.ps1   # Windows PowerShell (ou source .venv/bin/activate no Linux/macOS)
pip install -r requirements.txt
pytest -v
python pipeline_healthcare_analytics.py
```

---

## 👤 Autor

**Wendell Barbosa Costa**  
*Tech Lead & Especialista em Análise de Dados, HealthTech & Inteligência de Negócio*  
* Perfil GitHub: [@wendellbarbosacosta-cmyk](https://github.com/wendellbarbosacosta-cmyk)

---

## 📅 Auditoria e Certificação Técnica
- **Data da Auditoria e Validação:** 12/12/2026
- **Status da Validação:** 10/10 testes unitários aprovados (Pytest), geração sintética 100% vetorizada em NumPy/Pandas, gráficos 300 DPI e CI/CD ativo via GitHub Actions.
