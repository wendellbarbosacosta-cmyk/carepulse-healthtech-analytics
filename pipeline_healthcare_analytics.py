"""
Pipeline de Análise de Sinistralidade, Readmissão Hospitalar e Eficiência Assistencial.
Módulo executivo de Engenharia e Análise de Dados para o setor de Saúde Suplementar (HealthTech & Hospitais).

Padrão de Código: PEP 8 estrito com type hints, vetorização integral NumPy/Pandas e documentação Google-style.
Autor: Wendell Barbosa Costa
Projeto: CarePulse Analytics — HealthTech & Saúde Suplementar
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Dict, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import seaborn as sns

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


@dataclass
class HealthTechConfig:
    """Configurações e hiperparâmetros de negócio do pipeline de saúde."""

    seed: int = 42
    n_registros: int = 600
    output_dir: str = "relatorios_saude"
    meta_sinistralidade_max: float = 0.78  # Benchmark ANS: 75% a 78%
    custo_medio_diaria_uti: float = 4500.00
    custo_medio_diaria_enfermaria: float = 1200.00


class HealthcareAnalyticsPipeline:
    """Pipeline executivo de extração, tratamento, modelagem e geração de insights em Saúde."""

    def __init__(self, config: Optional[HealthTechConfig] = None) -> None:
        self.config = config or HealthTechConfig()
        self.rng = np.random.default_rng(self.config.seed)
        self.df: pd.DataFrame = pd.DataFrame()

    def gerar_dados_sinteticos(self) -> pd.DataFrame:
        """Gera de forma 100% vetorizada dataset calibrado de Saúde Suplementar brasileira."""
        n = self.config.n_registros
        rng = np.random.default_rng(self.config.seed)

        tipos_internacao = [
            "Clínica Geral",
            "Cirúrgica Eletiva",
            "Cirúrgica Emergência",
            "Cardiológica",
            "Oncológica",
        ]
        prob_internacao = [0.35, 0.25, 0.15, 0.15, 0.10]

        faixas_etarias = ["18-35 anos", "36-50 anos", "51-65 anos", "Acima de 65 anos"]
        prob_etarias = [0.18, 0.22, 0.32, 0.28]

        hospitais = [
            "Hospital Samaritano Central",
            "Rede D'Or Barra",
            "Hospital Sírio Metropolitano",
            "Hospital Santa Cruz",
            "Clínica Vida & Saúde",
        ]
        planos = [
            "Plano Básico Individual",
            "Plano Especial Corporativo",
            "Plano Executivo Premium",
        ]

        pacientes_id = np.array([f"PAC-{1000 + i}" for i in range(n)])
        internacoes_tipo = rng.choice(tipos_internacao, size=n, p=prob_internacao)
        etarias = rng.choice(faixas_etarias, size=n, p=prob_etarias)
        hospitais_alocados = rng.choice(hospitais, size=n)
        planos_alocados = rng.choice(planos, size=n, p=[0.45, 0.40, 0.15])
        comorbidades_count = np.clip(rng.poisson(lam=1.4, size=n), 0, 4).astype(int)

        alta_complexidade = np.isin(
            internacoes_tipo, ["Cirúrgica Emergência", "Cardiológica", "Oncológica"]
        ) | (etarias == "Acima de 65 anos")

        dias_internacao = np.where(
            alta_complexidade,
            rng.gamma(shape=3.5, scale=2.5, size=n).astype(int) + 2,
            rng.gamma(shape=2.0, scale=1.5, size=n).astype(int) + 1,
        )
        dias_internacao = np.maximum(dias_internacao, 1)

        uti_alta = rng.binomial(n=np.minimum(dias_internacao, 10), p=0.45)
        uti_baixa = rng.binomial(n=np.minimum(dias_internacao, 5), p=0.15)
        dias_uti = np.minimum(np.where(alta_complexidade, uti_alta, uti_baixa), dias_internacao)

        custo_base = (
            (dias_internacao - dias_uti) * self.config.custo_medio_diaria_enfermaria
            + dias_uti * self.config.custo_medio_diaria_uti
        )
        is_cirurgica = np.char.startswith(internacoes_tipo.astype(str), "Cirúrgica")
        custo_opme = np.where(
            is_cirurgica,
            rng.uniform(2000.0, 18000.0, size=n),
            rng.uniform(800.0, 6000.0, size=n),
        )
        custo_total_sinistro = np.maximum(
            np.round(custo_base + custo_opme + rng.normal(1500.0, 400.0, size=n), 2),
            1200.0,
        )

        valor_mensalidade_ano = np.round(
            np.select(
                [
                    planos_alocados == "Plano Executivo Premium",
                    planos_alocados == "Plano Especial Corporativo",
                ],
                [
                    rng.uniform(24000.0, 36000.0, size=n),
                    rng.uniform(14000.0, 22000.0, size=n),
                ],
                default=rng.uniform(8000.0, 13000.0, size=n),
            ),
            2,
        )

        # LACE Index vetorizado
        pts_l = np.minimum(dias_internacao, 7)
        pts_a = np.where(
            (internacoes_tipo == "Cirúrgica Emergência") | (internacoes_tipo == "Cardiológica"),
            3,
            0,
        )
        pts_c = np.minimum(comorbidades_count * 2, 5)
        pts_e = rng.choice([0, 1, 2, 3], size=n, p=[0.50, 0.30, 0.15, 0.05])
        lace_scores = (pts_l + pts_a + pts_c + pts_e).astype(int)

        prob_readm = np.minimum(
            0.04 + (lace_scores / 20.0) * 0.40 + np.where(dias_uti > 2, 0.12, 0.0),
            0.85,
        )
        readmissao_30d = rng.random(n) < prob_readm

        taxa_glosa = (rng.beta(a=2, b=15, size=n) * 100.0) + np.where(
            internacoes_tipo == "Cirúrgica Emergência", 4.5, 0.0
        )
        taxa_glosa_prestador = np.round(np.minimum(taxa_glosa, 30.0), 2)

        df = pd.DataFrame(
            {
                "paciente_id": pacientes_id,
                "plano_saude": planos_alocados,
                "faixa_etaria": etarias,
                "hospital_prestador": hospitais_alocados,
                "tipo_internacao": internacoes_tipo,
                "num_comorbidades": comorbidades_count,
                "dias_internacao": dias_internacao,
                "dias_uti": dias_uti,
                "custo_sinistro_rs": custo_total_sinistro,
                "receita_anual_rs": valor_mensalidade_ano,
                "lace_index": lace_scores,
                "readmissao_30_dias": readmissao_30d,
                "taxa_glosa_pct": taxa_glosa_prestador,
            }
        )
        self.df = df
        return df

    def engenharia_features_e_kpis(self) -> pd.DataFrame:
        """Enriquece o DataFrame com métricas atuariais da ANS e segmentações clínicas."""
        df = self.df.copy()
        df["sinistralidade_pct"] = (
            (df["custo_sinistro_rs"] / df["receita_anual_rs"]) * 100
        ).round(2)
        condicoes_lace = [
            df["lace_index"] <= 4,
            df["lace_index"] <= 9,
        ]
        rotulos_lace = [
            "Baixo Risco (LACE 0-4)",
            "Médio Risco (LACE 5-9)",
        ]
        df["faixa_risco_lace"] = np.select(
            condicoes_lace, rotulos_lace, default="Alto Risco (LACE 10+)"
        )
        df["valor_glosa_rs"] = (
            df["custo_sinistro_rs"] * (df["taxa_glosa_pct"] / 100)
        ).round(2)
        df["flag_custo_catastrofico"] = df["custo_sinistro_rs"] >= 25000.0
        self.df = df
        return df

    def calcular_kpis_executivos(self) -> Dict[str, float]:
        """Calcula os indicadores-chave de desempenho atuarial e assistencial."""
        df = self.df
        total_sinistros = float(df["custo_sinistro_rs"].sum())
        total_receita = float(df["receita_anual_rs"].sum())
        sinistralidade_global = (total_sinistros / max(1.0, total_receita)) * 100
        taxa_readmissao = (float(df["readmissao_30_dias"].sum()) / max(1, len(df))) * 100
        total_glosas = float(df["valor_glosa_rs"].sum())

        return {
            "total_pacientes": len(df),
            "sinistralidade_global_pct": round(sinistralidade_global, 2),
            "taxa_readmissao_30d_pct": round(taxa_readmissao, 2),
            "custo_total_sinistros_rs": round(total_sinistros, 2),
            "custo_medio_internacao_rs": round(float(df["custo_sinistro_rs"].mean()), 2),
            "tempo_medio_permanencia_dias": round(float(df["dias_internacao"].mean()), 1),
            "taxa_ocupacao_uti_pct": round(
                (float(df["dias_uti"].sum()) / max(1.0, float(df["dias_internacao"].sum()))) * 100,
                2,
            ),
            "total_glosas_auditadas_rs": round(total_glosas, 2),
        }


# =============================================================================
# 4. STORYTELLING & RESPOSTA ÀS 3 PERGUNTAS CRÍTICAS DE NEGÓCIO
# =============================================================================

def responder_pergunta_1(df: pd.DataFrame) -> pd.DataFrame:
    """Pergunta 1: Perfis e faixas de risco LACE que concentram as readmissões hospitalares."""
    resumo = (
        df.groupby(["faixa_risco_lace", "faixa_etaria"])
        .agg(
            total_pacientes=("paciente_id", "count"),
            readmissoes_30d=("readmissao_30_dias", "sum"),
            media_comorbidades=("num_comorbidades", "mean"),
            media_permanencia_dias=("dias_internacao", "mean"),
            custo_medio_rs=("custo_sinistro_rs", "mean"),
        )
        .reset_index()
    )
    resumo["taxa_readmissao_pct"] = (
        (resumo["readmissoes_30d"] / resumo["total_pacientes"]) * 100
    ).round(2)
    resumo["media_comorbidades"] = resumo["media_comorbidades"].round(1)
    resumo["media_permanencia_dias"] = resumo["media_permanencia_dias"].round(1)
    resumo["custo_medio_rs"] = resumo["custo_medio_rs"].round(2)
    return resumo.sort_values(by="taxa_readmissao_pct", ascending=False)


def responder_pergunta_2(df: pd.DataFrame) -> pd.DataFrame:
    """Pergunta 2: Custos catastróficos e prestadores com distorções de faturamento e glosas."""
    resumo = (
        df.groupby(["hospital_prestador", "tipo_internacao"])
        .agg(
            internacoes=("paciente_id", "count"),
            custo_total_rs=("custo_sinistro_rs", "sum"),
            custo_medio_rs=("custo_sinistro_rs", "mean"),
            taxa_glosa_media_pct=("taxa_glosa_pct", "mean"),
            total_glosas_rs=("valor_glosa_rs", "sum"),
            casos_catastroficos=("flag_custo_catastrofico", "sum"),
        )
        .reset_index()
    )
    resumo["custo_medio_rs"] = resumo["custo_medio_rs"].round(2)
    resumo["taxa_glosa_media_pct"] = resumo["taxa_glosa_media_pct"].round(2)
    resumo["total_glosas_rs"] = resumo["total_glosas_rs"].round(2)
    return resumo.sort_values(by="custo_total_rs", ascending=False)


def responder_pergunta_3(df: pd.DataFrame) -> Dict[str, float]:
    """Pergunta 3: Modelagem de ROI de Navegação Pós-Alta e Auditoria Concorrente."""
    total_sinistros = float(df["custo_sinistro_rs"].sum())
    total_receita = float(df["receita_anual_rs"].sum())
    mlr_atual_pct = (total_sinistros / max(1.0, total_receita)) * 100

    alto_risco = df[df["faixa_risco_lace"] == "Alto Risco (LACE 10+)"]
    custo_readmissoes_alto_risco = float(
        alto_risco[alto_risco["readmissao_30_dias"]]["custo_sinistro_rs"].sum()
    )
    economia_readmissoes = custo_readmissoes_alto_risco * 0.45

    total_glosas = float(df["valor_glosa_rs"].sum())
    economia_glosas = total_glosas * 0.30

    beneficio_total = economia_readmissoes + economia_glosas
    custo_programa = 180000.0
    roi_multiplicador = round(beneficio_total / custo_programa, 2)

    novo_sinistro_projetado = total_sinistros - beneficio_total
    mlr_projetado_pct = (novo_sinistro_projetado / max(1.0, total_receita)) * 100

    return {
        "sinistralidade_mlr_atual_pct": round(mlr_atual_pct, 2),
        "economia_readmissoes_evitadas_rs": round(economia_readmissoes, 2),
        "economia_auditoria_glosas_rs": round(economia_glosas, 2),
        "beneficio_total_anual_rs": round(beneficio_total, 2),
        "custo_programa_gestao_rs": custo_programa,
        "roi_multiplicador": roi_multiplicador,
        "sinistralidade_mlr_projetada_pct": round(mlr_projetado_pct, 2),
    }


def export_visual_reports(
    df: pd.DataFrame,
    output_dir: Optional[Path] = None,
) -> None:
    """Exporta gráficos estáticos Seaborn (300 DPI) e painel interativo Plotly."""
    target_dir = output_dir or (Path(__file__).resolve().parent / "relatorios_saude")
    target_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="muted")

    # 1. Readmissão 30d por Risco LACE e Faixa Etária
    resumo_p1 = responder_pergunta_1(df)
    ordem_lace = [
        "Baixo Risco (LACE 0-4)",
        "Médio Risco (LACE 5-9)",
        "Alto Risco (LACE 10+)",
    ]
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(
        data=resumo_p1,
        x="faixa_risco_lace",
        y="taxa_readmissao_pct",
        hue="faixa_etaria",
        order=[o for o in ordem_lace if o in resumo_p1["faixa_risco_lace"].values],
        palette="flare",
        ax=ax,
    )
    ax.set_title(
        "CarePulse — Taxa de Readmissão Hospitalar 30d (%) por LACE Index e Faixa Etária",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xlabel("Classificação de Risco LACE", fontsize=11)
    ax.set_ylabel("Taxa de Readmissão 30d (%)", fontsize=11)
    ax.legend(title="Faixa Etária", fontsize=9)
    plt.tight_layout()
    fig.savefig(target_dir / "01_readmissao_por_risco_lace.png", dpi=300)
    plt.close(fig)

    # 2. Custo Total de Sinistros e Glosas por Hospital Prestador
    resumo_hosp = (
        df.groupby("hospital_prestador", as_index=False)[["custo_sinistro_rs", "valor_glosa_rs"]]
        .sum()
        .sort_values("custo_sinistro_rs", ascending=False)
    )
    resumo_hosp["custo_mi"] = resumo_hosp["custo_sinistro_rs"] / 1e6

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(
        data=resumo_hosp,
        x="custo_mi",
        y="hospital_prestador",
        hue="hospital_prestador",
        palette="magma",
        legend=False,
        ax=ax,
    )
    ax.set_title(
        "CarePulse — Custo Assistencial Total por Hospital Prestador (R$ Milhões)",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xlabel("Custo Total de Sinistros (R$ Milhões)", fontsize=11)
    ax.set_ylabel("Hospital Prestador", fontsize=11)
    plt.tight_layout()
    fig.savefig(target_dir / "02_sinistros_e_glosas_por_hospital.png", dpi=300)
    plt.close(fig)

    # 3. Painel Interativo Plotly
    fig_plotly = px.scatter(
        df,
        x="lace_index",
        y="custo_sinistro_rs",
        size="dias_internacao",
        color="faixa_risco_lace",
        hover_data=["paciente_id", "hospital_prestador", "tipo_internacao", "taxa_glosa_pct"],
        title="CarePulse Analytics — Score LACE vs. Custo Assistencial (R$) & Permanência",
        labels={
            "lace_index": "Score LACE Index",
            "custo_sinistro_rs": "Custo do Sinistro (R$)",
            "faixa_risco_lace": "Risco Clínico LACE",
        },
        template="plotly_dark",
    )
    fig_plotly.write_html(str(target_dir / "painel_saude_interativo.html"))


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    print("=" * 80)
    print("🏥 CAREPULSE: PIPELINE EXECUTIVO DE SINISTRALIDADE (MLR) & READMISSÃO LACE")
    print("=" * 80)

    pipeline = HealthcareAnalyticsPipeline()
    pipeline.gerar_dados_sinteticos()
    df_final = pipeline.engenharia_features_e_kpis()
    kpis = pipeline.calcular_kpis_executivos()

    print(f"✓ Base gerada e processada com {kpis['total_pacientes']} internações hospitalares.")
    print(f"✓ Sinistralidade Global (MLR): {kpis['sinistralidade_global_pct']}% (Meta ANS: <=78.0%)")
    print(f"✓ Taxa de Readmissão 30d: {kpis['taxa_readmissao_30d_pct']}% (Meta: <=10.0%)")
    print(f"✓ Total Sinistros Assistenciais: R$ {kpis['custo_total_sinistros_rs']:,.2f}")
    print(f"✓ Total Glosas Auditadas: R$ {kpis['total_glosas_auditadas_rs']:,.2f}")

    print("\n--- PERGUNTA 1: Readmissão 30d por Risco LACE e Faixa Etária (Top 5) ---")
    print(responder_pergunta_1(df_final).head(5).to_string(index=False))

    print("\n--- PERGUNTA 2: Prestadores e Tipos de Internação de Maior Custo e Glosa (Top 5) ---")
    print(responder_pergunta_2(df_final).head(5).to_string(index=False))

    print("\n--- PERGUNTA 3: ROI de Saúde Populacional e Recuperação de MLR ---")
    for k, v in responder_pergunta_3(df_final).items():
        print(f"  • {k}: {v:,.2f}" if isinstance(v, float) else f"  • {k}: {v}")

    export_visual_reports(df_final, output_dir=base_dir / pipeline.config.output_dir)
    output_path = base_dir / "dataset_healthcare_sinistralidade.csv"
    df_final.to_csv(output_path, index=False, encoding="utf-8")
    print(f"\n✓ Relatórios 300 DPI, Plotly HTML e CSV exportados: {output_path.name}")
    print("=" * 80)


if __name__ == "__main__":
    main()
