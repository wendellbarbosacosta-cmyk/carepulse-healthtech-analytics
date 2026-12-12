#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Testes automatizados do módulo CarePulse (HealthTech, LACE Index & MLR)."""

from pathlib import Path
import os
import sys
import numpy as np
import pandas as pd
import pytest

MODULE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if MODULE_DIR not in sys.path:
    sys.path.insert(0, MODULE_DIR)

from pipeline_healthcare_analytics import (
    HealthTechConfig,
    HealthcareAnalyticsPipeline,
    export_visual_reports,
    responder_pergunta_1,
    responder_pergunta_2,
    responder_pergunta_3,
)


@pytest.fixture(scope="module")
def pipeline_processed() -> HealthcareAnalyticsPipeline:
    config = HealthTechConfig(n_registros=300, seed=42)
    pipeline = HealthcareAnalyticsPipeline(config)
    pipeline.gerar_dados_sinteticos()
    pipeline.engenharia_features_e_kpis()
    return pipeline


def test_healthtech_config_defaults():
    """Valida parâmetros padrão de negócio e benchmark ANS."""
    cfg = HealthTechConfig()
    assert cfg.seed == 42
    assert cfg.n_registros == 600
    assert cfg.meta_sinistralidade_max == 0.78
    assert cfg.custo_medio_diaria_uti == 4500.00
    assert cfg.custo_medio_diaria_enfermaria == 1200.00


def test_gerar_dados_sinteticos_estrutura(pipeline_processed: HealthcareAnalyticsPipeline):
    """Valida formato, schema e ausência de nulos na base vetorizada."""
    df = pipeline_processed.df
    assert len(df) == 300
    assert not df.isnull().values.any()
    colunas_esperadas = [
        "paciente_id", "plano_saude", "faixa_etaria", "hospital_prestador",
        "tipo_internacao", "num_comorbidades", "dias_internacao", "dias_uti",
        "custo_sinistro_rs", "receita_anual_rs", "lace_index",
        "readmissao_30_dias", "taxa_glosa_pct",
    ]
    for col in colunas_esperadas:
        assert col in df.columns
    assert (df["dias_internacao"] >= 1).all()
    assert (df["dias_uti"] <= df["dias_internacao"]).all()
    assert (df["custo_sinistro_rs"] >= 1200.0).all()
    assert (df["receita_anual_rs"] > 0).all()


def test_gerar_dados_determinismo():
    """Garante reprodutibilidade determinística sob a mesma seed."""
    p1 = HealthcareAnalyticsPipeline(HealthTechConfig(n_registros=100, seed=42))
    p2 = HealthcareAnalyticsPipeline(HealthTechConfig(n_registros=100, seed=42))
    pd.testing.assert_frame_equal(p1.gerar_dados_sinteticos(), p2.gerar_dados_sinteticos())


def test_engenharia_features_e_kpis_regras_lace():
    """Verifica regras de categorização LACE e cálculo de glosas."""
    df_teste = pd.DataFrame({
        "paciente_id": ["PAC-1", "PAC-2", "PAC-3"],
        "plano_saude": ["Plano Executivo Premium"] * 3,
        "faixa_etaria": ["18-35 anos", "51-65 anos", "Acima de 65 anos"],
        "hospital_prestador": ["Hospital Samaritano Central"] * 3,
        "tipo_internacao": ["Clínica Geral", "Cirúrgica Eletiva", "Cirúrgica Emergência"],
        "num_comorbidades": [0, 2, 4],
        "dias_internacao": [2, 5, 12],
        "dias_uti": [0, 1, 4],
        "custo_sinistro_rs": [5000.0, 20000.0, 45000.0],
        "receita_anual_rs": [10000.0, 20000.0, 30000.0],
        "lace_index": [3, 7, 14],
        "readmissao_30_dias": [False, False, True],
        "taxa_glosa_pct": [5.0, 10.0, 20.0],
    })

    pipeline = HealthcareAnalyticsPipeline()
    pipeline.df = df_teste
    df_res = pipeline.engenharia_features_e_kpis()

    assert df_res.loc[0, "faixa_risco_lace"] == "Baixo Risco (LACE 0-4)"
    assert df_res.loc[0, "valor_glosa_rs"] == 250.0
    assert not df_res.loc[0, "flag_custo_catastrofico"]
    assert df_res.loc[0, "sinistralidade_pct"] == 50.0
    assert df_res.loc[1, "faixa_risco_lace"] == "Médio Risco (LACE 5-9)"
    assert df_res.loc[2, "faixa_risco_lace"] == "Alto Risco (LACE 10+)"
    assert df_res.loc[2, "valor_glosa_rs"] == 9000.0
    assert df_res.loc[2, "flag_custo_catastrofico"]


def test_glosas_e_sinistralidade_formulas(pipeline_processed: HealthcareAnalyticsPipeline):
    """Confirma exatidão das colunas derivadas de glosa e sinistralidade."""
    df = pipeline_processed.df
    expected_glosa = (df["custo_sinistro_rs"] * (df["taxa_glosa_pct"] / 100.0)).round(2)
    np.testing.assert_allclose(df["valor_glosa_rs"], expected_glosa, atol=0.02)
    expected_mlr = ((df["custo_sinistro_rs"] / df["receita_anual_rs"]) * 100.0).round(2)
    np.testing.assert_allclose(df["sinistralidade_pct"], expected_mlr, atol=0.02)


def test_calcular_kpis_executivos(pipeline_processed: HealthcareAnalyticsPipeline):
    """Valida métricas atuariais agregadas."""
    kpis = pipeline_processed.calcular_kpis_executivos()
    assert kpis["total_pacientes"] == 300
    assert kpis["sinistralidade_global_pct"] > 0
    assert 0.0 <= kpis["taxa_ocupacao_uti_pct"] <= 100.0
    assert kpis["total_glosas_auditadas_rs"] > 0


def test_pergunta_1_readmissao_lace(pipeline_processed: HealthcareAnalyticsPipeline):
    """Valida Pergunta 1: agrupamento LACE x faixa etária e ordenação por readmissão."""
    p1 = responder_pergunta_1(pipeline_processed.df)
    assert isinstance(p1, pd.DataFrame)
    assert "taxa_readmissao_pct" in p1.columns
    assert p1["taxa_readmissao_pct"].iloc[0] == p1["taxa_readmissao_pct"].max()


def test_pergunta_2_prestadores_e_glosas(pipeline_processed: HealthcareAnalyticsPipeline):
    """Valida Pergunta 2: ranking de custo assistencial e glosas por prestador."""
    p2 = responder_pergunta_2(pipeline_processed.df)
    assert isinstance(p2, pd.DataFrame)
    assert "total_glosas_rs" in p2.columns
    assert p2["custo_total_rs"].iloc[0] == p2["custo_total_rs"].max()


def test_pergunta_3_roi_navegacao_e_glosas(pipeline_processed: HealthcareAnalyticsPipeline):
    """Valida Pergunta 3: redução de MLR projetado e ROI > 1x."""
    p3 = responder_pergunta_3(pipeline_processed.df)
    assert isinstance(p3, dict)
    assert p3["sinistralidade_mlr_projetada_pct"] < p3["sinistralidade_mlr_atual_pct"]
    assert p3["beneficio_total_anual_rs"] > p3["custo_programa_gestao_rs"]
    assert p3["roi_multiplicador"] > 1.0


def test_export_visual_reports(tmp_path: Path, pipeline_processed: HealthcareAnalyticsPipeline):
    """Garante geração de gráficos PNG (300 DPI) e painel Plotly HTML sem erros."""
    export_visual_reports(pipeline_processed.df, output_dir=tmp_path)
    png1 = tmp_path / "01_readmissao_por_risco_lace.png"
    png2 = tmp_path / "02_sinistros_e_glosas_por_hospital.png"
    html = tmp_path / "painel_saude_interativo.html"
    assert png1.exists() and png1.stat().st_size > 10_000
    assert png2.exists() and png2.stat().st_size > 10_000
    assert html.exists() and html.stat().st_size > 10_000
