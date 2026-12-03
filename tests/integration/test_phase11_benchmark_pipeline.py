"""Integration test running Phase 11 predictor, search, and cross-target pipelines end-to-end."""

from evanthea.benchmark.model_registry import get_default_model_registry
from evanthea.benchmark.registry import DEFAULT_REGISTRY_PATH, DatasetRegistry
from evanthea.benchmark.reporting import generate_phase11_reports
from evanthea.benchmark.runner import run_predictor_benchmark_matrix, run_search_benchmark_matrix


def test_phase11_end_to_end_benchmark_search_and_reporting(tmp_path):
    reg = DatasetRegistry.load(DEFAULT_REGISTRY_PATH)
    yap1 = reg.load_dataset("YAP1_HUMAN_Araya_2012")
    tem1 = reg.load_dataset("BLAT_ECOLX_Firnberg_2014")
    fp_ddg = reg.load_dataset("FireProtDB_ddG_v2").subset_by_uniprot("P06654")
    fp_dtm = reg.load_dataset("FireProtDB_dTm_v2").subset_by_uniprot("P00720")

    models = get_default_model_registry(include_heavy_plm=False)
    metric_recs = run_predictor_benchmark_matrix(
        datasets=[yap1, tem1, fp_ddg, fp_dtm],
        protocols=["mutation_order", "position_held_out"],
        models=models,
        seeds=(42,),
        manifest_dir=tmp_path / "manifests",
        max_test_eval=200,
    )
    assert any(r.status == "COMPLETED" and r.dataset_id == "YAP1_HUMAN_Araya_2012" for r in metric_recs)
    assert any(r.status == "UNSUPPORTED" and r.dataset_id == "BLAT_ECOLX_Firnberg_2014" for r in metric_recs)

    search_recs = run_search_benchmark_matrix(
        datasets=[yap1, tem1],
        seeds=(42, 59, 76),
        budget_evaluations=40,
        population_size=10,
        max_generations=4,
        max_library_size=500,
        run_archives_dir=tmp_path / "run_archives",
        include_plm_surrogate=False,
    )
    assert any(s.experiment_type == "blind_library_screening" and s.status == "COMPLETED" for s in search_recs)
    assert any(s.experiment_type == "unconstrained_de_novo" and s.status == "COMPLETED" for s in search_recs)
    assert any(s.dataset_id == "BLAT_ECOLX_Firnberg_2014" and s.status == "UNSUPPORTED" for s in search_recs)

    rep_path = generate_phase11_reports(metric_recs, search_recs, out_dir=tmp_path / "phase11_out")
    assert rep_path.is_file()
    assert (tmp_path / "phase11_out" / "benchmarks" / "benchmark_matrix.csv").is_file()
    assert (tmp_path / "phase11_out" / "benchmarks" / "search_benchmark_matrix.csv").is_file()
    assert (tmp_path / "phase11_out" / "cross_target" / "cross_target_model_summary.csv").is_file()
    assert (tmp_path / "phase11_out" / "cross_target" / "leave_one_target_out.csv").is_file()
