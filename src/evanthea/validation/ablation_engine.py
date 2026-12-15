"""Phase 18.4 Full-System Ablation (`F0..F8`) & 6 Pairwise Subsystem Interaction Engine."""

from __future__ import annotations

import math
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Tuple
import numpy as np
from scipy.stats import ttest_rel, wilcoxon

from evanthea.active_learning.benchmarks import build_dev_fitted_calibrators
from evanthea.benchmark.registry import DEFAULT_REGISTRY_PATH, DatasetRegistry
from evanthea.optimization.orchestration import precompute_wt_esm2_logprobs
from evanthea.rl.evolution_env.state import POMDP_OBS_DIM
from evanthea.rl.policies import DQNStrategyPolicy, StaticPolicyBaseline
from evanthea.rl.rlae_runner import PreparedTargetBundle, train_rlae_policy
from evanthea.structure.integration import TargetStructuralProfile, build_target_structural_profile
from evanthea.uncertainty import MultiModelCommitteeUncertainty
from evanthea.validation.generalization_engine import _orient_dataset_for_maximization
from evanthea.validation.validation_registry import ValidationRegistry, write_csv_rows
from evanthea.verification import apply_holm_bonferroni
from evanthea.workbench import DependencyOverrides, ExperimentOrchestrator
from evanthea.workbench.benchmarks import make_workbench_spec
from evanthea.workbench.orchestration.dependency_resolver import build_protocol_aware_target_bundle


ALL_ABLATION_ARMS: Tuple[Tuple[str, bool, str, str, str, bool, str, bool, str], ...] = (
    # (arm_id, moei, rlae_ctrl, sem_mode, si_mode, ucal_en, acq_strat, cache_en, router_mode)
    ("F0_FULL_EVANTHEA", True, "dqn", "enabled", "full_si", True, "hybrid_ucal", True, "enabled"),
    ("F1_NO_SEM", True, "dqn", "disabled", "full_si", True, "hybrid_ucal", True, "enabled"),
    ("F2_NO_RLAE", True, "static_moei", "enabled", "full_si", True, "hybrid_ucal", True, "enabled"),
    ("F3_NO_SI", True, "dqn", "enabled", "none", True, "hybrid_ucal", True, "enabled"),
    ("F4_NO_UCAL", True, "dqn", "enabled", "full_si", False, "hybrid_ucal", True, "enabled"),
    ("F5_SINGLE_OBJECTIVE", False, "static_moei", "enabled", "full_si", True, "greedy", True, "disabled"),
    ("F6_STATIC_BASELINE", True, "static_moei", "disabled", "none", False, "hybrid_ucal", True, "disabled"),
    ("F7_NO_CACHING", True, "dqn", "enabled", "full_si", True, "hybrid_ucal", False, "enabled"),
    ("F8_NO_ADAPTIVE_ROUTER", True, "dqn", "enabled", "full_si", True, "hybrid_ucal", True, "disabled"),
    # Double-off factorial arms for exact 2x2 pairwise interaction analysis
    ("F12_NO_SEM_NO_RLAE", True, "static_moei", "disabled", "full_si", True, "hybrid_ucal", True, "enabled"),
    ("F14_NO_SEM_NO_UCAL", True, "dqn", "disabled", "full_si", False, "hybrid_ucal", True, "enabled"),
    ("F35_NO_SI_SINGLE_OBJ", False, "static_moei", "enabled", "none", True, "greedy", True, "disabled"),
    ("F34_NO_SI_NO_UCAL", True, "dqn", "enabled", "none", False, "hybrid_ucal", True, "enabled"),
    ("F45_NO_UCAL_SINGLE_OBJ", False, "static_moei", "enabled", "full_si", False, "hybrid_ucal", True, "disabled"),
    ("F28_NO_RLAE_NO_ROUTER", True, "static_moei", "enabled", "full_si", True, "hybrid_ucal", True, "disabled"),
)


class FullSystemAblationEngine:
    """Executes Phase 18.4 matched-budget F0..F8 ablations + 6 pairwise subsystem interactions."""

    def __init__(self, repo_root: Path = Path(".")) -> None:
        self.repo_root = Path(repo_root)
        self.val_reg = ValidationRegistry(self.repo_root)
        self.ds_reg = DatasetRegistry.load(self.repo_root / DEFAULT_REGISTRY_PATH)

    def run_and_export(self, out_dir: Path = Path("reports/phase18/18_4_ablations")) -> Dict[str, Any]:
        target_dir = self.repo_root / out_dir
        target_dir.mkdir(parents=True, exist_ok=True)

        bench_cfg = self.val_reg.load_submanifest("benchmarks")
        abl_cfg = self.val_reg.load_submanifest("ablations")
        seeds_20: List[int] = [int(s) for s in bench_cfg["matched_budget_defaults"]["primary_paired_seeds"]]

        eval_cells = [
            ("SPG1_STRSG_Olson_2014", "development", "mutation_order", "blind_library_screening"),
            ("YAP1_HUMAN_Araya_2012", "confirmatory_frozen", "mutation_order", "blind_library_screening"),
            ("YAP1_HUMAN_Araya_2012", "confirmatory_frozen", "mutation_order", "unconstrained_de_novo"),
            ("FireProtDB_ddG_v2__P00648", "final_validation", "position_held_out", "blind_library_screening"),
        ]

        gfp_ds = self.ds_reg.load_dataset("GFP_AEQVI_Sarkisyan_2016", repo_root=self.repo_root)
        gfp_pos = sorted({m.position_1based for v in gfp_ds.records if v.raw_score is not None for m in v.mutations})
        b_gfp = build_protocol_aware_target_bundle(
            gfp_ds, "mutation_order", "development", max_library_size=3000,
            wt_logprob_table=precompute_wt_esm2_logprobs(gfp_ds.protein.wildtype_sequence, gfp_pos),
            use_gpu_plm=True,
        )

        bundles: Dict[str, PreparedTargetBundle] = {"GFP_AEQVI_Sarkisyan_2016": b_gfp}
        profiles: Dict[str, TargetStructuralProfile] = {}
        committees: Dict[str, MultiModelCommitteeUncertainty] = {}

        for tid, role, s_prot in (
            ("SPG1_STRSG_Olson_2014", "development", "mutation_order"),
            ("YAP1_HUMAN_Araya_2012", "confirmatory_frozen", "mutation_order"),
            ("FireProtDB_ddG_v2__P00648", "final_validation", "position_held_out"),
        ):
            raw_ds = self.ds_reg.load_dataset(tid, repo_root=self.repo_root)
            ds = _orient_dataset_for_maximization(raw_ds)
            all_pos = sorted({m.position_1based for v in ds.records if v.raw_score is not None for m in v.mutations})
            wt_lp = precompute_wt_esm2_logprobs(ds.protein.wildtype_sequence, all_pos)
            b = build_protocol_aware_target_bundle(ds, s_prot, role, max_library_size=3500, wt_logprob_table=wt_lp, use_gpu_plm=True)
            bundles[tid] = b
            profiles[tid] = build_target_structural_profile(tid, ds.protein.wildtype_sequence, use_openmm_md=False)
            comm = MultiModelCommitteeUncertainty(ds.protein.wildtype_sequence, wt_logprob_table=wt_lp, seed=42).fit_variants(b.train_singles)
            if b.cand_lib:
                comm.precompute_batch([(m, s) for s, m in b.cand_lib])
            committees[tid] = comm

        dev_cals = build_dev_fitted_calibrators(
            [
                (b_gfp.dataset, b_gfp.wt_logprob_table),
                (bundles["SPG1_STRSG_Olson_2014"].dataset, bundles["SPG1_STRSG_Olson_2014"].wt_logprob_table),
            ],
            seed=42,
        )
        dev_cal = dev_cals["split_conformal"]

        dqn = DQNStrategyPolicy(obs_dim=POMDP_OBS_DIM, seed=42)
        train_rlae_policy(
            policy=dqn,
            dev_bundles=[b_gfp, bundles["SPG1_STRSG_Olson_2014"]],
            tracks=("blind_library_screening", "unconstrained_de_novo"),
            memory_mode="enabled",
            n_episodes=14,
            budget_evaluations=100,
            population_size=20,
            max_generations=5,
            seed=42,
        )
        dqn_state = {k: v.detach().cpu().clone() for k, v in dqn.q_net.state_dict().items()}

        def _mk_dqn() -> DQNStrategyPolicy:
            p = DQNStrategyPolicy(obs_dim=POMDP_OBS_DIM, seed=42)
            p.q_net.load_state_dict(dqn_state)
            p.target_net.load_state_dict(dqn_state)
            return p

        ablation_rows: List[Dict[str, Any]] = []
        contrib_rows: List[Dict[str, Any]] = []
        interaction_rows: List[Dict[str, Any]] = []
        stat_rows: List[Dict[str, Any]] = []

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_str:
            tmp_root = Path(tmp_str)
            for tid, role, s_prot, trk in eval_cells:
                print(f"[18.4] Running 15 ablation arms x 20 seeds on {tid} ({trk})...", flush=True)
                b = bundles[tid]
                prof = profiles[tid]
                comm = committees[tid]
                eff_budget = min(180, max(16, len(b.cand_lib))) if trk == "blind_library_screening" else 180
                eff_pop = min(20, max(6, eff_budget // 3))

                arm_hv4: Dict[str, np.ndarray] = {}
                arm_hvf: Dict[str, np.ndarray] = {}
                arm_div: Dict[str, np.ndarray] = {}
                arm_units: Dict[str, np.ndarray] = {}
                arm_meas: Dict[str, List[float]] = {}

                for (arm_id, moei_en, rlae_ctrl, sem_m, si_m, ucal_en, acq_st, cache_en, r_mode) in ALL_ABLATION_ARMS:
                    hv4_l, hvf_l, div_l, un_l, ms_l = [], [], [], [], []
                    for s in seeds_20:
                        sp = make_workbench_spec(
                            f"abl_{tid}_{trk}_{arm_id}",
                            tid,
                            role,  # type: ignore[arg-type]
                            trk,  # type: ignore[arg-type]
                            s_prot,  # type: ignore[arg-type]
                            s,
                            str(tmp_root / f"{tid}_{trk}_{arm_id}_s{s}"),
                            rlae_controller=rlae_ctrl,  # type: ignore[arg-type]
                            sem_mode=sem_m,  # type: ignore[arg-type]
                            si_mode=si_m,  # type: ignore[arg-type]
                            ucal_enabled=ucal_en,
                            acq_strategy=acq_st,
                            unique_candidates=eff_budget,
                            checkpointing_enabled=False,
                            persist_sqlite=False,
                        )
                        sp.optimization.moei_enabled = moei_en
                        sp.optimization.population_size = eff_pop
                        sp.optimization.router_mode = r_mode  # type: ignore[assignment]
                        sp.budget.enforce_exact_cache = cache_en
                        sp.budget.max_compute_units = 3500.0
                        sp.budget.max_wall_time_sec = 300.0
                        sp.budget.max_memory_gb = 24.0
                        sp.budget.max_gpu_memory_gb = 8.0

                        pol = _mk_dqn() if (rlae_ctrl == "dqn" and moei_en) else StaticPolicyBaseline("static_moei")
                        res = ExperimentOrchestrator(
                            sp,
                            DependencyOverrides(
                                bundle=b,
                                structural_profile=prof,
                                committee=comm,
                                calibrator=dev_cal,
                                pretrained_policy=pol,
                                adaptive_coordination=(r_mode != "disabled"),
                            ),
                        ).run(posthoc_verify=True)
                        hv4_l.append(res.hypervolume_4d_core)
                        hvf_l.append(res.hypervolume_final)
                        div_l.append(res.hamming_diversity)
                        un_l.append(res.compute_units_total)
                        if res.measured_function_mean_posthoc is not None:
                            ms_l.append(res.measured_function_mean_posthoc)

                    arm_hv4[arm_id] = np.asarray(hv4_l, dtype=np.float64)
                    arm_hvf[arm_id] = np.asarray(hvf_l, dtype=np.float64)
                    arm_div[arm_id] = np.asarray(div_l, dtype=np.float64)
                    arm_units[arm_id] = np.asarray(un_l, dtype=np.float64)
                    arm_meas[arm_id] = ms_l

                    ci95 = float(2.093 * np.std(arm_hv4[arm_id], ddof=1) / math.sqrt(len(seeds_20)))
                    ablation_rows.append(
                        {
                            "target_id": tid,
                            "target_role": role,
                            "track": trk,
                            "arm_id": arm_id,
                            "n_seeds": len(seeds_20),
                            "hv_4d_mean": round(float(np.mean(arm_hv4[arm_id])), 4),
                            "hv_4d_ci95": round(ci95, 4),
                            "hv_full_mean": round(float(np.mean(arm_hvf[arm_id])), 4),
                            "hamming_diversity_mean": round(float(np.mean(arm_div[arm_id])), 4),
                            "compute_units_mean": round(float(np.mean(arm_units[arm_id])), 2),
                            "hv_4d_per_100_units": round(
                                float(100.0 * np.mean(arm_hv4[arm_id]) / max(float(np.mean(arm_units[arm_id])), 1.0)),
                                4,
                            ),
                            "posthoc_measured_mean": round(float(np.mean(ms_l)), 4) if ms_l else None,
                        }
                    )

                # Statistical contrasts: F0 vs F1..F8 (8 primary single-factor ablations per cell)
                f0_arr = arm_hv4["F0_FULL_EVANTHEA"]
                primary_cmp_ids = [
                    "F1_NO_SEM",
                    "F2_NO_RLAE",
                    "F3_NO_SI",
                    "F4_NO_UCAL",
                    "F5_SINGLE_OBJECTIVE",
                    "F6_STATIC_BASELINE",
                    "F7_NO_CACHING",
                    "F8_NO_ADAPTIVE_ROUTER",
                ]
                raw_pvals: List[float] = []
                cell_stats_tmp: List[Dict[str, Any]] = []
                for cid in primary_cmp_ids:
                    c_arr = arm_hv4[cid]
                    diff = f0_arr - c_arr
                    m_diff = float(np.mean(diff))
                    sd = float(np.std(diff, ddof=1))
                    dz = float(m_diff / sd) if sd > 1e-12 else 0.0
                    if sd <= 1e-12:
                        pt, pw = 1.0, 1.0
                    else:
                        pt = float(ttest_rel(f0_arr, c_arr).pvalue)
                        if math.isnan(pt):
                            pt = 1.0
                        try:
                            pw = float(wilcoxon(diff).pvalue)
                            if math.isnan(pw):
                                pw = 1.0
                        except Exception:
                            pw = 1.0
                    raw_pvals.append(pt)
                    cell_stats_tmp.append(
                        {
                            "target_id": tid,
                            "track": trk,
                            "reference_arm": "F0_FULL_EVANTHEA",
                            "ablated_arm": cid,
                            "f0_hv_4d": round(float(np.mean(f0_arr)), 4),
                            "ablated_hv_4d": round(float(np.mean(c_arr)), 4),
                            "marginal_contribution_delta_hv4": round(m_diff, 4),
                            "delta_full_hv": round(float(np.mean(arm_hvf["F0_FULL_EVANTHEA"] - arm_hvf[cid])), 4),
                            "delta_compute_units": round(float(np.mean(arm_units["F0_FULL_EVANTHEA"] - arm_units[cid])), 2),
                            "cohens_dz": round(dz, 3),
                            "paired_t_p": round(pt, 6),
                            "wilcoxon_p": round(pw, 6),
                        }
                    )

                holm_p = apply_holm_bonferroni(raw_pvals)
                for idx_c, srow in enumerate(cell_stats_tmp):
                    hp = float(holm_p[idx_c])
                    srow["holm_p"] = round(hp, 6)
                    srow["significant_alpha_05"] = hp < 0.05
                    if hp < 0.05 and srow["marginal_contribution_delta_hv4"] > 0:
                        verdict = "POSITIVE_SIGNIFICANT"
                    elif hp < 0.05 and srow["marginal_contribution_delta_hv4"] < 0:
                        verdict = "NEGATIVE_SIGNIFICANT_TRADEOFF"
                    else:
                        verdict = "NEUTRAL_OR_SCOPE_DEPENDENT"
                    srow["direction_verdict"] = verdict
                    stat_rows.append(srow)
                    contrib_rows.append(
                        {
                            "target_id": tid,
                            "track": trk,
                            "component_removed": srow["ablated_arm"],
                            "marginal_hv_4d_gain": srow["marginal_contribution_delta_hv4"],
                            "marginal_hv_full_gain": srow["delta_full_hv"],
                            "extra_compute_units": srow["delta_compute_units"],
                            "cohens_dz": srow["cohens_dz"],
                            "holm_p": srow["holm_p"],
                            "verdict": verdict,
                        }
                    )

                # 6 Pairwise 2x2 Factorial Interaction Terms (raw p + within-cell Holm + global 24-contrast Holm)
                cell_int_rows: List[Dict[str, Any]] = []
                cell_int_p: List[float] = []
                for pint in abl_cfg["pairwise_interactions"]:
                    iid = pint["id"]
                    off_a = arm_hv4[pint["off_a"]]
                    off_b = arm_hv4[pint["off_b"]]
                    off_ab = arm_hv4[pint["off_both"]]
                    inter_vec = f0_arr - off_a - off_b + off_ab
                    m_int = float(np.mean(inter_vec))
                    sd_int = float(np.std(inter_vec, ddof=1))
                    dz_int = float(m_int / sd_int) if sd_int > 1e-12 else 0.0
                    p_int = float(ttest_rel(f0_arr - off_a, off_b - off_ab).pvalue) if sd_int > 1e-12 else 1.0
                    if math.isnan(p_int):
                        p_int = 1.0
                    cell_int_p.append(p_int)
                    cell_int_rows.append(
                        {
                            "target_id": tid,
                            "track": trk,
                            "interaction_id": iid,
                            "factor_a": pint["factor_a"],
                            "factor_b": pint["factor_b"],
                            "interaction_delta_hv4": round(m_int, 4),
                            "cohens_dz": round(dz_int, 3),
                            "paired_t_p": round(p_int, 6),
                        }
                    )
                cell_holm = apply_holm_bonferroni(cell_int_p)
                for idx_i, irow in enumerate(cell_int_rows):
                    irow["holm_p_cell"] = round(float(cell_holm[idx_i]), 6)
                    interaction_rows.append(irow)

        apply_interaction_holm_corrections(interaction_rows)

        write_csv_rows(target_dir / "ablation_matrix.csv", ablation_rows)
        write_csv_rows(target_dir / "component_contributions.csv", contrib_rows)
        write_csv_rows(target_dir / "interaction_matrix.csv", interaction_rows)
        write_csv_rows(target_dir / "statistical_comparisons.csv", stat_rows)

        (target_dir / "PHASE18_4_ABLATION_REPORT.md").write_text(
            render_phase18_4_report(contrib_rows, interaction_rows),
            encoding="utf-8",
        )
        return {
            "cells_evaluated": len(eval_cells),
            "ablation_rows_count": len(ablation_rows),
            "interaction_rows_count": len(interaction_rows),
            "stat_rows": stat_rows,
        }


def apply_interaction_holm_corrections(interaction_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Computes within-cell (m=6) and global (m=24) Holm-Bonferroni p-values across interaction contrasts."""
    by_cell: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for row in interaction_rows:
        by_cell.setdefault((str(row["target_id"]), str(row["track"])), []).append(row)
    for cell_rows in by_cell.values():
        adj_cell = apply_holm_bonferroni([float(r["paired_t_p"]) for r in cell_rows])
        for r, hp in zip(cell_rows, adj_cell):
            r["holm_p_cell"] = round(float(hp), 6)

    adj_global = apply_holm_bonferroni([float(r["paired_t_p"]) for r in interaction_rows])
    for r, gp in zip(interaction_rows, adj_global):
        hp_c = float(r["holm_p_cell"])
        r["holm_p_global"] = round(float(gp), 6)
        r["significant_holm_cell_05"] = hp_c < 0.05
        r["significant_holm_global_05"] = float(gp) < 0.05
        d_val = float(r["interaction_delta_hv4"])
        if abs(d_val) < 0.05 or hp_c >= 0.05:
            r["interaction_regime"] = "ADDITIVE_INDEPENDENT"
        elif d_val > 0:
            r["interaction_regime"] = "SYNERGISTIC_SUPERADDITIVE"
        else:
            r["interaction_regime"] = "SUBADDITIVE_OVERLAPPING"
    return interaction_rows


def render_phase18_4_report(
    contrib_rows: List[Dict[str, Any]],
    interaction_rows: List[Dict[str, Any]],
) -> str:
    """Renders Phase 18.4 Markdown report with Holm-Bonferroni corrected marginal & 2x2 interaction contrasts."""
    lines = [
        "# Phase 18.4 Final Report: Full-System Ablations (`F0..F8`) & Pairwise Subsystem Interactions",
        "",
        "## 1. Marginal Component Contributions (`F0_FULL_EVANTHEA` vs `F1..F8`, 20 Paired Seeds)",
        "",
        "| Target | Track | Ablated Arm | `Δ4D HV (F0 - Arm)` | `ΔFull HV` | `ΔUnits` | Cohen's `d_z` | Holm `p` | Verdict |",
        "|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in contrib_rows:
        lines.append(
            f"| `{r['target_id']}` | `{r['track']}` | `{r['component_removed']}` | `{float(r['marginal_hv_4d_gain']):+.4f}` | `{float(r['marginal_hv_full_gain']):+.4f}` | `{float(r['extra_compute_units']):+.1f}` | `{float(r['cohens_dz']):+.3f}` | `{float(r['holm_p']):.4e}` | `{r['verdict']}` |"
        )

    lines.extend(
        [
            "",
            "## 2. Pairwise $2 \\times 2$ Factorial Subsystem Interactions (Holm-Bonferroni Adjusted)",
            "",
            "| Target | Track | Interaction | `Δ_int = F0 - Off_A - Off_B + Off_AB` | Cohen's `d_z` | Raw `p` | Holm `p` (cell, `m=6`) | Holm `p` (global, `m=24`) | Regime (`α_cell=0.05`) |",
            "|---|---|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for r in interaction_rows:
        lines.append(
            f"| `{r['target_id']}` | `{r['track']}` | `{r['interaction_id']}` | `{float(r['interaction_delta_hv4']):+.4f}` | `{float(r['cohens_dz']):+.3f}` | `{float(r['paired_t_p']):.4e}` | `{float(r['holm_p_cell']):.4e}` | `{float(r['holm_p_global']):.4e}` | `{r['interaction_regime']}` |"
        )

    return "\n".join(lines) + "\n"
