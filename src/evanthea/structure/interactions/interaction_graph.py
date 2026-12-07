"""Phase 15.5 Local Interaction Network & Perturbation Engine (NetworkX)."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence
import networkx as nx
import numpy as np

from evanthea.data.schemas import Mutation
from evanthea.structure.residue_intelligence.residue_env import HYDROPHOBIC_RESIDUES
from evanthea.structure.registry.structure_registry import RegisteredStructureRecord
from evanthea.structure.schemas import (
    InteractionPerturbationReport,
    ResidueEnvironment,
    StructuralEvidenceClass,
    StructuralInteractionEdge,
)

HBOND_DONORS_ACCEPTORS = {"S", "T", "N", "Q", "Y", "K", "R", "H", "D", "E", "W"}
POS_CHARGED = {"K", "R", "H"}
NEG_CHARGED = {"D", "E"}
AROMATIC_RES = {"F", "Y", "W", "H"}


class StructuralInteractionGraph:
    """Chemically & geometrically qualified residue interaction graph (H-bond, salt bridge, hydrophobic, aromatic, disulfide)."""

    def __init__(
        self,
        graph: nx.Graph,
        edges: List[StructuralInteractionEdge],
        evidence_class: StructuralEvidenceClass,
        betweenness: Dict[int, float],
        clustering: Dict[int, float],
    ) -> None:
        self.graph = graph
        self.edges = edges
        self.evidence_class = evidence_class
        self.betweenness = betweenness
        self.clustering = clustering

    @classmethod
    def build(
        cls,
        record: RegisteredStructureRecord,
        residue_envs: Dict[int, ResidueEnvironment],
    ) -> "StructuralInteractionGraph":
        g = nx.Graph()
        edges: List[StructuralInteractionEdge] = []
        prov = record.provenance
        if record.bundle is None or record.mapping is None or prov.evidence_class == StructuralEvidenceClass.UNAVAILABLE:
            return cls(g, edges, StructuralEvidenceClass.UNAVAILABLE, {}, {})

        feat_ev = StructuralEvidenceClass.COMPUTED_FEATURE if prov.evidence_class in {
            StructuralEvidenceClass.EXPERIMENTAL_STRUCTURE,
            StructuralEvidenceClass.PREDICTED_STRUCTURE,
        } else StructuralEvidenceClass.INFERRED_FEATURE

        cid = record.mapping.chain_id
        bio_chain = record.bundle.bio_structure[0][cid]
        res_lookup = {int(r.id[1]): r for r in bio_chain if r.id[0] == " "}

        mapped = [e for e in record.mapping.entries if e.is_mapped and e.structure_res_id in res_lookup]
        for ent in mapped:
            env = residue_envs.get(ent.canonical_pos_1based)
            g.add_node(
                ent.canonical_pos_1based,
                aa=ent.canonical_aa,
                ss=env.secondary_structure if env else "C",
                rsa=env.relative_sasa if env else None,
            )

        # Extract side-chain & polar atom coordinate lists per mapped canonical residue
        side_atoms: Dict[int, np.ndarray] = {}
        polar_no: Dict[int, np.ndarray] = {}
        sg_atoms: Dict[int, Optional[np.ndarray]] = {}
        ca_pts: Dict[int, np.ndarray] = {}

        for ent in mapped:
            p1 = ent.canonical_pos_1based
            robj = res_lookup[int(ent.structure_res_id)]  # type: ignore[arg-type]
            sc, po = [], []
            sg_pt = None
            for atom in robj:
                aname = atom.get_name().strip()
                elem = atom.element.strip().upper() if atom.element else aname[0].upper()
                if elem == "H":
                    continue
                coord = np.asarray(atom.get_coord(), dtype=np.float64)
                if aname == "CA":
                    ca_pts[p1] = coord
                if aname not in {"N", "CA", "C", "O"}:
                    sc.append(coord)
                if elem in {"N", "O"} and aname not in {"N", "C", "O", "CA"}:
                    po.append(coord)
                if aname == "SG":
                    sg_pt = coord
            side_atoms[p1] = np.asarray(sc, dtype=np.float64) if sc else (np.asarray([ca_pts[p1]]) if p1 in ca_pts else np.empty((0, 3)))
            polar_no[p1] = np.asarray(po, dtype=np.float64) if po else np.empty((0, 3))
            sg_atoms[p1] = sg_pt

        positions = sorted(ca_pts.keys())
        n_pos = len(positions)
        if n_pos > 1:
            ca_mat = np.asarray([ca_pts[p] for p in positions], dtype=np.float64)
            ca_dist = np.linalg.norm(ca_mat[:, None, :] - ca_mat[None, :, :], axis=2)

            for i in range(n_pos):
                p1 = positions[i]
                aa1 = residue_envs[p1].residue_aa
                for j in range(i + 1, n_pos):
                    p2 = positions[j]
                    if abs(p2 - p1) < 2:
                        continue
                    d_ca = float(ca_dist[i, j])
                    if d_ca > 14.0:
                        continue
                    aa2 = residue_envs[p2].residue_aa

                    if d_ca <= 8.0:
                        g.add_edge(p1, p2, interaction_type="ca_contact", distance=d_ca)
                        edges.append(StructuralInteractionEdge(res1_pos_1based=p1, res2_pos_1based=p2, interaction_type="ca_contact", distance_angstrom=d_ca, evidence_class=feat_ev))

                    # Disulfide S-S <= 2.5A
                    if aa1 == "C" and aa2 == "C" and sg_atoms[p1] is not None and sg_atoms[p2] is not None:
                        d_ss = float(np.linalg.norm(sg_atoms[p1] - sg_atoms[p2]))  # type: ignore[operator]
                        if d_ss <= 2.55:
                            g.add_edge(p1, p2, interaction_type="disulfide", distance=d_ss)
                            edges.append(StructuralInteractionEdge(res1_pos_1based=p1, res2_pos_1based=p2, interaction_type="disulfide", distance_angstrom=d_ss, evidence_class=feat_ev))

                    # Salt bridge: oppositely charged polar side-chain atoms <= 4.0A
                    if ((aa1 in POS_CHARGED and aa2 in NEG_CHARGED) or (aa1 in NEG_CHARGED and aa2 in POS_CHARGED)) and polar_no[p1].size and polar_no[p2].size:
                        d_sb = float(np.min(np.linalg.norm(polar_no[p1][:, None, :] - polar_no[p2][None, :, :], axis=2)))
                        if d_sb <= 4.0:
                            g.add_edge(p1, p2, interaction_type="salt_bridge", distance=d_sb)
                            edges.append(StructuralInteractionEdge(res1_pos_1based=p1, res2_pos_1based=p2, interaction_type="salt_bridge", distance_angstrom=d_sb, evidence_class=feat_ev))

                    # Polar H-bond candidate <= 3.5A (N/O side-chain atoms)
                    if polar_no[p1].size and polar_no[p2].size:
                        d_hb = float(np.min(np.linalg.norm(polar_no[p1][:, None, :] - polar_no[p2][None, :, :], axis=2)))
                        if d_hb <= 3.5:
                            g.add_edge(p1, p2, interaction_type="hbond", distance=d_hb)
                            edges.append(StructuralInteractionEdge(res1_pos_1based=p1, res2_pos_1based=p2, interaction_type="hbond", distance_angstrom=d_hb, evidence_class=feat_ev))

                    # Hydrophobic contact <= 4.8A
                    if aa1 in HYDROPHOBIC_RESIDUES and aa2 in HYDROPHOBIC_RESIDUES and side_atoms[p1].size and side_atoms[p2].size:
                        d_hy = float(np.min(np.linalg.norm(side_atoms[p1][:, None, :] - side_atoms[p2][None, :, :], axis=2)))
                        if d_hy <= 4.8:
                            g.add_edge(p1, p2, interaction_type="hydrophobic", distance=d_hy)
                            edges.append(StructuralInteractionEdge(res1_pos_1based=p1, res2_pos_1based=p2, interaction_type="hydrophobic", distance_angstrom=d_hy, evidence_class=feat_ev))

                    # Aromatic pi-stacking centroid <= 5.5A
                    if aa1 in AROMATIC_RES and aa2 in AROMATIC_RES and side_atoms[p1].size and side_atoms[p2].size:
                        c1 = np.mean(side_atoms[p1], axis=0)
                        c2 = np.mean(side_atoms[p2], axis=0)
                        d_ar = float(np.linalg.norm(c1 - c2))
                        if d_ar <= 5.5:
                            g.add_edge(p1, p2, interaction_type="aromatic", distance=d_ar)
                            edges.append(StructuralInteractionEdge(res1_pos_1based=p1, res2_pos_1based=p2, interaction_type="aromatic", distance_angstrom=d_ar, evidence_class=feat_ev))

        bet = nx.betweenness_centrality(g, normalized=True) if g.number_of_nodes() > 2 else {n: 0.0 for n in g.nodes()}
        clu = nx.clustering(g) if g.number_of_nodes() > 2 else {n: 0.0 for n in g.nodes()}
        return cls(g, edges, feat_ev, bet, clu)

    def summary(self) -> Dict[str, int]:
        counts: Dict[str, int] = {"total_edges": len(self.edges), "total_nodes": self.graph.number_of_nodes()}
        for e in self.edges:
            counts[e.interaction_type] = counts.get(e.interaction_type, 0) + 1
        return counts


class InteractionPerturbationEngine:
    """Evaluates how mutations perturb local H-bonds, salt bridges, disulfides, and graph centrality."""

    def __init__(self, graph: StructuralInteractionGraph, residue_envs: Dict[int, ResidueEnvironment]) -> None:
        self.sgraph = graph
        self.residue_envs = residue_envs
        # Pre-index typed interaction edge counts per canonical position
        self._typed_nbrs: Dict[int, Dict[str, List[int]]] = {}
        for e in graph.edges:
            self._typed_nbrs.setdefault(e.res1_pos_1based, {}).setdefault(e.interaction_type, []).append(e.res2_pos_1based)
            self._typed_nbrs.setdefault(e.res2_pos_1based, {}).setdefault(e.interaction_type, []).append(e.res1_pos_1based)

    def evaluate_mutations(self, mutations: Sequence[Mutation]) -> InteractionPerturbationReport:
        if self.sgraph.evidence_class == StructuralEvidenceClass.UNAVAILABLE or not mutations:
            return InteractionPerturbationReport(
                mutations=[m.to_string() for m in mutations],
                evidence_class=self.sgraph.evidence_class if not mutations else StructuralEvidenceClass.UNAVAILABLE,
                network_preservation_score=1.0 if not mutations else 0.0,
                uncertainty=1.0 if mutations else 0.0,
            )

        degs, clus, bets = [], [], []
        lost_c = 0.0
        lost_hb = 0.0
        lost_sb = 0.0
        mapped_cnt = 0

        for m in mutations:
            p = m.position_1based
            if p not in self.sgraph.graph:
                continue
            mapped_cnt += 1
            degs.append(float(self.sgraph.graph.degree(p)))
            clus.append(float(self.sgraph.clustering.get(p, 0.0)))
            bets.append(float(self.sgraph.betweenness.get(p, 0.0)))

            nbr_types = self._typed_nbrs.get(p, {})
            n_hb = len(nbr_types.get("hbond", []))
            n_sb = len(nbr_types.get("salt_bridge", []))
            n_hy = len(nbr_types.get("hydrophobic", []))
            n_ss = len(nbr_types.get("disulfide", []))

            if n_ss > 0 and m.mut_residue != "C":
                lost_c += 3.0 * n_ss
            if n_hb > 0 and m.mut_residue not in HBOND_DONORS_ACCEPTORS:
                lost_hb += float(n_hb)
                lost_c += 0.8 * n_hb
            if n_sb > 0:
                same_sign = (m.ref_residue in POS_CHARGED and m.mut_residue in POS_CHARGED) or (
                    m.ref_residue in NEG_CHARGED and m.mut_residue in NEG_CHARGED
                )
                if not same_sign:
                    lost_sb += float(n_sb)
                    lost_c += 1.2 * n_sb
            if n_hy > 0 and m.mut_residue not in HYDROPHOBIC_RESIDUES:
                lost_c += 0.5 * n_hy

        if mapped_cnt == 0:
            return InteractionPerturbationReport(
                mutations=[m.to_string() for m in mutations],
                evidence_class=StructuralEvidenceClass.UNAVAILABLE,
                network_preservation_score=0.0,
                uncertainty=1.0,
            )

        mean_bet = float(np.mean(bets))
        pen = 0.15 * lost_c + 2.5 * mean_bet * (lost_c > 0)
        pres = float(np.clip(np.exp(-pen), 0.0, 1.0))
        unc = float(np.clip(1.0 - mapped_cnt / len(mutations) + 0.15, 0.10, 1.0))
        return InteractionPerturbationReport(
            mutations=[m.to_string() for m in mutations],
            evidence_class=self.sgraph.evidence_class,
            site_mean_degree=float(np.mean(degs)),
            site_mean_clustering=float(np.mean(clus)),
            site_mean_betweenness=mean_bet,
            estimated_contacts_lost=float(lost_c),
            estimated_hbonds_perturbed=float(lost_hb),
            estimated_salt_bridges_perturbed=float(lost_sb),
            network_preservation_score=pres,
            uncertainty=unc,
        )
