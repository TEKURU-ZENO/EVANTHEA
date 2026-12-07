"""Phase 15.1 Auditable Sequence-to-Structure Alignment Mapper (Zero Silent Remapping)."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
from Bio.Align import PairwiseAligner

from evanthea.structure.ingestion.parsers import ParsedResidueInfo, ParsedStructureBundle
from evanthea.structure.schemas import ResidueMappingEntry, StructureSequenceMapping


class StructureSequenceMapper:
    """Aligns canonical 1-based target sequence against explicit structure chains cleanly."""

    @staticmethod
    def _align(canonical_seq: str, chain_seq: str) -> List[Tuple[int, int]]:
        """Returns aligned (canonical_0idx, chain_0idx) index pairs via Bio.Align global alignment."""
        if canonical_seq == chain_seq:
            return [(i, i) for i in range(len(canonical_seq))]
        aligner = PairwiseAligner()
        aligner.mode = "global"
        aligner.match_score = 3.0
        aligner.mismatch_score = -2.0
        aligner.open_gap_score = -6.0
        aligner.extend_gap_score = -0.5
        aligner.end_insertion_score = 0.0
        aligner.end_deletion_score = 0.0
        aln = next(iter(aligner.align(canonical_seq, chain_seq)))
        c_blocks, s_blocks = aln.aligned
        pairs: List[Tuple[int, int]] = []
        for (cs, ce), (ss, se) in zip(c_blocks, s_blocks):
            for k in range(min(ce - cs, se - ss)):
                pairs.append((int(cs + k), int(ss + k)))
        return pairs

    def select_best_chain(self, bundle: ParsedStructureBundle, canonical_seq: str) -> str:
        """Selects the chain maximizing sequence identity & coverage (deterministic tie-break by chain ID)."""
        best_chain = bundle.chain_ids[0] if bundle.chain_ids else "A"
        best_score = -1.0
        for cid in bundle.chain_ids:
            c_res = bundle.residues_by_chain.get(cid, [])
            if not c_res:
                continue
            c_seq = "".join(r.aa1 for r in c_res)
            pairs = self._align(canonical_seq, c_seq)
            matches = sum(1 for ci, si in pairs if canonical_seq[ci] == c_seq[si])
            score = matches / max(len(canonical_seq), 1)
            if score > best_score:
                best_score = score
                best_chain = cid
        return best_chain

    def map_sequence(
        self,
        bundle: ParsedStructureBundle,
        canonical_seq: str,
        chain_id: Optional[str] = None,
    ) -> StructureSequenceMapping:
        """Builds an explicit per-residue mapping preserving missing regions and mismatches."""
        cid = chain_id if (chain_id and chain_id in bundle.residues_by_chain) else self.select_best_chain(bundle, canonical_seq)
        chain_res: List[ParsedResidueInfo] = bundle.residues_by_chain.get(cid, [])
        chain_seq = "".join(r.aa1 for r in chain_res)
        pairs = self._align(canonical_seq, chain_seq) if chain_res else []
        canon_to_chain_idx: Dict[int, int] = dict(pairs)

        entries: List[ResidueMappingEntry] = []
        canon_to_struct: Dict[int, int] = {}
        exact_id = 0
        mapped_cnt = 0
        unmapped_spans: List[Tuple[int, int]] = []
        cur_start: Optional[int] = None

        for idx0, c_aa in enumerate(canonical_seq):
            pos1 = idx0 + 1
            if idx0 in canon_to_chain_idx:
                rinfo = chain_res[canon_to_chain_idx[idx0]]
                mapped_cnt += 1
                if c_aa == rinfo.aa1:
                    exact_id += 1
                canon_to_struct[pos1] = rinfo.res_seq
                if cur_start is not None:
                    unmapped_spans.append((cur_start, pos1 - 1))
                    cur_start = None
                entries.append(
                    ResidueMappingEntry(
                        canonical_pos_1based=pos1,
                        canonical_aa=c_aa,
                        structure_res_id=rinfo.res_seq,
                        structure_icode=rinfo.icode,
                        structure_aa=rinfo.aa1,
                        chain_id=cid,
                        is_mapped=True,
                        has_missing_backbone=(not rinfo.has_full_backbone),
                        is_nonstandard_converted=rinfo.is_nonstandard,
                        bfactor_or_plddt=rinfo.bfactor_mean,
                    )
                )
            else:
                if cur_start is None:
                    cur_start = pos1
                entries.append(
                    ResidueMappingEntry(
                        canonical_pos_1based=pos1,
                        canonical_aa=c_aa,
                        chain_id=cid,
                        is_mapped=False,
                    )
                )
        if cur_start is not None:
            unmapped_spans.append((cur_start, len(canonical_seq)))

        return StructureSequenceMapping(
            structure_id=bundle.structure_id,
            chain_id=cid,
            canonical_length=len(canonical_seq),
            mapped_count=mapped_cnt,
            exact_identity_count=exact_id,
            sequence_identity=float(exact_id / max(mapped_cnt, 1)),
            coverage_fraction=float(mapped_cnt / max(len(canonical_seq), 1)),
            canonical_to_struct_resnum=canon_to_struct,
            entries=entries,
            unmapped_regions=unmapped_spans,
        )
