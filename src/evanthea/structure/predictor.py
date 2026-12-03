"""Structure prediction backends (ESMFold, Experimental PDB Template Threader, Mock, Reference PDB loader)."""

from abc import ABC, abstractmethod
import io
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np

from Bio.PDB import PDBParser, Structure

from evanthea.constants import STANDARD_AMINO_ACIDS
from evanthea.predictors.features import KYTE_DOOLITTLE_HYDROPATHY, RESIDUE_VDW_VOLUME
from evanthea.protein.sequence import compute_sequence_hash, validate_amino_acid_string
from evanthea.structure.schema import EvidenceType, StructurePredictionResult

# Standard 1-letter to 3-letter amino acid code mapping
AA1_TO_AA3: Dict[str, str] = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS",
    "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE",
    "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO",
    "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
}
AA3_TO_AA1: Dict[str, str] = {v: k for k, v in AA1_TO_AA3.items()}


class StructurePredictor(ABC):
    """Abstract base class for 3D protein tertiary structure predictors."""

    @abstractmethod
    def predict_structure(
        self,
        sequence: str,
        variant_id: str = "VAR",
    ) -> StructurePredictionResult:
        """Predicts 3D atomic coordinates and per-residue confidence for an amino acid sequence."""
        raise NotImplementedError


class MockStructurePredictor(StructurePredictor):
    """Deterministic, zero-dependency structure predictor generating synthetic 3D PDB backbones.

    Explicitly tagged with `evidence_type=EvidenceType.SIMULATED` and `is_mock=True` so that
    production scientific validation pipelines can distinguish and reject synthetic structures.
    """

    def __init__(
        self,
        base_plddt: float = 88.0,
        plddt_noise: float = 3.0,
        seed: Optional[int] = 42,
    ) -> None:
        self.base_plddt = base_plddt
        self.plddt_noise = plddt_noise
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def predict_structure(
        self,
        sequence: str,
        variant_id: str = "MOCK_VAR",
    ) -> StructurePredictionResult:
        cleaned = validate_amino_acid_string(sequence)
        seq_hash = compute_sequence_hash(cleaned)
        n_res = len(cleaned)

        aa_bias = {
            "G": -0.20, "A": -0.10, "S": -0.05, "C": -0.05, "P": -0.15,
            "T": 0.00, "V": 0.05, "I": 0.10, "L": 0.10, "D": 0.00,
            "N": 0.02, "E": 0.05, "Q": 0.07, "K": 0.12, "M": 0.12,
            "H": 0.14, "F": 0.20, "Y": 0.22, "W": 0.30, "R": 0.25,
        }

        is_unfolded = variant_id.startswith("CTRL_Unfolded") or variant_id.startswith("CTRL_Destabilized")

        ca_coords = np.zeros((n_res, 3), dtype=np.float32)
        radius = 2.3
        pitch_per_res = 1.5
        rad_per_res = np.radians(100.0)

        if is_unfolded:
            for i in range(n_res):
                theta = i * rad_per_res * 0.3
                x = radius * np.cos(theta) + ((i * 17) % 7 - 3) * 1.8
                y = radius * np.sin(theta) + ((i * 13) % 5 - 2) * 1.8
                z = i * 2.8
                ca_coords[i] = [x, y, z]

            plddt_scores = [float(np.clip(45.0 + ((i * 17) % 15 - 7), 25.0, 58.0)) for i in range(n_res)]
            mean_plddt = float(np.mean(plddt_scores))
        else:
            for i, aa in enumerate(cleaned):
                theta = i * rad_per_res
                r_eff = radius + aa_bias.get(aa, 0.0)
                dz = ((ord(aa) * 7 + i * 13) % 9 - 4) * 0.04
                z = i * pitch_per_res + dz
                x = r_eff * np.cos(theta)
                y = r_eff * np.sin(theta)
                ca_coords[i] = [x, y, z]

            plddt_scores = []
            for i in range(n_res):
                term_dist = min(i, n_res - 1 - i)
                term_penalty = max(0.0, (3.0 - term_dist) * 4.0)
                char_hash = (ord(cleaned[i]) * 17 + i * 31) % 10
                local_var = (char_hash - 5) * 0.4
                score = float(np.clip(self.base_plddt - term_penalty + local_var, 20.0, 98.0))
                plddt_scores.append(score)

            mean_plddt = float(np.mean(plddt_scores))

        pdb_lines = [
            "REMARK 000 EVANTHEA SYNTHETIC PREDICTED STRUCTURE",
            f"REMARK 000 VARIANT_ID: {variant_id}",
            f"REMARK 000 SEQUENCE_HASH: {seq_hash}",
            f"REMARK 000 MEAN_PLDDT: {mean_plddt:.2f}",
        ]

        atom_num = 1
        for i, aa in enumerate(cleaned):
            res_num = i + 1
            res_name = AA1_TO_AA3.get(aa, "GLY")
            ca = ca_coords[i]
            plddt = plddt_scores[i]

            theta = i * rad_per_res
            r_hat = np.array([np.cos(theta), np.sin(theta), 0.0], dtype=np.float32)
            t_hat = np.array([-np.sin(theta), np.cos(theta), 0.0], dtype=np.float32)
            z_hat = np.array([0.0, 0.0, 1.0], dtype=np.float32)

            n_pos = ca - 1.2 * t_hat - 0.5 * z_hat
            pdb_lines.append(
                f"ATOM  {atom_num:5d}  N   {res_name:3s} A{res_num:4d}    "
                f"{n_pos[0]:8.3f}{n_pos[1]:8.3f}{n_pos[2]:8.3f}  1.00{plddt:6.2f}           N"
            )
            atom_num += 1

            pdb_lines.append(
                f"ATOM  {atom_num:5d}  CA  {res_name:3s} A{res_num:4d}    "
                f"{ca[0]:8.3f}{ca[1]:8.3f}{ca[2]:8.3f}  1.00{plddt:6.2f}           C"
            )
            atom_num += 1

            c_pos = ca + 1.2 * t_hat + 0.5 * z_hat
            pdb_lines.append(
                f"ATOM  {atom_num:5d}  C   {res_name:3s} A{res_num:4d}    "
                f"{c_pos[0]:8.3f}{c_pos[1]:8.3f}{c_pos[2]:8.3f}  1.00{plddt:6.2f}           C"
            )
            atom_num += 1

            o_pos = c_pos + 0.8 * r_hat + 0.8 * z_hat
            pdb_lines.append(
                f"ATOM  {atom_num:5d}  O   {res_name:3s} A{res_num:4d}    "
                f"{o_pos[0]:8.3f}{o_pos[1]:8.3f}{o_pos[2]:8.3f}  1.00{plddt:6.2f}           O"
            )
            atom_num += 1

            if aa != "G":
                cb_pos = ca + 1.5 * r_hat
                pdb_lines.append(
                    f"ATOM  {atom_num:5d}  CB  {res_name:3s} A{res_num:4d}    "
                    f"{cb_pos[0]:8.3f}{cb_pos[1]:8.3f}{cb_pos[2]:8.3f}  1.00{plddt:6.2f}           C"
                )
                atom_num += 1

        pdb_lines.append("TER")
        pdb_lines.append("END")
        pdb_text = "\n".join(pdb_lines) + "\n"

        return StructurePredictionResult(
            sequence_hash=seq_hash,
            variant_id=variant_id,
            sequence=cleaned,
            pdb_text=pdb_text,
            plddt_scores=plddt_scores,
            mean_plddt=mean_plddt,
            ptm_score=float(min(0.99, mean_plddt / 100.0)),
            evidence_type=EvidenceType.SIMULATED,
            is_mock=True,
            metadata={
                "predictor": "MockStructurePredictor",
                "n_atoms": atom_num - 1,
                "n_residues": n_res,
            },
        )


class ESMFoldPredictor(StructurePredictor):
    """ESMFold structure prediction backend using local HuggingFace weights or remote ESM Atlas API.

    When `allow_mock_fallback=False` (production mode), raises an explicit RuntimeError if neither
    local weights nor the remote API is reachable, preventing silent fallback to mock structures.
    """

    def __init__(
        self,
        model_name: str = "facebook/esmfold_v1",
        device: str = "cpu",
        use_api_fallback: bool = True,
        allow_mock_fallback: bool = True,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.use_api_fallback = use_api_fallback
        self.allow_mock_fallback = allow_mock_fallback
        self._local_model = None
        self._tokenizer = None
        self._fallback_predictor = MockStructurePredictor()

        try:
            from transformers import AutoModelForProteinFolding, AutoTokenizer
            self._tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
            self._local_model = AutoModelForProteinFolding.from_pretrained(model_name, local_files_only=True)
            self._local_model.to(device)
            self._local_model.eval()
        except Exception:
            self._local_model = None
            self._tokenizer = None

    @property
    def is_local_available(self) -> bool:
        """Returns True if local ESMFold weights are loaded in memory."""
        return self._local_model is not None

    def predict_structure(
        self,
        sequence: str,
        variant_id: str = "ESMFOLD_VAR",
    ) -> StructurePredictionResult:
        cleaned = validate_amino_acid_string(sequence)

        # 1. Try local model
        if self._local_model is not None:
            try:
                import torch
                with torch.no_grad():
                    inputs = self._tokenizer([cleaned], return_tensors="pt", add_special_tokens=False)
                    inputs = {k: v.to(self.device) for k, v in inputs.items()}
                    outputs = self._local_model(**inputs)
                    pdb_list = self._local_model.output_to_pdb(outputs)
                    pdb_text = pdb_list[0]

                    plddt_scores = outputs["plddt"][0].cpu().numpy().tolist()
                    mean_plddt = float(np.mean(plddt_scores))

                    return StructurePredictionResult(
                        sequence_hash=compute_sequence_hash(cleaned),
                        variant_id=variant_id,
                        sequence=cleaned,
                        pdb_text=pdb_text,
                        plddt_scores=plddt_scores,
                        mean_plddt=mean_plddt,
                        ptm_score=float(outputs.get("ptm", [0.85])[0].item()) if "ptm" in outputs else None,
                        evidence_type=EvidenceType.PREDICTED,
                        is_mock=False,
                        metadata={"predictor": "ESMFold_Local"},
                    )
            except Exception:
                pass

        # 2. Try remote API if configured
        if self.use_api_fallback:
            try:
                import requests
                url = "https://api.esmatlas.com/v1/prediction/"
                resp = requests.post(url, data=cleaned, timeout=10)
                if resp.status_code == 200:
                    pdb_text = resp.text
                    parser = PDBParser(QUIET=True)
                    struct = parser.get_structure("pred", io.StringIO(pdb_text))
                    b_factors = [atom.get_bfactor() for atom in struct.get_atoms() if atom.get_name() == "CA"]
                    mean_plddt = float(np.mean(b_factors)) if b_factors else 85.0

                    return StructurePredictionResult(
                        sequence_hash=compute_sequence_hash(cleaned),
                        variant_id=variant_id,
                        sequence=cleaned,
                        pdb_text=pdb_text,
                        plddt_scores=b_factors,
                        mean_plddt=mean_plddt,
                        evidence_type=EvidenceType.PREDICTED,
                        is_mock=False,
                        metadata={"predictor": "ESMFold_API"},
                    )
            except Exception:
                pass

        # 3. Fail explicitly in production mode when real backends are unavailable
        if not self.allow_mock_fallback:
            raise RuntimeError(
                f"Production structure prediction failed for '{variant_id}': neither local ESMFold weights "
                f"('{self.model_name}') nor remote ESM Atlas API is available, and mock fallback is disabled."
            )

        res = self._fallback_predictor.predict_structure(cleaned, variant_id=variant_id)
        res.metadata["fallback_from"] = "ESMFoldPredictor"
        return res


class ReferencePDBLoader:
    """Parses and manages experimental crystal / cryo-EM reference PDB structures."""

    def __init__(self, parser_quiet: bool = True) -> None:
        self.parser = PDBParser(QUIET=parser_quiet)

    def load_from_text(self, pdb_text: str, structure_id: str = "REF") -> Structure.Structure:
        """Parses a PDB structure from a string."""
        return self.parser.get_structure(structure_id, io.StringIO(pdb_text))

    def load_from_file(self, pdb_file: Union[Path, str], structure_id: str = "REF") -> Structure.Structure:
        """Parses a PDB structure from a disk file."""
        return self.parser.get_structure(structure_id, str(pdb_file))

    def extract_ca_coordinates(self, structure: Structure.Structure) -> Tuple[np.ndarray, str]:
        """Extracts C-alpha coordinates and corresponding 1-letter amino acid sequence."""
        coords: List[List[float]] = []
        seq_chars: List[str] = []

        for model in structure:
            for chain in model:
                for residue in chain:
                    if residue.has_id("CA") and residue.id[0] == " ":
                        ca_atom = residue["CA"]
                        coords.append(list(ca_atom.get_coord()))
                        res_name = residue.get_resname().strip()
                        one_letter = AA3_TO_AA1.get(res_name.upper(), "X")
                        seq_chars.append(one_letter)
                if coords:
                    break  # Primary protein chain
            break

        if not coords:
            raise ValueError("Structure contains no valid C-alpha atoms.")

        return np.asarray(coords, dtype=np.float32), "".join(seq_chars)


class ExperimentalTemplateStructurePredictor(StructurePredictor):
    """Template-based 3D geometric screening backend grounded in experimental RCSB PDB coordinates.

    Threads candidate mutations onto experimental wild-type crystal coordinates (e.g., 1BTL, 1EMA, 1PGA)
    via global sequence alignment, modeling steric side-chain volume perturbations, proline helix-breaker
    distortions, and local B-factor confidence shifts with `evidence_type=EvidenceType.INFERRED` and
    `is_mock=False`. Note: This is a template-based geometric screening layer, not a de novo mutant fold
    predictor or an experimentally solved mutant structure.
    """

    def __init__(
        self,
        pdb_path_or_text: Union[Path, str],
        wildtype_sequence: Optional[str] = None,
        pdb_id: str = "EXP_PDB",
    ) -> None:
        self.pdb_id = pdb_id
        self.loader = ReferencePDBLoader()
        if isinstance(pdb_path_or_text, Path) or (
            isinstance(pdb_path_or_text, str) and "\n" not in pdb_path_or_text and Path(pdb_path_or_text).exists()
        ):
            with open(pdb_path_or_text, "r", encoding="utf-8") as f:
                self.raw_pdb_text = f.read()
        else:
            self.raw_pdb_text = str(pdb_path_or_text)

        struct = self.loader.load_from_text(self.raw_pdb_text, structure_id=pdb_id)
        self.template_residues: List[Dict[str, Any]] = []
        for model in struct:
            for chain in model:
                for residue in chain:
                    if residue.has_id("CA") and residue.id[0] == " ":
                        res_name = residue.get_resname().strip().upper()
                        aa1 = AA3_TO_AA1.get(res_name, "A")
                        atoms: Dict[str, np.ndarray] = {}
                        bfactors: List[float] = []
                        for atom_name in ["N", "CA", "C", "O", "CB"]:
                            if residue.has_id(atom_name):
                                atoms[atom_name] = np.array(residue[atom_name].get_coord(), dtype=np.float32)
                                bfactors.append(float(residue[atom_name].get_bfactor()))
                        self.template_residues.append({
                            "aa": aa1,
                            "atoms": atoms,
                            "bfactor": float(np.mean(bfactors)) if bfactors else 20.0,
                        })
                if self.template_residues:
                    break
            break

        if not self.template_residues:
            raise ValueError(f"No valid protein chain found in experimental PDB {pdb_id}.")

        self.template_seq = "".join(r["aa"] for r in self.template_residues)
        self.wildtype_sequence = wildtype_sequence or self.template_seq
        # Align wildtype_sequence onto crystal template using exact pairwise global alignment
        self.wt_to_template_idx: Dict[int, int] = self._align_wt_to_template(
            self.wildtype_sequence, self.template_seq
        )
        self.template_offset = min(self.wt_to_template_idx.keys()) if self.wt_to_template_idx else 0
        self.canonical_reference_pdb = self._build_canonical_pdb(self.wildtype_sequence, variant_id=f"{pdb_id}_WT")[0]

    @staticmethod
    def _align_wt_to_template(wt_seq: str, tmpl_seq: str) -> Dict[int, int]:
        """Builds a 0-indexed mapping from wildtype_sequence indices to template residue indices."""
        if wt_seq == tmpl_seq:
            return {i: i for i in range(len(wt_seq))}
        try:
            from Bio.Align import PairwiseAligner

            aligner = PairwiseAligner()
            aligner.mode = "global"
            aligner.match_score = 3.0
            aligner.mismatch_score = -1.0
            aligner.open_gap_score = -5.0
            aligner.extend_gap_score = -0.5
            # Allow free terminal overhangs on the longer wildtype sequence
            aligner.end_insertion_score = 0.0
            aligner.end_deletion_score = 0.0
            alignment = next(iter(aligner.align(wt_seq, tmpl_seq)))
            wt_blocks, tmpl_blocks = alignment.aligned
            mapping: Dict[int, int] = {}
            for (ws, we), (ts, te) in zip(wt_blocks, tmpl_blocks):
                for offset in range(min(we - ws, te - ts)):
                    mapping[int(ws + offset)] = int(ts + offset)
            return mapping
        except Exception:
            offset = wt_seq.find(tmpl_seq[: min(12, len(tmpl_seq))])
            offset = max(0, offset)
            return {offset + i: i for i in range(len(tmpl_seq)) if offset + i < len(wt_seq)}

    def _build_canonical_pdb(
        self,
        target_seq: str,
        variant_id: str,
    ) -> Tuple[str, List[float]]:
        """Constructs an aligned backbone + C-beta PDB from the experimental crystal coordinates."""
        n_tmpl = len(self.template_residues)
        ca_all = np.array([r["atoms"]["CA"] for r in self.template_residues], dtype=np.float32)
        centroid = ca_all.mean(axis=0)
        median_radius = float(np.median(np.linalg.norm(ca_all - centroid, axis=1)))

        # Map mutations relative to wildtype_sequence onto aligned template residue indices
        wt_seq = self.wildtype_sequence
        mut_map: Dict[int, Tuple[str, str]] = {}
        if len(target_seq) == len(wt_seq):
            for seq_idx in range(len(wt_seq)):
                if target_seq[seq_idx] != wt_seq[seq_idx] and seq_idx in self.wt_to_template_idx:
                    t_idx = self.wt_to_template_idx[seq_idx]
                    mut_map[t_idx] = (wt_seq[seq_idx], target_seq[seq_idx])
        else:
            for t_idx in range(min(n_tmpl, len(target_seq))):
                if target_seq[t_idx] != self.template_seq[t_idx]:
                    mut_map[t_idx] = (self.template_seq[t_idx], target_seq[t_idx])

        pdb_lines = [
            f"REMARK 000 EVANTHEA EXPERIMENTAL PDB TEMPLATE STRUCTURE ({self.pdb_id})",
            f"REMARK 000 VARIANT_ID: {variant_id}",
            f"REMARK 000 EVIDENCE_TYPE: {EvidenceType.INFERRED.value}",
        ]
        plddt_scores: List[float] = []
        atom_num = 1

        for i in range(n_tmpl):
            t_res = self.template_residues[i]
            orig_aa = t_res["aa"]
            is_mutated = i in mut_map
            ref_aa, mut_aa = mut_map[i] if is_mutated else (orig_aa, orig_aa)
            res_name = AA1_TO_AA3.get(mut_aa, "ALA")
            res_num = i + 1

            ca = t_res["atoms"]["CA"].copy()
            radial = ca - centroid
            r_norm = float(np.linalg.norm(radial))
            r_hat = radial / max(r_norm, 1e-6)

            # Convert crystal B-factor (typically 10-50 A^2) into structural confidence score [65, 98]
            base_conf = float(np.clip(96.0 - 0.35 * max(0.0, t_res["bfactor"] - 15.0), 65.0, 98.0))

            if is_mutated:
                vol_delta = RESIDUE_VDW_VOLUME.get(mut_aa, 130.0) - RESIDUE_VDW_VOLUME.get(ref_aa, 130.0)
                hydro_delta = abs(
                    KYTE_DOOLITTLE_HYDROPATHY.get(mut_aa, 0.0) - KYTE_DOOLITTLE_HYDROPATHY.get(ref_aa, 0.0)
                )
                proline_strain = 0.18 if (mut_aa == "P" or ref_aa == "P") else 0.0
                is_buried = r_norm < median_radius
                steric_shift = (vol_delta / 320.0) * (1.10 if is_buried else 0.45) + proline_strain
                ca = ca + r_hat * steric_shift
                conf_penalty = min(18.0, abs(vol_delta) * 0.04 + hydro_delta * 0.6 + proline_strain * 12.0)
                base_conf = float(np.clip(base_conf - conf_penalty, 40.0, 98.0))

            plddt_scores.append(base_conf)

            for atom_name, elem in [("N", "N"), ("CA", "C"), ("C", "C"), ("O", "O")]:
                if atom_name == "CA":
                    coord = ca
                elif atom_name in t_res["atoms"]:
                    offset = t_res["atoms"][atom_name] - t_res["atoms"]["CA"]
                    coord = ca + offset
                else:
                    coord = ca + np.array([1.2, 0.0, 0.0], dtype=np.float32)
                pdb_lines.append(
                    f"ATOM  {atom_num:5d}  {atom_name:<3s} {res_name:3s} A{res_num:4d}    "
                    f"{coord[0]:8.3f}{coord[1]:8.3f}{coord[2]:8.3f}  1.00{base_conf:6.2f}           {elem}"
                )
                atom_num += 1

            if mut_aa != "G":
                if "CB" in t_res["atoms"]:
                    cb_offset = t_res["atoms"]["CB"] - t_res["atoms"]["CA"]
                    cb_dir = cb_offset / max(float(np.linalg.norm(cb_offset)), 1e-6)
                else:
                    cb_dir = r_hat
                vol_scale = 1.50 + max(0.0, RESIDUE_VDW_VOLUME.get(mut_aa, 130.0) - 130.0) / 300.0
                cb_coord = ca + cb_dir * vol_scale
                pdb_lines.append(
                    f"ATOM  {atom_num:5d}  CB  {res_name:3s} A{res_num:4d}    "
                    f"{cb_coord[0]:8.3f}{cb_coord[1]:8.3f}{cb_coord[2]:8.3f}  1.00{base_conf:6.2f}           C"
                )
                atom_num += 1

        pdb_lines.append("TER")
        pdb_lines.append("END")
        return "\n".join(pdb_lines) + "\n", plddt_scores

    def predict_structure(
        self,
        sequence: str,
        variant_id: str = "TEMPLATE_VAR",
    ) -> StructurePredictionResult:
        cleaned = validate_amino_acid_string(sequence)
        seq_hash = compute_sequence_hash(cleaned)
        pdb_text, plddt_scores = self._build_canonical_pdb(cleaned, variant_id=variant_id)
        mean_plddt = float(np.mean(plddt_scores))

        return StructurePredictionResult(
            sequence_hash=seq_hash,
            variant_id=variant_id,
            sequence=cleaned,
            pdb_text=pdb_text,
            plddt_scores=plddt_scores,
            mean_plddt=mean_plddt,
            ptm_score=float(min(0.98, mean_plddt / 100.0)),
            evidence_type=EvidenceType.INFERRED,
            is_mock=False,
            metadata={
                "predictor": f"ExperimentalTemplateStructurePredictor({self.pdb_id})",
                "template_pdb_id": self.pdb_id,
                "n_residues": len(plddt_scores),
            },
        )
