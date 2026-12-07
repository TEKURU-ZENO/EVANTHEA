"""Phase 15.1 Dual Gemmi + BioPython PDB/mmCIF Ingestion Handling Chains, Altlocs, Ligands & Ensembles."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import io
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import gemmi
from Bio.PDB import MMCIFParser, PDBParser, Structure as BioStructure

NONSTANDARD_TO_CANONICAL_AA: Dict[str, str] = {
    "MSE": "M",  # Selenomethionine
    "SEP": "S",  # Phosphoserine
    "TPO": "T",  # Phosphothreonine
    "PTR": "Y",  # Phosphotyrosine
    "CSO": "C",  # S-hydroxycysteine
    "CSD": "C",  # 3-sulfinoalanine
    "CME": "C",  # S,S-(2-hydroxyethyl)thiocysteine
    "KCX": "K",  # Lysine NZ-carboxylic acid
    "MLY": "K",  # N-dimethyl-lysine
    "HYP": "P",  # 4-hydroxyproline
}

CANONICAL_3_TO_1: Dict[str, str] = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


@dataclass
class ParsedResidueInfo:
    chain_id: str
    res_seq: int
    icode: str
    res_name_3: str
    aa1: str
    is_nonstandard: bool
    has_full_backbone: bool
    missing_backbone_atoms: List[str]
    has_altloc: bool
    bfactor_mean: float


@dataclass
class ParsedStructureBundle:
    """Complete parsed representation combining Gemmi header/assembly metadata and BioPython coordinates."""

    structure_id: str
    file_path: str
    file_sha256: str
    format_name: str
    resolution_angstrom: Optional[float]
    experimental_method: Optional[str]
    n_models: int
    chain_ids: List[str]
    ligand_names: List[str]
    bio_structure: BioStructure.Structure
    residues_by_chain: Dict[str, List[ParsedResidueInfo]]


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_structure_file(path: Path, structure_id: Optional[str] = None) -> ParsedStructureBundle:
    """Parses PDB or mmCIF cleanly via Gemmi + BioPython without silent residue dropping."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Structure file not found: {p}")

    sha = compute_file_sha256(p)
    sid = structure_id or p.stem
    suffix = p.suffix.lower()

    g_struct = gemmi.read_structure(str(p))
    resolution = float(g_struct.resolution) if getattr(g_struct, "resolution", 0.0) and g_struct.resolution > 0.0 else None
    exptl_methods = []
    if hasattr(g_struct, "info"):
        try:
            if "_exptl.method" in g_struct.info:
                meth = str(g_struct.info["_exptl.method"]).strip()
                if meth:
                    exptl_methods.append(meth)
        except Exception:
            pass
    exp_method = ", ".join(exptl_methods) if exptl_methods else None

    n_models = len(g_struct)
    ligands: set[str] = set()
    residues_by_chain: Dict[str, List[ParsedResidueInfo]] = {}
    chain_ids: List[str] = []

    if n_models > 0:
        model0 = g_struct[0]
        for chain in model0:
            cid = chain.name or "A"
            res_list: List[ParsedResidueInfo] = []
            for res in chain:
                rname = res.name.strip().upper()
                if rname in {"HOH", "DOD", "WAT"}:
                    continue
                is_std = rname in CANONICAL_3_TO_1
                is_nonstd = rname in NONSTANDARD_TO_CANONICAL_AA
                if not is_std and not is_nonstd:
                    if not res.is_water():
                        ligands.add(rname)
                    continue
                aa1 = CANONICAL_3_TO_1.get(rname, NONSTANDARD_TO_CANONICAL_AA.get(rname, "X"))
                atom_names = {a.name.strip(): a for a in res}
                miss_bb = [b for b in ("N", "CA", "C", "O") if b not in atom_names]
                has_alt = any(a.altloc not in ("\x00", " ", "") for a in res)
                bfs = [float(a.b_iso) for a in res]
                res_list.append(
                    ParsedResidueInfo(
                        chain_id=cid,
                        res_seq=int(res.seqid.num),
                        icode=str(res.seqid.icode).strip(),
                        res_name_3=rname,
                        aa1=aa1,
                        is_nonstandard=is_nonstd,
                        has_full_backbone=(len(miss_bb) == 0),
                        missing_backbone_atoms=miss_bb,
                        has_altloc=has_alt,
                        bfactor_mean=float(sum(bfs) / len(bfs)) if bfs else 0.0,
                    )
                )
            if res_list:
                chain_ids.append(cid)
                residues_by_chain[cid] = res_list

    if suffix in {".cif", ".mmcif"}:
        parser = MMCIFParser(QUIET=True)
        fmt = "mmcif"
    else:
        parser = PDBParser(QUIET=True)
        fmt = "pdb"
    bio_struct = parser.get_structure(sid, str(p))

    return ParsedStructureBundle(
        structure_id=sid,
        file_path=str(p),
        file_sha256=sha,
        format_name=fmt,
        resolution_angstrom=resolution,
        experimental_method=exp_method,
        n_models=n_models,
        chain_ids=chain_ids,
        ligand_names=sorted(ligands),
        bio_structure=bio_struct,
        residues_by_chain=residues_by_chain,
    )
