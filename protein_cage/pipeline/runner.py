"""Pipeline runner — orchestrates all six stages of ProteinCage end-to-end.

Stages:
  1. Symmetry generation
  2. Backbone generation
  3. Assembly building
  4. Sequence design (ProteinMPNN or mock fallback)
  5. Folding validation (ESMFold API)
  6. Interface scoring and ranking

Usage (programmatic):
    runner = PipelineRunner.from_config("config.yaml")
    runner.run("tetrahedral")

Usage (CLI):
    python run_pipeline.py --symmetry tetrahedral [--demo] [--skip-validation]
"""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path
from typing import Any

import yaml

from protein_cage.symmetry.symmetry_generator import SymmetryGenerator
from protein_cage.backbone.helix_bundle_generator import HelixBundleGenerator
from protein_cage.assembly.build_assembly import AssemblyBuilder
from protein_cage.design.mock_designer import MockDesigner
from protein_cage.design.proteinmpnn_runner import ProteinMPNNRunner
from protein_cage.validation.esmfold_validator import ESMFoldValidator
from protein_cage.scoring.interface_metrics import InterfaceScorer

logger = logging.getLogger(__name__)


class PipelineRunner:
    """Orchestrates all six ProteinCage pipeline stages.

    Attributes:
        config: Configuration dict loaded from config.yaml.
        output_dir: Root directory for all pipeline outputs.
        symmetry_dir: Directory for symmetry JSON files.
    """

    def __init__(
        self,
        config: dict[str, Any],
        output_dir: str | Path = "outputs",
        symmetry_dir: str | Path = "protein_cage/symmetry",
    ) -> None:
        self.config = config
        self.output_dir = Path(output_dir)
        self.symmetry_dir = Path(symmetry_dir)

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_config(
        cls,
        config_path: str | Path = "config.yaml",
        output_dir: str | Path = "outputs",
    ) -> "PipelineRunner":
        """Create a PipelineRunner from a YAML config file.

        Args:
            config_path: Path to the YAML configuration file.
            output_dir: Root output directory.

        Returns:
            Configured PipelineRunner instance.
        """
        with open(config_path) as fh:
            config = yaml.safe_load(fh)
        return cls(config=config, output_dir=output_dir)

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def run(
        self,
        symmetry_type: str,
        demo: bool = False,
        skip_validation: bool = False,
    ) -> dict[str, Any]:
        """Execute the full pipeline for the given symmetry type.

        Args:
            symmetry_type: One of 'tetrahedral', 'octahedral', 'icosahedral'.
            demo: If True, use mock design and generate only 3 sequences.
            skip_validation: If True, skip ESMFold validation.

        Returns:
            Summary dict with paths to all output files.
        """
        logger.info("=" * 60)
        logger.info("ProteinCage Pipeline — symmetry: %s  demo: %s", symmetry_type, demo)
        logger.info("=" * 60)

        run_dir = self.output_dir / symmetry_type
        run_dir.mkdir(parents=True, exist_ok=True)

        # ------ Stage 1: Symmetry generation --------------------------
        operators = self._stage1_symmetry(symmetry_type)

        # ------ Stage 2: Backbone generation --------------------------
        monomer_pdb = self._stage2_backbone(run_dir)

        # ------ Stage 3: Assembly building ----------------------------
        assembly_pdb = self._stage3_assembly(monomer_pdb, operators, run_dir, demo=demo)
        if assembly_pdb is None:
            logger.error("Assembly failed quality filters. Pipeline aborted.")
            return {"status": "failed", "reason": "assembly_filter"}

        # ------ Stage 4: Sequence design ------------------------------
        sequences = self._stage4_design(assembly_pdb, demo, run_dir)

        # ------ Stage 5: Folding validation ---------------------------
        if skip_validation:
            logger.info("Stage 5: Skipping validation (--skip-validation flag)")
            # Treat all sequences as passed with placeholder metrics
            validated = [
                {"seq_id": sid, "sequence": seq, "passed": True,
                 "rmsd": None, "mean_plddt": None,
                 "predicted_pdb_path": None, "failure_reason": "skipped"}
                for sid, seq in sequences
            ]
        else:
            validated = self._stage5_validate(sequences, monomer_pdb)

        passed = [d for d in validated if d["passed"]]
        logger.info("Validation: %d/%d sequences passed", len(passed), len(validated))

        # ------ Stage 6: Interface scoring ----------------------------
        scoring_designs = passed if passed else validated  # fall back to all
        json_path, csv_path = self._stage6_score(scoring_designs, assembly_pdb, run_dir)

        summary = {
            "status": "success",
            "symmetry_type": symmetry_type,
            "monomer_pdb": str(monomer_pdb),
            "assembly_pdb": str(assembly_pdb),
            "num_sequences": len(sequences),
            "num_passed_validation": len(passed),
            "interface_scores": str(json_path),
            "rankings": str(csv_path),
        }
        self._write_summary(summary, run_dir)
        logger.info("Pipeline complete. Results in %s", run_dir)
        return summary

    # ------------------------------------------------------------------
    # Stage implementations
    # ------------------------------------------------------------------

    def _stage1_symmetry(self, symmetry_type: str) -> dict[str, Any]:
        """Run Stage 1: symmetry operator generation."""
        logger.info("Stage 1: Generating %s symmetry operators", symmetry_type)
        sym_cfg = self.config.get("symmetry", {})
        gen = SymmetryGenerator(
            symmetry_type=symmetry_type,
            cage_radius=sym_cfg.get("cage_radius", 50.0),
            output_dir=self.symmetry_dir,
        )
        operators = gen.generate()
        gen.save(operators)
        return operators

    def _stage2_backbone(self, run_dir: Path) -> Path:
        """Run Stage 2: monomer backbone generation."""
        logger.info("Stage 2: Generating monomer backbone")
        bb_cfg = self.config.get("backbone", {})
        gen = HelixBundleGenerator(
            helix_length=bb_cfg.get("helix_length", 30),
            num_helices=bb_cfg.get("num_helices", 3),
            bundle_radius=bb_cfg.get("bundle_radius", 8.0),
            output_path=run_dir / "monomer_backbone.pdb",
        )
        return gen.save()

    def _stage3_assembly(
        self,
        monomer_pdb: Path,
        operators: dict[str, Any],
        run_dir: Path,
        demo: bool = False,
    ) -> Path | None:
        """Run Stage 3: assemble the cage from the monomer.

        In demo mode the clash cutoff is relaxed to 0.1 Å and the minimum
        contacts / area thresholds are set to 1 so that the idealised backbone
        always produces an output file regardless of geometry.
        """
        logger.info("Stage 3: Building assembly (%d subunits)", operators["num_subunits"])
        asm_cfg = self.config.get("assembly", {})
        if demo:
            # Permissive settings — let the assembly through for demo purposes
            builder = AssemblyBuilder(
                clash_cutoff=0.1,
                min_interface_contacts=1,
                min_interface_area=1.0,
                output_path=run_dir / "assembled_cage.pdb",
            )
        else:
            builder = AssemblyBuilder(
                clash_cutoff=asm_cfg.get("clash_cutoff", 2.0),
                min_interface_contacts=asm_cfg.get("min_interface_contacts", 5),
                min_interface_area=asm_cfg.get("min_interface_area", 400.0),
                output_path=run_dir / "assembled_cage.pdb",
            )
        return builder.build(monomer_pdb, operators)

    def _stage4_design(
        self,
        assembly_pdb: Path,
        demo: bool,
        run_dir: Path,
    ) -> list[tuple[str, str]]:
        """Run Stage 4: sequence design (ProteinMPNN or mock)."""
        logger.info("Stage 4: Designing sequences")
        des_cfg = self.config.get("design", {})
        use_mock = demo or des_cfg.get("use_mock", False)

        if not use_mock:
            mpnn = ProteinMPNNRunner(
                num_seqs_cpu=des_cfg.get("sequences_cpu", 8),
                num_seqs_gpu=des_cfg.get("sequences_gpu", 80),
            )
            if mpnn.is_available():
                logger.info("Using ProteinMPNN for sequence design")
                sequences = mpnn.design(assembly_pdb, run_dir / "mpnn_output")
                fasta_path = run_dir / "designed_sequences.fasta"
                _write_fasta(sequences, fasta_path)
                return sequences
            else:
                logger.warning(
                    "ProteinMPNN not found in vendor/. Falling back to mock designer."
                )

        num_seqs = 3 if demo else des_cfg.get("sequences_cpu", 8)
        mock = MockDesigner(num_sequences=num_seqs)
        sequences = mock.design(assembly_pdb)
        mock.save_fasta(sequences, run_dir / "designed_sequences.fasta")
        return sequences

    def _stage5_validate(
        self,
        sequences: list[tuple[str, str]],
        monomer_pdb: Path,
    ) -> list[dict[str, Any]]:
        """Run Stage 5: ESMFold validation."""
        logger.info("Stage 5: Validating %d sequences via ESMFold", len(sequences))
        val_cfg = self.config.get("validation", {})
        validator = ESMFoldValidator(
            rmsd_threshold=val_cfg.get("rmsd_threshold", 2.5),
            plddt_threshold=val_cfg.get("plddt_threshold", 70.0),
            api_retries=val_cfg.get("api_retries", 3),
            api_timeout=val_cfg.get("api_timeout", 60),
            output_dir=self.output_dir,
        )
        return validator.validate(sequences, monomer_pdb)

    def _stage6_score(
        self,
        designs: list[dict[str, Any]],
        assembly_pdb: Path,
        run_dir: Path,
    ) -> tuple[Path, Path]:
        """Run Stage 6: interface scoring and ranking."""
        logger.info("Stage 6: Scoring %d designs", len(designs))
        sc_cfg = self.config.get("scoring", {})
        weights = sc_cfg.get("weights", {})
        scorer = InterfaceScorer(weights=weights or None)
        return scorer.score_all(designs, assembly_pdb, output_dir=run_dir)

    @staticmethod
    def _write_summary(summary: dict[str, Any], run_dir: Path) -> None:
        """Write a pipeline summary JSON to run_dir."""
        path = run_dir / "pipeline_summary.json"
        with path.open("w") as fh:
            json.dump(summary, fh, indent=2)
        logger.info("Pipeline summary: %s", path)


# ------------------------------------------------------------------
# FASTA writer (standalone helper used in stage 4)
# ------------------------------------------------------------------


def _write_fasta(sequences: list[tuple[str, str]], path: Path) -> None:
    """Write a list of (seq_id, sequence) tuples to a FASTA file.

    Args:
        sequences: List of (identifier, amino_acid_sequence) tuples.
        path: Destination file path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        for seq_id, seq in sequences:
            fh.write(f">{seq_id}\n")
            for i in range(0, len(seq), 60):
                fh.write(seq[i:i + 60] + "\n")
