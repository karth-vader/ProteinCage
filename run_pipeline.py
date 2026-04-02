#!/usr/bin/env python3
from __future__ import annotations
"""ProteinCage — top-level pipeline CLI.

Examples::

    # Full tetrahedral run
    python run_pipeline.py --symmetry tetrahedral

    # Demo mode (3 sequences, mock design, ~1-2 min on CPU)
    python run_pipeline.py --symmetry tetrahedral --demo

    # Use a custom config file
    python run_pipeline.py --symmetry octahedral --config my_config.yaml

    # Skip ESMFold validation (useful when the API is down)
    python run_pipeline.py --symmetry tetrahedral --skip-validation
"""

import logging
import sys
from pathlib import Path

import click

# Configure root logger before importing pipeline modules
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)


@click.command()
@click.option(
    "--symmetry",
    required=True,
    type=click.Choice(["tetrahedral", "octahedral", "icosahedral"], case_sensitive=False),
    help="Point-group symmetry for the nanocage.",
)
@click.option(
    "--demo",
    is_flag=True,
    default=False,
    help="Demo mode: 3 sequences, mock design, no ProteinMPNN required.",
)
@click.option(
    "--config",
    "config_path",
    default="config.yaml",
    show_default=True,
    type=click.Path(exists=True, dir_okay=False),
    help="Path to the YAML configuration file.",
)
@click.option(
    "--output-dir",
    default="outputs",
    show_default=True,
    type=click.Path(file_okay=False),
    help="Root directory for pipeline outputs.",
)
@click.option(
    "--skip-validation",
    is_flag=True,
    default=False,
    help="Skip ESMFold folding validation (Stage 5).",
)
@click.option(
    "--verbose", "-v",
    is_flag=True,
    default=False,
    help="Enable DEBUG-level logging.",
)
def main(
    symmetry: str,
    demo: bool,
    config_path: str,
    output_dir: str,
    skip_validation: bool,
    verbose: bool,
) -> None:
    """ProteinCage: design self-assembling protein nanocages from symmetry groups."""
    if verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Late import so logging is configured first
    from protein_cage.pipeline.runner import PipelineRunner  # noqa: PLC0415

    runner = PipelineRunner.from_config(config_path=config_path, output_dir=output_dir)
    summary = runner.run(
        symmetry_type=symmetry.lower(),
        demo=demo,
        skip_validation=skip_validation,
    )

    if summary.get("status") != "success":
        click.echo(f"Pipeline failed: {summary.get('reason', 'unknown')}", err=True)
        sys.exit(1)

    click.echo("\nPipeline complete!")
    click.echo(f"  Monomer backbone:    {summary['monomer_pdb']}")
    click.echo(f"  Assembled cage:      {summary['assembly_pdb']}")
    click.echo(f"  Sequences designed:  {summary['num_sequences']}")
    click.echo(f"  Passed validation:   {summary['num_passed_validation']}")
    click.echo(f"  Interface scores:    {summary['interface_scores']}")
    click.echo(f"  Rankings:            {summary['rankings']}")


if __name__ == "__main__":
    main()
