from __future__ import annotations

from pathlib import Path

import click

from dft_organizer.abacus_parser import AbacusUnavailableError, require_abacus
from dft_organizer.reporting import generate_reports_only


@click.command()
@click.option(
    "--path",
    required=True,
    type=click.Path(exists=True, file_okay=False),
    help="Root directory containing DFT calculations",
)
@click.option(
    "--aiida/--no-aiida",
    default=False,
    help="AiiDA mode – extract UUID from path structure",
)
@click.option(
    "--skip-errors/--no-skip-errors",
    default=False,
    help="Skip calculations with parsing errors or a non-zero exit status",
)
@click.option(
    "--output-dir",
    default=None,
    type=click.Path(file_okay=False),
    help="Directory to save CSV and reports. Defaults to /tmp/.",
)
@click.option(
    "--from-date",
    type=str,
    default=None,
    metavar="YYYY-MM-DD",
    help="Only include calculations modified on or after this date.",
)
@click.option(
    "--calc-type",
    type=str,
    default="all",
    metavar="TYPE",
    help="Filter by calculation type: scf, optimise, phonon, transport, elastic, electron, properties, or all (default).",
)
@click.option("--engine", type=click.Choice(["crystal", "fleur", "abacus"]))
@click.option(
    "--no-strict-filter",
    is_flag=True,
    default=False,
    help="Disable the strict CSV filter (by default, rows with exit_status != 0 or no chemical_formula are dropped from the CSV; JSON keeps everything).",
)
@click.option(
    "--require-scf-convergence/--no-require-scf-convergence",
    default=False,
    help="Keep only scf/optimise rows with confirmed electronic SCF convergence in the CSV; stages without their own SCF and the JSON are unaffected.",
)

def cli(path: str, aiida: bool, skip_errors: bool, output_dir: str | None, from_date: str | None, calc_type: str | None, no_strict_filter: bool, engine: str | None, require_scf_convergence: bool) -> None:
    """
    Generate summary CSV and error reports without archiving.
    """
    if engine == "abacus":
        try:
            require_abacus()
        except AbacusUnavailableError as exc:
            raise click.ClickException(str(exc)) from exc
    generate_reports_only(
        Path(path),
        aiida=aiida,
        skip_errors=skip_errors,
        output_dir=Path(output_dir) if output_dir else None,
        from_date=from_date,
        calculation_type=calc_type or "all",
        strict_filter=not no_strict_filter,
        engine_type=engine,
        require_scf_conv=require_scf_convergence,
    )


if __name__ == "__main__":
    cli()
