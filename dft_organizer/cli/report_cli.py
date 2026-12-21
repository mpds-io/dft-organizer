from __future__ import annotations

from pathlib import Path

import click

from dft_organizer.abacus_parser import AbacusUnavailableError, require_abacus
from dft_organizer.reporting import generate_reports_only


@click.command()
@click.option(
    "--path",
    required=False,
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
    type=click.DateTime(formats=["%Y-%m-%d"]),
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
@click.option(
    "--combined", is_flag=True, help="Combine general and phonon results in one table."
)
@click.option(
    "--phonon-path",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Separate Phonopy tree to merge with the DFT calculation tree.",
)
@click.option(
    "--to-date", type=click.DateTime(formats=["%Y-%m-%d"]), help="Inclusive last date."
)
@click.option(
    "--allow-zero-min-distance",
    is_flag=True,
    help="Keep normally completed FLEUR runs with minDistance=0 under --skip-errors.",
)
@click.option(
    "--seebeck-temperature",
    type=click.FloatRange(min=0, min_open=True),
    help="FLEUR DOS temperature (K).",
)
@click.option(
    "--doping-cm3",
    type=click.FloatRange(min=0),
    help="FLEUR carrier concentration (cm^-3).",
)
@click.option("--carrier-type", type=click.Choice(["hole", "electron"]))
@click.option(
    "--fermi-energy-ev", type=float, help="Initial chemical potential estimate (eV)."
)
def cli(
    seebeck_temperature,
    doping_cm3,
    carrier_type,
    fermi_energy_ev,
    combined,
    phonon_path,
    to_date,
    allow_zero_min_distance,
    path: str,
    aiida: bool,
    skip_errors: bool,
    output_dir: str | None,
    from_date: str | None,
    calc_type: str | None,
    no_strict_filter: bool,
    engine: str | None,
    require_scf_convergence: bool,
) -> None:
    """
    Generate summary CSV and error reports without archiving.
    """
    params = dict(
        temperature_k=seebeck_temperature,
        doping_cm3=doping_cm3,
        carrier_type=carrier_type,
        fermi_energy_ev=fermi_energy_ev,
    )
    params = {k: v for k, v in params.items() if v is not None}
    if params and aiida:
        raise click.UsageError("FLEUR DOS overrides require --no-aiida")
    if from_date and to_date and from_date > to_date:
        raise click.UsageError("--from-date cannot be later than --to-date")
    from_date = from_date.date().isoformat() if from_date else None
    to_date = to_date.date().isoformat() if to_date else None
    if combined and aiida:
        if path or phonon_path or allow_zero_min_distance or require_scf_convergence:
            raise click.UsageError(
                "Combined AiiDA reports read the database. Omit file paths and file SCF filters."
            )
        from dft_organizer.aiida.reporting import generate_aiida_reports

        return generate_aiida_reports(
            combined=True,
            from_date=from_date,
            to_date=to_date,
            skip_errors=skip_errors,
            output_dir=output_dir or "/tmp",
            engine=engine,
            strict_filter=not no_strict_filter,
            calc_type=None if calc_type == "all" else calc_type,
        )
    if not path:
        raise click.UsageError("--path is required for file reports")
    if engine == "abacus":
        try:
            require_abacus()
        except AbacusUnavailableError as exc:
            raise click.ClickException(str(exc)) from exc
    generate_reports_only(
        Path(path),
        aiida=aiida,
        seebeck_params=params,
        skip_errors=skip_errors,
        output_dir=Path(output_dir) if output_dir else None,
        from_date=from_date,
        to_date=to_date,
        phonon_path=phonon_path or (Path(path).resolve() if combined else None),
        allow_zero_min_distance=allow_zero_min_distance,
        calculation_type=calc_type or "all",
        strict_filter=not no_strict_filter,
        engine_type=engine,
        require_scf_conv=require_scf_convergence,
    )


if __name__ == "__main__":
    cli()
