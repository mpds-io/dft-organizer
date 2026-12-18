"""File adapter for the mpds-aiida FleurDOSLocalWorkChain thermodynamic model."""

import json
import warnings
from xml.etree import ElementTree

import numpy as np
from ase.io import read
from mpmath import mp as context
from scipy import constants as const
from scipy.integrate import simpson

DEFAULTS = dict(
    temperature_k=5.0, doping_cm3=5e18, carrier_type="hole", fermi_energy_ev=0.0
)


def read_dos(folder):
    energy, dos = np.loadtxt(folder / "Local.1", usecols=(0, 1), ndmin=2).T
    second = folder / "Local.2"
    inp = folder / "inp.xml"
    if inp.exists():
        magnet = ElementTree.parse(inp).find(".//{*}magnetism")
        if magnet is not None and magnet.get("jspins") == "2" and not second.exists():
            raise ValueError("Missing second spin channel Local.2")
    if second.exists():
        grid, down = np.loadtxt(second, usecols=(0, 1), ndmin=2).T
        if grid.shape != energy.shape or not np.allclose(
            grid, energy, atol=1e-6, rtol=0
        ):
            raise ValueError("Inconsistent Local.1 and Local.2 energy grids")
        dos += down
    if (
        not np.isfinite([energy, dos]).all()
        or np.any(np.diff(energy) <= 0)
        or np.count_nonzero(energy <= 0) < 2
        or energy[-1] <= 0
        or not np.any(dos > 0)
    ):
        raise ValueError("Invalid DOS or energy grid around the Fermi level")
    return energy, dos


def file_seebeck(folder, overrides=None):
    params = DEFAULTS.copy()
    sidecar = folder / "seebeck.json"
    sources = dict.fromkeys(params, "default")
    for name, supplied in [
        ("file", json.loads(sidecar.read_text()) if sidecar.exists() else {}),
        ("cli", overrides or {}),
    ]:
        if not isinstance(supplied, dict) or supplied.keys() - params.keys():
            raise ValueError("Unknown seebeck.json parameters")
        params.update(supplied)
        sources.update(dict.fromkeys(supplied, name))
    if params["carrier_type"] not in ("hole", "electron"):
        raise ValueError("Invalid carrier type")
    for key in ("temperature_k", "doping_cm3", "fermi_energy_ev"):
        value = params[key]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not np.isfinite(value)
        ):
            raise ValueError(f"Invalid {key}")
    if params["temperature_k"] <= 0 or params["doping_cm3"] < 0:
        raise ValueError("Expected positive temperature and nonnegative doping")
    energy, dos = read_dos(folder)
    inp = folder / "inp.xml"
    atoms = (
        read(inp, format="fleur-xml")
        if inp.exists()
        else read(
            folder / "out.xml", format="fleur-outxml", index=-1, read_eigenvalues=False
        )
    )
    volume = atoms.get_volume() * 1e-24
    if not np.isfinite(volume) or volume <= 0:
        raise ValueError("Invalid DOS cell volume")
    result = calculate_seebeck(
        energy,
        dos,
        T=params["temperature_k"],
        doping_cm3=params["doping_cm3"],
        carrier_type=params["carrier_type"],
        fermi_energy_ev=params["fermi_energy_ev"],
        volume_cm3=volume,
    )
    if not np.isfinite(list(result.values())).all():
        raise ValueError("Nonfinite Seebeck result")
    return dict(
        **params,
        seebeck_source="fleur_dos",
        seebeck_parameters_source=json.dumps(sources, sort_keys=True),
        seebeck_coefficient_uvk=result["seebeck_coefficient_uvk"],
        mu_ev=result["mu_ev"],
        N_0K=result["N"],
        dos_integral=float(simpson(dos, x=energy)),
        spin_polarized=(folder / "Local.2").exists(),
        dos_volume_cm3=volume,
    )


# The MIT License
# Copyright (c) 2020, Andrey Sobolev, Evgeny Blokhin
#
# Permission is hereby granted, free of charge, to any person obtaining a copy of
# this software and associated documentation files (the "Software"), to deal in
# the Software without restriction, including without limitation the rights to
# use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of
# the Software, and to permit persons to whom the Software is furnished to do so,
# subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
# FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
# COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
# IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
# CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
def calculate_seebeck(
    energy_ev,
    dos,
    T,
    doping_cm3,
    fermi_energy_ev,
    volume_cm3,
    carrier_type,
    mu_range=(-10, 10),
):
    """Thermodynamic method from https://arxiv.org/abs/1708.01591."""
    mp = context.clone()
    mp.dps = 100
    KB_MPF = mp.mpf(const.Boltzmann / const.electron_volt)

    energy_mp = [mp.mpf(e) for e in energy_ev]
    dos_mp = [mp.mpf(d) for d in dos]
    T_mp = mp.mpf(T)

    mask_0k = [e <= mp.mpf("0") for e in energy_mp]
    energy_0k = [e for e, m in zip(energy_mp, mask_0k) if m]
    dos_0k = [d for d, m in zip(dos_mp, mask_0k) if m]

    N_0k = simpson(dos_0k, x=energy_0k)

    # Determine chemical potential mu
    if doping_cm3 is not None:
        if volume_cm3 is None:
            raise ValueError(
                "Volume (cm^3) required when specifying doping concentration"
            )

        carriers_per_unit_cell = mp.mpf(doping_cm3) * mp.mpf(volume_cm3)
        is_p_type = carrier_type == "hole"

        if is_p_type:
            N_target = N_0k - carriers_per_unit_cell
        else:
            N_target = N_0k + carriers_per_unit_cell

    else:
        N_target = N_0k

    def fermi_dirac_safe(energy_ev, mu_ev, temperature_k):
        x = -((energy_ev - mu_ev) / (KB_MPF * temperature_k))
        return mp.sigmoid(x, 1)

    def charge_neutrality(mu):
        f_vals = [fermi_dirac_safe(e, mu, T_mp) for e in energy_mp]
        integrand = [d * f for d, f in zip(dos_mp, f_vals)]
        N_T = simpson(integrand, x=energy_mp)
        return N_T - N_target

    mu_guess = (
        (mp.mpf(fermi_energy_ev) - 0.25, mp.mpf(fermi_energy_ev) + 0.25)
        if fermi_energy_ev
        else (mp.mpf("-.25"), mp.mpf(".25"))
    )
    try:
        mu_ev = mp.findroot(
            charge_neutrality, mu_guess, tol=mp.mpf("1e-8"), solver="ridder"
        )
    except Exception:
        # Retry over a wider interval when the initial bracket fails.
        mu_scan = [mp.mpf(x) for x in range(mu_range[0], mu_range[1] + 1)]
        vals = [charge_neutrality(mu) for mu in mu_scan]
        bracket = None
        for i in range(len(vals) - 1):
            if (
                vals[i] * vals[i + 1] < 0
            ):  # quite a trick to find where it change its value
                bracket = (mu_scan[i], mu_scan[i + 1])
                break
        if bracket is None:
            raise RuntimeError("Failed to find sign change for chemical potential")
        mu_ev = mp.findroot(
            charge_neutrality, bracket, tol=mp.mpf("1e-8"), solver="ridder"
        )

    # Fermi-Dirac distribution
    f_vals = [fermi_dirac_safe(e, mu_ev, T_mp) for e in energy_mp]
    f1f_vals = [f * (1 - f) for f in f_vals]

    # Seebeck
    numerator_integrand = [
        d * f1f * (e - mu_ev) for d, f1f, e in zip(dos_mp, f1f_vals, energy_mp)
    ]
    denominator_integrand = [d * f1f for d, f1f in zip(dos_mp, f1f_vals)]

    numerator = simpson(numerator_integrand, x=energy_mp)
    denominator = simpson(denominator_integrand, x=energy_mp)

    if mp.almosteq(denominator, mp.mpf("0"), abs_eps=mp.mpf("1e-35")):
        raise ValueError(
            f"Denominator unphysically small ({mp.nstr(denominator, mp.mp.dps)})."
        )

    alpha_vk = -numerator / (denominator * T_mp)
    alpha_uvk = alpha_vk * mp.mpf("1e6")  # V/K to uV/K

    if (carrier_type == "hole" and alpha_uvk < 0) or (
        carrier_type != "hole" and alpha_uvk > 0
    ):
        warnings.warn(
            f"Seebeck sign {mp.nstr(alpha_uvk, 8)} uV/K is unexpected for "
            f"carrier_type={carrier_type!r}. Check DOS alignment and doping."
        )

    return {
        "seebeck_coefficient_uvk": float(alpha_uvk),
        "N": float(N_0k),
        "mu_ev": float(mu_ev),
    }
