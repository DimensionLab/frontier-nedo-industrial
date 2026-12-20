# SPDX-License-Identifier: Apache-2.0
"""Interactive examples of the industrial extension: an O-ring squeezed in its groove and a
woven blank punch-formed over a double dome (``frontier.examples`` entry point).

Inputs are in the units an engineer reads (%, Shore A, MPa, kPa, mm) and converted to the
scenarios' SI parameters here. Estimated run times (``est_seconds_gpu``) are CPU measurements
scaled by 0.5 for a GPU worker: the wall time of the default level baked on an Apple M1 Max (4
threads, on a machine heavily shared with other jobs), the other levels scaled by their unknowns
(by their step count where only the time step changes). Estimates, not GPU measurements.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from frontier.examples import ExampleSpec, Level, ModelRef, Param, Rollout
from frontier.examples.capture import Out
from frontier_nedo.examples import learned_step, looks, run_problem, set_terms, web_export

SEAL_MODEL = ModelRef("frontier_nedo_industrial", "models/seal.pt")
COMPOSITES_MODEL = ModelRef("frontier_nedo_industrial", "models/composites.pt")

# -- O-ring seal ---------------------------------------------------------------------------


def shore_a_to_young(shore: float) -> float:
    """Young's modulus (Pa) of a rubber of hardness ``shore`` (Shore A), Gent's relation
    (A. N. Gent, Trans. IRI 34 (1958) 46-57): 70 Shore A gives 5.5 MPa."""
    return 0.0981e6 * (56.0 + 7.62336 * shore) / (0.137505 * (254.0 - 2.54 * shore))


C01_RATIO = 0.25


def c10_of(shore: float) -> float:
    """Mooney-Rivlin ``C10`` (Pa) for ``C10 + C01 = E / 6`` with ``C01 / C10`` 0.25."""
    return shore_a_to_young(shore) / 6.0 / (1.0 + C01_RATIO)


def _seal(
    spec: ExampleSpec, params: dict[str, Any], level: Level, progress: Callable[[float], None]
) -> Rollout:
    return run_problem(
        spec,
        params,
        level,
        progress,
        problem="industrial/seal_oring",
        problem_params={
            "cross_section": float(params["cross_section"]) * 1e-3,
            "groove_ratio": 1.4,
            "squeeze": params["squeeze"] / 100.0,
            "c10": c10_of(params["durometer"]),
            "c01_ratio": C01_RATIO,
            "kappa_ratio": 50,
            "friction": params["friction"],
            "fluid_pressure": params["fluid_pressure"] * 1e6,
            "steps": 60,
        },
        # learned only, as measured: error p90 7 um against the 20 um bound
        stepper=lambda model: learned_step(model, 20),
        fields=[
            Out("displacement", "mm", scale=1e3),
            Out("contact_pressure", "MPa", source="contact_pressure_mpa"),
            Out("von_mises", "MPa", scale=1e-6),
            Out("hydrostatic_pressure", "MPa", scale=1e-6, diverging=True),
            Out("strain_energy_density", "kJ/m³", scale=1e-3),
            Out("max_principal_strain", ""),
        ],
        signals=[
            Out("seal/compression", "%", source="compression_pct"),
            Out("seal/peak_pressure", "MPa", source="peak_pressure_mpa"),
            Out("seal/contact_width", "mm", source="contact_width_mm"),
            Out("seal/line_force", "N/mm", source="force_n_per_mm"),
            Out("seal/leak_margin", "", source="leak_margin"),
            Out("seal/peak_strain", "", source="peak_strain"),
        ],
        clip=0.6,
    )


def _seal_durometer(problem: Any, shore: Any) -> None:
    """The rubber's hardness: the Mooney-Rivlin constants and, in the same ratio, every
    stiffness the scenario scales with the modulus (contact, axial holds; see
    ``scenarios.seals``)."""
    solid = next(t for t in problem.terms if t.name == "solid")
    young = 0.0981e6 * (56.0 + 7.62336 * shore) / (0.137505 * (254.0 - 2.54 * shore))
    c10 = young / 6.0 / (1.0 + C01_RATIO)
    ratio = c10 / solid.c10
    for t in problem.terms:
        if t.name in ("obstacle_contact", "axial_hold", "seal_outputs"):
            t.k = t.k * ratio
    solid.c10, solid.c01, solid.kappa = c10, solid.c01 * ratio, solid.kappa * ratio


#: in the browser: hardness, fluid pressure and friction are graph inputs, the squeeze moves
#: the plate (its schedule is affine in it); the cross-section changes the mesh
ORING_WEB = web_export(
    ("coarse", "medium"),
    {
        "durometer": _seal_durometer,
        "fluid_pressure": lambda p, v: set_terms(p, ["seal_outputs"], p_fluid=v * 1e6),
        "friction": lambda p, v: set_terms(p, ["obstacle_contact"], mu=v),
    },
    {"squeeze": 2},
)


ORING_SEAL = ExampleSpec(
    id="oring-seal",
    title="O-ring squeezed in its groove under pressure",
    summary="An O-ring is squeezed in its groove, then sealed against fluid pressure.",
    description=(
        "A plate closes on an O-ring in a static gland, then fluid pressure acts on one side. "
        "Change the squeeze, the rubber's hardness and the pressure, and read the contact "
        "pressure against the fluid pressure (leak margin)."
    ),
    params=(
        Param(
            "squeeze",
            "Squeeze",
            "%",
            "float",
            25.0,
            min=10.0,
            max=30.0,
            step=1.0,
            help="Share of the cross-section the gland closes (static seals: 10-30 %).",
        ),
        Param(
            "durometer",
            "Hardness",
            "Shore A",
            "float",
            70.0,
            min=55.0,
            max=75.0,
            step=1.0,
            help="Converted to the Mooney-Rivlin constants with Gent's relation.",
        ),
        Param("fluid_pressure", "Fluid pressure", "MPa", "float", 1.0, min=0.0, max=2.0, step=0.1),
        Param(
            "cross_section",
            "Cross-section",
            "mm",
            "choice",
            "3.53",
            choices=("1.78", "2.62", "3.53", "5.33"),
            help="AS568 cross-sections.",
        ),
        Param("friction", "Friction", "", "float", 0.2, min=0.1, max=0.5, step=0.05),
    ),
    levels=(
        Level("coarse", "Coarse: 6 cells across", {"resolution": 6}, 26.0),
        Level("medium", "Medium: 8 cells across", {"resolution": 8}, 40.0),
        Level("fine", "Fine: 10 cells across", {"resolution": 10}, 58.0),
        Level("ultra", "Ultra: 12 cells across", {"resolution": 12}, 79.0),
    ),
    default_level="fine",
    fields=(
        "displacement",
        "contact_pressure",
        "von_mises",
        "hydrostatic_pressure",
        "strain_energy_density",
        "max_principal_strain",
    ),
    signals=(
        "seal/compression",
        "seal/peak_pressure",
        "seal/contact_width",
        "seal/line_force",
        "seal/leak_margin",
        "seal/peak_strain",
    ),
    look=looks(
        seal_oring="rubber", top="steel", bottom="steel", wall_left="steel", wall_right="steel"
    ),
    model=SEAL_MODEL,
    runner=_seal,
    extension="frontier-nedo-industrial",
    web=ORING_WEB,
)

# -- composite forming ---------------------------------------------------------------------


def _forming(
    spec: ExampleSpec, params: dict[str, Any], level: Level, progress: Callable[[float], None]
) -> Rollout:
    return run_problem(
        spec,
        params,
        level,
        progress,
        problem="industrial/drape_double_dome",
        problem_params={
            # the double-dome case of the showcase render
            "dome_diameter": 0.08,
            "dome_spacing": 0.08,
            "neck_ratio": 0.7,
            "blank_size": 0.30,
            "die_clearance": 0.005,
            "areal_density": 0.4,
            "k_fibre": 1.0e4,
            "lock_angle_deg": 55,
            "bending": 1.0e-4,
            "holder_stiffness": 3.0e7,
            "depth_ratio": params["depth_ratio"],
            "k_shear": params["k_shear"],
            "orientation_deg": params["orientation_deg"],
            "holder_pressure": params["holder_pressure"] * 1e3,
            "friction": params["friction"],
            "steps": 60,
        },
        # the fallback keeps the error within 1 mm: learned only it is 2.4 mm (p90)
        stepper=lambda model: learned_step(model, 20, fallback=0.05),
        fields=[
            Out("displacement", "mm", scale=1e3),
            Out("shear_angle", "deg", source="shear_angle_deg", diverging=True),
            Out("wrinkle_indicator", ""),
            Out("draw_in", "mm", source="draw_in_mm"),
            Out("tool_gap", "mm", source="tool_gap_mm"),
        ],
        signals=[
            Out("forming/max_shear_angle", "deg", source="max_shear_deg"),
            Out("forming/wrinkle_area_fraction", "", source="wrinkle_area_fraction"),
            Out("forming/punch_force", "N", source="punch_force_n"),
            Out("forming/holder_force", "N", source="holder_force_n"),
            Out("forming/max_draw_in", "mm", source="max_draw_in_mm"),
            Out("forming/max_fibre_strain", "", source="max_fibre_strain"),
        ],
    )


def _forming_shear(problem: Any, k_shear: Any) -> None:
    # the scenario's membrane follows the shear stiffness (``scenarios.composites``)
    set_terms(problem, ["fabric"], k_shear=k_shear)
    set_terms(problem, ["membrane"], mu=0.2 * k_shear, lam=0.2 * k_shear)


#: in the browser: the fabric's shear stiffness, the holder pressure and the friction are
#: graph inputs, the punch depth moves the punch; the ply orientation changes the mesh
FORMING_WEB = web_export(
    ("coarse", "medium"),
    {
        "k_shear": _forming_shear,
        "holder_pressure": lambda p, v: set_terms(p, ["blank_holder"], p=v * 1e3),
        "friction": lambda p, v: set_terms(p, ["obstacle_contact", "blank_holder"], mu=v),
    },
    {"depth_ratio": 2},
)


COMPOSITE_FORMING = ExampleSpec(
    id="composite-forming",
    title="Woven blank punch-formed over a double dome",
    summary="A double-dome punch forms a woven glass-fibre blank held at its rim.",
    description=(
        "A double-dome punch rises into a woven glass-fibre blank held at its rim. Change the "
        "punch depth, the fabric's shear stiffness, the ply orientation and the holder "
        "pressure, and watch where the fabric shears and wrinkles."
    ),
    params=(
        Param(
            "depth_ratio",
            "Punch depth",
            "of tool height",
            "float",
            0.75,
            min=0.5,
            max=0.9,
            step=0.01,
        ),
        Param(
            "k_shear",
            "Fabric shear stiffness",
            "N/m",
            "float",
            1.0,
            min=0.2,
            max=5.0,
            step=0.1,
            help="In-plane shear stiffness before locking (woven fabrics 0.1-5).",
        ),
        Param(
            "orientation_deg", "Ply orientation", "deg", "float", 0.0, min=0.0, max=45.0, step=1.0
        ),
        Param(
            "holder_pressure",
            "Blank-holder pressure",
            "kPa",
            "float",
            3.0,
            min=1.0,
            max=10.0,
            step=0.5,
        ),
        Param("friction", "Tool friction", "", "float", 0.2, min=0.1, max=0.3, step=0.01),
    ),
    levels=(
        Level("coarse", "Coarse: 20 x 20 blank", {"resolution": 20}, 47.0),
        Level("medium", "Medium: 26 x 26 blank", {"resolution": 26}, 81.0),
        Level("fine", "Fine: 32 x 32 blank", {"resolution": 32}, 123.0),
    ),
    default_level="coarse",
    fields=("displacement", "shear_angle", "wrinkle_indicator", "draw_in", "tool_gap"),
    signals=(
        "forming/max_shear_angle",
        "forming/wrinkle_area_fraction",
        "forming/punch_force",
        "forming/holder_force",
        "forming/max_draw_in",
        "forming/max_fibre_strain",
    ),
    look=looks(blank="weave_glass", dome_a="tool_dark", dome_b="tool_dark", neck="tool_dark"),
    model=COMPOSITES_MODEL,
    runner=_forming,
    extension="frontier-nedo-industrial",
    web=FORMING_WEB,
)


def examples() -> list[ExampleSpec]:
    """The examples of ``frontier-nedo-industrial`` (the ``frontier.examples`` entry point)."""
    return [ORING_SEAL, COMPOSITE_FORMING]
