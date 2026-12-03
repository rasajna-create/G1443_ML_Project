"""Strict, server-derived input schema. Users give only physically meaningful inputs; derived fields
(cell volume, number of elements, atom counts, working-ion fractions) are computed on the server."""
import math
from enum import Enum
from typing import Dict, Optional
from pydantic import BaseModel, Field, field_validator, model_validator
from pymatgen.core import Element

class Ion(str, Enum):
    Li = "Li"; Na = "Na"; K = "K"; Mg = "Mg"; Ca = "Ca"; Zn = "Zn"; Al = "Al"; Y = "Y"
class CrystalSystem(str, Enum):
    triclinic = "triclinic"; monoclinic = "monoclinic"; orthorhombic = "orthorhombic"; tetragonal = "tetragonal"
    trigonal = "trigonal"; hexagonal = "hexagonal"; cubic = "cubic"
SG_RANGES = {"triclinic": (1, 2), "monoclinic": (3, 15), "orthorhombic": (16, 74), "tetragonal": (75, 142),
             "trigonal": (143, 167), "hexagonal": (168, 194), "cubic": (195, 230)}
MAX_ELEMENTS = 8
MAX_BATCH = 100

class DFT(BaseModel):
    """DFT outputs. Supplying all of them routes the request to the 'full' model."""
    computed_for_ion: Ion
    energy_above_hull_charged: float = Field(ge=0, le=7)
    energy_above_hull_discharged: float = Field(ge=0, le=7)
    electrode_energy: float = Field(ge=-1500, le=0)
    electrode_correction: float = Field(ge=-200, le=1)
    max_volume_change: float = Field(ge=0, le=300)

class Material(BaseModel):
    working_ion: Ion
    framework_composition: Dict[str, float] = Field(description="element -> atoms per formula unit of the host, e.g. {'Mn': 1, 'O': 2}")
    ion_per_fu_discharged: float = Field(gt=0, le=20, description="working-ion atoms per formula unit, discharged state")
    ion_per_fu_charged: float = Field(0.0, ge=0, le=20)
    space_group_number: int = Field(ge=1, le=230)
    crystal_system: CrystalSystem
    lattice_a: float = Field(gt=0, lt=100); lattice_b: float = Field(gt=0, lt=100); lattice_c: float = Field(gt=0, lt=100)
    lattice_alpha: float = Field(gt=0, lt=180); lattice_beta: float = Field(gt=0, lt=180); lattice_gamma: float = Field(gt=0, lt=180)
    dft: Optional[DFT] = None

    @field_validator("framework_composition")
    @classmethod
    def _comp(cls, v):
        if not v or len(v) > MAX_ELEMENTS: raise ValueError(f"composition needs 1..{MAX_ELEMENTS} elements")
        for el, n in v.items():
            try: Element(el)
            except Exception: raise ValueError(f"unknown element symbol {el!r}")
            if not (0 < n <= 100): raise ValueError(f"amount of {el} must be in (0, 100]")
        return v
    @model_validator(mode="after")
    def _consistency(self):
        lo, hi = SG_RANGES[self.crystal_system.value]
        if not lo <= self.space_group_number <= hi:
            raise ValueError(f"space group {self.space_group_number} is not {self.crystal_system.value} (valid range {lo}-{hi})")
        a, b, c = (math.radians(x) for x in (self.lattice_alpha, self.lattice_beta, self.lattice_gamma))
        if 1 - math.cos(a)**2 - math.cos(b)**2 - math.cos(c)**2 + 2*math.cos(a)*math.cos(b)*math.cos(c) <= 0:
            raise ValueError("lattice angles do not form a valid cell (volume would be zero)")
        return self

class Batch(BaseModel):
    items: list[Material] = Field(min_length=1, max_length=MAX_BATCH)
