import pytest
from pydantic import ValidationError
from api.schema import Material
BASE = dict(working_ion="Mg", framework_composition={"Mn": 1, "O": 2}, ion_per_fu_discharged=1, space_group_number=62, crystal_system="orthorhombic",
            lattice_a=5.0, lattice_b=6.0, lattice_c=7.0, lattice_alpha=90, lattice_beta=90, lattice_gamma=90)
def ok(**kw): return Material(**{**BASE, **kw})
def test_valid(): assert ok().space_group_number == 62
def test_fractional_space_group_rejected():          # the 156.469904 bug
    with pytest.raises(ValidationError): ok(space_group_number=156.469904)
def test_space_group_out_of_range():
    with pytest.raises(ValidationError): ok(space_group_number=231)
def test_crystal_system_must_match_space_group():
    with pytest.raises(ValidationError): ok(crystal_system="cubic")
def test_unknown_element(): 
    with pytest.raises(ValidationError): ok(framework_composition={"Xx": 1})
def test_too_many_elements():
    with pytest.raises(ValidationError): ok(framework_composition={e: 1 for e in ["H","He","Li","Be","B","C","N","O","F"]})
def test_negative_lattice():
    with pytest.raises(ValidationError): ok(lattice_a=-1)
def test_degenerate_cell():
    with pytest.raises(ValidationError): ok(lattice_alpha=179, lattice_beta=179, lattice_gamma=179)
def test_bad_ion():
    with pytest.raises(ValidationError): ok(working_ion="Fe")
