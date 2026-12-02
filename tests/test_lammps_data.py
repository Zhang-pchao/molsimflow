from pathlib import Path

import numpy as np
import pytest

from molsimflow.io.lammps_data import convert_extxyz_to_lammps_atomic_data


def test_extxyz_to_lammps_atomic_data(tmp_path: Path):
    xyz = tmp_path / "model.xyz"
    xyz.write_text(
        "\n".join(
            [
                "2",
                'pbc="T T T" lattice="10 0 0 0 20 0 0 0 30" properties=species:S:1:pos:R:3',
                "H 1 2 3",
                "O 4 5 6",
                "",
            ]
        ),
        encoding="utf-8",
    )
    output = convert_extxyz_to_lammps_atomic_data(xyz, tmp_path / "model_atomic.data")
    text = output.read_text(encoding="utf-8")
    assert "2 atoms" in text
    assert "0.00000000  10.00000000 xlo xhi" in text
    assert "#    H" in text


from molsimflow.io import lammps_data
from molsimflow.io.lammps_data import (
    read_lammps_atomic_data,
    convert_lammps_atomic_data_to_dump,
)
from molsimflow.io.lammps_dump import iter_lammps_dump_records
from molsimflow.structure.molecular_relocation import _parse_lammps_atomic_data


def atomic_snapshot(tmp_path, *, rows=None, style="atomic", header="snapshot, timestep = 23"):
    path = tmp_path / "snapshot.data"
    rows = rows or ["30 8 2 3 4 1 0 -1 # last", "10 7 1 2 3 0 0 0 # first"]
    path.write_text(
        header + "\n\n2 atoms\n8 atom types\n"
        "-5 5 xlo xhi\n-6 6 ylo yhi\n-7 7 zlo zhi\n\n"
        + ("Atoms # " + style if style else "Atoms") + "\n\n"
        + "\n".join(rows) + "\n\nVelocities\n\n10 1 2 3\n30 4 5 6\n"
    )
    return path


def test_atomic_reader_preserves_identity_images_and_editor_metadata(tmp_path):
    source = atomic_snapshot(tmp_path, style="atomic/kk")
    actual = read_lammps_atomic_data(source, expected_atoms=2)
    legacy = _parse_lammps_atomic_data(source)
    assert actual.lines == legacy.lines == tuple(source.read_text().splitlines())
    assert actual.atom_line_by_id == legacy.atom_line_by_id
    assert actual.atom_fields_by_id == legacy.atom_fields_by_id
    assert actual.atom_comments_by_id[10] == "# first"
    np.testing.assert_array_equal(actual.atom_ids, [10, 30])
    np.testing.assert_array_equal(actual.atom_types, [7, 8])
    np.testing.assert_array_equal(actual.image_flags, [[0, 0, 0], [1, 0, -1]])
    np.testing.assert_array_equal(actual.coordinates, legacy.coordinates)
    np.testing.assert_array_equal(actual.bounds, legacy.bounds)


def test_unlabelled_atomic_data_requires_explicit_format(tmp_path):
    source = atomic_snapshot(tmp_path, style="")
    with pytest.raises(ValueError, match="explicit atom_style"):
        read_lammps_atomic_data(source)
    assert len(read_lammps_atomic_data(source, atom_style="atomic").atom_ids) == 2


@pytest.mark.parametrize("old,new,match", [
    ("# atomic", "# charge", "atom_style"),
    ("# atomic", "# non-atomic", "atom_style"),
    ("Atoms # atomic", "AtomsExtra", "Atoms section"),
    ("-5 5 xlo xhi", "-5 5 xlo xhi\n1 0 0 xy xz yz # tilt", "triclinic"),
    ("-5 5 xlo xhi", "-5 inf xlo xhi", "bounds"),
    ("-5 5 xlo xhi", "5 -5 xlo xhi", "bounds"),
    ("-5 5 xlo xhi", "-5 5 ylo yhi", "ordered"),
    ("2 atoms", "2 atoms\n2 atoms", "atom count"),
    ("2 atoms", "3 atoms", "before all atom"),
    ("2 atoms", "1 atoms", "more rows"),
    ("30 8 2 3 4", "30 8 nan 3 4", "finite"),
    ("30 8 2 3 4", "10 8 2 3 4", "unique"),
    ("30 8 2 3 4", "-30 8 2 3 4", "positive"),
    ("30 8 2 3 4", "30 0 2 3 4", "positive"),
    ("30 8 2 3 4 1 0 -1", "30 8 2 3 4", "image flags"),
    ("30 8 2 3 4 1 0 -1", "30 8 2 3", "5 or 8"),
])
def test_atomic_reader_rejects_ambiguous_or_invalid_input(tmp_path, old, new, match):
    source = atomic_snapshot(tmp_path)
    source.write_text(source.read_text().replace(old, new))
    with pytest.raises(ValueError, match=match):
        read_lammps_atomic_data(source)


def test_strict_reader_does_not_change_legacy_nonfinite_parse_policy(tmp_path):
    source = atomic_snapshot(tmp_path)
    source.write_text(source.read_text().replace("30 8 2 3 4", "30 8 nan 3 4"))
    assert np.isnan(_parse_lammps_atomic_data(source).coordinates[1, 0])
    with pytest.raises(ValueError, match="finite"):
        read_lammps_atomic_data(source)


def test_converter_preserves_rows_and_explicit_nonperiodic_boundaries(tmp_path):
    source = atomic_snapshot(tmp_path)
    output = tmp_path / "converted.dump"
    assert convert_lammps_atomic_data_to_dump(
        source, output, timestep=23, boundary=("pp", "ff", "sm"), expected_atoms=2
    ) == output
    frame, = iter_lammps_dump_records(output)
    assert frame.timestep == 23
    assert frame.box_header == "ITEM: BOX BOUNDS pp ff sm"
    assert frame.atom_fields == ("id", "type", "x", "y", "z", "ix", "iy", "iz")
    assert frame.atom_rows == (("10","7","1","2","3","0","0","0"),
                               ("30","8","2","3","4","1","0","-1"))


def test_converter_without_image_flags_or_recorded_clock(tmp_path):
    source = atomic_snapshot(tmp_path, rows=["4 2 1 2 3", "2 1 4 5 6"], header="custom data")
    output = tmp_path / "one.dump"
    convert_lammps_atomic_data_to_dump(source, output, timestep=0, boundary=("ff",)*3)
    frame, = iter_lammps_dump_records(output)
    assert frame.atom_fields == ("id","type","x","y","z")
    assert [r[0] for r in frame.atom_rows] == ["2","4"]


@pytest.mark.parametrize("kwargs,match", [
    ({"timestep":22}, "timestep differs"),
    ({"timestep":True}, "nonnegative integer"),
    ({"timestep":1.5}, "nonnegative integer"),
    ({"timestep":-1}, "nonnegative integer"),
    ({"expected_atoms":3}, "expected_atoms"),
    ({"expected_atoms":True}, "positive integer"),
    ({"boundary":("pp","fp","pp")}, "boundary"),
    ({"boundary":("pp",)*2}, "boundary"),
    ({"atom_style":"full"}, "atom_style"),
])
def test_converter_rejects_invalid_contract_before_publication(tmp_path, kwargs, match):
    source = atomic_snapshot(tmp_path)
    output = tmp_path / "never.dump"
    options=dict(timestep=23,boundary=("pp",)*3)
    options.update(kwargs)
    with pytest.raises(ValueError,match=match):
        convert_lammps_atomic_data_to_dump(source,output,**options)
    assert not output.exists()


def test_converter_preserves_existing_output_and_input(tmp_path):
    source=atomic_snapshot(tmp_path)
    original=source.read_bytes()
    output=tmp_path/"existing.dump"
    output.write_text("accepted")
    with pytest.raises(FileExistsError):
        convert_lammps_atomic_data_to_dump(source,output,timestep=23,boundary=("pp",)*3)
    with pytest.raises(ValueError,match="overwrite input"):
        convert_lammps_atomic_data_to_dump(source,source,timestep=23,boundary=("pp",)*3)
    assert output.read_text()=="accepted" and source.read_bytes()==original


@pytest.mark.parametrize("mutation", ["source", "destination"])
def test_converter_checks_source_and_destination_at_publication(tmp_path, monkeypatch, mutation):
    source=atomic_snapshot(tmp_path)
    output=tmp_path/"converted.dump"
    writer=lammps_data.write_lammps_dump_frame
    def intercept(handle,frame):
        writer(handle,frame)
        if mutation=="source":
            source.write_text(source.read_text()+"# changed\n")
        else:
            output.write_text("concurrent writer")
    monkeypatch.setattr(lammps_data,"write_lammps_dump_frame",intercept)
    with pytest.raises(ValueError if mutation=="source" else FileExistsError):
        convert_lammps_atomic_data_to_dump(source,output,timestep=23,boundary=("pp",)*3)
    if mutation=="source":assert not output.exists()
    else:assert output.read_text()=="concurrent writer"
    assert not list(tmp_path.glob(".*.tmp"))
