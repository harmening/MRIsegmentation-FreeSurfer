"""Steps of the command line that need no FreeSurfer output."""

from mrisegmentation.freesurfer import __main__ as cli


def test_subject_links_point_into_the_subject_and_leave_it_unchanged(tmp_path):
    subject, fsaverage = tmp_path / "sub01", tmp_path / "fsaverage"
    for folder, names in ((subject, cli.SUBJECT_FILES), (fsaverage, cli.FSAVERAGE_FILES)):
        for name in names:
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            (folder / name).write_text(name)
    before = sorted(p.relative_to(subject) for p in subject.rglob("*"))
    subjects = tmp_path / "work" / "subjects"
    argv = ["subject-links", "--subject-dir", str(subject), "--name", "sub01"]
    argv += ["--fsaverage-dir", str(fsaverage), "--out-dir", str(subjects)]
    for _ in range(2):
        cli.main(argv)
    for folder, linked, names in (
        (subject, subjects / "sub01", cli.SUBJECT_FILES),
        (fsaverage, subjects / "fsaverage", cli.FSAVERAGE_FILES),
    ):
        for name in names:
            assert (linked / name).is_symlink()
            assert (linked / name).resolve() == (folder / name).resolve()
    assert (subjects / "sub01" / "label").is_dir()
    assert not any((subjects / "sub01" / "label").iterdir())
    assert sorted(p.relative_to(subject) for p in subject.rglob("*")) == before
