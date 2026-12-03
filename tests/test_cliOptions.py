"""``drpQa.py``'s subcommands spell an option one way: the conventions of ``AGENTS.md``, read from their parsers.

The parsers are read as source, not built, so ``fiberNorms`` is checked too (its module imports the
stack) and these run with pytest alone. `pfs.drp.qa.cli` and `pfs.drp.qa.utils.cliOptions` import only the
standard library, and are loaded from their files.
"""

import argparse
import ast
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / "python"


def load(name: str):
    """Return a module of the package, loaded from its file without importing the package."""
    spec = importlib.util.spec_from_file_location(name, PYTHON / f"{name.replace('.', '/')}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cli = load("pfs.drp.qa.cli")
cliOptions = load("pfs.drp.qa.utils.cliOptions")

SHARED_MODULE = "pfs.drp.qa.utils.cliOptions"

#: The short spelling of each option that has one, wherever it is taken.
SHORT = {"--butler": "-b", "--collection": "-c", "--input": "-i", "--output": "-o", "--jobs": "-j"}

#: Spellings no subcommand takes: each is another option's meaning, spelled as it was before.
NOT_SPELLINGS = {
    "--host": "--qadb-host or --opdb-host",
    "--port": "--qadb-port or --opdb-port",
    "--user": "--qadb-user or --opdb-user",
    "--dbname": "--qadb-dbname or --opdb-dbname",
    "--butler-config": "--butler",
    "--inputs": "--input",
    "--out": "--output",
    "--arm": "--arms",
    "--spectrograph": "--spectrographs",
    "--stage": "--stages",
    "--only": "--stages",
}

#: The modules in which ``--visit`` is defined: `markFailed` takes exactly one visit. Elsewhere it is ``--visits``.
ONE_VISIT = {"pfs.drp.qa.qadb.cli"}


def optionsOf(source: str) -> list[tuple[str, ...]]:
    """Return the option strings of each ``add_argument`` call in a module's source."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
            continue
        if node.func.attr != "add_argument":
            continue
        names = tuple(
            arg.value
            for arg in node.args
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.startswith("-")
        )
        if names:
            found.append(names)
    return found


def callFaults(module: str, source: str) -> list[str]:
    """Return what a module's parsers break of the conventions that are not a matter of an option's name."""
    out = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        name = getattr(node.func, "attr", getattr(node.func, "id", ""))
        keywords = {keyword.arg: keyword.value for keyword in node.keywords}
        words = [
            arg.value for arg in node.args if isinstance(arg, ast.Constant) and isinstance(arg.value, str)
        ]
        if name in ("ArgumentParser", "_Parser"):
            abbreviations = keywords.get("allow_abbrev")
            if not (isinstance(abbreviations, ast.Constant) and abbreviations.value is False):
                out.append(f"{module}: line {node.lineno}: a parser takes allow_abbrev=False")
        if name != "add_argument":
            continue
        if "--dry-run" in words:
            action = keywords.get("action")
            if not (isinstance(action, ast.Constant) and action.value == "store_true"):
                out.append(f"{module}: --dry-run is a flag")
        choices = keywords.get("choices")
        named = choices.elts if isinstance(choices, ast.List | ast.Tuple) else []
        if "run" in [item.value for item in named if isinstance(item, ast.Constant)]:
            out.append(f"{module}: a step is not named run")
    return out


def faults(module: str, options: list[tuple[str, ...]], shared: set[str]) -> list[str]:
    """Return what a subcommand module's options break of the conventions, one line each."""
    out = []
    for names in options:
        for name in names:
            if name in NOT_SPELLINGS:
                out.append(f"{module}: {name} is spelled {NOT_SPELLINGS[name]}")
            if name in shared and module != SHARED_MODULE:
                out.append(f"{module}: {name} is shared: take it from cliOptions")
            if name in SHORT and names != (SHORT[name], name):
                out.append(f"{module}: {name} is spelled {SHORT[name]}/{name}, not {'/'.join(names)}")
            if name in SHORT.values() and names[-1] not in SHORT:
                out.append(f"{module}: {name} is the short spelling of another option, not of {names[-1]}")
        if "--visit" in names and module not in ONE_VISIT:
            out.append(f"{module}: --visit is one visit; several are --visits")
    return out


def sources() -> dict[str, str]:
    """Return the source of every subcommand's module, and of the shared options, by module name."""
    modules = {module for module, _, _ in cli.COMMANDS.values()} | {SHARED_MODULE}
    return {name: (PYTHON / f"{name.replace('.', '/')}.py").read_text() for name in sorted(modules)}


def sharedOptions() -> set[str]:
    """Return the long options `pfs.drp.qa.utils.cliOptions` defines."""
    return {name for names in optionsOf(sources()[SHARED_MODULE]) for name in names if name.startswith("--")}


def testEverySubcommandKeepsTheConventions():
    shared = sharedOptions()
    assert {"--butler", "--qadb-host", "--opdb-host", "--input", "--arms", "--visit-range"} <= shared
    found = [
        fault for module, source in sources().items() for fault in faults(module, optionsOf(source), shared)
    ]
    found += [fault for module, source in sources().items() for fault in callFaults(module, source)]
    assert found == []


def testEverySubcommandIsRead():
    """The check sees options in each module: one that built its parser another way would pass unread."""
    for module, source in sources().items():
        assert optionsOf(source), module


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ('parser.add_argument("--host")', "--host is spelled --qadb-host or --opdb-host"),
        ('parser.add_argument("--butler")', "--butler is spelled -b/--butler"),
        ('parser.add_argument("-b", "--butler")', "--butler is shared: take it from cliOptions"),
        ('parser.add_argument("-o", "--output-run")', "-o is the short spelling of another option"),
        ('parser.add_argument("--visit", type=int)', "--visit is one visit"),
        ('group.add_argument("--visit-range", nargs=2)', "--visit-range is shared"),
    ],
)
def testTheCheckSeesAFault(line, message):
    """Negative control: each rule flags a parser that breaks it."""
    found = faults("some.module", optionsOf(line), sharedOptions())
    assert any(message in fault for fault in found), found
    # ... and passes the same option spelled as the conventions have it.
    assert faults("some.module", optionsOf('parser.add_argument("-j", "--jobs")'), sharedOptions()) == []


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("parser = argparse.ArgumentParser(description='x')", "a parser takes allow_abbrev=False"),
        ("parser = _Parser(allow_abbrev=True)", "a parser takes allow_abbrev=False"),
        ('parser.add_argument("--dry-run", metavar="DIR", default=None)', "--dry-run is a flag"),
        ('parser.add_argument("command", choices=["run", "report"])', "a step is not named run"),
    ],
)
def testTheCheckSeesAParserFault(line, message):
    """Negative control: each rule on the parsers themselves flags a call that breaks it."""
    assert any(message in fault for fault in callFaults("some.module", line))
    # ... and passes the same calls made as the conventions have them.
    kept = (
        "parser = argparse.ArgumentParser(allow_abbrev=False)\n"
        'parser.add_argument("--dry-run", action="store_true")\n'
        'parser.add_argument("command", choices=["measure", "report"])\n'
    )
    assert callFaults("some.module", kept) == []


def testAnAbbreviationIsNotAnOption():
    """An old spelling is not read as the start of a new one: ``--arm`` is not ``--arms``."""
    made = argparse.ArgumentParser(allow_abbrev=False)
    cliOptions.addArms(made)
    with pytest.raises(SystemExit):
        made.parse_args(["--arm", "b"])
    # Negative control: a parser that takes abbreviations does read it so.
    loose = argparse.ArgumentParser()
    cliOptions.addArms(loose)
    assert loose.parse_args(["--arm", "b"]).arms == ["b"]


def testTheTableListsEverySubcommand():
    """The table in ``cli.py``'s docstring has a row for each entry of ``COMMANDS``."""
    for name in cli.COMMANDS:
        assert f"\n``{' '.join(name)}``" in cli.__doc__, name


@pytest.fixture
def parser():
    made = argparse.ArgumentParser(prog="drpQa.py probe", allow_abbrev=False)
    cliOptions.addArms(made)
    cliOptions.addInput(made)
    cliOptions.addVisitRange(made, repeat=True)
    cliOptions.addStages(made, ("load", "judge"))
    return made


def testWordsAreTakenApartOrJoined(parser):
    assert parser.parse_args(["--arms", "brn"]).arms == ["b", "r", "n"]
    assert parser.parse_args(["--arms", "b", "r", "n"]).arms == ["b", "r", "n"]
    assert parser.parse_args(["-i", "u/me/a,PFS/defaults"]).inputs == ["u/me/a", "PFS/defaults"]
    assert parser.parse_args(["--input", "u/me/a", "PFS/defaults"]).inputs == ["u/me/a", "PFS/defaults"]
    assert parser.parse_args([]).inputs == ["PFS/defaults"] and parser.parse_args([]).arms is None
    # Given again, the inputs are replaced and the stages added to.
    assert parser.parse_args(["-i", "a", "-i", "b"]).inputs == ["b"]
    assert parser.parse_args(["--stages", "load", "--stages", "judge"]).stages == ["load", "judge"]
    assert parser.parse_args(["--stages", "load,judge"]).stages == ["load", "judge"]


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--arms", "bx"], "argument --arms: invalid choice: 'x'"),
        (["--stages", "load", "values"], "argument --stages: invalid choice: 'values'"),
        (["--stages", ","], "argument --stages: expected at least one argument"),
        (["--visit-range", "9", "1"], "the range ends before it starts"),
        (["--visit-range", "9"], "expected 2 arguments"),
    ],
)
def testBadWordsAndRangesAreArgumentErrors(parser, capsys, arguments, message):
    with pytest.raises(SystemExit) as error:
        parser.parse_args(arguments)
    assert error.value.code == 2 and message in capsys.readouterr().err


def testVisitRanges(parser):
    args = parser.parse_args(["--visit-range", "1", "5", "--visit-range", "9", "9"])
    assert args.visit_range == [(1, 5), (9, 9)]
    assert parser.parse_args([]).visit_range is None
    one = argparse.ArgumentParser()
    cliOptions.addVisitRange(one)
    assert one.parse_args(["--visit-range", "1", "5"]).visit_range == (1, 5)


def testDatabaseOptions():
    made = argparse.ArgumentParser()
    cliOptions.addQadb(made)
    cliOptions.addOpdb(made, host=None)
    args = made.parse_args([])
    assert (args.qadb_host, args.qadb_port, args.qadb_user, args.qadb_dbname) == (
        "pfsa-db",
        5436,
        "pfs",
        "qadb",
    )
    assert (args.opdb_host, args.opdb_port, args.opdb_user, args.opdb_dbname) == (
        None,
        5432,
        "public_user",
        "opdb",
    )
    needed = argparse.ArgumentParser()
    cliOptions.addOpdb(needed, required=True)
    with pytest.raises(SystemExit):
        needed.parse_args([])


def testTheButlerDefaultIsWrittenOnce():
    """Every command defaults to the same Butler repository, and the path is in one place in the package."""
    assert cliOptions.BUTLER == "/work/datastore"
    made = argparse.ArgumentParser()
    cliOptions.addButler(made)
    assert made.parse_args([]).butler == cliOptions.BUTLER
    written = sorted(
        str(path.relative_to(PYTHON))
        for path in PYTHON.rglob("*.py")
        if cliOptions.BUTLER in path.read_text()
    )
    assert written == ["pfs/drp/qa/utils/cliOptions.py"]
