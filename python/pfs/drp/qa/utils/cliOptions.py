"""The options ``drpQa.py``'s subcommands share: one spelling for each meaning.

A subcommand takes an option that another also takes from here, so the two read alike on the
command line and in ``--help``; what only one subcommand takes stays in its own parser. The
spellings are listed in ``AGENTS.md`` (*Command-line conventions*), and ``tests/test_cliOptions.py``
reads every subcommand's parser for a spelling that is not one of them.

Only the standard library is imported: ``normalValues``, ``judge`` and ``verdicts`` run without the stack.
"""

import argparse

__all__ = [
    "ARMS",
    "BUTLER",
    "VisitRange",
    "Words",
    "addArms",
    "addButler",
    "addInput",
    "addOpdb",
    "addQadb",
    "addStages",
    "addVisitRange",
]

#: The Butler repository every command reads unless it is given another: the processing hosts'. The path is
#: written here and nowhere else in the package.
BUTLER = "/work/datastore"

#: The arms, as ``--arms`` takes them.
ARMS = ("b", "r", "m", "n")


class Words(argparse.Action):
    """Store the words of an option that takes several, given apart or joined by commas.

    ``--stages load,judge`` and ``--stages load judge`` are the same.

    Parameters
    ----------
    allowed : sequence of `str`, optional
        The words the option takes; another is an argument error.
    letters : `bool`, optional
        Each letter is a word, so ``brn`` is ``b r n``. Default is `False`.
    extend : `bool`, optional
        An option given again adds to what it was given before; by default it replaces it.
    **kwargs
        As for `argparse.Action`; ``nargs`` is ``"+"``.
    """

    def __init__(self, option_strings, dest, allowed=None, letters=False, extend=False, nargs=None, **kwargs):
        super().__init__(option_strings, dest, nargs="+", **kwargs)
        self.allowed = tuple(allowed) if allowed else None
        self.letters = letters
        self.extend = extend

    def __call__(self, parser, namespace, values, option_string=None):
        words = [word for value in values for word in value.split(",") if word]
        if self.letters:
            words = [letter for word in words for letter in word]
        if not words:
            parser.error(f"argument {option_string}: expected at least one argument")
        unknown = [word for word in words if self.allowed and word not in self.allowed]
        if unknown:
            parser.error(
                f"argument {option_string}: invalid choice: {' '.join(unknown)!r}"
                f" (choose from {', '.join(self.allowed)})"
            )
        if self.extend:
            words = [*(getattr(namespace, self.dest, None) or []), *words]
        setattr(namespace, self.dest, words)


class VisitRange(argparse.Action):
    """Store ``--visit-range FIRST LAST`` as ``(first, last)``, inclusive; a range that ends before it starts is an error.

    Parameters
    ----------
    repeat : `bool`, optional
        The option may be given several times, and a list of ranges is stored. Default is `False`.
    **kwargs
        As for `argparse.Action`; ``nargs`` is 2 and ``type`` is `int`.
    """

    def __init__(self, option_strings, dest, repeat=False, nargs=None, type=None, **kwargs):
        super().__init__(option_strings, dest, nargs=2, type=int, **kwargs)
        self.repeat = repeat

    def __call__(self, parser, namespace, values, option_string=None):
        first, last = values
        if last < first:
            parser.error(f"argument {option_string}: {first} {last}: the range ends before it starts")
        if self.repeat:
            setattr(namespace, self.dest, [*(getattr(namespace, self.dest, None) or []), (first, last)])
        else:
            setattr(namespace, self.dest, (first, last))


def addButler(parser) -> None:
    """Add ``-b/--butler``: the Butler repository."""
    parser.add_argument(
        "-b", "--butler", default=BUTLER, metavar="PATH", help=f"Butler repository (default {BUTLER})"
    )


def addQadb(parser, write: bool = True) -> None:
    """Add ``--qadb-host``, ``--qadb-port``, ``--qadb-user`` and ``--qadb-dbname``.

    Parameters
    ----------
    parser : `argparse.ArgumentParser`
        The parser, or a group of it.
    write : `bool`, optional
        The subcommand writes to qadb, so the user must be allowed to. Default is `True`.
    """
    user = "qadb user; must be allowed to write" if write else "qadb user; reading suffices"
    parser.add_argument("--qadb-host", default="pfsa-db", help="qadb host (default pfsa-db)")
    parser.add_argument("--qadb-port", type=int, default=5436, help="qadb port (default 5436)")
    parser.add_argument("--qadb-user", default="pfs", help=f"{user} (default pfs)")
    parser.add_argument("--qadb-dbname", default="qadb", help="qadb database name (default qadb)")


def addOpdb(parser, host: str | None = "pfsa-db", use: str = "opdb host", required: bool = False) -> None:
    """Add ``--opdb-host``, ``--opdb-port``, ``--opdb-user`` and ``--opdb-dbname``.

    Parameters
    ----------
    parser : `argparse.ArgumentParser`
        The parser, or a group of it.
    host : `str`, optional
        The default host; `None` where the subcommand reads the opdb only when it is given one.
    use : `str`, optional
        The help for ``--opdb-host``: what the subcommand reads from the opdb.
    required : `bool`, optional
        The subcommand cannot run without ``--opdb-host``. Default is `False`.
    """
    default = "" if required or host is None else f" (default {host})"
    parser.add_argument(
        "--opdb-host", default=None if required else host, required=required, help=f"{use}{default}"
    )
    parser.add_argument("--opdb-port", type=int, default=5432, help="opdb port (default 5432)")
    parser.add_argument(
        "--opdb-user", default="public_user", help="opdb user; reading suffices (default public_user)"
    )
    parser.add_argument("--opdb-dbname", default="opdb", help="opdb database name (default opdb)")


def addInput(parser, use: str = "the input collections", required: bool = False) -> None:
    """Add ``-i/--input``: the input collections, stored as ``inputs``.

    Parameters
    ----------
    parser : `argparse.ArgumentParser`
        The parser, or a group of it.
    use : `str`, optional
        The help: what the subcommand reads from them.
    required : `bool`, optional
        The subcommand has no default for them; otherwise it is ``PFS/defaults``.
    """
    parser.add_argument(
        "-i",
        "--input",
        dest="inputs",
        action=Words,
        required=required,
        default=None if required else ["PFS/defaults"],
        metavar="COLLECTION",
        help=use if required else f"{use} (default PFS/defaults)",
    )


def addArms(parser, use: str = "only these arms") -> None:
    """Add ``--arms``: arms given apart or together (``b r n`` or ``brn``)."""
    parser.add_argument(
        "--arms", action=Words, allowed=ARMS, letters=True, default=None, metavar="ARM", help=use
    )


def addStages(parser, stages, use: str = "run only these stages") -> None:
    """Add ``--stages``: some of a subcommand's stages, stored as ``stages`` (empty for all of them).

    Parameters
    ----------
    parser : `argparse.ArgumentParser`
        The parser, or a group of it.
    stages : sequence of `str`
        The subcommand's stages, in order.
    use : `str`, optional
        The help: what choosing stages is for.
    """
    parser.add_argument(
        "--stages",
        action=Words,
        allowed=stages,
        extend=True,
        default=[],
        metavar="STAGE",
        help=f"{use} ({', '.join(stages)}; default: all)",
    )


def addVisitRange(parser, use: str = "a visit range", repeat: bool = False, required: bool = False) -> None:
    """Add ``--visit-range FIRST LAST``: an inclusive range of visits, stored as ``visit_range``.

    Parameters
    ----------
    parser : `argparse.ArgumentParser`
        The parser, or a group of it.
    use : `str`, optional
        The help: what the subcommand does with the visits.
    repeat : `bool`, optional
        The subcommand takes several ranges: a list of them is stored. Default is `False`.
    required : `bool`, optional
        The subcommand cannot run without one. Default is `False`.
    """
    parser.add_argument(
        "--visit-range",
        action=VisitRange,
        repeat=repeat,
        required=required,
        metavar=("FIRST", "LAST"),
        help=use + ("; repeat it for several" if repeat else ""),
    )
