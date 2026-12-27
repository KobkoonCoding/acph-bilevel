"""Download the public code of Ehrhardt and Roberts (J. Math. Imaging Vision 63 (2021), 580-600) with their version of DFO-LS and prepare it.
usage: python code/fetch_dfols.py [FOLDER]     (default: external/inexact_dfo_bilevel_learning in the main folder)

Source: https://github.com/lindonroberts/inexact_dfo_bilevel_learning, commit 184889a of 17 February 2021, the last one on the page
when this script was written. Licence: GNU GPL, version 3 (file LICENSE and headers of the DFO-LS files). It is not part of this package.

Two changes are made, both in a copy of the folder src/solvers:
1. The copy is called src/solvers_dfo, because `solvers` is also the name of our solvers.py.
2. The names np.int, np.float and np.bool, which newer numpy versions do not have, become int, float and bool. This is what these
   names meant, so the results do not change."""
import io, os, re, sys, urllib.request, zipfile

COMMIT = "184889aed1bf65b854b13baab64b8040708a06a5"
URL = "https://github.com/lindonroberts/inexact_dfo_bilevel_learning/archive/%s.zip" % COMMIT
HERE = os.path.dirname(os.path.abspath(__file__))
ALIAS = re.compile(r"\bnp\.(int|float|bool)\b(?!_)")


def modern(text):
    """Replace the removed numpy names. np.int64, np.float64, np.bool_ and similar names are not touched."""
    return ALIAS.sub(r"\1", text)


def unpack(data, folder):
    """Write LICENSE, README.md and src/ of the archive, and the changed copy src/solvers_dfo."""
    root, n = os.path.realpath(folder), 0
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for info in z.infolist():
            name = info.filename.partition("/")[2]  # without the top folder of the archive
            if info.is_dir() or not (name in ("LICENSE", "README.md") or name.startswith("src/")):
                continue
            raw = z.read(info)
            out = {name: raw}
            if name.startswith("src/solvers/"):
                copy = "src/solvers_dfo/" + name[len("src/solvers/"):]
                text = raw.decode("utf-8") if name.endswith(".py") else None
                out[copy] = raw if text is None else modern(text).encode("utf-8")
                n += text is not None and modern(text) != text
            for rel, content in out.items():
                path = os.path.realpath(os.path.join(root, rel))
                if os.path.commonpath([root, path]) != root:
                    raise SystemExit("unsafe path in the archive: " + rel)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "wb") as f:
                    f.write(content)
    if not os.path.exists(os.path.join(root, "src", "solvers_dfo", "dfols", "solver.py")):
        raise SystemExit("the archive does not have the expected files")
    print("DFO-LS code in %s, numpy names changed in %d files" % (os.path.join(root, "src"), n))


if __name__ == "__main__":
    with urllib.request.urlopen(URL, timeout=300) as r:
        archive = r.read()
    unpack(archive, sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "external", "inexact_dfo_bilevel_learning"))
