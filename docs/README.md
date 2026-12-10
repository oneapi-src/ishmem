## Intel® SHMEM Documentation

The Intel® SHMEM documentation uses reStructuredText (rST) lightweight markup
with the Sphinx documentation generator.

To add a new topic, create a new .rst file in the source folder and add it to
the TOC (index.rst).

To get started with Sphinx, Read the Docs, and rST syntax please refer to:
    https://docs.readthedocs.io/en/latest/index.html
    http://docutils.sourceforge.net/docs/user/rst/quickref.html

`docs/ibgda` holds the IBGDA (GPU-initiated communication) design and tuning
notes in Markdown. Those are developer documentation, outside the Sphinx build,
and are not part of the programming guide.

### Requirements to generate the documentation:

1.  Python 3.12 or newer and the `pip` package manager.
    The Sphinx release pinned in `requirements.txt` requires Python 3.12.
2.  Only Linux operating systems are currently supported.
3.  Install the pinned dependencies, from the repository root:
```
    pip install -r docs/requirements.txt
```
4.  Generate documentation using the steps below.

### To generate and view the documentation locally:

1.  Install dependencies (see [Requirements](#requirements-to-generate-the-documentation) above).
2.  Go to the `docs/programming-guide` directory.
3.  Optionally run `make clean` to remove any pre-existing files.
4.  Run `make html`.
5.  Open the `build/html/index.html` file with your favorite browser.

### To change the documentation dependencies:

`requirements.txt` is generated, not hand written.
It pins an exact version of every package, transitive ones included, so that
the documentation builds the same way today and a year from now.
`requirements.in` holds the short list of packages we actually use, and
[pip-compile](https://pip-tools.readthedocs.io/) resolves that list into the
pinned file.

To add, remove, or constrain a package, edit `requirements.in` and regenerate:

```
    pip install pip-tools
    cd docs
    pip-compile --strip-extras requirements.in
```

Commit both files together.
To pick up newer versions without changing the package list, add `--upgrade`
to the `pip-compile` command, but note that Dependabot already proposes those
updates on its own.

### Style and text editor guidelines:

1.  Whenever possible, please maintain only a single sentence per line.
2.  Please set your text editor to enforce no more than 80 characters per line.
