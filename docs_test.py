#!/usr/bin/env python3
"""Keeps docs/ true to the scripts beside it.

Three rules, so a page cannot fall behind the pipeline unnoticed:

1. every script at the top of the repository is named in docs/README.md's
   index, so a new one arrives with its place in the runbooks;
2. every script a page names exists, so a rename or removal fails here;
3. every relative link in a page, and in the README, leads to a file.

A script is named in backticks, as `score.py`. A name with a folder in it
(`vision_cli/build.sh`, or a path in the app's repository) is not checked
by rule 2. Standard library only.
"""

import os
import re
import tempfile
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
DOCS = os.path.join(_HERE, "docs")
INDEX = os.path.join(DOCS, "README.md")

_NAMED = re.compile(r"`([A-Za-z0-9_]+\.py)`")
_LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")
_FENCE = re.compile(r"^```.*?^```", re.S | re.M)


def scripts(root):
    """The scripts at the top of a repository, tests left out."""
    return sorted(n for n in os.listdir(root) if n.endswith(".py") and not n.endswith("_test.py"))


def named(text):
    """The script names a page writes in backticks, fenced blocks left out."""
    return set(_NAMED.findall(_FENCE.sub("", text)))


def links(text):
    """The relative link targets in a page, without their anchors."""
    found = []
    for target in _LINK.findall(_FENCE.sub("", text)):
        if "://" in target or target.startswith(("#", "mailto:")):
            continue
        found.append(target.split("#", 1)[0])
    return found


def pages(root):
    """Every page the rules read: the README and docs/*.md."""
    docs = os.path.join(root, "docs")
    found = [os.path.join(root, "README.md")]
    found += sorted(os.path.join(docs, n) for n in os.listdir(docs) if n.endswith(".md"))
    return found


def unindexed(root):
    """Scripts the index does not name."""
    with open(os.path.join(root, "docs", "README.md"), encoding="utf-8") as index:
        listed = named(index.read())
    return [name for name in scripts(root) if name not in listed]


def missing(root):
    """`page: script` for every script a page names that is not there."""
    there = set(scripts(root)) | {n for n in os.listdir(root) if n.endswith("_test.py")}
    found = []
    for page in pages(root):
        with open(page, encoding="utf-8") as handle:
            for name in sorted(named(handle.read()) - there):
                found.append(f"{os.path.relpath(page, root)}: {name}")
    return found


def broken(root):
    """`page: target` for every relative link that leads nowhere."""
    found = []
    for page in pages(root):
        with open(page, encoding="utf-8") as handle:
            for target in links(handle.read()):
                if not os.path.exists(os.path.join(os.path.dirname(page), target)):
                    found.append(f"{os.path.relpath(page, root)}: {target}")
    return found


def unlinked(root):
    """Pages in docs/ the index does not link."""
    with open(os.path.join(root, "docs", "README.md"), encoding="utf-8") as index:
        linked = set(links(index.read()))
    docs = os.path.join(root, "docs")
    return sorted(n for n in os.listdir(docs) if n.endswith(".md") and n != "README.md" and n not in linked)


def _repository(files):
    """A temporary repository holding the given files, for the rule tests."""
    root = tempfile.mkdtemp()
    for name, text in files.items():
        path = os.path.join(root, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text)
    return root


class RulesTest(unittest.TestCase):
    def test_a_script_the_index_leaves_out_is_reported(self):
        root = _repository({"README.md": "", "docs/README.md": "`a.py`", "a.py": "", "b.py": "", "b_test.py": ""})
        self.assertEqual(unindexed(root), ["b.py"])

    def test_a_name_inside_a_fenced_block_does_not_index_a_script(self):
        root = _repository({"README.md": "", "docs/README.md": "```bash\nrun `a.py`\n```\n", "a.py": ""})
        self.assertEqual(unindexed(root), ["a.py"])

    def test_a_named_script_that_is_gone_is_reported(self):
        root = _repository({"README.md": "see `gone.py`", "docs/README.md": "`a.py` and `tool/x.py`", "a.py": ""})
        self.assertEqual(missing(root), ["README.md: gone.py"])

    def test_a_named_test_file_counts_as_there(self):
        root = _repository({"README.md": "", "docs/README.md": "`a.py` `a_test.py`", "a.py": "", "a_test.py": ""})
        self.assertEqual(missing(root), [])

    def test_a_relative_link_that_leads_nowhere_is_reported(self):
        root = _repository(
            {
                "README.md": "[docs](docs/README.md) [web](https://example.org) [top](#top)",
                "docs/README.md": "[there](build.md#options) [gone](gone.md) [up](../README.md)",
                "docs/build.md": "",
            }
        )
        self.assertEqual(broken(root), ["docs/README.md: gone.md"])

    def test_a_page_the_index_does_not_link_is_reported(self):
        root = _repository({"README.md": "", "docs/README.md": "[a](a.md)", "docs/a.md": "", "docs/b.md": ""})
        self.assertEqual(unlinked(root), ["b.md"])


class RepositoryTest(unittest.TestCase):
    def test_every_script_is_in_the_index(self):
        self.assertEqual(unindexed(_HERE), [], "add each to the index in docs/README.md")

    def test_every_script_a_page_names_exists(self):
        self.assertEqual(missing(_HERE), [])

    def test_every_relative_link_leads_to_a_file(self):
        self.assertEqual(broken(_HERE), [])

    def test_every_page_is_linked_from_the_index(self):
        self.assertEqual(unlinked(_HERE), [])


if __name__ == "__main__":
    unittest.main()
