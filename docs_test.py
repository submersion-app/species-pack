#!/usr/bin/env python3
"""Keeps docs/ true to the scripts beside it.

Four rules, so a page cannot fall behind the pipeline unnoticed:

1. every script at the top of the repository, and every shell script in
   vision_cli/, is named in docs/README.md's index, so a new one arrives
   with its place in the runbooks;
2. every script a page names exists, so a rename or removal fails here;
3. every relative link leads to a file, and its anchor to a heading there;
4. every page in docs/ is linked from the index.

Rules 2 and 3 read the README, CLAUDE.md, docs/*.md and the issue
templates. A script is named in backticks, as `score.py` or
`vision_cli/build.sh`, or run in a fenced command block. A name under any
other folder (a path in the app's repository, a run's own `env.sh`) is not
checked. Anchors follow GitHub's rule for a heading: lower case, letters,
digits, hyphens and underscores kept, spaces to hyphens. Standard library
only.
"""

import os
import re
import shutil
import tempfile
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_TOOLS = "vision_cli"

# A fence may be indented, as inside a numbered list.
_FENCE = re.compile(r"^[ \t]*```.*?^[ \t]*```", re.S | re.M)
_SCRIPT = rf"{_TOOLS}/[A-Za-z0-9_]+\.sh|[A-Za-z0-9_]+\.py"
_NAMED = re.compile(rf"`({_SCRIPT})`")
# In a command: not part of a longer path, option, pattern or word.
_RUN = re.compile(rf"(?<![\w./*-])({_SCRIPT})\b")
_LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")
_HEADING = re.compile(r"^#{1,6}[ \t]+(.+?)[ \t]*$", re.M)


def scripts(root):
    """What the index must name: the scripts at the top of a repository,
    tests left out, and the shell scripts in vision_cli/."""
    found = [n for n in os.listdir(root) if n.endswith(".py") and not n.endswith("_test.py")]
    tools = os.path.join(root, _TOOLS)
    if os.path.isdir(tools):
        found += [f"{_TOOLS}/{n}" for n in os.listdir(tools) if n.endswith(".sh")]
    return sorted(found)


def named(text):
    """The scripts a page names in backticks, fenced blocks left out."""
    return set(_NAMED.findall(_FENCE.sub("", text)))


def run(text):
    """The scripts a page's fenced command blocks run."""
    return {name for block in _FENCE.findall(text) for name in _RUN.findall(block)}


def links(text):
    """The relative links in a page, as (path, anchor): the path is empty
    for a link within the page, the anchor empty when there is none."""
    found = []
    for target in _LINK.findall(_FENCE.sub("", text)):
        if "://" in target or target.startswith("mailto:"):
            continue
        path, _, anchor = target.partition("#")
        found.append((path, anchor))
    return found


def anchors(text):
    """The anchors a page's headings give, as GitHub makes them."""
    found = set()
    for heading in _HEADING.findall(_FENCE.sub("", text)):
        slug = re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-")
        # A repeated heading gets -1, -2 and so on.
        candidate, count = slug, 0
        while candidate in found:
            count += 1
            candidate = f"{slug}-{count}"
        found.add(candidate)
    return found


def pages(root):
    """Every page rules 2 and 3 read."""
    found = [os.path.join(root, n) for n in ("README.md", "CLAUDE.md")]
    for folder in ("docs", os.path.join(".github", "ISSUE_TEMPLATE")):
        path = os.path.join(root, folder)
        if os.path.isdir(path):
            found += sorted(os.path.join(path, n) for n in os.listdir(path) if n.endswith(".md"))
    return [p for p in found if os.path.exists(p)]


def _read(path):
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def _shown(path, root):
    """A page's path as the reports give it, the same on every platform."""
    return os.path.relpath(path, root).replace(os.sep, "/")


def unindexed(root):
    """Scripts the index does not name."""
    listed = named(_read(os.path.join(root, "docs", "README.md")))
    return [name for name in scripts(root) if name not in listed]


def missing(root):
    """`page: script` for every script a page names or runs that is not
    there."""
    there = set(scripts(root)) | {n for n in os.listdir(root) if n.endswith("_test.py")}
    found = []
    for page in pages(root):
        text = _read(page)
        for name in sorted((named(text) | run(text)) - there):
            found.append(f"{_shown(page, root)}: {name}")
    return found


def broken(root):
    """`page: target` for every relative link that leads to no file, or to
    no heading in the page it names."""
    found = []
    for page in pages(root):
        for path, anchor in links(_read(page)):
            target = os.path.join(os.path.dirname(page), path) if path else page
            written = f"{path}#{anchor}" if anchor else path
            if not os.path.exists(target):
                found.append(f"{_shown(page, root)}: {written}")
            elif anchor and target.endswith(".md") and anchor not in anchors(_read(target)):
                found.append(f"{_shown(page, root)}: {written}")
    return found


def unlinked(root):
    """Pages in docs/ the index does not link."""
    docs = os.path.join(root, "docs")
    linked = {os.path.normpath(path) for path, _ in links(_read(os.path.join(docs, "README.md"))) if path}
    return sorted(n for n in os.listdir(docs) if n.endswith(".md") and n != "README.md" and n not in linked)


class RulesTest(unittest.TestCase):
    def repository(self, files):
        """A temporary repository holding the given files, removed when
        the test ends."""
        root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, root)
        for name, text in files.items():
            path = os.path.join(root, *name.split("/"))
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(text)
        return root

    def test_a_script_the_index_leaves_out_is_reported(self):
        root = self.repository({"docs/README.md": "`a.py`", "a.py": "", "b.py": "", "b_test.py": ""})
        self.assertEqual(unindexed(root), ["b.py"])

    def test_a_vision_tool_script_the_index_leaves_out_is_reported(self):
        root = self.repository(
            {"docs/README.md": "`vision_cli/a.sh`", "vision_cli/a.sh": "", "vision_cli/b.sh": "", "vision_cli/c.swift": ""}
        )
        self.assertEqual(unindexed(root), ["vision_cli/b.sh"])

    def test_a_name_inside_a_fenced_block_does_not_index_a_script(self):
        root = self.repository({"docs/README.md": "```bash\nrun `a.py`\n```\n", "a.py": ""})
        self.assertEqual(unindexed(root), ["a.py"])

    def test_an_indented_fence_is_a_fence(self):
        root = self.repository({"docs/README.md": "1. Step:\n\n   ```bash\n   run `a.py`\n   ```\n", "a.py": ""})
        self.assertEqual(unindexed(root), ["a.py"])

    def test_a_named_script_that_is_gone_is_reported(self):
        root = self.repository({"README.md": "see `gone.py`", "docs/README.md": "`a.py` and `tool/x.py`", "a.py": ""})
        self.assertEqual(missing(root), ["README.md: gone.py"])

    def test_a_script_a_command_block_runs_that_is_gone_is_reported(self):
        page = "```bash\n.venv/bin/python -I gone.py --pack P\npython3.14 a.py\n$APP/tool/other.py\n```\n"
        root = self.repository({"docs/README.md": "`a.py`", "docs/run.md": page, "a.py": ""})
        self.assertEqual(missing(root), ["docs/run.md: gone.py"])

    def test_a_vision_tool_script_that_is_gone_is_reported(self):
        page = "`vision_cli/gone.sh`, a run's own `env.sh`\n\n```bash\nvision_cli/a.sh OUT\n```\n"
        root = self.repository({"docs/README.md": page, "vision_cli/a.sh": ""})
        self.assertEqual(missing(root), ["docs/README.md: vision_cli/gone.sh"])

    def test_a_named_test_file_counts_as_there(self):
        root = self.repository({"docs/README.md": "`a.py` `a_test.py`", "a.py": "", "a_test.py": ""})
        self.assertEqual(missing(root), [])

    def test_the_guide_and_the_issue_templates_are_read_too(self):
        root = self.repository(
            {
                "docs/README.md": "",
                "CLAUDE.md": "`gone.py`",
                ".github/ISSUE_TEMPLATE/release.md": "`lost.py` [steps](../../docs/none.md)",
            }
        )
        self.assertEqual(missing(root), ["CLAUDE.md: gone.py", ".github/ISSUE_TEMPLATE/release.md: lost.py"])
        self.assertEqual(broken(root), [".github/ISSUE_TEMPLATE/release.md: ../../docs/none.md"])

    def test_a_relative_link_that_leads_nowhere_is_reported(self):
        root = self.repository(
            {
                "README.md": "[docs](docs/README.md) [web](https://example.org) [mail](mailto:a@example.org)",
                "docs/README.md": "[there](build.md) [gone](gone.md) [up](../README.md)",
                "docs/build.md": "",
            }
        )
        self.assertEqual(broken(root), ["docs/README.md: gone.md"])

    def test_a_link_to_a_heading_that_is_not_there_is_reported(self):
        build = "# Building\n\n## The `--work` folder, and more\n\n## Twice\n\n## Twice\n\n```\n# not a heading\n```\n"
        index = (
            "# Index\n\n[a](build.md#the---work-folder-and-more) [b](build.md#twice-1) [c](#index) "
            "[d](build.md#gone) [e](#nowhere) [f](build.md#not-a-heading)"
        )
        root = self.repository({"docs/README.md": index, "docs/build.md": build})
        self.assertEqual(
            broken(root),
            ["docs/README.md: build.md#gone", "docs/README.md: #nowhere", "docs/README.md: build.md#not-a-heading"],
        )

    def test_a_page_the_index_does_not_link_is_reported(self):
        root = self.repository({"docs/README.md": "[a](./a.md#top)", "docs/a.md": "", "docs/b.md": ""})
        self.assertEqual(unlinked(root), ["b.md"])


class RepositoryTest(unittest.TestCase):
    def test_every_script_is_in_the_index(self):
        self.assertEqual(unindexed(_HERE), [], "add each to the index in docs/README.md")

    def test_every_script_a_page_names_exists(self):
        self.assertEqual(missing(_HERE), [])

    def test_every_relative_link_leads_to_a_file_and_a_heading(self):
        self.assertEqual(broken(_HERE), [])

    def test_every_page_is_linked_from_the_index(self):
        self.assertEqual(unlinked(_HERE), [])


if __name__ == "__main__":
    unittest.main()
