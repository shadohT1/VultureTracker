"""pyproject.toml holds the package's metadata. This only puts SONG_FORMAT.md and GUIDE.md beside gui.html in a built
package, as tools/build_exe.py does for the exe: the Pattern tab's effect help reads the first's tables, F1 shows the
second (gui.document)."""
from setuptools import setup
from setuptools.command.build_py import build_py


class BuildPy(build_py):
    def run(self):
        super().run()
        self.mkpath(f"{self.build_lib}/vulturetracker")  # an editable build has not made it
        for name in ("SONG_FORMAT.md", "GUIDE.md"):
            self.copy_file(name, f"{self.build_lib}/vulturetracker/{name}")


setup(cmdclass={"build_py": BuildPy})
