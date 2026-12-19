import contextlib
import io
import unittest
from unittest import mock

from toolbox import doctor, install


class DistroAware(unittest.TestCase):
    def test_every_profile_has_all_package_managers(self):
        for name, prof in install.PROFILES.items():
            for pm in install.PMS:
                self.assertIn(pm, prof, name)

    def test_webrick_and_bubblewrap_everywhere(self):
        for pm, webrick in (("apt", "ruby-webrick"), ("dnf", "rubygem-webrick"), ("pacman", "ruby-webrick")):
            pk = install.packages(["citron"], pm)
            self.assertIn(webrick, pk)
            self.assertIn("bubblewrap", pk)
        sh = open(install.__file__.replace("toolbox/install.py", "install.sh")).read()
        self.assertIn("rubygem-webrick", sh)
        self.assertEqual(sh.count("ruby-webrick"), 2)     # apt and pacman lines
        self.assertEqual(sh.count("bubblewrap"), 3)

    def test_install_plan_uses_the_right_tool(self):
        for pm, tool in (("apt", "apt-get install"), ("dnf", "dnf install"), ("pacman", "pacman -S")):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(install.main(["citron", "--pm", pm]), 0)
            self.assertIn(tool, buf.getvalue())

    def test_no_package_manager(self):
        with mock.patch.object(install, "which", return_value=None), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(install.main(["radv"]), 2)

    def test_doctor_hints_follow_the_package_manager(self):
        t = {"citron": {"ruby": False, "rake": False, "glslc": False}, "ruby_headers": False, "vulkan_headers": False}
        self.assertIn("rubygem-rake", doctor.missing_packages(t, "citron", "dnf"))
        self.assertIn("rubygem-webrick", doctor.missing_packages(t, "citron", "dnf"))
        self.assertIn("shaderc", doctor.missing_packages(t, "citron", "pacman"))
        self.assertIn("ruby-rake", doctor.missing_packages(t, "citron", "pacman"))
        self.assertIn("libvulkan-dev", doctor.missing_packages(t, "citron", "apt"))


if __name__ == "__main__":
    unittest.main()
