"""Checks on backends/citron/patches/0001-navi31-xt-gre-and-CITRON_GPU.patch and 0002-layer-split.patch.

Static checks always run. CompileCheck applies 0001 + 0002 to a clean citron 1dae5ce and compiles src/compute.c with
-Wall -Wextra -Werror when a citron git checkout (TBX_CITRON_SRC) and Vulkan headers (TBX_VULKAN_INCLUDE, else
/usr/include) are available; otherwise it is skipped. Runtime behaviour needs two GPUs and is not tested here.
"""
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

PATCH = os.path.join(os.path.dirname(__file__), "..", "backends", "citron", "patches", "0002-layer-split.patch")
PATCH1 = os.path.join(os.path.dirname(PATCH), "0001-navi31-xt-gre-and-CITRON_GPU.patch")


def added_c():
    text = open(PATCH).read()
    part = text[text.index("+++ b/src/compute.c"):]
    return "\n".join(line[1:] for line in part.splitlines() if line.startswith("+") and not line.startswith("+++"))


def function(src, name):
    m = re.search(r"^static [^\n]*\b" + name + r"\([^)]*\) \{\n(.*?)^\}", src, re.S | re.M)
    assert m, name
    return m.group(1)


class LayerSplitPatch(unittest.TestCase):
    def setUp(self):
        self.src = added_c()

    def test_offsets_use_vkdevicesize_not_uint32_casts(self):
        self.assertNotIn("(uint32_t)offset", self.src)
        self.assertIn("static VkDeviceSize link_offset(uint64_t encoded)", self.src)
        for fn in ("stage_copy", "shared_copy"):
            self.assertIn("VkDeviceSize bytes", re.search(r"static VkResult " + fn + r"\([^)]*\)", self.src).group(0))

    def test_staging_grows_instead_of_failing(self):
        body = function(self.src, "ensure_staging")
        self.assertNotIn("growth not supported", body)
        self.assertIn("destroy_staging_buffer(slot)", body)
        self.assertIn("stage_bytes[slot] >= bytes", body)

    def test_oversized_semaphore_handoff_falls_back(self):
        body = function(self.src, "do_handoff_sema")
        self.assertIn("h->bytes > shared_bytes", body)
        self.assertLess(body.index("h->bytes > shared_bytes"), body.index("shared_copy("))

    def test_teardown_from_citron_free(self):
        self.assertIn("split_forget(c);", self.src)
        body = function(self.src, "split_forget")
        for res in ("stage_fence", "ring_cmd", "shared_mem", "vkDestroySemaphore", "free(shared_host)"):
            self.assertIn(res, body)
        # the shared host allocation is only freed once neither device still imports it
        self.assertIn("!shared_mem[0] && !shared_mem[1]", body)


    def test_no_duplicate_statics_or_dead_code(self):
        self.assertEqual(self.src.count("static double split_handoff_us;"), 1)
        self.assertEqual(self.src.count("static uint64_t split_handoffs_done;"), 1)
        self.assertNotIn("sema_mode_unused", self.src)

    def test_explicit_bounds_checks(self):
        self.assertIn("bytes > stage_bytes[slot]", function(self.src, "stage_copy"))
        self.assertIn("bytes > (VkDeviceSize)shared_bytes", function(self.src, "shared_copy"))
        body = function(self.src, "do_handoff")
        self.assertLess(body.index("h->bytes > stage_bytes[ss]"), body.index("memcpy("))

    def test_failed_semaphore_setup_is_released_before_fallback(self):
        body = function(self.src, "do_handoff_sema")
        first_fallback = body.index("return do_handoff(h);")
        self.assertLess(body.index("sema_release();"), first_fallback)
        rel = function(self.src, "sema_release")
        for res in ("vkDeviceWaitIdle", "vkDestroySemaphore", "vkFreeMemory", "free(shared_host)"):
            self.assertIn(res, rel)
        self.assertLess(rel.index("vkFreeMemory"), rel.index("free(shared_host)"))
        self.assertIn("close(fd)", function(self.src, "ensure_sema"))

    def test_split_forget_only_frees_through_live_owner(self):
        body = function(self.src, "split_forget")
        self.assertNotIn("stage_owner[slot]->commands", body)
        self.assertIn("owner == c", body)
        self.assertLess(body.index("vkWaitForFences"), body.index("ring_used[slot][k] = 0"))
        self.assertIn("stage_owner[slot] = NULL", body)

    def test_final_wait_does_not_depend_on_sema_state(self):
        self.assertIn("deferred |= defer_wait;", self.src)
        self.assertIn("if (deferred && rc == VK_SUCCESS)", self.src)


CITRON_REV = "1dae5ce55c21ef3165d47774005605222fc0f6f6"


class StrictIndicesAndStagingErrors(unittest.TestCase):
    """Audit: atoi() read CITRON_GPU=abc as card 0 (and 0x1 differently from Ruby's Integer), and a failed
    allocation in ensure_staging left stage_buf set with no owner, so the next call waited on a NULL queue."""

    def setUp(self):
        self.p2 = added_c()
        self.p1 = Path(PATCH1).read_text()
        self.both = self.p1 + Path(PATCH).read_text()

    def test_no_atoi_for_card_indices(self):
        self.assertNotIn("atoi(", self.both)
        body = function("\n".join(ln[1:] for ln in self.p1.splitlines() if ln.startswith("+")), "env_card_index")
        for need in ("strtol(v, &end, 10)", "*end", "n < 0", "n > 1023", "errno", "return -2;"):
            self.assertIn(need, body)
        self.assertIn('env_card_index("CITRON_GPU", -1)', self.p1)
        self.assertIn("invalid CITRON_GPU", self.p1)
        self.assertIn('env_card_index("CITRON_SPLIT_GPU", 1)', self.p2)
        self.assertIn("invalid CITRON_SPLIT_GPU", self.p2)

    def test_ruby_side_parses_the_same_way(self):
        self.assertNotIn("Integer(ENV.fetch('CITRON_SPLIT_GPU'", self.both)
        self.assertIn("env_index('CITRON_SPLIT_GPU', 1, 1023)", self.both)
        self.assertIn("Integer(v, 10)", self.both)

    def test_failed_staging_setup_is_released(self):
        body = function(self.p2, "ensure_staging")
        self.assertIn("abandon_staging(root, slot);", body)
        self.assertGreaterEqual(body.count("goto fail;"), 5)       # create, memory type, allocate, bind, map
        # the owner is recorded only after the buffer is mapped: stage_buf set implies stage_owner set
        self.assertLess(body.index("vkMapMemory"), body.index("stage_owner[slot] = root;"))
        self.assertIn("if (stage_owner[slot]) vkQueueWaitIdle", body)
        self.assertIn("stage_fence[slot] = VK_NULL_HANDLE; return rc;", body)
        rel = function(self.p2, "abandon_staging")
        for res in ("vkUnmapMemory", "vkDestroyBuffer", "vkFreeMemory", "stage_buf[slot] = VK_NULL_HANDLE"):
            self.assertIn(res, rel)

    def test_stage_copy_refuses_without_a_fence(self):
        self.assertIn("!stage_fence[slot]", function(self.p2, "stage_copy"))


class CompileCheck(unittest.TestCase):
    def test_patched_compute_c_compiles_cleanly(self):
        src = os.environ.get("TBX_CITRON_SRC")
        inc = os.environ.get("TBX_VULKAN_INCLUDE", "/usr/include")
        cc = shutil.which("gcc") or shutil.which("cc")
        if not (src and os.path.isdir(os.path.join(src, ".git")) and cc
                and os.path.exists(os.path.join(inc, "vulkan", "vulkan_core.h"))):
            self.skipTest("set TBX_CITRON_SRC (citron git checkout) and TBX_VULKAN_INCLUDE to compile-check")
        patches = os.path.join(os.path.dirname(PATCH))
        with tempfile.TemporaryDirectory() as d:
            arch = subprocess.run(["git", "-C", src, "archive", CITRON_REV], capture_output=True, check=True).stdout
            subprocess.run(["tar", "-x", "-C", d], input=arch, check=True)
            for p in ("0001-navi31-xt-gre-and-CITRON_GPU.patch", "0002-layer-split.patch"):
                subprocess.run(["git", "apply", "--whitespace=nowarn", os.path.join(patches, p)], cwd=d, check=True)
            out = subprocess.run([cc, "-fsyntax-only", "-std=gnu11", "-Wall", "-Wextra", "-Werror", "-I" + inc,
                                  "-Isrc", "src/compute.c"], cwd=d, capture_output=True, text=True)
            self.assertEqual(out.returncode, 0, out.stderr[-3000:])


if __name__ == "__main__":
    unittest.main()
