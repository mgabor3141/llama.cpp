#!/usr/bin/env python3
"""Assert qualification topology argv with and without token embedding routing."""
import argparse
import importlib.util
import pathlib
import unittest
HERE = pathlib.Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("deepseek4_qual", HERE / "test-deepseek4-dynamic-exclusive.py")
QUAL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(QUAL)
class GeneratedArgvTest(unittest.TestCase):
    def argv(self, omit):
        args = argparse.Namespace(server=pathlib.Path("llama-server"), model=pathlib.Path("model.gguf"), budget_mib=1024, tensor_split="1,1,1,1", no_token_embd_override=omit)
        return QUAL.server_command(args, 18280, True)
    def test_default_retains_token_embedding_and_experts(self):
        argv = self.argv(False); override = argv[argv.index("-ot") + 1]
        self.assertEqual(override, QUAL.TOKEN_EMBD_OVERRIDE + QUAL.EXPERT_OVERRIDES)
    def test_omit_removes_only_token_embedding(self):
        argv = self.argv(True); override = argv[argv.index("-ot") + 1]
        self.assertEqual(override, QUAL.EXPERT_OVERRIDES)
        self.assertNotIn("token_embd", override)
        for device in range(4): self.assertIn(f"CUDA{device}", override)
if __name__ == "__main__": unittest.main()
