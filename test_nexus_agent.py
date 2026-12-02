import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import nexus_agent as a

class AgentTests(unittest.TestCase):
    def test_free_only(self):
        for model in a.MODELS:
            data = a.payload(model, [], 100)
            self.assertTrue(data["model"].endswith(":free"))
            self.assertFalse(data["gateway"]["routing"]["allow_fallbacks"])
            self.assertEqual(data["gateway"]["retry"]["max_total_attempts"], 1)
        with self.assertRaises(ValueError):
            a.payload("amazon/ergo-1.0", [], 100)

    def test_cost_check(self):
        result = {"usage":{"cost":0.0,"total_tokens":3},"choices":[{"message":{"content":"ok"}}]}
        self.assertEqual(a.checked_response(result), ("ok", 3))
        for value in (None, 0.01, False):
            result["usage"]["cost"] = value
            with self.assertRaises(RuntimeError):
                a.checked_response(result)

    def test_parse(self):
        self.assertEqual(a.parse_action('{"action":"list"}'), {"action":"list"})
        with self.assertRaises(ValueError):
            a.parse_action("[]")

    def test_commands(self):
        self.assertEqual(a.command_map(['test=["python3","-m","unittest"]']), {"test":["python3","-m","unittest"]})
        with self.assertRaises(ValueError):
            a.command_map(['test="ls"'])

    def test_workspace(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            subprocess.run(["git","init","-q",tmp],check=True)
            (root/"demo.py").write_text("x = 1\n")
            subprocess.run(["git","-C",tmp,"add","demo.py"],check=True)
            subprocess.run(["git","-C",tmp,"-c","user.name=Test","-c","user.email=test@example.invalid","commit","-qm","fixture"],check=True)
            ws=a.Workspace(root, {}, auto_edits=True)
            with self.assertRaises(ValueError):
                ws.path("../outside.py")
            with self.assertRaises(ValueError):
                ws.path(".env")
            (root/"link.py").symlink_to("/tmp")
            with self.assertRaises(ValueError):
                ws.path("link.py")
            ws.execute({"action":"edit","path":"demo.py","old":"x = 1","new":"x = 2"})
            self.assertEqual((root/"demo.py").read_text(),"x = 2\n")
            with self.assertRaises(ValueError):
                ws.execute({"action":"run","name":"unapproved"})
            with patch.dict(os.environ,{"EXPLABS_API_KEY":"example-secret"}):
                self.assertNotIn("EXPLABS_API_KEY",a.child_env())
                self.assertNotIn("example-secret",a.safe_text("example-secret"))

if __name__ == "__main__":
    unittest.main()
