import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, MagicMock
from types import SimpleNamespace
import develop as d

def block(path, text):
    return f"<<<FILE:{path}>>>\n{text}\n<<<END FILE>>>\n"

class AgentTests(unittest.TestCase):
    def setUp(self):
        self.cfg=d.config("006")
    def test_manifest(self):
        self.assertEqual(len(self.cfg["manifest"]),56)
        self.assertIn("src/puzzles/puzzle-system.js", self.cfg["manifest"])
    def test_parse_exact(self):
        self.assertEqual(d.parse(block("src/main.js","const a = 1;"),["src/main.js"]),
                         {"src/main.js":"const a = 1;\n"})
    def test_invalid_records(self):
        for text in [block("src/main.js",""),block("../oops","a"),
                     block("src/main.js","a")*2, "<<<FILE:src/main.js>>>\nabc",
                     block("unknown.js","a"),block("src/main.js","```js\na\n```")]:
            with self.subTest(text=text):
                with self.assertRaises(ValueError): d.parse(text,["src/main.js"])
    def test_gitkeep(self):
        self.assertEqual(d.parse("<<<FILE:screenshots/.gitkeep>>>\n<<<END FILE>>>",
                                 ["screenshots/.gitkeep"]),{"screenshots/.gitkeep":""})
    def test_unsafe_paths(self):
        for p in ("/a", "../a","a\\b","C:/a",".git/a","NUL.txt","a/..","a.","a/.env","a/.npmrc"):
            with self.subTest(p=p):
                with self.assertRaises(ValueError): d.safe_path(p)
    def package(self):
        return json.dumps({"scripts":{s:"valid" for s in self.cfg["required_scripts"]},
            "dependencies":{"three":"0.170.0"},
            "devDependencies":{"vite":"6.0.3","@playwright/test":"1.58.2"}})
    def test_package(self):
        self.assertEqual(d.package_check({"package.json":self.package()},self.cfg),"1.58.2")
        pkg=json.loads(self.package()); pkg["dependencies"]["evil"]="https://example.com/a"
        with self.assertRaises(ValueError): d.package_check({"package.json":json.dumps(pkg)},self.cfg)
    def test_reject_incomplete_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp); project=run/"project"
            cfg=dict(self.cfg,manifest=["package.json","src/main.js"],batch_size=2)
            args=SimpleNamespace(max_calls=1)
            with patch.object(d,"inference"),patch.object(d,"ask",return_value=(block("package.json",self.package()),"length",None)):
                self.assertEqual(d.generate(args,cfg,run,project),2)
                self.assertFalse(project.exists())
            with patch.object(d,"inference"),patch.object(d,"ask",return_value=(block("package.json",self.package())+block("src/main.js","export {};"),"stop",None)):
                self.assertEqual(d.generate(args,cfg,run,project),0)
            with patch.object(d,"inference") as client:
                self.assertEqual(d.generate(args,cfg,run,project),0)
                client.assert_not_called()
    def test_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            d.save_batch(root,{"src/main.js":"old"})
            with self.assertRaises(FileExistsError): d.save_batch(root,{"src/main.js":"new"})
            self.assertEqual((root/"src/main.js").read_text(),"old")
    def snapshot(self,run):
        project=run/"project"
        cfg=dict(self.cfg,manifest=["package.json","src/main.js"])
        d.save_batch(project,{"package.json":self.package(),"src/main.js":"export {};"})
        return project,cfg,d.project_files(project,cfg,True)
    def test_deploy_stale_or_failed_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp);project,cfg,files=self.snapshot(run)
            for report in [{"status":"failed","source_sha256":d.digest(files)},
                           {"status":"passed","source_sha256":"old"},
                           {"status":"passed","source_sha256":d.digest(files),"results":{"unit":0}}]:
                d.write_json(run/"test-report.json",report)
                with self.assertRaises(ValueError): d.deploy(cfg,run,project,False)
    def test_deploy_dry_run_and_mock_commit(self):
        import sys
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp);project,cfg,files=self.snapshot(run)
            d.write_json(run/"test-report.json",{"status":"passed","source_sha256":d.digest(files),
                "results":dict.fromkeys(["dependency_install","unit","build","smoke"],0)})
            self.assertEqual(d.deploy(cfg,run,project,False),0)
            api=MagicMock()
            api.repo_info.return_value=SimpleNamespace(sha="old")
            api.create_commit.return_value=SimpleNamespace(oid="new",commit_url="mock://commit")
            module=SimpleNamespace(HfApi=MagicMock(return_value=api),CommitOperationAdd=lambda **k:k)
            with patch.dict(sys.modules,{"huggingface_hub":module}),patch.object(d,"secret",return_value="mock"),patch("builtins.input",return_value="benkemp/TheHollowResidence/experiment-006"):
                self.assertEqual(d.deploy(cfg,run,project,True),0)
            kwargs=api.create_commit.call_args.kwargs
            self.assertEqual(kwargs["parent_commit"],"old")
            self.assertEqual(kwargs["repo_type"],"space")
            self.assertEqual({x["path_in_repo"] for x in kwargs["operations"]},{"experiment-006/package.json","experiment-006/src/main.js"})
            self.assertTrue((run/"deployment.json").exists())
    def test_test_gate_simulation(self):
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp);project,cfg,_=self.snapshot(run)
            with patch.object(d.shutil,"which",return_value="docker"),patch.object(d,"run_logged",side_effect=[0,0,1]),patch.object(d.subprocess,"run"):
                self.assertEqual(d.test_project(cfg,run,project),1)
            self.assertEqual(json.loads((run/"test-report.json").read_text())["status"],"failed")
            with patch.object(d.shutil,"which",return_value="docker"),patch.object(d,"run_logged",return_value=0),patch.object(d.subprocess,"run"):
                self.assertEqual(d.test_project(cfg,run,project),0)
            self.assertEqual(json.loads((run/"test-report.json").read_text())["status"],"passed")
    def test_repair_protects_tests(self):
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp);project,cfg,files=self.snapshot(run)
            d.write_json(run/"test-report.json",{"status":"failed","source_sha256":d.digest(files)})
            with self.assertRaises(ValueError): d.repair(SimpleNamespace(files=["package.json"]),cfg,run,project)
            (run/"test.log").write_text("error")
            with patch.object(d,"inference"),patch.object(d,"ask",return_value=(block("src/main.js","export const x=1;"),"stop",None)):
                self.assertEqual(d.repair(SimpleNamespace(files=["src/main.js"]),cfg,run,project),0)
            self.assertEqual((project/"src/main.js").read_text(),"export const x=1;\n")
            self.assertNotEqual(d.digest(d.project_files(project,cfg,True)),d.digest(files))

if __name__=="__main__": unittest.main()
