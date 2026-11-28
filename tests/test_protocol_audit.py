import unittest,tempfile,json,copy
from pathlib import Path
from src.experiments import DEFAULT
from src.protocol_audit import audit_config,audit_directory

class ProtocolAudit(unittest.TestCase):
    def test_sample_configs(self):
        self.assertEqual(audit_config(DEFAULT,8,3)["status"],"passed")
        with tempfile.TemporaryDirectory() as d:
            c=copy.deepcopy(DEFAULT)
            (Path(d)/"a.json").write_text(json.dumps(c));(Path(d)/"b.json").write_text("{}")
            c["cluster"]["penalty"]=-1
            (Path(d)/"bad.json").write_text(json.dumps(c))
            r=audit_directory(d,prefix=8,suffix=3)
            self.assertEqual(r["counts"],{"passed":1,"not_exercised":1,"failed":1})
