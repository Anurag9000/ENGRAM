import unittest
from src.registry import METHODS,rows,coverage,availability,resolve
class RegistryAudit(unittest.TestCase):
    def test_inventory(self):
        a=coverage()
        self.assertEqual(len(a["planned_ids"]),a["statuses"].get("planned",0))
        self.assertEqual(sum(a["by_mode"].values()),len(METHODS))
        self.assertEqual(a["planned_ids"],sorted(m.id for m in METHODS.values() if m.status=="planned"))
        self.assertEqual(len(rows()),len(METHODS))
    def test_aliases(self):
        for name in ("hdbscan","hdp","bayesian_split_merge","consensus"):
            self.assertEqual(resolve("cluster."+name).mode,"offline")
        self.assertIn(availability("stat.quantile_sketch_kll"),("module_requirements_present","missing_dependency"))
