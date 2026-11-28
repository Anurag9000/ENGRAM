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

    def test_closed_original_backlog(self):
        original = {
            "cluster.adaptive_density","cluster.adaptive_view_selection","cluster.clustree",
            "cluster.d_stream","cluster.deepcluster","cluster.growing_som","cluster.hdp_hmm",
            "cluster.iic","cluster.incremental_community","cluster.infinite_hsmm","cluster.online_hierarchy",
            "cluster.optics_stream","cluster.scan","cluster.spectral_online","cluster.sticky_hdp_hmm",
            "cluster.streaming_variational","cluster.streamkmpp","cluster.swav","cluster.vade",
            "inference.streaming_variational","inference.truncation_free_variational","repr.manifold"
        }
        for name in sorted(original):
            with self.subTest(method=name):
                self.assertIn(name,METHODS)
                self.assertNotEqual(resolve(name).status,"planned")
        # Guard specifically against silently deleting the original targets.
        self.assertFalse(original.intersection(coverage()["planned_ids"]))
