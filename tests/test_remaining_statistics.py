import unittest
import numpy as np
from src import remaining_statistics as r
from src.registry import resolve
from src.views import ViewExtractor
class RemainingStatistics(unittest.TestCase):
    def test_partition(self):
        a=np.array([[0,1,0,0],[1,0,0,0],[0,0,0,1],[0,0,1,0]])
        self.assertAlmostEqual(r.modularity(a,[0,0,1,1]),.5)
        self.assertAlmostEqual(r.community_distance([0,0,1,1],[5,5,2,2]),0)
        self.assertGreater(r.community_distance([0,0,1,1],[0,1,0,1]),0)
    def test_canonical(self):
        a=np.random.default_rng(3).normal(size=(50,3))
        self.assertGreater(r.pwcca(a,a),.999)
        self.assertLess(r.cca_distance(a,a),.001)
        self.assertLess(r.svcca_distance(a,a),.001)
    def test_density(self):
        np.testing.assert_allclose(r.vmf_density([[1,0],[0,1]],[1,0],0),[1/(2*np.pi)]*2)
        self.assertGreater(r.vmf_density([[1,0]],[1,0],1)[0],r.vmf_density([[-1,0]],[1,0],1)[0])
    def test_innovation(self):
        x=np.arange(20.)[:,None]
        self.assertEqual(r.state_innovation(x).shape,(10,1))
        self.assertTrue(np.isfinite(r.mdl_gaussian(x)))
        self.assertEqual(r.silverman_modality(np.ones(8)),0)
    def test_alias(self):
        self.assertIs(resolve("dist.edit_distance").function,resolve("dist.levenshtein").function)
        self.assertIs(resolve("stat.transfer_entropy").function,resolve("interaction.transfer_entropy").function)
