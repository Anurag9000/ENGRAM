import unittest
from src.experiments import DEFAULT
from src.search import view_catalog,view_grid,expression_space

class Search(unittest.TestCase):
    def test_typed_grid(self):
        space={"expressions":[{"source":"embedding"}],"distances":["dist.l2","dist.kl"],"orders":[1]}
        cat,invalid=view_catalog(space,"identity")
        self.assertEqual(len(cat),1);self.assertEqual(len(invalid),1)
        cfg,meta=view_grid(DEFAULT,space,5)
        self.assertEqual(len(list(cfg)),1)
    def test_generation_cap(self):
        result=expression_space([{"source":"embedding"}],[{"id":"transform.unit"}],[],3,2)
        self.assertEqual(len(result),2)
