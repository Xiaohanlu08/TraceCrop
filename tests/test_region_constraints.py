import unittest
import numpy as np
from tracecrop.region_constraints import select_region


class RegionConstraintsTest(unittest.TestCase):
    def test_neutral_maps_retain_reference(self):
        maps={22:np.ones((4,5)),34:np.ones((4,5))}
        for mode in ["region22","region7","stable22","multiconstraint"]:
            box,_=select_region(maps,maps,(500,400),(0,0,100,100),[22,34],mode)
            self.assertEqual(box,(0,0,100,100))

    def test_relevance_finds_image_evidence(self):
        general={22:np.ones((4,4))}
        question={22:np.ones((4,4))}
        question[22][2,2]=100
        box,_=select_region(question,general,(400,400),(0,0,100,100),[22],"region22")
        self.assertEqual(box,(200,200,300,300))

    def test_rescaling_and_layer_order_do_not_change_selection(self):
        rng=np.random.default_rng(7)
        q={l:rng.random((7,8)) for l in [17,22,34]}
        g={l:rng.random((7,8)) for l in q}
        a,_=select_region(q,g,(800,700),(0,0,224,224),list(q),"multiconstraint")
        b,_=select_region({l:v*9 for l,v in q.items()},{l:v*3 for l,v in g.items()},(800,700),(0,0,224,224),list(reversed(q)),"multiconstraint")
        self.assertEqual(a,b)

    def test_crop_geometry_and_bounds_for_small_image(self):
        q={22:np.arange(12).reshape(3,4)}
        g={22:np.ones((3,4))}
        box,_=select_region(q,g,(31,17),(0,0,31,17),[22],"multiconstraint")
        self.assertEqual(box,(0,0,31,17))

    def test_invalid_reference_is_rejected(self):
        maps={22:np.ones((2,2))}
        with self.assertRaises(ValueError):
            select_region(maps,maps,(10,10),(-1,0,2,2),[22],"region22")
