import unittest
import numpy as np
from tracecrop.localization import complementary_bands,iou


class LocalizationTests(unittest.TestCase):
    def test_complementary_regions_keep_visual_token_budget(self):
        attention=np.zeros((16,16))
        attention[3,3]=4
        attention[12,12]=3
        boxes,sizes=complementary_bands(attention,(1024,1024),(100,100,324,324),(8,8))
        self.assertEqual(len(boxes),2)
        self.assertLessEqual(iou(*boxes),0.3)
        self.assertEqual(sum(w*h//784 for w,h in sizes),64)
        for box in boxes:
            self.assertTrue(0<=box[0]<box[2]<=1024)
            self.assertTrue(0<=box[1]<box[3]<=1024)

    def test_tiny_budget_falls_back_to_single_region(self):
        boxes,sizes=complementary_bands(np.ones((2,2)),(56,56),(0,0,56,56),(2,2))
        self.assertEqual(len(boxes),1)
        self.assertEqual(sizes,[(56,56)])
