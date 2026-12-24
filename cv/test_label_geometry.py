"""Small geometry tests that do not access raw recordings or run training."""
import unittest
import numpy as np
from generate_labels import inverse, projected_boxes, tile_rectangles, crop_boxes
from mapping import pixels_to_world


class LabelGeometryTests(unittest.TestCase):
    def setUp(self):
        self.coef=np.zeros((10,2))
        self.coef[1,0]=-4
        self.coef[4,1]=-4

    def test_inverse_and_box(self):
        xy=np.array([[0.,0.],[-1.,.75],[-2.,-1.]])
        px,valid=inverse(xy,self.coef)
        self.assertTrue(valid.all())
        np.testing.assert_allclose(pixels_to_world(px,self.coef),xy,atol=1e-5)
        boxes,_,valid=projected_boxes(xy,self.coef,4000,3000)
        self.assertTrue(valid.all())
        np.testing.assert_allclose(boxes[:,2:]-boxes[:,:2],60,atol=1e-5)

    def test_tile_coverage(self):
        rects=tile_rectangles((1192,350,3043,2550))
        self.assertTrue(all((b-a,d-c)==(960,960) for a,c,b,d in rects))
        self.assertTrue(all(0<=a<b<=4000 and 0<=c<d<=3000 for a,c,b,d in rects))
        self.assertLessEqual(min(r[0] for r in rects),1192)
        self.assertGreaterEqual(max(r[2] for r in rects),3043)
        self.assertLessEqual(min(r[1] for r in rects),350)
        self.assertGreaterEqual(max(r[3] for r in rects),2550)

    def test_crop_clipping(self):
        boxes=np.array([[5.,5.,15.,15.],[100.,100.,110.,110.]])
        out=crop_boxes(boxes,(7,7,30,30))
        np.testing.assert_array_equal(out,[[0.,0.,8.,8.]])


if __name__=="__main__":
    unittest.main()
