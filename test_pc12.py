"""Geometry tests; real HTTP is exercised by verificar_integracion.py."""
import unittest
import numpy as np

from mode_c import project_views


class TestProjection(unittest.TestCase):
    def test_padding_is_discarded(self):
        maps=np.zeros((2,224,224),np.float32)
        maps[0,:40]=1
        self.assertFalse(project_views(maps,(400,200),(400,200)).any())

    def test_center_view_for_landscape_and_portrait(self):
        maps=np.zeros((2,224,224),np.float32)
        maps[1]=1
        landscape=project_views(maps,(400,200),(400,200))
        portrait=project_views(maps,(200,400),(200,400))
        self.assertEqual((landscape[100,30],landscape[100,200]),(0,1))
        self.assertEqual((portrait[30,100],portrait[200,100]),(0,1))
        np.testing.assert_array_equal(landscape,portrait.T)


if __name__=='__main__':
    unittest.main()
