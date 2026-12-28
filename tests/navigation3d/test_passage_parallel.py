"""Passage clearance regression suite. Run in the project Python environment."""
import unittest
import numpy as np
import shapely as sh
from legoscene.navigation.spatial.passage_clearance import _lower_envelope
class Passage(unittest.TestCase):
    def test_constant_order(self):
        room=sh.box(-1,-1,1,1)
        mixed=sh.GeometryCollection([sh.box(-.65,-.8,.65,.8),sh.LineString([(1.,-1.),(1.,1.)])])
        for dtype in (float,np.float64):
            for gradient in ((0.,0.),(.04,-.02)):
                beam=np.array([*gradient,.363],dtype)
                board=beam+[0.,0.,.132]
                faces=[('beam',beam,room),('board',board,mixed)]
                for order in (faces,faces[::-1]):
                    visible=list(_lower_envelope(order))
                    self.assertEqual(len(visible),1)
                    self.assertEqual(visible[0][0],'beam')
                    self.assertAlmostEqual(visible[0][2].area,room.area)
    def test_coplanar_tie_and_sloped_beams(self):
        a=sh.box(-1,-1,1,1)
        plane=np.array([.0,.0,.6])
        ties=list(_lower_envelope([('a',plane,a),('b',plane,a)]))
        self.assertEqual([q[0] for q in ties],['a'])
        crossing=list(_lower_envelope([('a',plane,a),('b',plane+[.10,.0,.0],a)]))
        self.assertEqual(len(crossing),2)
        self.assertTrue(crossing[1][2].contains(sh.Point(-.5,.3)))
        self.assertTrue(crossing[0][2].contains(sh.Point(.5,.3)))
        self.assertAlmostEqual(sum(v[2].area for v in crossing),4.)
    def test_random_order(self):
        rng=np.random.default_rng(12280627)
        for i in range(160):
            base=sh.box(-1,-1,1,1)
            cut=sh.box(*rng.uniform(-.94,-.02,2),*rng.uniform(.02,.94,2))
            if i%4==0:cut=sh.GeometryCollection([cut,sh.LineString([(1.,-1.),(1.,1.)])])
            plane=np.array([.04,-.02,.44])
            diff=np.array([[0.,0.,.08],[0.,0.,-.12],[0.,0.,0.],[.12,0.,.03],[.06,-.07,.02]])[i%5]
            faces=[('first',plane,base),('second',plane+diff,cut)]
            if (i//4)%2:faces.reverse()
            out=list(_lower_envelope(faces))
            self.assertAlmostEqual(sum(g.area for _,_,g in out),4.,places=9)
            for point in rng.uniform(-1.,1.,(80,2)):
                q=sh.Point(point)
                expected=min(float(np.r_[point,1.]@v) for _,v,g in faces if g.contains(q))
                heights=[float(np.r_[point,1.]@v) for _,v,g in out if g.contains(q)]
                self.assertEqual(len(heights),1)
                self.assertAlmostEqual(heights[0],expected,places=9)
if __name__=='__main__':unittest.main()
