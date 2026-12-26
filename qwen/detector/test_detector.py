"""Offline checks. No model download or GPU required."""
import unittest
import torch
import torch.nn.functional as F
from detector import Detector, partition, target
from evaluate import score
from predict import kit, layout, select, iou


class Tests(unittest.TestCase):
    def test_lora_is_weight_update(self):
        torch.manual_seed(7)
        model = Detector()
        model.up.weight.data.normal_(std=.01)
        x = torch.randn(3,4096)
        weight = torch.randn(1024,4096)/64
        base = F.linear(x,weight)
        cached = base+model.up(model.down(x))
        merged = F.linear(x,weight+model.up.weight@model.down.weight)
        torch.testing.assert_close(cached,merged,atol=1.e-5,rtol=1.e-5)

    def test_all_splits_are_disjoint(self):
        records = [({'kit': n},[]) for start in (10000,20000) for n in range(start,start+100)]
        sets = [{im['kit'] for im,_ in partition(records,s)} for s in ('train','dev','test')]
        self.assertEqual([len(s) for s in sets],[172,14,14])
        self.assertEqual(len(set.union(*sets)),200)

    def test_spatial_prior(self):
        snare=(.8,1,[.3,.2,.5,.4])
        floor=(.43,3,[.6,.2,.8,.4])
        for view,lefty,mirrored,expected in [
            ('front',False,False,False),('rear',False,False,True),
            ('front',True,False,True),('rear',True,False,False),
            ('front',False,True,True),('front',True,True,False)
        ]:
            adjusted=layout([snare,floor],view,lefty,mirrored)
            self.assertEqual(adjusted[1][0]>floor[0],expected)
        self.assertEqual(layout([floor],'rear',False,False),[floor])
        for view in ('side','unknown','overhead'):
            self.assertEqual(layout([snare,floor],view,False,False),[snare,floor])

    def test_overlap_and_names(self):
        a=[.3,.2,.5,.4]
        b=[.6,.2,.8,.4]
        self.assertEqual(iou(a,a),1)
        self.assertEqual(iou(a,b),0)
        detections=kit(select([(.9,2,a),(.85,2,a),(.8,2,b)]))
        self.assertEqual([d['name'] for d in detections],['Rack tom','Rack tom 2'])
        self.assertEqual(detections[1]['box'],b)
        self.assertGreater(target([(2,b)])[2,0].sum(),0)

    def test_one_to_one(self):
        a=[.3,.2,.5,.4]
        stats=score([({},[(1,a),(1,a),(3,a)])],[[(.9,1,a)]],.4,False)
        self.assertEqual(stats['matches'],1)
        self.assertEqual(stats['targets'],3)


if __name__ == '__main__':
    unittest.main()
