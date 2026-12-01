from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
import faiss
import numpy as np
import run_cached_experiments as experiment

class FusionTests(unittest.TestCase):
    def test_memory_efficient_pixel_auc_is_exact(self):
        from exact_metrics import pixel_auroc
        from sklearn.metrics import roc_auc_score
        rng=np.random.default_rng(123)
        for n in [20,1000,100000]:
            truth=rng.random(n)<.05; truth[:2]=[False,True]
            scores=rng.integers(0,20,size=n).astype(np.float32)/20
            self.assertAlmostEqual(pixel_auroc([truth],[scores]),roc_auc_score(truth,scores),places=14)

    def test_weight_endpoints_and_fixed_mask(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            root=Path(tmp); late=root/'late'; early=root/'early'
            for base in [late,early]: (base/'toy/test_bad').mkdir(parents=True)
            query=np.array([[1.,0.],[0.,1.],[-1.,0.]],dtype=np.float32)
            np.save(late/'toy/test_bad/001_angle0.npy',query)
            np.save(early/'toy/test_bad/001_angle0.npy',query)
            index_late=faiss.IndexFlatL2(2); index_late.add(np.array([[1.,0.]],dtype=np.float32))
            index_early=faiss.IndexFlatL2(2); index_early.add(np.array([[0.,1.]],dtype=np.float32))
            experiment.COMPONENTS.clear()
            with patch.object(experiment.DINOv2Wrapper,'compute_background_mask',return_value=np.array([True,True,False])) as mask_fn:
                maps=[]
                for weight in [0.,.5,1.]:
                    _,result=experiment.infer(late,early,'toy','test_bad',Path('001.JPG'),(1,3),(index_late,index_early),weight)
                    maps.append(result)
                np.testing.assert_allclose(maps[0],[[0,1,0]])
                np.testing.assert_allclose(maps[1],[[.5,.5,0]])
                np.testing.assert_allclose(maps[2],[[1,0,0]])
                self.assertEqual(mask_fn.call_count,1)
                np.testing.assert_array_equal(np.load(late/'toy/test_bad/001_angle0.npy'),query)

    def test_registered_design_stays_fixed(self):
        import json
        design=json.loads((Path(__file__).resolve().parent.parent/'outputs/optimization_design.json').read_text())
        self.assertEqual(design['layers_zero_based'],[8,11])
        self.assertEqual(design['earlier_layer_weight'],.5)
        self.assertEqual(design['resolution'],448)

if __name__=='__main__': unittest.main()
