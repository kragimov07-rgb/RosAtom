import unittest

import numpy as np

from section_geology import predict_sample_features, sample_features
from tools.sample_catalog import train_models


class LithologyLearningTests(unittest.TestCase):
    def test_entire_well_is_excluded_from_scaling_weights_and_neighbors(self):
        samples = np.array([[0,1],[9,0],[1,1],[8,0],[.4,0],[8.2,1],[.5,1],[9.2,1]])
        labels = np.array(["A","B"]*4)
        wells = np.repeat(["10","20","30","40"], 2)
        model = train_models(samples,labels,wells)
        changed_samples, changed_labels = samples.copy(), labels.copy()
        changed_samples[wells=="40"] += 500
        changed_labels[wells=="40"] = "C"
        changed = train_models(changed_samples,changed_labels,wells)
        fold = model["folds"].tolist().index("40")
        for field in ("weights","means","deviations"):
            np.testing.assert_array_equal(model[field][fold],changed[field][fold])
        self.assertFalse(np.allclose(model["weights"][fold],1))
        query = [[0,1],[10,0]]
        prediction = predict_sample_features(query,"40",model)
        np.testing.assert_array_equal(prediction,predict_sample_features(query,"40",changed))
        np.testing.assert_array_equal(prediction,["A","B"])

    def test_basal_features_remain_finite_at_image_edge_and_bottom(self):
        image = np.full((30,18,3),255,np.uint8)
        well = {"mouth_px":[0,1], "bottom_px":[2,29]}
        vector = sample_features(image,well,1,29,profile_scale=.12)
        self.assertTrue(np.isfinite(vector).all())
