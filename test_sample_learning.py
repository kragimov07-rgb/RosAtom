import unittest

import numpy as np

from section_geology import predict_sample_features, sample_features, sample_neighbor_vote, sample_readings
from tools.sample_catalog import fit_reading_radii, train_models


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
        readings = sample_readings(image,well,28,29,profile_scale=.12,radius=2)
        self.assertEqual(readings.shape,(5,len(vector)))
        self.assertTrue(np.isfinite(readings).all())

    def test_vote_combines_displaced_readings(self):
        samples = np.repeat([[0.],[5.]], 7, axis=0)
        names = np.repeat(["A","B"], 7)
        metric = (np.zeros(1), np.ones(1), np.ones(1))
        observed = np.array([[[0.],[5.],[5.],[5.],[5.]]])
        self.assertEqual(sample_neighbor_vote(observed[:,:1],samples,names,*metric)[0],"A")
        self.assertEqual(sample_neighbor_vote(observed,samples,names,*metric)[0],"B")

    def test_radius_selection_excludes_held_well_observations_and_labels(self):
        x = np.array([[0.,2.],[5.,7.],[1.,2.],[5.,6.],[1.,3.],[6.,6.],[0.,3.],[4.,6.]])
        names = np.tile(["A","B"],4)
        wells = np.repeat(["10","20","30","40"],2)
        observed = np.repeat(x[:,None],5,axis=1)
        observed[:,0] = x[::-1]
        model = train_models(x,names,wells)
        before = fit_reading_radii(model,observed,names,wells)
        held = wells == "40"
        changed_x, changed_names, changed_observed = x.copy(), names.copy(), observed.copy()
        changed_x[held] += 500
        changed_names[held] = "C"
        changed_observed[held] = -500
        changed = train_models(changed_x,changed_names,wells)
        after = fit_reading_radii(changed,changed_observed,changed_names,wells)
        fold = model["folds"].tolist().index("40")
        self.assertEqual(before[fold],2)
        self.assertEqual(before[fold],after[fold])
