import copy
import numpy as np
from coastaction.evaluation.freeze import farthest_first_order,_preflight_reproduces


def test_farthest_selection_resolves_tiny_cross_platform_ties_by_id():
    ids=np.array(['origin','site-b','site-a','nearer'])
    distance=np.array([[0,1000.,1000.+0.0000005,999.9],
                       [1000.,0,1,1],[1000.+0.0000005,1,0,1],[999.9,1,1,0]])
    assert farthest_first_order([1,2,3],[0],distance,ids)[0]==2
    distance[2,0]=1000.-0.0000005
    assert farthest_first_order([1,2,3],[0],distance,ids)[0]==2
    distance[1,0]=1000.01
    assert farthest_first_order([1,2,3],[0],distance,ids)[0]==1


def test_preflight_tolerates_only_tiny_distance_drift():
    original={'baseline':{'selected_site_ids':['a','b'],'status':'complete'},
              'model_only_metrics':{'mean_nearest_visit_distance_m':12345.,'coverage_fraction':0.25,'target_model_cells':100},
              'split_baselines':{'held_out':{'model_only_metrics':{'mean_nearest_visit_distance_m':4321.}}},
              'case_checks':{'missing_signal':{'masked_count':4}}}
    drift=copy.deepcopy(original)
    drift['model_only_metrics']['mean_nearest_visit_distance_m']+=0.0001
    drift['split_baselines']['held_out']['model_only_metrics']['mean_nearest_visit_distance_m']-=0.0001
    assert _preflight_reproduces(drift,original)
    drift['baseline']['selected_site_ids'][0]='different'
    assert not _preflight_reproduces(drift,original)
    drift=copy.deepcopy(original);drift['model_only_metrics']['coverage_fraction']=0.26
    assert not _preflight_reproduces(drift,original)
    drift=copy.deepcopy(original);drift['model_only_metrics']['mean_nearest_visit_distance_m']+=0.01
    assert not _preflight_reproduces(drift,original)
