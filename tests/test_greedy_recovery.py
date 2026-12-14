from coastaction.planning.engine import select_sites
from coastaction.exports.handover import reason_text
from coastaction.evidence.features import distances_m
from test_planning_adaptive import inputs,change_mission


def test_backtracking_recovers_a_feasible_plan_without_claiming_top_score(inputs):
    frame,base,config,_=inputs
    frame=frame.copy()
    frame['scenario_allowed']=[True]*3+[False]*6
    frame.loc[frame.index[:3],'chlorophyll_ug_l']=[10.,30.,20.]
    mission=change_mission(base,sample_capacity=2,minimum_spacing_m=2500.)
    settings={**config,'signal_weight':1.,'coverage_weight':0.}
    plan=select_sites(frame,mission,settings,'balanced')
    assert plan==select_sites(frame,mission,settings,'balanced')
    assert plan['status']=='complete' and plan['recovery']['alternative_attempts']<=64
    assert plan['recovery']['rankings_evaluated']<=plan['recovery']['maximum_rankings']==256
    assert set(plan['selected_site_ids'])=={frame.site_id.iloc[0],frame.site_id.iloc[2]}
    picked=frame.loc[frame.site_id.isin(plan['selected_site_ids'])]
    assert distances_m(picked.latitude,picked.longitude)[0,1]>=mission.constraints.minimum_spacing_m
    recovered=plan['choices'][0]
    assert recovered['reason_code']=='recovery_avoids_greedy_dead_end'
    assert recovered['priority_drives_selection'] is False
    assert 'higher-priority choice' in reason_text(recovered)
    # The fixed highest-chlorophyll baseline keeps its original greedy rule.
    baseline=select_sites(frame,mission,settings,'highest_chlorophyll')
    assert baseline['status']=='incomplete' and baseline['selected_site_ids']==[frame.site_id.iloc[1]]


def test_incomplete_search_does_not_claim_the_mission_is_mathematically_impossible(inputs):
    frame,base,config,_=inputs
    mission=change_mission(base,sample_capacity=4,minimum_spacing_m=100000.)
    plan=select_sites(frame,mission,config,'balanced')
    assert plan['status']=='incomplete' and plan['reason']=='greedy_search_incomplete'
