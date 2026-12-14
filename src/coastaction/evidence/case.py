"""Prepare an inspectable alignment audit using user-provided sources."""
from pathlib import Path
from datetime import datetime,timedelta,timezone
from io import StringIO
import hashlib,json,shutil
import numpy as np
import pandas as pd
import xarray as xr
from coastaction.mission import Mission,load_mission
from coastaction.data.cache import verify_case,case_file
from coastaction.data.local import read_local_netcdf
from coastaction.evidence.align import align_satellite,align_field,validate_policy
from coastaction.exports.records import canonical_hash,create_run_dir,digest,write_json,environment
from coastaction.quality.standardise import standardise_grid
from coastaction.evidence.portal_field import screen_portal_field
from coastaction.evidence.native_field import screen_native_field

def stream_hash(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def run_alignment(root:Path,case:Path,satellite_path:Path|None,field_path:Path|None,source_links:dict|None=None,field_screening:str|None=None,preserve_satellite_original:bool=False)->Path:
    checked=verify_case(root,case)
    if not checked['model_case_usable']:raise ValueError('A verified usable model case is required.')
    mission=load_mission(case/'mission.json');inventory=json.loads((case/'inventory.json').read_text())
    source=next(s for s in inventory['sources'] if s['role']=='satellite_context')
    policy=json.loads((root/'config/alignment.json').read_text());validate_policy(policy)
    run=create_run_dir(case/'alignments');write_json(run/'rules.json',policy)
    record=checked['manifest']['sources']['primary_model']
    model=read_local_netcdf(case_file(root,record['processed_path'],'data/processed'))
    sources={'model':{'valid_time_utc':mission.window.start.isoformat(),'original_sha256':record['sha256'],
                      'forecast_issue_time':record.get('forecast_issue_time'),'depth_m':float(model.depth.values[0])}}
    links=source_links or {};satellite=None;field=None;artifacts={}
    if satellite_path is not None:
        with xr.open_dataset(satellite_path) as ds:
            v=source['variable']
            if v not in ds or ds.time.size!=1:raise ValueError('Satellite file must contain CHL and exactly one daily field.')
            expected=source['dataset_id']+'_'+source['version']
            if ds.attrs.get('subset:datasetId',expected)!=expected:raise ValueError('Satellite dataset version does not match the source inventory.')
            if ds.attrs.get('subset:productId',source['product_id'])!=source['product_id']:raise ValueError('Unexpected satellite product.')
            stamp=np.datetime_as_string(ds.time.values[0],unit='D');lat=ds.latitude.values;lon=ds.longitude.values
            part=ds[[v]].sel(latitude=slice(mission.region.south,mission.region.north) if lat[0]<lat[-1] else slice(mission.region.north,mission.region.south),
                             longitude=slice(mission.region.west,mission.region.east) if lon[0]<lon[-1] else slice(mission.region.east,mission.region.west)).load()
            metadata={k:ds.attrs.get(k) for k in ('subset:productId','subset:datasetId','subset:date')}
        for variable in part.variables.values():variable.encoding.clear()
        crop=run/'satellite_native_crop.nc';part.to_netcdf(crop,engine='h5netcdf')
        day=datetime.fromisoformat(stamp).replace(tzinfo=timezone.utc);payload=mission.model_dump(mode='json')
        payload['window'].update(start=day.isoformat(),end_exclusive=(day+timedelta(days=1)).isoformat(),mode='retrospective_scenario')
        sat_mission=Mission.model_validate(payload)
        satellite,sat_qc=standardise_grid(crop,source,sat_mission)
        normal=run/'satellite_normalised.nc';satellite.to_netcdf(normal,engine='h5netcdf')
        write_json(run/'satellite_qc.json',sat_qc)
        sources['satellite']={'filename':satellite_path.name,'original_sha256':stream_hash(satellite_path),
             'original_bytes':satellite_path.stat().st_size,'original_location':links.get('satellite','user-provided file'),
             'original_in_package':False,'native_crop':'satellite_native_crop.nc','valid_time_utc':day.isoformat(),
             'provider_subset_metadata':metadata,'depth_support':'optical_surface','qc':sat_qc}
        for p in (crop,normal,run/'satellite_qc.json'):artifacts[p.name]=digest(p)
        if preserve_satellite_original:
            original=run/'satellite_original.nc';shutil.copyfile(satellite_path,original)
            if stream_hash(original)!=sources['satellite']['original_sha256']:raise ValueError('Satellite input copy did not match original.')
            sources['satellite']['original_in_package']=True
            sources['satellite']['original_path']=original.name
            artifacts[original.name]=digest(original)
    if field_path is not None:
        raw=run/('field_original.zip' if field_screening=='native_insitu_v1' else 'field_original.csv');shutil.copyfile(field_path,raw)
        if stream_hash(raw)!=stream_hash(field_path):raise ValueError('Field input copy did not match original.')
        field=None if field_screening=='native_insitu_v1' else pd.read_csv(raw,comment='#')
        sources['field']={'filename':field_path.name,'original_sha256':stream_hash(field_path),'original_location':links.get('field','user-provided file'),
                          'original_in_package':True,'original_path':raw.name,
                          'native_time_position_depth_quality':'screened' if field_screening=='native_insitu_v1' else 'not_available_in_supplied_csv'}
        artifacts[raw.name]=digest(raw)
        if field_screening is not None:
            if field_screening not in ('portal_cphl_provisional_v1','native_insitu_v1'):raise ValueError('Unknown field screening mode.')
            field_source=next(s for s in inventory['sources'] if s['role']=='field_observations')
            field,field_qc=(screen_native_field(raw,field_source) if field_screening=='native_insitu_v1' else screen_portal_field(raw,field_source))
            screened=run/'field_screened.csv';field.to_csv(screened,index=False)
            field=pd.read_csv(screened)
            write_json(run/'field_screening_qc.json',field_qc)
            artifacts[screened.name]=digest(screened);artifacts['field_screening_qc.json']=digest(run/'field_screening_qc.json')
            sources['field'].update({'screening_mode':field_screening,'screened_file':screened.name,
                                     'screening_report':'field_screening_qc.json',
                                     'product_id':field_source['product_id'],'dataset_id':field_source['dataset_id'],
                                     'version':field_source['version'],'part':field_source['part'],
                                     'units':field_source['units']})
    model_cells,sat_report=align_satellite(model,satellite,policy)
    cells_path=run/'model_satellite_cells.csv';model_cells.to_csv(cells_path,index=False);artifacts[cells_path.name]=digest(cells_path)
    if field is not None:
        field_matches,field_report=align_field(model,field,mission,policy,native_quality_screened=field_screening=='native_insitu_v1')
        rows=run/'field_match_audit.csv';field_matches.to_csv(rows,index=False);artifacts[rows.name]=digest(rows)
    else:field_report={'status':'not_provided','matched_provisional':None,'independent_evaluation_ready':False}
    audit={'created_at_utc':datetime.now(timezone.utc).isoformat(),'model_case_id':case.name,'mission_sha256':checked['manifest']['mission_sha256'],
           'rules_sha256':canonical_hash(policy),'sources':sources,'satellite_comparison':sat_report,'field_comparison':field_report,
           'status':'alignment_rules_prepared_matched_real_sources_pending' if not sat_report['comparable_cells'] and not field_report.get('matched_provisional') else 'partial_source_alignment',
           'scientific_validation':False,'source_comparisons_are_not_site_recommendations':True,
           'artifact_sha256':artifacts,'environment':environment(root)}
    write_json(run/'audit.json',audit)
    return run

def verify_alignment(run:Path,case:Path)->dict:
    audit=json.loads((run/'audit.json').read_text());policy=json.loads((run/'rules.json').read_text())
    if audit['model_case_id']!=case.name or canonical_hash(policy)!=audit['rules_sha256']:
        raise ValueError('Alignment is not associated with this model case and rule set.')
    case_manifest=json.loads((case/'sources_manifest.json').read_text())
    if audit['mission_sha256']!=case_manifest['mission_sha256']:raise ValueError('Alignment mission does not match the case.')
    for name,expected in audit['artifact_sha256'].items():
        path=(run/name).resolve()
        if path.parent!=run.resolve() or not path.is_file() or digest(path)!=expected:raise ValueError('Alignment artifact is missing or altered.')
    root=case.parents[2]
    checked=verify_case(root,case)
    model_record=checked['manifest']['sources']['primary_model']
    model=read_local_netcdf(case_file(root,model_record['processed_path'],'data/processed'))
    mission=load_mission(case/'mission.json');satellite=None
    if 'satellite' in audit['sources']:
        source=next(s for s in json.loads((case/'inventory.json').read_text())['sources'] if s['role']=='satellite_context')
        satellite_source=audit['sources']['satellite']
        if satellite_source.get('original_in_package'):
            original=run/satellite_source['original_path']
            if digest(original)!=satellite_source['original_sha256']:raise ValueError('Original satellite checksum mismatch.')
            with xr.open_dataset(original) as ds, xr.open_dataset(run/'satellite_native_crop.nc') as crop:
                variable=source['variable'];native=ds[variable].sel({d:crop[d].values for d in crop[variable].dims})
                if not native.coords.equals(crop[variable].coords):raise ValueError('Satellite crop coordinates differ from original.')
                np.testing.assert_allclose(native.values,crop[variable].values,atol=1e-6,rtol=1e-6,equal_nan=True)
        stamp=datetime.fromisoformat(audit['sources']['satellite']['valid_time_utc'])
        payload=mission.model_dump(mode='json')
        payload['window'].update(start=stamp.isoformat(),end_exclusive=(stamp+timedelta(days=1)).isoformat(),mode='retrospective_scenario')
        satellite,qc=standardise_grid(run/'satellite_native_crop.nc',source,Mission.model_validate(payload))
        saved=read_local_netcdf(run/'satellite_normalised.nc')
        if not satellite.coords.equals(saved.coords):raise ValueError('Satellite coordinates do not match the source crop.')
        for name in ('chlorophyll_raw_decoded','chlorophyll_ug_l','exclusion_flags'):
            np.testing.assert_allclose(satellite[name],saved[name],atol=1e-6,rtol=1e-6,equal_nan=True)
        if canonical_hash(qc)!=canonical_hash(audit['sources']['satellite']['qc']):raise ValueError('Satellite quality report no longer matches its source.')
    cells,sat_report=align_satellite(model,satellite,policy)
    if canonical_hash(sat_report)!=canonical_hash(audit['satellite_comparison']):raise ValueError('Satellite matching summary differs from the inputs.')
    expected_cells=pd.read_csv(StringIO(cells.to_csv(index=False)))
    pd.testing.assert_frame_equal(expected_cells,pd.read_csv(run/'model_satellite_cells.csv'),check_dtype=False,atol=1e-6,rtol=1e-6)
    if 'field' in audit['sources']:
        field_source=audit['sources']['field'];raw=run/field_source.get('original_path','field_original.csv')
        if raw.parent!=run or raw.name not in ('field_original.csv','field_original.zip'):raise ValueError('Invalid original field file.')
        if field_source.get('screening_mode'):
            if field_source['screening_mode'] not in ('portal_cphl_provisional_v1','native_insitu_v1'):raise ValueError('Unknown field screening mode.')
            field_spec=next(s for s in json.loads((case/'inventory.json').read_text())['sources'] if s['role']=='field_observations')
            expected_field,qc=(screen_native_field(raw,field_spec) if field_source['screening_mode']=='native_insitu_v1' else screen_portal_field(raw,field_spec))
            if canonical_hash(qc)!=canonical_hash(json.loads((run/'field_screening_qc.json').read_text())):
                raise ValueError('Field screening report differs from the original.')
            expected_field=pd.read_csv(StringIO(expected_field.to_csv(index=False)))
            field=pd.read_csv(run/'field_screened.csv')
            pd.testing.assert_frame_equal(expected_field,field,check_dtype=False,atol=1e-6,rtol=1e-6)
        else:field=pd.read_csv(raw,comment='#')
        field_rows,field_report=align_field(model,field,mission,policy,native_quality_screened=field_source.get('screening_mode')=='native_insitu_v1')
        if canonical_hash(field_report)!=canonical_hash(audit['field_comparison']):raise ValueError('Field matching summary differs from the inputs.')
        expected_field=pd.read_csv(StringIO(field_rows.to_csv(index=False)))
        pd.testing.assert_frame_equal(expected_field,pd.read_csv(run/'field_match_audit.csv'),check_dtype=False,atol=1e-6,rtol=1e-6)
    return audit
